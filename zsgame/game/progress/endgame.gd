## 최종 목표: 구조 요청(data/endgame.json).
## 무전기 부품 모으기 → '무전 통신' 연구 → 무전기 짓기 → 전기 연결 → 무전기 창에서 구조 요청
## → 신호를 듣고 마지막 습격이 오고, 전기가 충분한 무전기가 있고 플레이어가 살아 있는 동안 wait_sec초가 지나면 구조대 도착(엔딩).
## 엔딩 뒤에도 계속 플레이할 수 있다. 기록(쓰러진 좀비·막아낸 습격·지은 건축물)은 이 노드가 센다(v0.22부터).
class_name Endgame
extends Node

const PATH := "res://data/endgame.json"
const PERSIST_KEY := "endgame"
const GROUP := "endgame"

## 단계(표시·시험용)
const STAGE_PARTS := "parts"
const STAGE_RESEARCH := "research"
const STAGE_BUILD := "build"
const STAGE_POWER := "power"
const STAGE_CALL := "call"
const STAGE_WAIT := "wait"
const STAGE_DONE := "done"

## 구조되면 바로 자동 저장(시험에서는 끈다)
@export var autosave_on_rescue := true
## 구조되면 저장할 슬롯(시험은 다른 슬롯을 써서 실제 자동 저장을 건드리지 않음).
@export var rescue_save_slot := "autosave"

var cfg: Dictionary = {}
var called := false
var rescued := false
## 구조대 도착까지 남은 초(요청 뒤에만 의미)
var left := 0.0
var called_day := 0
## 이번 요청 뒤 쓰러졌다 일어난 수
const LOSE_AFTER := 3
var woke := 0
## 신호를 잃은 뒤 다시 요청할 때 버틸 초(0이면 처음 그대로): 버틴 시간의 절반은 인정하되 처음의 4분의 1보다 짧아지지 않는다
var again_sec := 0.0
var rescued_day := 0
var kills := 0
var raids_survived := 0
var built := 0
## 엔딩 때 기록(화면 표시용)
var final_stats: Dictionary = {}

var _flare: Node3D = null
var _told := {}  # 손님: 방장이 아는 것 {sending, have}


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	cfg = DataFiles.load_dict(PATH)
	EventBus.zombie_killed.connect(func(_t: String, _p: Vector3) -> void: kills += int(not Net.is_guest()))
	EventBus.structure_built.connect(func(_t: String) -> void: built += int(not Net.is_guest()))
	EventBus.raid_state_changed.connect(_on_raid_state)
	EventBus.person_woke.connect(_on_player_woke)


## 데이터 확인(빈 배열이면 정상): 아이템·기술·기계·건축 비용·얻을 곳이 실제로 이어지는지.
static func validate(d: Dictionary) -> PackedStringArray:
	var out: PackedStringArray = []
	var item := str(d.get("parts_item", ""))
	if not ItemDB.has_item(item):
		out.append("없는 부품 아이템 %s" % item)
	if int(d.get("parts_needed", 0)) < 1:
		out.append("parts_needed는 1 이상")
	var machine := str(d.get("machine", ""))
	if not bool(MachineDB.get_def(machine).get("radio", false)):
		out.append("무전기 기계 정의 없음 %s" % machine)
	var tech := TechDB.get_tech(str(d.get("tech", "")))
	if tech.is_empty() or not (tech.get("unlocks", {}).get("machines", []) as Array).has(machine):
		out.append("기술 %s가 %s를 풀지 않음" % [d.get("tech", ""), machine])
	var cost: Dictionary = StructureDB.piece_def(machine).get("cost", {}).get("machine", {})
	if int(cost.get(item, 0)) != int(d.get("parts_needed", 0)):
		out.append("무전기 건축 비용의 부품 수가 parts_needed와 다름")
	if not StructureDB.machine_menu.has(machine):
		out.append("기계 메뉴에 무전기 없음")
	var sources := 0
	for t: String in ["tools", "car"]:
		for e: Dictionary in LootDB.table_entries(t):
			if str(e.get("item", "")) == item:
				sources += 1
	if sources == 0:
		out.append("부품을 찾을 곳(공구함·차량) 없음")
	if float(d.get("wait_sec", 0.0)) <= 0.0:
		out.append("wait_sec는 0보다 커야 함")
	var fr: Dictionary = d.get("final_raid", {})
	if int(fr.get("waves", 0)) < 1 or int(fr.get("size_base", 0)) < 1:
		out.append("final_raid waves·size_base는 1 이상")
	for w: Variant in fr.get("boss_waves", []):
		if int(w) < 1 or int(w) > int(fr.get("waves", 0)):
			out.append("final_raid boss_waves가 웨이브 범위 밖 %s" % w)
	return out


func parts_needed() -> int:
	return int(cfg.get("parts_needed", 3))


func wait_sec() -> float:
	return float(cfg.get("wait_sec", 360.0))


## 지금 구조를 요청하면 버틸 초.
func next_wait() -> float:
	return again_sec if again_sec > 0.0 else wait_sec()


## 할 일을 보여 줄 사람(이 화면).
func _player() -> Player:
	return Players.me()


func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _raids() -> RaidDirector:
	return get_tree().get_first_node_in_group("raid_director") as RaidDirector


## 지금 단계. 순서보다 먼저 해 둔 것(무전기를 먼저 지음 등)도 인정한다.
func stage() -> String:
	if rescued:
		return STAGE_DONE
	if called:
		return STAGE_WAIT
	var fs := _factory()
	if fs != null and not fs.listening_radios().is_empty():
		return STAGE_CALL
	if fs != null and fs.radio_count() > 0:
		return STAGE_POWER
	var p := _player()
	var researched := p == null or p.tech == null or _knows_radio()
	var have := _parts_have() + _parts_stored()
	if have >= parts_needed() and researched:
		return STAGE_BUILD
	if have >= parts_needed():
		return STAGE_RESEARCH
	return STAGE_PARTS


## 누구든 무전기를 지을 줄 아는가.
func _knows_radio() -> bool:
	if Net.is_guest() and bool(_told.get("knows", false)):
		return true
	return Players.all().any(func(q: Player) -> bool: return q.tech.is_unlocked("machines", str(cfg.get("machine", "radio"))))


func _parts_have() -> int:
	if Net.is_guest():
		return int(_told.get("have", 0))
	var n := 0
	for p in Players.all():
		if p.inventory != null:
			n += p.inventory.count_item(str(cfg.get("parts_item", "radio_parts")))
	return n


## 보관함에 둔 부품: 모은 것으로 치되, 지을 때는 들고 있어야 한다.
func _parts_stored() -> int:
	var fs := _factory()
	var n := 0
	if fs != null:
		var item := str(cfg.get("parts_item", "radio_parts"))
		for m: FactorySim.Machine in fs.sim.machines.values():
			if StorageNet.is_store(m):
				n += int(m.inputs.get(item, 0))
	return n


## 기다리는 중 시간이 흐르는가(전기가 충분한 무전기가 있고 한 사람이라도 살아 있음).
func is_transmitting() -> bool:
	if not called or rescued:
		return false
	if Net.is_guest():
		return bool(_told.get("sending", false))
	if Players.living().is_empty():
		return false
	var fs := _factory()
	return fs != null and not fs.listening_radios().is_empty()


static func format_time(sec: float) -> String:
	var s := maxi(0, ceili(sec))
	return "%d:%02d" % [s / 60, s % 60]


## HUD 안내 줄(첫 목표 다음에 보인다). 끝났으면 "".
func hud_text() -> String:
	var head := L.t("최종 목표: ")
	match stage():
		STAGE_PARTS:
			return head + L.t("무전기 부품 모으기 (%d/%d)") % [mini(_parts_have() + _parts_stored(), parts_needed()), parts_needed()] + "\n" + L.t("발전소의 배전함, 군사시설 서류함, 연구시설 금고에 많음(지도에 표시). 안전 거점의 자원 자판기나 정비공 생존자에게서도 구함")
		STAGE_RESEARCH:
			return head + L.t("'무전 통신' 연구하기") + "\n" + L.t("정밀 작업대(3단계)에서 연구. 회로 기판은 큰 시설에서 찾음")
		STAGE_BUILD:
			if _parts_have() < parts_needed():
				return head + L.t("무전기 짓기") + "\n" + L.t("보관함에 둔 무전기 부품을 꺼내 들고 지어야 함 (%d/%d)") % [_parts_have(), parts_needed()]
			return head + L.t("무전기 짓기") + "\n" + InputSetup.fill_keys(L.t("{toggle_build} 건축 → {build_category} 기계 목록 → 무전기"))
		STAGE_POWER:
			return head + L.t("무전기에 전기 연결하기") + "\n" + L.t("발전기·태양광 패널과 전선주로 무전기에 %dW 이상") % roundi(_radio_power_need())
		STAGE_CALL:
			return head + L.t("무전기로 구조 요청하기") + "\n" + InputSetup.fill_keys(L.t("무전기를 바라보고 {interact} → 구조 요청 보내기. 큰 무리가 몰려오니 벽·포탑·탄약부터 갖출 것"))
		STAGE_WAIT:
			var line := head + L.t("구조대 도착까지 버티기 %s") % format_time(left)
			if _factory() != null and _factory().radio_count() == 0:
				line += "\n" + L.t("무전기가 부서졌습니다. 다시 지어 전기를 이으세요")
			elif not is_transmitting():
				line += "\n" + L.t("무전기에 전기가 끊겨 신호가 멈췄습니다")
			else:
				line += "\n" + L.t("무전기 전기가 끊기지 않게 지키세요")
			return line
	return ""


func _radio_power_need() -> float:
	var def := MachineDB.get_def(str(cfg.get("machine", "radio")))
	return float(def.get("power_in", 40)) * float(def.get("min_power", 0.9))


## 무전기 창에 붙일 설명 줄.
func radio_lines(listening: bool) -> PackedStringArray:
	var out: PackedStringArray = []
	if rescued:
		out.append(L.t("구조 완료 (%d일째)") % rescued_day)
	elif called:
		out.append(L.t("구조 신호 송신 중 · 구조대 도착까지 %s") % format_time(left))
		if not listening:
			out.append(L.t("전기가 모자라 신호가 멈췄습니다"))
	elif listening:
		out.append(L.t("구조를 요청하면 신호를 듣고 좀비 무리가 몰려옵니다. %s 동안 버티세요") % format_time(next_wait()))
	else:
		out.append(L.t("구조 요청에는 전기 %dW 이상이 필요합니다") % roundi(_radio_power_need()))
	return out


## 무전기 창의 동작(없으면 빈 Dictionary).
func radio_action(listening: bool) -> Dictionary:
	if called or rescued or not listening:
		return {}
	return {"label": L.t("구조 요청 보내기"), "kind": "call_rescue"}


## 구조 요청. 결과 {ok, reason}
func call_rescue(radio: Node) -> Dictionary:
	if rescued:
		return {"ok": false, "reason": L.t("이미 구조되었습니다")}
	if called:
		return {"ok": false, "reason": L.t("이미 구조를 요청했습니다")}
	var fs := _factory()
	if fs == null or not fs.listening_radios().has(radio):
		return {"ok": false, "reason": L.t("무전기에 전기가 모자랍니다")}
	called = true
	woke = 0
	called_day = WorldTime.day
	left = next_wait()
	Players.tell_all(func(_p: Player) -> String: return L.t("구조 요청을 보냈습니다. 구조대가 %s 뒤에 도착합니다. 신호를 들은 좀비가 몰려옵니다!") % format_time(left))
	Players.hear_all("craft_done")
	_start_final_raid()
	EventBus.objective_changed.emit()
	return {"ok": true, "reason": ""}


func _start_final_raid() -> void:
	var rd := _raids()
	if rd == null:
		return
	var fr: Dictionary = cfg.get("final_raid", {})
	var size := mini(int(fr.get("size_base", 10)) + maxi(0, WorldTime.day - 1) * int(fr.get("size_per_day", 1)), int(fr.get("size_max", 26)))
	rd.start_final_raid(int(fr.get("waves", 6)), size, fr.get("boss_waves", []))


func _physics_process(delta: float) -> void:
	if not called or rescued:
		return
	if is_transmitting():
		left = maxf(left - delta, 0.1) if Net.is_guest() else left - delta
		var flare_at := float(cfg.get("flare_sec", 60.0))
		if left <= flare_at and _flare == null:
			_show_flare()
		if left <= 0.0:
			left = 0.0
			rescue()


## 신호탄: 마지막 순간 무전기 자리에 붉은 연기 기둥(멀리서도 보이게).
func _show_flare() -> void:
	var fs := _factory()
	var radios := fs.listening_radios() if fs != null else []
	if radios.is_empty():
		return
	var at: Vector3 = (radios[0] as Node3D).global_position
	_flare = Fx.signal_flare(get_tree().current_scene if get_tree().current_scene != null else self, at + Vector3(1.2, 0, 0))
	if Net.is_guest():
		return
	Players.tell_all(func(_p: Player) -> String: return L.t("구조대가 신호를 찾았습니다! 조금만 더 버티세요"))


func _put_out() -> void:
	if is_instance_valid(_flare):
		_flare.queue_free()
	_flare = null


## 버티는 동안 쓰러졌다 일어났다. LOSE_AFTER번이면 신호를 잃고 무리가 흩어진다: 되풀이해 쓰러지기만 하는 판이 되지 않게,
## 기지를 다시 갖춘 뒤 처음부터 요청하게 한다. 부서진 무전기에서는 부품을 건진다.
func _on_player_woke(who: Player) -> void:
	if not called or rescued or who.unnoticed or Net.is_guest():
		return
	woke += 1
	if woke < LOSE_AFTER * Players.party():
		return
	called = false
	again_sec = maxf(wait_sec() * 0.25, (next_wait() + left) * 0.5)
	left = 0.0
	woke = 0
	_put_out()
	var rd := _raids()
	if rd != null and rd.active:
		rd.give_up()
	Players.tell_all(func(_p: Player) -> String: return L.t("구조 신호를 잃었습니다. 무리가 흩어졌으니 기지를 손보고 다시 요청하세요(다음에는 %s만 버티면 됨)") % format_time(next_wait()))
	var fs := _factory()
	if fs != null and fs.radio_count() == 0 and _parts_have() + _parts_stored() < parts_needed():
		who.inventory.add_item(str(cfg.get("parts_item", "radio_parts")), parts_needed() - _parts_have() - _parts_stored())
		who.tell(L.t("부서진 무전기에서 부품을 건졌습니다"))
	EventBus.objective_changed.emit()


func rescue() -> void:
	if rescued:
		return
	rescued = true
	rescued_day = WorldTime.day
	final_stats = stats()
	var rd := _raids()
	if rd != null and rd.active:
		rd.give_up("rescued")
	_put_out()
	EventBus.objective_changed.emit()
	EventBus.rescue_arrived.emit(final_stats)
	if autosave_on_rescue:
		SaveSystem.save_game(rescue_save_slot, true)


## 엔딩 기록.
func stats() -> Dictionary:
	return {"day": rescued_day if rescued else WorldTime.day, "kills": kills, "raids": raids_survived, "built": built}


func _on_raid_state(state: String) -> void:
	if state != "ended":
		return
	var rd := _raids()
	if rd != null and rd.last_result in ["survived", "dawn"]:
		raids_survived += 1


# --- 저장 ---

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"called": called, "rescued": rescued, "left": left, "called_day": called_day, "rescued_day": rescued_day, "woke": woke, "again_sec": again_sec,
		"kills": kills, "raids_survived": raids_survived, "built": built}


func load_state(d: Dictionary) -> void:
	called = bool(d.get("called", false))
	rescued = bool(d.get("rescued", false))
	left = clampf(float(d.get("left", 0.0)), 0.0, wait_sec())
	called_day = int(d.get("called_day", 0))
	woke = maxi(0, int(d.get("woke", 0)))
	again_sec = clampf(float(d.get("again_sec", 0.0)), 0.0, wait_sec())
	rescued_day = int(d.get("rescued_day", 0))
	kills = maxi(0, int(d.get("kills", 0)))
	raids_survived = maxi(0, int(d.get("raids_survived", 0)))
	built = maxi(0, int(d.get("built", 0)))
	final_stats = stats() if rescued else {}
	_put_out()
	EventBus.objective_changed.emit()


## 이 항목이 없는 예전 저장: 처음 상태로.
func reset_state() -> void:
	load_state({})


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	return {"call": {"called": called, "rescued": rescued, "left": left, "called_day": called_day, "woke": woke, "again_sec": again_sec, "rescued_day": rescued_day, "sending": is_transmitting(), "have": _parts_have(), "knows": _knows_radio()},
		"count": [kills, raids_survived, built]}


func follow(what: String, d: Variant, _at: float) -> void:
	if what == "count" and d is Array and (d as Array).size() == 3:
		kills = int(d[0])
		raids_survived = int(d[1])
		built = int(d[2])
	elif what == "call" and d is Dictionary:
		var was := stage()
		for k: String in ["called", "rescued"]:
			set(k, bool(d.get(k, false)))
		for k: String in ["left", "again_sec"]:
			set(k, maxf(float(d.get(k, 0.0)), 0.0))
		for k: String in ["called_day", "woke", "rescued_day"]:
			set(k, int(d.get(k, 0)))
		_told = {"sending": bool(d.get("sending", false)), "have": int(d.get("have", 0)), "knows": bool(d.get("knows", false))}
		if not called or rescued:
			_put_out()
		if stage() != was:
			EventBus.objective_changed.emit()
