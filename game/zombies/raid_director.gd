## 습격과 떠도는 호드(data/raids.json).
## - 습격의 밤: every_days일마다 밤에 웨이브로 좀비가 몰려온다. 습격 좀비(hunting)는 플레이어 위치를 알고 찾아온다.
##   회차가 늘수록 웨이브 수·크기가 커지고, 특수 좀비가 섞인다(종류마다 처음 나오는 회차가 다름). 날이 밝거나 모두 쓰러뜨리면 끝난다.
## - 보스: 정한 회차부터 습격의 마지막 웨이브에 한 마리. 최종 습격은 정한 웨이브마다(data/endgame.json boss_waves).
## - 떠도는 호드: 습격이 아닌 밤에 확률적으로 무리가 생겨 플레이어 근처를 지나간다.
class_name RaidDirector
extends Node

const PATH := "res://data/raids.json"
const PERSIST_KEY := "raids"
const ATTACK_NOTICE_SEC := 12.0
const FINAL_RAID_INDEX := 999  # 회차 제한 없음

## 꺼 두면 습격·떠도는 호드가 저절로 생기지 않는다(시험 월드 기본값).
@export var enabled := true
var cfg: Dictionary = {}
var active := false
## 마지막으로 시작한 습격의 날, 예고한 날
var raid_day := 0
var warned_day := 0
var waves_total := 0
var waves_spawned := 0
var wave_size := 0
var _plan_size := 0  # 혼자일 때의 웨이브 크기. 웨이브마다 그때 함께 있는 사람 수에 맞춘다
## 이번 웨이브에서 아직 안 나온 수(프레임마다 한 마리씩 나온다)
var wave_pending := 0
## 보스가 나오는 웨이브 번호들(1부터)과 아직 안 나온 보스 수
var boss_waves: Array[int] = []
var boss_pending := 0
## 최종 습격: 회차와 상관없이 모든 종류가 나온다
var final_raid := false
const SPAWN_FAILS_MAX := 60
var _turn := 0  # 돌아가며 찾아갈 차례
var _band: Array[Player] = []  # 이번 습격이 찾아가는 사람들
var _shown_left := 0  # 손님의 화면: 방장이 알려 준 남은 습격 좀비
var _spawn_fails := 0
var wave_left := 0.0
var spawned_total := 0
## 시작 뒤 지난 실제 초, 밤에 시작했는지(낮에 시험으로 시작한 습격은 "날이 밝음"으로 끝나지 않는다)
var elapsed := 0.0
var night_raid := true
## 쓰러진 사람을 두고 흩어진 습격 좀비 수(막아 낸 것으로 치지 않는다)
var left_early := 0
## 이번 습격에서 쓰러졌다 일어난 수. GIVE_UP번이면 남은 무리도 물러간다(마지막 습격은 빼고)
const GIVE_UP := 2
var woke := 0
## 떠도는 호드: 그날 밤 정했는지, 남은 시간(초, -1이면 없음)
var roam_day := 0
var roam_left := -1.0
var roams_spawned := 0
## 마지막 결과("survived", "dawn", "")
var last_result := ""

var _rng := RandomNumberGenerator.new()
var _attack_notice_left := 0.0


func _ready() -> void:
	add_to_group("raid_director")
	add_to_group("persist")
	cfg = DataFiles.load_dict(PATH)
	_rng.seed = 7331
	EventBus.structure_damaged.connect(_on_structure_damaged)


## 데이터 확인: 섞을 좀비 종류가 실제로 있는지, 숫자가 말이 되는지.
static func validate(d: Dictionary) -> PackedStringArray:
	var errors: PackedStringArray = []
	for sec: String in ["raid", "roaming"]:
		var c: Variant = d.get(sec)
		if typeof(c) != TYPE_DICTIONARY:
			errors.append("%s 없음" % sec)
			continue
		var mix: Variant = c.get("mix", {})
		if typeof(mix) != TYPE_DICTIONARY or mix.is_empty():
			errors.append("%s: mix 없음" % sec)
			continue
		for t: String in mix:
			if ZombieDB.get_type(t).is_empty():
				errors.append("%s: 없는 좀비 종류 %s" % [sec, t])
	var r: Dictionary = d.get("raid", {})
	for t: String in r.get("type_from_raid", {}):
		if not (r.get("mix", {}) as Dictionary).has(t):
			errors.append("raid: type_from_raid의 %s가 mix에 없음" % t)
	if r.has("boss") and not bool(ZombieDB.get_type(str(r["boss"].get("type", ""))).get("boss", false)):
		errors.append("raid: 보스가 아닌 종류 %s" % r["boss"].get("type", ""))
	if int(r.get("every_days", 0)) < 1:
		errors.append("raid: every_days는 1 이상")
	if float(r.get("start_hour", 21.0)) < float(r.get("warning_hour", 17.0)):
		errors.append("raid: 예고가 시작보다 늦음")
	if float(r.get("spawn_min", 0.0)) > float(r.get("spawn_max", 0.0)):
		errors.append("raid: spawn_min > spawn_max")
	return errors


func raid_cfg() -> Dictionary:
	return cfg.get("raid", {})


func roam_cfg() -> Dictionary:
	return cfg.get("roaming", {})


func is_raid_day(day: int) -> bool:
	var every := int(raid_cfg().get("every_days", 3))
	return every > 0 and day > 0 and day % every == 0


## 몇 번째 습격인가(1부터).
func raid_index(day: int) -> int:
	return maxi(1, day / maxi(1, int(raid_cfg().get("every_days", 3))))


func next_raid_day(from_day: int) -> int:
	var d := from_day
	while not is_raid_day(d):
		d += 1
	return d


## 지금 시각에 습격이 시작될 차례인가(잠자다 깨울 때 씀).
func raid_due() -> bool:
	if not enabled or active:
		return false
	var day := WorldTime.day
	return is_raid_day(day) and raid_day != day and WorldTime.hour >= float(raid_cfg().get("start_hour", 21.0))


func _spawner() -> ZombieSpawner:
	return get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner


## 무리가 찾아갈 사람: 살아 있는 사람에게 돌아가며 간다(혼자면 늘 그 사람). 모두 쓰러졌으면 쓰러진 사람, 아무도 없으면 null.
func _next_person() -> Player:
	var list := Players.living()
	if active:
		var band := list.filter(func(p: Player) -> bool: return _band.has(p))
		list = band if not band.is_empty() else list
	if list.is_empty():
		return Players.nearest(Vector3.ZERO)
	_turn += 1
	return list[_turn % list.size()]


## 습격이 찾아갈 사람들: 서로 가까이 있는 가장 큰 무리. 크기가 같으면 지은 것이 더 많은 곳.
func _gather_band() -> void:
	_band.clear()
	var best := -1.0
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	for p in Players.living():
		var here := Players.living().filter(func(o: Player) -> bool: return o.global_position.distance_to(p.global_position) <= PartyScale.REACH)
		var built := bs.pieces.values().filter(func(b: StructurePiece) -> bool: return b.global_position.distance_to(p.global_position) < 40.0).size() if bs != null and Players.living().size() > 1 else 0
		if here.size() + minf(built, 9999.0) * 0.00001 > best:
			best = here.size() + minf(built, 9999.0) * 0.00001
			_band.assign(here)


## 습격 도중에 온 사람은 무리에 넣고, 나간 사람은 뺀다.
func _refresh_band() -> void:
	_band.assign(_band.filter(func(p: Variant) -> bool: return is_instance_valid(p) and (p as Player).is_inside_tree()))
	if _band.is_empty():
		_gather_band()
		return
	for p in Players.living():
		if not _band.has(p) and _band.any(func(q: Player) -> bool: return q.global_position.distance_to(p.global_position) <= PartyScale.REACH):
			_band.append(p)


func _for_people(size: int) -> int:
	return roundi(size * PartyScale.of("wave", _band.size()))


func _physics_process(delta: float) -> void:
	_attack_notice_left = maxf(0.0, _attack_notice_left - delta)
	if not enabled:
		return
	var rc := raid_cfg()
	var day := WorldTime.day
	var hour := WorldTime.hour
	if not active and is_raid_day(day) and raid_day != day:
		if hour >= float(rc.get("warning_hour", 17.0)) and warned_day != day:
			warned_day = day
			EventBus.raid_state_changed.emit("warning")
			Players.tell_all(func(_p: Player) -> String: return L.t("오늘 밤 %d시에 습격이 옵니다(%d번째). 기지를 준비하세요") % [int(rc.get("start_hour", 21.0)), raid_index(day)])
			_announce_new_types(raid_index(day))
		if hour >= float(rc.get("start_hour", 21.0)):
			start_raid()
	if active:
		wave_left -= delta
		elapsed += delta
		if waves_spawned < waves_total and wave_left <= 0.0:
			_begin_wave()
			wave_left = float(rc.get("wave_interval_sec", 40.0))
		if wave_pending > 0:
			_spawn_raider()  # 한 프레임에 한 마리씩(30마리를 한꺼번에 만들면 40ms 넘게 멈췄다)
		if waves_spawned >= waves_total and wave_pending == 0 and alive_raiders() == 0:
			end_raid("survived" if left_early == 0 else "left")
		elif night_raid and not WorldTime.is_night() and hour < 12.0:
			end_raid("dawn")
		elif elapsed > float(rc.get("max_duration_sec", 600.0)):
			end_raid("timeout")
		return
	_update_roaming(delta, day)


# --- 습격 ---

func start_raid() -> void:
	var rc := raid_cfg()
	var k := raid_index(WorldTime.day)
	active = true
	raid_day = WorldTime.day
	warned_day = WorldTime.day
	waves_total = mini(int(rc.get("waves_base", 2)) + (k - 1) * int(rc.get("waves_per_raid", 1)), int(rc.get("waves_max", 6)))
	_gather_band()
	_plan_size = mini(int(rc.get("wave_size_base", 6)) + (k - 1) * int(rc.get("wave_size_per_raid", 3)), int(rc.get("wave_size_max", 30)))
	wave_size = _for_people(_plan_size)
	waves_spawned = 0
	spawned_total = 0
	wave_pending = 0
	final_raid = false
	left_early = 0
	woke = 0
	boss_pending = 0
	boss_waves.clear()
	if rc.has("boss") and k >= int(rc["boss"].get("from_raid", 1)):
		boss_waves.append(waves_total)
	wave_left = 0.0
	elapsed = 0.0
	night_raid = WorldTime.is_night()
	last_result = ""
	EventBus.raid_state_changed.emit("started")
	Players.tell_all(func(_p: Player) -> String: return L.t("습격 시작! 웨이브 %d개, 웨이브마다 %d마리") % [waves_total, wave_size])


## 누가 쓰러졌다 일어났다. 거듭 쓰러지면(사람 수만큼 너그럽게) 막을 힘이 없는 것이니 습격을 끝낸다.
func on_player_woke() -> void:
	if not active or final_raid:
		return
	woke += 1
	if woke >= GIVE_UP * Players.party():
		give_up()


## 막아 내지 못한 습격을 끝낸다: 남은 무리는 흩어진다. 구조대가 왔을 때도 이렇게 끝나, 엔딩 뒤에 이어서 할 때 무리 한가운데서 시작하지 않는다.
func give_up(result := "left") -> void:
	var sp := _spawner()
	if sp != null:
		for z in sp.get_active():
			if z.hunting and not z.is_dead():
				z.deactivate()
	end_raid(result)


## 이번 회차에 처음 나오는 특수 좀비·보스를 예고 때 알려 준다(대처법 한 줄).
func _announce_new_types(k: int) -> void:
	var rc := raid_cfg()
	var first: Dictionary = (rc.get("type_from_raid", {}) as Dictionary).duplicate()
	if rc.has("boss"):
		first[str(rc["boss"]["type"])] = int(rc["boss"].get("from_raid", 1))
	for t: String in first:
		if int(first[t]) == k:
			Players.tell_all(func(_p: Player) -> String: return L.t("새로운 위협 — %s: %s") % [ZombieDB.display_name(t), L.t(str(ZombieDB.get_type(t).get("hint", "")))])


## 웨이브 하나를 시작한다: 만들 수를 정해 두면 프레임마다 한 마리씩 나온다. 정한 수.
func _begin_wave() -> int:
	waves_spawned += 1
	if _spawner() == null or Players.all().is_empty():
		wave_pending = 0
		return 0
	_spawn_fails = 0
	_refresh_band()
	wave_size = _for_people(_plan_size)
	wave_pending = clampi(int(raid_cfg().get("max_alive", 70)) - alive_raiders(), 0, wave_size)
	if boss_waves.has(waves_spawned):
		boss_pending += 1
	wave_pending = maxi(wave_pending, boss_pending)  # 좀비가 가득해도 보스는 나온다
	EventBus.raid_state_changed.emit("wave")
	Players.tell_all(func(_p: Player) -> String: return L.t("웨이브 %d/%d: %d마리가 몰려옵니다") % [waves_spawned, waves_total, wave_pending])
	return wave_pending


## 기다리는 습격 좀비 한 마리를 플레이어 둘레 고리에 만든다(플레이어를 찾아온다). 만들었으면 true.
## 자리를 못 찾으면 다음 프레임에 다시 해 보고, 한 웨이브에서 SPAWN_FAILS_MAX번 실패하면 나머지를 포기한다.
func _spawn_raider() -> bool:
	var sp := _spawner()
	var p := _next_person()
	if sp == null or p == null:
		wave_pending = 0
		return false
	var rc := raid_cfg()
	var k := raid_index(maxi(raid_day, 1))
	var specials_ok := final_raid or k >= int(rc.get("specials_from_raid", 1))
	var type := str(rc["boss"]["type"]) if boss_pending > 0 else _pick(rc.get("mix", {}), specials_ok, FINAL_RAID_INDEX if final_raid else k)
	var z := sp.try_spawn_ring(p.global_position, float(rc.get("spawn_min", 38.0)), float(rc.get("spawn_max", 52.0)), type)
	if z == null:
		_spawn_fails += 1
		if _spawn_fails >= SPAWN_FAILS_MAX:
			wave_pending = 0
		return false
	wave_pending -= 1
	z.hunting = true
	z.go_investigate(p.global_position)
	z.think_left = _rng.randf() * 0.3
	spawned_total += 1
	if boss_pending > 0:
		boss_pending -= 1
		z.scale_health(boss_health_multiplier(k) * PartyScale.of("boss", _band.size()))
		Net.world.sound("boss_roar", z.global_position)
		Players.tell_all(func(_p: Player) -> String: return L.t("땅이 울립니다. %s이 나타났습니다!") % ZombieDB.display_name(type))
	return true


## 보스 체력 배율: 처음 나오는 회차는 1, 그 뒤 회차마다 늘어난다.
func boss_health_multiplier(k: int) -> float:
	var b: Dictionary = raid_cfg().get("boss", {})
	return clampf(1.0 + (k - int(b.get("from_raid", 1))) * float(b.get("health_per_raid", 0.0)), 1.0, float(b.get("health_max", 1.0)))


## 웨이브 하나를 지금 모두 만든다(시험·자체 점검용). 생성한 수.
func spawn_wave() -> int:
	_begin_wave()
	var n := 0
	while wave_pending > 0:
		if _spawn_raider():
			n += 1
	return n


## 섞는 비율대로 종류를 고른다. k = 습격 회차(아직 안 나올 종류는 뺀다).
func _pick(mix: Dictionary, specials_ok: bool, k := FINAL_RAID_INDEX) -> String:
	var from_raid: Dictionary = raid_cfg().get("type_from_raid", {})
	var allowed: Array[String] = []
	var total := 0.0
	for t: String in mix:
		if (not specials_ok and ZombieDB.get_type(t).has("special")) or k < int(from_raid.get(t, 0)) or (ZombieDB.is_nocturnal(t) and not WorldTime.is_night()):
			continue
		allowed.append(t)
		total += float(mix[t])
	var r := _rng.randf() * total
	for t in allowed:
		r -= float(mix[t])
		if r <= 0.0:
			return t
	return "walker"


func alive_raiders() -> int:
	var sp := _spawner()
	if sp == null:
		return 0
	var n := 0
	for z in sp.get_active():
		if z.hunting:
			n += 1
	return n


func end_raid(result: String) -> void:
	if not active:
		return
	active = false
	wave_pending = 0
	boss_pending = 0
	last_result = result
	# 남은 습격 좀비는 평범한 좀비가 된다
	var sp := _spawner()
	if sp != null:
		for z in sp.get_active():
			z.hunting = false
	EventBus.raid_state_changed.emit("ended")
	if result == "survived":
		Players.tell_all(func(_p: Player) -> String: return L.t("습격을 모두 막아냈습니다!"))
	elif result == "dawn":
		Players.tell_all(func(_p: Player) -> String: return L.t("날이 밝아 습격이 끝났습니다"))
	else:
		Players.tell_all(func(_p: Player) -> String: return L.t("습격 무리가 물러갔습니다"))


## 최종 목표의 마지막 습격(구조 신호를 들은 무리): 웨이브 수·크기를 정해서 지금 시작한다.
## 이미 습격 중이면 남은 웨이브에 더한다. 날이 밝아도 끝나지 않는다. with_boss = 보스가 나올 웨이브 번호들(이 무리 안에서 1부터).
func start_final_raid(waves: int, size: int, with_boss: Array = []) -> void:
	final_raid = true
	_gather_band()
	if active:
		for w: Variant in with_boss:
			boss_waves.append(waves_total + int(w))
		waves_total += maxi(0, waves)
		_plan_size = maxi(_plan_size, size)
		wave_size = _for_people(_plan_size)
		Players.tell_all(func(_p: Player) -> String: return L.t("구조 신호를 들은 무리가 습격에 합류합니다! 웨이브 %d개 추가") % waves)
		return
	active = true
	raid_day = WorldTime.day
	warned_day = WorldTime.day
	boss_pending = 0
	boss_waves.clear()
	for w: Variant in with_boss:
		boss_waves.append(int(w))
	waves_total = maxi(1, waves)
	_plan_size = maxi(1, size)
	wave_size = _for_people(_plan_size)
	waves_spawned = 0
	spawned_total = 0
	wave_pending = 0
	wave_left = 0.0
	elapsed = 0.0
	night_raid = false
	last_result = ""
	EventBus.raid_state_changed.emit("started")
	Players.tell_all(func(_p: Player) -> String: return L.t("구조 신호를 듣고 좀비 무리가 몰려옵니다! 웨이브 %d개, 웨이브마다 %d마리") % [waves_total, wave_size])


## 시험·디버그용: 지금 습격 시작(F7, DevMode가 켜졌을 때만). 이미 진행 중이면 무시.
func start_raid_now() -> void:
	if active:
		return
	raid_day = 0
	start_raid()


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("debug_raid") and DevMode.enabled():
		start_raid_now()
		get_viewport().set_input_as_handled()


# --- 떠도는 호드 ---

func _update_roaming(delta: float, day: int) -> void:
	if not WorldTime.is_night():
		return
	# 밤이 시작된 날(자정 전이면 오늘, 뒤면 어제)을 기준으로 하룻밤에 한 번 정한다
	var night_of := day if WorldTime.hour >= 12.0 else day - 1
	if roam_day != night_of:
		roam_day = night_of
		var r := RandomNumberGenerator.new()
		r.seed = hash(night_of * 7919 + 17)
		roam_left = r.randf_range(30.0, 240.0) if r.randf() < float(roam_cfg().get("chance_per_night", 0.4)) else -1.0
	if roam_left < 0.0 or is_raid_day(night_of):
		return
	roam_left -= delta
	if roam_left <= 0.0:
		roam_left = -1.0
		spawn_roaming_horde()


## 떠도는 무리: 멀리서 생겨 플레이어 근처의 한 지점을 향해 지나간다(보면 쫓아옴). 생성한 수.
func spawn_roaming_horde() -> int:
	var sp := _spawner()
	var p := _next_person()
	if sp == null or p == null:
		return 0
	var rc := roam_cfg()
	var size := _rng.randi_range(int(rc.get("size_min", 5)), int(rc.get("size_max", 9)))
	size = roundi(size * PartyScale.of("horde", PartyScale.near(p.global_position)))
	var off := float(rc.get("pass_offset", 12.0))
	var target := p.global_position + Vector3(_rng.randf_range(-off, off), 0, _rng.randf_range(-off, off))
	var d := float(rc.get("spawn_distance", 55.0))
	var a := _rng.randf() * TAU
	var origin := p.global_position + Vector3(cos(a), 0, sin(a)) * d
	var n := 0
	for i in size:
		var z := sp.try_spawn_ring(origin, 0.5, 6.0, _pick(rc.get("mix", {}), true))
		if z == null:
			continue
		z.go_investigate(target)
		n += 1
	roams_spawned += 1
	if n > 0:
		Players.tell_near(p.global_position, func(_p: Player) -> String: return L.t("멀리서 무리 지은 좀비 소리가 들립니다"))
	return n


# --- 기지 공격 알림 ---

func _on_structure_damaged(piece: Node, _amount: float) -> void:
	if _attack_notice_left > 0.0 or not is_instance_valid(piece):
		return
	_attack_notice_left = ATTACK_NOTICE_SEC
	Players.tell_all(func(_p: Player) -> String: return L.t("기지가 공격받고 있습니다: %s") % (piece.display_name() if piece.has_method("display_name") else L.t("건축물")))


## HUD 시계 줄에 붙일 문구.
func hud_text() -> String:
	if active:
		return L.t("  · 습격 웨이브 %d/%d · 남은 습격 좀비 %d") % [waves_spawned, waves_total, _shown_left if Net.is_guest() else alive_raiders()]
	if warned_day == WorldTime.day and is_raid_day(WorldTime.day) and raid_day != WorldTime.day:
		return L.t("  · 오늘 밤 습격")
	return ""


# --- 함께 하기(NetFight) ---

## 손님에게 알릴 진행: [습격 중, 몇 번째 웨이브, 모두 몇 웨이브, 예고한 날, 습격한 날, 남은 습격 좀비].
func short_state() -> Array:
	return [active, waves_spawned, waves_total, warned_day, raid_day, alive_raiders() if active else 0]


## 손님의 화면: 방장이 알려 준 대로. 나팔 소리와 음악이 같은 신호로 나온다.
func follow(s: Array) -> void:
	var step := ""
	if s[0] != active:
		step = "started" if s[0] else "ended"
	elif s[0] and s[1] > waves_spawned:
		step = "wave"
	elif s[3] > warned_day and not s[0]:
		step = "warning"
	active = s[0]
	waves_spawned = s[1]
	waves_total = s[2]
	warned_day = s[3]
	raid_day = s[4]
	_shown_left = s[5]
	if step != "":
		EventBus.raid_state_changed.emit(step)


# --- 저장 ---

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {
		"active": active, "raid_day": raid_day, "warned_day": warned_day, "waves_total": waves_total,
		"waves_spawned": waves_spawned, "wave_size": _plan_size, "wave_left": wave_left, "wave_pending": wave_pending, "spawned_total": spawned_total,
		"roam_day": roam_day, "roam_left": roam_left, "elapsed": elapsed, "night_raid": night_raid,
		"boss_waves": boss_waves.duplicate(), "boss_pending": boss_pending, "final_raid": final_raid,
	}


func load_state(d: Dictionary) -> void:
	active = bool(d.get("active", false))
	raid_day = int(d.get("raid_day", 0))
	warned_day = int(d.get("warned_day", 0))
	waves_total = maxi(0, int(d.get("waves_total", 0)))
	waves_spawned = clampi(int(d.get("waves_spawned", 0)), 0, waves_total)
	_plan_size = maxi(0, int(d.get("wave_size", 0)))
	wave_size = _plan_size
	wave_left = float(d.get("wave_left", 0.0))
	wave_pending = clampi(int(d.get("wave_pending", 0)), 0, int(raid_cfg().get("max_alive", 70)))
	boss_pending = maxi(0, int(d.get("boss_pending", 0)))
	boss_waves.clear()
	for w: Variant in d.get("boss_waves", []):
		boss_waves.append(int(w))
	final_raid = bool(d.get("final_raid", false))
	spawned_total = int(d.get("spawned_total", 0))
	roam_day = int(d.get("roam_day", 0))
	roam_left = float(d.get("roam_left", -1.0))
	elapsed = float(d.get("elapsed", 0.0))
	night_raid = bool(d.get("night_raid", true))
