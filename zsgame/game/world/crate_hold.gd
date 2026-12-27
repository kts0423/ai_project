## 잠긴 상자 하나를 지키는 일(화물선, 대형 시추대): 잠금을 풀기 시작하면 경보가 되풀이되고, 정한 때마다 그 장소의 지원 병력을 부른다.
## 지원 병력은 guards 가운데 "wave"가 적힌 자리들로, 불린 차례까지만 ScientistSystem이 세운다. 닫힌 방(CrewShutter)도 이때 열린다.
class_name CrateHold
extends RefCounted

const ALARM_EVERY := 6.0

## 장소 id -> 지금까지 부른 차례 수
static var called: Dictionary = {}

var site := ""
var cfg: Dictionary = {}
## 남은 시간(초). -1 = 아직 시작하지 않음, 0 = 열림
var left := -1.0
var crate: LockedCrate
## 상자의 저장 상태
var box: Dictionary = {}
## 다 연 날(일 단위, 시각 포함). 안 열었으면 -1
var opened_at := -1.0
var _alarm := 0.0


func _init(p_site: String, p_cfg: Dictionary) -> void:
	site = p_site
	cfg = p_cfg


static func waves_called(id: String) -> int:
	return int(called.get(id, 0))


func start_unlock() -> bool:
	if left >= 0.0:
		return false
	left = float(cfg["unlock_sec"])
	_alarm = 0.0
	Players.tell_all(func(_p: Player) -> String: return L.t("잠금을 푸는 데 %d초가 걸립니다. 버티세요!") % int(left))
	return true


func is_running() -> bool:
	return left > 0.0


## 잠금이 도는 동안 매 프레임. at = 상자 자리(월드).
func run(tree: SceneTree, at: Vector3, delta: float) -> void:
	if left <= 0.0:
		return
	if Net.is_guest():
		left = maxf(left - delta, 0.1)
		if is_instance_valid(crate):
			crate.unlock_left = left
		_note_calls(false)
		return
	left = maxf(left - delta, 0.0)
	if is_instance_valid(crate):
		crate.unlock_left = left
	_note_calls(true)
	_alarm -= delta
	if _alarm <= 0.0:
		_alarm = ALARM_EVERY
		Net.world.sound("klaxon", at + Vector3.UP * 1.5)
		EventBus.noise_emitted.emit(at, float(cfg["noise"]))
		var player := Players.nearest(at)
		var sc := ScientistSystem.find(tree)
		var q: ScientistSquad = sc.squads.get(site) if sc != null else null
		if q != null and not q.contact and player != null and player.global_position.distance_to(at) < 70.0:
			sc.alarm(site, player.global_position)
	if left <= 0.0:
		opened_at = FacilitySystem.now_days()
		Net.world.sound("card_ok", at + Vector3.UP)
		Players.tell_all(func(_p: Player) -> String: return L.t("잠금이 풀렸습니다"))


func _note_calls(tell: bool) -> void:
	var passed := float(cfg["unlock_sec"]) - left if left >= 0.0 else -1.0
	var n := 0
	for sec: float in cfg["calls"]:
		n += int(passed >= sec)
	if n == waves_called(site):
		return
	called[site] = n
	if tell:
		Players.tell_all(func(_p: Player) -> String: return L.t("경보를 듣고 지원 병력이 나옵니다"))
	EventBus.facility_power_changed.emit(site, "")  # 닫힌 방의 셔터


func place(parent: Node3D, at: Vector3, yaw: float, id: String, seed_v: int) -> void:
	crate = LockedCrate.new()
	crate.kind = str(cfg["box"])
	crate.node_id = id
	crate.loot_seed = seed_v
	crate.keeper = self
	crate.unlock_left = left
	crate.position = at
	crate.rotation.y = yaw
	if not box.is_empty():
		crate.preset_state(box)
	parent.add_child(crate)
	crate.contents_changed.connect(func(c: LootContainer) -> void:
		if c.searched:
			box = c.save_state())


func remove_crate() -> void:
	if is_instance_valid(crate):
		crate.queue_free()
	crate = null


## 처음 상태로(새 물자가 들어옴).
func reset() -> void:
	remove_crate()
	left = -1.0
	box = {}
	opened_at = -1.0
	called.erase(site)
	EventBus.facility_power_changed.emit(site, "")


func is_emptied() -> bool:
	return bool(box.get("searched", false)) and (box.get("items", []) as Array).is_empty()


func save_state() -> Dictionary:
	return {"left": left, "box": box.duplicate(true), "opened": opened_at}


func load_state(d: Dictionary) -> void:
	left = clampf(float(d.get("left", -1.0)), -1.0, float(cfg["unlock_sec"]))
	box = d["box"] if d.get("box") is Dictionary else {}
	opened_at = float(d.get("opened", -1.0))
	called.erase(site)
	_note_calls(false)


## 방장이 알려 준 상태로(NetSites). 새 물자가 들어왔으면 상자도 새로 놓는다.
func follow(d: Dictionary) -> void:
	if not box.is_empty() and (d.get("box", {}) as Dictionary).is_empty():
		remove_crate()
	load_state(d)
	EventBus.facility_power_changed.emit(site, "")
	if is_instance_valid(crate):
		crate.unlock_left = left
		crate.follow(box)
