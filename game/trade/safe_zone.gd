## 안전 구역(열린 월드의 "SafeZone" 노드, 저장됨): 시설 데이터에 "safe"가 있는 곳(안전 거점).
## 경비나 상인·자판기를 공격하면 HOSTILE_SEC 동안 적대 상태가 되어 경비가 쏘고 아무도 거래해 주지 않는다. 쓰러지면 풀린다.
## 사람마다 따로 센다: 한 사람이 쏘아도 다른 사람은 그대로 거래한다.
class_name SafeZone
extends Node

const GROUP := "safe_zone"
const PERSIST_KEY := "safe_zone"
const HOSTILE_SEC := 300.0
const TICK := 0.25
## 담장 밖으로 이만큼까지 안전 구역으로 친다(정문 앞 경비 자리)
const GROW := 6.0

const MINE := 0  # 이 화면의 사람의 열쇠(몸이 아직 없을 때 불러온 값도 여기에)

var _hostile := {}  # 사람(_key) -> 적대 상태가 남은 시간
var _inside := {}  # 지금 안에 있는 사람(_key)
## 이 화면의 사람 것(화면 표시와 저장)
var hostile_left: float:
	get:
		return _hostile.get(MINE, 0.0)
	set(v):
		_hostile[MINE] = v
var inside: bool:
	get:
		return _inside.has(MINE)
var _left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	EventBus.person_died.connect(func(p: Player) -> void: _hostile.erase(_key(p)))


static func find(tree: SceneTree) -> SafeZone:
	return tree.get_first_node_in_group(GROUP) as SafeZone


static func _key(p: Player) -> int:
	return MINE if p == null or p.is_local else p.get_instance_id()


## 이 사람이 경비의 적인가
static func is_hostile(p: Player) -> bool:
	var z := find(Engine.get_main_loop())
	return z != null and float(z._hostile.get(_key(p), 0.0)) > 0.0


## 월드 점이 안전 구역 땅 위인가(지하철역·터널은 아님).
static func covers(gen: TerrainGen, p: Vector3) -> bool:
	if gen == null:
		return false
	var f := gen.atlas.facility_at(p.x, p.z, GROW)
	return not f.is_empty() and bool(f["def"].get("safe", false)) and p.y > float(f["pad_h"]) - 2.5


func _physics_process(delta: float) -> void:
	if Net.is_guest():  # 알리는 것은 방장이 한다
		var gen := Net.chunks().gen if Net.chunks() != null else null
		hostile_left = maxf(0.0, hostile_left - delta)
		_inside = {MINE: true} if covers(gen, Players.me().global_position) else {}
		return
	for p in Players.all():
		var left: float = _hostile.get(_key(p), 0.0)
		if left > 0.0:
			_hostile[_key(p)] = maxf(0.0, left - delta)
			if left <= delta:
				p.tell_with(func(_p: Player) -> String: return L.t("적대 상태가 풀렸습니다. 거점에서 다시 거래할 수 있습니다"))
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var now := {}
	for p in Players.all():
		if cm == null or not covers(cm.gen, p.global_position):
			continue
		now[_key(p)] = true
		if not _inside.has(_key(p)) and not is_hostile(p):
			p.tell_with(func(_p: Player) -> String: return L.t("안전 구역에 들어왔습니다. 경비나 상인을 공격하면 쫓겨납니다"))
	_inside = now


func left_of(p: Player) -> float:
	return float(_hostile.get(_key(p), 0.0))


## who가 거점 사람이나 자판기를 공격했다(null = 이 화면의 사람). 시간은 처음부터 다시 센다.
func offend(who: Player = null) -> void:
	if who == null:
		who = Players.me()
	if who != null and not is_hostile(who):
		who.tell(L.t("적대 상태: %d분 동안 경비가 공격하고 거래할 수 없습니다") % int(HOSTILE_SEC / 60.0))
		who.hear("radio_alert")
	_hostile[_key(who)] = HOSTILE_SEC


## 화면 위에 뜨는 글("" = 숨김).
func hud_text() -> String:
	if hostile_left > 0.0:
		var s := ceili(hostile_left)
		return L.t("적대 상태 %d:%02d") % [s / 60, s % 60]
	return L.t("안전 구역") if inside else ""


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"hostile": hostile_left}


## 안전 구역이 없던 때(v0.53 이전)의 저장.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	hostile_left = clampf(float(d.get("hostile", 0.0)), 0.0, HOSTILE_SEC)
	_inside.clear()
	_left = 0.0
