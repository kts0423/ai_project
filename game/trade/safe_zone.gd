## 안전 구역(열린 월드의 "SafeZone" 노드, 저장됨): 시설 데이터에 "safe"가 있는 곳(안전 거점).
## 경비나 상인·자판기를 공격하면 HOSTILE_SEC 동안 적대 상태가 되어 경비가 쏘고 아무도 거래해 주지 않는다. 쓰러지면 풀린다.
class_name SafeZone
extends Node

const GROUP := "safe_zone"
const PERSIST_KEY := "safe_zone"
const HOSTILE_SEC := 300.0
const TICK := 0.25
## 담장 밖으로 이만큼까지 안전 구역으로 친다(정문 앞 경비 자리)
const GROW := 6.0

var hostile_left := 0.0
## 플레이어가 지금 안에 있는가
var inside := false
var _left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	EventBus.player_died.connect(func() -> void: hostile_left = 0.0)


static func find(tree: SceneTree) -> SafeZone:
	return tree.get_first_node_in_group(GROUP) as SafeZone


## 플레이어가 경비의 적인가
static func is_hostile(tree: SceneTree) -> bool:
	var z := find(tree)
	return z != null and z.hostile_left > 0.0


## 월드 점이 안전 구역 땅 위인가(지하철역·터널은 아님).
static func covers(gen: TerrainGen, p: Vector3) -> bool:
	if gen == null:
		return false
	var f := gen.atlas.facility_at(p.x, p.z, GROW)
	return not f.is_empty() and bool(f["def"].get("safe", false)) and p.y > float(f["pad_h"]) - 2.5


func _physics_process(delta: float) -> void:
	if hostile_left > 0.0:
		hostile_left = maxf(0.0, hostile_left - delta)
		if hostile_left <= 0.0:
			EventBus.notification.emit(L.t("적대 상태가 풀렸습니다. 거점에서 다시 거래할 수 있습니다"))
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var p := get_tree().get_first_node_in_group("player") as Player
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var now := p != null and cm != null and covers(cm.gen, p.global_position)
	if now and not inside and hostile_left <= 0.0:
		EventBus.notification.emit(L.t("안전 구역에 들어왔습니다. 경비나 상인을 공격하면 쫓겨납니다"))
	inside = now


## 플레이어가 거점 사람이나 자판기를 공격했다. 시간은 처음부터 다시 센다.
func offend() -> void:
	if hostile_left <= 0.0:
		EventBus.notification.emit(L.t("적대 상태: %d분 동안 경비가 공격하고 거래할 수 없습니다") % int(HOSTILE_SEC / 60.0))
		Sfx.play_ui("radio_alert")
	hostile_left = HOSTILE_SEC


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
	inside = false
	_left = 0.0
