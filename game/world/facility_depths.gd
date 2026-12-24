## 지하 한 층을 보일지 정한다: 그 층 안에 있거나, 뚫린 계단 곁이거나, 아니면 숨긴다(땅 위에서는 그릴 필요가 없음).
## 충돌은 그대로라 좀비는 숨은 층에서도 걸어 다닌다.
class_name FacilityDepths
extends Node3D

const CHECK_SEC := 0.15
const NEAR_OPENING := 16.0
const LAYER_GAP := 0.4
## 시설 id 대신 이 값이면 지하철 터널 조각
const TUNNEL := "tunnel"

var level := 0
var facility := ""
var _left := 0.0


func setup(spec: Dictionary) -> void:
	level = int(spec["level"])
	facility = str(spec.get("facility", ""))


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	update_now()


func _process(delta: float) -> void:
	_left -= delta
	if _left <= 0.0:
		_left = CHECK_SEC
		update_now()


func update_now() -> void:
	var cam := get_viewport().get_camera_3d() if is_inside_tree() else null
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if is_inside_tree() else null
	if cam == null or cm == null:
		return
	var show := false
	if facility == TUNNEL:
		show = MetroMap.sees_tracks(cm.gen, cam.global_position)
	else:
		var f := cm.gen.atlas.built_site(facility)
		if f.is_empty():
			return
		show = CaveGen.is_seen(f, cam.global_position) if CaveGen.is_cave(f) else is_seen(f, level, cam.global_position)
		if f.has("metro") and level == (f["under"]["levels"] as Array).size() - 1:  # 승강장은 터널에서도 보인다
			show = show or MetroMap.sees_tracks(cm.gen, cam.global_position)
	(get_parent() as Node3D).visible = show


static func is_seen(f: Dictionary, index: int, eye: Vector3) -> bool:
	var levels: Array = f["under"]["levels"]
	var lv: Dictionary = levels[index]
	var local := FacilityGen.to_local(f, Vector2(eye.x, eye.z))
	var y := eye.y - float(f["pad_h"])
	var top := float(levels[index - 1]["y"]) if index > 0 else 0.0
	if y > float(lv["y"]) - LAYER_GAP and y < top + LAYER_GAP and (lv["rect"] as Rect2).grow(3.0).has_point(local):
		return true
	if y > top + 7.0:
		return false
	for o: Vector2 in lv["openings"]:
		if o.distance_to(local) < NEAR_OPENING:
			return true
	return false
