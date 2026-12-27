## 승강장의 열차 호출기. 누르면 열차가 가까운 쪽으로 돌아 이 역에 선다.
class_name MetroCall
extends StaticBody3D

const SIZE := Vector3(0.6, 1.6, 0.5)

var station := ""
var _lamp: MeshInstance3D
var _shown := ""


func _ready() -> void:
	name = "MetroCall"
	add_to_group("no_build")
	add_to_group(NetAsks.SITE_PARTS)
	collision_layer = 1 | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)
	var steel := SurfaceMaterials.get_material("steel_plate")
	var dark := SurfaceMaterials.get_material("steel_frame")
	add_child(FacilityNodes.box_mesh(Vector3(0.16, 1.1, 0.16), Vector3(0, 0.55, -0.05), dark))
	add_child(FacilityNodes.box_mesh(Vector3(0.52, 0.5, 0.26), Vector3(0, 1.32, 0), steel))
	add_child(FacilityNodes.box_mesh(Vector3(0.44, 0.07, 0.02), Vector3(0, 1.5, 0.135), FacilityNodes.lamp_material(Color(0.95, 0.72, 0.15), 0.0)))
	add_child(FacilityNodes.box_mesh(Vector3(0.16, 0.16, 0.05), Vector3(-0.1, 1.28, 0.14), FacilityNodes.lamp_material(Color(0.62, 0.14, 0.1), 0.4)))
	_lamp = FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.04), Vector3(0.14, 1.28, 0.14), null)
	add_child(_lamp)
	_process(0.0)


func _sys() -> MetroSystem:
	return MetroSystem.find(get_tree()) if is_inside_tree() else null


## 초록 = 열차가 서 있음, 노랑 = 오는 중, 빨강 = 없음.
func _process(_delta: float) -> void:
	var sys := _sys()
	var now := sys.call_state(station) if sys != null else ""
	if now == _shown and _lamp.material_override != null:
		return
	_shown = now
	_lamp.material_override = FacilityNodes.lamp_material({"here": Color(0.2, 1.0, 0.3), "coming": Color(1.0, 0.75, 0.15)}.get(now, Color(1.0, 0.15, 0.1)), 2.5)


func get_interaction_prompt() -> String:
	var sys := _sys()
	if sys == null:
		return ""
	match sys.call_state(station):
		"here": return L.t("열차가 서 있습니다")
		"coming": return L.t("열차가 오는 중 (%dm 남음)") % roundi(sys.distance_to(station))
		"busy": return L.t("열차가 다른 곳으로 가는 중")
	var need := sys.call_cost(station)
	if need <= 0:
		return "[E] " + L.t("열차 부르기")
	return "[E] %s (%s %d)" % [L.t("열차 부르기"), ItemDB.get_display_name(sys.fuel_item()), need]


func interact(player: Node) -> void:
	GameCommands.sites.request_call_train(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h := SIZE * 0.5
	return global_transform * Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, SIZE.y), clampf(local.z, -h.z, h.z))
