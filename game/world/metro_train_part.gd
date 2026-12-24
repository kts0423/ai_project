## 열차에서 손으로 다루는 곳: 조작대(controls, 몰기), 화구(firebox, 숯 넣기), 선로 쪽 발판(step, 올라타기).
class_name MetroTrainPart
extends StaticBody3D

var kind := "controls"
var way := 1.0  # controls: 이 조작대를 잡으면 앞이 되는 쪽(1 = 노선의 앞), step: 열차의 어느 쪽인지
var _size := Vector3.ONE


func setup(k: String, size: Vector3, end: float) -> void:
	kind = k
	_size = size
	way = -end if k == "controls" else end


func _ready() -> void:
	name = "Part_" + kind
	add_to_group("no_build")
	collision_layer = 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = _size
	cs.shape = b
	cs.position.y = _size.y * 0.5
	add_child(cs)
	if kind == "controls":
		var dark := SurfaceMaterials.get_material("steel_frame")
		var red := FacilityNodes.lamp_material(FacilityDevice.RED, 0.0)
		var slant := Basis(Vector3.RIGHT, way * 0.45)
		add_child(FacilityNodes.box_mesh(Vector3(0.9, 0.86, 0.26), Vector3(0, 0.43, 0), dark))
		add_child(FacilityNodes.box_mesh(Vector3(0.96, 0.06, 0.36), Vector3(0, 0.9, 0), SurfaceMaterials.get_material("steel_plate"), slant))
		add_child(FacilityNodes.box_mesh(Vector3(0.04, 0.26, 0.04), Vector3(0.28, 1.03, way * 0.06), dark))
		add_child(FacilityNodes.box_mesh(Vector3(0.09, 0.07, 0.07), Vector3(0.28, 1.18, way * 0.06), red))
		for x: float in [-0.3, -0.1]:
			add_child(FacilityNodes.box_mesh(Vector3(0.13, 0.02, 0.13), Vector3(x, 0.94, 0), FacilityNodes.lamp_material(Color(0.85, 0.8, 0.62), 0.6), slant))


func _sys() -> MetroSystem:
	return MetroSystem.find(get_tree()) if is_inside_tree() else null


func can_interact() -> bool:
	var sys := _sys()
	if sys == null or sys.driver != null:
		return false
	if kind == "step":  # 승강장이나 열차 안에서는 필요 없다
		var p := get_tree().get_first_node_in_group("player") as Node3D
		return p != null and p.global_position.y < sys.train.global_position.y + MetroTrain.FLOOR_Y - 0.3
	return kind != "firebox" or sys.room_for_fuel() > 0


func get_interaction_prompt() -> String:
	var sys := _sys()
	if sys == null:
		return ""
	match kind:
		"step": return "[E] " + L.t("열차에 올라타기")
		"firebox": return "[E] " + L.t("%s 넣기 (%d/%d)") % [ItemDB.get_display_name(sys.fuel_item()), floori(sys.fuel), sys.tank()]
	if not sys.has_power():
		return L.t("연료가 없습니다. 화구에 %s을 넣으세요") % ItemDB.get_display_name(sys.fuel_item())
	return "[E] " + L.t("열차 몰기")


func interact(player: Node) -> void:
	GameCommands.sites.request_use_train(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h := _size * 0.5
	return global_transform * Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, _size.y), clampf(local.z, -h.z, h.z))
