## 발전소 조작 장치: 석탄 투입구(hopper, 숯을 넣음), 보일러 밸브(valve), 시동 조작대(lever).
## 준비(투입구·밸브)를 모두 마친 뒤 조작대를 쓰면 시동이 걸린다. 상태는 FacilitySystem이 맡는다.
class_name FacilityDevice
extends StaticBody3D

const SIZES := {"hopper": Vector3(1.0, 1.3, 0.6), "valve": Vector3(1.0, 1.4, 0.5), "lever": Vector3(0.8, 0.5, 0.5)}
const RED := Color(0.62, 0.14, 0.1)

var facility := ""
var kind := "valve"
var step := ""
var _moving: Node3D  # 밸브 바퀴·레버 손잡이
var _lamp: MeshInstance3D


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	kind = str(spec["device"])
	step = str(spec["step"])


func _ready() -> void:
	name = "Device_" + kind
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 0
	var size: Vector3 = SIZES[kind]
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = size
	cs.shape = b
	cs.position.y = size.y * 0.5
	add_child(cs)
	_build_look()
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func _build_look() -> void:
	var steel := SurfaceMaterials.get_material("steel_plate")
	var dark := SurfaceMaterials.get_material("steel_frame")
	var red := FacilityNodes.lamp_material(RED, 0.0)
	var yellow := FacilityNodes.lamp_material(Color(0.95, 0.72, 0.15), 0.0)
	_moving = Node3D.new()
	add_child(_moving)
	var lamp_at := Vector3.ZERO
	match kind:
		"hopper":  # 조작함과 손잡이
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.8, 0.12), Vector3(0, 0.4, 0), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.56, 0.3), Vector3(0, 0.98, 0), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.7, 0.1, 0.02), Vector3(0, 1.17, 0.16), yellow))
			_moving.position = Vector3(-0.18, 0.92, 0.18)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.26, 0.05), Vector3(0, 0.08, 0.04), red))
			lamp_at = Vector3(0.2, 0.95, 0.17)
		"valve":  # 관에 달린 붉은 바퀴
			add_child(FacilityNodes.box_mesh(Vector3(0.34, 1.4, 0.34), Vector3(0, 0.7, -0.08), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.12, 0.3), Vector3(0, 1.05, 0.16), dark))
			_moving.position = Vector3(0, 1.05, 0.32)
			var ring := TorusMesh.new()
			ring.inner_radius = 0.24
			ring.outer_radius = 0.31
			ring.rings = 18
			ring.ring_segments = 6
			var mi := MeshInstance3D.new()
			mi.mesh = ring
			mi.rotation.x = PI * 0.5
			mi.material_override = red
			_moving.add_child(mi)
			for a: float in [0.0, PI / 3.0, PI * 2.0 / 3.0]:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.52, 0.045, 0.045), Vector3.ZERO, red, Basis(Vector3.BACK, a)))
			lamp_at = Vector3(0.0, 1.36, 0.1)
		"lever":
			add_child(FacilityNodes.box_mesh(Vector3(0.5, 0.14, 0.34), Vector3(0, 0.07, 0), dark))
			_moving.position = Vector3(0, 0.12, 0)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.36, 0.05), Vector3(0, 0.18, 0), steel))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.24, 0.08, 0.08), Vector3(0, 0.38, 0), red))
			lamp_at = Vector3(0.18, 0.16, 0.12)
	_lamp = FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.05), lamp_at, null)
	add_child(_lamp)


func _sys() -> FacilitySystem:
	return FacilitySystem.find(get_tree()) if is_inside_tree() else null


## 이 장치가 할 일이 끝났는지(조작대는 시동이 걸렸는지).
func is_done() -> bool:
	var sys := _sys()
	if sys == null:
		return false
	return sys.power(facility) != FacilitySystem.POWER_OFF or (kind != "lever" and sys.has_step(facility, step))


func refresh() -> void:
	var done := is_done()
	_lamp.material_override = FacilityNodes.lamp_material(Color(0.2, 1.0, 0.3) if done else Color(1.0, 0.15, 0.1), 2.5)
	match kind:
		"hopper":
			_moving.rotation.x = 0.9 if done else 0.0
		"valve":
			_moving.rotation.z = 2.1 if done else 0.0
		"lever":
			_moving.rotation.x = -0.6 if done else 0.6


func can_interact() -> bool:
	return not is_done()


func get_interaction_prompt() -> String:
	var sys := _sys()
	if sys == null:
		return ""
	if kind == "lever":
		var left := sys.missing_steps(facility)
		if not left.is_empty():
			return L.t("시동 준비가 덜 됨: %s") % ", ".join(left.map(func(s: Dictionary) -> String: return L.t(str(s["name"]))))
		return L.t("[E] 발전소 시동 걸기")
	if kind == "hopper":
		var needs := sys.step_needs(facility, step)
		return L.t("[E] 석탄 투입구에 연료 넣기 (%s)") % ", ".join(needs.keys().map(func(id: String) -> String: return "%s %d" % [ItemDB.get_display_name(id), int(needs[id])]))
	return L.t("[E] 보일러 증기 밸브 열기")


func interact(player: Node) -> void:
	GameCommands.request_use_device(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h: Vector3 = SIZES[kind] * 0.5
	return global_transform * Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, h.y * 2.0), clampf(local.z, -h.z, h.z))
