## 마을의 손 펌프: 건물 앞마당에 하나씩 있어, 강이 먼 섬에서도 깨끗한 땅속 물을 마실 수 있다(배탈이 나지 않음).
class_name WaterPump
extends StaticBody3D

const SIZE := Vector3(0.7, 1.35, 0.9)
const GROUP := "water_pumps"
const STROKE := 0.55  # 손잡이를 한 번 젓는 시간(초)

var _lever: Node3D
var _stream: MeshInstance3D
var _left := 0.0


func _ready() -> void:
	name = "WaterPump"
	add_to_group(GROUP)
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)
	var iron := SurfaceMaterials.get_material("steel_plate")
	var dark := SurfaceMaterials.get_material("steel_frame")
	add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.14, 1.1), Vector3(0, 0.05, 0.1), SurfaceMaterials.get_material("concrete_floor")))
	_tube(0.075, 0.075, 0.82, Transform3D(Basis(), Vector3(0, 0.5, -0.12)), iron)
	_tube(0.13, 0.13, 0.05, Transform3D(Basis(), Vector3(0, 0.15, -0.12)), dark)
	_tube(0.115, 0.095, 0.3, Transform3D(Basis(), Vector3(0, 1.0, -0.12)), iron)
	_tube(0.03, 0.115, 0.07, Transform3D(Basis(), Vector3(0, 1.185, -0.12)), dark)
	var out := Basis(Vector3.RIGHT, 1.25)  # 앞(+Z)으로 내민 주둥이
	_tube(0.035, 0.04, 0.3, Transform3D(out, Vector3(0, 0.9, 0.1)), iron)
	_tube(0.036, 0.034, 0.1, Transform3D(Basis(), Vector3(0, 0.82, 0.24)), iron)
	_tube(0.16, 0.13, 0.24, Transform3D(Basis(), Vector3(0, 0.24, 0.26)), dark)  # 물통
	var water := FacilityNodes.lamp_material(Color(0.16, 0.24, 0.27), 0.0)
	_tube(0.145, 0.145, 0.01, Transform3D(Basis(), Vector3(0, 0.345, 0.26)), water)
	_stream = _tube(0.014, 0.01, 0.44, Transform3D(Basis(), Vector3(0, 0.56, 0.24)), FacilityNodes.lamp_material(Color(0.6, 0.72, 0.78), 0.0))
	_stream.visible = false
	_lever = Node3D.new()
	_lever.position = Vector3(0, 1.2, -0.12)
	add_child(_lever)
	_lever.add_child(FacilityNodes.box_mesh(Vector3(0.03, 0.04, 0.62), Vector3(0, 0, -0.25), dark))
	_lever.rotation.x = 0.55
	set_process(false)


func _tube(top: float, bottom: float, h: float, xf: Transform3D, mat: Material) -> MeshInstance3D:
	var c := CylinderMesh.new()
	c.top_radius = top
	c.bottom_radius = bottom
	c.height = h
	c.radial_segments = 14
	c.rings = 1
	var mi := MeshInstance3D.new()
	mi.mesh = c
	mi.transform = xf
	mi.material_override = mat
	mi.visibility_range_end = 90.0
	add_child(mi)
	return mi


func _process(delta: float) -> void:
	_left = maxf(0.0, _left - delta)
	_lever.rotation.x = 0.55 - sin((1.0 - _left / STROKE) * PI) * 0.75
	_stream.visible = _left > 0.0
	if _left <= 0.0:
		set_process(false)


## 손잡이를 한 번 젓고 물이 나온다.
func pump() -> void:
	_left = STROKE
	set_process(true)


func can_interact() -> bool:
	return true


func get_interaction_prompt() -> String:
	return L.t("[E] 펌프로 물 마시기")


func interact(player: Node) -> void:
	GameCommands.gather.request_drink_pump(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	return global_transform * Vector3(clampf(local.x, -SIZE.x * 0.5, SIZE.x * 0.5), clampf(local.y, 0.0, SIZE.y), clampf(local.z, -SIZE.z * 0.5, SIZE.z * 0.5))
