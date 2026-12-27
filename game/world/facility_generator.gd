## 시설의 비상 발전기: 수리 도구로 고쳐 시동을 건다(FacilitySystem이 상태를 맡음). 돌면 소리와 불빛이 난다.
class_name FacilityGenerator
extends StaticBody3D

const SIZE := Vector3(2.2, 1.35, 1.0)

var facility := ""
var _lamp: MeshInstance3D
var _light: OmniLight3D
var _loop: AudioStreamPlayer3D
var _state := ""
var _works := true  # 이 시설을 돌리는 발전기인가(아니면 장식)


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))


func _ready() -> void:
	name = "Generator"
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
	_build_look()
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func _build_look() -> void:
	var olive := FacilityNodes.lamp_material(Color(0.36, 0.4, 0.26), 0.0)
	var dark := SurfaceMaterials.get_material("steel_frame")
	var steel := SurfaceMaterials.get_material("steel_plate")
	add_child(FacilityNodes.box_mesh(Vector3(2.3, 0.16, 1.1), Vector3(0, 0.08, 0), dark))
	add_child(FacilityNodes.box_mesh(Vector3(1.45, 0.92, 0.86), Vector3(-0.35, 0.62, 0), olive))
	add_child(FacilityNodes.box_mesh(Vector3(0.62, 0.72, 0.8), Vector3(0.75, 0.52, 0), steel))
	for i in 6:
		add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.6, 0.03), Vector3(-0.85 + i * 0.17, 0.62, 0.44), dark))
	add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.7, 0.12), Vector3(-0.8, 1.35, -0.2), dark))
	add_child(FacilityNodes.box_mesh(Vector3(0.46, 0.34, 0.05), Vector3(0.75, 0.72, 0.42), dark))
	_lamp = FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.05), Vector3(0.88, 0.8, 0.46), null)
	add_child(_lamp)
	_light = OmniLight3D.new()
	_light.position = Vector3(0.3, 2.2, 0.6)
	_light.omni_range = 9.0
	_light.light_color = Color(1.0, 0.86, 0.62)
	_light.light_energy = 1.6
	_light.distance_fade_enabled = true
	_light.distance_fade_begin = 45.0
	add_child(_light)


## 상태에 맞춰 불빛과 소리를 바꾼다.
func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	_works = sys != null and sys.runs_on_generator(facility)
	_state = sys.power(facility) if _works else FacilitySystem.POWER_OFF
	var running := _state != FacilitySystem.POWER_OFF
	_light.visible = running
	_lamp.material_override = FacilityNodes.lamp_material(Color(0.2, 1.0, 0.3) if _state == FacilitySystem.POWER_ON else Color(1.0, 0.7, 0.15) if running else Color(1.0, 0.15, 0.1), 2.5 if _works else 0.0)
	if running and _loop == null:
		_loop = Sfx.loop_at("generator", self)
		_loop.position.y = 1.0
		_loop.play()
	elif not running and _loop != null:
		_loop.queue_free()
		_loop = null


func can_interact() -> bool:
	return _works and _state == FacilitySystem.POWER_OFF


func get_interaction_prompt() -> String:
	var sys := FacilitySystem.find(get_tree())
	if sys != null and bool(sys.state_of(facility)["repaired"]):
		return L.t("[E] 비상 발전기 다시 시동 걸기")
	return L.t("[E] 비상 발전기 고치기 (%s 1개)") % ItemDB.get_display_name(REPAIR_ITEM)


const REPAIR_ITEM := "repair_kit"


func interact(player: Node) -> void:
	GameCommands.sites.request_start_generator(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h := SIZE * 0.5
	return global_transform * Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, SIZE.y), clampf(local.z, -h.z, h.z))
