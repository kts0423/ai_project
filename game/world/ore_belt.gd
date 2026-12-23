## 광석이 실려 가는 운반 벨트: 고무 띠와 그 위의 광석. 시설이 도는 동안 광석이 -Z에서 +Z로 흐른다(스펙의 basis가 방향을 정함).
class_name OreBelt
extends Node3D

const SPEED := 2.6  # m/초
const TILE := 3.0

var facility := ""
var length := 10.0
var width := 1.2
var _ore: MeshInstance3D
var _mat: ShaderMaterial

static var _shader: Shader


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	length = float(spec["length"])
	width = float(spec["width"])


func _ready() -> void:
	name = "OreBelt"
	var belt := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(width, 0.06, length)
	belt.mesh = bm
	belt.position.y = -0.12
	belt.material_override = FacilityNodes.lamp_material(Color(0.11, 0.11, 0.11), 0.0)
	belt.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	belt.visibility_range_end = 160.0
	add_child(belt)
	_ore = MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(width, length)
	pm.subdivide_width = 5
	pm.subdivide_depth = mini(int(length / 0.4), 120)
	_ore.mesh = pm
	_ore.position.y = -0.06
	if _shader == null:
		_shader = load("res://game/world/ore_belt.gdshader")
	_mat = ShaderMaterial.new()
	_mat.shader = _shader
	_mat.set_shader_parameter("half_size", Vector2(width, length) * 0.5)
	_ore.material_override = _mat
	_ore.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_ore.visibility_range_end = 160.0
	add_child(_ore)
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	var on := sys != null and sys.power(facility) != FacilitySystem.POWER_OFF
	_mat.set_shader_parameter("speed", SPEED if on else 0.0)
	_mat.set_shader_parameter("load", 1.0 if on else 0.35)
