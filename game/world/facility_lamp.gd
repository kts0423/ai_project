## 시설 천장등. mode: main = 비상 차단기를 올린 뒤 켜짐, red = 그 전까지만 켜져 있는 비상등, power = 시설이 도는 동안, work = 시동을 건 때부터 멈출 때까지, grid = 섬 전력망이 켜진 동안(발전소), always = 늘.
## 켜진 등 둘레는 밝은 곳으로 친다(LightMap) → 야행꾼이 약해진다.
class_name FacilityLamp
extends Node3D

const GROUP := "facility_lamps"
const LIT_REACH := 0.75
const LIT_HEIGHT := 5.0

var facility := ""
var mode := "main"
var reach := 8.0
var color := Color.WHITE
var on := false
var _light := OmniLight3D.new()
var _tube: MeshInstance3D
var _flicker := false
var _t := 0.0


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	mode = str(spec.get("mode", "main"))
	reach = float(spec.get("range", 8.0))
	color = Color.from_string(str(spec.get("color", "#ffffff")), Color.WHITE)
	var p: Vector3 = spec["pos"]
	_flicker = mode == "main" and hash([int(p.x * 10.0), int(p.z * 10.0)]) % 6 == 0


func _ready() -> void:
	add_to_group(GROUP)
	var red := mode == "red"
	_tube = FacilityNodes.box_mesh(Vector3(0.22, 0.12, 0.22) if red else Vector3(1.3, 0.07, 0.24), Vector3.ZERO, null)
	_tube.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_tube)
	_light.position.y = -0.75  # 천장에도 빛이 닿게
	_light.omni_range = reach
	_light.omni_attenuation = 1.1
	_light.light_color = color
	_light.light_energy = 0.42 if red else 1.35
	_light.light_specular = 0.25
	_light.shadow_enabled = false
	_light.distance_fade_enabled = true
	_light.distance_fade_begin = 32.0
	_light.distance_fade_length = 8.0
	add_child(_light)
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty() or mode == "grid":
			refresh())
	refresh()


func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	var restored := sys != null and sys.has_step(facility, FacilitySystem.LIGHTS_STEP)
	match mode:
		"red": on = not restored
		"main": on = restored
		"power": on = sys != null and sys.power(facility) == FacilitySystem.POWER_ON
		"work": on = sys != null and sys.power(facility) != FacilitySystem.POWER_OFF
		"grid": on = sys != null and sys.grid_on()
		_: on = true
	_show(on)
	set_process(on and _flicker)


func _show(lit: bool) -> void:
	_light.visible = lit
	_tube.material_override = FacilityNodes.lamp_material(color, 2.6 if lit else 0.0)


## 접촉이 나쁜 등: 가끔 깜빡인다.
func _process(delta: float) -> void:
	_t += delta
	var k := fmod(_t, 7.0)
	_show(not (k < 0.08 or (k > 0.2 and k < 0.3) or (k > 0.42 and k < 0.47)))


static func is_lit(tree: SceneTree, pos: Vector3) -> bool:
	for n in tree.get_nodes_in_group(GROUP):
		var l := n as FacilityLamp
		if l.on and l.mode != "red" and l.global_position.y > pos.y and l.global_position.y - pos.y < LIT_HEIGHT and l.global_position.distance_to(pos) < l.reach * LIT_REACH:
			return true
	return false
