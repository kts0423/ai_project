## 유리 통: 표본 통(tank)과 배양조(vat). 배양조는 시설 상태에 따라 빛과 거품이 달라진다.
class_name FacilityTank
extends Node3D

const IDLE := Color(0.32, 0.5, 0.3)
const WORKING := Color(0.55, 1.0, 0.35)
const DONE := Color(0.35, 0.75, 1.0)

var facility := ""
var vat := false
var radius := 0.4
var height := 1.8
var color := Color(0.5, 0.84, 0.63)
var broken := false
var _liquid: MeshInstance3D
var _mat := StandardMaterial3D.new()
var _light: OmniLight3D
var _bubbles: Array[MeshInstance3D] = []
var _t := 0.0


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	vat = spec["kind"] == "vat"
	radius = float(spec["radius"])
	height = float(spec["height"])
	color = Color.from_string(str(spec.get("color", "#7fd6a0")), Color.GREEN)
	broken = bool(spec.get("broken", false))


func _ready() -> void:
	var steel := SurfaceMaterials.get_material("steel_plate")
	if not vat:
		for y: float in [0.12, height + 0.38]:
			_cylinder(radius + 0.06, 0.24 if y < 1.0 else 0.28, y, steel)
	var base := 0.24 if not vat else 0.45
	var tall := height * (0.22 if broken else 1.0)
	_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat.albedo_color = Color(color.r * 0.5, color.g * 0.5, color.b * 0.5, 0.72)
	_mat.emission_enabled = true
	_mat.roughness = 0.15
	_liquid = _cylinder(radius - 0.05, tall, base + tall * 0.5, _mat)
	if not broken:
		var glass := StandardMaterial3D.new()
		glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		glass.albedo_color = Color(0.75, 0.9, 0.95, 0.13)
		glass.roughness = 0.05
		glass.metallic_specular = 0.8
		_cylinder(radius, height, base + height * 0.5, glass)
		# 안에 떠 있는 것
		var dark := FacilityNodes.lamp_material(Color(0.24, 0.2, 0.17), 0.0)
		var k := radius / 0.42
		for e: Array in [[0.15, 0.36, 1.28], [0.19, 0.56, 0.95], [0.12, 0.6, 0.5]]:
			_capsule(float(e[0]) * minf(k, 2.2), float(e[1]) * minf(k, 2.2), base + float(e[2]) / 1.8 * height, dark)
	if vat or not broken:
		_light = OmniLight3D.new()
		_light.position.y = base + height * 0.5
		_light.omni_range = 9.0 if vat else 3.2
		_light.light_energy = 0.8 if vat else 0.35
		_light.distance_fade_enabled = true
		_light.distance_fade_begin = 28.0
		_light.distance_fade_length = 8.0
		add_child(_light)
	if vat:
		var bm := SphereMesh.new()
		bm.radius = 0.06
		bm.height = 0.12
		bm.radial_segments = 6
		bm.rings = 3
		var foam := FacilityNodes.lamp_material(Color(0.85, 1.0, 0.8), 0.6)
		for i in 14:
			var b := MeshInstance3D.new()
			b.mesh = bm
			b.material_override = foam
			b.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(b)
			_bubbles.append(b)
		EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
			if id == facility or id.is_empty():
				refresh())
	refresh()


func _cylinder(r: float, h: float, y: float, mat: Material) -> MeshInstance3D:
	var m := CylinderMesh.new()
	m.top_radius = r
	m.bottom_radius = r
	m.height = h
	m.radial_segments = 24 if vat else 14
	m.rings = 1
	return _add(m, y, mat)


func _capsule(r: float, h: float, y: float, mat: Material) -> void:
	var m := CapsuleMesh.new()
	m.radius = r
	m.height = maxf(h, r * 2.0)
	m.radial_segments = 8
	m.rings = 3
	_add(m, y, mat)


func _add(m: Mesh, y: float, mat: Material) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = m
	mi.position.y = y
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.visibility_range_end = 60.0
	add_child(mi)
	return mi


func refresh() -> void:
	var c := color
	var power := 0.55
	if vat:
		var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
		var st := sys.power(facility) if sys != null else FacilitySystem.POWER_OFF
		c = {FacilitySystem.POWER_OFF: IDLE, FacilitySystem.POWER_STARTING: WORKING, FacilitySystem.POWER_ON: DONE}[st]
		power = 0.35 if st == FacilitySystem.POWER_OFF else 1.3
		_light.light_energy = 0.8 if st == FacilitySystem.POWER_OFF else 2.0
		for b in _bubbles:
			b.visible = st == FacilitySystem.POWER_STARTING
		set_process(st == FacilitySystem.POWER_STARTING)
	else:
		set_process(false)
	_mat.albedo_color = Color(c.r * 0.5, c.g * 0.5, c.b * 0.5, 0.72)
	_mat.emission = c
	_mat.emission_energy_multiplier = power
	if _light != null:
		_light.light_color = c


func _process(delta: float) -> void:
	_t += delta
	for i in _bubbles.size():
		var k := fmod(_t * (0.35 + 0.05 * (i % 4)) + i * 0.37, 1.0)
		var a := i * 2.4
		var r := radius * (0.25 + 0.6 * fmod(i * 0.61, 1.0))
		_bubbles[i].position = Vector3(cos(a) * r, 0.5 + k * (height - 0.2), sin(a) * r)
	_mat.emission_energy_multiplier = 1.3 + sin(_t * 5.0) * 0.35
