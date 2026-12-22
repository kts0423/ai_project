## 등대의 등: 해가 지면 켜지고, 두 줄기 빛이 천천히 돈다. 멀리서도 보여 밤길의 표지가 된다.
class_name LighthouseLamp
extends Node3D

const TURN_SEC := 11.0
const BEAM_LEN := 90.0
const CHECK_SEC := 1.0

var on := false
var _spin := Node3D.new()
var _glow: MeshInstance3D
var _light := OmniLight3D.new()
var _left := 0.0

static var _beam_mesh: ArrayMesh


func _ready() -> void:
	name = "LighthouseLamp"
	var ball := SphereMesh.new()
	ball.radius = 0.36
	ball.height = 0.72
	ball.radial_segments = 14
	ball.rings = 7
	_glow = MeshInstance3D.new()
	_glow.mesh = ball
	_glow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_glow)
	add_child(_spin)
	for k in 2:
		var mi := MeshInstance3D.new()
		mi.mesh = beam_mesh()
		mi.rotation.y = PI * k
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_spin.add_child(mi)
	_light.omni_range = 22.0
	_light.light_color = Color(1.0, 0.9, 0.68)
	_light.light_energy = 2.2
	_light.distance_fade_enabled = true
	_light.distance_fade_begin = 90.0
	add_child(_light)
	_apply()


## 끝으로 갈수록 옅어지는 빛줄기(+Z 쪽으로 벌어지는 네모뿔 옆면).
static func beam_mesh() -> ArrayMesh:
	if _beam_mesh != null:
		return _beam_mesh
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var near := Color(1.0, 0.92, 0.7, 0.34)
	var far := Color(1.0, 0.92, 0.7, 0.0)
	for k in 10:
		var a0 := TAU * k / 10.0
		var a1 := TAU * (k + 1) / 10.0
		var p := [Vector3(cos(a0), sin(a0), 0) * 0.3, Vector3(cos(a1), sin(a1), 0) * 0.3]
		var q := [Vector3(cos(a0), sin(a0), 0) * 4.2 + Vector3(0, 0, BEAM_LEN), Vector3(cos(a1), sin(a1), 0) * 4.2 + Vector3(0, 0, BEAM_LEN)]
		for v: Array in [[p[0], near], [p[1], near], [q[1], far], [p[0], near], [q[1], far], [q[0], far]]:
			st.set_color(v[1])
			st.add_vertex(v[0])
	_beam_mesh = st.commit()
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	m.vertex_color_use_as_albedo = true
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.disable_fog = true
	_beam_mesh.surface_set_material(0, m)
	return _beam_mesh


func _apply() -> void:
	on = WorldTime.is_night()
	_glow.material_override = FacilityNodes.lamp_material(Color(1.0, 0.9, 0.66), 6.0 if on else 0.0)
	_spin.visible = on
	_light.visible = on


func _process(delta: float) -> void:
	_left -= delta
	if _left <= 0.0:
		_left = CHECK_SEC
		if WorldTime.is_night() != on:
			_apply()
	if on:
		_spin.rotation.y = fposmod(_spin.rotation.y + delta * TAU / TURN_SEC, TAU)
