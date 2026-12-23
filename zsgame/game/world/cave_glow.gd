## 동굴 안의 작은 빛: shroom = 스스로 빛나는 버섯 무리, lantern = 바닥에 남겨진 등불(어른거린다).
## 멀면 빛을 끄고, 굴이 안 보이면 FacilityDepths가 통째로 숨긴다.
class_name CaveGlow
extends Node3D

const LOOKS := {
	"shroom": {"color": Color(0.25, 0.9, 0.75), "energy": 0.85, "range": 5.5, "height": 0.55},
	"lantern": {"color": Color(1.0, 0.62, 0.28), "energy": 1.3, "range": 7.5, "height": 0.45},
}

static var _meshes: Dictionary = {}

var look := "shroom"
var _light := OmniLight3D.new()
var _t := 0.0


func _ready() -> void:
	var d: Dictionary = LOOKS[look]
	var mi := MeshInstance3D.new()
	mi.mesh = mesh_of(look)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.visibility_range_end = 60.0
	add_child(mi)
	_light.position.y = d["height"]
	_light.light_color = d["color"]
	_light.light_energy = d["energy"]
	_light.omni_range = d["range"]
	_light.omni_attenuation = 1.3
	_light.light_specular = 0.2
	_light.distance_fade_enabled = true
	_light.distance_fade_begin = 28.0
	_light.distance_fade_length = 8.0
	add_child(_light)
	_t = fmod(absf(rotation.y) * 37.0, 10.0)
	set_process(look == "lantern")


func _process(delta: float) -> void:
	_t += delta
	_light.light_energy = float(LOOKS[look]["energy"]) * (0.9 + 0.1 * sin(_t * 7.3) * sin(_t * 3.1))


static func mesh_of(kind: String) -> ArrayMesh:
	if not _meshes.has(kind):
		_meshes[kind] = _shrooms() if kind == "shroom" else _lantern()
	return _meshes[kind]


static func _add(mesh: ArrayMesh, parts: Array, mat: Material) -> void:
	var st := SurfaceTool.new()
	for e: Array in parts:
		st.append_from(e[0], 0, e[1])
	st.commit(mesh)
	mesh.surface_set_material(mesh.get_surface_count() - 1, mat)


static func _cyl(top: float, bottom: float, h: float) -> CylinderMesh:
	var c := CylinderMesh.new()
	c.top_radius = top
	c.bottom_radius = bottom
	c.height = h
	c.radial_segments = 10
	c.rings = 1
	return c


static func _shrooms() -> ArrayMesh:
	var rng := RandomNumberGenerator.new()
	rng.seed = 76
	var cap := SphereMesh.new()
	cap.radius = 1.0
	cap.height = 1.0
	cap.is_hemisphere = true
	cap.radial_segments = 12
	cap.rings = 5
	var stems: Array = []
	var caps: Array = []
	for i in 9:
		var a := TAU * i / 9.0 + rng.randf_range(-0.3, 0.3)
		var far := rng.randf_range(0.08, 0.5)
		var h := rng.randf_range(0.14, 0.42) * (1.25 - far)
		var r := h * rng.randf_range(0.36, 0.55)
		var lean := Basis(Vector3(sin(a), 0, -cos(a)), -rng.randf_range(0.05, 0.3))
		var at := Vector3(cos(a) * far, -0.03, sin(a) * far)
		stems.append([_cyl(r * 0.16, r * 0.26, h), Transform3D(lean, at + lean.y * h * 0.5)])
		caps.append([cap, Transform3D(lean * Basis.from_scale(Vector3(r, r * 0.75, r)), at + lean.y * h * 0.94)])
	var mesh := ArrayMesh.new()
	var pale := StandardMaterial3D.new()
	pale.albedo_color = Color("9fb8a8")
	pale.roughness = 0.9
	pale.emission_enabled = true
	pale.emission = Color(0.1, 0.4, 0.33)
	pale.emission_energy_multiplier = 0.4
	_add(mesh, stems, pale)
	_add(mesh, caps, FacilityNodes.lamp_material(LOOKS["shroom"]["color"], 1.1))
	return mesh


static func _lantern() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var up := func(y: float) -> Transform3D: return Transform3D(Basis(), Vector3(0, y, 0))
	_add(mesh, [[_cyl(0.11, 0.13, 0.08), up.call(0.02)], [_cyl(0.05, 0.12, 0.07), up.call(0.3)], [_cyl(0.045, 0.045, 0.05), up.call(0.36)]],
			SurfaceMaterials.coated("paint", Color("5a3a2c"), 0.4, 0.6))
	_add(mesh, [[_cyl(0.085, 0.085, 0.2), up.call(0.165)]], FacilityNodes.lamp_material(LOOKS["lantern"]["color"], 2.4))
	return mesh
