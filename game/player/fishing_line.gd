## 낚싯줄과 찌의 겉모습. 낚싯대 끝에서 찌까지 늘어진 줄을 매 프레임 다시 긋는다.
class_name FishingLine
extends Node3D

const PIECES := 14

var _bob: MeshInstance3D
var _line: MeshInstance3D
var _mesh := ImmediateMesh.new()
var _mat := StandardMaterial3D.new()
var _from := Vector3.ZERO
var _fly := 0.0
var _fly_total := 1.0
var _time := 0.0


func _ready() -> void:
	name = "FishingLine"
	_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_line = MeshInstance3D.new()
	_line.mesh = _mesh
	_line.material_override = _mat
	_line.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_line)
	_bob = MeshInstance3D.new()
	add_child(_bob)
	for half: Array in [[Color(0.82, 0.16, 0.1), 0.03], [Color(0.92, 0.9, 0.84), -0.03]]:
		var mi := MeshInstance3D.new()
		var s := SphereMesh.new()
		s.radius = 0.055
		s.height = 0.12
		s.radial_segments = 12
		s.rings = 6
		mi.mesh = s
		var m := StandardMaterial3D.new()
		m.albedo_color = half[0]
		m.roughness = 0.4
		mi.material_override = m
		mi.position.y = half[1]
		_bob.add_child(mi)


func show_cast(from: Vector3, _to: Vector3, sec: float) -> void:
	visible = true
	_from = from
	_fly = sec
	_fly_total = sec


## 찌와 줄을 놓는다. state는 Fishing의 상태.
func pose(tip: Vector3, at: Vector3, state: int, tension: float, delta: float) -> void:
	_time += delta
	var p := at
	var sag := 0.5
	match state:
		Fishing.FLY:
			_fly = maxf(_fly - delta, 0.0)
			var k := 1.0 - _fly / _fly_total
			p = _from.lerp(at, k) + Vector3.UP * sin(k * PI) * 1.6
		Fishing.WAIT:
			p.y += 0.02 * sin(_time * 2.1) - (0.05 if fmod(_time, 5.3) > 5.15 else 0.0)
		Fishing.BITE:
			p.y -= 0.12 + 0.05 * sin(_time * 21.0)
		Fishing.REEL:
			p.y -= 0.08
			p += Vector3(sin(_time * 3.7), 0, cos(_time * 2.9)) * 0.12
			sag = 0.5 * (1.0 - clampf(tension * 1.6, 0.0, 1.0))
	_bob.global_position = p
	_mat.albedo_color = Color(0.93, 0.95, 0.96, 0.7).lerp(Color(1.0, 0.25, 0.15, 0.95), clampf((tension - 0.55) / 0.35, 0.0, 1.0))
	_mesh.clear_surfaces()
	_mesh.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
	for i in PIECES + 1:
		var k := float(i) / PIECES
		_mesh.surface_add_vertex(tip.lerp(p + Vector3.UP * 0.07, k) + Vector3.DOWN * sin(k * PI) * sag)
	_mesh.surface_end()
