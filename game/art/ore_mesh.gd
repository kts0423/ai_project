## 바위와 광맥 모양: 스캔한 바위(Poly Haven, CC0)를 줄인 메시에 사진 재질을 입힌다(tools/art/build_rocks.gd).
## 광맥은 같은 바위에 광석 색이 드러난 자리와 겉면에 박힌 덩이(철은 녹슨 쇳덩이, 유황은 노란 결정)를 더한다.
class_name OreMesh
extends RefCounted

const ROCKS: Array[Mesh] = [
	preload("res://assets/models/nature/rock_a.res"),
	preload("res://assets/models/nature/rock_b.res"),
	preload("res://assets/models/nature/rock_c.res"),
]
const PHOTOS: Array[Texture2D] = [
	preload("res://assets/textures/nature/rock_a_diff_1k.jpg"),
	preload("res://assets/textures/nature/rock_b_diff_1k.jpg"),
	preload("res://assets/textures/nature/rock_c_diff_1k.jpg"),
]
const BUMPS: Array[Texture2D] = [
	preload("res://assets/textures/nature/rock_a_nor_gl_1k.jpg"),
	preload("res://assets/textures/nature/rock_b_nor_gl_1k.jpg"),
	preload("res://assets/textures/nature/rock_c_nor_gl_1k.jpg"),
]
const SHADER := preload("res://game/art/rock.gdshader")
const NOISE := preload("res://assets/textures/nature/ore_noise.png")
## 사진마다 밝기가 달라 비슷한 회갈색 바위로 맞추는 배율
const TINT: Array[Color] = [Color(1.0, 1.0, 1.0), Color(0.94, 0.94, 0.94), Color(1.5, 1.5, 1.5)]
## 광맥 하나의 땅 위 높이(m)
const HEIGHT := 1.25
const LOOK := {
	"iron": {"seed": 4101, "rock": Color(0.8, 0.78, 0.76), "dark": Color("382219"), "light": Color("8a6048"), "metallic": 0.45, "amount": 0.44},
	"iron_rich": {"seed": 5307, "rock": Color(0.62, 0.6, 0.6), "dark": Color("3c2219"), "light": Color("8f5f45"), "metallic": 0.5, "amount": 0.62},
	"copper": {"seed": 6011, "rock": Color(0.74, 0.76, 0.74), "dark": Color("1f5a4c"), "light": Color("55b394"), "metallic": 0.15, "amount": 0.5},
	"sulfur": {"seed": 7203, "rock": Color(1.0, 0.98, 0.92), "dark": Color("6e6132"), "light": Color("cdbf72"), "metallic": 0.0, "amount": 0.42},
}

static var _cache: Dictionary = {}


static func has_kind(kind: String) -> bool:
	return LOOK.has(kind)


## 모양 후보들 [[{mesh, xform}], …] (ResourceNode.visual_variants 형식).
static func variants(kind: String) -> Array:
	if not _cache.has(kind):
		var out: Array = []
		for i in ROCKS.size():
			out.append([{"mesh": build(kind, i), "xform": Transform3D.IDENTITY}])
		_cache[kind] = out
	return _cache[kind]


## 보통 바위 조각. data/models.json의 {"rock": 모양 번호, "height": 땅 위 높이}.
static func rock_parts(spec: Dictionary) -> Array:
	var i := int(spec["rock"]) % ROCKS.size()
	var mesh := _scaled(i, float(spec.get("height", 1.0)))
	var mat := _rock_mat(i, "")
	mesh.surface_set_material(0, mat)
	return [{"mesh": mesh, "xform": Transform3D.IDENTITY, "material": mat}]


static func build(kind: String, variant: int) -> ArrayMesh:
	var rng := RandomNumberGenerator.new()
	rng.seed = int(LOOK[kind]["seed"]) + variant * 131
	var mesh := _scaled(variant, HEIGHT)
	mesh.surface_set_material(0, _rock_mat(variant, kind))
	var skin := mesh.generate_triangle_mesh()
	var vein := SurfaceTool.new()
	vein.begin(Mesh.PRIMITIVE_TRIANGLES)
	if kind != "sulfur":
		_add_iron(vein, rng, skin, 5 if kind == "iron" else 8, CHUNKS[kind])
	else:
		_add_sulfur(vein, rng, skin, 8)
	vein.commit(mesh)
	mesh.surface_set_material(1, _vein_mat(kind))
	return mesh


## 높이 1m로 저장된 바위를 height배 한 사본.
static func _scaled(i: int, height: float) -> ArrayMesh:
	var a := ROCKS[i].surface_get_arrays(0)
	var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	for k in v.size():
		v[k] *= height
	a[Mesh.ARRAY_VERTEX] = v
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	return mesh


## 바위 가운데에서 dir 방향의 겉면 [위치, 법선]. 스캔 바닥의 구멍으로 빠지면 [].
static func _surface(skin: TriangleMesh, dir: Vector3) -> Array:
	var from := Vector3(0, HEIGHT * 0.3, 0)
	var hit := skin.intersect_ray(from + dir * 6.0, -dir)
	return [] if hit.is_empty() else [hit["position"], hit["normal"]]


## 겉면에 박힌 쇳덩이의 어두운 색과 밝은 색
const CHUNKS := {"iron": [Color("50352a"), Color("85634f")], "iron_rich": [Color("553222"), Color("9a6a4c")], "copper": [Color("8a4a2a"), Color("5fb89a")]}


## 철·구리: 겉면을 따라 이어지는 쇳덩이 줄기.
static func _add_iron(st: SurfaceTool, rng: RandomNumberGenerator, skin: TriangleMesh, veins: int, tone: Array) -> void:
	for i in veins:
		var a := TAU * (i + rng.randf_range(-0.2, 0.2)) / veins
		var e := rng.randf_range(0.2, 0.7)
		var turn := rng.randf_range(-0.28, 0.28)
		for k in rng.randi_range(4, 6):
			var s := _surface(skin, Vector3(cos(a) * cos(e), sin(e), sin(a) * cos(e)))
			a += rng.randf_range(0.13, 0.22) * (1.0 if turn >= 0.0 else -1.0)
			e = clampf(e + turn + rng.randf_range(-0.08, 0.08), 0.1, 1.35)
			var col := (tone[0] as Color).lerp(tone[1], rng.randf()) * rng.randf_range(0.85, 1.1)
			if not s.is_empty():
				_add_blob(st, rng, s[0], rng.randf_range(0.06, 0.12), s[1], col)


## 유황: 겉면에서 솟은 노란 육각 결정 다발.
static func _add_sulfur(st: SurfaceTool, rng: RandomNumberGenerator, skin: TriangleMesh, clusters: int) -> void:
	for i in clusters:
		var a := TAU * (i + rng.randf_range(-0.25, 0.25)) / clusters
		var e := rng.randf_range(0.2, 1.1)
		var d := Vector3(cos(a) * cos(e), sin(e), sin(a) * cos(e))
		for k in rng.randi_range(4, 7):
			var dd := (d + Vector3(rng.randf_range(-0.2, 0.2), rng.randf_range(-0.15, 0.15), rng.randf_range(-0.2, 0.2))).normalized()
			var s := _surface(skin, dd)
			var lean := Vector3(rng.randf_range(-0.45, 0.45), rng.randf_range(-0.1, 0.5), rng.randf_range(-0.45, 0.45))
			var size := rng.randf_range(0.022, 0.045)
			var col := Color("b3a045").lerp(Color("d6c66e"), rng.randf())
			var spin := rng.randf() * TAU
			if not s.is_empty():
				var axis := ((s[1] as Vector3) + lean).normalized()
				_add_crystal(st, (s[0] as Vector3) - axis * 0.04, axis, size, size * rng.randf_range(2.2, 4.0), spin, col)


static func _add_blob(st: SurfaceTool, rng: RandomNumberGenerator, at: Vector3, size: float, nrm: Vector3, col: Color) -> void:
	var b := _basis_from(nrm)
	var k := Vector3(rng.randf_range(0.9, 1.4), rng.randf_range(0.5, 0.8), rng.randf_range(0.8, 1.2)) * size
	var jitter := {}
	for tri: Array in _ico_tris():
		var p: Array = []
		for d: Vector3 in tri:
			if not jitter.has(d):
				jitter[d] = rng.randf_range(0.8, 1.15)
			p.append(at + b * (d * k * float(jitter[d])))
		_add_tri(st, p[0], p[1], p[2], col)


static func _add_crystal(st: SurfaceTool, at: Vector3, axis: Vector3, r: float, h: float, spin: float, col: Color) -> void:
	var b := _basis_from(axis)
	var tip := at + axis * h * 1.35
	for i in 6:
		var a0 := spin + TAU * i / 6.0
		var a1 := spin + TAU * (i + 1) / 6.0
		var p0 := at + b * Vector3(cos(a0) * r, 0, sin(a0) * r)
		var p1 := at + b * Vector3(cos(a1) * r, 0, sin(a1) * r)
		var q0 := p0 + axis * h - (p0 - at) * 0.15
		var q1 := p1 + axis * h - (p1 - at) * 0.15
		_add_tri(st, p0, q0, q1, col)
		_add_tri(st, p0, q1, p1, col)
		_add_tri(st, q0, tip, q1, col * 1.08)


## 면 하나(법선이 바깥을 보도록 앞면 = 시계 방향). 부르는 쪽이 시계 방향으로 준다.
static func _add_tri(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, col: Color) -> void:
	var n := (c - a).cross(b - a).normalized()
	for v: Vector3 in [a, b, c]:
		st.set_normal(n)
		st.set_color(Color(col.r, col.g, col.b))
		st.add_vertex(v)


static func _basis_from(up: Vector3) -> Basis:
	var x := up.cross(Vector3.FORWARD if absf(up.z) < 0.9 else Vector3.RIGHT).normalized()
	return Basis(x, up, x.cross(up))


static var _ico: Array = []


## 정이십면체 삼각형(단위 공 위의 점, 바깥에서 볼 때 시계 방향).
static func _ico_tris() -> Array:
	if _ico.is_empty():
		var t := (1.0 + sqrt(5.0)) / 2.0
		var v: Array = [Vector3(-1, t, 0), Vector3(1, t, 0), Vector3(-1, -t, 0), Vector3(1, -t, 0), Vector3(0, -1, t), Vector3(0, 1, t),
			Vector3(0, -1, -t), Vector3(0, 1, -t), Vector3(t, 0, -1), Vector3(t, 0, 1), Vector3(-t, 0, -1), Vector3(-t, 0, 1)]
		for f: Array in [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
				[3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]:
			var a: Vector3 = (v[f[0]] as Vector3).normalized()
			var b: Vector3 = (v[f[1]] as Vector3).normalized()
			var c: Vector3 = (v[f[2]] as Vector3).normalized()
			# 앞면(시계 방향): (c-a)×(b-a)가 바깥을 본다
			_ico.append([a, b, c] if (c - a).cross(b - a).dot(a) > 0.0 else [a, c, b])
	return _ico


static var _mats: Dictionary = {}


## 바위 사진 재질. kind가 비면 보통 바위, 아니면 그 광석이 드러난 바위.
static func _rock_mat(i: int, kind: String) -> ShaderMaterial:
	var key := "%d/%s" % [i, kind]
	if not _mats.has(key):
		var m := ShaderMaterial.new()
		m.shader = SHADER
		m.set_shader_parameter("rock", PHOTOS[i])
		m.set_shader_parameter("rock_normal", BUMPS[i])
		var tint := TINT[i]
		if kind != "":
			var look: Dictionary = LOOK[kind]
			tint *= look["rock"] as Color
			m.set_shader_parameter("ore_noise", NOISE)
			m.set_shader_parameter("ore_dark", look["dark"])
			m.set_shader_parameter("ore_light", look["light"])
			m.set_shader_parameter("ore_metallic", look["metallic"])
			m.set_shader_parameter("ore_amount", look["amount"])
		m.set_shader_parameter("tint", tint)
		_mats[key] = m
	return _mats[key]


static func _vein_mat(kind: String) -> StandardMaterial3D:
	return _mat("iron", 0.5, 0.55) if kind != "sulfur" else _mat("sulfur", 0.4, 0.0)


static func _mat(key: String, roughness: float, metallic: float) -> StandardMaterial3D:
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
		m.roughness = roughness
		m.metallic = metallic
		_mats[key] = m
	return _mats[key]
