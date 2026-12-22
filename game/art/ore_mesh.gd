## 광맥 모양(직접 만든 메시): 각진 바위에 철은 녹슨 쇳덩이 줄기, 유황은 노란 결정이 박혀 있다.
## 바위 = 공을 임의의 평면 여러 개로 깎은 볼록 덩어리라서, 어느 방향의 겉면 위치든 식으로 바로 나온다.
class_name OreMesh
extends RefCounted

const VARIANTS := 3
const RADIUS := 0.95
const SQUASH := Vector3(1.0, 0.82, 0.92)
const LOOK := {
	"iron": {"rock": Color("5d5853"), "seed": 4101},
	"sulfur": {"rock": Color("77736a"), "seed": 7203},
}

static var _cache: Dictionary = {}


static func has_kind(kind: String) -> bool:
	return LOOK.has(kind)


## 모양 후보들 [[{mesh, xform}], …] (ResourceNode.visual_variants 형식).
static func variants(kind: String) -> Array:
	if not _cache.has(kind):
		var out: Array = []
		for i in VARIANTS:
			out.append([{"mesh": build(kind, i), "xform": Transform3D.IDENTITY}])
		_cache[kind] = out
	return _cache[kind]


static func build(kind: String, variant: int) -> ArrayMesh:
	var rng := RandomNumberGenerator.new()
	rng.seed = int(LOOK[kind]["seed"]) + variant * 131
	var mesh := ArrayMesh.new()
	var rock := SurfaceTool.new()
	rock.begin(Mesh.PRIMITIVE_TRIANGLES)
	var vein := SurfaceTool.new()
	vein.begin(Mesh.PRIMITIVE_TRIANGLES)
	var base: Color = LOOK[kind]["rock"]
	var lumps: Array = [[Vector3(0, 0.38, 0), RADIUS]]  # 큰 덩어리 하나와 곁 덩어리 둘
	var a0 := rng.randf() * TAU
	for i in 2:
		var a := a0 + i * rng.randf_range(1.8, 2.8)
		lumps.append([Vector3(cos(a) * 0.78, 0.14, sin(a) * 0.72), RADIUS * rng.randf_range(0.42, 0.55)])
	for li in lumps.size():
		var c: Vector3 = lumps[li][0]
		var r: float = lumps[li][1]
		var planes := _random_planes(rng, 14 if li == 0 else 9)
		_add_rock(rock, rng, c, r, planes, base, 2 if li == 0 else 1)
		if kind == "iron":
			_add_iron(vein, rng, c, r, planes, 4 if li == 0 else 1)
		else:
			_add_sulfur(vein, rng, c, r, planes, 6 if li == 0 else 2)
	rock.commit(mesh)
	mesh.surface_set_material(0, _rock_mat())
	vein.commit(mesh)
	mesh.surface_set_material(1, _vein_mat(kind))
	return mesh


## 공을 깎는 평면 [법선, 거리(반지름 1 기준)].
static func _random_planes(rng: RandomNumberGenerator, n: int) -> Array:
	var out: Array = []
	for i in n:
		# 고르게 퍼지도록 황금각 나선에 흔들림을 더한다
		var y := 1.0 - 2.0 * (i + 0.5) / n
		var a := i * 2.39996 + rng.randf_range(-0.35, 0.35)
		var h := sqrt(maxf(0.0, 1.0 - y * y))
		var v := Vector3(cos(a) * h, y + rng.randf_range(-0.2, 0.2), sin(a) * h).normalized()
		out.append([v, rng.randf_range(0.68, 0.9)])
	return out


## 가운데에서 dir 방향의 겉면까지 거리(반지름 1 기준)와 그 면의 법선.
static func _surface(planes: Array, dir: Vector3) -> Array:
	var best := 1.0
	var nrm := dir
	for p: Array in planes:
		var k := dir.dot(p[0])
		if k > 0.0001 and float(p[1]) / k < best:
			best = float(p[1]) / k
			nrm = p[0]
	return [best, nrm]


static func _add_rock(st: SurfaceTool, rng: RandomNumberGenerator, c: Vector3, r: float, planes: Array, base: Color, level: int) -> void:
	for tri: Array in _ico_tris(level):
		var p: Array = []
		for d: Vector3 in tri:
			p.append(c + d * float(_surface(planes, d)[0]) * r * SQUASH)
		var n: Vector3 = ((p[2] as Vector3) - p[0]).cross((p[1] as Vector3) - p[0]).normalized()
		var low := clampf(((p[0].y + p[1].y + p[2].y) / 3.0) / 0.9, 0.0, 1.0)
		var col := base * lerpf(0.72, 1.08, low) * rng.randf_range(0.94, 1.06)
		col.a = 1.0
		for v: Vector3 in p:
			st.set_normal(n)
			st.set_color(col)
			st.add_vertex(v)


## 철: 겉면을 따라 이어지는 녹슨 쇳덩이 줄기.
static func _add_iron(st: SurfaceTool, rng: RandomNumberGenerator, c: Vector3, r: float, planes: Array, veins: int) -> void:
	for i in veins:
		var a := TAU * (i + rng.randf_range(-0.2, 0.2)) / veins
		var e := rng.randf_range(0.25, 0.7)
		var turn := rng.randf_range(-0.28, 0.28)
		for k in rng.randi_range(4, 6):
			var d := Vector3(cos(a) * cos(e), sin(e), sin(a) * cos(e))
			var s := _surface(planes, d)
			var at: Vector3 = c + d * float(s[0]) * r * SQUASH
			var size := rng.randf_range(0.085, 0.15) * r
			var col := Color("8f4a2a").lerp(Color("c07a48"), rng.randf()) * rng.randf_range(0.85, 1.1)
			col.a = 1.0
			_add_blob(st, rng, at, size, s[1], col)
			a += rng.randf_range(0.13, 0.22) * (1.0 if turn >= 0.0 else -1.0)
			e = clampf(e + turn + rng.randf_range(-0.08, 0.08), 0.1, 1.35)


## 유황: 겉면에서 솟은 노란 육각 결정 다발.
static func _add_sulfur(st: SurfaceTool, rng: RandomNumberGenerator, c: Vector3, r: float, planes: Array, clusters: int) -> void:
	for i in clusters:
		var a := TAU * (i + rng.randf_range(-0.25, 0.25)) / clusters
		var e := rng.randf_range(0.2, 1.1)
		var d := Vector3(cos(a) * cos(e), sin(e), sin(a) * cos(e))
		for k in rng.randi_range(3, 5):
			var dd := (d + Vector3(rng.randf_range(-0.2, 0.2), rng.randf_range(-0.15, 0.15), rng.randf_range(-0.2, 0.2))).normalized()
			var s := _surface(planes, dd)
			var at: Vector3 = c + dd * float(s[0]) * r * SQUASH
			var axis := ((s[1] as Vector3) + Vector3(rng.randf_range(-0.45, 0.45), rng.randf_range(-0.1, 0.5), rng.randf_range(-0.45, 0.45))).normalized()
			var col := Color("d9b528").lerp(Color("f2dc62"), rng.randf())
			_add_crystal(st, at - axis * 0.04, axis, rng.randf_range(0.035, 0.065) * (0.6 + 0.4 * r), rng.randf_range(0.12, 0.26) * (0.6 + 0.4 * r), rng.randf() * TAU, col)


static func _add_blob(st: SurfaceTool, rng: RandomNumberGenerator, at: Vector3, size: float, nrm: Vector3, col: Color) -> void:
	var b := _basis_from(nrm)
	var k := Vector3(rng.randf_range(0.9, 1.4), rng.randf_range(0.5, 0.8), rng.randf_range(0.8, 1.2)) * size
	var jitter := {}
	for tri: Array in _ico_tris(0):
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


static var _ico: Dictionary = {}


## 정이십면체를 level번 나눈 삼각형(단위 공 위의 점, 바깥에서 볼 때 시계 방향).
static func _ico_tris(level: int) -> Array:
	if _ico.has(level):
		return _ico[level]
	var out: Array = []
	if level == 0:
		var t := (1.0 + sqrt(5.0)) / 2.0
		var v: Array = [Vector3(-1, t, 0), Vector3(1, t, 0), Vector3(-1, -t, 0), Vector3(1, -t, 0), Vector3(0, -1, t), Vector3(0, 1, t),
			Vector3(0, -1, -t), Vector3(0, 1, -t), Vector3(t, 0, -1), Vector3(t, 0, 1), Vector3(-t, 0, -1), Vector3(-t, 0, 1)]
		for f: Array in [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
				[3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]:
			var a: Vector3 = (v[f[0]] as Vector3).normalized()
			var b: Vector3 = (v[f[1]] as Vector3).normalized()
			var c: Vector3 = (v[f[2]] as Vector3).normalized()
			# 앞면(시계 방향): (c-a)×(b-a)가 바깥을 본다
			out.append([a, b, c] if (c - a).cross(b - a).dot(a) > 0.0 else [a, c, b])
	else:
		for tri: Array in _ico_tris(level - 1):
			var ab: Vector3 = ((tri[0] as Vector3) + (tri[1] as Vector3)).normalized()
			var bc: Vector3 = ((tri[1] as Vector3) + (tri[2] as Vector3)).normalized()
			var ca: Vector3 = ((tri[2] as Vector3) + (tri[0] as Vector3)).normalized()
			out.append_array([[tri[0], ab, ca], [ab, tri[1], bc], [ca, bc, tri[2]], [ab, bc, ca]])
	_ico[level] = out
	return out


static var _mats: Dictionary = {}


static func _rock_mat() -> StandardMaterial3D:
	return _mat("rock", 0.95, 0.0)


static func _vein_mat(kind: String) -> StandardMaterial3D:
	return _mat("iron", 0.45, 0.55) if kind == "iron" else _mat("sulfur", 0.4, 0.0)


static func _mat(key: String, roughness: float, metallic: float) -> StandardMaterial3D:
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
		m.roughness = roughness
		m.metallic = metallic
		_mats[key] = m
	return _mats[key]
