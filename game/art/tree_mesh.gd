## 나무와 덤불 모양(직접 만드는 메시): 줄기·가지는 껍질 사진을 두른 원통, 잎은 사진으로 만든 가지 카드(tools/art/make_foliage_atlas.py).
## data/models.json "resources"의 {"tree": 종류, "seed", "height", "leaf"} 항목마다 하나씩, 처음 쓸 때 만든다.
## 조각 = 줄기 하나 + 잎 하나("leaf": true). 멀리서는 미리 그려 둔 그림 두 장을 엇갈린 far_mesh로 바뀐다(셰이더가 나무마다 거리로 고름).
class_name TreeMesh
extends RefCounted

const FOLIAGE := preload("res://assets/textures/nature/foliage.png")
const FAR := preload("res://assets/textures/nature/tree_far.png")
const LEAF_SHADER := preload("res://game/art/foliage.gdshader")
const BARK_SHADER := preload("res://game/art/bark.gdshader")
const FAR_SHADER := preload("res://game/art/tree_far.gdshader")
const BARK := {
	"fir": ["res://assets/textures/nature/pine_bark_diff_1k.jpg", "res://assets/textures/nature/pine_bark_nor_gl_1k.jpg"],
	"oak": ["res://assets/textures/nature/bark_brown_02_diff_1k.jpg", "res://assets/textures/nature/bark_brown_02_nor_gl_1k.jpg"],
}
## 잎 그림에서 카드 자리(왼쪽 위, 크기). 전나무 가지는 왼쪽이 줄기 쪽, 나머지는 아래 가운데가 밑동.
const FIR_CARDS := [Rect2(0.0, 0.0, 0.5, 0.5), Rect2(0.5, 0.0, 0.5, 0.5)]
const LEAF_CARDS := [Rect2(0.0, 0.5, 0.25, 0.5), Rect2(0.25, 0.5, 0.25, 0.5), Rect2(0.5, 0.5, 0.25, 0.5), Rect2(0.75, 0.5, 0.25, 0.5)]
const BERRY_CARD := 3
## 이 거리(m)보다 먼 나무는 그림 카드로 그린다
const LOD_DISTANCE := 70.0
## 먼 나무 그림(tree_far.png)의 칸 수(가로, 세로)
const FAR_GRID := Vector2i(4, 2)

static var _leaf_mat: ShaderMaterial
static var _far_mat: ShaderMaterial
static var _bark_mats: Dictionary = {}


## 자원 모양 조각(ModelLibrary.build와 같은 형식).
static func parts(spec: Dictionary) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = int(spec.get("seed", 1)) * 7919 + 17
	var h := float(spec.get("height", 8.0))
	match str(spec["tree"]):
		"fir":
			return _fir(rng, h)
		"oak":
			return _oak(rng, h, int(spec.get("leaf", 0)))
		"bush":
			return _bush(rng, h)
	push_error("모르는 나무 종류: %s" % spec["tree"])
	return []


# ---------------------------------------------------------------- 종류

static func _fir(rng: RandomNumberGenerator, h: float) -> Array:
	var bark := Builder.new()
	var leaf := Builder.new()
	var lean := Vector3(rng.randf_range(-1, 1), 0, rng.randf_range(-1, 1)) * h * 0.012
	var spine := func(t: float) -> Vector3: return Vector3(0, h * t, 0) + lean * t * t
	var r0 := 0.09 + h * 0.018
	bark.tube(spine, func(t: float) -> float: return lerpf(r0, 0.02, pow(t, 0.85)) + r0 * 0.3 * exp(-t * h * 4.0), 8, 9)
	var y := maxf(h * 0.17, 1.75)
	var turn := rng.randf() * TAU
	var reach := h * 0.225
	while y < h * 0.985:
		var k := (y - h * 0.17) / (h * 0.83)
		var length := reach * pow(1.0 - k, 0.8) * rng.randf_range(0.86, 1.1) + 0.32
		var count := 7 if k < 0.6 else 6
		for i in count:
			turn += TAU / count + rng.randf_range(-0.22, 0.22)
			var at: Vector3 = spine.call((y + rng.randf_range(-0.14, 0.14)) / h)
			var pitch := lerpf(-0.24, 0.75, pow(k, 1.6)) + rng.randf_range(-0.12, 0.12)
			var card: Rect2 = FIR_CARDS[rng.randi() % 2]
			leaf.branch(at, turn, pitch, length * rng.randf_range(0.85, 1.12), rng.randf_range(0.45, 0.75) * (1.0 if i % 2 == 0 else -1.0), card, rng, 0.55 + 0.45 * k)
		turn += 0.5
		y += lerpf(0.44, 0.24, k) * (h / 10.0 + 0.25)
	# 꼭대기 순: 위로 선 카드 둘
	for i in 2:
		leaf.branch(spine.call(0.94), i * PI * 0.5, 1.5, h * 0.085, 0.0, FIR_CARDS[i], rng, 1.0)
	return [bark.part(_bark("fir")), leaf.part(leaf_material(), true)]


static func _oak(rng: RandomNumberGenerator, h: float, leaf_kind: int) -> Array:
	var bark := Builder.new()
	var leaf := Builder.new()
	var r0 := 0.10 + h * 0.022
	var fork := h * rng.randf_range(0.34, 0.40)
	var bend := Vector3(rng.randf_range(-1, 1), 0, rng.randf_range(-1, 1)) * 0.22
	var spine := func(t: float) -> Vector3: return Vector3(0, fork * t, 0) + bend * t * t
	bark.tube(spine, func(t: float) -> float: return lerpf(r0, r0 * 0.68, t) + r0 * 0.55 * exp(-t * fork * 3.5), 8, 5)
	var top: Vector3 = spine.call(1.0)
	var crown := Vector3(top.x, h * 0.68, top.z)
	var size := Vector3(h * 0.33, h * 0.31, h * 0.33)
	var limbs := 5
	var turn := rng.randf() * TAU
	for i in limbs:
		turn += TAU / limbs + rng.randf_range(-0.3, 0.3)
		var out := Vector3(cos(turn), 0, sin(turn))
		var up := rng.randf_range(0.75, 1.25) if i > 0 else 2.6
		var end := top + (out + Vector3.UP * up).normalized() * h * rng.randf_range(0.32, 0.4)
		var mid := top.lerp(end, 0.5) + out * h * 0.03
		var curve := func(t: float) -> Vector3: return top.lerp(mid, t).lerp(mid.lerp(end, t), t)
		bark.tube(curve, func(t: float) -> float: return lerpf(r0 * 0.5, r0 * 0.12, t), 5, 4)
		for s in 2:  # 잔가지
			var from: Vector3 = curve.call(rng.randf_range(0.4, 0.75))
			var side := (out.rotated(Vector3.UP, rng.randf_range(0.5, 1.1) * (1 if s == 0 else -1)) + Vector3.UP * rng.randf_range(0.2, 0.9)).normalized()
			var tip := from + side * h * rng.randf_range(0.14, 0.2)
			bark.tube(func(t: float) -> Vector3: return from.lerp(tip, t), func(t: float) -> float: return lerpf(r0 * 0.2, 0.012, t), 4, 2)
	# 잎 뭉치: 수관 타원체의 겉쪽에 고르게(황금각), 밖을 향해
	var n := 58
	for i in n:
		var v := 1.0 - 2.0 * (i + 0.5) / n
		if v < -0.62:
			continue
		var a := i * 2.39996 + rng.randf_range(-0.3, 0.3)
		var ring := sqrt(1.0 - v * v)
		var dir := Vector3(cos(a) * ring, v, sin(a) * ring)
		var depth := rng.randf_range(0.42, 0.82) * (1.0 + 0.16 * sin(a * 3.0 + i))
		var at := crown + dir * size * depth
		var grow := (dir + Vector3.UP * 0.35).normalized()
		leaf.cluster(at, grow, h * rng.randf_range(0.21, 0.28), LEAF_CARDS[leaf_kind if rng.randf() < 0.8 else (leaf_kind + 1) % 2], crown, size, rng)
	return [bark.part(_bark("oak")), leaf.part(leaf_material(), true)]


static func _bush(rng: RandomNumberGenerator, h: float) -> Array:
	var leaf := Builder.new()
	var crown := Vector3(0, h * 0.35, 0)
	var size := Vector3(h * 0.8, h * 0.75, h * 0.8)
	var n := 11
	for i in n:
		var a := i * 2.39996 + rng.randf_range(-0.3, 0.3)
		var out := Vector3(cos(a), 0, sin(a))
		var tilt := lerpf(0.15, 1.15, float(i) / n)
		var grow := (out * tilt + Vector3.UP).normalized()
		leaf.cluster(out * h * 0.12 * tilt + Vector3(0, -0.04, 0), grow, h * rng.randf_range(0.78, 1.0), LEAF_CARDS[BERRY_CARD if i % 3 > 0 else 1], crown, size, rng)
	return [leaf.part(leaf_material(), true)]


# ---------------------------------------------------------------- 재질·먼 모양

static func leaf_material() -> ShaderMaterial:
	if _leaf_mat == null:
		_leaf_mat = ShaderMaterial.new()
		_leaf_mat.shader = LEAF_SHADER
		_leaf_mat.set_shader_parameter("cards", FOLIAGE)
		_leaf_mat.set_shader_parameter("lod_distance", LOD_DISTANCE)
	return _leaf_mat


static func _bark(kind: String) -> ShaderMaterial:
	if not _bark_mats.has(kind):
		var m := ShaderMaterial.new()
		m.shader = BARK_SHADER
		m.set_shader_parameter("bark", load(BARK[kind][0]))
		m.set_shader_parameter("bark_normal", load(BARK[kind][1]))
		m.set_shader_parameter("lod_distance", LOD_DISTANCE)
		_bark_mats[kind] = m
	return _bark_mats[kind]


static func far_material() -> ShaderMaterial:
	if _far_mat == null:
		_far_mat = ShaderMaterial.new()
		_far_mat.shader = FAR_SHADER
		_far_mat.set_shader_parameter("trees", FAR)
		_far_mat.set_shader_parameter("lod_distance", LOD_DISTANCE)
	return _far_mat


## 먼 나무: 그림(칸 index) 두 장을 엇갈려 세운다. side = 그림에 담긴 정사각형 한 변(m, 밑동이 아래 가운데).
## index가 -1이면 UV를 칸 하나 기준(0~1)으로 두고 셰이더가 나무마다 칸을 고른다(Horizon의 배경 나무).
static func far_mesh(index: int, side: float) -> ArrayMesh:
	var b := Builder.new()
	var cell := Vector2(1.0 / FAR_GRID.x, 1.0 / FAR_GRID.y)
	var r := Rect2(0, 0, 1, 1) if index < 0 else Rect2(Vector2(index % FAR_GRID.x, index / FAR_GRID.x) * cell, cell).grow(-0.001)
	for i in 2:
		var across := Vector3(1, 0, 0).rotated(Vector3.UP, i * PI * 0.5 + 0.3)
		var o := -across * side * 0.5
		var up := Vector3.UP * side
		b.quad([o, o + across * side, o + across * side + up, o + up],
			[Vector2(r.position.x, r.end.y), r.end, Vector2(r.end.x, r.position.y), r.position],
			[(-across * 0.6 + Vector3.UP * 0.5).normalized(), (across * 0.6 + Vector3.UP * 0.5).normalized(), (across * 0.4 + Vector3.UP).normalized(), (-across * 0.4 + Vector3.UP).normalized()],
			[Color(1, 0, 0), Color(1, 0, 0), Color(1, 1, 0), Color(1, 1, 0)])
	var mesh := b.mesh()
	mesh.surface_set_material(0, far_material())
	return mesh


## 그림 칸 하나에 담는 정사각형 한 변(m): 나무 높이와 너비 중 큰 쪽.
static func far_side(tree_parts: Array) -> float:
	var box := ModelLibrary.parts_aabb(tree_parts)
	var wide := 2.0 * maxf(maxf(absf(box.position.x), absf(box.end.x)), maxf(absf(box.position.z), absf(box.end.z)))
	return maxf(box.end.y, wide) * 1.02


# ---------------------------------------------------------------- 메시 만들기

## 정점 배열을 모으는 도우미. 정점 색: r = 그늘(0 어두움 ~ 1), g = 바람에 흔들리는 정도, b = 흔들림 시각 차이.
class Builder:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var tans := PackedFloat32Array()
	var uvs := PackedVector2Array()
	var cols := PackedColorArray()

	func vertex(p: Vector3, n: Vector3, uv: Vector2, c: Color, t := Vector3.RIGHT) -> void:
		verts.append(p)
		norms.append(n)
		uvs.append(uv)
		cols.append(c)
		tans.append_array([t.x, t.y, t.z, -1.0])

	## 점 넷(차례로 도는 순서)의 면.
	func quad(p: Array, uv: Array, n: Array, c: Array) -> void:
		for i: int in [0, 2, 1, 0, 3, 2]:
			vertex(p[i], n[i], uv[i], c[i])

	## 곡선 path(0~1)를 따라가는 원통. radius(0~1) = 반지름.
	func tube(path: Callable, radius: Callable, sides: int, rings: int) -> void:
		var rows: Array = []
		var run := 0.0
		var prev: Vector3 = path.call(0.0)
		for j in rings + 1:
			var t := float(j) / rings
			var at: Vector3 = path.call(t)
			run += at.distance_to(prev)
			prev = at
			var along: Vector3 = ((path.call(minf(t + 0.05, 1.0)) as Vector3) - path.call(maxf(t - 0.05, 0.0))).normalized()
			var x := along.cross(Vector3.FORWARD if absf(along.z) < 0.9 else Vector3.RIGHT).normalized()
			var z := x.cross(along).normalized()
			var row: Array = []
			for i in sides + 1:
				var a := TAU * i / sides
				var n := x * cos(a) + z * sin(a)
				row.append([at + n * float(radius.call(t)), n, Vector2(float(i) / sides, -run / 1.4), (z * cos(a) - x * sin(a)).normalized()])
			rows.append(row)
		for j in rings:
			for i in sides:
				for q: Array in [rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j][i], rows[j + 1][i + 1], rows[j + 1][i]]:  # 바깥에서 볼 때 시계 방향
					vertex(q[0], q[1], q[2], Color.WHITE, q[3])

	## 전나무 가지 카드: at에서 방위 turn, 올려본 각 pitch로 뻗고 끝으로 갈수록 처진다. roll = 축을 따라 비튼 각.
	func branch(at: Vector3, turn: float, pitch: float, length: float, roll: float, card: Rect2, rng: RandomNumberGenerator, light: float) -> void:
		var flat := Vector3(cos(turn), 0, sin(turn))
		var dir := flat * cos(pitch) + Vector3.UP * sin(pitch)
		var across := dir.cross(Vector3.UP).normalized() if absf(dir.y) < 0.98 else Vector3(-sin(turn), 0, cos(turn))
		across = across.rotated(dir, roll)
		var half := length * 0.29
		var sag := Vector3.DOWN * length * 0.13 * cos(pitch)
		var phase := rng.randf()
		var steps := 2
		var rows: Array = []
		for s in steps + 1:
			var t := float(s) / steps
			var c := at + dir * length * t + sag * t * t
			var n := (flat * (0.35 + 0.35 * t) + Vector3.UP * 0.8).normalized()
			var col := Color(lerpf(0.42, 1.0, t) * light, t * 0.8 + 0.1, phase)
			for k: float in [-1.0, 1.0]:
				rows.append([c + across * half * k, (n + across * k * 0.25).normalized(), card.position + card.size * Vector2(t * 0.99, 0.5 + 0.48 * k), col])
		for s in steps:
			var r := s * 2
			for i: int in [r, r + 1, r + 3, r, r + 3, r + 2]:
				vertex(rows[i][0], rows[i][1], rows[i][2], rows[i][3])

	## 잎 뭉치: grow 쪽으로 자란 카드 두 장을 엇갈려. 법선은 수관 가운데에서 바깥으로(둥근 덩어리처럼 빛을 받게).
	func cluster(at: Vector3, grow: Vector3, size: float, card: Rect2, crown: Vector3, radii: Vector3, rng: RandomNumberGenerator) -> void:
		var x := grow.cross(Vector3.UP if absf(grow.y) < 0.95 else Vector3.RIGHT).normalized().rotated(grow, rng.randf() * PI)
		var phase := rng.randf()
		for i in 2:
			var side := x.rotated(grow, i * PI * 0.5) * size * 0.5
			var p: Array = [at - side, at + side, at + side + grow * size, at - side + grow * size]
			var n: Array = []
			var c: Array = []
			for q: Vector3 in p:
				var d := (q - crown) / radii
				n.append((d.normalized() + Vector3.UP * 0.35).normalized())
				c.append(Color(clampf(0.34 + 0.52 * d.length() + 0.16 * d.y, 0.3, 1.0), clampf(d.length() * 0.6, 0.15, 1.0), phase))
			var m := 0.004
			quad(p, [Vector2(card.position.x + m, card.end.y - m), Vector2(card.end.x - m, card.end.y - m), Vector2(card.end.x - m, card.position.y + m), Vector2(card.position.x + m, card.position.y + m)], n, c)

	func mesh() -> ArrayMesh:
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = verts
		arrays[Mesh.ARRAY_NORMAL] = norms
		arrays[Mesh.ARRAY_TANGENT] = tans
		arrays[Mesh.ARRAY_TEX_UV] = uvs
		arrays[Mesh.ARRAY_COLOR] = cols
		var out := ArrayMesh.new()
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		return out

	func part(mat: Material, leaf := false) -> Dictionary:
		var m := mesh()
		m.surface_set_material(0, mat)
		return {"mesh": m, "xform": Transform3D.IDENTITY, "material": mat, "leaf": leaf}
