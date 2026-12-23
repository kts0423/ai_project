## 도형을 조립해 메시를 만드는 도구들의 공통 부분(개발용): 재질마다 면 하나로 모으고 정점 색으로 칠한다.
## 재질은 assets/materials/*.tres를 함께 써서(메시에는 경로만 남음) 모델이 늘어도 재질 수가 그대로다.
extends SceneTree

const MATERIALS := "res://assets/materials/"
## 이름: [그림, 요철, 그림 한 장의 크기(m), 밝기 배율, 금속, 거칠기, 양면]
const LOOKS := {
	"paint": ["polyhaven/paint.jpg", "polyhaven/paint_nor.jpg", 2.2, 1.12, 0.15, 0.7, false],
	"tier": ["polyhaven/paint.jpg", "polyhaven/paint_nor.jpg", 2.2, 1.12, 0.0, 0.7, false],  # 등급 색을 바꿔 끼우는 띠
	"steel": ["polyhaven/paint.jpg", "polyhaven/paint_nor.jpg", 1.2, 1.12, 0.55, 0.45, false],
	"cloth": ["hands/cloth.jpg", "hands/cloth_nor.jpg", 0.32, 1.1, 0.0, 0.95, false],
	"canopy": ["hands/cloth.jpg", "hands/cloth_nor.jpg", 1.1, 1.1, 0.0, 0.95, true],
	"timber": ["polyhaven/weathered_planks_diff_1k.jpg", "polyhaven/weathered_planks_nor.jpg", 1.6, 2.1, 0.0, 0.92, false],
	"board": ["held/raw_wood_diff.jpg", "held/raw_wood_nor.jpg", 0.0, 1.55, 0.0, 0.9, false],  # 판자 한 장: 긴 쪽을 따라 결이 흐름(UV)
	"bark": ["nature/pine_bark_diff_1k.jpg", "nature/pine_bark_nor_gl_1k.jpg", 1.3, 1.9, 0.0, 0.95, false],
	"stone": ["polyhaven/rustic_stone_wall_02_diff_1k.jpg", "polyhaven/rustic_stone_wall_02_nor.jpg", 1.8, 1.35, 0.0, 0.95, false],
	"leaf": ["polyhaven/paint_soft.jpg", "polyhaven/paint_nor.jpg", 0.9, 1.12, 0.0, 0.8, true],
	"gloss": ["polyhaven/paint_soft.jpg", "polyhaven/paint_nor.jpg", 0.9, 1.12, 0.0, 0.38, false],  # 열매·법랑·유리알
	"soil": ["polyhaven/asphalt_01_diff_1k.jpg", "polyhaven/asphalt_01_nor.jpg", 0.8, 1.9, 0.0, 1.0, false],
	"gunmetal": ["held/steel_diff.jpg", "held/steel_nor.jpg", 0.25, 2.4, 0.45, 0.5, false],
}

var _tools := {}  # 재질 이름 -> SurfaceTool
var _order: PackedStringArray = []
var _rng := RandomNumberGenerator.new()
var lift := Vector3.ZERO  # 다 만든 뒤 원점을 옮기는 만큼


func begin(rng_seed := 1) -> void:
	_tools.clear()
	_order.clear()
	lift = Vector3.ZERO
	_rng.seed = rng_seed


static func col(hex: String, tone := 0.0) -> Color:
	var c := Color(hex)
	return c.darkened(-tone) if tone < 0.0 else c.lightened(tone)


## 조금씩 다른 색(판자·통나무마다).
func vary(c: Color, amount := 0.08) -> Color:
	var k := 1.0 + _rng.randf_range(-amount, amount)
	return Color(clampf(c.r * k, 0, 1), clampf(c.g * k, 0, 1), clampf(c.b * k, 0, 1))


func _st(mat: String) -> SurfaceTool:
	if not _tools.has(mat):
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		_tools[mat] = st
		_order.append(mat)
	return _tools[mat]


## 삼각형 하나. 법선 쪽이 앞이 되게 도는 방향을 맞춘다.
func tri(mat: String, p: Array, n: Array, c: Array, uv: Array = []) -> void:
	var face: Vector3 = (p[1] - p[0]).cross(p[2] - p[0])
	if face.length_squared() < 1e-14:
		return
	var st := _st(mat)
	var order := [0, 2, 1] if face.dot(n[0] + n[1] + n[2]) > 0.0 else [0, 1, 2]
	for i: int in order:
		st.set_normal((n[i] as Vector3).normalized())
		st.set_color(c[i])
		st.set_uv(uv[i] if not uv.is_empty() else Vector2.ZERO)
		st.add_vertex(p[i] + lift)


func quad(mat: String, a: Vector3, b: Vector3, c: Vector3, d: Vector3, n: Vector3, color: Color, uv: Array = []) -> void:
	var u := uv if not uv.is_empty() else [Vector2.ZERO, Vector2.ZERO, Vector2.ZERO, Vector2.ZERO]
	tri(mat, [a, b, c], [n, n, n], [color, color, color], [u[0], u[1], u[2]])
	tri(mat, [a, c, d], [n, n, n], [color, color, color], [u[0], u[2], u[3]])


## 상자. bevel > 0이면 모서리를 깎는다(빛을 받아 덜 딱딱해 보임).
func box(mat: String, size: Vector3, xf: Transform3D, color: Color, bevel := 0.0) -> void:
	var h := size * 0.5
	var b := minf(bevel, minf(h.x, minf(h.y, h.z)) * 0.9)
	var shift := Vector2(_rng.randf(), _rng.randf()) if mat == "board" else Vector2.ZERO
	var at := func(s: Vector3, axis: int) -> Vector3:  # 꼭짓점 s에서 axis 면에 놓인 점
		var v := h * s
		for k in 3:
			if k != axis:
				v[k] -= b * s[k]
		return xf * v
	for axis in 3:
		var u := (axis + 1) % 3
		var w := (axis + 2) % 3
		for s: float in [-1.0, 1.0]:
			var q: Array = []
			for e: Array in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]:
				var v := Vector3.ZERO
				v[axis] = s
				v[u] = e[0]
				v[w] = e[1]
				q.append(at.call(v, axis))
			var n := Vector3.ZERO
			n[axis] = s
			quad(mat, q[0], q[1], q[2], q[3], xf.basis * n, color, _grain(size, u, w, shift) if mat == "board" else [])
	if b <= 0.0:
		return
	var edge := color.lightened(0.08)
	for axis in 3:  # axis와 나란한 모서리 넷
		var u := (axis + 1) % 3
		var w := (axis + 2) % 3
		for su: float in [-1.0, 1.0]:
			for sw: float in [-1.0, 1.0]:
				var lo := Vector3.ZERO
				lo[axis] = -1.0
				lo[u] = su
				lo[w] = sw
				var hi := lo
				hi[axis] = 1.0
				var n := Vector3.ZERO
				n[u] = su
				n[w] = sw
				quad(mat, at.call(lo, u), at.call(hi, u), at.call(hi, w), at.call(lo, w), xf.basis * n, edge)
	for i in 8:
		var s := Vector3(1.0 if i & 1 else -1.0, 1.0 if i & 2 else -1.0, 1.0 if i & 4 else -1.0)
		var n := xf.basis * s
		tri(mat, [at.call(s, 0), at.call(s, 1), at.call(s, 2)], [n, n, n], [edge, edge, edge])


const BOARD := 0.7  # 판자 그림 한 장의 크기(m)

## 판자 면의 네 점(-u-w, +u-w, +u+w, -u+w)의 그림 자리: 결(그림의 세로)이 긴 쪽을 따른다.
static func _grain(size: Vector3, u: int, w: int, shift: Vector2) -> Array:
	var out: Array = []
	for e: Array in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]:
		var a := float(e[0]) * size[u] / BOARD
		var b := float(e[1]) * size[w] / BOARD
		out.append(shift + (Vector2(b, a) if size[u] > size[w] else Vector2(a, b)))
	return out


static func at(x: float, y: float, z: float, basis := Basis()) -> Transform3D:
	return Transform3D(basis, Vector3(x, y, z))


static func turn(x: float, y: float, z: float) -> Basis:
	return Basis.from_euler(Vector3(deg_to_rad(x), deg_to_rad(y), deg_to_rad(z)))


## 고리들을 이어 붙인 매끈한 겉. rings = 같은 수의 점으로 된 고리들, colors = 색 하나, 또는 func(고리, 칸) -> Color.
func loft(mat: String, rings: Array, colors: Variant, cap_start := true, cap_end := true, two_sided := false) -> void:
	var rows := rings.size()
	var cols: int = rings[0].size()
	var acc: Array = []
	for r in rows:
		var row := PackedVector3Array()
		row.resize(cols)
		acc.append(row)
	var mids: Array[Vector3] = []
	for r in rows:
		var m := Vector3.ZERO
		for p: Vector3 in rings[r]:
			m += p
		mids.append(m / cols)
	var out := 0.0
	for r in rows - 1:
		for i in cols:
			var j := (i + 1) % cols
			var n: Vector3 = (rings[r + 1][j] - rings[r][i]).cross(rings[r + 1][i] - rings[r][j])
			out += n.dot((rings[r][i] + rings[r + 1][j]) * 0.5 - (mids[r] + mids[r + 1]) * 0.5)
			for e: Array in [[r, i], [r, j], [r + 1, i], [r + 1, j]]:
				acc[e[0]][e[1]] += n
	var sgn := 1.0 if out >= 0.0 else -1.0
	for r in rows - 1:
		for i in cols:
			var j := (i + 1) % cols
			var c: Color = colors if colors is Color else (colors as Callable).call(r, i)
			var a: Vector3 = rings[r][i]
			var b: Vector3 = rings[r][j]
			var d: Vector3 = rings[r + 1][i]
			var e: Vector3 = rings[r + 1][j]
			var ua := Vector2(i * 2.0 / cols, r * 0.7)
			var ub := Vector2((i + 1) * 2.0 / cols, r * 0.7)
			var down := Vector2(0, 0.7)
			tri(mat, [a, b, e], [acc[r][i] * sgn, acc[r][j] * sgn, acc[r + 1][j] * sgn], [c, c, c], [ua, ub, ub + down])
			tri(mat, [a, e, d], [acc[r][i] * sgn, acc[r + 1][j] * sgn, acc[r + 1][i] * sgn], [c, c, c], [ua, ub + down, ua + down])
	if two_sided:
		return
	for side: Array in [[cap_start, 0, 1], [cap_end, rows - 1, rows - 2]]:
		if not side[0]:
			continue
		var c: Color = colors if colors is Color else (colors as Callable).call(mini(side[1], rows - 2), 0)
		var n := (mids[side[1]] - mids[side[2]]).normalized()
		for i in cols:
			tri(mat, [mids[side[1]], rings[side[1]][i], rings[side[1]][(i + 1) % cols]], [n, n, n], [c, c, c])


static func circle(r: float, sides: int, xf: Transform3D, phase := 0.0) -> PackedVector3Array:
	var out := PackedVector3Array()
	for i in sides:
		var a := TAU * i / sides + phase
		out.append(xf * Vector3(cos(a) * r, sin(a) * r, 0))
	return out


## 모서리가 둥근 네모꼴 고리(xf의 XY 평면). k = 2면 타원, 클수록 네모.
static func squircle(hw: float, hh: float, k: float, sides: int, xf: Transform3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	for i in sides:
		var a := TAU * (i + 0.5) / sides
		var c := cos(a)
		var s := sin(a)
		out.append(xf * Vector3(signf(c) * pow(absf(c), 2.0 / k) * hw, signf(s) * pow(absf(s), 2.0 / k) * hh, 0))
	return out


## a에서 b로 뻗은 (잘린) 원뿔.
func rod(mat: String, a: Vector3, b: Vector3, r0: float, r1: float, sides: int, color: Variant, caps := true) -> void:
	var d := (b - a).normalized()
	var basis := Basis.looking_at(d, Vector3.UP if absf(d.y) < 0.95 else Vector3.RIGHT)
	loft(mat, [circle(r0, sides, Transform3D(basis, a)), circle(r1, sides, Transform3D(basis, b))], color, caps, caps)


## 점들을 따라가는 띠나 관. hw·hh = 단면 반폭·반두께(hh 방향 = up).
func strap(mat: String, pts: Array, hw: float, hh: float, up: Vector3, color: Color, sides := 4) -> void:
	var rings: Array = []
	for i in pts.size():
		var d: Vector3 = (pts[mini(i + 1, pts.size() - 1)] - pts[maxi(i - 1, 0)]).normalized()
		var side := d.cross(up)
		side = side.normalized() if side.length() > 0.01 else d.cross(Vector3.RIGHT).normalized()
		var v := side.cross(d).normalized()
		var ring := PackedVector3Array()
		for k in sides:
			var a := TAU * (k + 0.5) / sides
			var norm := cos(PI / sides) if sides == 4 else 1.0
			ring.append(pts[i] + side * (cos(a) / norm * hw) + v * (sin(a) / norm * hh))
		rings.append(ring)
	loft(mat, rings, color)


## 통조림처럼 도는 겉(축 = xf의 Y). profile = [반지름, 높이] 목록.
func lathe(mat: String, profile: Array, sides: int, xf: Transform3D, color: Variant, caps := true) -> void:
	var rings: Array = []
	var lie := Basis(Vector3.RIGHT, -PI * 0.5)
	for p: Array in profile:
		rings.append(circle(maxf(p[0], 0.0005), sides, xf * Transform3D(lie, Vector3(0, p[1], 0))))
	loft(mat, rings, color, caps, caps)


static func look(name: String) -> StandardMaterial3D:
	var path := MATERIALS + name + ".tres"
	if ResourceLoader.exists(path):
		return load(path)
	var e: Array = LOOKS[name]
	var m := StandardMaterial3D.new()
	m.albedo_texture = load("res://assets/textures/" + str(e[0]))
	m.albedo_color = Color(e[3], e[3], e[3])
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = true
	m.normal_enabled = true
	m.normal_texture = load("res://assets/textures/" + str(e[1]))
	m.metallic = e[4]
	m.roughness = e[5]
	if float(e[2]) > 0.0:
		m.uv1_triplanar = true
		m.uv1_scale = Vector3.ONE / float(e[2])
		m.uv1_triplanar_sharpness = 4.0
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	if e[6]:
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
	DirAccess.make_dir_recursive_absolute(MATERIALS)
	ResourceSaver.save(m, path)
	m.take_over_path(path)
	return m


## 모은 면들로 메시를 만들어 저장한다. 거리별 단계는 Godot가 줄인다.
func finish(path: String, names := {}) -> ArrayMesh:
	var im := ImporterMesh.new()
	var tris := 0
	for mat in _order:
		var st: SurfaceTool = _tools[mat]
		st.index()
		if mat == "board":
			st.generate_tangents()
		var arrays := st.commit_to_arrays()
		tris += (arrays[Mesh.ARRAY_INDEX] as PackedInt32Array).size() / 3
		var material: Material = load(MATERIALS + mat + ".tres") if not LOOKS.has(mat) else look(mat)
		im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, material, str(names.get(mat, mat)))
	im.generate_lods(60.0, 60.0, [])
	var mesh := im.get_mesh()
	DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	ResourceSaver.save(mesh, path, ResourceSaver.FLAG_COMPRESS)
	var b := mesh.get_aabb()
	print("%s: 면 %d, 삼각형 %d, 상자 %s ~ %s" % [path.get_file(), _order.size(), tris, b.position.snappedf(0.01), b.end.snappedf(0.01)])
	return mesh
