## 가구, 단계가 오른 작업대, 새 기계의 겉모습. 단순한 조각을 StructurePiece에 붙인다(앞 = -Z, 지을 때 플레이어 쪽).
class_name HomeLook
extends RefCounted

const STEEL := Color(0.55, 0.6, 0.63)
const DARK := Color(0.15, 0.16, 0.17)
const WOOD := Color(0.5, 0.36, 0.22)
const BRASS := Color(0.66, 0.54, 0.27)
const YELLOW := Color(0.72, 0.56, 0.16)


## 상태등 자리
const LAMPS := {"ore_drill": Vector3(0.36, 2.55, -0.43), "stove": Vector3(0.34, 1.13, 0.29)}

static var _baked: Dictionary = {}  # 종류 -> 메시(재질마다 표면 하나). 같은 종류는 메시를 함께 쓴다


## 조각들을 재질별로 모아 메시 하나로 만든다.
class Batch:
	var tools: Dictionary = {}  # 재질 -> SurfaceTool

	func put(mesh: Mesh, at: Transform3D, mat: Material) -> void:
		if not tools.has(mat):
			tools[mat] = SurfaceTool.new()
			tools[mat].begin(Mesh.PRIMITIVE_TRIANGLES)
		tools[mat].append_from(mesh, 0, at)

	func bake() -> ArrayMesh:
		var out := ArrayMesh.new()
		for mat: Material in tools:
			tools[mat].index()
			tools[mat].commit(out)
			out.surface_set_material(out.get_surface_count() - 1, mat)
		return out


static func _at(x: float, y: float, z: float, b := Basis.IDENTITY) -> Transform3D:
	return Transform3D(b, Vector3(x, y, z))


static func _mat(c: Color, coat: String) -> Material:
	match coat:
		"glow": return PieceFittings._flat_mat(c, true)
		"": return PieceFittings._flat_mat(c)
	return SurfaceMaterials.coated(coat, c)


static func _box(p: Batch, size: Vector3, at: Transform3D, c: Color, coat := "paint") -> void:
	var m := BoxMesh.new()
	m.size = size
	p.put(m, at, _mat(c, coat))


static func _rod(p: Batch, top: float, bottom: float, height: float, at: Transform3D, c: Color, coat := "paint", sides := 12) -> void:
	var m := CylinderMesh.new()
	m.top_radius = top
	m.bottom_radius = bottom
	m.height = height
	m.radial_segments = sides
	m.rings = 1
	p.put(m, at, _mat(c, coat))


static var _paint := Color.TRANSPARENT  # 지금 굽는 가구에 칠할 색(투명 = 원래 색)


## 칠하면 바뀌는 자리의 색.
static func _dye(c: Color) -> Color:
	return _paint if _paint.a > 0.0 else c


static func _mesh(key: String, fill: Callable, color_id := "") -> ArrayMesh:
	var ck := key if color_id.is_empty() else "%s|%s" % [key, color_id]
	if not _baked.has(ck):
		_paint = Color.TRANSPARENT if color_id.is_empty() else DecorDB.color(color_id)
		var b := Batch.new()
		fill.call(b)
		_baked[ck] = b.bake()
		_paint = Color.TRANSPARENT
	return _baked[ck]


static func _show(piece: StructurePiece, key: String, fill: Callable) -> void:
	var mi := MeshInstance3D.new()
	mi.name = "HomeLook"
	mi.mesh = _mesh(key, fill)
	piece.add_child(mi)


## 가구의 칠한 색(piece.color)에 맞는 메시로 바꾼다. 여기서 만들지 않은 종류면 아무 일도 없다.
static func repaint(piece: StructurePiece, sz: Vector3) -> void:
	var fill := _fill_of(piece.type, sz)
	var mi := piece.get_node_or_null("HomeLook") as MeshInstance3D
	if fill.is_valid() and mi != null:
		mi.mesh = _mesh(piece.type, fill, piece.color)


static func _fill_of(type: String, sz: Vector3) -> Callable:
	match type:
		"ore_drill": return _ore_drill.bind(sz)
		"stove": return _stove.bind(sz)
		"storage_big": return _big_storage.bind(sz)
		"chair": return _chair.bind(sz)
		"table": return _table.bind(sz)
		"rug": return _rug.bind(sz)
		"shelf": return _shelf.bind(sz)
		"planter": return _planter.bind(sz)
		"sofa": return _sofa.bind(sz)
		"fireplace": return _fireplace.bind(sz)
		"tent": return _tent.bind(sz)
		"outpost_flag": return _flag.bind(sz)
		"service_bay": return _service_bay.bind(sz)
	return Callable()


## 이 종류의 모습을 여기서 만들면 true(기본 상자는 숨긴다).
static func build(piece: StructurePiece, type: String, sz: Vector3) -> bool:
	var fill := _fill_of(type, sz)
	if not fill.is_valid():
		return false
	_show(piece, type, fill)
	if piece.grounded and not type in ["tent", "outpost_flag"]:  # 경사진 땅에서 바닥 틈이 보이지 않게
		_show(piece, type + "/foot", func(b: Batch) -> void: _box(b, Vector3(sz.x * 0.94, 0.7, sz.z * 0.94), _at(0, -0.34, 0), DARK))
	if LAMPS.has(type):
		piece.fittings.add_lamp(LAMPS[type])
	return true


static func grow_bench(piece: StructurePiece, sz: Vector3, level: int) -> void:
	_show(piece, "bench%d" % level, _bench.bind(sz, level))


## 작업대 2단계: 뒤에 공구 걸이판과 등, 옆에 부품 통. 3단계: 화면과 측정 장비, 돋보기 등.
static func _bench(p: Batch, sz: Vector3, level: int) -> void:
	var back := sz.z * 0.5 - 0.02
	for x: float in [-1.0, 1.0]:
		_box(p, Vector3(0.06, 1.1, 0.06), _at(x * (sz.x * 0.5 - 0.03), sz.y - 0.15 + 0.55, back), STEEL)
	_box(p, Vector3(sz.x, 0.62, 0.03), _at(0, sz.y + 0.5, back), Color(0.36, 0.42, 0.38) if level == 2 else Color(0.24, 0.29, 0.34))
	# 걸이판에 걸린 렌치와 톱니바퀴
	for i in 4:
		var x := -0.42 + i * 0.13
		_box(p, Vector3(0.025, 0.2 + 0.04 * (i % 2), 0.018), _at(x, sz.y + 0.52, back - 0.03), STEEL)
		_box(p, Vector3(0.055, 0.05, 0.02), _at(x, sz.y + 0.63 + 0.02 * (i % 2), back - 0.03), STEEL)
	var turn := Basis(Vector3.RIGHT, PI * 0.5)
	for g: Array in [[0.18, 0.56, 0.1], [0.37, 0.46, 0.075]]:
		_rod(p, g[2], g[2], 0.03, _at(g[0], sz.y + g[1], back - 0.035, turn), BRASS, "paint", 14)
		for i in 8:
			var a := TAU * i / 8.0
			_box(p, Vector3(0.03, 0.03, 0.03), _at(g[0] + cos(a) * float(g[2]), sz.y + float(g[1]) + sin(a) * float(g[2]), back - 0.035, Basis(Vector3.BACK, a)), BRASS)
		_rod(p, 0.022, 0.022, 0.04, _at(g[0], sz.y + g[1], back - 0.04, turn), DARK, "paint", 8)
	# 위에 단 긴 등
	_box(p, Vector3(sz.x * 0.8, 0.05, 0.16), _at(0, sz.y + 0.93, back - 0.12), DARK)
	_box(p, Vector3(sz.x * 0.72, 0.02, 0.09), _at(0, sz.y + 0.9, back - 0.12), Color(1.0, 0.95, 0.82), "glow")
	if level < 3:
		return
	# 화면과 자판, 세 줄 눈금
	_box(p, Vector3(0.44, 0.3, 0.05), _at(0.2, sz.y + 0.22, 0.16, Basis(Vector3.RIGHT, 0.12)), DARK)
	_box(p, Vector3(0.38, 0.24, 0.01), _at(0.2, sz.y + 0.217, 0.131, Basis(Vector3.RIGHT, 0.12)), Color(0.12, 0.45, 0.42), "glow")
	for i in 3:
		_box(p, Vector3(0.1 + 0.06 * i, 0.018, 0.005), _at(0.1 + 0.03 * i, sz.y + 0.29 - i * 0.055, 0.124 + i * 0.006), Color(0.7, 1.0, 0.85), "glow")
	# 돋보기 등
	_rod(p, 0.05, 0.06, 0.03, _at(-0.42, sz.y - 0.12, -0.3), DARK)
	_box(p, Vector3(0.02, 0.42, 0.02), _at(-0.42, sz.y + 0.08, -0.3), STEEL)
	_box(p, Vector3(0.3, 0.02, 0.02), _at(-0.28, sz.y + 0.28, -0.3), STEEL)
	var ring := TorusMesh.new()
	ring.inner_radius = 0.055
	ring.outer_radius = 0.08
	ring.rings = 16
	ring.ring_segments = 6
	p.put(ring, _at(-0.1, sz.y + 0.25, -0.3), _mat(Color(0.9, 0.95, 1.0), "glow"))


## 광맥 채굴기: 네 다리 탑 가운데로 내려가는 굵은 드릴, 옆에 전동기와 광석 받는 통.
static func _ore_drill(p: Batch, sz: Vector3) -> void:
	var h := sz * 0.5
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			_box(p, Vector3(0.28, 0.1, 0.28), _at(x * (h.x - 0.14), 0.05, z * (h.z - 0.14)), DARK)
			var foot := Vector3(x * (h.x - 0.14), 0.05, z * (h.z - 0.14))
			var top := Vector3(x * 0.3, sz.y - 0.1, z * 0.3)
			_beam(p, foot, top, 0.09, YELLOW)
	for y: float in [0.9, 1.7]:  # 가로대: 위로 갈수록 좁다
		var k := lerpf(h.x - 0.14, 0.3, (y - 0.05) / (sz.y - 0.15))
		for s: float in [-1.0, 1.0]:
			_beam(p, Vector3(-k, y, s * k), Vector3(k, y, s * k), 0.05, YELLOW)
			_beam(p, Vector3(s * k, y, -k), Vector3(s * k, y, k), 0.05, YELLOW)
	_box(p, Vector3(0.8, 0.14, 0.8), _at(0, sz.y - 0.05, 0), YELLOW)
	_rod(p, 0.2, 0.2, 0.34, _at(0, sz.y + 0.18, 0), DARK)
	_rod(p, 0.22, 0.22, 0.05, _at(0, sz.y + 0.37, 0), STEEL)
	_rod(p, 0.09, 0.09, sz.y - 0.7, _at(0, 0.65 + (sz.y - 0.7) * 0.5, 0), STEEL)
	_rod(p, 0.3, 0.05, 0.75, _at(0, 0.3, 0), STEEL)
	for i in 9:  # 드릴 날
		var a := i * 0.9
		var r := lerpf(0.08, 0.29, i / 8.0)
		_box(p, Vector3(0.2, 0.03, 0.09), _at(cos(a) * r, 0.02 + i * 0.075, sin(a) * r, Basis(Vector3.UP, -a) * Basis(Vector3.RIGHT, 0.4)), DARK)
	# 광석 통과 배출관
	_box(p, Vector3(0.62, 0.5, 0.4), _at(0, 0.3, -h.z + 0.2), Color(0.32, 0.3, 0.26))
	_box(p, Vector3(0.54, 0.04, 0.32), _at(0, 0.53, -h.z + 0.2), Color(0.45, 0.27, 0.18), "")
	_box(p, Vector3(0.24, 0.06, 0.62), _at(0, 0.78, -h.z + 0.42, Basis(Vector3.RIGHT, -0.5)), STEEL)


## 두 점을 잇는 네모 막대.
static func _beam(p: Batch, a: Vector3, b: Vector3, w: float, c: Color) -> void:
	var up := (b - a).normalized()
	var side := up.cross(Vector3.FORWARD if absf(up.dot(Vector3.FORWARD)) < 0.9 else Vector3.RIGHT).normalized()
	_box(p, Vector3(w, a.distance_to(b), w), Transform3D(Basis(side, up, side.cross(up)), (a + b) * 0.5), c)


## 전기 조리기: 오븐 문과 손잡이, 위에 화구 넷과 냄비.
static func _stove(p: Batch, sz: Vector3) -> void:
	var body := _dye(Color(0.72, 0.74, 0.71))
	var front := -sz.z * 0.5
	_box(p, Vector3(sz.x, sz.y - 0.1, sz.z), _at(0, 0.05 + sz.y * 0.5, 0), body)
	_box(p, Vector3(sz.x * 0.92, 0.1, sz.z * 0.9), _at(0, 0.05, 0), DARK)
	_box(p, Vector3(sz.x * 0.84, sz.y * 0.5, 0.03), _at(0, sz.y * 0.42, front - 0.015), body.darkened(0.12))
	_box(p, Vector3(sz.x * 0.56, sz.y * 0.26, 0.012), _at(0, sz.y * 0.42, front - 0.035), DARK)
	_box(p, Vector3(sz.x * 0.7, 0.03, 0.03), _at(0, sz.y * 0.64, front - 0.06), STEEL)
	_box(p, Vector3(sz.x, 0.03, sz.z), _at(0, sz.y + 0.01, 0), DARK)
	_box(p, Vector3(sz.x, 0.22, 0.04), _at(0, sz.y + 0.11, sz.z * 0.5 - 0.02), body)
	var turn := Basis(Vector3.RIGHT, PI * 0.5)
	for i in 4:
		_rod(p, 0.03, 0.03, 0.03, _at(-0.3 + i * 0.2, sz.y * 0.8, front - 0.015, turn), DARK, "paint", 10)
	for x: float in [-0.21, 0.21]:
		for z: float in [-0.15, 0.16]:
			_rod(p, 0.11, 0.11, 0.012, _at(x, sz.y + 0.03, z), Color(0.3, 0.13, 0.1), "paint", 18)
			_rod(p, 0.05, 0.05, 0.014, _at(x, sz.y + 0.031, z), DARK, "paint", 12)
	# 냄비
	_rod(p, 0.125, 0.115, 0.15, _at(-0.21, sz.y + 0.11, 0.16), STEEL, "paint", 18)
	_rod(p, 0.115, 0.115, 0.01, _at(-0.21, sz.y + 0.18, 0.16), Color(0.36, 0.2, 0.1), "", 18)
	_box(p, Vector3(0.22, 0.02, 0.03), _at(0.0, sz.y + 0.16, 0.16), DARK)


## 큰 보관함: 골진 철판 몸통, 앞에 문 두 짝과 빗장, 모서리 보강.
static func _big_storage(p: Batch, sz: Vector3) -> void:
	var body := _dye(Color(0.33, 0.4, 0.37))
	var front := -sz.z * 0.5
	_box(p, Vector3(sz.x - 0.06, sz.y - 0.12, sz.z - 0.06), _at(0, sz.y * 0.5, 0), body)
	for i in 9:  # 옆과 뒤의 골
		var x := -sz.x * 0.5 + 0.16 + i * (sz.x - 0.32) / 8.0
		_box(p, Vector3(0.07, sz.y - 0.24, 0.03), _at(x, sz.y * 0.5, -front - 0.02), body.darkened(0.12))
	for s: float in [-1.0, 1.0]:
		for i in 4:
			_box(p, Vector3(0.03, sz.y - 0.24, 0.07), _at(s * (sz.x * 0.5 - 0.02), sz.y * 0.5, -sz.z * 0.5 + 0.2 + i * 0.2), body.darkened(0.12))
		for z: float in [-1.0, 1.0]:
			_box(p, Vector3(0.09, sz.y, 0.09), _at(s * (sz.x * 0.5 - 0.045), sz.y * 0.5, z * (sz.z * 0.5 - 0.045)), DARK)
		_box(p, Vector3(sz.x * 0.44, sz.y - 0.26, 0.04), _at(s * sz.x * 0.23, sz.y * 0.5, front + 0.01), body.lightened(0.08))
		_box(p, Vector3(0.03, sz.y - 0.3, 0.03), _at(s * 0.12, sz.y * 0.5, front - 0.03), STEEL)
		_box(p, Vector3(0.16, 0.035, 0.03), _at(s * 0.17, sz.y * 0.5, front - 0.05), STEEL)
	for y: float in [0.05, sz.y - 0.04]:
		for z: float in [-1.0, 1.0]:
			_box(p, Vector3(sz.x, 0.09, 0.09), _at(0, y, z * (sz.z * 0.5 - 0.045)), DARK)
	_box(p, Vector3(sz.x - 0.02, 0.05, sz.z - 0.02), _at(0, sz.y - 0.01, 0), DARK)
	_box(p, Vector3(0.34, 0.2, 0.012), _at(-sz.x * 0.28, sz.y * 0.74, front - 0.018), Color(0.8, 0.76, 0.62))


# ---------------------------------------------------------------- 가구

## 의자: 앞다리 둘과 등받이까지 이어진 뒷다리 둘, 살 셋, 방석.
static func _chair(p: Batch, sz: Vector3) -> void:
	var x := sz.x * 0.5 - 0.05
	var z := sz.z * 0.5 - 0.05
	for s: float in [-1.0, 1.0]:
		_box(p, Vector3(0.045, 0.44, 0.045), _at(s * x, 0.22, -z), WOOD, "timber")
		_box(p, Vector3(0.045, 0.46, 0.045), _at(s * x, 0.23, z), WOOD, "timber")
		_box(p, Vector3(0.04, 0.52, 0.035), _at(s * x, 0.7, z + 0.035, Basis(Vector3.RIGHT, 0.14)), WOOD, "timber")
		_box(p, Vector3(0.03, 0.03, sz.z - 0.12), _at(s * x, 0.17, 0), WOOD.darkened(0.15), "timber")
	_box(p, Vector3(sz.x, 0.04, sz.z - 0.02), _at(0, 0.45, 0), WOOD.lightened(0.05), "timber")
	_box(p, Vector3(sz.x - 0.08, 0.045, sz.z - 0.12), _at(0, 0.485, -0.01), _dye(Color(0.45, 0.2, 0.17)), "cloth")
	for y: float in [0.62, 0.75, 0.9]:
		_box(p, Vector3(sz.x - 0.08, 0.075, 0.022), _at(0, y, z + 0.02 + (y - 0.45) * 0.14, Basis(Vector3.RIGHT, 0.14)), WOOD.lightened(0.05), "timber")


## 탁자: 널 다섯 장 상판, 치마 널, 다리 넷. 위에 접시와 잔.
static func _table(p: Batch, sz: Vector3) -> void:
	for i in 5:
		var w := sz.z / 5.0
		_box(p, Vector3(sz.x, 0.045, w - 0.008), _at(0, sz.y - 0.022, -sz.z * 0.5 + w * (i + 0.5)), _dye(WOOD).lightened(0.04 * (i % 3)), "timber")
	for sx: float in [-1.0, 1.0]:
		_box(p, Vector3(0.03, 0.09, sz.z - 0.16), _at(sx * (sz.x * 0.5 - 0.09), sz.y - 0.09, 0), WOOD.darkened(0.2), "timber")
		_box(p, Vector3(sz.x - 0.18, 0.09, 0.03), _at(0, sz.y - 0.09, sx * (sz.z * 0.5 - 0.09)), WOOD.darkened(0.2), "timber")
		for sz2: float in [-1.0, 1.0]:
			_box(p, Vector3(0.07, sz.y - 0.05, 0.07), _at(sx * (sz.x * 0.5 - 0.09), (sz.y - 0.05) * 0.5, sz2 * (sz.z * 0.5 - 0.09)), WOOD.darkened(0.1), "timber")
	var tin := Color(0.62, 0.64, 0.63)
	for e: Array in [[-0.38, -0.18], [0.36, 0.14]]:
		_rod(p, 0.12, 0.08, 0.018, _at(e[0], sz.y + 0.01, e[1]), tin, "paint", 18)
		_rod(p, 0.035, 0.03, 0.09, _at(float(e[0]) + 0.19, sz.y + 0.045, float(e[1]) - 0.05), Color(0.33, 0.42, 0.45), "paint", 12)
	_rod(p, 0.09, 0.06, 0.07, _at(0.02, sz.y + 0.035, 0.05), WOOD.darkened(0.1), "timber", 16)
	for a in 4:
		var apple := SphereMesh.new()
		apple.radius = 0.034
		apple.height = 0.062
		apple.radial_segments = 10
		apple.rings = 5
		p.put(apple, _at(0.02 + cos(a * 1.57) * 0.036, sz.y + 0.085 + 0.012 * (a % 2), 0.05 + sin(a * 1.57) * 0.036), _mat(Color(0.5, 0.42, 0.24), ""))


## 양탄자: 띠무늬 천과 양 끝 술.
static func _rug(p: Batch, sz: Vector3) -> void:
	var red := _dye(Color(0.42, 0.13, 0.11))
	var sand := Color(0.72, 0.6, 0.42)
	var navy := Color(0.14, 0.17, 0.26)
	_box(p, Vector3(sz.x - 0.1, 0.016, sz.z), _at(0, 0.008, 0), red, "cloth")
	for s: float in [-1.0, 1.0]:
		_box(p, Vector3(0.08, 0.004, sz.z - 0.12), _at(s * (sz.x * 0.5 - 0.16), 0.017, 0), sand, "cloth")
		_box(p, Vector3(sz.x - 0.32, 0.004, 0.06), _at(0, 0.017, s * (sz.z * 0.5 - 0.09)), sand, "cloth")
		_box(p, Vector3(0.16, 0.004, sz.z - 0.36), _at(s * (sz.x * 0.5 - 0.36), 0.017, 0), navy, "cloth")
		for i in 24:
			_box(p, Vector3(0.05, 0.006, 0.02), _at(s * (sz.x * 0.5 - 0.025), 0.004, -sz.z * 0.5 + 0.04 + i * (sz.z - 0.08) / 23.0), sand, "")
	var turn := Basis(Vector3.UP, PI * 0.25)
	for i in 3:  # 가운데 마름모
		var x := (i - 1) * 0.42
		_box(p, Vector3(0.28, 0.004, 0.28), _at(x, 0.0175, 0, turn), navy if i != 1 else sand, "cloth")
		_box(p, Vector3(0.16, 0.004, 0.16), _at(x, 0.0195, 0, turn), sand if i != 1 else red, "cloth")


## 선반장: 칸 넷에 병과 통조림, 책, 상자가 얹혀 있다.
static func _shelf(p: Batch, sz: Vector3) -> void:
	var back := sz.z * 0.5
	for s: float in [-1.0, 1.0]:
		_box(p, Vector3(0.05, sz.y, sz.z), _at(s * (sz.x * 0.5 - 0.025), sz.y * 0.5, 0), _dye(WOOD), "timber")
	_box(p, Vector3(sz.x - 0.06, sz.y - 0.04, 0.02), _at(0, sz.y * 0.5, back - 0.012), _dye(WOOD).darkened(0.3), "timber")
	for y: float in [0.1, 0.55, 1.0, 1.45, sz.y - 0.02]:
		_box(p, Vector3(sz.x - 0.06, 0.035, sz.z - 0.02), _at(0, y, 0), _dye(WOOD).lightened(0.05), "timber")
	var books := [Color(0.45, 0.16, 0.14), Color(0.18, 0.28, 0.36), Color(0.33, 0.36, 0.2), Color(0.55, 0.45, 0.28), Color(0.25, 0.2, 0.24)]
	for i in 11:
		var h := 0.24 + 0.05 * ((i * 7) % 3)
		_box(p, Vector3(0.042, h, 0.2), _at(-0.58 + i * 0.05, 1.018 + h * 0.5, 0.0), books[(i * 3) % 5], "")
	for i in 5:
		_rod(p, 0.045, 0.045, 0.13, _at(0.12 + i * 0.12, 1.083, -0.04 + 0.05 * (i % 2)), [Color(0.6, 0.2, 0.15), Color(0.62, 0.62, 0.58), Color(0.7, 0.55, 0.2)][i % 3], "paint", 14)
	for i in 6:
		_rod(p, 0.04, 0.045, 0.19, _at(-0.52 + i * 0.14, 1.565, 0.02 * (i % 2)), [Color(0.24, 0.36, 0.25), Color(0.42, 0.27, 0.13), Color(0.55, 0.62, 0.6)][i % 3], "", 12)
		_rod(p, 0.014, 0.03, 0.08, _at(-0.52 + i * 0.14, 1.69, 0.02 * (i % 2)), [Color(0.24, 0.36, 0.25), Color(0.42, 0.27, 0.13), Color(0.55, 0.62, 0.6)][i % 3], "", 10)
	_box(p, Vector3(0.42, 0.28, 0.3), _at(-0.38, 0.71, 0), Color(0.55, 0.42, 0.27), "timber")
	_box(p, Vector3(0.44, 0.03, 0.32), _at(-0.38, 0.85, 0), Color(0.42, 0.31, 0.2), "timber")
	for i in 3:  # 개어 놓은 천
		_box(p, Vector3(0.42, 0.075, 0.28), _at(0.3, 0.61 + i * 0.077, 0, Basis(Vector3.UP, 0.04 * (i - 1))), [Color(0.4, 0.44, 0.36), Color(0.6, 0.54, 0.44), Color(0.35, 0.26, 0.24)][i], "cloth")
	_rod(p, 0.15, 0.13, 0.3, _at(0.34, 0.27, 0), Color(0.4, 0.42, 0.42), "paint", 16)
	_box(p, Vector3(0.5, 0.26, 0.3), _at(-0.3, 0.25, 0), Color(0.33, 0.37, 0.3))


## 화분: 질그릇과 흙, 휘어진 넓은 잎.
static func _planter(p: Batch, _sz: Vector3) -> void:
	var clay := _dye(Color(0.55, 0.3, 0.19))
	_rod(p, 0.2, 0.14, 0.32, _at(0, 0.18, 0), clay, "", 18)
	_rod(p, 0.225, 0.215, 0.06, _at(0, 0.35, 0), clay.darkened(0.12), "", 18)
	_rod(p, 0.17, 0.16, 0.03, _at(0, 0.03, 0), clay.darkened(0.25), "", 18)
	_rod(p, 0.19, 0.19, 0.01, _at(0, 0.376, 0), Color(0.16, 0.11, 0.08), "", 16)
	for i in 14:  # 잎: 세 마디로 휘어 내린다
		var turn := Basis(Vector3.UP, i * 2.4)
		var lean := 0.18 + 0.055 * (i % 7)
		var green := Color(0.16, 0.3 + 0.035 * (i % 4), 0.12)
		var at := Vector3(0, 0.37, 0)
		for k in 4:
			var tilt := turn * Basis(Vector3.RIGHT, lean + k * 0.3)
			var length := 0.19 - k * 0.022
			_box(p, Vector3([0.03, 0.06, 0.055, 0.025][k], length, 0.006), Transform3D(tilt, at + tilt.y * length * 0.5), green.lightened(0.04 * k), "")
			at += tilt.y * length * 0.95


## 소파: 가죽 몸통, 방석 셋, 팔걸이, 걸쳐 놓은 담요와 쿠션.
static func _sofa(p: Batch, sz: Vector3) -> void:
	var hide := _dye(Color(0.36, 0.22, 0.13))
	var z := sz.z * 0.5
	for sx: float in [-1.0, 1.0]:
		for k: float in [-1.0, 1.0]:
			_box(p, Vector3(0.06, 0.12, 0.06), _at(sx * (sz.x * 0.5 - 0.09), 0.06, k * (z - 0.09)), WOOD.darkened(0.4), "timber")
		_box(p, Vector3(0.2, 0.44, sz.z), _at(sx * (sz.x * 0.5 - 0.1), 0.34, 0), hide, "leather")
		_rod(p, 0.115, 0.115, sz.z, _at(sx * (sz.x * 0.5 - 0.1), 0.56, 0, Basis(Vector3.RIGHT, PI * 0.5)), hide.lightened(0.04), "leather", 16)
	_box(p, Vector3(sz.x - 0.38, 0.22, sz.z - 0.04), _at(0, 0.23, 0), hide.darkened(0.15), "leather")
	_box(p, Vector3(sz.x - 0.36, 0.52, 0.2), _at(0, 0.6, z - 0.12, Basis(Vector3.RIGHT, 0.1)), hide.darkened(0.08), "leather")
	var w := (sz.x - 0.42) / 3.0
	for i in 3:
		_box(p, Vector3(w - 0.015, 0.13, sz.z - 0.27), _at((i - 1) * w, 0.405, -0.09), hide.lightened(0.05), "leather")
		_box(p, Vector3(w - 0.02, 0.38, 0.11), _at((i - 1) * w, 0.65, z - 0.25, Basis(Vector3.RIGHT, 0.16)), hide.lightened(0.03), "leather")
	_box(p, Vector3(0.34, 0.32, 0.12), _at(-0.52, 0.62, -0.02, Basis(Vector3.UP, 0.4) * Basis(Vector3.RIGHT, 0.4)), Color(0.62, 0.42, 0.17), "cloth")
	_box(p, Vector3(0.42, 0.02, 0.62), _at(0.5, 0.48, -0.1), Color(0.3, 0.38, 0.34), "cloth")
	_box(p, Vector3(0.42, 0.26, 0.02), _at(0.5, 0.36, -z + 0.005), Color(0.3, 0.38, 0.34), "cloth")


## 벽난로: 돌 몸통과 아궁이, 나무 선반, 위로 좁아지는 굴뚝(높이 2.7m).
static func _fireplace(p: Batch, sz: Vector3) -> void:
	var stone := SurfaceMaterials.get_material("stone_wall", 0.12)
	var trim := SurfaceMaterials.get_material("stone_trim", 0.2)
	var put := func(size: Vector3, at: Transform3D, mat: Material) -> void:
		var b := BoxMesh.new()
		b.size = size
		p.put(b, at, mat)
	var z := sz.z * 0.5
	for s: float in [-1.0, 1.0]:
		put.call(Vector3(0.36, sz.y - 0.1, sz.z), _at(s * (sz.x * 0.5 - 0.18), (sz.y - 0.1) * 0.5, 0), stone)
	put.call(Vector3(sz.x - 0.7, 0.4, sz.z), _at(0, sz.y - 0.3, 0), stone)
	put.call(Vector3(sz.x - 0.7, sz.y - 0.3, 0.12), _at(0, (sz.y - 0.3) * 0.5, z - 0.06), stone)
	put.call(Vector3(sz.x + 0.1, 0.1, sz.z + 0.24), _at(0, 0.05, -0.1), trim)
	put.call(Vector3(0.26, 0.2, 0.06), _at(0, sz.y - 0.42, -z - 0.02), trim)
	_box(p, Vector3(sz.x - 0.72, sz.y - 0.55, 0.02), _at(0, 0.45, z - 0.13), Color(0.05, 0.045, 0.04), "")
	_box(p, Vector3(sz.x + 0.16, 0.08, sz.z + 0.12), _at(0, sz.y - 0.05, -0.04), WOOD.darkened(0.2), "timber")
	put.call(Vector3(0.95, 0.5, 0.52), _at(0, sz.y + 0.24, 0.08), stone)
	put.call(Vector3(0.72, 0.9, 0.42), _at(0, sz.y + 0.9, 0.13), stone)
	for i in 3:  # 장작
		var turn := Basis(Vector3.UP, 0.5 * (i - 1)) * Basis(Vector3.BACK, PI * 0.5)
		_rod(p, 0.055, 0.06, 0.52, _at(0, 0.16 + (0.09 if i == 1 else 0.0), -0.12 + 0.08 * (i - 1), turn), Color(0.2, 0.14, 0.1), "timber", 10)
	# 선반 위 물건
	_rod(p, 0.03, 0.03, 0.16, _at(-0.55, sz.y + 0.07, -0.12), Color(0.88, 0.83, 0.7), "", 10)
	_box(p, Vector3(0.22, 0.17, 0.02), _at(0.5, sz.y + 0.07, -0.05, Basis(Vector3.RIGHT, 0.18)), WOOD, "timber")
	_box(p, Vector3(0.17, 0.12, 0.022), _at(0.5, sz.y + 0.07, -0.053, Basis(Vector3.RIGHT, 0.18)), Color(0.48, 0.55, 0.5), "")


## 두 점을 잇는 둥근 막대.
static func _pole(p: Batch, a: Vector3, b: Vector3, r: float, c: Color, coat := "timber") -> void:
	var d := b - a
	var y := d.normalized()
	var x := y.cross(Vector3.FORWARD if absf(y.z) < 0.9 else Vector3.RIGHT).normalized()
	_rod(p, r, r, d.length(), Transform3D(Basis(x, y, x.cross(y)), (a + b) * 0.5), c, coat, 8)


## 야영 천막: 앞이 트인 맞배 천, 나무 기둥과 당김줄, 안에 깐 자리와 담요.
static func _tent(p: Batch, sz: Vector3) -> void:
	var canvas := _dye(Color(0.37, 0.42, 0.29))
	var hw := sz.x * 0.5
	var hz := sz.z * 0.5
	var ridge := sz.y
	var slope := Vector2(hw, ridge).length()
	for s: float in [-1.0, 1.0]:
		var turn := Basis(Vector3.BACK, s * atan2(hw, ridge))
		_box(p, Vector3(0.025, slope + 0.05, sz.z), _at(s * hw * 0.5, ridge * 0.5, 0, turn), canvas, "cloth")
		_box(p, Vector3(0.03, 0.1, sz.z + 0.02), _at(s * (hw - 0.03), 0.04, 0, turn), canvas.darkened(0.3), "cloth")
		for k: float in [-1.0, 1.0]:  # 땅에 박은 말뚝과 줄
			var peg := Vector3(s * (hw + 0.32), 0.05, k * (hz + 0.1))
			_pole(p, Vector3(s * hw * 0.45, ridge * 0.56, k * hz), peg, 0.007, Color(0.72, 0.68, 0.56), "")
			_pole(p, peg + Vector3(0, -0.2, 0), peg + Vector3(0, 0.1, 0), 0.018, WOOD)
	_pole(p, Vector3(0, ridge + 0.01, -hz - 0.08), Vector3(0, ridge + 0.01, hz + 0.08), 0.024, WOOD)
	for k: float in [-1.0, 1.0]:
		_pole(p, Vector3(0, -0.2, k * (hz - 0.04)), Vector3(0, ridge, k * (hz - 0.04)), 0.028, WOOD)
	var back := PrismMesh.new()  # 뒤는 막혀 있음
	back.size = Vector3(sz.x - 0.04, ridge - 0.02, 0.02)
	p.put(back, _at(0, ridge * 0.5, hz - 0.08), _mat(canvas.darkened(0.12), "cloth"))
	_box(p, Vector3(sz.x - 0.3, 0.05, sz.z - 0.15), _at(0, 0.03, 0), Color(0.28, 0.25, 0.2), "cloth")
	_box(p, Vector3(0.72, 0.1, 1.85), _at(-0.18, 0.1, 0.05), Color(0.46, 0.36, 0.22), "cloth")
	_box(p, Vector3(0.76, 0.05, 1.2), _at(-0.18, 0.16, -0.25), Color(0.34, 0.2, 0.17), "cloth")
	_box(p, Vector3(0.46, 0.11, 0.28), _at(-0.18, 0.19, 0.78), Color(0.62, 0.58, 0.48), "cloth")


## 전진 기지 깃발: 돌무더기에 세운 장대, 바람에 물결치는 천, 밧줄 고리.
static func _flag(p: Batch, sz: Vector3) -> void:
	var cloth := _dye(Color(0.66, 0.24, 0.15))
	_pole(p, Vector3(0, -0.4, 0), Vector3(0, sz.y, 0), 0.04, WOOD.darkened(0.1))
	_rod(p, 0.0, 0.06, 0.14, _at(0, sz.y + 0.06, 0), STEEL, "paint", 8)
	var stone := SurfaceMaterials.get_material("stone_trim", 0.1)
	for i in 7:
		var b := BoxMesh.new()
		b.size = Vector3(0.24, 0.2, 0.2) * (0.8 + 0.1 * (i % 4))
		var a := i * TAU / 7.0
		p.put(b, Transform3D(Basis.from_euler(Vector3(0.3 * i, a * 1.7, 0.2 * i)), Vector3(cos(a) * 0.2, 0.05, sin(a) * 0.2)), stone)
	var n := 9
	var w := 1.35 / n
	var y := sz.y - 0.48
	var at := Vector3(0.04, 0, 0)
	for i in n:
		var bend := sin(i * 0.85) * 0.5
		var turn := Basis(Vector3.UP, bend)
		var h := 0.82 - 0.035 * i
		at += turn.x * w * 0.5
		_box(p, Vector3(w + 0.012, h, 0.012), Transform3D(turn, Vector3(at.x, y, at.z)), cloth.darkened(0.06 * (i % 2)), "cloth")
		_box(p, Vector3(w + 0.013, h * 0.24, 0.016), Transform3D(turn, Vector3(at.x, y, at.z)), Color(0.86, 0.8, 0.64), "cloth")
		at += turn.x * w * 0.5


## 탈것 정비대: 서랍이 달린 공구 작업대, 렌치를 건 판, 기름통과 호스, 세워 둔 타이어.
static func _service_bay(p: Batch, sz: Vector3) -> void:
	var hw := sz.x * 0.5
	var hz := sz.z * 0.5
	var red := Color(0.55, 0.2, 0.13)
	_box(p, Vector3(1.1, 0.78, sz.z - 0.1), _at(-hw + 0.6, 0.45, 0.02), red)
	_box(p, Vector3(1.2, 0.06, sz.z), _at(-hw + 0.6, 0.87, 0), STEEL.darkened(0.25))
	for i in 3:  # 서랍
		_box(p, Vector3(1.0, 0.2, 0.03), _at(-hw + 0.6, 0.22 + i * 0.235, -hz + 0.06), red.lightened(0.07))
		_box(p, Vector3(0.36, 0.025, 0.03), _at(-hw + 0.6, 0.27 + i * 0.235, -hz + 0.035), STEEL)
	_box(p, Vector3(1.2, 0.85, 0.04), _at(-hw + 0.6, 1.45, hz - 0.04), Color(0.3, 0.34, 0.33))
	for i in 6:  # 걸어 둔 렌치
		var x := -hw + 0.16 + i * 0.17
		var h := 0.24 + 0.05 * (i % 3)
		_box(p, Vector3(0.028, h, 0.018), _at(x, 1.5, hz - 0.075), STEEL)
		_rod(p, 0.034, 0.034, 0.02, _at(x, 1.5 + h * 0.5, hz - 0.075, Basis(Vector3.RIGHT, PI * 0.5)), STEEL, "paint", 6)
	_box(p, Vector3(0.9, 0.05, 0.12), _at(-hw + 0.6, 1.93, hz - 0.12), Color(0.95, 0.9, 0.72), "glow")
	_box(p, Vector3(0.2, 0.16, 0.24), _at(-hw + 0.95, 0.98, 0.0), Color(0.27, 0.3, 0.33))  # 바이스
	_box(p, Vector3(0.3, 0.05, 0.05), _at(-hw + 0.95, 1.08, -0.05), STEEL)
	_box(p, Vector3(0.3, 0.17, 0.2), _at(-hw + 0.32, 0.985, 0.08), YELLOW)
	_rod(p, 0.27, 0.27, 0.86, _at(hw - 0.3, 0.45, 0.08), Color(0.2, 0.33, 0.4), "paint", 18)  # 기름통
	for y: float in [0.2, 0.45, 0.7, 0.87]:
		_rod(p, 0.283, 0.283, 0.03, _at(hw - 0.3, y, 0.08), Color(0.16, 0.26, 0.32), "paint", 18)
	_box(p, Vector3(0.12, 0.26, 0.12), _at(hw - 0.3, 1.0, 0.08), STEEL)
	_pole(p, Vector3(hw - 0.3, 1.1, 0.02), Vector3(hw - 0.12, 0.62, -0.26), 0.02, DARK, "")
	_pole(p, Vector3(hw - 0.12, 0.62, -0.26), Vector3(hw - 0.2, 1.0, -0.2), 0.025, YELLOW)
	for i in 2:  # 기대 세운 타이어
		var ring := TorusMesh.new()
		ring.inner_radius = 0.16
		ring.outer_radius = 0.33
		ring.rings = 20
		ring.ring_segments = 8
		p.put(ring, _at(hw - 0.45 + i * 0.12, 0.33, -hz + 0.02 - i * 0.12, Basis(Vector3.RIGHT, PI * 0.5 - 0.2)), _mat(Color(0.07, 0.07, 0.075), ""))
