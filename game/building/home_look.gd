## 단계가 오른 작업대와 새 기계의 겉모습. 단순한 조각을 StructurePiece에 붙인다(앞 = -Z, 지을 때 플레이어 쪽).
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
		"glow": return StructurePiece._flat_mat(c, true)
		"": return StructurePiece._flat_mat(c)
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


static func _show(piece: StructurePiece, key: String, fill: Callable) -> void:
	if not _baked.has(key):
		var b := Batch.new()
		fill.call(b)
		_baked[key] = b.bake()
	var mi := MeshInstance3D.new()
	mi.name = "HomeLook"
	mi.mesh = _baked[key]
	piece.add_child(mi)


## 이 종류의 모습을 여기서 만들면 true(기본 상자는 숨긴다).
static func build(piece: StructurePiece, type: String, sz: Vector3) -> bool:
	var fill: Callable
	match type:
		"ore_drill": fill = _ore_drill.bind(sz)
		"stove": fill = _stove.bind(sz)
		"storage_big": fill = _big_storage.bind(sz)
		_: return false
	_show(piece, type, fill)
	if piece.grounded:  # 경사진 땅에서 바닥 틈이 보이지 않게
		_show(piece, type + "/foot", func(b: Batch) -> void: _box(b, Vector3(sz.x * 0.94, 0.7, sz.z * 0.94), _at(0, -0.34, 0), DARK))
	if LAMPS.has(type):
		piece.add_lamp(LAMPS[type])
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
	var body := Color(0.72, 0.74, 0.71)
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
	var body := Color(0.33, 0.4, 0.37)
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
