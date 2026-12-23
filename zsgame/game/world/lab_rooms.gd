## 지하 방의 가구와 조명(순수 계산, Underground가 부름). 방 kit마다 함수 하나, 좌표는 시설 기준.
## 가구는 벽에 붙이고 통로는 1.6m 넘게 비워 좀비가 지나다니게 한다.
class_name LabRooms
extends RefCounted

const BENCH := Color(0.78, 0.8, 0.8)
const TOP := Color(0.2, 0.23, 0.26)
const METAL := Color(0.52, 0.56, 0.58)
const DARK := Color(0.12, 0.14, 0.16)
const TEAL := Color(0.25, 0.42, 0.47)
const SCREEN := Color(0.05, 0.09, 0.11)
const PAPER := Color(0.82, 0.81, 0.76)
const BLOOD := Color(0.27, 0.05, 0.04)
const ORANGE := Color(0.72, 0.36, 0.12)

const WHITE_LIGHT := "#dfeeff"
const RED_LIGHT := "#ff3a22"


static func furnish(s: FacilityShapes, room: Dictionary, y: float) -> void:
	var r := Underground.to_rect(room["rect"]).grow(-Underground.WALL_T)
	match str(room.get("kit", "")):
		"stair": _stair(s, r, y)
		"check": _check(s, r, y)
		"corridor": _corridor(s, r, y)
		"chem": _chem(s, r, y)
		"bio": _bio(s, r, y)
		"records": _records(s, r, y)
		"rest": _rest(s, r, y)
		"server": _server(s, r, y)
		"power": _power(s, r, y)
		"culture": _culture(s, r, y)
		"cell": _cell(s, r, y)
		"freezer": _freezer(s, r, y)
		"vault": _vault(s, r, y)
		"control": _control(s, r, y)
		"pump": _pump(s, r, y)
		_: MetroShapes.furnish(s, str(room.get("kit", "")), r, y)
	for l: Array in room.get("lamps", []):  # [x, z, 종류(main·red·always), 닿는 거리]
		_lamp(s, l, y + float(room.get("lamp_y", room["h"])) - 0.04)


## 천장등. main = 비상 차단기를 올리면 켜짐, red = 그 전까지 켜져 있는 비상등, grid = 섬 전력망이 켜진 동안, always = 늘 켜짐.
static func _lamp(s: FacilityShapes, l: Array, y: float) -> void:
	var kind := str(l[2])
	var at := Vector3(l[0], y, l[1])
	s.nodes.append({"kind": "lamp", "pos": at, "mode": kind, "range": float(l[3]), "color": RED_LIGHT if kind == "red" else WHITE_LIGHT})


# ---------------------------------------------------------------- 가구 조각

static func _solid(s: FacilityShapes, size: Vector3, at: Vector3, c: Color, b := Basis()) -> void:
	s.box(size, at + Vector3.UP * size.y * 0.5, FacilityShapes.DETAIL, true, c, b)


## 실험대: 수납장, 검은 상판, 위의 기구. along = 긴 방향의 회전(도).
static func _bench(s: FacilityShapes, at: Vector3, length: float, yaw_deg: float, shelf := false) -> void:
	var b := Basis(Vector3.UP, deg_to_rad(yaw_deg))
	_solid(s, Vector3(length, 0.86, 0.8), at, BENCH, b)
	s.deco(Vector3(length + 0.06, 0.06, 0.88), at + Vector3.UP * 0.89, TOP, b)
	var n := int(length / 0.8)
	for i in n:
		var u := (i + 0.5 - n * 0.5) * length / n
		for k: float in [-1.0, 1.0]:
			s.deco(Vector3(0.02, 0.7, 0.02), at + b * Vector3(u + length / n * 0.5, 0.45, k * 0.41), METAL, b)
			s.deco(Vector3(0.16, 0.025, 0.03), at + b * Vector3(u, 0.68, k * 0.415), METAL, b)
	if shelf:  # 가운데 시약 선반
		s.deco(Vector3(length * 0.92, 0.03, 0.26), at + Vector3.UP * 1.36, METAL, b)
		for k: float in [-0.45, 0.0, 0.45]:
			s.deco(Vector3(0.04, 0.46, 0.22), at + b * Vector3(k * length, 1.14, 0), METAL, b)
		for i in int(length / 0.22):
			if s.rng.randf() < 0.62:
				_bottle(s, at + b * Vector3((i + 0.5) * 0.22 - length * 0.46, 1.375, s.rng.randf_range(-0.07, 0.07)))
	for i in int(length / 0.55):
		var p := at + b * Vector3((i + 0.5) * 0.55 - length * 0.5, 0.92, s.rng.randf_range(0.16, 0.3) * (1.0 if s.rng.randf() < 0.5 else -1.0))
		match s.rng.randi() % 7:
			0, 1: _bottle(s, p)
			2: _microscope(s, p, b)
			3: s.deco(Vector3(0.3, 0.012, 0.22), p, PAPER, Basis(Vector3.UP, s.rng.randf() * TAU))
			4: _rack(s, p, b)
			5: _monitor(s, p, b)


static func _bottle(s: FacilityShapes, at: Vector3) -> void:
	var c: Color = [Color(0.42, 0.25, 0.1), Color(0.55, 0.66, 0.68), Color(0.24, 0.44, 0.34), Color(0.72, 0.7, 0.62), Color(0.5, 0.18, 0.16)][s.rng.randi() % 5]
	var h := s.rng.randf_range(0.1, 0.2)
	PlantShapes.drum(s, Transform3D(Basis(), at), h * 0.3, h, 6, c)
	PlantShapes.drum(s, Transform3D(Basis(), at + Vector3.UP * h), h * 0.13, h * 0.3, 5, c.lightened(0.2))


static func _microscope(s: FacilityShapes, at: Vector3, b: Basis) -> void:
	s.deco(Vector3(0.16, 0.03, 0.22), at + Vector3.UP * 0.015, DARK, b)
	s.deco(Vector3(0.05, 0.28, 0.05), at + b * Vector3(0, 0.15, -0.08), PAPER, b)
	s.deco(Vector3(0.14, 0.02, 0.14), at + b * Vector3(0, 0.12, 0.02), DARK, b)
	s.deco(Vector3(0.05, 0.22, 0.05), at + b * Vector3(0, 0.28, 0.0), DARK, b * Basis(Vector3.RIGHT, 0.5))


static func _rack(s: FacilityShapes, at: Vector3, b: Basis) -> void:
	s.deco(Vector3(0.3, 0.05, 0.1), at + Vector3.UP * 0.04, METAL, b)
	for i in 5:
		s.deco(Vector3(0.022, 0.13, 0.022), at + b * Vector3(-0.11 + i * 0.055, 0.1, 0), [BLOOD, Color(0.62, 0.66, 0.4), PAPER][s.rng.randi() % 3], b)


static func _monitor(s: FacilityShapes, at: Vector3, b: Basis) -> void:
	s.deco(Vector3(0.2, 0.02, 0.16), at + Vector3.UP * 0.01, DARK, b)
	s.deco(Vector3(0.04, 0.16, 0.04), at + Vector3.UP * 0.09, DARK, b)
	s.deco(Vector3(0.5, 0.32, 0.04), at + Vector3.UP * 0.32, DARK, b)
	s.deco(Vector3(0.45, 0.27, 0.01), at + b * Vector3(0, 0.32, 0.024), SCREEN, b)


static func _chair(s: FacilityShapes, at: Vector3, fallen := false) -> void:
	var b := Basis(Vector3.UP, s.rng.randf() * TAU)
	if fallen:
		b = b * Basis(Vector3.RIGHT, PI * 0.5)
		at += Vector3.UP * 0.25
	PlantShapes.drum(s, Transform3D(b, at), 0.22, 0.03, 8, DARK)
	s.deco(Vector3(0.05, 0.42, 0.05), at + b * Vector3(0, 0.22, 0), METAL, b)
	s.deco(Vector3(0.42, 0.07, 0.42), at + b * Vector3(0, 0.45, 0), TEAL, b)
	s.deco(Vector3(0.4, 0.42, 0.06), at + b * Vector3(0, 0.72, -0.2), TEAL, b)


static func _stain(s: FacilityShapes, at: Vector3, size := 1.0) -> void:
	for i in 5:
		var p := at + Vector3(s.rng.randf_range(-0.5, 0.5) * size, 0.006 + i * 0.001, s.rng.randf_range(-0.5, 0.5) * size)
		PlantShapes.drum(s, Transform3D(Basis(), p), s.rng.randf_range(0.12, 0.42) * size, 0.004, 9, BLOOD.darkened(s.rng.randf_range(0.0, 0.35)))


static func _papers(s: FacilityShapes, r: Rect2, y: float, n: int) -> void:
	for i in n:
		s.deco(Vector3(0.21, 0.006, 0.3), Vector3(s.rng.randf_range(r.position.x + 0.3, r.end.x - 0.3), y + 0.008 + i * 0.0006, s.rng.randf_range(r.position.y + 0.3, r.end.y - 0.3)), PAPER.darkened(s.rng.randf_range(0.0, 0.25)), Basis(Vector3.UP, s.rng.randf() * TAU))


## 천장을 따라가는 관과 전선 받침.
static func _ceiling_run(s: FacilityShapes, a: Vector3, b: Vector3, wide := true) -> void:
	var side := (b - a).cross(Vector3.UP).normalized()
	PlantShapes.pipe(s, a + side * 0.3, b + side * 0.3, 0.09, METAL.darkened(0.2))
	PlantShapes.pipe(s, a + side * 0.55, b + side * 0.55, 0.06, ORANGE.darkened(0.25))
	if wide:
		s.deco(Vector3(0.5, 0.06, a.distance_to(b)), (a + b) * 0.5 - side * 0.45, DARK, Basis.looking_at(b - a))


## 벽에 붙은 안내판(색 바탕에 흰 줄).
static func _sign(s: FacilityShapes, at: Vector3, out: Vector3, c: Color, w := 0.9) -> void:
	var b := Basis(Vector3.UP.cross(out), Vector3.UP, out)
	s.deco(Vector3(w, 0.32, 0.02), at, c, b)
	s.deco(Vector3(w * 0.7, 0.05, 0.022), at + Vector3.UP * 0.05 + out * 0.002, PAPER, b)
	s.deco(Vector3(w * 0.45, 0.035, 0.022), at - Vector3.UP * 0.06 + out * 0.002, PAPER, b)


# ---------------------------------------------------------------- 지하 1층

static func _stair(s: FacilityShapes, r: Rect2, y: float) -> void:
	if r.size.x > r.size.y:  # 땅에서 내려오는 계단: 아래 층계참
		_sign(s, Vector3(r.position.x + 0.03, y + 2.1, r.get_center().y), Vector3.RIGHT, TEAL)
		_stain(s, Vector3(r.position.x + 2.6, y, r.get_center().y + 0.4), 1.3)
		_papers(s, Rect2(r.position, Vector2(4.0, r.size.y)), y, 5)


## 검문소: 소독 문틀, 접수대, 보안 사물함.
static func _check(s: FacilityShapes, r: Rect2, y: float) -> void:
	var x0 := r.position.x
	var z0 := r.position.y
	_solid(s, Vector3(2.6, 1.05, 0.6), Vector3(x0 + 1.4, y, z0 + 3.0), BENCH)
	s.deco(Vector3(2.7, 0.05, 0.72), Vector3(x0 + 1.4, y + 1.08, z0 + 3.0), TOP)
	_monitor(s, Vector3(x0 + 1.0, y + 1.1, z0 + 2.95), Basis(Vector3.UP, PI))
	_chair(s, Vector3(x0 + 1.4, y, z0 + 2.0))
	for x: float in [x0 + 3.3, x0 + 5.9]:  # 소독 문틀(지나가는 폭 2.5m)
		_solid(s, Vector3(0.14, 2.5, 0.5), Vector3(x, y, r.end.y - 2.3), METAL)
		for k in 4:
			s.deco(Vector3(0.16, 0.06, 0.06), Vector3(x, y + 0.5 + k * 0.5, r.end.y - 2.3), TEAL)
	s.deco(Vector3(2.74, 0.22, 0.5), Vector3(x0 + 4.6, y + 2.6, r.end.y - 2.3), METAL)
	for k in 9:  # 노란·검은 빗금
		s.deco(Vector3(0.2, 0.18, 0.02), Vector3(x0 + 3.4 + k * 0.3, y + 2.6, r.end.y - 2.04), FacilityShapes.YELLOW if k % 2 == 0 else DARK)
	s.loot("security_locker", r.end.x - 1.0, z0 + 0.3, 0.0, 1.0, y)
	s.loot("security_locker", r.end.x - 2.0, z0 + 0.3, 0.0, 0.8, y)
	s.loot("file_cabinet", x0 + 0.3, z0 + 1.4, 90.0, 0.8, y)
	_sign(s, Vector3(x0 + 5.6, y + 1.9, r.end.y - 0.02), Vector3.FORWARD, ORANGE.darkened(0.2))
	_stain(s, Vector3(x0 + 4.4, y, r.end.y - 3.6), 1.4)
	_papers(s, r, y, 7)


static func _corridor(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	var top := y + 2.95
	_ceiling_run(s, Vector3(r.position.x, top, c.y), Vector3(r.end.x, top, c.y))
	for x: float in [r.position.x, r.end.x]:
		if r.size.x > 30.0:
			_sign(s, Vector3(x + (0.03 if x < 0.0 else -0.03), y + 2.0, c.y + (0.0 if x < 0.0 else 1.5)), Vector3.RIGHT if x < 0.0 else Vector3.LEFT, TEAL, 0.7)
	# 바닥 안내선
	s.deco(Vector3(r.size.x, 0.006, 0.08), Vector3(c.x, y + 0.004, c.y - 0.5), TEAL)
	s.deco(Vector3(r.size.x, 0.006, 0.08), Vector3(c.x, y + 0.004, c.y - 0.34), ORANGE)
	# 넘어진 이동 침대, 흩어진 종이, 핏자국
	var t := Vector3(lerpf(r.position.x, r.end.x, 0.5), y, r.end.y - 0.55)
	var b := Basis(Vector3.UP, 0.12)
	s.box(Vector3(1.9, 0.08, 0.7), t + Vector3.UP * 0.72, FacilityShapes.DETAIL, true, PAPER.darkened(0.1), b)
	for k: float in [-0.8, 0.8]:
		s.deco(Vector3(0.05, 0.7, 0.6), t + b * Vector3(k, 0.35, 0), METAL, b)
	s.boxes.append({"size": Vector3(1.9, 0.7, 0.7), "xform": Transform3D(b, t + Vector3.UP * 0.35), "mat": FacilityShapes.DETAIL, "color": METAL, "collide": true, "nav": true, "hidden": true})
	s.deco(Vector3(1.2, 0.02, 0.6), t + Vector3.UP * 0.775, BLOOD, b)
	for k in 4:
		_stain(s, Vector3(lerpf(r.position.x + 2.0, r.end.x - 2.0, s.rng.randf()), y, c.y + s.rng.randf_range(-0.8, 0.8)), 1.1)
	_papers(s, r, y, int(r.size.x * 0.4))


## 화학 실험실: 가운데 실험대 두 줄, 벽을 따라 후드와 약품장.
static func _chem(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	for x: float in [c.x - 2.7, c.x + 1.3]:
		_bench(s, Vector3(x, y, c.y + 0.6), 4.6, 90.0, true)
		_chair(s, Vector3(x + 1.0, y, c.y - 0.6), s.rng.randf() < 0.5)
		_chair(s, Vector3(x - 1.0, y, c.y + 1.7), s.rng.randf() < 0.4)
	for k in 3:  # 배기 후드
		var at := Vector3(r.position.x + 0.45, y, c.y - 2.0 + k * 2.1)
		_solid(s, Vector3(0.9, 0.9, 1.9), at, BENCH)
		s.box(Vector3(0.85, 1.2, 0.08), at + Vector3(0, 1.5, 0.9), FacilityShapes.DETAIL, true, BENCH)
		s.box(Vector3(0.85, 1.2, 0.08), at + Vector3(0, 1.5, -0.9), FacilityShapes.DETAIL, true, BENCH)
		s.box(Vector3(0.9, 0.5, 1.9), at + Vector3(0, 2.3, 0), FacilityShapes.DETAIL, true, BENCH.darkened(0.12))
		s.deco(Vector3(0.03, 0.55, 1.7), at + Vector3(0.4, 1.78, 0), BuildingGen.GLASS)
		for i in 3:
			_bottle(s, at + Vector3(s.rng.randf_range(-0.25, 0.2), 0.91, s.rng.randf_range(-0.7, 0.7)))
	s.loot("lab_cabinet", r.end.x - 1.2, r.end.y - 0.27, 180.0, 1.0, y)
	s.loot("lab_cabinet", c.x + 0.6, r.end.y - 0.27, 180.0, 0.8, y)
	s.loot("lab_cabinet", c.x - 2.4, r.end.y - 0.27, 180.0, 0.6, y)
	_papers(s, r, y, 9)


## 생물 실험실: 실험대, 표본 통, 원심 분리기, 부검대.
static func _bio(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	_bench(s, Vector3(c.x - 3.0, y, r.end.y - 0.45), 5.4, 0.0)
	_bench(s, Vector3(c.x + 2.6, y, c.y + 0.4), 3.6, 90.0, true)
	# 부검대와 등
	var t := Vector3(c.x - 2.0, y, c.y + 0.3)
	_solid(s, Vector3(0.5, 0.8, 0.5), t, METAL)
	s.box(Vector3(2.1, 0.08, 0.85), t + Vector3.UP * 0.86, FacilityShapes.DETAIL, true, METAL.lightened(0.2))
	s.deco(Vector3(1.5, 0.02, 0.6), t + Vector3(0.1, 0.91, 0), BLOOD)
	s.deco(Vector3(0.04, 1.1, 0.04), t + Vector3.UP * 2.6, METAL)
	PlantShapes.lathe(s, Transform3D(Basis(), t + Vector3.UP * 1.95), [Vector2(0.38, 0.0), Vector2(0.3, 0.12), Vector2(0.05, 0.16)], 10, PAPER)
	_stain(s, t + Vector3(0.6, 0, 0.9), 1.5)
	for i in 3:  # 벽을 따라 선 표본 통
		s.nodes.append({"kind": "tank", "pos": Vector3(r.end.x - 0.7, y, r.position.y + 5.2 + i * 1.6), "radius": 0.42, "height": 1.9, "color": "#7fd6a0", "broken": s.rng.randf() < 0.35})
		PlantShapes.solid(s, Vector3(0.95, 2.6, 0.95), Vector3(r.end.x - 0.7, y + 1.3, r.position.y + 5.2 + i * 1.6))
	s.loot("lab_cabinet", r.position.x + 1.5, r.position.y + 0.27, 0.0, 1.0, y)
	s.loot("specimen_freezer", r.end.x - 1.4, r.position.y + 0.42, 0.0, 1.0, y)
	s.loot("medcabinet", c.x + 2.4, r.position.y + 0.17, 0.0, 0.8, y)
	_papers(s, r, y, 6)


static func _records(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	s._desk(Vector3(c.x, y, c.y + 0.6), 0.0)
	_monitor(s, Vector3(c.x + 0.3, y + 0.79, c.y + 0.6), Basis(Vector3.UP, PI))
	_chair(s, Vector3(c.x, y, c.y + 1.7))
	for i in 3:
		s.loot("file_cabinet", r.position.x + 0.27, c.y - 1.2 + i * 1.3, 90.0, 0.75, y)
	s.loot("command_safe", r.end.x - 0.5, r.end.y - 0.4, 180.0, 1.0, y)
	s.deco(Vector3(0.03, 1.1, 1.9), Vector3(r.end.x - 0.03, y + 1.7, c.y), PAPER)
	for i in 7:
		s.deco(Vector3(0.012, 0.22, 0.17), Vector3(r.end.x - 0.055, y + 1.7 + s.rng.randf_range(-0.4, 0.4), c.y + s.rng.randf_range(-0.8, 0.8)), [PAPER.darkened(0.2), FacilityShapes.YELLOW, TEAL][s.rng.randi() % 3])
	_papers(s, r, y, 16)


## 휴게실: 이층 침대, 탁자, 냉장고.
static func _rest(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	for i in 3:
		s._bunk(Vector3(r.position.x + 0.6 + i * 2.2, y, r.end.y - 1.1), s.rng.randf() < 0.2)
	_solid(s, Vector3(0.3, 0.7, 0.3), Vector3(c.x + 0.8, y, c.y - 0.4), METAL)
	s.box(Vector3(1.7, 0.06, 0.9), Vector3(c.x + 0.8, y + 0.74, c.y - 0.4), FacilityShapes.DETAIL, true, BENCH)
	_chair(s, Vector3(c.x - 0.4, y, c.y - 0.4))
	_chair(s, Vector3(c.x + 1.9, y, c.y - 1.0), true)
	s.loot("fridge", r.end.x - 0.4, c.y - 2.2, -90.0, 1.0, y)
	s.loot("cabinet", r.end.x - 0.3, c.y + 0.9, -90.0, 0.8, y)
	s.loot("army_locker", r.position.x + 0.27, c.y - 1.2, 90.0, 0.7, y)
	_papers(s, r, y, 4)


static func _server(s: FacilityShapes, r: Rect2, y: float) -> void:
	for row in 3:
		var z := r.position.y + 1.6 + row * 2.4
		for i in 5:
			var at := Vector3(r.position.x + 1.9 + i * 0.95, y, z)
			_solid(s, Vector3(0.88, 2.1, 0.8), at, DARK)
			for k in 6:
				s.deco(Vector3(0.74, 0.2, 0.02), at + Vector3(0, 0.35 + k * 0.29, 0.405), Color(0.19, 0.21, 0.23))
				if s.rng.randf() < 0.7:
					s.deco(Vector3(0.05, 0.03, 0.022), at + Vector3(0.28, 0.4 + k * 0.29, 0.41), FacilityShapes.YELLOW.lightened(0.2) if s.rng.randf() < 0.4 else Color(0.3, 0.75, 0.45))
	s.loot("electric_cabinet", r.end.x - 0.27, r.position.y + 6.8, -90.0, 1.0, y)
	s.loot("electric_cabinet", r.position.x + 0.27, r.end.y - 2.2, 90.0, 0.7, y)
	_ceiling_run(s, Vector3(r.end.x - 1.4, y + 2.95, r.position.y), Vector3(r.end.x - 1.4, y + 2.95, r.end.y))


## 비상 전원실: 디젤 발전기 두 대와 축전지 선반. 차단기는 시설 데이터의 nodes에 있다.
static func _power(s: FacilityShapes, r: Rect2, y: float) -> void:
	for k in 2:
		var at := Vector3(r.position.x + 1.7 if k == 0 else r.end.x - 1.7, y, r.get_center().y - 0.6)
		_solid(s, Vector3(1.5, 0.3, 3.4), at, DARK)
		_solid(s, Vector3(1.1, 1.1, 2.2), at + Vector3(0, 0.3, 0.4), Color(0.36, 0.46, 0.3))
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), at + Vector3(0, 0.85, -1.6)), 0.45, 0.9, 12, METAL)
		for i in 6:
			s.deco(Vector3(1.14, 0.03, 0.1), at + Vector3(0, 0.5 + i * 0.13, 1.45), DARK)
		PlantShapes.pipe(s, at + Vector3(0.2, 1.4, 0.7), at + Vector3(0.2, 3.1, 0.7), 0.1, FacilityShapes.RUST)
	_ceiling_run(s, Vector3(r.position.x, y + 2.95, r.end.y - 1.6), Vector3(r.end.x, y + 2.95, r.end.y - 1.6), false)
	s.loot("parts_crate", r.position.x + 0.9, r.end.y - 0.9, 0.0, 0.9, y)
	s.loot("toolbox", r.end.x - 0.6, r.end.y - 0.5, 180.0, 0.9, y)
	_stain(s, Vector3(r.get_center().x, y, r.get_center().y + 1.0), 1.2)


# ---------------------------------------------------------------- 지하 2층

## 배양실: 가운데 큰 배양조(노드), 둘레 난간과 관, 조작대 책상.
static func _culture(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := Vector3(-3.0, y, -3.0)
	PlantShapes.drum(s, Transform3D(Basis(), c), 2.6, 0.25, 24, METAL.darkened(0.25))
	PlantShapes.solid(s, Vector3(4.4, 5.0, 4.4), c + Vector3.UP * 2.5)
	s.nodes.append({"kind": "vat", "pos": c + Vector3.UP * 0.25, "radius": 1.7, "height": 3.1})
	PlantShapes.lathe(s, Transform3D(Basis(), c), [Vector2(2.1, 0.25), Vector2(2.0, 0.6), Vector2(1.72, 0.72)], 20, METAL)
	PlantShapes.lathe(s, Transform3D(Basis(), c), [Vector2(1.72, 3.2), Vector2(2.0, 3.35), Vector2(1.9, 3.8), Vector2(0.9, 4.2), Vector2(0.9, 4.6)], 20, METAL)
	for i in 4:  # 배양조에서 벽으로 가는 관
		var a := TAU * i / 4.0 + PI * 0.25
		var d := Vector3(sin(a), 0, cos(a))
		PlantShapes.pipe(s, c + d * 1.8 + Vector3.UP * 3.6, c + d * 5.4 + Vector3.UP * 3.9, 0.14, TEAL.lightened(0.1))
		PlantShapes.pipe(s, c + d * 5.4 + Vector3.UP * 3.9, c + d * 5.4 + Vector3.UP * 4.6, 0.14, TEAL.lightened(0.1))
		PlantShapes.drum(s, Transform3D(Basis(), c + d * 2.35 + Vector3.UP * 0.25), 0.16, 1.2, 8, ORANGE)
	# 조작대 책상(투입구·시동 장치는 nodes)
	_solid(s, Vector3(3.6, 0.86, 0.8), Vector3(-3.0, y, 1.6), BENCH)
	s.deco(Vector3(3.7, 0.06, 0.9), Vector3(-3.0, y + 0.89, 1.6), TOP)
	_monitor(s, Vector3(-4.3, y + 0.92, 1.55), Basis())
	_monitor(s, Vector3(-3.6, y + 0.92, 1.55), Basis())
	for e: Vector2 in [Vector2(r.end.x - 0.5, -10.4), Vector2(r.position.x + 0.5, 6.2), Vector2(r.end.x - 0.5, 0.6)]:
		_solid(s, Vector3(0.7, 4.6, 0.7), Vector3(e.x, y, e.y), METAL.darkened(0.3))
	for k in 5:
		_stain(s, Vector3(s.rng.randf_range(-10.0, 4.0), y, [-9.5, 4.2][k % 2] + s.rng.randf_range(-1.0, 1.0)), 1.6)
	s.loot("lab_cabinet", r.end.x - 0.27, -4.0, -90.0, 0.9, y)
	s.loot("lab_cabinet", r.end.x - 0.27, -2.6, -90.0, 0.7, y)
	s.loot("lab_crate", -9.0, r.end.y - 0.7, 170.0, 0.8, y)
	_ceiling_run(s, Vector3(r.position.x, y + 4.3, 4.6), Vector3(r.end.x, y + 4.3, 4.6))
	_papers(s, r, y, 14)


## 격리실: 앞(+X)이 깨진 강화 유리, 구석의 배수구와 할퀸 자국.
static func _cell(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	_solid(s, Vector3(0.8, 0.45, 2.0), Vector3(r.position.x + 0.5, y, r.position.y + 1.2), METAL)
	s.deco(Vector3(0.75, 0.1, 1.9), Vector3(r.position.x + 0.5, y + 0.5, r.position.y + 1.2), FacilityShapes.MATTRESS.darkened(0.3))
	for k in 3:
		s.deco(Vector3(0.012, 0.9, 0.05), Vector3(r.position.x + 0.012, y + 1.5, c.y + 0.7 + k * 0.14), BLOOD, Basis(Vector3.RIGHT, 0.35))
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(c.x, y, c.y + 0.4)), 0.3, 0.012, 10, DARK)
	_stain(s, Vector3(c.x + 0.8, y, c.y), 1.9)
	for k in 9:  # 문 앞에 쏟아진 유리 조각
		s.deco(Vector3(s.rng.randf_range(0.08, 0.3), 0.015, s.rng.randf_range(0.06, 0.24)), Vector3(r.end.x + s.rng.randf_range(-0.3, 1.2), y + 0.012, c.y + s.rng.randf_range(-1.0, 1.0)), BuildingGen.GLASS, Basis(Vector3.UP, s.rng.randf() * TAU))


## 표본 냉동실: 배양에 쓸 감염 조직 시료가 여기 있다.
static func _freezer(s: FacilityShapes, r: Rect2, y: float) -> void:
	for i in 4:
		s.loot("specimen_freezer", r.position.x + 1.2 + i * 1.95, r.position.y + 0.42, 0.0, 1.0, y)
	s.loot("specimen_freezer", r.position.x + 0.42, r.position.y + 3.0, 90.0, 0.8, y)
	_bench(s, Vector3(r.end.x - 0.45, y, r.get_center().y + 0.4), 2.6, 90.0)
	for k: float in [0.25, 0.75]:
		s.deco(Vector3(1.3, 0.4, 0.7), Vector3(lerpf(r.position.x, r.end.x, k), y + 2.9, r.position.y + 1.6), PAPER)


## 보관 금고: 배양이 끝나면 셔터가 열린다.
static func _vault(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	s.loot("lab_vault", c.x, r.position.y + 0.4, 0.0, 1.0, y)
	s.loot("lab_vault", c.x - 1.7, r.position.y + 0.4, 0.0, 1.0, y)
	s.loot("lab_crate", r.position.x + 0.7, c.y + 0.2, 90.0, 1.0, y)
	s.loot("weapon_rack", r.end.x - 0.27, c.y, -90.0, 1.0, y)
	s.loot("ammo_crate", c.x + 1.8, r.position.y + 0.5, 0.0, 1.0, y)
	for x: float in [r.position.x + 0.7, r.end.x - 0.7]:
		s.nodes.append({"kind": "tank", "pos": Vector3(x, y, r.position.y + 0.7), "radius": 0.3, "height": 1.3, "color": "#8fc7ff"})
		PlantShapes.solid(s, Vector3(0.7, 1.9, 0.7), Vector3(x, y + 0.95, r.position.y + 0.7))


static func _control(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	_solid(s, Vector3(0.8, 0.86, 5.0), Vector3(c.x + 0.4, y, c.y - 0.6), BENCH)
	s.deco(Vector3(0.9, 0.06, 5.1), Vector3(c.x + 0.4, y + 0.89, c.y - 0.6), TOP)
	for i in 5:
		_monitor(s, Vector3(c.x + 0.45, y + 0.92, c.y - 2.6 + i), Basis(Vector3.UP, -PI * 0.5))
	for i in 2:
		_chair(s, Vector3(c.x - 0.7, y, c.y - 1.8 + i * 2.2), i == 1)
	for k in 6:
		s.deco(Vector3(0.03, 0.7, 1.1), Vector3(r.end.x - 0.02, y + 1.3 + (k % 2) * 0.85, c.y - 1.6 + int(k / 2.0) * 1.25), SCREEN)
	s.loot("file_cabinet", r.position.x + 1.4, r.position.y + 0.27, 0.0, 0.8, y)
	s.loot("security_locker", r.position.x + 3.0, r.position.y + 0.27, 0.0, 0.9, y)
	_papers(s, r, y, 8)


static func _pump(s: FacilityShapes, r: Rect2, y: float) -> void:
	var c := r.get_center()
	for k: float in [-1.0, 1.0]:
		var at := Vector3(c.x + k * 2.6, y, r.end.y - 1.5)
		PlantShapes.drum(s, Transform3D(Basis(), at), 0.9, 2.3, 14, TEAL.lightened(0.12))
		PlantShapes.solid(s, Vector3(1.7, 2.3, 1.7), at + Vector3.UP * 1.15)
		PlantShapes.pipe(s, at + Vector3(0, 2.3, 0), at + Vector3(0, 3.3, 0), 0.12, METAL)
	PlantShapes.pipe(s, Vector3(r.position.x, y + 0.5, r.end.y - 0.4), Vector3(r.end.x, y + 0.5, r.end.y - 0.4), 0.14, ORANGE)
	s.loot("parts_crate", r.end.x - 0.9, r.position.y + 1.2, -90.0, 0.8, y)
	s.loot("toolbox", r.position.x + 0.5, r.position.y + 2.6, 90.0, 0.7, y)
