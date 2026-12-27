## 지하철 모양(순수 계산, 작업 스레드에서 호출 가능): 길가 입구, 역 안 가구, 청크마다 잘라 만드는 굽은 터널과 옆방.
## 역의 방·계단은 Underground가 metro.json 배치로 만들고, 여기서는 방 안을 채운다. 좌표는 역 기준(MetroMap 참고).
class_name MetroShapes
extends RefCounted

const TILE := Color(0.30, 0.42, 0.44)
const STEEL := Color(0.46, 0.49, 0.5)
const DARK := Color(0.12, 0.13, 0.14)
const RAIL := Color(0.38, 0.33, 0.3)
const TIE := Color(0.29, 0.24, 0.2)
const YELLOW := Color(0.8, 0.63, 0.14)
const CREAM := Color(0.74, 0.71, 0.62)
const RUST := Color(0.36, 0.23, 0.16)
const PIPE := Color(0.3, 0.34, 0.33)
const AMBER := "#ffb066"
const COOL := "#e4efff"
const RAIL_GAUGE := 0.75  # 선로 가운데에서 레일까지
## 레일 윗면 높이(선로 바닥 기준)
const RAIL_TOP := 0.2
const WALL_H := 3.0
const TUNNEL_WALL := "tunnel_wall"
const TUNNEL_FLOOR := "tunnel_floor"


static func build(type: String, s: FacilityShapes) -> bool:
	if type != "metro_entrance":
		return false
	_entrance(s)
	return true


# ---------------------------------------------------------------- 입구

## 길가의 역 입구: 계단 구멍을 두른 낮은 벽과 유리, 휘어진 지붕. -X 끝과 도로 쪽(+Z) 앞에서 들어간다.
static func _entrance(s: FacilityShapes) -> void:
	var wall := "metro_wall"
	var x0 := -7.6
	var x1 := 5.1
	var z := 2.1
	# 바닥: 계단 구멍 둘레
	for r: Rect2 in Underground._minus(Rect2(x0 - 0.2, -z - 0.25, x1 - x0 + 0.4, z * 2.0 + 0.5), [[-4.55, -1.45, 4.45, 1.45]]):
		s.box(Vector3(r.size.x, 0.4, r.size.y), Vector3(r.get_center().x, -0.16, r.get_center().y), "metro_floor")
	s.deco(Vector3(0.24, 0.015, 2.7), Vector3(-4.75, 0.045, 0), YELLOW)
	# 허리 벽: 구멍 둘레 세 쪽
	for e: float in [-1.0, 1.0]:
		var from := x0 if e < 0.0 else -4.6
		s.wall(Vector3((from + x1) * 0.5, 0, e * (z - 0.1)), true, x1 - from, 1.0, [], wall, 0.2)
		s.deco(Vector3(x1 - from + 0.06, 0.07, 0.28), Vector3((from + x1) * 0.5, 1.03, e * (z - 0.1)), TILE)
		s.deco(Vector3(x1 - from, 0.26, 0.012), Vector3((from + x1) * 0.5, 0.42, e * (z + 0.006)), TILE)
		var n := int((x1 - from) / 1.55)
		for i in n:  # 유리(몇 장은 깨짐)와 창살
			var x := from + (i + 0.5) * (x1 - from) / n
			if s.rng.randf() < 0.62:
				s.deco(Vector3((x1 - from) / n - 0.08, 1.25, 0.03), Vector3(x, 1.7, e * (z - 0.1)), BuildingGen.GLASS)
			else:
				s.deco(Vector3((x1 - from) / n * 0.5, 0.4, 0.03), Vector3(x - 0.2, 1.27, e * (z - 0.1)), BuildingGen.GLASS)
		s.boxes.append({"size": Vector3(x1 - from, 1.35, 0.1), "xform": Transform3D(Basis(), Vector3((from + x1) * 0.5, 1.7, e * (z - 0.1))), "mat": FacilityShapes.DETAIL, "color": DARK, "collide": true, "nav": true, "hidden": true})
	s.wall(Vector3(x1 - 0.1, 0, 0), false, z * 2.0 - 0.4, 2.5, [], wall, 0.2)
	s.deco(Vector3(0.05, 0.9, 2.6), Vector3(x1 - 0.22, 1.6, 0), TILE)
	# 기둥과 지붕(가운데가 높은 판)
	for x: float in [x0 + 0.1, -4.6, -1.4, 1.8, x1 - 0.1]:
		for e: float in [-1.0, 1.0]:
			s.box(Vector3(0.14, 2.6, 0.14), Vector3(x, 1.3, e * (z - 0.1)), FacilityShapes.FRAME)
	var w := x1 - x0 + 0.7
	for k: Array in [[-1.0, 0.24], [1.0, 0.24]]:
		s.box(Vector3(w, 0.1, 1.75), Vector3((x0 + x1) * 0.5, 2.74, k[0] * 1.66), FacilityShapes.STEEL, true, Color.WHITE, Basis(Vector3.RIGHT, k[0] * k[1]))
	s.box(Vector3(w, 0.1, 1.7), Vector3((x0 + x1) * 0.5, 2.94, 0), FacilityShapes.STEEL)
	s.deco(Vector3(w + 0.06, 0.2, 0.08), Vector3((x0 + x1) * 0.5, 2.5, 2.5), TILE)
	s.deco(Vector3(w + 0.06, 0.2, 0.08), Vector3((x0 + x1) * 0.5, 2.5, -2.5), TILE)
	# 이름판과 길가 표지 기둥(동그라미에 두 줄 선로)
	s.deco(Vector3(3.6, 0.56, 0.1), Vector3(-5.2, 2.36, z + 0.12), DARK)
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(-5.2, 2.36, z + 0.18), "size": 0.3, "text": "name"})
	s.box(Vector3(0.14, 3.6, 0.14), Vector3(x0 - 0.9, 1.7, z - 0.1), FacilityShapes.FRAME)
	var face := Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x0 - 0.9, 3.7, z - 0.16))
	PlantShapes.drum(s, face, 0.62, 0.12, 20, YELLOW)
	PlantShapes.drum(s, face.translated_local(Vector3(0, -0.012, 0)), 0.5, 0.144, 20, DARK)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.09, 0.72, 0.17), Vector3(x0 - 0.9 + e * 0.16, 3.7, z - 0.1), YELLOW, Basis(Vector3.BACK, -e * 0.2))
	for y: float in [-0.2, 0.0, 0.2]:
		s.deco(Vector3(0.62 - y * 0.6, 0.06, 0.168), Vector3(x0 - 0.9, 3.7 + y, z - 0.1), YELLOW)
	_litter(s, Rect2(x0, -1.6, 3.0, 3.2), 0.05, 5)
	s.nodes.append({"kind": "lamp", "pos": Vector3(-5.9, 2.8, 0), "mode": "always", "range": 6.5, "color": AMBER})


# ---------------------------------------------------------------- 역 안

static func furnish(s: FacilityShapes, kit: String, r: Rect2, y: float) -> void:
	match kit:
		"metro_stair": _stair_room(s, r, y)
		"metro_ticket": _ticket(s, r, y)
		"metro_office": _office(s, r, y)
		"metro_hall": _hall(s, r, y)


static func _solid(s: FacilityShapes, size: Vector3, at: Vector3, c: Color, b := Basis()) -> void:
	s.box(size, at + Vector3.UP * size.y * 0.5, FacilityShapes.DETAIL, true, c, b)


## 바닥에 흩어진 종이·먼지 얼룩.
static func _litter(s: FacilityShapes, r: Rect2, y: float, n: int) -> void:
	for i in n:
		var at := Vector3(s.rng.randf_range(r.position.x, r.end.x), y + 0.006 + i * 0.0005, s.rng.randf_range(r.position.y, r.end.y))
		if s.rng.randf() < 0.3:
			PlantShapes.drum(s, Transform3D(Basis(), at), s.rng.randf_range(0.2, 0.6), 0.004, 8, Color(0.2, 0.18, 0.15).lerp(Color(0.35, 0.32, 0.27), s.rng.randf()))
		else:
			s.deco(Vector3(0.2, 0.005, 0.28), at, CREAM.darkened(s.rng.randf_range(0.0, 0.35)), Basis(Vector3.UP, s.rng.randf() * TAU))


## 벽 광고판(바랜 색 판). out = 벽에서 나오는 방향.
static func _poster(s: FacilityShapes, at: Vector3, out: Vector3, w := 1.5, h := 1.05) -> void:
	var b := Basis(Vector3.UP.cross(out), Vector3.UP, out)
	var c: Color = [Color(0.42, 0.28, 0.22), Color(0.26, 0.36, 0.42), Color(0.45, 0.42, 0.28), Color(0.3, 0.38, 0.3)][s.rng.randi() % 4]
	s.deco(Vector3(w + 0.12, h + 0.12, 0.04), at, DARK, b)
	s.deco(Vector3(w, h, 0.02), at + out * 0.022, c, b)
	s.deco(Vector3(w * 0.86, h * 0.2, 0.01), at + out * 0.034 + Vector3.UP * h * 0.32, CREAM, b)
	for i in 3:
		s.deco(Vector3(w * s.rng.randf_range(0.25, 0.6), h * 0.05, 0.01), at + out * 0.034 - Vector3.UP * h * (0.12 + i * 0.11), CREAM.darkened(0.2), b)


## 노선도 판: 역 수만큼의 점을 잇는 고리.
static func _line_board(s: FacilityShapes, at: Vector3, out: Vector3) -> void:
	var b := Basis(Vector3.UP.cross(out), Vector3.UP, out)
	s.deco(Vector3(2.4, 1.1, 0.05), at, CREAM, b)
	s.deco(Vector3(2.46, 0.2, 0.06), at + Vector3.UP * 0.5, TILE, b)
	for i in 24:
		var a := TAU * i / 24.0
		var p := Vector3(cos(a) * 0.85, sin(a) * 0.28 - 0.08, 0.035)
		s.deco(Vector3(0.24, 0.045, 0.012), at + b * p, YELLOW.darkened(0.15), b * Basis(Vector3.BACK, atan2(cos(a) * 0.28, -sin(a) * 0.85)))
	for a: float in [0.4, 2.5, 4.4]:
		s.deco(Vector3(0.13, 0.13, 0.02), at + b * Vector3(cos(a) * 0.85, sin(a) * 0.28 - 0.08, 0.042), DARK, b)


static func _bench(s: FacilityShapes, at: Vector3, yaw := 0.0) -> void:
	var b := Basis(Vector3.UP, yaw)
	s.box(Vector3(1.9, 0.08, 0.46), at + Vector3.UP * 0.44, FacilityShapes.DETAIL, true, Color(0.4, 0.29, 0.19), b)
	s.deco(Vector3(1.9, 0.36, 0.05), at + b * Vector3(0, 0.74, -0.22), Color(0.4, 0.29, 0.19), b)
	for k: float in [-0.75, 0.75]:
		s.deco(Vector3(0.07, 0.44, 0.42), at + b * Vector3(k, 0.22, 0), DARK, b)


static func _bin(s: FacilityShapes, at: Vector3) -> void:
	PlantShapes.drum(s, Transform3D(Basis(), at), 0.24, 0.78, 10, TILE.darkened(0.3))
	PlantShapes.solid(s, Vector3(0.4, 0.78, 0.4), at + Vector3.UP * 0.39)


## 자동판매기·표 판매기. face = 앞 방향.
static func _machine(s: FacilityShapes, at: Vector3, out: Vector3, c: Color) -> void:
	var b := Basis(Vector3.UP.cross(out), Vector3.UP, out)
	_solid(s, Vector3(0.95, 1.85, 0.62), at, c, b)
	s.deco(Vector3(0.6, 0.72, 0.02), at + b * Vector3(-0.1, 1.28, 0.315), Color(0.05, 0.08, 0.1), b)
	s.deco(Vector3(0.12, 0.5, 0.02), at + b * Vector3(0.34, 1.2, 0.315), STEEL, b)
	s.deco(Vector3(0.6, 0.18, 0.03), at + b * Vector3(-0.05, 0.42, 0.315), DARK, b)
	s.deco(Vector3(0.95, 0.12, 0.02), at + b * Vector3(0, 1.76, 0.316), CREAM, b)


static func _stair_room(s: FacilityShapes, r: Rect2, y: float) -> void:
	_litter(s, Rect2(r.position + Vector2(0.3, 0.3), Vector2(minf(r.size.x - 0.6, 3.0), r.size.y - 0.6)), y, 4)
	if r.size.x > 11.8 and r.size.x < 12.4:  # 승강장으로 내려온 곳
		s.deco(Vector3(0.03, 0.5, 1.6), Vector3(r.position.x + 0.03, y + 2.1, r.get_center().y), TILE)


## 표 사는 곳: 개찰구 한 줄, 표 판매기, 매점.
static func _ticket(s: FacilityShapes, r: Rect2, y: float) -> void:
	var top := y + 3.4
	for z: float in [-3.1, -0.9, 1.3, 3.5]:  # 개찰구(사이 폭 2m 안팎)
		_solid(s, Vector3(1.5, 1.0, 0.26), Vector3(13.4, y, z), STEEL)
		s.deco(Vector3(1.4, 0.03, 0.28), Vector3(13.4, y + 1.01, z), DARK)
		s.deco(Vector3(0.05, 0.12, 0.27), Vector3(12.7, y + 0.8, z), Color(0.65, 0.14, 0.1))
		s.deco(Vector3(0.5, 0.05, 0.05), Vector3(13.7, y + 0.8, z + 0.36), STEEL, Basis(Vector3.UP, 1.2))
	for z: float in [r.position.y + 0.25, r.end.y - 0.25]:
		_solid(s, Vector3(0.2, 1.0, 0.5), Vector3(13.4, y, z), STEEL)
	for x: float in [8.4, 9.6]:
		_machine(s, Vector3(x, y, r.end.y - 0.34), Vector3.FORWARD, TILE)
	_line_board(s, Vector3(12.0, y + 1.75, r.end.y - 0.03), Vector3.FORWARD)
	for x: float in [16.0, 20.2]:  # 기둥(매점 카운터와 줄을 맞춰 뒤쪽 길을 막지 않게)
		_solid(s, Vector3(0.5, 3.4, 0.5), Vector3(x, y, -0.6), CREAM)
		s.deco(Vector3(0.54, 0.5, 0.54), Vector3(x, y + 1.3, -0.6), TILE)
	# 매점: 카운터와 선반
	_solid(s, Vector3(0.6, 1.05, 3.0), Vector3(20.2, y, -3.35), Color(0.4, 0.3, 0.2))
	s.deco(Vector3(0.72, 0.05, 3.1), Vector3(20.2, y + 1.07, -3.35), DARK)
	for i in 4:
		s.deco(Vector3(0.7, 0.04, 0.72), Vector3(20.2, y + 2.6, -4.5 + i * 0.76), CREAM if i % 2 == 0 else Color(0.55, 0.2, 0.15), Basis(Vector3.BACK, 0.3))
	s.loot("shelf", 22.5, -3.4, -90.0, 0.9, y)
	s.loot("crate", 22.2, 3.9, 180.0, 0.7, y)
	_machine(s, Vector3(16.6, y, r.position.y + 0.34), Vector3.BACK, Color(0.45, 0.16, 0.13))
	_bench(s, Vector3(18.4, y, r.position.y + 0.32))
	_bin(s, Vector3(15.6, y, r.position.y + 0.4))
	_poster(s, Vector3(r.end.x - 0.03, y + 1.8, 1.0), Vector3.LEFT)
	_poster(s, Vector3(16.4, y + 1.8, r.end.y - 0.03), Vector3.FORWARD)
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(19.3, y + 2.9, r.end.y - 0.05), "yaw": PI, "size": 0.2, "text": "platform"})
	PlantShapes.pipe(s, Vector3(r.position.x, top - 0.25, -4.6), Vector3(r.end.x, top - 0.25, -4.6), 0.1, PIPE)
	_litter(s, r.grow(-0.5), y, 22)


## 역무실: 책상, 사물함, 약장.
static func _office(s: FacilityShapes, r: Rect2, y: float) -> void:
	_solid(s, Vector3(1.9, 0.76, 0.8), Vector3(9.4, y, -8.6), Color(0.38, 0.29, 0.2))
	s.deco(Vector3(0.52, 0.34, 0.05), Vector3(9.6, y + 1.0, -8.7), DARK)
	s.deco(Vector3(0.3, 0.012, 0.22), Vector3(9.0, y + 0.77, -8.4), CREAM, Basis(Vector3.UP, 0.4))
	_solid(s, Vector3(0.5, 0.46, 0.5), Vector3(9.4, y, -9.6), DARK)
	s.loot("security_locker", 13.0, r.position.y + 0.3, 0.0, 1.0, y)
	s.loot("security_locker", 14.0, r.position.y + 0.3, 0.0, 0.5, y)
	s.loot("file_cabinet", r.position.x + 0.3, -9.8, 90.0, 0.8, y)
	s.loot("medcabinet", r.position.x + 0.2, -6.4, 90.0, 0.8, y + 1.1)
	s.loot("toolbox", 14.3, -6.6, -90.0, 0.8, y)
	_poster(s, Vector3(r.end.x - 0.03, y + 1.7, -8.6), Vector3.LEFT, 1.2, 0.9)
	_litter(s, r.grow(-0.4), y, 10)


## 승강장: 1m 높은 바닥, 양 끝 계단, 기둥, 의자, 선로.
static func _hall(s: FacilityShapes, r: Rect2, y: float) -> void:
	var py := y + 1.0
	var x0 := -14.0
	var x1 := 22.0
	var edge := 14.55  # 열차와 승강장 사이 15cm
	var z0 := r.position.y
	var cz := (z0 + edge) * 0.5
	s.box(Vector3(x1 - x0, 1.0, edge - z0), Vector3((x0 + x1) * 0.5, y + 0.5, cz), "metro_floor")
	s.deco(Vector3(x1 - x0, 0.012, 0.34), Vector3((x0 + x1) * 0.5, py + 0.004, edge - 0.5), YELLOW)
	s.deco(Vector3(x1 - x0, 0.14, 0.03), Vector3((x0 + x1) * 0.5, py - 0.08, edge + 0.01), CREAM)
	for e: Array in [[x0, -1.0], [x1, 1.0]]:  # 선로로 내려가는 계단
		for i in 4:
			var h := 0.8 - i * 0.2
			s.box(Vector3(0.32, h, 2.6), Vector3(e[0] + e[1] * (0.15 + i * 0.3), y + h * 0.5, 12.0), FacilityShapes.CONCRETE)
		s.deco(Vector3(0.1, 0.02, 2.6), Vector3(e[0] - e[1] * 0.06, py + 0.008, 12.0), YELLOW)
	for x: float in [-11.0, -4.0, 3.0, 12.4, 19.0]:
		_solid(s, Vector3(0.55, 4.4, 0.55), Vector3(x, py, 12.9), CREAM)
		s.deco(Vector3(0.59, 0.9, 0.59), Vector3(x, py + 1.5, 12.9), TILE)
		s.deco(Vector3(0.75, 0.2, 0.75), Vector3(x, py + 4.25, 12.9), CREAM.darkened(0.2))
	s.deco(Vector3(x1 - x0, 0.24, 0.3), Vector3((x0 + x1) * 0.5, y + 5.28, 12.9), CREAM.darkened(0.25))
	for x: float in [-8.6, 0.0, 14.6]:
		_bench(s, Vector3(x, py, z0 + 0.34))
	_bin(s, Vector3(-6.8, py, z0 + 0.4))
	_bin(s, Vector3(17.0, py, z0 + 0.4))
	_machine(s, Vector3(-12.6, py, z0 + 0.36), Vector3.BACK, Color(0.2, 0.33, 0.45))
	s.loot("crate", 20.8, z0 + 0.7, 0.0, 0.9, py)
	s.loot("toolbox", -13.0, 13.4, 20.0, 0.6, py)
	s.loot("parts_crate", 24.6, 9.2, -90.0, 0.8, y)
	for x: float in [-9.5, -2.5, 12.0, 18.6]:
		_poster(s, Vector3(x, py + 1.8, z0 + 0.03), Vector3.BACK)
	for x: float in [-12.0, -5.0, 11.0, 18.0]:
		_poster(s, Vector3(x, y + 2.3, r.end.y - 0.03), Vector3.FORWARD, 2.6, 1.3)
	_line_board(s, Vector3(3.2, y + 2.5, r.end.y - 0.03), Vector3.FORWARD)
	# 역 이름판: 승강장 쪽 벽과 선로 건너편 벽
	for e: Array in [[-6.0, z0 + 0.04, 0.0], [10.6, z0 + 0.04, 0.0], [-1.0, r.end.y - 0.04, PI], [7.6, r.end.y - 0.04, PI]]:
		var out := 1.0 if e[2] == 0.0 else -1.0
		s.deco(Vector3(3.0, 0.62, 0.05), Vector3(e[0], y + 4.0, e[1]), DARK)
		s.nodes.append({"kind": "metro_sign", "pos": Vector3(e[0], y + 4.0, e[1] + out * 0.05), "yaw": e[2], "size": 0.32, "text": "name"})
	_litter(s, Rect2(x0 + 0.4, z0 + 0.5, x1 - x0 - 0.8, edge - z0 - 1.0), py, 26)
	# 선로
	var tz := float(MetroMap.cfg()["station"]["track_z"])
	for k in int(r.size.x / 0.8):
		s.deco(Vector3(0.24, 0.1, 2.3), Vector3(r.position.x + 0.4 + k * 0.8, y + 0.04, tz), TIE.darkened(s.rng.randf_range(0.0, 0.2)))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(r.size.x, 0.13, 0.07), Vector3(r.get_center().x, y + RAIL_TOP - 0.065, tz + e * RAIL_GAUGE), RAIL)
	PlantShapes.pipe(s, Vector3(r.position.x, y + 0.5, r.end.y - 0.3), Vector3(r.end.x, y + 0.5, r.end.y - 0.3), 0.09, PIPE)


# ---------------------------------------------------------------- 터널

## 청크 me에 걸친 터널·옆방을 out(FacilityGen.chunk_parts 형식)에 더한다. 조각은 가운데가 든 청크가 맡고 이웃에는 길찾기 면만 넘긴다.
static func chunk_parts(g: TerrainGen, me: Vector2i, rect: Rect2, out: Dictionary) -> void:
	var m := g.atlas.metro()
	if m == null:
		return
	var o := g.chunk_origin(me.x, me.y)
	var found: Dictionary = m.index.segments_in(rect.grow(FacilityGen.NAV_EDGE + m.half_width + 6.0))
	if found.is_empty():
		return
	var gaps := {}  # 옆방이 뚫린 구간 -> 쪽
	for r: Dictionary in m.rooms:
		gaps[r["seg"]] = r["side"]
	var s := FacilityShapes.new()
	s.rng.seed = hash([g.seed_value, me, "metro"])
	var faces := PackedVector3Array()  # 내 조각의 면(충돌·길찾기)
	var bits: Array = []
	var last := m.line.pts.size() - 2
	for i: int in found[0]:
		for part: Array in m.open_parts(i):
			var a := _ring(m, part[0], o)
			var b := _ring(m, part[1], o)
			var mid := m.line.point((part[0] + part[1]) * 0.5)
			var side: float = gaps.get(i, 0.0)
			var tris := _shell(a, b, side)
			if g.chunk_of_xz(mid) != me:
				out["nav"].append_array(tris["floor"])
				out["nav"].append_array(tris["wall"])
				continue
			s.tris.append([TUNNEL_FLOOR, tris["floor"], Color.WHITE])
			s.tris.append([TUNNEL_WALL, tris["wall"], Color.WHITE])
			s.tris.append([TUNNEL_WALL, tris["roof"], Color.WHITE])
			for k: String in ["floor", "wall", "roof"]:
				faces.append_array(tris[k])
			bits.append_array([tris["floor"], tris["wall"]])
			for e: Array in [[part[0], part[2], a], [part[1], part[3], b]]:
				if e[1]:
					s.tris.append([TUNNEL_WALL, _portal(e[2]), Color.WHITE])
			_dress(s, m, part[0], part[1], a, b, mini(i, last), side)
	if not s.tris.is_empty():
		_lamps(s, m, g, me, o)
		s.nodes.append({"kind": "depths", "pos": Vector3.ZERO, "level": 0})
		var data := s.finish("metro_tunnel", Transform3D.IDENTITY)
		for n: Dictionary in data["nodes"]:
			n["facility"] = FacilityDepths.TUNNEL
		data["faces"] = faces
		var walk: PackedVector3Array = data["nav_faces"]
		for t: PackedVector3Array in bits:
			walk.append_array(t)
		data["nav_faces"] = walk
		out["buildings"].append(data)
	for r: Dictionary in m.rooms:
		var at: Vector3 = (r["xform"] as Transform3D).origin
		var mine := g.chunk_of(at) == me
		if not mine and not rect.grow(FacilityGen.NAV_EDGE + 5.0).has_point(Vector2(at.x, at.z)):
			continue
		var data := _room(r, Transform3D(Basis(), -o) * (r["xform"] as Transform3D))
		if mine:
			out["buildings"].append(data)
		else:
			out["nav"].append_array((data["xform"] as Transform3D) * (data["nav_faces"] as PackedVector3Array))


## t에서 자른 터널 단면의 점 8개(왼쪽 아래 → 천장 → 오른쪽 아래, 청크 기준).
static func _ring(m: MetroMap, t: float, o: Vector3) -> PackedVector3Array:
	var p := m.line.point(t)
	var side := m.line.tangent(t).orthogonal()
	var h := m.line.height_at(t)
	var w := m.half_width
	var out := PackedVector3Array()
	for e: Array in [[-w, 0.0], [-w, WALL_H], [-w * 0.74, m.height - 0.45], [-w * 0.34, m.height], [w * 0.34, m.height], [w * 0.74, m.height - 0.45], [w, WALL_H], [w, 0.0]]:
		out.append(Vector3(p.x + side.x * e[0], h + e[1], p.y + side.y * e[0]) - o)
	return out


## 두 단면 사이의 면 {floor, wall, roof}(안쪽을 보는 면). gap = 옆방이 뚫린 쪽(-1·1, 없으면 0).
static func _shell(a: PackedVector3Array, b: PackedVector3Array, gap: float) -> Dictionary:
	var axis := Vector3.ZERO
	for p in a + b:
		axis += p / 16.0
	var out := {"floor": PackedVector3Array(), "wall": PackedVector3Array(), "roof": PackedVector3Array()}
	for k in 8:
		if (k == 0 and gap < 0.0) or (k == 6 and gap > 0.0):
			continue
		var q := (k + 1) % 8
		var mid := (a[k] + a[q] + b[k] + b[q]) * 0.25
		var part: PackedVector3Array = out["floor" if k == 7 else ("wall" if k == 0 or k == 6 else "roof")]
		BuildingGen._add_quad(part, a[k], a[q], b[q], b[k], mid * 2.0 - axis)
	return out


## 역으로 나오는 입구: 둥근 단면과 네모난 구멍 사이의 두 귀퉁이(양면).
static func _portal(r: PackedVector3Array) -> PackedVector3Array:
	var out := PackedVector3Array()
	var up := Vector3.UP * (r[3].y - r[1].y)
	for tri: Array in [[r[1] + up, r[1], r[2]], [r[1] + up, r[2], r[3]], [r[6] + up, r[6], r[5]], [r[6] + up, r[5], r[4]]]:
		out.append_array([tri[0], tri[1], tri[2], tri[0], tri[2], tri[1]])
	return out


## 레일·침목·관·전선, 벽의 이음 띠, 떨어진 잔해.
static func _dress(s: FacilityShapes, m: MetroMap, t0: float, t1: float, a: PackedVector3Array, b: PackedVector3Array, seg: int, gap: float) -> void:
	var len_t := t1 - t0
	var ca := (a[0] + a[7]) * 0.5
	var cb := (b[0] + b[7]) * 0.5
	var fwd := (cb - ca).normalized()
	var look := Basis.looking_at(fwd)
	var dist := ca.distance_to(cb)
	var mid := (ca + cb) * 0.5
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.07, 0.13, dist + 0.06), mid + look * Vector3(e * RAIL_GAUGE, RAIL_TOP - 0.065, 0), RAIL, look)
	var n := maxi(int(round(dist / 0.8)), 1)
	for k in n:
		s.deco(Vector3(2.3, 0.1, 0.24), ca.lerp(cb, (k + 0.5) / n) + Vector3.UP * 0.04, TIE.darkened(s.rng.randf_range(0.0, 0.25)), look)
	# 벽을 따라가는 관과 전선 받침(옆방 앞은 위로만 지난다)
	for e: Array in [[1, 0.42, 0.16, PIPE], [0, 0.18, 0.07, RUST]]:
		var i: int = e[0]
		var k := 6 if i == 1 else 1
		var foot := 7 if i == 1 else 0
		var pa := a[foot].lerp(a[k], 1.0 - e[1] * 0.2) + (ca - a[foot]).normalized() * 0.14
		var pb := b[foot].lerp(b[k], 1.0 - e[1] * 0.2) + (cb - b[foot]).normalized() * 0.14
		s.deco(Vector3(e[2], e[2], pa.distance_to(pb) + 0.04), (pa + pb) * 0.5, e[3], Basis.looking_at(pb - pa))
	if seg % 4 == 0 and len_t > 3.0:  # 콘크리트 이음 띠
		for k in 7:
			if (k == 0 and gap < 0.0) or (k == 6 and gap > 0.0):
				continue
			var p := a[k]
			var q := a[k + 1]
			var axis := ca + Vector3.UP * 2.0
			var c := (p + q) * 0.5
			var up := (q - p).normalized()
			var inward := (axis - c)
			inward = (inward - up * inward.dot(up)).normalized()
			s.deco(Vector3(0.34, p.distance_to(q) + 0.05, 0.1), c + inward * 0.03, Color(0.4, 0.39, 0.36), Basis(up.cross(inward), up, inward))
	var roll := s.rng.randf()
	if roll < 0.16:  # 무너진 콘크리트 조각(벽 쪽, 밟고 지날 만큼 낮음)
		var e := 1.0 if s.rng.randf() < 0.5 else -1.0
		for k in 4:
			var size := Vector3(s.rng.randf_range(0.14, 0.42), s.rng.randf_range(0.1, 0.24), s.rng.randf_range(0.14, 0.4))
			s.deco(size, mid + look * Vector3(e * s.rng.randf_range(1.9, 2.5), size.y * 0.4, s.rng.randf_range(-1.4, 1.4)), Color(0.42, 0.41, 0.38).darkened(s.rng.randf_range(0.0, 0.3)), Basis(Vector3.UP, s.rng.randf() * TAU))
	elif roll < 0.3:
		var at := mid + look * Vector3(s.rng.randf_range(-2.1, 2.1), 0, 0)
		_litter(s, Rect2(at.x - 0.8, at.z - 0.8, 1.6, 1.6), at.y, 3)


## 터널 등: 세 개마다 하나는 늘 켜진 비상등, 나머지는 섬 전력망이 돌 때만.
static func _lamps(s: FacilityShapes, m: MetroMap, g: TerrainGen, me: Vector2i, o: Vector3) -> void:
	var gap := float(MetroMap.cfg()["line"]["lamp_gap"])
	for k in int(m.line.length() / gap):
		var t := k * gap + gap * 0.5
		var p := m.line.point(t)
		if g.chunk_of_xz(p) != me or not m.in_run(t, 3.0):
			continue
		var side := m.line.tangent(t).orthogonal() * (1.0 if k % 2 == 0 else -1.0)
		var at := Vector3(p.x + side.x * 1.3, m.line.height_at(t) + m.height - 0.22, p.y + side.y * 1.3) - o
		var always := k % 3 == 0
		s.nodes.append({"kind": "lamp", "pos": at, "yaw": atan2(side.x, side.y) + PI * 0.5, "mode": "always" if always else "grid", "range": 9.0 if always else 13.0, "color": AMBER if always else COOL})


## 옆방 하나(방 기준 좌표, +Z = 터널 쪽).
static func _room(r: Dictionary, xform: Transform3D) -> Dictionary:
	var s := FacilityShapes.new()
	s.rng.seed = r["seed"]
	s.id = "%s_" % r["id"]
	var size := MetroMap.ROOM_SIZE
	var t := 0.16
	s.box(Vector3(size.x, 0.25, size.z), Vector3(0, -0.125, 0), "metro_floor")
	s.boxes.append({"size": Vector3(size.x, 0.2, size.z), "xform": Transform3D(Basis(), Vector3(0, size.y + 0.1, 0)), "mat": FacilityShapes.LAB_CEILING, "color": Color.WHITE, "collide": true, "nav": false})
	s.wall(Vector3(0, 0, -size.z * 0.5 + t * 0.5), true, size.x, size.y, [], TUNNEL_WALL, t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (size.x - t) * 0.5, 0, 0), false, size.z, size.y, [], TUNNEL_WALL, t)
	var half := MetroMap.ROOM_OPENING * 0.5
	s.wall(Vector3(0, 0, size.z * 0.5 - t * 0.5), true, size.x, size.y, [[-half, half, 0.0, 2.5]], TUNNEL_WALL, t)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.12, 2.5, t + 0.1), Vector3(e * (half - 0.05), 1.25, size.z * 0.5 - t * 0.5), YELLOW.darkened(0.35))
	s.deco(Vector3(half * 2.0, 0.14, t + 0.1), Vector3(0, 2.47, size.z * 0.5 - t * 0.5), YELLOW.darkened(0.35))
	for e: Array in MetroMap.cfg()["rooms"][r["kind"]]["loot"]:
		s.loot(e[0], e[1], e[2], e[3], e[4], 1.0 if e[0] == "medcabinet" else 0.0)
	_litter(s, Rect2(-3.0, -2.0, 6.0, 4.0), 0.0, 9)
	match str(r["kind"]):
		"electric":
			for x: float in [-2.6, -1.6, -0.6]:
				PlantShapes.pipe(s, Vector3(x, 2.0, -2.2), Vector3(x, 3.0, -2.2), 0.05, RUST)
		"shelter":
			for k: float in [-1.0, 0.7]:
				s.deco(Vector3(0.75, 0.12, 1.8), Vector3(k, 0.06, -1.4), Color(0.36, 0.38, 0.3).darkened(s.rng.randf() * 0.3), Basis(Vector3.UP, s.rng.randf_range(-0.2, 0.2)))
				s.deco(Vector3(0.6, 0.12, 0.36), Vector3(k, 0.15, -2.0), CREAM.darkened(0.3))
		"cache":
			LabRooms._stain(s, Vector3(0.2, 0.0, 0.8), 1.4)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, 2.94, -0.4), "mode": "always" if r["kind"] in ["shelter", "cache"] else "grid", "range": 6.5, "color": AMBER})
	s.nodes.append({"kind": "depths", "pos": Vector3.ZERO, "level": 0})
	var data := s.finish("metro_room", xform)
	for n: Dictionary in data["nodes"]:
		n["facility"] = FacilityDepths.TUNNEL
	return data
