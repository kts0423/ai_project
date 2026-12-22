## 연구시설 땅 위 건물 모양(순수 계산, FacilityShapes가 부름): 본관(지하 계단이 여기서 내려감)·온실·동물 우리·접시 안테나·환기탑·자재동.
## 형식과 기본 조각은 FacilityShapes와 같다. +Z = 앞면. 지하는 Underground·LabRooms가 맡는다.
class_name LabShapes
extends RefCounted

const WHITE := Color(0.8, 0.82, 0.82)
const TEAL := Color(0.2, 0.36, 0.41)
const GREY := Color(0.4, 0.43, 0.45)
const T := FacilityShapes.T
const MAIN_W := 26.0
const MAIN_D := 14.6
## 본관 기준 지하 계단 구멍(시설 데이터 underground.holes와 같은 자리: 본관이 (0, -8)에 있어 z가 8 다르다)
const STAIR_HOLE := [-6.9, -6.9, 0.92, -4.1]


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"lab_main": _main(s)
		"greenhouse": _greenhouse(s)
		"kennel": _kennel(s)
		"dish": _dish(s)
		"vent_stack": _vent_stack(s)
		"lab_store": _store(s)
		_: return false
	return true


# ---------------------------------------------------------------- 본관

static func _main(s: FacilityShapes) -> void:
	var w := MAIN_W
	var d := MAIN_D
	var h := 3.6
	var fl := 0.25
	var y2 := h + fl
	var zf := d * 0.5
	var xr := w * 0.5
	var wall := FacilityShapes.LAB_WALL
	for p: Rect2 in Underground._minus(Rect2(-xr + 0.15, -zf + 0.15, w - 0.3, d - 0.3), [STAIR_HOLE]):
		s.box(Vector3(p.size.x, 0.06, p.size.y), Vector3(p.get_center().x, 0.0, p.get_center().y), FacilityShapes.LAB_FLOOR, false)
	# 바깥벽: 층마다 가로로 긴 창
	for k in 2:
		var y := y2 * k
		var front: Array = [[-1.3, 1.3, 0.0, 2.7]] if k == 0 else []
		for x: float in ([-10.6, -7.8, -3.4, 3.4, 7.8, 10.6] if k == 0 else [-10.6, -7.6, -4.6, -1.6, 1.6, 4.6, 7.6, 10.6]):
			front.append([x - 1.15, x + 1.15, 1.0, 2.6])
			s.window_trim(Vector3(x, y + 1.8, zf - T * 0.5), Vector3.BACK, 2.3, 1.6)
		s.wall(Vector3(0, y, zf - T * 0.5), true, w, h, front, wall)
		var back: Array = []
		for x: float in ([11.4] if k == 0 else [-10.6, -7.0, -3.4, 0.2]):
			back.append([x - 0.9, x + 0.9, 1.0, 2.4])
			s.window_trim(Vector3(x, y + 1.7, -zf + T * 0.5), Vector3.FORWARD, 1.8, 1.4)
		s.wall(Vector3(0, y, -zf + T * 0.5), true, w, h, back, wall)
		for e: float in [-1.0, 1.0]:
			var side: Array = []
			for z: float in [-2.4, 1.0, 4.4]:
				side.append([z - 1.0, z + 1.0, 1.0, 2.6])
				s.window_trim(Vector3(e * (xr - T * 0.5), y + 1.8, z), Vector3(e, 0, 0), 2.0, 1.6)
			s.wall(Vector3(e * (xr - T * 0.5), y, 0), false, d - 2.0 * T, h, side, wall)
		for e: float in [-1.0, 1.0]:  # 층마다 두른 청록 띠
			s.deco(Vector3(w + 0.14, 0.34, 0.08), Vector3(0, y + h - 0.1, e * (zf + 0.03)), TEAL)
			s.deco(Vector3(0.08, 0.34, d + 0.14), Vector3(e * (xr + 0.03), y + h - 0.1, 0), TEAL)
	s.door_trim(Vector3(0, 0, zf - T * 0.5), Vector3.BACK, 2.6, 2.7, TEAL)
	s.base_band(w, d, 2.6)
	# 현관 덮개와 간판
	s.box(Vector3(6.4, 0.22, 2.4), Vector3(0, 3.05, zf + 1.2), wall)
	s.deco(Vector3(6.44, 0.12, 2.44), Vector3(0, 3.0, zf + 1.2), TEAL)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.22, 3.3, 0.22), Vector3(e * 2.9, 1.4, zf + 2.15), FacilityShapes.FRAME)
	s.deco(Vector3(4.6, 0.8, 0.1), Vector3(0, y2 + 0.42, zf + 0.06), TEAL)
	s.deco(Vector3(0.5, 0.5, 0.12), Vector3(-1.8, y2 + 0.42, zf + 0.07), WHITE, Basis(Vector3.BACK, PI * 0.25))
	for e: Array in [[-0.35, 1.6, 0.56], [0.55, 2.4, 0.3]]:
		s.deco(Vector3(e[1], 0.13, 0.12), Vector3(e[0] + 0.25, y2 + e[2], zf + 0.07), WHITE)
	_main_stairs(s, w, d, h, fl)
	_main_ground(s, xr, zf, h)
	_main_upper(s, xr, zf, y2)
	# 옥상: 난간, 냉각기, 둥근 레이돔
	s.box(Vector3(w + 0.4, fl, d + 0.4), Vector3(0, y2 + h + fl * 0.5, 0), FacilityShapes.CONCRETE)
	var top := y2 + h + fl
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w + 0.4, 0.6, 0.2), Vector3(0, top + 0.28, e * (zf + 0.1)), WHITE)
		s.deco(Vector3(0.2, 0.6, d + 0.2), Vector3(e * (xr + 0.1), top + 0.28, 0), WHITE)
	for x: float in [-9.5, -6.3, -3.1]:
		s.deco(Vector3(2.2, 1.3, 1.8), Vector3(x, top + 0.65, -3.4), GREY)
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(x, top + 1.3, -3.4)), 0.7, 0.16, 12, FacilityShapes.DARK)
	PlantShapes.pipe(s, Vector3(-9.5, top + 0.5, -2.2), Vector3(4.0, top + 0.5, -2.2), 0.16, GREY.lightened(0.15))
	var dome := Transform3D(Basis(), Vector3(8.0, top, 0.6))
	PlantShapes.drum(s, dome, 2.5, 1.0, 20, GREY)
	PlantShapes.lathe(s, dome, [Vector2(2.7, 1.0), Vector2(3.0, 2.0), Vector2(2.9, 3.0), Vector2(2.3, 4.2), Vector2(1.3, 5.0), Vector2(0.0, 5.3)], 20, WHITE)
	s.deco(Vector3(0.08, 3.0, 0.08), Vector3(8.0, top + 6.6, 0.6), FacilityShapes.DARK)
	s.nodes.append({"kind": "beacon", "pos": Vector3(8.0, top + 8.2, 0.6)})


## 위층으로 가는 계단(뒤 벽 오른쪽)과 지하 계단 구멍의 난간.
static func _main_stairs(s: FacilityShapes, w: float, d: float, h: float, fl: float) -> void:
	var y2 := h + fl
	const N := 19
	const RUN := 0.31
	const WIDE := 1.9
	var rise := y2 / N
	var x0 := 4.4
	var z := -d * 0.5 + T + WIDE * 0.5
	for i in N:
		var top := rise * (i + 1)
		var tall := top if i < 3 else rise * 2.2
		s.box(Vector3(RUN + 0.02, tall, WIDE), Vector3(x0 + RUN * (i + 0.5), top - tall * 0.5, z), FacilityShapes.CONCRETE)
	var hx0 := x0 + RUN * 4.0
	var hx1 := x0 + RUN * N
	var hz := z + WIDE * 0.5 + 0.1
	for p: Rect2 in Underground._minus(Rect2(-w * 0.5 + T, -d * 0.5 + T, w - 2.0 * T, d - 2.0 * T), [[hx0, -d * 0.5, hx1, hz]]):
		s.box(Vector3(p.size.x, fl, p.size.y), Vector3(p.get_center().x, h + fl * 0.5, p.get_center().y), FacilityShapes.CONCRETE)
	_rail(s, Vector3(hx0, y2, hz + 0.05), Vector3(hx1, y2, hz + 0.05))
	_rail(s, Vector3(hx0 - 0.05, y2, -d * 0.5 + T), Vector3(hx0 - 0.05, y2, hz))
	# 지하 계단 둘레: 들어가는 쪽(+X)만 연다
	var o := Underground.to_rect(STAIR_HOLE)
	_rail(s, Vector3(o.position.x - 0.2, 0, o.end.y + 0.12), Vector3(o.end.x, 0, o.end.y + 0.12))
	_rail(s, Vector3(o.position.x - 0.2, 0, -d * 0.5 + T), Vector3(o.position.x - 0.2, 0, o.end.y + 0.12))
	s.deco(Vector3(2.2, 0.5, 0.06), Vector3(o.end.x - 1.2, 2.75, o.end.y + 0.1), Color(0.6, 0.45, 0.12))
	s.deco(Vector3(1.2, 0.08, 0.07), Vector3(o.end.x - 1.0, 2.83, o.end.y + 0.1), WHITE)
	s.deco(Vector3(0.8, 0.06, 0.07), Vector3(o.end.x - 1.2, 2.68, o.end.y + 0.1), WHITE)
	for x: float in [o.end.x - 2.2, o.end.x - 0.2]:
		s.deco(Vector3(0.05, 0.6, 0.05), Vector3(x, 3.3, o.end.y + 0.1), FacilityShapes.DARK)


## 난간: 기둥과 가로대, 길찾기를 막는 보이지 않는 상자.
static func _rail(s: FacilityShapes, a: Vector3, b: Vector3) -> void:
	var along_x := absf(b.x - a.x) > absf(b.z - a.z)
	var n := a.distance_to(b)
	var mid := (a + b) * 0.5
	for y: float in [0.5, 1.02]:
		s.deco(Vector3(n, 0.06, 0.06) if along_x else Vector3(0.06, 0.06, n), mid + Vector3.UP * y, GREY.lightened(0.2))
	for i in int(n / 1.1) + 1:
		s.deco(Vector3(0.05, 1.0, 0.05), a.lerp(b, i / maxf(int(n / 1.1), 1)) + Vector3.UP * 0.5, GREY)
	s.boxes.append({"size": Vector3(n, 1.05, 0.1) if along_x else Vector3(0.1, 1.05, n), "xform": Transform3D(Basis(), mid + Vector3.UP * 0.52), "mat": FacilityShapes.DETAIL, "color": GREY, "collide": true, "nav": true, "hidden": true})


## 1층: 로비와 접수대, 오른쪽 보안실(출입 카드), 왼쪽 시료 접수실.
static func _main_ground(s: FacilityShapes, xr: float, zf: float, h: float) -> void:
	var wall := FacilityShapes.LAB_WALL
	var xi := xr - T
	var zi := zf - T
	# 보안실 x 5.2~xi, z 0.6~zi
	s.wall(Vector3(5.2, 0, (0.6 + zi) * 0.5), false, zi - 0.6, h, [[-1.9, -0.3, 0.0, 2.3], [0.7, 2.3, 1.0, 2.2]], wall, 0.16)
	s.wall(Vector3((5.12 + xi) * 0.5, 0, 0.6), true, xi - 5.12, h, [], wall, 0.16)
	s.door_trim(Vector3(5.2, 0, (0.6 + zi) * 0.5 - 1.1), Vector3.RIGHT, 1.6, 2.3, TEAL)
	s.box(Vector3(0.75, 0.06, 2.8), Vector3(7.0, 0.8, zi - 1.7), FacilityShapes.DETAIL, true, WHITE)
	s.box(Vector3(0.6, 0.78, 0.4), Vector3(7.0, 0.39, zi - 2.8), FacilityShapes.DETAIL, true, GREY)
	s.box(Vector3(0.6, 0.78, 0.4), Vector3(7.0, 0.39, zi - 0.6), FacilityShapes.DETAIL, true, GREY)
	for i in 3:
		LabRooms._monitor(s, Vector3(7.05, 0.83, zi - 2.6 + i * 0.9), Basis(Vector3.UP, PI * 0.5))
	LabRooms._chair(s, Vector3(8.1, 0, zi - 1.6))
	s.loot("security_desk", xi - 0.4, zi - 1.6, -90.0)
	s.loot("security_locker", xi - 0.3, 2.2, -90.0)
	s.loot("security_locker", xi - 0.3, 3.2, -90.0, 0.8)
	s.loot("file_cabinet", 9.0, 0.95, 0.0, 0.8)
	LabRooms._stain(s, Vector3(9.4, 0.03, 3.0), 1.4)
	# 시료 접수실 x -xi~-5.6, z -0.4~zi
	s.wall(Vector3(-5.6, 0, (zi - 0.4) * 0.5), false, zi + 0.4, h, [[-2.6, -0.9, 0.0, 2.3], [0.6, 2.6, 1.0, 2.2]], wall, 0.16)
	s.wall(Vector3((-5.52 - xi) * 0.5, 0, -0.4), true, xi - 5.52, h, [[1.2, 2.8, 0.0, 2.3]], wall, 0.16)
	LabRooms._bench(s, Vector3(-9.4, 0, 3.0), 3.6, 90.0, true)
	LabRooms._chair(s, Vector3(-8.3, 0, 3.4), true)
	s.loot("lab_cabinet", -xi + 0.27, 5.6, 90.0)
	s.loot("lab_cabinet", -xi + 0.27, 0.6, 90.0, 0.7)
	s.loot("medcabinet", -6.6, zi - 0.17, 180.0, 0.8)
	# 뒤쪽 왼편 창고 자리: 서류와 상자
	s.loot("lab_crate", -xi + 0.6, -3.6, 90.0, 0.9)
	s.loot("file_cabinet", -xi + 0.3, -5.6, 90.0, 0.8)
	# 로비: 접수대와 의자, 흩어진 서류
	s.box(Vector3(3.4, 1.05, 0.7), Vector3(0.6, 0.52, 0.4), FacilityShapes.DETAIL, true, TEAL)
	s.deco(Vector3(3.6, 0.06, 0.85), Vector3(0.6, 1.08, 0.4), WHITE)
	LabRooms._monitor(s, Vector3(1.4, 1.11, 0.35), Basis(Vector3.UP, PI))
	for i in 3:
		s.box(Vector3(0.62, 0.44, 0.62), Vector3(-4.6, 0.22, 2.2 + i * 0.75), FacilityShapes.DETAIL, true, GREY.lightened(0.1))
	LabRooms._stain(s, Vector3(2.4, 0.03, -2.6), 1.5)
	LabRooms._papers(s, Rect2(-5.0, -2.8, 9.5, 9.0), 0.03, 14)


## 2층: 사무실과 회의실.
static func _main_upper(s: FacilityShapes, xr: float, zf: float, y: float) -> void:
	var xi := xr - T
	var zi := zf - T
	s.wall(Vector3(-3.4, y, 0), false, zi * 2.0, 3.6, [[-1.0, 0.8, 0.0, 2.3]], FacilityShapes.LAB_WALL, 0.16)
	s.box(Vector3(1.5, 0.08, 5.2), Vector3(-8.4, y + 0.78, 0.6), FacilityShapes.DETAIL, true, FacilityShapes.WOOD)
	for z: float in [-1.6, 2.8]:
		s.box(Vector3(0.9, 0.74, 0.2), Vector3(-8.4, y + 0.37, z), FacilityShapes.DETAIL, true, GREY)
	for i in 5:
		LabRooms._chair(s, Vector3(-8.4 + (1.25 if i % 2 == 0 else -1.25), y, -1.4 + i * 1.0), i == 3)
	s.deco(Vector3(0.05, 1.5, 3.0), Vector3(-xi + 0.05, y + 1.8, -5.0), WHITE.lightened(0.1))
	for e: Vector2 in [Vector2(0.4, 1.0), Vector2(0.4, 4.4), Vector2(5.0, 1.0), Vector2(5.0, 4.4), Vector2(9.6, 3.4)]:
		s._desk(Vector3(e.x, y, e.y), 0.0)
		LabRooms._monitor(s, Vector3(e.x + 0.3, y + 0.8, e.y - 0.1), Basis(Vector3.UP, s.rng.randf_range(-0.3, 0.3)))
	s.loot("file_cabinet", -2.95, zi - 1.2, 90.0, 0.9, y)
	s.loot("file_cabinet", xi - 0.3, -1.2, -90.0, 0.8, y)
	s.loot("lab_cabinet", -1.6, -zi + 0.27, 0.0, 0.8, y)
	s.loot("wardrobe", 2.4, -zi + 0.3, 0.0, 0.8, y)
	s.loot("command_safe", xi - 0.5, zi - 0.45, 180.0, 0.7, y)
	s.loot("lab_crate", -xi + 0.7, zi - 0.7, 140.0, 0.7, y)
	LabRooms._papers(s, Rect2(-3.0, -2.5, 14.0, 9.0), y, 16)


# ---------------------------------------------------------------- 나머지 건물

## 온실: 뼈대만 남은 유리집, 웃자란 풀이 덮은 화단.
static func _greenhouse(s: FacilityShapes) -> void:
	var w := 11.6
	var d := 6.6
	var side := 2.3
	var ridge := 3.7
	s.slab_floor(w, d)
	var frame := WHITE.darkened(0.08)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(w, 0.75, 0.14), Vector3(0, 0.3, e * d * 0.5), FacilityShapes.CONCRETE)
	s.box(Vector3(0.14, 0.75, d), Vector3(-w * 0.5, 0.3, 0), FacilityShapes.CONCRETE)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.14, 0.75, d * 0.5 - 1.1), Vector3(w * 0.5, 0.3, e * (d * 0.25 + 0.55)), FacilityShapes.CONCRETE)
	var n := 6
	var a := atan2(ridge - side, d * 0.5)
	var ln := Vector2(d * 0.5, ridge - side).length()
	for i in n + 1:
		var x := -w * 0.5 + w * i / n
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(0.09, side, 0.09), Vector3(x, side * 0.5, e * d * 0.5), frame)
			s.deco(Vector3(0.09, 0.09, ln), Vector3(x, (side + ridge) * 0.5, e * d * 0.25), frame, Basis(Vector3.RIGHT, a * e))
	s.deco(Vector3(w, 0.1, 0.1), Vector3(0, ridge, 0), frame)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w, 0.09, 0.09), Vector3(0, side, e * d * 0.5), frame)
		for i in n:
			var x := -w * 0.5 + w * (i + 0.5) / n
			if s.rng.randf() < 0.62:
				s.deco(Vector3(w / n - 0.1, side - 0.8, 0.02), Vector3(x, (side + 0.7) * 0.5, e * d * 0.5), Color(0.5, 0.62, 0.6).darkened(s.rng.randf_range(0.0, 0.2)))
			if s.rng.randf() < 0.45:
				s.deco(Vector3(w / n - 0.1, 0.02, ln - 0.1), Vector3(x, (side + ridge) * 0.5 + 0.02, e * d * 0.25), Color(0.52, 0.63, 0.62).darkened(s.rng.randf_range(0.0, 0.25)), Basis(Vector3.RIGHT, a * e))
	for z: float in [-2.3, 0.0, 2.3]:  # 화단
		if absf(z) < 0.1:
			continue
		s.box(Vector3(9.4, 0.6, 1.1), Vector3(-0.6, 0.3, z), FacilityShapes.DETAIL, true, FacilityShapes.WOOD.darkened(0.15))
		s.deco(Vector3(9.2, 0.04, 0.95), Vector3(-0.6, 0.61, z), Color(0.16, 0.12, 0.08))
		for i in 26:
			var at := Vector3(-5.0 + i * 0.35, 0.62, z + s.rng.randf_range(-0.35, 0.35))
			var tall := s.rng.randf_range(0.25, 1.1)
			var lean := Basis(Vector3.UP, s.rng.randf() * TAU) * Basis(Vector3.RIGHT, s.rng.randf_range(-0.35, 0.35))
			PlantShapes.lathe(s, Transform3D(lean, at), [Vector2(0.02, 0.0), Vector2(0.17, tall * 0.35), Vector2(0.0, tall)], 5, Color(0.2, 0.31, 0.12).lightened(s.rng.randf_range(0.0, 0.12)))
	s.loot("lab_cabinet", -w * 0.5 + 0.45, 0.0, 90.0, 0.9)
	s.loot("toolbox", 4.9, 2.2, -90.0, 0.7)


## 동물 우리: 지붕 밑에 창살 우리가 두 줄, 몇 개는 뜯겨 있다.
static func _kennel(s: FacilityShapes) -> void:
	var w := 12.0
	var d := 8.0
	var h := 2.9
	s.slab_floor(w, d)
	s.wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [], FacilityShapes.CONCRETE)
	for x: float in [-w * 0.5 + 0.15, -2.0, 2.0, w * 0.5 - 0.15]:
		s.box(Vector3(0.22, h, 0.22), Vector3(x, h * 0.5 - 0.1, d * 0.5 - 0.15), FacilityShapes.FRAME)
	s.box(Vector3(w + 0.8, 0.14, d + 0.8), Vector3(0, h + 0.07, 0), FacilityShapes.METAL)
	for i in 5:
		var x := -w * 0.5 + (i + 0.5) * w / 5.0
		s.box(Vector3(0.08, 1.9, 2.4), Vector3(x - w * 0.1, 0.95, -d * 0.5 + 1.4), FacilityShapes.DETAIL, true, GREY)
		var torn := i in [1, 3]
		if not torn:  # 창살 문
			s.boxes.append({"size": Vector3(w * 0.2, 1.9, 0.08), "xform": Transform3D(Basis(), Vector3(x, 0.95, -d * 0.5 + 2.6)), "mat": FacilityShapes.DETAIL, "color": GREY, "collide": true, "nav": true, "hidden": true})
		for k in 9:
			var bx := x - w * 0.09 + k * w * 0.0225
			var bent := s.rng.randf_range(-0.5, 0.5) if torn and k > 2 and k < 7 else 0.0
			s.deco(Vector3(0.03, 1.9, 0.03), Vector3(bx, 0.95, -d * 0.5 + 2.6 + absf(bent) * 0.5), FacilityShapes.FRAMECOL, Basis(Vector3.RIGHT, bent))
		s.deco(Vector3(w * 0.2, 0.06, 0.06), Vector3(x, 1.9, -d * 0.5 + 2.6), FacilityShapes.FRAMECOL)
		LabRooms._stain(s, Vector3(x, 0.03, -d * 0.5 + (3.2 if torn else 1.4)), 0.9)
	s.box(Vector3(2.4, 0.9, 0.8), Vector3(3.8, 0.45, 1.8), FacilityShapes.DETAIL, true, WHITE)
	s.loot("lab_cabinet", -5.2, 1.6, 90.0, 0.9)
	s.loot("crate", -3.6, 2.6, 12.0, 0.8)
	s.loot("specimen_freezer", 1.2, 2.2, 180.0, 0.6)


## 큰 접시 안테나(멀리서도 보임).
static func _dish(s: FacilityShapes) -> void:
	s.box(Vector3(5.0, 0.8, 5.0), Vector3(0, 0.2, 0), FacilityShapes.CONCRETE)
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 0.6, 0)), 1.5, 5.2, 16, WHITE.darkened(0.1))
	PlantShapes.solid(s, Vector3(2.6, 5.8, 2.6), Vector3(0, 2.9, 0))
	s.deco(Vector3(3.2, 1.8, 2.0), Vector3(0, 6.6, 0), GREY)
	var tilt := Transform3D(Basis(Vector3.RIGHT, 0.72), Vector3(0, 7.8, 0.4))
	var bowl: Array = []
	for i in 7:
		var r := 6.4 * i / 6.0
		bowl.append(Vector2(r, 0.6 + r * r * 0.052))
	PlantShapes.lathe(s, tilt, bowl, 28, WHITE.darkened(0.12))
	PlantShapes.lathe(s, tilt.translated_local(Vector3.UP * 0.06), bowl, 28, WHITE, FacilityShapes.DETAIL, true)
	for i in 3:
		var a := TAU * i / 3.0
		s._beam(tilt * Vector3(sin(a) * 4.6, 1.7, cos(a) * 4.6), tilt * Vector3(0, 5.4, 0), 0.1, GREY)
	PlantShapes.drum(s, tilt * Transform3D(Basis(), Vector3(0, 5.0, 0)), 0.45, 0.9, 10, GREY)
	s.nodes.append({"kind": "beacon", "pos": tilt * Vector3(0, 6.1, 0)})


## 지하 환기탑: 날개 달린 콘크리트 기둥.
static func _vent_stack(s: FacilityShapes) -> void:
	s.box(Vector3(2.6, 3.4, 2.6), Vector3(0, 1.4, 0), FacilityShapes.CONCRETE)
	s.box(Vector3(3.0, 0.25, 3.0), Vector3(0, 4.3, 0), FacilityShapes.CONCRETE)
	for k in 4:
		var b := Basis(Vector3.UP, PI * 0.5 * k)
		for i in 5:
			s.deco(Vector3(2.4, 0.05, 0.3), b * Vector3(0, 3.25 + i * 0.2, 1.15), GREY, b * Basis(Vector3.RIGHT, 0.6))
		s.deco(Vector3(0.2, 1.1, 0.2), b * Vector3(1.2, 3.65, 1.2), WHITE)
		s.deco(Vector3(0.9, 0.5, 0.03), b * Vector3(0, 1.6, 1.315), FacilityShapes.YELLOW, b)
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 3.1, 0)), 0.9, 1.1, 12, FacilityShapes.DARK)


## 자재동: 선반과 운송 상자.
static func _store(s: FacilityShapes) -> void:
	var w := 10.0
	var d := 7.0
	var h := 3.4
	s.slab_floor(w - 0.3, d - 0.3)
	s.wall(Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, [[-2.0, 2.0, 0.0, 2.9]], FacilityShapes.CONCRETE)
	s.wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [[-3.0, -1.4, 2.0, 2.8], [1.4, 3.0, 2.0, 2.8]], FacilityShapes.CONCRETE)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - T * 0.5), 0, 0), false, d - 2.0 * T, h, [], FacilityShapes.CONCRETE)
	s.door_trim(Vector3(0, 0, d * 0.5 - T * 0.5), Vector3.BACK, 4.0, 2.9, TEAL)
	s.box(Vector3(w + 0.6, 0.2, d + 0.6), Vector3(0, h + 0.1, 0), FacilityShapes.CONCRETE)
	s.deco(Vector3(w + 0.64, 0.24, 0.06), Vector3(0, h + 0.1, d * 0.5 + 0.31), TEAL)
	s.loot("shelf", -w * 0.5 + T + 0.27, -1.4, 90.0)
	s.loot("shelf", -w * 0.5 + T + 0.27, 0.6, 90.0, 0.8)
	s.loot("lab_crate", 3.6, -2.4, -20.0)
	s.loot("lab_crate", 3.8, -0.8, -80.0, 0.8)
	s.loot("parts_crate", 0.4, -2.5, 6.0, 0.9)
	s.loot("lab_cabinet", -1.8, -d * 0.5 + T + 0.27, 0.0, 0.8)
