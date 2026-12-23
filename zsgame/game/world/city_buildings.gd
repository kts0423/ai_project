## 대도시 건물 종류(순수 계산, FacilityShapes가 부름): 아파트·사무실 빌딩·병원·경찰서·백화점·은행·주차 건물·슈퍼마켓·공사장과 들어갈 수 없는 고층 건물.
## 뼈대(외벽·층·계단)는 CityShapes가 만들고, 여기서는 크기·창 모양·칸막이·가구·상자를 정한다. +Z = 앞면.
## 방에 들어가는 하나뿐인 문은 2m 이상(FacilityShapes와 같은 규칙).
class_name CityBuildings
extends RefCounted

const H := CityShapes.FLOOR - CityShapes.SLAB  ## 층 안쪽 높이
const T := CityShapes.T
const IN := CityShapes.WALL_IN
const WALLS := [Color(0.92, 0.86, 0.8), Color(0.8, 0.8, 0.78), Color(0.95, 0.88, 0.72), Color(0.72, 0.76, 0.78), Color(0.86, 0.72, 0.64)]
const CLOTHS := [Color(0.42, 0.24, 0.2), Color(0.24, 0.32, 0.42), Color(0.46, 0.42, 0.3), Color(0.3, 0.38, 0.28)]
const WHITE := FacilityShapes.WHITE
const DARK := FacilityShapes.DARK
const WOOD := FacilityShapes.WOOD
const STEEL := Color(0.42, 0.44, 0.45)
const DOOR := 2.2


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"apartment": _apartment(s)
		"office": _office(s)
		"hospital": _hospital(s)
		"police": _police(s)
		"mall": _mall(s)
		"bank": _bank(s)
		"garage": _garage(s)
		"market_hall": _market_hall(s)
		"tower_a": _tower(s, 18.0, 18.0, 18, CityShapes.CONCRETE, CityShapes.RIBBON, Color(0.86, 0.88, 0.9))
		"tower_b": _tower(s, 15.0, 15.0, 12, CityShapes.TAN_BRICK, CityShapes.SLIM, Color(0.95, 0.9, 0.84))
		"tower_c": _tower(s, 24.0, 12.0, 9, CityShapes.PLASTER, CityShapes.APARTMENT, Color(0.9, 0.86, 0.78))
		"construction": _construction(s)
		"tower_crane": _tower_crane(s)
		"fountain": _fountain(s)
		"bus_stop": _bus_stop(s)
		_: return false
	return true


# ---------------------------------------------------------------- 가구

## 부딪히는 색 상자.
static func _block(s: FacilityShapes, size: Vector3, at: Vector3, c: Color, yaw := 0.0) -> void:
	s.box(size, at, FacilityShapes.DETAIL, true, c, Basis(Vector3.UP, yaw))


static func _bed(s: FacilityShapes, at: Vector3, yaw: float, c: Color, wide := 1.3) -> void:
	var b := Basis(Vector3.UP, yaw)
	_block(s, Vector3(wide, 0.34, 2.0), at + Vector3.UP * 0.2, WOOD.darkened(0.2), yaw)
	s.deco(Vector3(wide - 0.06, 0.16, 1.92), at + Vector3.UP * 0.45, FacilityShapes.MATTRESS, b)
	s.deco(Vector3(wide, 0.07, 1.3), at + b * Vector3(0.03, 0.54, 0.3), c, b)
	s.deco(Vector3(wide * 0.6, 0.1, 0.36), at + b * Vector3(0, 0.56, -0.7), WHITE.darkened(0.12), b)
	s.deco(Vector3(wide + 0.06, 0.95, 0.07), at + b * Vector3(0, 0.47, -1.02), WOOD.darkened(0.3), b)


static func _table(s: FacilityShapes, at: Vector3, size: Vector2, c := WOOD) -> void:
	s.box(Vector3(size.x, 0.05, size.y), at + Vector3.UP * 0.74, FacilityShapes.DETAIL, true, c)
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			s.deco(Vector3(0.06, 0.72, 0.06), at + Vector3(x * (size.x * 0.5 - 0.08), 0.36, z * (size.y * 0.5 - 0.08)), c.darkened(0.25))


static func _chair(s: FacilityShapes, at: Vector3, c: Color) -> void:
	var b := Basis(Vector3.UP, s.rng.randf() * TAU)
	if s.rng.randf() < 0.35:  # 넘어짐
		b = b * Basis(Vector3.RIGHT, PI * 0.5)
		at.y += 0.2
	s.deco(Vector3(0.42, 0.05, 0.42), at + b * Vector3(0, 0.45, 0), c, b)
	s.deco(Vector3(0.42, 0.5, 0.05), at + b * Vector3(0, 0.72, -0.2), c, b)
	for x: float in [-0.18, 0.18]:
		s.deco(Vector3(0.04, 0.45, 0.4), at + b * Vector3(x, 0.22, 0), c.darkened(0.4), b)


static func _sofa(s: FacilityShapes, at: Vector3, yaw: float, c: Color) -> void:
	var b := Basis(Vector3.UP, yaw)
	_block(s, Vector3(1.9, 0.42, 0.85), at + Vector3.UP * 0.21, c, yaw)
	s.deco(Vector3(1.9, 0.5, 0.22), at + b * Vector3(0, 0.62, -0.32), c.darkened(0.08), b)
	for x: float in [-0.86, 0.86]:
		s.deco(Vector3(0.2, 0.62, 0.85), at + b * Vector3(x, 0.31, 0), c.darkened(0.15), b)


## 바닥에 흩어진 종이·부스러기와 얼룩(보이기만).
static func _litter(s: FacilityShapes, r: Rect2, y: float, n: int) -> void:
	y = maxf(y, 0.066)  # 1층 바닥판 위
	for i in n:
		var p := Vector3(s.rng.randf_range(r.position.x, r.end.x), y + 0.008 + i * 0.0008, s.rng.randf_range(r.position.y, r.end.y))
		var b := Basis(Vector3.UP, s.rng.randf() * TAU)
		match s.rng.randi() % 4:
			0: _stain(s, p, s.rng.randf_range(0.25, 0.7))
			1: s.deco(Vector3(0.5, 0.12, 0.36), p + Vector3.UP * 0.05, Color(0.45, 0.36, 0.25), b)
			_: s.deco(Vector3(0.21, 0.006, 0.3), p, WHITE.darkened(s.rng.randf() * 0.25), b)


## 마른 핏자국(가장자리가 고르지 않은 납작한 얼룩).
static func _stain(s: FacilityShapes, at: Vector3, r: float) -> void:
	var t := PackedVector3Array()
	var pts: Array = []
	for i in 11:
		var a := TAU * i / 11.0
		pts.append(at + Vector3(sin(a), 0, cos(a) * 0.75) * r * s.rng.randf_range(0.6, 1.15))
	for i in 11:
		BuildingGen._add_tri(t, at, pts[i], pts[(i + 1) % 11], at + Vector3.DOWN)
	s.tris.append([FacilityShapes.DETAIL, t, Color(0.2, 0.09, 0.07)])


static func _sign(s: FacilityShapes, text: String, at: Vector3, width: float, back: Color, size := 1.0) -> void:
	s.deco(Vector3(width, size * 1.35, 0.14), at, back)
	s.deco(Vector3(width + 0.12, 0.08, 0.2), at + Vector3.UP * size * 0.7, back.darkened(0.4))
	s.nodes.append({"kind": "metro_sign", "pos": at + Vector3(0, 0, 0.09), "yaw": 0.0, "text": text, "size": size, "fit": width * 0.92})


static func _lamp(s: FacilityShapes, x: float, y: float, z: float, reach := 9.0) -> void:
	s.nodes.append({"kind": "lamp", "pos": Vector3(x, y, z), "mode": "main", "range": reach, "color": "#ffeccf"})


## 현관 덮개.
static func _canopy(s: FacilityShapes, x: float, z: float, width: float, c: Color) -> void:
	s.box(Vector3(width, 0.18, 2.0), Vector3(x, 2.9, z + 1.0), FacilityShapes.DETAIL, true, c)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.14, 2.9, 0.14), Vector3(x + e * (width * 0.5 - 0.15), 1.4, z + 1.8), FacilityShapes.FRAME)


# ---------------------------------------------------------------- 사는 곳

## 아파트: 다섯 층 모두와 옥상까지 들어간다. 층마다 가운데 계단, 양쪽에 두 칸짜리 집.
static func _apartment(s: FacilityShapes) -> void:
	var w := 24.0
	var d := 12.0
	var c := CityShapes.make(s, w, d, {"floors": 5, "open": 5, "core": 0.0, "roof_access": true, "style": CityShapes.APARTMENT,
		"wall": [CityShapes.BRICK, CityShapes.TAN_BRICK, CityShapes.PLASTER][s.rng.randi() % 3], "tint": WALLS[s.rng.randi() % WALLS.size()]})
	c.walls({0: [[12.0, DOOR, 2.4]]}, [[1, 9.0, 15.0]])
	c.slabs(["concrete_floor", "floor_planks"])
	c.stairs()
	c.roof(3)
	c.band(CityShapes.FLOOR, 0.3)
	c.band(c.height() - 0.2, 0.4, 0.22)
	_canopy(s, 0.0, d * 0.5, 3.4, c.tint.darkened(0.45))
	for k in 5:
		var y := k * CityShapes.FLOOR
		for e: float in [-1.0, 1.0]:
			s.wall(Vector3(e * 2.45, y, 0), false, d - 2.0 * T, H, [[0.2, 2.2, 0.0, 2.25]], IN, 0.15)
			var x0 := e * 2.55
			var x1 := e * (w * 0.5 - T)
			var mid := (x0 + x1) * 0.5
			s.wall(Vector3(mid, y, -1.0), true, absf(x1 - x0), H, [[-e * 3.6 - 1.0, -e * 3.6 + 1.0, 0.0, 2.25]], IN, 0.12)
			_home(s, y, e, c)
		_litter(s, Rect2(-2.2, -1.0, 4.4, 6.0), y, 3)
		if k > 0:  # 앞면 발코니
			for x: float in [-7.5, 7.5]:
				var at := Vector3(x, y, d * 0.5 + 0.55)
				c.both(Vector3(5.6, 0.16, 1.1), at + Vector3.UP * -0.1, CityShapes.TRIM.darkened(0.1))
				for h: float in [0.5, 1.0]:
					s.deco(Vector3(5.6, 0.05, 0.05), at + Vector3(0, h, 0.5), CityShapes.FRAME)
				for i in 8:
					s.deco(Vector3(0.04, 1.0, 0.04), at + Vector3(-2.75 + i * 0.786, 0.5, 0.5), CityShapes.FRAME)
	c.done()


## 집 하나(e = 왼쪽 -1 / 오른쪽 1): 앞은 부엌 겸 거실, 뒤는 침실.
static func _home(s: FacilityShapes, y: float, e: float, c: CityShapes) -> void:
	var out := e * (c.w * 0.5 - T)
	var cloth: Color = CLOTHS[s.rng.randi() % CLOTHS.size()]
	if s.rng.randf() < 0.2:  # 문을 막아 둔 빈집: 가구가 없고 부스러기만
		_litter(s, Rect2(minf(out, e * 3.0), -5.0, absf(out) - 3.0, 10.0), y, 7)
		s.loot("crate", out - e * 1.2, -4.4, 0.0, 0.5, y)
		return
	# 부엌: 바깥벽을 따라 조리대
	_block(s, Vector3(0.62, 0.9, 2.2), Vector3(out - e * 0.33, y + 0.45, 1.4), WHITE.darkened(0.25))
	s.deco(Vector3(0.68, 0.05, 2.26), Vector3(out - e * 0.33, y + 0.92, 1.4), DARK.lightened(0.15))
	s.loot("fridge", out - e * 0.36, 3.1, -90.0 * e, 0.6, y)
	s.loot("cabinet", out - e * 2.4, -0.62, 0.0, 0.5, y)
	_table(s, Vector3(e * 7.4, y, 3.0), Vector2(1.5, 0.9))
	for i in 2:
		_chair(s, Vector3(e * (6.5 + i * 1.8), y, 3.6 + s.rng.randf_range(-0.4, 0.3)), WOOD)
	_sofa(s, Vector3(e * 4.6, y, 5.2), PI, cloth)
	# 침실
	_bed(s, Vector3(out - e * 1.2, y, -4.6), 0.0, cloth)
	s.loot("wardrobe", e * 3.4, -5.3, 0.0, 0.55, y)
	s.loot("medcabinet", e * 6.2, -5.5, 0.0, 0.3, y)
	s.deco(Vector3(2.2, 0.012, 1.5), Vector3(e * 6.6, y + 0.01, -3.0), cloth.darkened(0.3))
	_litter(s, Rect2(minf(out, e * 3.0), -4.6, absf(out) - 3.0, 9.6), y, 4)


# ---------------------------------------------------------------- 일하는 곳

## 사무실 빌딩: 열네 층 가운데 네 층에 들어간다.
static func _office(s: FacilityShapes) -> void:
	var w := 24.0
	var d := 18.0
	var c := CityShapes.make(s, w, d, {"floors": 14, "open": 4, "core": 0.0, "style": CityShapes.RIBBON, "ground_style": CityShapes.CURTAIN, "wall": CityShapes.CONCRETE, "tint": Color(0.84, 0.86, 0.88)})
	c.walls({0: [[12.0, 3.0, 2.6]]}, [[1, 9.0, 15.0]])
	c.slabs(["store_tiles", "metro_floor"])
	c.stairs()
	c.roof(4)
	for k: int in [1, 4]:
		c.band(k * CityShapes.FLOOR, 0.4, 0.2)
	_canopy(s, 0.0, d * 0.5, 5.0, DARK)
	# 로비
	_block(s, Vector3(4.2, 1.1, 0.8), Vector3(-6.6, 0.55, 1.0), WOOD.darkened(0.15))
	s.deco(Vector3(4.4, 0.06, 1.0), Vector3(-6.6, 1.12, 1.0), DARK)
	s.loot("security_desk", -6.6, -1.0, 0.0, 0.8)
	for x: float in [5.0, 8.6]:
		_sofa(s, Vector3(x, 0, 5.4), PI, CLOTHS[1])
	_block(s, Vector3(1.1, 0.4, 0.7), Vector3(6.8, 0.2, 3.6), DARK.lightened(0.1))
	s.loot("medcabinet", 11.2, -2.0, -90.0, 0.5)
	s.loot("file_cabinet", 8.0, -8.3, 0.0, 0.6)
	s.loot("electric_cabinet", -10.8, -8.3, 0.0, 0.7)
	_litter(s, Rect2(-10, -2, 20, 9), 0.05, 10)
	_lamp(s, 0.0, 2.85, 3.5)
	for k in range(1, 4):
		var y := k * CityShapes.FLOOR
		for e: float in [-1.0, 1.0]:
			for i in 2:
				for j in 2:
					if s.rng.randf() < 0.85:
						s._desk(Vector3(e * (5.0 + i * 3.4), y, 1.6 + j * 3.4), 0.0 if s.rng.randf() < 0.8 else 0.4)
				if s.rng.randf() < 0.7:  # 칸막이
					_block(s, Vector3(0.08, 1.35, 5.6), Vector3(e * (6.7 + i * 3.4), y + 0.67, 3.3), Color(0.4, 0.44, 0.46))
			s.loot("file_cabinet", e * 11.2, -1.0, -90.0 * e, 0.55, y)
			s.loot(["file_cabinet", "army_locker", "electric_cabinet", "medcabinet"][s.rng.randi() % 4] if k < 3 else "file_cabinet", e * 6.0, -8.3, 0.0, 0.45, y)
		# 회의실(오른쪽 뒤)
		s.wall(Vector3(7.0, y, -2.4), true, 9.2, H, [[-3.6, -1.6, 0.0, 2.3], [-0.6, 3.8, 0.9, 2.3]], IN, 0.12)
		_table(s, Vector3(8.0, y, -5.4), Vector2(3.6, 1.4), WOOD.darkened(0.2))
		for i in 4:
			_chair(s, Vector3(6.6 + i, y, -4.2 + s.rng.randf_range(-0.2, 0.3)), DARK.lightened(0.1))
		_litter(s, Rect2(-11, -8, 22, 16), y, 9)
	c.done()


## 병원: 다섯 층 가운데 세 층. 가운데 복도 양쪽으로 병실과 진료실.
static func _hospital(s: FacilityShapes) -> void:
	var w := 30.0
	var d := 18.0
	var c := CityShapes.make(s, w, d, {"floors": 5, "open": 3, "core": 0.0, "style": CityShapes.APARTMENT, "ground_style": CityShapes.RIBBON, "wall": CityShapes.PLASTER, "tint": Color(1.08, 1.1, 1.08)})
	c.walls({0: [[15.0, 3.4, 2.6]], 2: [[8.0, DOOR, 2.4]]}, [[1, 12.0, 18.0]])
	c.slabs(["store_tiles", FacilityShapes.LAB_FLOOR])
	c.stairs()
	c.roof(4)
	c.band(CityShapes.FLOOR, 0.5, 0.18, Color(0.55, 0.16, 0.14))
	_canopy(s, 0.0, d * 0.5, 7.0, WHITE.darkened(0.1))
	_sign(s, "병원", Vector3(0, 4.9, d * 0.5 + 0.16), 6.4, Color(0.5, 0.13, 0.11), 1.2)
	var red := Color(0.6, 0.13, 0.1)
	for b: Vector3 in [Vector3(2.6, 0.8, 0.12), Vector3(0.8, 2.6, 0.12)]:  # 옥상 아래 붉은 십자
		c.both(b, Vector3(-11.0, 14.4, d * 0.5 + 0.1), red)
	for k in 3:
		var y := k * CityShapes.FLOOR
		for e: float in [-1.0, 1.0]:
			# 복도 뒤쪽 방 둘
			s.wall(Vector3(e * 8.6, y, -1.5), true, 12.2, H, [[-4.4, -2.2, 0.0, 2.3], [2.2, 4.4, 0.0, 2.3]], IN, 0.12)
			s.wall(Vector3(e * 8.6, y, -5.1), false, 7.2, H, [], IN, 0.12)
			for i in 2:
				_ward(s, Vector3(e * (5.4 + i * 6.2), y, -5.2), k)
			if k > 0:  # 앞쪽 방 둘
				s.wall(Vector3(e * 8.6, y, 1.9), true, 12.2, H, [[-4.4, -2.2, 0.0, 2.3], [2.2, 4.4, 0.0, 2.3]], IN, 0.12)
				s.wall(Vector3(e * 8.6, y, 5.3), false, 6.8, H, [], IN, 0.12)
				for i in 2:
					_ward(s, Vector3(e * (5.4 + i * 6.2), y, 5.4), k)
		_litter(s, Rect2(-14, -1.2, 28, 2.8), y, 8)
		_lamp(s, -7.0, y + 2.85, 0.2)
		_lamp(s, 7.0, y + 2.85, 0.2)
	# 접수처와 대기실
	_block(s, Vector3(5.0, 1.05, 0.7), Vector3(-6.0, 0.52, 3.2), WHITE.darkened(0.15))
	s.deco(Vector3(5.2, 0.05, 0.9), Vector3(-6.0, 1.07, 3.2), Color(0.3, 0.42, 0.44))
	s.loot("file_cabinet", -10.5, 2.4, 0.0, 0.6)
	s.loot("medcabinet", -14.4, 4.6, 90.0, 0.9)
	for i in 3:
		for j in 2:
			_block(s, Vector3(2.2, 0.42, 0.5), Vector3(5.4 + i * 3.0, 0.23, 3.8 + j * 2.0), Color(0.22, 0.34, 0.4))
	c.done()


## 병실·진료실 한 칸(at = 방 가운데 바닥).
static func _ward(s: FacilityShapes, at: Vector3, k: int) -> void:
	var back := -1.0 if at.z < 0.0 else 1.0
	if s.rng.randf() < 0.7:
		for x: float in [-1.7, 1.7]:
			_bed(s, at + Vector3(x, 0, back * 2.0), 0.0 if back < 0.0 else PI, Color(0.5, 0.58, 0.58), 0.95)
			s.deco(Vector3(0.03, 1.8, 0.03), at + Vector3(x + 0.75, 0.9, back * 2.6), STEEL)  # 링거대
			s.deco(Vector3(0.14, 0.24, 0.05), at + Vector3(x + 0.75, 1.75, back * 2.6), Color(0.7, 0.75, 0.7))
		s.loot("medcabinet", at.x, at.z + back * 3.0, 0.0 if back < 0.0 else 180.0, 0.45, at.y)
	else:
		_block(s, Vector3(2.0, 0.85, 0.8), at + Vector3(0, 0.42, back * 0.9), STEEL.lightened(0.2))
		s.deco(Vector3(0.7, 0.05, 0.7), at + Vector3(0, 2.2, back * 0.9), WHITE)
		s.deco(Vector3(0.05, 0.75, 0.05), at + Vector3(0, 2.6, back * 0.9), STEEL)
		s.loot("lab_cabinet", at.x - 1.2, at.z + back * 3.0, 0.0 if back < 0.0 else 180.0, 0.8, at.y)
		s.loot("med_crate", at.x + 1.4, at.z + back * 2.9, 0.0 if back < 0.0 else 180.0, 0.35 + 0.15 * k, at.y)
	_litter(s, Rect2(at.x - 2.6, at.z - 2.4, 5.2, 4.8), at.y, 3)


## 경찰서: 두 층과 옥상. 아래층 접수처·유치장, 위층 사무실·무기 보관실.
static func _police(s: FacilityShapes) -> void:
	var w := 18.0
	var d := 12.0
	var c := CityShapes.make(s, w, d, {"floors": 2, "open": 2, "core": 5.4, "roof_access": true, "style": CityShapes.SLIM, "wall": CityShapes.CONCRETE, "tint": Color(0.86, 0.9, 0.96)})
	c.walls({0: [[7.5, DOOR, 2.4]]}, [[1, 0.0, 6.0], [1, 9.0, 18.0]])
	c.slabs(["store_tiles", "metro_floor"])
	c.stairs()
	c.roof(2)
	var blue := Color(0.13, 0.2, 0.36)
	c.band(CityShapes.FLOOR, 0.5, 0.16, blue)
	_canopy(s, -1.5, d * 0.5, 4.2, blue)
	_sign(s, "경찰서", Vector3(-1.5, 3.95, d * 0.5 + 0.2), 5.2, blue, 0.9)
	# 접수처
	_block(s, Vector3(4.6, 1.1, 0.7), Vector3(-2.0, 0.55, 1.2), WOOD.darkened(0.25))
	s.loot("security_desk", -2.0, -0.4, 180.0, 1.0)
	s.loot("file_cabinet", -8.3, 3.6, 90.0, 0.7)
	_sofa(s, Vector3(5.6, 0, 5.0), PI, CLOTHS[1])
	# 유치장 두 칸: 쇠창살(하나는 열려 있음)
	for i in 2:
		var x := -7.2 + i * 3.8
		s.wall(Vector3(x + 1.9, 0, -3.95), false, 3.5, H, [], IN, 0.15)
		for j in 11:
			var px := x - 1.7 + j * 0.34
			if i == 1 and j > 3 and j < 10:
				continue  # 열린 문
			s.deco(Vector3(0.05, 2.5, 0.05), Vector3(px, 1.25, -2.2), STEEL.darkened(0.3))
		s.deco(Vector3(3.6, 0.08, 0.08), Vector3(x, 2.5, -2.2), STEEL.darkened(0.3))
		if i == 0:
			_solid(s, Vector3(3.7, 2.6, 0.1), Vector3(x, 1.3, -2.2))
		_block(s, Vector3(0.8, 0.42, 1.9), Vector3(x - 1.2, 0.21, -4.6), STEEL)
	s.loot("crate", -4.2, -5.0, 0.0, 0.7)
	_lamp(s, -2.0, 2.85, 2.6)
	# 위층
	var y := CityShapes.FLOOR
	s.wall(Vector3(-5.6, y, -1.0), true, 6.2, H, [[-1.1, 1.1, 0.0, 2.3]], FacilityShapes.CONCRETE, 0.2)
	s.wall(Vector3(-2.5, y, -3.35), false, 4.5, H, [], FacilityShapes.CONCRETE, 0.2)
	s.loot("weapon_rack", -5.6, -5.35, 0.0, 1.0, y)
	s.loot("ammo_crate", -8.1, -3.4, 90.0, 1.0, y)
	s.loot("security_locker", -3.1, -4.0, -90.0, 0.8, y)
	s.loot("security_locker", -3.1, -2.4, -90.0, 0.5, y)
	for i in 3:
		s._desk(Vector3(-6.4 + i * 3.4, y, 2.6), 0.0)
	s.loot("file_cabinet", -8.3, 1.4, 90.0, 0.6, y)
	s.loot("file_cabinet", 1.2, -5.3, 0.0, 0.6, y)
	s.loot("office_safe", 7.9, 4.6, -90.0, 0.8, y)
	_litter(s, Rect2(-8, 0, 15, 5), y, 8)
	c.done()


static func _solid(s: FacilityShapes, size: Vector3, at: Vector3) -> void:
	s.boxes.append({"size": size, "xform": Transform3D(Basis(), at), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})


# ---------------------------------------------------------------- 가게

## 진열대 한 줄(빈 선반과 가끔 뒤질 수 있는 선반).
static func _shelves(s: FacilityShapes, from: Vector3, count: int, along: Vector3, yaw_deg: float, chance: float) -> void:
	for i in count:
		var at := from + along * i * 1.75
		if s.rng.randf() < chance:
			s.loot("shelf", at.x, at.z, yaw_deg, 1.0, at.y)
			continue
		var yaw := deg_to_rad(yaw_deg)
		var b := Basis(Vector3.UP, yaw)
		_solid_yaw(s, Vector3(1.6, 1.7, 0.5), at + Vector3.UP * 0.85, yaw)
		s.deco(Vector3(1.6, 1.7, 0.04), at + Vector3.UP * 0.85, STEEL.lightened(0.2), b)
		for h: float in [0.12, 0.62, 1.12, 1.66]:
			s.deco(Vector3(1.6, 0.04, 0.5), at + Vector3.UP * h, STEEL.lightened(0.28), b)
			if h < 1.6 and s.rng.randf() < 0.45:  # 남은 물건
				s.deco(Vector3(s.rng.randf_range(0.25, 0.7), s.rng.randf_range(0.15, 0.3), 0.3), at + b * Vector3(s.rng.randf_range(-0.4, 0.4), h + 0.14, s.rng.randf_range(-0.05, 0.08)), CLOTHS[s.rng.randi() % 4].lightened(0.1), b)


static func _solid_yaw(s: FacilityShapes, size: Vector3, at: Vector3, yaw: float) -> void:
	s.boxes.append({"size": size, "xform": Transform3D(Basis(Vector3.UP, yaw), at), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})


## 옷걸이(백화점).
static func _clothes(s: FacilityShapes, at: Vector3, yaw: float) -> void:
	var b := Basis(Vector3.UP, yaw)
	s.deco(Vector3(1.5, 0.05, 0.05), at + Vector3.UP * 1.45, STEEL, b)
	for x: float in [-0.72, 0.72]:
		s.deco(Vector3(0.05, 1.45, 0.5), at + b * Vector3(x, 0.72, 0), STEEL, b)
	for i in 7:
		if s.rng.randf() < 0.6:
			s.deco(Vector3(0.06, 0.85, 0.46), at + b * Vector3(-0.6 + i * 0.2, 1.0, 0), CLOTHS[s.rng.randi() % 4].darkened(s.rng.randf() * 0.3), b)


## 백화점: 두 층. 가운데가 뚫려 있고 멈춘 에스컬레이터로도 오른다.
static func _mall(s: FacilityShapes) -> void:
	var w := 36.0
	var d := 24.0
	var c := CityShapes.make(s, w, d, {"floors": 3, "open": 2, "core": -13.5, "style": CityShapes.RIBBON, "ground_style": CityShapes.CURTAIN, "wall": CityShapes.PLASTER, "tint": Color(0.98, 0.94, 0.86)})
	c.walls({0: [[12.0, 3.4, 2.7], [24.0, 3.4, 2.7]]}, [[1, 27.0, 36.0]])
	var hole := Rect2(-6.0, -3.6, 12.0, 7.2)
	c.slabs(["store_tiles", "store_tiles"], [[1, hole]])
	c.stairs()
	c.roof(5)
	c.band(CityShapes.FLOOR, 0.6, 0.3, Color(0.5, 0.2, 0.15))
	_sign(s, "백화점", Vector3(0, 7.6, d * 0.5 + 0.2), 10.0, Color(0.42, 0.14, 0.12), 1.7)
	for x: float in [-6.0, 6.0]:
		_canopy(s, x, d * 0.5, 4.6, Color(0.42, 0.14, 0.12))
	# 기둥
	for x: float in [-7.0, 7.0]:
		for z: float in [-5.0, 5.0]:
			s.box(Vector3(0.6, CityShapes.FLOOR * 2.0 - 0.3, 0.6), Vector3(x, CityShapes.FLOOR - 0.15, z), FacilityShapes.CONCRETE)
	# 에스컬레이터: x 0.3 → 6.0 (뚫린 곳의 오른쪽 끝에서 2층에 닿는다)
	var run := 5.7
	var a := atan2(CityShapes.FLOOR, run)
	var long := Vector2(run, CityShapes.FLOOR).length()
	var tilt := Basis(Vector3.BACK, a)
	for z: float in [-1.4, 1.4]:
		var mid := Vector3(6.0 - run * 0.5, CityShapes.FLOOR * 0.5, z)
		c.solid(Vector3(long, 0.3, 2.2), mid + tilt * Vector3(0, -0.15, 0), true, tilt)
		s.deco(Vector3(long, 0.34, 2.3), mid + tilt * Vector3(0, -0.24, 0), STEEL.darkened(0.2), tilt)
		for i in 14:
			var q := (i + 0.5) / 14.0
			s.deco(Vector3(run / 14.0, 0.06, 2.0), Vector3(6.0 - run + run * q, CityShapes.FLOOR * q + 0.0, z), DARK.lightened(0.08))
		for e: float in [-1.0, 1.0]:
			c.solid(Vector3(long, 0.95, 0.08), mid + tilt * Vector3(0, 0.45, e * 1.1), true, tilt)
			s.deco(Vector3(long, 0.8, 0.05), mid + tilt * Vector3(0, 0.4, e * 1.1), Color(0.3, 0.36, 0.38), tilt)
			s.deco(Vector3(long, 0.09, 0.14), mid + tilt * Vector3(0, 0.85, e * 1.1), DARK, tilt)
	# 뚫린 곳 난간
	var y := CityShapes.FLOOR
	for e: Array in [[Vector3(hole.size.x, 1.0, 0.08), Vector3(0, y + 0.5, hole.position.y)], [Vector3(hole.size.x, 1.0, 0.08), Vector3(0, y + 0.5, hole.end.y)], [Vector3(0.08, 1.0, hole.size.y), Vector3(hole.position.x, y + 0.5, 0)]]:
		s.box(e[0], e[1], FacilityShapes.DETAIL, true, Color(0.3, 0.36, 0.38))
	for z: float in [-3.1, 3.1]:
		s.box(Vector3(0.08, 1.0, 1.0), Vector3(hole.end.x, y + 0.5, z), FacilityShapes.DETAIL, true, Color(0.3, 0.36, 0.38))
	for k in 2:
		var fy := k * CityShapes.FLOOR
		for j in 3:
			_shelves(s, Vector3(9.6, fy, -8.6 + j * 2.9), 4, Vector3.RIGHT, 0.0, 0.2)
			_shelves(s, Vector3(9.6, fy, 3.0 + j * 2.9), 4, Vector3.RIGHT, 180.0, 0.16)
			for i in 2:
				_clothes(s, Vector3(-16.0 + i * 3.2, fy, 1.6 + j * 3.0), s.rng.randf_range(-0.2, 0.2))
		s.loot("wardrobe", -17.3, 0.0, 90.0, 0.7, fy)
		s.loot("wardrobe", -9.4, -11.2, 0.0, 0.6, fy)
		s.loot("shelf", -2.0, -11.3, 0.0, 0.6, fy)
		s.loot("crate", 3.0, -11.0, 5.0, 0.7, fy)
		s.loot("medcabinet", 6.0, -11.5, 0.0, 0.5, fy)
		_block(s, Vector3(2.6, 1.0, 0.7), Vector3(0.0, fy + 0.5, -8.0), WOOD.darkened(0.2))
		_litter(s, Rect2(-16, -10, 32, 20), fy + 0.02, 18)
		_lamp(s, -10.5, fy + 2.85, 3.0, 11.0)
		_lamp(s, 12.0, fy + 2.85, 0.0, 11.0)
	c.done()


## 슈퍼마켓: 한 층. 진열대 네 줄과 냉장고.
static func _market_hall(s: FacilityShapes) -> void:
	var w := 18.0
	var d := 15.0
	var c := CityShapes.make(s, w, d, {"floors": 1, "open": 1, "style": CityShapes.CURTAIN, "wall": CityShapes.TAN_BRICK, "tint": Color(0.95, 0.92, 0.86)})
	c.walls({0: [[9.0, 3.0, 2.6]], 1: [[3.0, DOOR, 2.4]]}, [[1, 0.0, 18.0], [2, 3.0, 15.0], [3, 0.0, 12.0]])
	c.slabs(["store_tiles"])
	c.roof(3)
	var green := Color(0.16, 0.34, 0.2)
	c.band(3.05, 0.5, 0.3, green)
	_sign(s, "슈퍼마켓", Vector3(0, 4.0, d * 0.5 + 0.12), 7.0, green, 1.0)
	for i in 4:
		_shelves(s, Vector3(-6.0 + i * 3.6, 0, -4.6), 3, Vector3.BACK, 90.0, 0.4)
	for i in 3:
		s.loot("fridge", -7.6 + i * 1.0, -7.0, 0.0, 0.6)
	for x: float in [-4.0, 4.0]:
		_block(s, Vector3(0.8, 0.95, 2.4), Vector3(x, 0.47, 4.6), WHITE.darkened(0.2))
		s.deco(Vector3(0.84, 0.06, 2.44), Vector3(x, 0.98, 4.6), DARK)
		s.deco(Vector3(0.4, 0.34, 0.36), Vector3(x, 1.18, 5.3), DARK.lightened(0.08))
	_litter(s, Rect2(-8, -6, 16, 12), 0.05, 14)
	c.done()


## 은행: 높은 유리 건물의 1층. 뒤쪽 금고실은 드릴로 뚫어야 열린다(facilities.json city power).
static func _bank(s: FacilityShapes) -> void:
	var w := 21.0
	var d := 18.0
	var c := CityShapes.make(s, w, d, {"floors": 16, "open": 1, "style": CityShapes.CURTAIN, "wall": CityShapes.CONCRETE, "tint": Color(0.62, 0.7, 0.76)})
	c.walls({0: [[10.5, 3.6, 2.7]]}, [[1, 0.0, 21.0], [2, 9.0, 18.0], [3, 0.0, 9.0]])
	c.slabs(["store_tiles"])
	c.roof(4)
	var gold := Color(0.4, 0.31, 0.13)
	c.band(3.3, 0.7, 0.4, DARK)
	_sign(s, "은행", Vector3(0, 4.3, d * 0.5 + 0.45), 5.0, gold, 1.3)
	for x: float in [-8.4, -3.6, 3.6, 8.4]:
		s.box(Vector3(0.7, 3.3, 0.7), Vector3(x, 1.5, d * 0.5 + 1.2), FacilityShapes.CONCRETE)
	s.box(Vector3(w, 0.4, 2.4), Vector3(0, 3.35, d * 0.5 + 1.1), FacilityShapes.CONCRETE)
	# 창구
	for x: float in [-6.6, 3.0]:
		_block(s, Vector3(5.4, 1.1, 0.7), Vector3(x, 0.55, 1.6), WOOD.darkened(0.3))
		s.deco(Vector3(5.5, 0.06, 0.9), Vector3(x, 1.13, 1.6), Color(0.5, 0.5, 0.48))
		for i in 3:
			s.deco(Vector3(0.05, 0.9, 0.5), Vector3(x - 1.8 + i * 1.8, 1.6, 1.6), Color(0.4, 0.46, 0.48))
	for i in 3:
		s.loot("atm", -9.85, 3.4 + i * 1.5, 90.0, 0.8)
	_sofa(s, Vector3(7.6, 0, 6.2), PI, CLOTHS[0])
	# 금고실: 두꺼운 벽
	var vz := -3.6
	s.wall(Vector3(-2.0, 0, vz), true, 9.0, H, [[-1.2, 1.2, 0.0, 2.5]], FacilityShapes.CONCRETE, 0.5)
	for x: float in [-6.5, 2.5]:
		s.wall(Vector3(x, 0, -6.2), false, 5.3, H, [], FacilityShapes.CONCRETE, 0.5)
	s.nodes.append({"kind": "shutter", "pos": Vector3(-2.0, 0, vz), "size": Vector3(2.4, 2.5, 0.3), "stay": true, "hint": "두꺼운 금고 문: 드릴을 돌려야 열립니다"})
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.3, 2.8, 0.6), Vector3(-2.0 + e * 1.35, 1.4, vz + 0.1), FacilityShapes.STEEL)
	s.box(Vector3(3.0, 0.35, 0.6), Vector3(-2.0, 2.68, vz + 0.1), FacilityShapes.STEEL)
	s.loot("deposit_box", -4.9, -8.35, 0.0)
	s.loot("deposit_box", -3.1, -8.35, 0.0)
	s.loot("deposit_box", -0.9, -8.35, 0.0)
	s.loot("deposit_box", 0.9, -8.35, 0.0)
	s.loot("office_safe", -5.8, -5.4, 90.0)
	s.loot("lab_crate", 1.6, -5.2, -90.0, 0.7)
	_table(s, Vector3(-2.0, 0, -6.4), Vector2(2.2, 0.9), STEEL)
	# 드릴과 조작함: 금고 문 앞
	s.nodes.append({"kind": "device", "device": "drill", "step": "drill", "pos": Vector3(-2.0, 0, vz + 1.0), "yaw": PI})
	_block(s, Vector3(0.7, 0.9, 0.5), Vector3(0.6, 0.45, vz + 1.1), STEEL.darkened(0.2))
	s.nodes.append({"kind": "device", "device": "lever", "step": "", "pos": Vector3(0.6, 0.9, vz + 1.1), "yaw": 0.0})
	# 지점장실
	s.wall(Vector3(6.5, 0, -2.4), true, 7.6, H, [[-2.6, -0.4, 0.0, 2.3]], IN, 0.12)
	s._desk(Vector3(7.4, 0, -5.4), 0.0)
	s.loot("file_cabinet", 9.8, -4.0, -90.0, 0.8)
	s.loot("office_safe", 9.7, -8.0, -45.0, 0.5)
	_litter(s, Rect2(-9, -2, 18, 9), 0.05, 14)
	_lamp(s, -2.0, 2.85, 2.6, 11.0)
	_lamp(s, -2.0, 2.85, -6.2, 7.0)
	c.done()


# ---------------------------------------------------------------- 주차 건물·공사장

## 주차 건물: 벽 없는 세 층. 층마다 비탈길이 반대편에서 올라간다. 1층 관리실에 도시 변압기 차단기.
static func _garage(s: FacilityShapes) -> void:
	var w := 30.0
	var d := 24.0
	var levels := 3
	var c := CityShapes.make(s, w, d, {"floors": levels, "open": levels, "wall": CityShapes.CONCRETE, "style": CityShapes.BLANK})
	var grey := Color(0.5, 0.49, 0.46)
	s.box(Vector3(w, 0.08, d), Vector3(0, 0.02, 0), "concrete_floor", false)
	var ramp_w := 5.0
	var run := 14.0
	var slope := atan2(CityShapes.FLOOR, run)
	var long := Vector2(run, CityShapes.FLOOR).length()
	for k in range(1, levels):
		var y := k * CityShapes.FLOOR
		var e := 1.0 if k % 2 == 1 else -1.0  # 오른쪽, 왼쪽 번갈아
		var rx := e * (w * 0.5 - 0.6 - ramp_w * 0.5)
		var hole := Rect2(rx - ramp_w * 0.5, -run * 0.5, ramp_w, run)
		for r: Rect2 in CityShapes.minus(Rect2(-w * 0.5, -d * 0.5, w, d), hole):
			var m := r.get_center()
			s.box(Vector3(r.size.x, 0.35, r.size.y), Vector3(m.x, y - 0.175, m.y), "concrete_floor")
		c.far_face(Vector3(-w * 0.5, y, -d * 0.5), Vector3(w * 0.5, y, -d * 0.5), Vector3(w * 0.5, y, d * 0.5), Vector3(-w * 0.5, y, d * 0.5), Vector3.UP, grey)
		c.far_face(Vector3(-w * 0.5, y - 0.35, -d * 0.5), Vector3(w * 0.5, y - 0.35, -d * 0.5), Vector3(w * 0.5, y - 0.35, d * 0.5), Vector3(-w * 0.5, y - 0.35, d * 0.5), Vector3.DOWN, grey.darkened(0.4))
		# 비탈길: 앞(+Z)에서 뒤로 올라간다(왼쪽 것은 반대)
		var tilt := Basis(Vector3.RIGHT, slope * e)
		var mid := Vector3(rx, y - CityShapes.FLOOR * 0.5, 0)
		s.box(Vector3(ramp_w, 0.3, long), mid + tilt * Vector3(0, -0.15, 0), "concrete_floor", true, Color.WHITE, tilt)
		for i in 5:
			s.deco(Vector3(0.9, 0.012, 0.14), mid + tilt * Vector3(0, 0.01, -5.0 + i * 2.5), WHITE, tilt)
		# 구멍 난간: 안쪽 옆과 낮은 쪽
		var ix := rx - e * ramp_w * 0.5
		s.box(Vector3(0.15, 0.9, run), Vector3(ix, y + 0.45, 0), FacilityShapes.CONCRETE)
		s.box(Vector3(ramp_w, 0.9, 0.15), Vector3(rx, y + 0.45, e * run * 0.5), FacilityShapes.CONCRETE)
	for k in range(1, levels):  # 바깥 난간과 층 띠
		var y := k * CityShapes.FLOOR
		for side: Array in c.sides():
			var m: Vector3 = side[0] + (side[1] as Vector3) * float(side[3]) * 0.5 - (side[2] as Vector3) * 0.1
			var b := Basis(side[1], Vector3.UP, side[2])
			c.both(Vector3(side[3], 1.45, 0.2), m + Vector3.UP * (y + 0.3), grey.lightened(0.05), b)
			c.solid(Vector3(side[3], 1.45, 0.2), m + Vector3.UP * (y + 0.3), true, b)
	for x: float in [-14.4, -5.0, 5.0, 14.4]:
		for z: float in [-11.4, -3.8, 3.8, 11.4]:
			var h := CityShapes.FLOOR * (levels - 1)
			c.both(Vector3(0.5, h, 0.5), Vector3(x, h * 0.5, z), grey)
			c.solid(Vector3(0.5, h, 0.5), Vector3(x, h * 0.5, z))
	# 주차 줄
	for k in levels:
		var y := k * CityShapes.FLOOR + (0.065 if k == 0 else 0.005)
		for z: float in [-9.2, 9.2]:
			for i in 7:
				s.deco(Vector3(0.12, 0.012, 4.6), Vector3(-8.1 + i * 2.7, y, z), WHITE.darkened(0.1))
	_sign(s, "주차장", Vector3(0, 2.75, d * 0.5 + 0.12), 4.6, Color(0.12, 0.24, 0.42), 0.7)
	# 관리실(왼쪽 뒤, 1층)
	s.wall(Vector3(-10.6, 0, -5.2), true, 8.0, 2.9, [[1.4, 3.6, 0.0, 2.3], [-2.6, 0.4, 1.0, 2.1]], IN, 0.15)
	s.wall(Vector3(-6.6, 0, -8.5), false, 6.6, 2.9, [], IN, 0.15)
	s.wall(Vector3(-14.6, 0, -8.5), false, 6.6, 2.9, [], IN, 0.15)
	s.wall(Vector3(-10.6, 0, -11.8), true, 8.0, 2.9, [], IN, 0.15)
	s.nodes.append({"kind": "device", "device": "breaker", "step": "breaker", "pos": Vector3(-12.4, 0, -11.4), "yaw": 0.0})
	s.loot("electric_cabinet", -10.6, -11.4, 0.0)
	s.loot("toolbox", -8.0, -11.2, 0.0)
	s.loot("security_locker", -14.2, -8.0, 90.0, 0.7)
	s._desk(Vector3(-11.6, 0, -6.4), PI)
	s.loot("toolbox", 9.0, -10.8, 0.0, 0.7, CityShapes.FLOOR)
	s.loot("crate", -4.0, 10.6, 12.0, 0.7, CityShapes.FLOOR * 2.0)
	c.done()


## 공사장: 뼈대만 선 다섯 층. 계단으로 꼭대기까지 오른다.
static func _construction(s: FacilityShapes) -> void:
	var w := 18.0
	var d := 15.0
	var c := CityShapes.make(s, w, d, {"floors": 4, "open": 4, "core": 0.0, "roof_access": true, "wall": CityShapes.CONCRETE, "style": CityShapes.BLANK})
	var grey := Color(0.52, 0.5, 0.46)
	c.slabs(["concrete_floor"])
	c.stairs()
	for k in range(1, 5):
		var y := k * CityShapes.FLOOR
		for side: Array in c.sides():
			var m: Vector3 = side[0] + (side[1] as Vector3) * float(side[3]) * 0.5 - (side[2] as Vector3) * 0.2
			c.both(Vector3(side[3], 0.45, 0.4), m + Vector3.UP * (y - 0.22), grey, Basis(side[1], Vector3.UP, side[2]))
		c.far_face(Vector3(-w * 0.5, y, -d * 0.5), Vector3(w * 0.5, y, -d * 0.5), Vector3(w * 0.5, y, d * 0.5), Vector3(-w * 0.5, y, d * 0.5), Vector3.UP, grey)
		c.far_face(Vector3(-w * 0.5, y - 0.3, -d * 0.5), Vector3(w * 0.5, y - 0.3, -d * 0.5), Vector3(w * 0.5, y - 0.3, d * 0.5), Vector3(-w * 0.5, y - 0.3, d * 0.5), Vector3.DOWN, grey.darkened(0.45))
		if k < 4 and s.rng.randf() < 0.8:  # 반쯤 쌓은 벽과 비닐 막
			s.box(Vector3(5.4, s.rng.randf_range(0.8, 1.8), 0.2), Vector3(5.6, y + 0.6, d * 0.5 - 0.3), FacilityShapes.CONCRETE)
			s.deco(Vector3(4.6, 2.6, 0.02), Vector3(-5.8, y + 1.4, -d * 0.5 + 0.1), Color(0.42, 0.5, 0.52))
	for x: float in [-8.6, -2.6, 2.6, 8.6]:
		for z: float in [-7.1, 0.0, 7.1]:
			if z < 6.0 and absf(x) < 3.0:
				continue  # 계단 앞은 비운다
			c.both(Vector3(0.5, 13.2, 0.5), Vector3(x, 6.6, z), grey)
			c.solid(Vector3(0.5, 13.2, 0.5), Vector3(x, 6.6, z))
			for i in 4:  # 꼭대기 철근
				s.deco(Vector3(0.03, 1.1, 0.03), Vector3(x + (i % 2 - 0.5) * 0.3, 13.7, z + (i / 2 - 0.5) * 0.3), FacilityShapes.RUST)
	s.loot("toolbox", -6.0, 3.0, 20.0, 1.0)
	s.loot("parts_crate", 6.2, 2.0, -15.0, 1.0)
	s.loot("toolbox", 5.0, -4.0, 80.0, 0.7, CityShapes.FLOOR)
	s.loot("parts_crate", -6.4, -3.0, 0.0, 0.7, CityShapes.FLOOR * 2.0)
	s.loot("ammo_crate", 6.6, 4.6, -120.0, 0.9, CityShapes.FLOOR * 4.0)
	c.done()


## 탑형 크레인: 공사장 옆. 섬 멀리서도 보인다.
static func _tower_crane(s: FacilityShapes) -> void:
	var top := 46.0
	var c := Color(0.68, 0.5, 0.13)
	s.box(Vector3(4.4, 1.0, 4.4), Vector3(0, 0.2, 0), FacilityShapes.CONCRETE)
	for x: float in [-0.8, 0.8]:
		for z: float in [-0.8, 0.8]:
			s.box(Vector3(0.16, top, 0.16), Vector3(x, top * 0.5, z), FacilityShapes.DETAIL, x * z > 0.0, c)
	_solid(s, Vector3(1.8, 6.0, 1.8), Vector3(0, 3.0, 0))
	var step := 3.2
	var ln := Vector2(1.6, step).length()
	var a := atan2(step, 1.6)
	for i in int(top / step):
		var y := (i + 0.5) * step
		var e := 1.0 if i % 2 == 0 else -1.0
		for z: float in [-0.8, 0.8]:
			s.deco(Vector3(ln, 0.08, 0.08), Vector3(0, y, z), c, Basis(Vector3.BACK, a * e))
			s.deco(Vector3(0.08, 0.08, ln), Vector3(z, y, 0), c, Basis(Vector3.RIGHT, a * e))
	s.deco(Vector3(2.4, 2.2, 2.0), Vector3(0.4, top + 1.1, 1.6), WHITE.darkened(0.15))
	s.deco(Vector3(2.44, 0.9, 1.4), Vector3(0.4, top + 1.4, 2.0), BuildingGen.GLASS)
	# 팔: 긴 쪽 32m, 짧은 쪽 11m
	for z: float in [-0.6, 0.6]:
		s.deco(Vector3(43.0, 0.16, 0.16), Vector3(10.5, top + 2.4, z), c)
	s.deco(Vector3(43.0, 0.16, 0.16), Vector3(10.5, top + 3.6, 0), c)
	for i in 20:
		var x := -10.0 + i * 2.15
		var e := 1.0 if i % 2 == 0 else -1.0
		s.deco(Vector3(2.45, 0.07, 0.07), Vector3(x + 1.07, top + 3.0, 0.3 * e), c, Basis(Vector3.BACK, 0.51 * e))
	s.deco(Vector3(3.0, 2.0, 1.4), Vector3(-9.6, top + 1.6, 0), FacilityShapes.WHITE.darkened(0.45))
	for e: Array in [[Vector3(0, top + 9.0, 0), Vector3(24.0, top + 3.6, 0)], [Vector3(0, top + 9.0, 0), Vector3(-9.5, top + 3.6, 0)], [Vector3(0, top + 2.0, 0), Vector3(0, top + 9.0, 0)]]:
		PlantShapes.pipe(s, e[0], e[1], 0.07 if e[1].x != 0.0 else 0.22, c, 6)
	PlantShapes.pipe(s, Vector3(20.0, top + 2.4, 0), Vector3(20.0, 19.0, 0), 0.04, DARK, 4)
	for x: float in [-1.6, 1.6]:  # 매달린 철근 다발
		s.deco(Vector3(0.05, 2.6, 0.05), Vector3(20.0 + x * 0.6, 17.9, 0), DARK, Basis(Vector3.BACK, 0.6 * signf(x)))
	s.deco(Vector3(6.0, 0.4, 0.6), Vector3(20.0, 16.6, 0), FacilityShapes.RUST, Basis(Vector3.UP, 0.3))
	s.nodes.append({"kind": "beacon", "pos": Vector3(0, top + 9.2, 0)})


# ---------------------------------------------------------------- 들어갈 수 없는 고층·광장

## 고층 건물: 현관이 무너져 막혀 있다. 도시의 하늘선을 만든다.
static func _tower(s: FacilityShapes, w: float, d: float, floors: int, wall: int, style: int, tint: Color) -> void:
	var v := 0.9 + s.rng.randf() * 0.2
	var c := CityShapes.make(s, w, d, {"floors": floors + s.rng.randi() % 4 - 1, "open": 0, "style": style, "ground_style": CityShapes.CURTAIN, "wall": wall, "tint": Color(tint.r * v, tint.g * v, tint.b * v)})
	c.walls({})
	c.roof(4)
	c.band(CityShapes.FLOOR, 0.45, 0.25)
	c.band(c.height() - 0.3, 0.6, 0.3)
	# 막힌 현관: 문틀·무너진 덮개·잔해
	var z := d * 0.5
	s.deco(Vector3(3.2, 2.7, 0.08), Vector3(0, 1.35, z + 0.04), DARK.darkened(0.5))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.2, 2.8, 0.25), Vector3(e * 1.65, 1.4, z + 0.1), CityShapes.TRIM)
	s.box(Vector3(4.4, 0.25, 2.2), Vector3(0.3, 1.5, z + 1.1), FacilityShapes.CONCRETE, true, Color.WHITE, Basis(Vector3.BACK, 0.35) * Basis(Vector3.RIGHT, 0.5))
	for i in 9:
		var size := Vector3(s.rng.randf_range(0.4, 1.2), s.rng.randf_range(0.25, 0.8), s.rng.randf_range(0.4, 1.0))
		s.box(size, Vector3(s.rng.randf_range(-2.0, 2.2), size.y * 0.4, z + s.rng.randf_range(0.4, 2.2)), FacilityShapes.CONCRETE, i < 4, Color.WHITE, Basis(Vector3.UP, s.rng.randf() * TAU) * Basis(Vector3.RIGHT, s.rng.randf_range(-0.3, 0.3)))
	c.done()


## 광장 분수(마른 채 멈춤).
static func _fountain(s: FacilityShapes) -> void:
	var stone := Color(0.55, 0.53, 0.48)
	PlantShapes.lathe(s, Transform3D(), [Vector2(4.4, 0.0), Vector2(4.4, 0.62), Vector2(3.9, 0.62), Vector2(3.9, 0.2)], 20, stone)
	PlantShapes.lathe(s, Transform3D(), [Vector2(3.9, 0.2), Vector2(0.0, 0.2)], 20, Color(0.2, 0.22, 0.17))
	PlantShapes.lathe(s, Transform3D(), [Vector2(1.1, 0.0), Vector2(0.55, 1.0), Vector2(0.45, 1.9), Vector2(1.7, 2.3), Vector2(1.7, 2.45), Vector2(0.0, 2.3)], 16, stone.lightened(0.05))
	PlantShapes.lathe(s, Transform3D(), [Vector2(0.3, 2.3), Vector2(0.22, 3.2), Vector2(0.7, 3.4), Vector2(0.7, 3.5), Vector2(0.0, 3.4)], 14, stone)
	PlantShapes.solid_round(s, Vector3.ZERO, 4.3, 0.62)
	PlantShapes.solid_round(s, Vector3.ZERO, 1.0, 2.4)
	for i in 4:  # 긴 의자
		var a := TAU * (i + 0.5) / 4.0
		_block(s, Vector3(2.2, 0.42, 0.55), Vector3(sin(a) * 7.0, 0.21, cos(a) * 7.0), WOOD, a)


## 버스 정류장.
static func _bus_stop(s: FacilityShapes) -> void:
	for x: float in [-1.9, 1.9]:
		s.box(Vector3(0.1, 2.5, 0.1), Vector3(x, 1.25, -0.5), FacilityShapes.FRAME)
	s.box(Vector3(4.2, 0.1, 1.6), Vector3(0, 2.52, 0), FacilityShapes.STEEL)
	_solid(s, Vector3(4.0, 2.2, 0.08), Vector3(0, 1.2, -0.55))
	s.deco(Vector3(3.8, 1.5, 0.03), Vector3(0, 1.45, -0.55), BuildingGen.GLASS.lightened(0.15))
	_block(s, Vector3(2.6, 0.1, 0.42), Vector3(-0.4, 0.46, -0.25), WOOD)
	s.deco(Vector3(0.9, 1.7, 0.1), Vector3(1.55, 1.35, 0.35), Color(0.3, 0.2, 0.16), Basis(Vector3.UP, PI * 0.5))
