## 화물선의 모양(순수 계산, 작업 스레드에서 호출). 배 기준 좌표: 원점 = 수면 위 배 가운데, +Z = 뱃머리, +X = 왼쪽(좌현).
## 뒤쪽 승선 발판 → 계단 → 갑판(컨테이너) → 화물창(잠긴 상자) / 선실 → 바깥 계단 → 조타실. 형식은 FacilityShapes와 같다.
class_name ShipShapes
extends RefCounted

const DECK := 4.4
const HOLD := 0.9
const CABIN := 7.6  # 선실 위 갑판
const BRIDGE := 10.6  # 조타실 바닥
const HALF_W := 7.0
const STERN := -36.0
const BOW := 38.0
const HOLD_X := 4.6
const HOLD_Z0 := -4.0
const HOLD_Z1 := 18.0
const KEEL := -3.2
const RAMP := 0.45  # 뒤쪽 승선 발판 높이(수면 위)
const CRATE := Vector3(0.0, HOLD, 13.6)
const NAVY := Color(0.12, 0.19, 0.27)
const FOUL := Color(0.36, 0.13, 0.10)
const WHITE := Color(0.74, 0.73, 0.68)
const BUFF := Color(0.62, 0.50, 0.30)
## 뱃전의 꼴: [z, 갑판 높이의 반폭, 수면의 반폭]
const RIBS := [[-36.0, 6.2, 5.6], [-31.0, 7.0, 6.8], [-15.0, 7.0, 7.0], [20.0, 7.0, 7.0], [26.0, 6.5, 5.9], [31.0, 4.9, 3.7], [35.0, 2.7, 1.4], [38.0, 0.35, 0.1]]
const BULWARK := 1.05
## 뱃전이 비는 곳: [z0, z1, 쪽(1 좌현, -1 우현)]. 옆 사다리로 오르는 자리
const GAPS := [[2.4, 3.8, 1.0], [2.4, 3.8, -1.0]]
const LADDER_Z := 3.1


static func build(prefix: String, seed_v: int) -> Dictionary:
	var s := FacilityShapes.new()
	s.rng.seed = seed_v
	s.id = prefix
	_hull(s)
	_bulwark(s)
	_decks(s)
	_stern(s)
	_hold(s)
	_cabins(s)
	_bridge(s)
	_cargo(s)
	_foredeck(s)
	MineShapes._far_shape(s)
	return s.finish("cargo_ship", Transform3D())


## 이 z에서 갑판 높이의 반폭.
static func half_at(z: float) -> float:
	for i in range(1, RIBS.size()):
		if z <= float(RIBS[i][0]):
			var a: Array = RIBS[i - 1]
			return lerpf(float(a[1]), float(RIBS[i][1]), clampf((z - float(a[0])) / (float(RIBS[i][0]) - float(a[0])), 0.0, 1.0))
	return float(RIBS[-1][1])


static func _solid(s: FacilityShapes, lo: Vector3, hi: Vector3) -> void:
	PlaceShapes._solid(s, hi - lo, (lo + hi) * 0.5)


## 뱃전 겉면(보이는 면)과 부딪히는 덩어리.
static func _hull(s: FacilityShapes) -> void:
	var skin := PackedVector3Array()
	var stripe := PackedVector3Array()
	var foul := PackedVector3Array()
	for i in RIBS.size() - 1:
		var a: Array = RIBS[i]
		var b: Array = RIBS[i + 1]
		var inside := Vector3(0, 0, (float(a[0]) + float(b[0])) * 0.5)
		for e: float in [1.0, -1.0]:
			var at := func(r: Array, y: float) -> Vector3:
				var w: float = lerpf(float(r[2]), float(r[1]), clampf(y / DECK, 0.0, 1.0)) if y >= 0.0 else float(r[2]) * (1.0 - 0.22 * y / KEEL)
				return Vector3(e * w, y, r[0])
			for band: Array in [[KEEL, 0.5, foul], [0.5, DECK - 0.55, skin], [DECK - 0.55, DECK - 0.3, stripe], [DECK - 0.3, DECK, skin]]:
				BuildingGen._add_quad(band[2], at.call(a, band[0]), at.call(b, band[0]), at.call(b, band[1]), at.call(a, band[1]), inside + Vector3.UP * (float(band[0]) + float(band[1])) * 0.5)
	# 뒤판
	var r: Array = RIBS[0]
	for band: Array in [[KEEL, 0.5, foul], [0.5, DECK, skin]]:
		var w0 := lerpf(float(r[2]), float(r[1]), clampf(float(band[0]) / DECK, 0.0, 1.0))
		var w1 := lerpf(float(r[2]), float(r[1]), clampf(float(band[1]) / DECK, 0.0, 1.0))
		BuildingGen._add_quad(band[2], Vector3(-w0, band[0], r[0]), Vector3(w0, band[0], r[0]), Vector3(w1, band[1], r[0]), Vector3(-w1, band[1], r[0]), Vector3(0, 1, 0))
	s.tris.append([FacilityShapes.DETAIL, skin, NAVY])
	s.tris.append([FacilityShapes.DETAIL, stripe, WHITE])
	s.tris.append([FacilityShapes.DETAIL, foul, FOUL])
	for e: float in [-1.0, 1.0]:  # 녹물 자국과 배 이름
		for k in 14:
			var z := -29.0 + k * 3.7 + s.rng.randf_range(-1.0, 1.0)
			var h := s.rng.randf_range(0.8, 2.6)
			s.deco(Vector3(0.03, h, s.rng.randf_range(0.12, 0.4)), Vector3(e * 7.01, DECK - 0.3 - h * 0.5, z), FacilityShapes.RUST.lerp(NAVY, s.rng.randf_range(0.2, 0.6)))
		s.nodes.append({"kind": "metro_sign", "pos": Vector3(e * 7.05, 2.6, 12.0), "yaw": e * PI * 0.5, "text": "해무호", "size": 1.5, "fit": 7.0})
		PlantShapes.drum(s, Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(e * 5.3 + 0.1, 3.1, 30.5)), 0.42, 0.2, 14, FacilityShapes.DARK)  # 닻 구멍
		s._beam(Vector3(e * 5.35, 3.0, 30.5), Vector3(e * 5.2, 1.6, 30.5), 0.2, FacilityShapes.DARK)
		s._beam(Vector3(e * 5.3, 1.7, 29.8), Vector3(e * 5.3, 1.7, 31.2), 0.2, FacilityShapes.DARK)
	# 부딪히는 몸: 물속까지 한 덩어리(화물창만 비움)
	_solid(s, Vector3(-6.2, KEEL, STERN), Vector3(6.2, DECK, -31.0))
	_solid(s, Vector3(-HALF_W, KEEL, -31.0), Vector3(HALF_W, DECK, HOLD_Z0))
	_solid(s, Vector3(-HALF_W, KEEL, HOLD_Z0), Vector3(-HOLD_X, DECK, HOLD_Z1))
	_solid(s, Vector3(HOLD_X, KEEL, HOLD_Z0), Vector3(HALF_W, DECK, HOLD_Z1))
	_solid(s, Vector3(-HOLD_X, KEEL, HOLD_Z0), Vector3(HOLD_X, HOLD, HOLD_Z1))
	var z := HOLD_Z1
	while z < BOW - 0.5:  # 좁아지는 뱃머리
		var z1 := minf(z + 2.0, BOW)
		var w := (half_at(z) + half_at(z1)) * 0.5
		_solid(s, Vector3(-w, KEEL, z), Vector3(w, DECK, z1))
		z = z1


## 뱃전 담(안쪽 면까지). 사다리 자리만 비운다.
static func _bulwark(s: FacilityShapes) -> void:
	for e: float in [1.0, -1.0]:
		var z := -31.0
		while z < BOW - 1.0:
			var z1 := minf(z + 2.0, BOW - 0.6)
			for g: Array in GAPS:
				if float(g[2]) == e:
					if z >= float(g[0]) - 0.01 and z < float(g[1]):
						z = float(g[1])
						z1 = minf(z + 2.0, BOW - 0.6)
					elif z < float(g[0]) and z1 > float(g[0]):
						z1 = float(g[0])
			var a := Vector3(e * (half_at(z) - 0.06), DECK, z)
			var b := Vector3(e * (half_at(z1) - 0.06), DECK, z1)
			var basis := Basis.looking_at((b - a).normalized(), Vector3.UP)
			var mid := (a + b) * 0.5
			s.box(Vector3(0.12, BULWARK, a.distance_to(b) + 0.06), mid + Vector3.UP * BULWARK * 0.5, FacilityShapes.DETAIL, true, NAVY, basis)
			s.deco(Vector3(0.2, 0.08, a.distance_to(b) + 0.06), mid + Vector3.UP * (BULWARK + 0.03), WHITE, basis)
			s.deco(Vector3(0.3, 0.7, 0.07), a + Vector3(-e * 0.18, 0.35, 0), NAVY.lightened(0.1))
			z = z1
		for q: float in [-34.8, -32.4]:
			s.deco(Vector3(0.24, 0.5, 0.24), Vector3(e * 5.3, DECK + 0.25, q), FacilityShapes.DARK)
		SeaShapes._rail(s, Vector3(e * 6.2, DECK, -36.0), Vector3(e * 6.9, DECK, -31.0), WHITE)
	SeaShapes._rail(s, Vector3(-6.1, DECK, -35.9), Vector3(2.0, DECK, -35.9), WHITE)
	SeaShapes._rail(s, Vector3(4.6, DECK, -35.9), Vector3(6.1, DECK, -35.9), WHITE)


static func _plate(s: FacilityShapes, x0: float, x1: float, z0: float, z1: float, y := DECK) -> void:
	s.box(Vector3(x1 - x0, 0.08, z1 - z0), Vector3((x0 + x1) * 0.5, y - 0.03, (z0 + z1) * 0.5), FacilityShapes.STEEL, false)


static func _decks(s: FacilityShapes) -> void:
	_plate(s, -6.2, 6.2, STERN, -31.0)
	_plate(s, -HALF_W, HALF_W, -31.0, HOLD_Z0)
	_plate(s, -HALF_W, -HOLD_X, HOLD_Z0, HOLD_Z1)
	_plate(s, HOLD_X, HALF_W, HOLD_Z0, HOLD_Z1)
	_plate(s, -HALF_W, HALF_W, HOLD_Z1, 20.0)
	var z := 20.0
	while z < BOW - 0.5:
		var z1 := minf(z + 1.0, BOW)
		_plate(s, -half_at(z), half_at(z), z, z1)
		z = z1


## 뒤쪽 승선 발판: 물에서 사다리로 오르거나 배를 대고 내린다. 계단으로 갑판까지.
static func _stern(s: FacilityShapes) -> void:
	var y := RAMP
	s.box(Vector3(9.6, 0.3, 4.6), Vector3(0, y - 0.15, -38.3), FacilityShapes.STEEL)
	for x: float in [-4.3, 0.0, 4.3]:
		s._beam(Vector3(x, y - 0.3, -40.2), Vector3(x, -1.6, -36.0), 0.22, FacilityShapes.DARK)
	for k in 5:
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(-4.0 + k * 2.0, y - 0.1, -40.85)), 0.36, 0.2, 12, FacilityShapes.DARK)
	for x: float in [-3.2, 3.2]:
		s.nodes.append({"kind": "ladder", "pos": Vector3(x, y, -40.6 - 0.55), "height": 2.4, "yaw": PI})
	var top := MineShapes._stairs(s, Vector3(-2.7, y, -37.05), 1.0, DECK - y)
	s.box(Vector3(4.6 - top + 0.2, 0.3, 2.1), Vector3((top + 4.8) * 0.5, DECK - 0.15, -37.05), FacilityShapes.STEEL)
	SeaShapes._rail(s, Vector3(top + 0.1, DECK, -38.05), Vector3(4.8, DECK, -38.05), WHITE)
	SeaShapes._rail(s, Vector3(4.75, DECK, -38.05), Vector3(4.75, DECK, -36.0), WHITE)
	s.nodes.append({"kind": "lamp", "pos": Vector3(-4.0, 3.6, -36.2), "mode": "always", "range": 9.0, "color": "#ffd9a0"})
	for e: float in [-1.0, 1.0]:  # 옆 사다리(물에서 갑판까지)
		s.nodes.append({"kind": "ladder", "pos": Vector3(e * (HALF_W + 0.55), DECK, LADDER_Z), "height": DECK + 1.7, "yaw": e * PI * 0.5})
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(-4.0, 2.3, -36.06), "yaw": PI, "text": "해무호", "size": 0.8, "fit": 3.6})


## 화물창: 뚜껑이 열린 아래 칸.
static func _hold(s: FacilityShapes) -> void:
	var y := HOLD
	var mid := (HOLD_Z0 + HOLD_Z1) * 0.5
	var len := HOLD_Z1 - HOLD_Z0
	_plate(s, -HOLD_X, HOLD_X, HOLD_Z0, HOLD_Z1, y)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.1, DECK - y, len), Vector3(e * HOLD_X, (DECK + y) * 0.5, mid), FacilityShapes.METAL, false)
		s.box(Vector3(HOLD_X * 2.0, DECK - y, 0.1), Vector3(0, (DECK + y) * 0.5, mid + e * len * 0.5), FacilityShapes.METAL, false)
		for k in 7:
			s.deco(Vector3(0.24, DECK - y, 0.18), Vector3(e * (HOLD_X - 0.1), (DECK + y) * 0.5, HOLD_Z0 + 2.6 + k * 2.9), BUFF.darkened(0.25))
	# 뚜껑: 앞뒤로 접어 세워 둔 것
	for k in 3:
		s.box(Vector3(9.4, 0.16, 1.9), Vector3(0, DECK + 0.2 + k * 0.2, HOLD_Z1 + 1.2), FacilityShapes.METAL)
	SeaShapes._rail(s, Vector3(-HOLD_X - 0.05, DECK, HOLD_Z0), Vector3(-HOLD_X - 0.05, DECK, HOLD_Z1), BUFF)
	SeaShapes._rail(s, Vector3(HOLD_X + 0.05, DECK, HOLD_Z0 + 2.2), Vector3(HOLD_X + 0.05, DECK, HOLD_Z1), BUFF)
	SeaShapes._rail(s, Vector3(-HOLD_X, DECK, HOLD_Z0 - 0.05), Vector3(HOLD_X, DECK, HOLD_Z0 - 0.05), BUFF)
	var from := HOLD_X - ceili((DECK - y) / 0.265) * MineShapes.RUN
	MineShapes._stairs(s, Vector3(from, y, HOLD_Z0 + 1.15), 1.0, DECK - y)
	s.box(Vector3(2.4, 2.4, 6.0), Vector3(-3.3, y + 1.2, 6.2), "container_blue")
	s.box(Vector3(2.4, 2.4, 6.0), Vector3(3.3, y + 1.2, 10.4), "container_red")
	s.box(Vector3(1.8, 1.2, 1.4), Vector3(0.2, y + 0.6, 6.6), "planks")
	s.box(Vector3(1.4, 1.2, 1.4), Vector3(-2.4, y + 0.6, 12.2), "planks", true, Color.WHITE, Basis(Vector3.UP, 0.2))
	for z: float in [1.0, 9.0, 16.0]:
		s.nodes.append({"kind": "lamp", "pos": Vector3(-HOLD_X + 0.3, DECK - 0.4, z), "mode": "always", "range": 8.0, "color": "#ffcf8a"})
	s.loot("parts_crate", 3.7, 2.4, -90.0, 1.0, y)
	s.loot("parts_crate", -3.6, 16.4, 90.0, 1.0, y)
	s.loot("fuel_crate", 3.6, 16.2, -90.0, 1.0, y)
	s.loot("crate", -3.8, 0.4, 90.0, 1.0, y)
	s.loot("med_crate", 1.2, 17.2, 180.0, 1.0, y)


static func _rail_ring(s: FacilityShapes, pts: Array) -> void:
	for i in pts.size() - 1:
		SeaShapes._rail(s, pts[i], pts[i + 1], WHITE)


## 선실: 아래층은 앞 = 식당, 뒤 = 닫힌 선원 대기실(경보가 울리면 셔터가 열림). 위는 선장실.
static func _cabins(s: FacilityShapes) -> void:
	var y := DECK
	var t := FacilityShapes.T
	var h := CABIN - DECK - 0.2
	s.wall(Vector3(0, y, -22.0 - t * 0.5), true, 10.0, h, [[0.6, 2.8, 0.0, 2.3], [3.3, 4.5, 1.1, 2.0]], "ship_paint")
	s.wall(Vector3(0, y, -33.0 + t * 0.5), true, 10.0, h, [[-1.2, 1.2, 0.0, 2.4]], "ship_paint")
	s.wall(Vector3(0, y, -28.0), true, 10.0 - 2.0 * t, h, [], "ship_paint")
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (5.0 - t * 0.5), y, -27.5), false, 11.0 - 2.0 * t, h, [[2.0, 3.0, 1.1, 2.0], [4.0, 5.0, 1.1, 2.0]], "ship_paint")
	s.door_trim(Vector3(1.7, y, -22.0 - t * 0.5), Vector3.BACK, 2.2, 2.3, BUFF)
	s.door_trim(Vector3(0, y, -33.0 + t * 0.5), Vector3.FORWARD, 2.4, 2.4, SeaShapes.RIG_ORANGE)
	s.nodes.append({"kind": "crew_shutter", "pos": Vector3(0, y, -33.0 + t * 0.5), "size": Vector3(2.4, 2.4, 0.1)})
	s.box(Vector3(2.4, 0.08, 1.0), Vector3(-2.4, y + 0.78, -25.0), "planks")
	PlaceShapes._solid(s, Vector3(2.3, 0.76, 0.9), Vector3(-2.4, y + 0.38, -25.0))
	for x: float in [-3.4, -1.4]:
		s.deco(Vector3(0.08, 0.76, 0.8), Vector3(x, y + 0.38, -25.0), FacilityShapes.DARK)
	for x: float in [-3.4, 3.4]:
		s._bunk(Vector3(x, y, -29.6), false)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, y + h - 0.1, -25.0), "mode": "always", "range": 8.0, "color": "#ffe2b0"})
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, y + h - 0.1, -30.5), "mode": "always", "range": 7.0, "color": "#ffd0a0"})
	s.loot("cooler", 4.2, -27.2, -90.0, 1.0, y)
	s.loot("shelf", -1.0, -27.6, 0.0, 1.0, y)
	s.loot("medcabinet", -4.55, -26.6, 90.0, 0.9, y)
	s.loot("army_locker", -1.2, -28.5, 180.0, 1.0, y)
	s.loot("ammo_crate", 1.2, -28.6, 180.0, 1.0, y)
	# 앞쪽 바깥 계단과 선실 위 갑판
	MineShapes._stairs(s, Vector3(-5.0, y, -20.9), 1.0, CABIN - y)
	var top := -5.0 + ceili((CABIN - y) / 0.265) * MineShapes.RUN
	s.box(Vector3(5.2 - top, 0.2, 2.1), Vector3((top + 5.2) * 0.5, CABIN - 0.1, -20.95), FacilityShapes.STEEL)
	s.box(Vector3(10.4, 0.2, 11.3), Vector3(0, CABIN - 0.1, -27.55), FacilityShapes.STEEL)
	for x: float in [top + 0.2, 5.0]:
		s.box(Vector3(0.14, CABIN - y, 0.14), Vector3(x, (CABIN + y) * 0.5 - 0.1, -20.05), FacilityShapes.FRAME)
	_rail_ring(s, [Vector3(top + 0.1, CABIN, -19.98), Vector3(5.1, CABIN, -19.98), Vector3(5.1, CABIN, -33.1), Vector3(-5.1, CABIN, -33.1), Vector3(-5.1, CABIN, -21.98), Vector3(top - 0.05, CABIN, -21.98)])
	# 선장실
	var h2 := BRIDGE - CABIN - 0.2
	s.wall(Vector3(0, CABIN, -23.0 - t * 0.5), true, 6.4, h2, [[-2.2, -0.8, 1.0, 2.0], [0.8, 2.2, 1.0, 2.0]], "ship_paint")
	s.wall(Vector3(0, CABIN, -30.0 + t * 0.5), true, 6.4, h2, [], "ship_paint")
	s.wall(Vector3(-3.2 + t * 0.5, CABIN, -26.5), false, 7.0 - 2.0 * t, h2, [[-1.8, -0.8, 1.1, 2.0]], "ship_paint")
	s.wall(Vector3(3.2 - t * 0.5, CABIN, -26.5), false, 7.0 - 2.0 * t, h2, [[-1.0, 1.0, 0.0, 2.2]], "ship_paint")
	s.door_trim(Vector3(3.2 - t * 0.5, CABIN, -26.5), Vector3.RIGHT, 2.0, 2.2, BUFF)
	s._bunk(Vector3(-2.3, CABIN, -28.6), false)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, BRIDGE - 0.4, -26.5), "mode": "always", "range": 7.0, "color": "#ffe2b0"})
	s.loot("command_safe", 0.4, -29.4, 0.0, 1.0, CABIN)
	s.loot("wardrobe", -2.6, -24.6, 90.0, 0.8, CABIN)
	s.loot("file_cabinet", 1.8, -29.5, 0.0, 1.0, CABIN)


## 조타실과 그 둘레 갑판, 굴뚝, 돛대.
static func _bridge(s: FacilityShapes) -> void:
	var y := BRIDGE
	var t := 0.16
	MineShapes._stairs(s, Vector3(2.9, CABIN, -31.6), -1.0, y - CABIN)
	var top := 2.9 - ceili((y - CABIN) / 0.265) * MineShapes.RUN
	s.box(Vector3(8.4, 0.2, 7.4), Vector3(0, y - 0.1, -26.5), FacilityShapes.STEEL)
	s.box(Vector3(2.4, 0.2, 2.5), Vector3(top - 1.2, y - 0.1, -31.4), FacilityShapes.STEEL)
	_rail_ring(s, [Vector3(top - 2.35, y, -30.15), Vector3(-4.1, y, -30.15), Vector3(-4.1, y, -22.9), Vector3(4.1, y, -22.9), Vector3(4.1, y, -30.15), Vector3(top + 0.05, y, -30.15)])
	_rail_ring(s, [Vector3(top - 2.35, y, -30.15), Vector3(top - 2.35, y, -32.6), Vector3(top - 0.1, y, -32.6)])
	var h := 2.6
	s.wall(Vector3(0, y, -24.4), true, 6.0, h, [[-2.7, -1.0, 1.0, 2.2], [-0.85, 0.85, 1.0, 2.2], [1.0, 2.7, 1.0, 2.2]], "ship_paint", t)
	s.wall(Vector3(0, y, -28.4), true, 6.0, h, [[-2.4, -0.2, 0.0, 2.2]], "ship_paint", t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * 2.92, y, -26.4), false, 4.0 - t, h, [[-0.4, 1.6, 1.0, 2.2]], "ship_paint", t)
	s.box(Vector3(6.8, 0.18, 5.2), Vector3(0, y + h + 0.09, -26.3), FacilityShapes.STEEL)
	s.deco(Vector3(6.86, 0.3, 0.06), Vector3(0, y + h + 0.05, -23.68), BUFF)
	# 조타대와 키
	s.box(Vector3(4.4, 0.95, 0.6), Vector3(0, y + 0.48, -24.9), FacilityShapes.DETAIL, true, Color(0.24, 0.3, 0.3))
	for k in 8:
		s.deco(Vector3(0.34, 0.03, 0.26), Vector3(-1.75 + k * 0.5, y + 0.97, -24.9), [Color(0.3, 0.7, 0.35), Color(0.75, 0.5, 0.2), Color(0.3, 0.5, 0.7)][k % 3])
	PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, y + 1.0, -25.5)), 0.07, 0.3, 8, BUFF)
	for k in 8:
		var a := TAU * k / 8.0
		var p := Vector3(cos(a) * 0.36, y + 1.0 + sin(a) * 0.36, -25.52)
		s._beam(Vector3(0, y + 1.0, -25.52), p + Vector3(cos(a), sin(a), 0) * 0.12, 0.035, FacilityShapes.WOOD)
		s._beam(p, Vector3(cos(a + TAU / 8.0) * 0.36, y + 1.0 + sin(a + TAU / 8.0) * 0.36, -25.52), 0.05, FacilityShapes.WOOD)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, y + h - 0.1, -26.6), "mode": "always", "range": 6.0, "color": "#9fd0c0"})
	s.loot("electric_cabinet", 2.3, -28.0, 0.0, 1.0, y)
	s.loot("security_locker", 1.1, -28.0, 0.0, 1.0, y)
	# 굴뚝과 돛대
	PlantShapes.pipe(s, Vector3(3.0, y + h + 0.1, -27.8), Vector3(3.0, y + h + 2.6, -28.2), 0.55, BUFF, 16)
	PlantShapes.pipe(s, Vector3(3.0, y + h + 2.3, -28.15), Vector3(3.0, y + h + 2.9, -28.25), 0.57, FacilityShapes.DARK, 16)
	s.nodes.append({"kind": "smoke", "pos": Vector3(3.0, y + h + 3.0, -28.3), "look": "exhaust", "always": true})
	var m := Vector3(0, y + h, -26.0)
	s._beam(m, m + Vector3.UP * 5.0, 0.16, WHITE)
	s._beam(m + Vector3(-1.5, 3.6, 0), m + Vector3(1.5, 3.6, 0), 0.1, WHITE)
	s.box(Vector3(1.8, 0.16, 0.3), m + Vector3(0, 2.2, 0.4), FacilityShapes.DETAIL, false, WHITE)
	s.nodes.append({"kind": "beacon", "pos": m + Vector3.UP * 5.15})


static func _cargo(s: FacilityShapes) -> void:
	var y := DECK
	for e: Array in [[Vector3(4.3, 1.2, -13.5), "container_red", false], [Vector3(4.3, 3.62, -13.5), "container_green", false], [Vector3(-4.3, 1.2, -11.6), "container_blue", false],
		[Vector3(0.0, 1.2, -8.0), "container_green", true], [Vector3(0.3, 3.62, -8.1), "container_red", true]]:
		s.box(Vector3(6.0, 2.4, 2.4) if e[2] else Vector3(2.4, 2.4, 6.0), (e[0] as Vector3) + Vector3.UP * y, e[1])
	s.box(Vector3(1.5, 1.2, 1.5), Vector3(-0.6, y + 0.6, -15.4), "planks", true, Color.WHITE, Basis(Vector3.UP, 0.3))
	s.box(Vector3(1.5, 1.2, 1.5), Vector3(-5.0, y + 0.6, -17.4), "planks")
	for e: float in [-1.0, 1.0]:  # 데릭 기중기: 화물창 뒤와 앞
		PlantShapes.pipe(s, Vector3(e * 2.4, y, 21.4), Vector3(e * 2.0, y + 10.5, 21.4), 0.3, BUFF, 12)
		PlaceShapes._solid(s, Vector3(0.55, 6.0, 0.55), Vector3(e * 2.4, y + 3.0, 21.4))
		s._beam(Vector3(e * 2.4, y + 1.4, 21.0), Vector3(e * 3.4, y + 7.0, 7.0), 0.24, BUFF)
		s._beam(Vector3(e * 2.0, y + 10.4, 21.4), Vector3(e * 3.4, y + 7.0, 7.0), 0.06, FacilityShapes.DARK)
		s._beam(Vector3(e * 3.4, y + 7.0, 7.0), Vector3(e * 3.4, y + 3.2, 7.0), 0.05, FacilityShapes.DARK)
		s.deco(Vector3(0.3, 0.5, 0.3), Vector3(e * 3.4, y + 3.0, 7.0), SeaShapes.RIG_YELLOW)
	s._beam(Vector3(-2.0, y + 10.3, 21.4), Vector3(2.0, y + 10.3, 21.4), 0.3, BUFF)
	s.box(Vector3(2.4, 2.4, 6.0), Vector3(-4.9 + 0.6, y + 1.2, 25.4 - 0.9), "container_red")
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, y + 9.9, 21.0), "mode": "always", "range": 16.0, "color": "#ffe9c4"})
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, CABIN + 2.2, -22.6), "mode": "always", "range": 14.0, "color": "#ffe9c4"})
	s.loot("crate", 5.6, -18.6, -90.0, 1.0, y)
	s.loot("ammo_crate", -5.9, -6.4, 90.0, 1.0, y)


static func _foredeck(s: FacilityShapes) -> void:
	var y := DECK
	# 닻줄 감개와 말뚝
	s.box(Vector3(3.0, 0.9, 1.2), Vector3(0, y + 0.45, 29.6), FacilityShapes.DETAIL, true, Color(0.24, 0.3, 0.3))
	for e: float in [-1.0, 1.0]:
		PlantShapes.drum(s, Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(e * 1.2 + 0.4, y + 0.95, 29.6)), 0.6, 0.8, 16, FacilityShapes.RUST)
		s._beam(Vector3(e * 1.2, y + 0.9, 30.1), Vector3(e * 3.2, y + 0.1, 31.0), 0.12, FacilityShapes.DARK)
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(e * 3.6, y, 27.6)), 0.2, 0.6, 12, FacilityShapes.DARK)
	s._beam(Vector3(0, y, 35.4), Vector3(0, y + 4.2, 35.4), 0.14, WHITE)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, y + 4.3, 35.4), "mode": "always", "range": 11.0, "color": "#ffffff"})
	s.box(Vector3(1.6, 1.2, 1.6), Vector3(3.4, y + 0.6, 24.0), "planks")
	s.loot("tackle_box", 1.6, 32.4, 180.0, 1.0, y)
	s.loot("toolbox", -1.6, 32.2, 170.0, 1.0, y)
