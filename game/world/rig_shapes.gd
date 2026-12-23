## 대형 해상 시추대의 모양(순수 계산, FacilityShapes가 부름). 원점은 바다 밑바닥, 수면은 SeaShapes.RIG_SEA 높이, +Z = 배를 대는 쪽.
## 배 대는 발판 → 아래 갑판(기계실) → 뒤쪽 계단 → 위 갑판(관제실·시추탑·대기실) → 헬기장(잠긴 상자는 SeaSystem이 놓는다).
class_name RigShapes
extends RefCounted

const LANDING := SeaShapes.RIG_LANDING
const LOWER := 18.4
const MAIN := 23.2
const PAD := 27.2
## 잠긴 상자가 놓이는 곳
const CRATE := Vector3(15.0, PAD, -7.0)
const HX := 20.0  # 아래 갑판 반폭
const MX := 21.5  # 위 갑판 반폭
const LEG_X := 16.5
const LEG_Z := 10.0
const HULL := Color(0.30, 0.36, 0.40)
const GRAY := Color(0.42, 0.44, 0.45)
const PUMP := Color(0.18, 0.36, 0.42)


static func build(type: String, s: FacilityShapes) -> bool:
	if type != "sea_platform":
		return false
	_legs(s)
	_landing(s)
	_lower_deck(s)
	_main_deck(s)
	_barracks(s)
	_helipad(s)
	_crane(s, Vector3(17.6, MAIN, 10.4))
	MineShapes._far_shape(s)
	return true


## 갑판 한 장: 밟는 판, 밑의 보, 둘레 띠.
static func _deck(s: FacilityShapes, x0: float, x1: float, z0: float, z1: float, y: float, ribs := 9) -> void:
	var mid := Vector3((x0 + x1) * 0.5, y, (z0 + z1) * 0.5)
	s.box(Vector3(x1 - x0, 0.3, z1 - z0), mid - Vector3.UP * 0.15, FacilityShapes.STEEL)
	for k in ribs:
		s.deco(Vector3(0.22, 0.45, z1 - z0 - 0.3), Vector3(lerpf(x0 + 0.6, x1 - 0.6, k / maxf(ribs - 1.0, 1.0)), y - 0.5, mid.z), FacilityShapes.RUST)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.12, 0.5, z1 - z0 + 0.1), Vector3(mid.x + e * ((x1 - x0) * 0.5 + 0.03), y - 0.22, mid.z), SeaShapes.RIG_ORANGE)
		s.deco(Vector3(x1 - x0 + 0.1, 0.5, 0.12), Vector3(mid.x, y - 0.22, mid.z + e * ((z1 - z0) * 0.5 + 0.03)), SeaShapes.RIG_ORANGE)


static func _legs(s: FacilityShapes) -> void:
	var sea := SeaShapes.RIG_SEA
	var c := SeaShapes.RIG_YELLOW.darkened(0.25)
	for x: float in [-LEG_X, LEG_X]:
		for z: float in [-LEG_Z, LEG_Z]:
			PlantShapes.pipe(s, Vector3(x, -0.5, z), Vector3(x, MAIN - 0.3, z), 1.15, c, 16)
			PlantShapes.pipe(s, Vector3(x, sea - 1.8, z), Vector3(x, sea + 1.2, z), 1.2, FacilityShapes.RUST.darkened(0.2), 16)
			PlaceShapes._solid(s, Vector3(2.0, MAIN, 2.0), Vector3(x, MAIN * 0.5 - 0.3, z))
			for k in 5:  # 다리에 적힌 눈금
				s.deco(Vector3(0.5, 0.08, 0.04), Vector3(x, sea + 1.7 + k * 0.5, z + signf(z) * 1.16), PlaceShapes.PAINT_WHITE)
		s._beam(Vector3(x, sea + 1.6, -LEG_Z), Vector3(x, LOWER - 0.6, LEG_Z), 0.4, c)
		s._beam(Vector3(x, sea + 1.6, LEG_Z), Vector3(x, LOWER - 0.6, -LEG_Z), 0.4, c)
	s._beam(Vector3(-LEG_X, sea + 1.6, -LEG_Z), Vector3(LEG_X, LOWER - 0.6, -LEG_Z), 0.4, c)
	s._beam(Vector3(LEG_X, sea + 1.6, -LEG_Z), Vector3(-LEG_X, LOWER - 0.6, -LEG_Z), 0.4, c)
	for x: float in [-14.7, -12.0, -9.3]:  # 시추관
		PlantShapes.pipe(s, Vector3(x, 0, -5.0), Vector3(x, LOWER, -5.0), 0.32, FacilityShapes.DARK, 10)


## 배를 대는 발판과 아래 갑판으로 오르는 계단.
static func _landing(s: FacilityShapes) -> void:
	var y := LANDING
	s.box(Vector3(12.0, 0.3, 5.6), Vector3(-7.0, y - 0.15, 15.8), FacilityShapes.STEEL)
	for x: float in [-12.4, -7.0, -1.6]:
		SeaShapes._pile(s, x, 18.2, SeaShapes.RIG_SEA - 4.5, y - 0.2, 0.24, FacilityShapes.RUST)
	for k in 6:
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(-12.2 + k * 2.1, y - 0.45, 18.7)), 0.4, 0.22, 12, FacilityShapes.DARK)
	for x: float in [-10.6, -3.4]:
		s.nodes.append({"kind": "ladder", "pos": Vector3(x, y, 18.6 + 0.55), "height": 4.0})
	SeaShapes._rail(s, Vector3(-12.9, y, 18.5), Vector3(-12.9, y, 13.1), SeaShapes.RIG_YELLOW)
	SeaShapes._rail(s, Vector3(-12.9, y, 13.1), Vector3(-5.2, y, 13.1), SeaShapes.RIG_YELLOW)
	var top := MineShapes._stairs(s, Vector3(-5.0, y, 14.2), 1.0, LOWER - y)
	s.box(Vector3(2.6, 0.3, 2.3), Vector3(top + 1.3, LOWER - 0.15, 14.1), FacilityShapes.STEEL)
	SeaShapes._rail(s, Vector3(top + 0.1, LOWER, 15.2), Vector3(top + 2.55, LOWER, 15.2), SeaShapes.RIG_YELLOW)
	SeaShapes._rail(s, Vector3(top + 2.55, LOWER, 15.2), Vector3(top + 2.55, LOWER, 13.0), SeaShapes.RIG_YELLOW)
	s.nodes.append({"kind": "lamp", "pos": Vector3(-9.0, y + 2.6, 13.4), "mode": "always", "range": 10.0, "color": "#ffd9a0"})
	s.loot("tackle_box", -11.8, 13.9, 0.0, 1.0, y)
	s.loot("fuel_crate", -9.4, 14.0, 0.0, 1.0, y)


## 아래 갑판: 펌프와 배관, 정비실. 위 갑판이 지붕이다.
static func _lower_deck(s: FacilityShapes) -> void:
	var y := LOWER
	var yel := SeaShapes.RIG_YELLOW
	_deck(s, -HX, HX, -13.0, 13.0, y)
	SeaShapes._rail(s, Vector3(-HX, y, 12.9), Vector3(0.2, y, 12.9), yel)
	SeaShapes._rail(s, Vector3(3.0, y, 12.9), Vector3(HX, y, 12.9), yel)
	SeaShapes._rail(s, Vector3(-HX, y, -12.9), Vector3(3.9, y, -12.9), yel)
	SeaShapes._rail(s, Vector3(6.6, y, -12.9), Vector3(HX, y, -12.9), yel)
	for e: float in [-1.0, 1.0]:
		SeaShapes._rail(s, Vector3(e * (HX - 0.1), y, -13.0), Vector3(e * (HX - 0.1), y, 13.0), yel)
	# 정비실(문은 앞)
	var at := Vector3(12.0, y, 5.5)
	s.wall(at + Vector3(0, 0, 3.4), true, 11.0, 3.6, [[-1.2, 1.2, 0.0, 2.4], [2.4, 4.4, 1.0, 2.1]], "container_blue")
	s.wall(at + Vector3(0, 0, -3.4), true, 11.0, 3.6, [[-1.1, 1.1, 0.0, 2.4]], "container_blue")
	for e: float in [-1.0, 1.0]:
		s.wall(at + Vector3(e * 5.4, 0, 0), false, 6.6, 3.6, [], "container_blue")
	s.box(Vector3(11.3, 0.16, 7.3), at + Vector3.UP * 3.68, FacilityShapes.STEEL)
	s.door_trim(at + Vector3(0, 0, 3.4), Vector3.BACK, 2.4, 2.4, SeaShapes.RIG_ORANGE)
	s.door_trim(at + Vector3(0, 0, -3.4), Vector3.FORWARD, 2.2, 2.4, SeaShapes.RIG_ORANGE)
	s.box(Vector3(3.4, 0.9, 0.9), at + Vector3(-3.4, 0.45, -2.6), "planks")
	s.nodes.append({"kind": "lamp", "pos": at + Vector3(0, 3.4, 0), "mode": "always", "range": 9.0, "color": "#ffe2b0"})
	s.loot("toolbox", at.x - 3.6, at.z - 2.6, 0.0, 1.0, y + 0.9)
	s.loot("parts_crate", at.x + 4.4, at.z - 2.2, -90.0, 1.0, y)
	s.loot("parts_crate", at.x + 4.4, at.z + 0.6, -90.0, 1.0, y)
	s.loot("weapon_rack", at.x - 4.6, at.z + 2.9, 180.0, 1.0, y)
	# 펌프 넉 대와 굵은 배관
	for k in 4:
		var p := Vector3(-13.5 + k * 5.0, y, 5.2)
		s.box(Vector3(2.4, 0.35, 3.6), p + Vector3.UP * 0.17, FacilityShapes.CONCRETE)
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), p + Vector3(0, 1.15, -1.3)), 0.7, 1.9, 16, PUMP)
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), p + Vector3(0, 1.15, 0.6)), 0.45, 0.9, 14, GRAY)
		PlaceShapes._solid(s, Vector3(1.6, 1.9, 3.0), p + Vector3(0, 0.95, 0))
		PlantShapes.pipe(s, p + Vector3(0, 1.7, -0.6), p + Vector3(0, 4.2, -0.6), 0.2, SeaShapes.RIG_ORANGE, 10)
	for z: float in [4.6, 3.4]:
		PlantShapes.pipe(s, Vector3(-18.5, y + 4.1, z), Vector3(5.5, y + 4.1, z), 0.24, SeaShapes.RIG_ORANGE if z > 4.0 else GRAY, 10)
	# 시추관이 지나는 자리와 진흙 탱크
	s.box(Vector3(8.0, 1.0, 2.6), Vector3(-12.0, y + 0.5, -5.0), FacilityShapes.STEEL)
	for x: float in [-14.7, -12.0, -9.3]:
		PlantShapes.pipe(s, Vector3(x, y, -5.0), Vector3(x, MAIN, -5.0), 0.36, SeaShapes.RIG_YELLOW, 12)
		PlaceShapes._solid(s, Vector3(0.7, 4.4, 0.7), Vector3(x, y + 2.2, -5.0))
	for e: Array in [[13.0, -8.0], [17.0, -8.0]]:
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(e[0], y, e[1])), 1.6, 3.4, 20, HULL)
		PlaceShapes._solid(s, Vector3(2.7, 3.4, 2.7), Vector3(e[0], y + 1.7, e[1]))
	s.box(Vector3(2.4, 2.4, 6.0), Vector3(-1.5, y + 1.2, -6.6), "container_red")
	s.box(Vector3(1.6, 1.2, 1.6), Vector3(6.4, y + 0.6, -4.0), "planks")
	s.box(Vector3(1.6, 1.2, 1.6), Vector3(-17.8, y + 0.6, -0.6), "planks")
	for p: Vector3 in [Vector3(-16, 0, 0.6), Vector3(0, 0, 0.4), Vector3(4.0, 0, -10.0), Vector3(-12, 0, -10.5), Vector3(0.0, 0, 11.0)]:
		s.nodes.append({"kind": "lamp", "pos": p + Vector3.UP * (y + 4.2), "mode": "always", "range": 11.0, "color": "#cfe2ff"})
	s.loot("fuel_crate", -18.6, -11.4, 0.0, 1.0, y)
	s.loot("crate", -16.2, -11.6, 12.0, 1.0, y)
	s.loot("electric_cabinet", 9.0, -12.2, 0.0, 1.0, y)
	s.loot("electric_cabinet", 10.4, -12.2, 0.0, 1.0, y)
	s.loot("cooler", 18.4, 11.6, -90.0, 1.0, y)
	# 뒤쪽 바깥 계단: 위 갑판으로
	s.box(Vector3(2.9, 0.3, 2.3), Vector3(5.25, y - 0.15, -14.1), FacilityShapes.STEEL)
	SeaShapes._rail(s, Vector3(6.65, y, -13.0), Vector3(6.65, y, -15.2), yel)
	SeaShapes._rail(s, Vector3(6.65, y, -15.2), Vector3(4.0, y, -15.2), yel)
	var top := MineShapes._stairs(s, Vector3(4.0, y, -14.2), -1.0, MAIN - y)
	s.box(Vector3(2.5, 0.3, 2.3), Vector3(top - 1.25, MAIN - 0.15, -14.1), FacilityShapes.STEEL)
	SeaShapes._rail(s, Vector3(top - 2.45, MAIN, -13.0), Vector3(top - 2.45, MAIN, -15.2), yel)
	SeaShapes._rail(s, Vector3(top - 2.45, MAIN, -15.2), Vector3(top - 0.1, MAIN, -15.2), yel)


static func _main_deck(s: FacilityShapes) -> void:
	var y := MAIN
	var yel := SeaShapes.RIG_YELLOW
	_deck(s, -MX, MX, -13.0, 14.0, y, 11)
	SeaShapes._rail(s, Vector3(-MX, y, 13.9), Vector3(MX, y, 13.9), yel)
	SeaShapes._rail(s, Vector3(-MX, y, -12.9), Vector3(-4.5, y, -12.9), yel)
	SeaShapes._rail(s, Vector3(-1.9, y, -12.9), Vector3(MX, y, -12.9), yel)
	for e: float in [-1.0, 1.0]:
		SeaShapes._rail(s, Vector3(e * (MX - 0.1), y, -13.0), Vector3(e * (MX - 0.1), y, 14.0), yel)
	SeaShapes._derrick(s, Vector3(-13.5, y, -5.0))
	SeaShapes._rig_cabin(s, Vector3(-2.0, y, 7.6), 10.0, 7.0, 3.1)
	# 엄폐가 되는 짐들
	s.box(Vector3(6.0, 2.4, 2.4), Vector3(-15.4, y + 1.2, 10.6), "container_green")
	s.box(Vector3(2.4, 2.4, 6.0), Vector3(-19.4, y + 1.2, 2.6), "container_red")
	s.box(Vector3(6.0, 2.4, 2.4), Vector3(-2.6, y + 1.2, -4.2), "container_blue")
	s.box(Vector3(1.8, 1.2, 1.8), Vector3(4.6, y + 0.6, -7.8), "planks")
	s.box(Vector3(3.2, 1.2, 1.5), Vector3(9.4, y + 0.6, 6.4), "planks")
	s.box(Vector3(1.7, 1.2, 1.7), Vector3(-9.4, y + 0.6, 1.2), "planks")
	for e: Array in [[12.6, 11.8], [13.4, 11.4], [12.9, 12.6]]:
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(e[0], y, e[1])), 0.32, 0.92, 12, SeaShapes.RIG_ORANGE)
		PlaceShapes._solid(s, Vector3(0.55, 0.92, 0.55), Vector3(e[0], y + 0.46, e[1]))
	for k in 5:  # 시추관 묶음
		var up := 0.36 if k > 2 else 0.0
		PlantShapes.pipe(s, Vector3(-19.6, y + 0.22 + up, -10.8 + k * 0.42 - (1.05 if k > 2 else 0.0)), Vector3(-9.0, y + 0.22 + up, -10.8 + k * 0.42 - (1.05 if k > 2 else 0.0)), 0.2, FacilityShapes.RUST.lightened(0.1), 10)
	PlaceShapes._solid(s, Vector3(10.6, 0.75, 1.3), Vector3(-14.3, y + 0.37, -10.4))
	# 난간 밖으로 뻗은 불꽃 굴뚝
	MineShapes._truss(s, Vector3(-MX, y - 0.4, 12.6), Vector3(-MX - 13.0, y + 6.0, 12.6), 0.5, 1.0, 7, yel.darkened(0.2), 0.16)
	PlantShapes.pipe(s, Vector3(-MX, y + 0.2, 12.6), Vector3(-MX - 13.6, y + 7.0, 12.6), 0.16, FacilityShapes.RUST, 8)
	for p: Vector3 in [Vector3(-8.6, 4.2, -11.8), Vector3(6.4, 4.2, 13.4), Vector3(-20.6, 4.2, 13.0)]:  # 갑판 등 기둥
		s.box(Vector3(0.14, 4.2, 0.14), p + Vector3(0, y - 2.1, 0), FacilityShapes.FRAME)
		s.nodes.append({"kind": "lamp", "pos": p + Vector3(0, y - 0.1, 0), "mode": "always", "range": 14.0, "color": "#ffe9c4"})
	s.loot("parts_crate", -19.6, 7.6, 90.0, 1.0, y)
	s.loot("ammo_crate", 7.0, -11.8, 0.0, 1.0, y)
	s.loot("parts_crate", 19.8, 6.0, -90.0, 1.0, y)
	s.loot("fuel_crate", 20.2, 2.8, -90.0, 1.0, y)


## 대기실: 헬기장 밑의 닫힌 방. 상자의 경보가 울리면 셔터가 올라가고 지원 병력이 나온다.
static func _barracks(s: FacilityShapes) -> void:
	var y := MAIN
	var at := Vector3(15.2, y, -8.8)
	s.wall(at + Vector3(0, 0, 3.6), true, 10.0, 3.5, [[-1.3, 1.3, 0.0, 2.5]], "container_green")
	s.wall(at + Vector3(0, 0, -3.6), true, 10.0, 3.5, [], "container_green")
	for e: float in [-1.0, 1.0]:
		s.wall(at + Vector3(e * 4.89, 0, 0), false, 7.0, 3.5, [], "container_green")
	s.door_trim(at + Vector3(0, 0, 3.6), Vector3.BACK, 2.6, 2.5, SeaShapes.RIG_ORANGE)
	s.nodes.append({"kind": "crew_shutter", "pos": at + Vector3(0, 0, 3.6), "size": Vector3(2.6, 2.5, 0.1)})
	s.nodes.append({"kind": "lamp", "pos": at + Vector3(0, 3.3, 0), "mode": "always", "range": 8.0, "color": "#ffd0a0"})
	for x: float in [-3.6, 3.6]:
		s._bunk(at + Vector3(x, 0, -1.6), false)
	s.loot("army_locker", at.x - 1.4, at.z - 3.1, 0.0, 1.0, y)
	s.loot("army_locker", at.x, at.z - 3.1, 0.0, 1.0, y)
	s.loot("med_crate", at.x + 1.6, at.z - 3.0, 0.0, 1.0, y)


static func _helipad(s: FacilityShapes) -> void:
	var y := PAD
	var yel := SeaShapes.RIG_YELLOW
	var x0 := 8.6
	var x1 := MX
	var z0 := -13.6
	var z1 := -1.2
	s.box(Vector3(x1 - x0, 0.3, z1 - z0), Vector3((x0 + x1) * 0.5, y - 0.15, (z0 + z1) * 0.5), FacilityShapes.STEEL)
	for x: float in [x0 + 0.4, x1 - 0.4]:
		for z: float in [z0 + 1.0, z1 - 0.3]:
			s.box(Vector3(0.36, y - MAIN - 0.3, 0.36), Vector3(x, (y + MAIN) * 0.5 - 0.15, z), FacilityShapes.FRAME)
	for k in 5:
		s.deco(Vector3(x1 - x0 - 0.2, 0.32, 0.2), Vector3((x0 + x1) * 0.5, y - 0.44, lerpf(z0 + 0.4, z1 - 0.4, k / 4.0)), FacilityShapes.RUST)
	# 바닥 표시: 원과 H
	var c := Vector3(CRATE.x, y + 0.012, CRATE.z)
	for k in 28:
		var a := TAU * k / 28.0
		s.deco(Vector3(1.0, 0.02, 0.26), c + Vector3(cos(a) * 4.3, 0, sin(a) * 4.3), yel, Basis(Vector3.UP, -a + PI * 0.5))
	for x: float in [-1.5, 1.5]:
		s.deco(Vector3(0.42, 0.02, 3.8), c + Vector3(x, 0.002, 0), PlaceShapes.PAINT_WHITE)
	s.deco(Vector3(3.0, 0.02, 0.42), c + Vector3(0, 0.002, 0), PlaceShapes.PAINT_WHITE)
	SeaShapes._rail(s, Vector3(x0, y, z0 + 0.1), Vector3(x1, y, z0 + 0.1), yel)
	for e: Array in [[x0 + 0.1], [x1 - 0.1]]:
		SeaShapes._rail(s, Vector3(e[0], y, z0), Vector3(e[0], y, z1), yel)
	for e: Array in [[x0, 12.4], [14.9, x1]]:
		SeaShapes._rail(s, Vector3(e[0], y, z1 - 0.1), Vector3(e[1], y, z1 - 0.1), yel)
	for x: float in [x0 + 0.3, x1 - 0.3]:
		for z: float in [z0 + 0.3, z1 - 0.3]:
			s.nodes.append({"kind": "beacon", "pos": Vector3(x, y + 1.3, z)})
	var top := MineShapes._stairs(s, Vector3(7.4, MAIN, 0.0), 1.0, y - MAIN)
	s.box(Vector3(2.5, 0.3, 2.3), Vector3(top + 1.25, y - 0.15, -0.1), FacilityShapes.STEEL)
	SeaShapes._rail(s, Vector3(top + 0.1, y, 1.0), Vector3(top + 2.45, y, 1.0), yel)
	SeaShapes._rail(s, Vector3(top + 2.45, y, 1.0), Vector3(top + 2.45, y, -1.2), yel)
	for e: Array in [[10.2, -11.8], [19.8, -11.6], [10.4, -3.2], [19.6, -3.0]]:  # 상자 둘레의 낮은 엄폐물
		s.box(Vector3(1.6, 1.1, 1.2), Vector3(e[0], y + 0.55, e[1]), "planks")


static func _crane(s: FacilityShapes, at: Vector3) -> void:
	PlantShapes.pipe(s, at, at + Vector3.UP * 5.6, 0.9, SeaShapes.RIG_YELLOW, 16)
	PlaceShapes._solid(s, Vector3(1.6, 5.6, 1.6), at + Vector3.UP * 2.8)
	s.box(Vector3(2.6, 2.2, 3.4), at + Vector3(0, 6.7, 0), FacilityShapes.METAL)
	s.deco(Vector3(1.6, 1.0, 0.05), at + Vector3(0, 7.0, 1.73), BuildingGen.GLASS)
	MineShapes._truss(s, at + Vector3(-0.8, 6.6, 0), at + Vector3(-20.0, 14.5, 2.0), 0.7, 1.2, 10, SeaShapes.RIG_ORANGE, 0.18)
	s._beam(at + Vector3(0.6, 7.8, 0), at + Vector3(1.4, 12.6, 0), 0.24, SeaShapes.RIG_YELLOW)
	s._beam(at + Vector3(1.4, 12.6, 0), at + Vector3(-19.6, 15.6, 2.0), 0.07, FacilityShapes.DARK)
	s._beam(at + Vector3(-19.8, 14.4, 2.0), at + Vector3(-19.8, 7.4, 2.0), 0.06, FacilityShapes.DARK)
	s.deco(Vector3(0.5, 0.7, 0.4), at + Vector3(-19.8, 7.1, 2.0), SeaShapes.RIG_YELLOW)
	s.nodes.append({"kind": "beacon", "pos": at + Vector3(-20.0, 16.0, 2.0)})
