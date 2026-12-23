## 바닷가와 앞바다 볼거리의 건물 모양(순수 계산, FacilityShapes가 부름): 포구 헛간·선착장·밀수꾼 오두막과 화물·조난자의 움막·해상 시추대.
## 형식과 기본 조각은 FacilityShapes와 같다. +Z = 바다 쪽. 시추대의 원점은 바다 밑바닥이다(수면이 RIG_SEA 높이).
class_name SeaShapes
extends RefCounted

const D := FacilityShapes.DETAIL
const RIG_SEA := 13.0
const RIG_LANDING := 13.9
const RIG_DECK := 19.0
const RIG_ORANGE := Color(0.70, 0.31, 0.12)
const RIG_YELLOW := Color(0.74, 0.58, 0.16)
const TARP := Color(0.22, 0.34, 0.40)


## 모르는 종류면 false.
static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"boat_house": _boat_house(s)
		"fish_pier": _fish_pier(s)
		"smuggler_hut": _smuggler_hut(s)
		"smuggler_cargo": _smuggler_cargo(s)
		"castaway_camp": _castaway_camp(s)
		"sea_rig": _sea_rig(s)
		_: return false
	return true


## 둥근 말뚝(부딪히는 몸은 네모).
static func _pile(s: FacilityShapes, x: float, z: float, y0: float, y1: float, r: float, color: Color) -> void:
	PlantShapes.pipe(s, Vector3(x, y0, z), Vector3(x, y1, z), r, color, 8)
	PlaceShapes._solid(s, Vector3(r * 1.8, y1 - y0, r * 1.8), Vector3(x, (y0 + y1) * 0.5, z))


## 난간: a에서 b까지(같은 높이). 넘어갈 수 없는 낮은 벽.
static func _rail(s: FacilityShapes, a: Vector3, b: Vector3, color: Color) -> void:
	var d := b - a
	var n := maxi(1, roundi(d.length() / 1.8))
	for u: float in [0.55, 1.08]:
		s._beam(a + Vector3.UP * u, b + Vector3.UP * u, 0.06, color)
	for i in n + 1:
		s._beam(a + d * i / n, a + d * i / n + Vector3.UP * 1.1, 0.06, color)
	PlaceShapes._solid(s, Vector3(d.length(), 1.1, 0.1), (a + b) * 0.5 + Vector3.UP * 0.55, Basis(Vector3.UP, -atan2(d.z, d.x)))


# ---------------------------------------------------------------- 포구

static func _boat_house(s: FacilityShapes) -> void:
	var w := 7.6
	var d := 6.0
	var h := 2.9
	PlaceShapes._room(s, w, d, h, 2.4, [[-3.3, -1.7]], "shed_planks")
	s._gable_roof(w, d, h, 24.0, FacilityShapes.METAL, "shed_planks")
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(0, h - 0.18, d * 0.5 + 0.16), "text": "포구", "size": 0.4, "fit": 3.0})
	# 손질대와 널어 둔 그물
	s.box(Vector3(2.4, 0.08, 0.8), Vector3(-2.3, 0.92, -2.3), "planks")
	for x: float in [-3.3, -1.3]:
		s.deco(Vector3(0.09, 0.9, 0.7), Vector3(x, 0.45, -2.3), FacilityShapes.WOOD)
	PlaceShapes._solid(s, Vector3(2.4, 0.9, 0.8), Vector3(-2.3, 0.45, -2.3))
	for k in 9:
		s._beam(Vector3(w * 0.5 + 0.12, 2.3, -2.4 + k * 0.5), Vector3(w * 0.5 + 0.2, 0.9 + absf(sin(k * 1.7)) * 0.3, -2.2 + k * 0.5), 0.025, Color(0.32, 0.42, 0.36))
	for k in 4:
		s._beam(Vector3(w * 0.5 + 0.14, 2.2 - k * 0.32, -2.4), Vector3(w * 0.5 + 0.16, 2.2 - k * 0.32, 1.7), 0.02, Color(0.32, 0.42, 0.36))
	for e: Array in [[2.9, 0.18, 2.62, 0.0], [3.2, 0.5, 2.45, 0.5]]:  # 문 옆에 쌓인 구명 튜브색 부표
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(e[0], e[1], 3.3)), 0.24, 0.2, 10, [Color(0.75, 0.28, 0.14), Color(0.82, 0.8, 0.74)][int(e[3] > 0.0)])
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, h - 0.3, -0.4), "mode": "always", "range": 7.0, "color": "#ffd9a0"})
	s.loot("tackle_box", -2.9, -2.3, 0.0, 1.0, 0.98)
	s.loot("shelf", 1.4, -2.55, 0.0)
	s.loot("toolbox", 3.0, -2.2, -20.0)
	s.loot("cooler", 3.1, 0.4, -90.0)
	s.loot("wardrobe", -3.3, 0.9, 90.0, 0.8)


static func _fish_pier(s: FacilityShapes) -> void:
	var half := 10.0
	var hw := 1.3
	# 상판: 널을 가로로(밟는 몸은 한 장)
	PlaceShapes._solid(s, Vector3(hw * 2.0, 0.2, half * 2.0), Vector3(0, 0.0, 0))
	var n := 50
	for k in n:
		if s.rng.randf() < 0.04:
			continue
		var z := -half + (k + 0.5) * half * 2.0 / n
		s.deco(Vector3(hw * 2.0 + s.rng.randf_range(-0.08, 0.12), 0.07, 0.36), Vector3(s.rng.randf_range(-0.04, 0.04), 0.07, z), FacilityShapes.WOOD.lightened(s.rng.randf() * 0.12).darkened(s.rng.randf() * 0.2))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.16, 0.22, half * 2.0), Vector3(e * (hw - 0.2), -0.1, 0), FacilityShapes.WOOD.darkened(0.35))
		for k in 5:
			_pile(s, e * (hw - 0.02), -half + 2.2 + k * 4.3, -4.6, 0.75 if k % 2 == 0 else 0.2, 0.14, FacilityShapes.WOOD.darkened(0.45))
	# 끝의 넓은 자리
	s.nodes.append({"kind": "ladder", "pos": Vector3(0, 0.1, half + 0.55), "height": 3.3})
	s.nodes.append({"kind": "lamp", "pos": Vector3(-1.1, 2.2, half - 0.5), "mode": "always", "range": 9.0, "color": "#ffd9a0"})
	s.deco(Vector3(0.1, 2.3, 0.1), Vector3(-1.2, 1.1, half - 0.5), FacilityShapes.WOOD.darkened(0.3))
	s.loot("crate", 0.75, half - 6.4, 86.0, 0.8, 0.1)
	s.loot("tackle_box", -0.9, half - 2.2, 95.0, 0.8, 0.1)


# ---------------------------------------------------------------- 밀수꾼의 섬

static func _smuggler_hut(s: FacilityShapes) -> void:
	var w := 6.4
	var d := 5.2
	var h := 2.7
	PlaceShapes._room(s, w, d, h, 2.0, [[1.5, 2.7]], "shed_planks")
	s._gable_roof(w, d, h, 20.0, FacilityShapes.METAL, "shed_planks")
	# 탁자와 지도, 매달린 등
	s.box(Vector3(1.5, 0.08, 0.9), Vector3(0.4, 0.78, -0.5), "planks")
	PlaceShapes._solid(s, Vector3(1.4, 0.76, 0.8), Vector3(0.4, 0.38, -0.5))
	for x: float in [-0.25, 1.05]:
		for z: float in [-0.85, -0.15]:
			s.deco(Vector3(0.08, 0.76, 0.08), Vector3(x, 0.38, z), FacilityShapes.WOOD)
	s.deco(Vector3(0.8, 0.012, 0.55), Vector3(0.35, 0.83, -0.48), Color(0.72, 0.66, 0.5), Basis(Vector3.UP, 0.2))
	s.nodes.append({"kind": "lamp", "pos": Vector3(0.4, h - 0.35, -0.5), "mode": "always", "range": 6.0, "color": "#ffcf8a"})
	s.loot("weapon_rack", -1.5, -2.15, 0.0)
	s.loot("office_safe", 2.6, -2.0, 0.0)
	s.loot("ammo_crate", 1.2, -2.05, 5.0)
	s.loot("medcabinet", -2.95, 0.4, 90.0, 0.8)


static func _smuggler_cargo(s: FacilityShapes) -> void:
	# 천막 아래 쌓아 둔 화물
	for x: float in [-3.0, 3.0]:
		for z: float in [-2.0, 2.0]:
			s.box(Vector3(0.1, 2.3 if z > 0.0 else 1.7, 0.1), Vector3(x, 1.15 if z > 0.0 else 0.85, z), "planks")
	s.box(Vector3(6.4, 0.05, 4.25), Vector3(0, 2.02, 0), D, false, TARP, Basis(Vector3.RIGHT, -0.148))
	s.box(Vector3(1.7, 1.1, 1.3), Vector3(-1.9, 0.55, -1.0), "planks")
	s.box(Vector3(1.2, 0.8, 1.1), Vector3(-1.8, 1.5 - 0.0, -1.05), "planks", true, Color.WHITE, Basis(Vector3.UP, 0.2))
	s.box(Vector3(1.5, 0.9, 1.2), Vector3(0.0, 0.45, -1.1), "planks", true, Color.WHITE, Basis(Vector3.UP, -0.12))
	for e: Array in [[2.4, 0.3], [2.4, 1.0]]:
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(e[0], 0.0, e[1])), 0.3, 0.88, 12, [Color(0.5, 0.2, 0.14), Color(0.22, 0.34, 0.4)][int(e[1] > 0.5)])
		PlaceShapes._solid(s, Vector3(0.5, 0.88, 0.5), Vector3(e[0], 0.44, e[1]))
	s.loot("parts_crate", 1.9, -1.2, 0.0)
	s.loot("crate", -0.4, 0.9, 20.0)
	s.loot("backpack", -2.4, 0.6, 50.0)


# ---------------------------------------------------------------- 조난자의 섬

static func _castaway_camp(s: FacilityShapes) -> void:
	# 유목과 돛천으로 만든 움막(앞이 트임)
	for x: float in [-1.7, 1.7]:
		s._beam(Vector3(x, 0.0, -0.6), Vector3(x, 2.1, -0.7), 0.13, FacilityShapes.WOOD)
		s._beam(Vector3(x, 2.0, -0.6), Vector3(x * 1.05, 0.1, -3.6), 0.11, FacilityShapes.WOOD.darkened(0.15))
	s._beam(Vector3(-2.0, 2.05, -0.7), Vector3(2.0, 2.05, -0.7), 0.12, FacilityShapes.WOOD.darkened(0.1))
	s.box(Vector3(3.9, 0.05, 3.55), Vector3(0, 1.08, -2.12), D, true, Color(0.68, 0.65, 0.56), Basis(Vector3.RIGHT, -0.578))
	s.deco(Vector3(1.9, 0.12, 0.9), Vector3(-0.6, 0.07, -1.5), FacilityShapes.MATTRESS.darkened(0.2), Basis(Vector3.UP, 0.05))
	# 불 피운 자리
	for k in 8:
		var a := TAU * k / 8.0
		s.deco(Vector3(0.28, 0.22, 0.24), Vector3(cos(a) * 0.58, 0.06, sin(a) * 0.58 + 1.7), Color(0.42, 0.41, 0.39).darkened(s.rng.randf() * 0.2), Basis(Vector3.UP, -a))
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 0.0, 1.7)), 0.48, 0.05, 10, PlaceShapes.SOOT)
	# 높이 세운 깃발(멀리서 보이는 표시)
	s.box(Vector3(0.12, 5.4, 0.12), Vector3(3.6, 2.7, -2.2), "planks")
	s.deco(Vector3(1.5, 0.9, 0.03), Vector3(4.35, 4.85, -2.2), Color(0.72, 0.24, 0.14), Basis(Vector3.UP, 0.1))
	# 돌로 놓은 구조 글자(SOS)
	var letters := {-1.7: [[0, 0], [1, 0], [2, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 3], [0, 4], [1, 4], [2, 4]], 0.0: [[0, 0], [1, 0], [2, 0], [0, 1], [2, 1], [0, 2], [2, 2], [0, 3], [2, 3], [0, 4], [1, 4], [2, 4]], 1.7: [[0, 0], [1, 0], [2, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 3], [0, 4], [1, 4], [2, 4]]}
	for x0: float in letters:
		for p: Array in letters[x0]:
			s.deco(Vector3(0.3, 0.18, 0.28), Vector3(x0 - 0.42 + p[0] * 0.42, 0.05, 3.1 + p[1] * 0.38), Color(0.66, 0.65, 0.61).darkened(s.rng.randf() * 0.15), Basis(Vector3.UP, s.rng.randf()))
	s.loot("castaway_chest", 1.0, -1.7, -14.0)
	s.loot("backpack", -1.8, 0.5, 40.0)
	s.loot("crate", -3.4, -1.4, 65.0, 0.7)


# ---------------------------------------------------------------- 해상 시추대

static func _sea_rig(s: FacilityShapes) -> void:
	var hx := 14.0
	var z0 := -11.0
	var z1 := 8.0
	var y := RIG_DECK
	# 다리와 버팀대
	for x: float in [-11.0, 11.0]:
		for z: float in [-8.0, 6.0]:
			PlantShapes.pipe(s, Vector3(x, -0.5, z), Vector3(x, y - 0.3, z), 0.75, RIG_YELLOW.darkened(0.25), 14)
			PlantShapes.pipe(s, Vector3(x, RIG_SEA - 1.6, z), Vector3(x, RIG_SEA + 1.0, z), 0.79, FacilityShapes.RUST.darkened(0.2), 14)
			PlaceShapes._solid(s, Vector3(1.35, y, 1.35), Vector3(x, y * 0.5 - 0.3, z))
		s._beam(Vector3(x, RIG_SEA + 1.4, -8), Vector3(x, y - 0.6, 6), 0.3, RIG_YELLOW.darkened(0.3))
		s._beam(Vector3(x, RIG_SEA + 1.4, 6), Vector3(x, y - 0.6, -8), 0.3, RIG_YELLOW.darkened(0.3))
	s._beam(Vector3(-11, RIG_SEA + 1.4, -8), Vector3(11, y - 0.6, -8), 0.3, RIG_YELLOW.darkened(0.3))
	s._beam(Vector3(11, RIG_SEA + 1.4, -8), Vector3(-11, y - 0.6, -8), 0.3, RIG_YELLOW.darkened(0.3))
	PlantShapes.pipe(s, Vector3(8.0, 0, -4.5), Vector3(8.0, y, -4.5), 0.3, FacilityShapes.DARK, 10)  # 시추관
	# 갑판
	s.box(Vector3(hx * 2.0, 0.4, z1 - z0), Vector3(0, y - 0.2, (z0 + z1) * 0.5), FacilityShapes.STEEL)
	for x in 8:
		s.deco(Vector3(0.24, 0.5, z1 - z0 - 0.4), Vector3(-hx + 1.0 + x * (hx * 2.0 - 2.0) / 7.0, y - 0.62, (z0 + z1) * 0.5), FacilityShapes.RUST)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.12, 0.55, z1 - z0 + 0.1), Vector3(e * (hx + 0.03), y - 0.25, (z0 + z1) * 0.5), RIG_ORANGE)
	for z: float in [z0 - 0.03, z1 + 0.03]:
		s.deco(Vector3(hx * 2.0 + 0.1, 0.55, 0.12), Vector3(0, y - 0.25, z), RIG_ORANGE)
	# 배를 대는 발판, 갑판까지 오르는 비탈 계단
	var ly := RIG_LANDING
	var out := 11.5
	s.box(Vector3(9.0, 0.3, 3.2), Vector3(-6.5, ly - 0.15, out - 1.6), FacilityShapes.STEEL)
	for x: float in [-10.6, -2.4]:
		_pile(s, x, out - 1.6, RIG_SEA - 4.0, ly - 0.2, 0.2, FacilityShapes.RUST)
	for k in 4:  # 배가 스치는 고무 뭉치
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(-9.6 + k * 2.1, ly - 0.45, out - 0.1)), 0.38, 0.2, 12, FacilityShapes.DARK)
	var p0 := Vector3(-3.0, ly, 9.25)
	var p1 := Vector3(6.4, y, 9.25)
	var run := p1 - p0
	s.box(Vector3(run.length() + 0.1, 0.16, 1.7), (p0 + p1) * 0.5 - Vector3.UP * 0.09, FacilityShapes.STEEL, true, Color.WHITE, Basis(Vector3.BACK, atan2(run.y, run.x)))
	for e: float in [-0.85, 0.85]:
		var a := p0 + Vector3(0.8, 0, e)
		var b := p1 + Vector3(0, 0, e)
		for u: float in [0.55, 1.08]:
			s._beam(a + Vector3.UP * (u + 0.45), b + Vector3.UP * u, 0.06, RIG_YELLOW)
		for i in 6:
			var q := p0.lerp(p1, (i + 1) / 6.0) + Vector3(0, 0, e)
			s._beam(q, q + Vector3.UP * 1.1, 0.06, RIG_YELLOW)
		PlaceShapes._solid(s, Vector3(run.length() - 0.6, 1.1, 0.08), (p0 + p1) * 0.5 + Vector3(0.2, 0.62, e), Basis(Vector3.BACK, atan2(run.y, run.x)))
	s.box(Vector3(2.6, 0.3, 2.3), Vector3(7.6, y - 0.15, 9.15), FacilityShapes.STEEL)
	_rail(s, Vector3(6.6, y, 10.3), Vector3(8.9, y, 10.3), RIG_YELLOW)
	_rail(s, Vector3(8.85, y, 10.3), Vector3(8.85, y, 8.0), RIG_YELLOW)
	s.nodes.append({"kind": "ladder", "pos": Vector3(-8.4, ly, out + 0.55), "height": 4.0})
	_rail(s, Vector3(-10.95, ly, out - 0.1), Vector3(-10.95, ly, out - 3.1), RIG_YELLOW)
	# 갑판 난간(계단이 닿는 곳만 비움)
	_rail(s, Vector3(-hx, y, z1 - 0.1), Vector3(6.4, y, z1 - 0.1), RIG_YELLOW)
	_rail(s, Vector3(8.8, y, z1 - 0.1), Vector3(hx, y, z1 - 0.1), RIG_YELLOW)
	_rail(s, Vector3(-hx, y, z0 + 0.1), Vector3(hx, y, z0 + 0.1), RIG_YELLOW)
	for e: float in [-1.0, 1.0]:
		_rail(s, Vector3(e * (hx - 0.1), y, z0), Vector3(e * (hx - 0.1), y, z1), RIG_YELLOW)
	_rig_cabin(s, Vector3(-8.0, y, -6.4), 10.0, 7.0, 3.1)
	_derrick(s, Vector3(8.0, y, -4.5))
	# 엄폐가 되는 짐들
	s.box(Vector3(2.2, 2.2, 5.0), Vector3(-11.6, y + 1.1, 3.6), "container_red")
	s.box(Vector3(4.6, 1.2, 1.6), Vector3(2.4, y + 0.6, 3.4), "planks")
	s.box(Vector3(1.6, 1.3, 1.6), Vector3(11.4, y + 0.65, 5.6), "planks")
	for k in 3:
		PlantShapes.pipe(s, Vector3(-6.6, y + 0.2 + (0.33 if k == 2 else 0.0), 5.6 + k * 0.38 - (0.57 if k == 2 else 0.0)), Vector3(-1.4, y + 0.2 + (0.33 if k == 2 else 0.0), 5.6 + k * 0.38 - (0.57 if k == 2 else 0.0)), 0.19, FacilityShapes.RUST.lightened(0.1), 10)
	PlaceShapes._solid(s, Vector3(5.2, 0.7, 0.8), Vector3(-4.0, y + 0.35, 5.8))
	for e: Array in [[12.6, 0.4], [12.6, 1.2], [11.9, 0.8]]:
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(e[0], y, e[1])), 0.32, 0.92, 12, RIG_ORANGE)
		PlaceShapes._solid(s, Vector3(0.55, 0.92, 0.55), Vector3(e[0], y + 0.46, e[1]))
	s.loot("parts_crate", 2.4, 1.4, 0.0, 1.0, y)
	s.loot("parts_crate", 12.4, -10.0, -90.0, 1.0, y)
	s.loot("ammo_crate", -9.6, 6.6, 0.0, 1.0, y)
	s.loot("fuel_crate", 11.2, 3.0, 90.0, 1.0, y)
	s.loot("tackle_box", -9.8, 9.2, 10.0, 0.8, ly)


## 갑판 위의 관제실: 앞에 문, 옥상에 송신탑.
static func _rig_cabin(s: FacilityShapes, at: Vector3, w: float, d: float, h: float) -> void:
	var t := FacilityShapes.T
	s.box(Vector3(w - 0.3, 0.06, d - 0.3), at + Vector3.UP * 0.02, FacilityShapes.LAB_FLOOR, false)
	s.wall(at + Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-1.1, 1.1, 0.0, 2.3], [-4.2, -2.0, 1.0, 2.1], [2.0, 4.2, 1.0, 2.1]], "container_green")
	s.wall(at + Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [], "container_green")
	for e: float in [-1.0, 1.0]:
		s.wall(at + Vector3(e * (w * 0.5 - t * 0.5), 0, 0), false, d - 2.0 * t, h, [], "container_green")
		s.window_trim(at + Vector3(e * 3.1, 1.55, d * 0.5 - t * 0.5), Vector3.BACK, 2.2, 1.1)
	s.door_trim(at + Vector3(0, 0, d * 0.5 - t * 0.5), Vector3.BACK, 2.2, 2.3, RIG_ORANGE)
	s.box(Vector3(w + 0.4, 0.22, d + 0.4), at + Vector3.UP * (h + 0.11), FacilityShapes.STEEL)
	s._beam(at + Vector3(-3.6, h, -2.0), at + Vector3(-3.6, h + 5.0, -2.0), 0.14, PlaceShapes.STEEL_GRAY)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.RIGHT, 0.9), at + Vector3(2.6, h + 1.1, -1.4)), [Vector2(0, 0), Vector2(0.6, 0.1), Vector2(1.1, 0.4)], 14, PlaceShapes.PAINT_WHITE)
	s.deco(Vector3(0.14, 1.0, 0.14), at + Vector3(2.6, h + 0.6, -1.5), PlaceShapes.STEEL_GRAY)
	# 조작대
	s.box(Vector3(4.0, 0.95, 0.7), at + Vector3(-1.2, 0.48, 0.9), D, true, FacilityShapes.DARK)
	for k in 7:
		s.deco(Vector3(0.36, 0.03, 0.3), at + Vector3(-2.8 + k * 0.53, 0.97, 0.9), [Color(0.3, 0.7, 0.35), Color(0.75, 0.5, 0.2), Color(0.3, 0.5, 0.7)][k % 3])
	s.nodes.append({"kind": "lamp", "pos": at + Vector3(0, h - 0.1, 0), "mode": "always", "range": 9.0, "color": "#cfe2ff"})
	s.loot("electric_cabinet", at.x - 3.2, at.z - 2.9, 0.0, 1.0, at.y)
	s.loot("electric_cabinet", at.x - 1.8, at.z - 2.9, 0.0, 1.0, at.y)
	s.loot("security_locker", at.x + 0.6, at.z - 2.9, 0.0, 1.0, at.y)
	s.loot("command_safe", at.x + 2.0, at.z - 2.85, 0.0, 1.0, at.y)
	s.loot("file_cabinet", at.x + 4.45, at.z - 0.4, -90.0, 1.0, at.y)
	s.loot("medcabinet", at.x - 4.6, at.z + 0.6, 90.0, 0.9, at.y)


## 철골 시추탑: 위로 갈수록 좁고 꼭대기에 붉은 등.
static func _derrick(s: FacilityShapes, at: Vector3) -> void:
	var h := 15.0
	var lo := 2.3
	var hi := 0.7
	var steps := 5
	for i in steps:
		var a := float(i) / steps
		var b := float(i + 1) / steps
		var ra := lerpf(lo, hi, a)
		var rb := lerpf(lo, hi, b)
		var c: Color = RIG_ORANGE if i % 2 == 0 else PlaceShapes.PAINT_WHITE
		for k in 4:
			var u: Vector2 = [Vector2(1, 1), Vector2(-1, 1), Vector2(-1, -1), Vector2(1, -1)][k]
			var v: Vector2 = [Vector2(1, 1), Vector2(-1, 1), Vector2(-1, -1), Vector2(1, -1)][(k + 1) % 4]
			var p := at + Vector3(u.x * ra, a * h, u.y * ra)
			s._beam(p, at + Vector3(u.x * rb, b * h, u.y * rb), 0.2, c)
			s._beam(p, at + Vector3(v.x * rb, b * h, v.y * rb), 0.09, c)
			s._beam(at + Vector3(u.x * rb, b * h, u.y * rb), at + Vector3(v.x * rb, b * h, v.y * rb), 0.12, c)
			if i == 0:
				PlaceShapes._solid(s, Vector3(0.35, 2.6, 0.35), p + Vector3.UP * 1.3)
	PlantShapes.drum(s, Transform3D(Basis(), at), 0.75, 1.5, 14, RIG_YELLOW)
	PlaceShapes._solid(s, Vector3(1.3, 1.5, 1.3), at + Vector3.UP * 0.75)
	s.nodes.append({"kind": "beacon", "pos": at + Vector3(0, h + 0.3, 0)})
