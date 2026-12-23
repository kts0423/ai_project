## 버려진 화학 공장 건물 모양(순수 계산, FacilityShapes가 부름): 합성동·정화탑·터진 구형 탱크·증류탑·배관 다리·폐수조·제독소·약품 드럼통·위험 표지.
## 형식과 기본 조각은 FacilityShapes, 둥근 모양은 PlantShapes, 계단과 난간은 MineShapes. +Z = 앞면.
class_name ChemShapes
extends RefCounted

const CONCRETE := FacilityShapes.CONCRETE
const METAL := FacilityShapes.METAL
const DARK := FacilityShapes.DARK
const RUST := FacilityShapes.RUST
const YELLOW := Color(0.72, 0.57, 0.13)
const PALE := Color(0.60, 0.61, 0.56)
const GREEN := Color(0.27, 0.38, 0.32)
const SLUDGE := Color(0.36, 0.38, 0.07)
const STAIN := Color(0.33, 0.35, 0.12)
const PIPES := [Color(0.60, 0.61, 0.56), Color(0.55, 0.45, 0.14), Color(0.29, 0.39, 0.36), Color(0.45, 0.22, 0.14), Color(0.42, 0.43, 0.42)]
const TOWER_H := 21.0
const WALK := 4.4  # 합성동 점검 통로 높이


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"reactor_hall": _reactor_hall(s)
		"scrubber": _scrubber(s)
		"leak_sphere": _leak_sphere(s)
		"distill": _distill(s)
		"pipe_rack": _pipe_rack(s)
		"sludge_pit": _sludge_pit(s)
		"decon_post": _decon_post(s)
		"chem_drums": _chem_drums(s)
		"hazard_sign": _hazard_sign(s)
		_: return false
	if type in ["scrubber", "distill", "leak_sphere"]:
		MineShapes._far_shape(s)
	return true


# ---------------------------------------------------------------- 공통 조각

## 세로로 선 탑: 둥근 머리와 이음 띠. bands = 띠 높이들.
static func _column(s: FacilityShapes, at: Vector3, r: float, h: float, color: Color, bands: Array, segs := 16) -> void:
	var xf := Transform3D(Basis(), at)
	PlantShapes.lathe(s, xf, [Vector2(r * 1.25, -0.3), Vector2(r * 1.25, 0.5), Vector2(r, 0.7), Vector2(r, h - r * 0.55), Vector2(r * 0.72, h - r * 0.18), Vector2(0.0, h)], segs, color)
	for y: float in bands:
		PlantShapes.lathe(s, xf, [Vector2(r, y), Vector2(r + 0.1, y), Vector2(r + 0.1, y + 0.18), Vector2(r, y + 0.18)], segs, color.darkened(0.35))
	PlantShapes.solid_round(s, at, r * 1.12, h)


## 탑 둘레의 점검 발판과 난간(보이기만).
static func _ring_walk(s: FacilityShapes, at: Vector3, r: float, y: float, wide := 0.9) -> void:
	var xf := Transform3D(Basis(), at)
	PlantShapes.lathe(s, xf, [Vector2(r, y), Vector2(r + wide, y), Vector2(r + wide, y + 0.1), Vector2(r, y + 0.1)], 16, FacilityShapes.FRAMECOL)
	for up: float in [0.55, 1.05]:
		PlantShapes.lathe(s, xf, [Vector2(r + wide - 0.06, y + up), Vector2(r + wide, y + up), Vector2(r + wide, y + up + 0.06), Vector2(r + wide - 0.06, y + up + 0.06)], 16, YELLOW)
	for k in 8:
		var a := TAU * k / 8.0
		s.deco(Vector3(0.05, 1.1, 0.05), at + Vector3(sin(a) * (r + wide - 0.03), y + 0.55, cos(a) * (r + wide - 0.03)), YELLOW)


## 탑 옆면을 타고 흘러내린 얼룩.
static func _streaks(s: FacilityShapes, at: Vector3, r: float, y0: float, y1: float, n: int, color: Color) -> void:
	for k in n:
		var a := s.rng.randf() * TAU
		var l := s.rng.randf_range(0.25, 0.8) * (y1 - y0)
		var out := Vector3(sin(a), 0, cos(a))
		s.deco(Vector3(s.rng.randf_range(0.12, 0.4), l, 0.03), at + out * (r + 0.01) + Vector3.UP * (y1 - l * 0.5), color.darkened(s.rng.randf() * 0.25), Basis(Vector3.UP, a))


## 바닥에 고인 약품.
static func _puddle(s: FacilityShapes, at: Vector3, r: float, color := SLUDGE) -> void:
	var xf := Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU).scaled(Vector3(1.0, 1.0, s.rng.randf_range(0.6, 0.95))), at + Vector3.UP * 0.045)
	PlantShapes.lathe(s, xf, [Vector2(r, 0.0), Vector2(r * 0.8, 0.014), Vector2(0.0, 0.016)], 13, color)


static func _drum(s: FacilityShapes, xf: Transform3D, color: Color) -> void:
	PlantShapes.drum(s, xf, 0.29, 0.88, 10, color)
	for y: float in [0.0, 0.29, 0.58, 0.85]:
		PlantShapes.lathe(s, xf, [Vector2(0.29, y), Vector2(0.31, y), Vector2(0.31, y + 0.03), Vector2(0.29, y + 0.03)], 10, color.darkened(0.3))
	s.deco(Vector3(0.24, 0.22, 0.02), xf * Vector3(0, 0.44, 0.295), YELLOW, xf.basis)
	s.deco(Vector3(0.1, 0.1, 0.02), xf * Vector3(0, 0.44, 0.302), DARK, xf.basis * Basis(Vector3.BACK, PI * 0.25))


# ---------------------------------------------------------------- 합성동

## 합성동: 반응기 넷이 선 높은 홀. 뒤쪽 점검 통로(계단) 끝에 차단기가 있고, 차단기를 올리면 앞쪽 약품 보관실의 셔터가 열린다.
static func _reactor_hall(s: FacilityShapes) -> void:
	var w := 30.0
	var d := 18.0
	var h := 9.4
	var t := 0.3
	s.slab_floor(w - 0.4, d - 0.4)
	s.wall(Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-4.0, 2.0, 0.0, 4.8]], CONCRETE, t)
	s.wall(Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [[-1.2, 1.2, 0.0, 2.4]], CONCRETE, t)
	s.wall(Vector3(-w * 0.5 + t * 0.5, 0, 0), false, d - 2.0 * t, h, [[2.6, 5.0, 0.0, 2.4]], CONCRETE, t)
	s.wall(Vector3(w * 0.5 - t * 0.5, 0, 0), false, d - 2.0 * t, h, [[-2.4, 0.0, 0.0, 2.4]], CONCRETE, t)
	for e: float in [-1.0, 1.0]:
		var o := Vector3(0, 0, e)
		s.deco(Vector3(w + 0.1, 2.0, 0.08), Vector3(0, h - 1.0, e * (d * 0.5 + 0.03)), GREEN)
		PlantShapes._ribs(s, Vector3(0, 0, e * (d * 0.5 + 0.05)), o, w, h - 2.0, h, 1.0)
		for x: float in [-9.4, 9.4]:
			PlantShapes._window_band(s, Vector3(x, 6.0, e * d * 0.5), o, 9.6, 1.8, 9)
		s.deco(Vector3(0.08, 2.0, d + 0.1), Vector3(e * (w * 0.5 + 0.03), h - 1.0, 0), GREEN)
		PlantShapes._window_band(s, Vector3(e * w * 0.5, 6.0, 0), Vector3(e, 0, 0), 12.0, 1.8, 11)
		for x: float in [-14.9, -10.0, -5.0, 5.0, 10.0, 14.9]:
			s.deco(Vector3(0.42, h - 2.0, 0.24), Vector3(x, (h - 2.0) * 0.5, e * (d * 0.5 + 0.08)), Color(0.48, 0.48, 0.42))
		for k in 9:  # 벽을 타고 내린 약품 얼룩
			s.deco(Vector3(s.rng.randf_range(0.3, 0.9), s.rng.randf_range(0.8, 2.6), 0.03), Vector3(s.rng.randf_range(-14.0, 14.0), s.rng.randf_range(3.2, 4.4), e * (d * 0.5 + 0.012)), STAIN.darkened(s.rng.randf() * 0.3))
	s.box(Vector3(w + 0.6, 0.25, d + 0.6), Vector3(0, h + 0.125, 0), METAL)
	for x: float in [-10.0, -3.4, 3.4, 10.0]:  # 지붕 환기탑
		PlantShapes.lathe(s, Transform3D(Basis(), Vector3(x, h + 0.2, -2.2)), [Vector2(0.8, 0), Vector2(0.8, 1.4), Vector2(1.25, 1.55), Vector2(1.1, 2.1), Vector2(0, 2.3)], 12, FacilityShapes.FRAMECOL.lightened(0.12))
	PlantShapes.pipe(s, Vector3(-14.0, h + 0.8, 4.4), Vector3(14.0, h + 0.8, 4.4), 0.32, PIPES[2])
	s.door_trim(Vector3(-1.0, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 6.0, 4.8, YELLOW.darkened(0.15))
	s.door_trim(Vector3(0, 0, -d * 0.5 + t * 0.5), Vector3(0, 0, -1), 2.4, 2.4, GREEN)
	IndustryShapes._sign(s, "합성동", Vector3(-1.0, 5.9, d * 0.5 + 0.12), 5.0, 1.0)
	# 반응기 넷과 위로 지나는 관
	for i in 4:
		var at := Vector3(-11.0 + i * 5.0, 0, -2.2)
		PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(0.35, 0.9), Vector2(1.55, 1.7), Vector2(1.7, 2.2), Vector2(1.7, 4.4), Vector2(1.5, 5.1), Vector2(0.5, 5.6), Vector2(0.5, 6.1), Vector2(0, 6.1)], 16, PALE.darkened(0.06 * i))
		for y: float in [2.2, 3.3, 4.3]:
			PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(1.7, y), Vector2(1.78, y), Vector2(1.78, y + 0.14), Vector2(1.7, y + 0.14)], 16, PALE.darkened(0.4))
		for k in 4:
			var a := TAU * (k + 0.5) / 4.0
			s.deco(Vector3(0.2, 2.3, 0.2), at + Vector3(sin(a) * 1.35, 1.1, cos(a) * 1.35), FacilityShapes.FRAMECOL)
		PlantShapes.solid_round(s, at, 1.75, 5.6)
		PlantShapes.pipe(s, at + Vector3(0, 6.0, 0), at + Vector3(0, 7.6, 0), 0.2, PIPES[i])
		PlantShapes.pipe(s, at + Vector3(0, 1.0, 0), at + Vector3(0, 0.3, 1.9), 0.13, PIPES[i])
		s.deco(Vector3(0.44, 0.3, 0.05), at + Vector3(0, 3.0, 1.72), DARK)
		s.deco(Vector3(0.3, 0.16, 0.05), at + Vector3(0, 3.0, 1.75), Color(0.5, 0.62, 0.3))
		_streaks(s, at, 1.7, 2.0, 4.6, 3, STAIN)
	PlantShapes.pipe(s, Vector3(-14.4, 7.6, -2.2), Vector3(14.4, 7.6, -2.2), 0.28, PIPES[1])
	_puddle(s, Vector3(-6.2, 0, 0.9), 1.5)
	_puddle(s, Vector3(3.4, 0, 0.6), 1.0)
	# 점검 통로와 계단
	var zc := -7.45
	s.box(Vector3(w - 2.0 * t, 0.16, 2.5), Vector3(0, WALK - 0.08, zc), FacilityShapes.STEEL)
	for x: float in [-13.6, -8.5, -3.4, 2.4]:
		s.box(Vector3(0.2, WALK, 0.2), Vector3(x, WALK * 0.5 - 0.08, zc + 1.1), FacilityShapes.FRAME)
	var end := MineShapes._stairs(s, Vector3(12.6, 0, -5.2), -1.0, WALK)
	s.box(Vector3(2.3, 0.16, 2.1), Vector3(end - 1.13, WALK - 0.08, -5.2), FacilityShapes.STEEL)
	s.box(Vector3(0.2, WALK, 0.2), Vector3(end - 2.1, WALK * 0.5 - 0.08, -4.4), FacilityShapes.FRAME)
	MineShapes._rail(s, [Vector3(end, WALK, -4.2), Vector3(end - 2.25, WALK, -4.2), Vector3(end - 2.25, WALK, zc + 1.22), Vector3(-w * 0.5 + t + 0.1, WALK, zc + 1.22)])
	MineShapes._rail(s, [Vector3(end + 0.05, WALK, zc + 1.22), Vector3(w * 0.5 - t - 0.1, WALK, zc + 1.22)])
	s.nodes.append({"kind": "device", "device": "breaker", "step": "breaker", "pos": Vector3(-13.2, WALK, -8.4), "yaw": 0.0})
	s.loot("chem_shelf", -9.6, -8.4, 0.0, 0.9, WALK)
	s.loot("lab_cabinet", -7.4, -8.45, 0.0, 0.8, WALK)
	s.loot("toolbox", 3.6, -8.3, 12.0, 0.8, WALK)
	s.loot("hazmat_locker", 13.4, -8.4, 0.0, 1.0, WALK)
	# 약품 보관실: 앞 오른쪽 구석, 셔터 문
	var rx := 6.0
	var rz := 2.4
	var rh := 3.2
	s.wall(Vector3(rx, 0, (rz + 8.7) * 0.5), false, 8.7 - rz, rh, [[-1.0, 1.4, 0.0, 2.4]], FacilityShapes.LAB_WALL, 0.2)
	s.wall(Vector3((rx + 14.7) * 0.5, 0, rz), true, 14.7 - rx + 0.2, rh, [[-3.2, -0.6, 1.1, 2.4], [0.6, 3.2, 1.1, 2.4]], FacilityShapes.LAB_WALL, 0.2)
	for x: float in [-1.9, 1.9]:
		s.window_trim(Vector3((rx + 14.7) * 0.5 + x, 1.75, rz), Vector3(0, 0, -1), 2.6, 1.3, true)
	PlantShapes.solid(s, Vector3(14.7 - rx, 1.3, 0.08), Vector3((rx + 14.7) * 0.5, 1.75, rz))
	s.box(Vector3(14.7 - rx + 0.2, 0.14, 8.7 - rz + 0.2), Vector3((rx + 14.7) * 0.5, rh + 0.07, (rz + 8.7) * 0.5), FacilityShapes.STEEL)
	s.door_trim(Vector3(rx, 0, (rz + 8.7) * 0.5 + 0.2), Vector3(-1, 0, 0), 2.4, 2.4, YELLOW.darkened(0.15))
	s.nodes.append({"kind": "shutter", "size": Vector3(2.4, 2.4, 0.1), "step": "breaker", "stay": true, "pos": Vector3(rx - 0.02, 0, (rz + 8.7) * 0.5 + 0.2), "yaw": PI * 0.5, "hint": "잠긴 약품 보관실: 합성동 차단기를 올려야 열립니다"})
	s.loot("chem_vault", 9.0, 8.3, 180.0)
	s.loot("chem_vault", 11.2, 8.3, 180.0)
	s.loot("hazmat_locker", 14.3, 7.2, -90.0)
	s.loot("chem_shelf", 14.3, 4.6, -90.0)
	s.loot("lab_cabinet", 8.0, 2.85, 0.0)
	s.loot("specimen_freezer", 12.6, 2.95, 0.0, 0.8)
	s.nodes.append({"kind": "lamp", "pos": Vector3(10.3, rh - 0.1, 5.5), "mode": "main", "range": 9.0, "color": "#eaffe9"})
	# 아래층의 나머지
	s.loot("chem_shelf", -14.3, 7.4, 90.0)
	s.loot("chem_shelf", -11.6, 8.3, 180.0, 0.7)
	s.loot("parts_crate", -13.2, -6.8, 60.0, 0.9)
	s.loot("electric_cabinet", -7.6, 8.35, 180.0, 0.8)
	s.loot("toolbox", 4.4, 7.4, 200.0, 0.8)
	for e: Array in [[-12.6, 1.4], [-12.0, 2.2], [4.9, 1.0]]:
		_drum(s, Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU), Vector3(e[0], 0, e[1])), [YELLOW, GREEN, RUST][s.rng.randi() % 3])
		PlantShapes.solid(s, Vector3(0.56, 0.88, 0.56), Vector3(e[0], 0.44, e[1]))
	s.nodes.append({"kind": "plant_hum", "pos": Vector3(0, 2.0, -2.0)})
	for x: float in [-9.0, 1.0]:
		s.nodes.append({"kind": "lamp", "pos": Vector3(x, 6.6, 2.0), "mode": "main", "range": 14.0, "color": "#f3ffdf"})


# ---------------------------------------------------------------- 정화탑

## 정화탑: 공기를 빨아들여 걸러 내는 큰 탑. 활성탄 투입구와 앞쪽 조작대가 있고, 도는 동안 지대의 공기가 맑아진다.
static func _scrubber(s: FacilityShapes) -> void:
	_column(s, Vector3(0, 0, -2.4), 2.7, TOWER_H - 3.0, PALE, [3.0, 6.0, 9.0, 12.0, 15.0], 20)
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(0, 0, -2.4)), [Vector2(0.95, TOWER_H - 3.6), Vector2(0.95, TOWER_H + 1.6), Vector2(1.1, TOWER_H + 1.7), Vector2(1.1, TOWER_H + 2.0), Vector2(0.8, TOWER_H + 2.0)], 14, GREEN)
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(0, 0, -2.4)), [Vector2(2.72, 9.9), Vector2(2.76, 9.9), Vector2(2.76, 11.4), Vector2(2.72, 11.4)], 20, YELLOW)
	for y: float in [7.4, 13.4]:
		_ring_walk(s, Vector3(0, 0, -2.4), 2.7, y)
	_streaks(s, Vector3(0, 0, -2.4), 2.72, 1.0, 9.0, 8, RUST)
	for k in 24:  # 사다리
		s.deco(Vector3(0.5, 0.04, 0.04), Vector3(0, 1.2 + k * 0.5, 0.42), FacilityShapes.FRAMECOL)
	for e: float in [-0.27, 0.27]:
		s.deco(Vector3(0.05, 12.4, 0.05), Vector3(e, 7.2, 0.42), FacilityShapes.FRAMECOL)
	# 활성탄 탑과 투입구
	_column(s, Vector3(5.8, 0, -2.8), 1.7, 11.5, PIPES[2].lightened(0.06), [2.6, 5.2, 7.8], 16)
	PlantShapes.pipe(s, Vector3(5.8, 11.0, -2.8), Vector3(2.0, 13.0, -2.4), 0.5, PIPES[4])
	IndustryShapes._block(s, Vector3(1.8, 1.3, 1.4), Vector3(5.8, 0.65, -0.2), FacilityShapes.FRAMECOL)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.1, 0.9, 1.5), Vector3(5.8 + e * 0.95, 1.65, -0.2), YELLOW.darkened(0.2), Basis(Vector3.BACK, -e * 0.35))
	s.nodes.append({"kind": "device", "device": "hopper", "step": "carbon", "pos": Vector3(5.8, 0, 0.9), "yaw": 0.0})
	# 송풍기: 달팽이 모양 통과 전동기, 빨아들이는 나팔
	var fan := Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(-6.0, 2.5, -3.4))
	PlantShapes.drum(s, fan, 2.2, 1.7, 20, GREEN)
	PlantShapes.lathe(s, fan, [Vector2(0.9, 1.7), Vector2(0.9, 2.3), Vector2(1.7, 3.1), Vector2(1.6, 3.1), Vector2(0.8, 2.4)], 18, PALE.darkened(0.2))
	PlantShapes.lathe(s, fan, [Vector2(0.0, 1.72), Vector2(0.88, 1.73)], 16, DARK.darkened(0.4))
	for k in 6:
		s.deco(Vector3(0.12, 0.8, 0.06), fan * Vector3(sin(k * TAU / 6.0) * 0.45, 1.8, cos(k * TAU / 6.0) * 0.45), FacilityShapes.FRAMECOL.lightened(0.2), Basis(Vector3.BACK, -k * TAU / 6.0 + PI * 0.5) * Basis(Vector3.UP, 0.4))
	s.box(Vector3(4.0, 0.5, 2.4), Vector3(-6.0, 0.15, -2.6), CONCRETE)
	PlantShapes.solid(s, Vector3(4.4, 4.7, 1.8), Vector3(-6.0, 2.35, -2.6))
	PlantShapes.solid(s, Vector3(2.4, 2.4, 1.6), Vector3(-6.0, 2.5, -1.0))
	PlantShapes.pipe(s, Vector3(-4.6, 4.1, -2.6), Vector3(-2.2, 4.1, -2.5), 0.75, GREEN.darkened(0.1), 12)
	PlantShapes.pipe(s, Vector3(-7.4, 1.2, -4.6), Vector3(-5.0, 1.2, -4.6), 0.55, PIPES[4], 12)
	PlantShapes.solid(s, Vector3(2.4, 1.7, 1.2), Vector3(-6.2, 0.85, -4.6))
	# 조작대: 지붕 있는 단
	for x: float in [-2.2, 2.2]:
		for z: float in [3.4, 6.4]:
			s.box(Vector3(0.14, 3.0, 0.14), Vector3(x, 1.5, z), FacilityShapes.FRAME)
	s.box(Vector3(5.2, 0.12, 4.0), Vector3(0, 3.1, 4.9), METAL)
	s.box(Vector3(3.0, 0.92, 0.7), Vector3(0, 0.46, 3.9), FacilityShapes.STEEL)
	s.deco(Vector3(2.8, 1.0, 0.1), Vector3(0, 1.6, 3.55), GREEN.darkened(0.1))
	for k in 4:
		s.deco(Vector3(0.4, 0.4, 0.04), Vector3(-1.05 + k * 0.7, 1.75, 3.62), FacilityShapes.WHITE)
		s.deco(Vector3(0.03, 0.18, 0.03), Vector3(-1.05 + k * 0.7, 1.8, 3.65), DARK, Basis(Vector3.BACK, s.rng.randf_range(-1.2, 1.2)))
	s.nodes.append({"kind": "device", "device": "lever", "step": "", "pos": Vector3(0.6, 0.92, 3.95), "yaw": 0.0})
	IndustryShapes._sign(s, "정화탑", Vector3(0, 3.55, 6.86), 3.4, 0.62)
	s.loot("electric_cabinet", -3.4, 4.0, 90.0, 0.9)
	s.loot("toolbox", 1.9, 5.6, -90.0, 0.8)
	s.nodes.append({"kind": "device", "device": "tray", "step": "", "pos": Vector3(3.6, 0, 4.4), "yaw": 0.0, "cans": true})
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, 2.95, 5.0), "mode": "always", "range": 9.0, "color": "#ffe9b8"})
	s.nodes.append({"kind": "beacon", "pos": Vector3(0, TOWER_H + 2.3, -2.4)})
	s.nodes.append({"kind": "smoke", "pos": Vector3(0, TOWER_H + 2.0, -2.4), "look": "steam"})
	s.nodes.append({"kind": "plant_hum", "pos": Vector3(-6.0, 2.4, -2.4)})


# ---------------------------------------------------------------- 탱크와 증류탑

static func _sphere(s: FacilityShapes, at: Vector3, r: float, color: Color) -> void:
	var rings: Array = []
	for k in 13:
		var a := PI * k / 12.0
		rings.append(Vector2(sin(a) * r, -cos(a) * r))
	PlantShapes.lathe(s, Transform3D(Basis(), at), rings, 22, color)
	PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(r, -0.16), Vector2(r + 0.12, -0.14), Vector2(r + 0.12, 0.14), Vector2(r, 0.16)], 22, color.darkened(0.4))
	for k in 8:
		var a := TAU * k / 8.0
		var foot := Vector3(at.x + sin(a) * r * 0.96, -0.2, at.z + cos(a) * r * 0.96)
		PlantShapes.pipe(s, foot, Vector3(foot.x, at.y, foot.z), 0.22, color.darkened(0.3), 8)
		var a2 := TAU * (k + 1) / 8.0
		var next := Vector3(at.x + sin(a2) * r * 0.96, 0, at.z + cos(a2) * r * 0.96)
		s._beam(Vector3(foot.x, 0.6, foot.z), Vector3(next.x, at.y - 1.6, next.z), 0.08, FacilityShapes.FRAMECOL)
		s._beam(Vector3(next.x, 0.6, next.z), Vector3(foot.x, at.y - 1.6, foot.z), 0.08, FacilityShapes.FRAMECOL)
		PlantShapes.solid(s, Vector3(0.5, at.y, 0.5), Vector3(foot.x, at.y * 0.5, foot.z))
	PlantShapes.solid_round(s, at - Vector3.UP * r * 0.72, r * 0.8, r * 1.5)
	PlantShapes.pipe(s, Vector3(at.x, 0.2, at.z), at - Vector3.UP * r * 0.95, 0.3, color.darkened(0.35))
	PlantShapes.lathe(s, Transform3D(Basis(), at + Vector3.UP * r * 0.97), [Vector2(1.1, 0), Vector2(1.1, 0.12), Vector2(0, 0.12)], 14, FacilityShapes.FRAMECOL)
	PlantShapes.lathe(s, Transform3D(Basis(), at + Vector3.UP * r * 0.97), [Vector2(1.06, 0.9), Vector2(1.12, 0.9), Vector2(1.12, 0.98), Vector2(1.06, 0.98)], 14, YELLOW)


## 구형 탱크 둘. 왼쪽 것이 터져 독한 가스가 새고, 앞의 배관에 잠금 밸브가 있다.
static func _leak_sphere(s: FacilityShapes) -> void:
	var r := 4.5
	var a := Vector3(-6.0, 7.0, -1.0)
	var b := Vector3(6.0, 7.0, -1.0)
	_sphere(s, a, r, PALE)
	_sphere(s, b, r, PALE.darkened(0.08))
	# 터진 자리: 검은 구멍과 밖으로 젖혀진 철판
	var out := Vector3(-0.25, 0.12, 1.0).normalized()
	var hole := a + out * r
	var face := Basis.looking_at(-out, Vector3.UP)
	PlantShapes.lathe(s, Transform3D(face * Basis(Vector3.RIGHT, PI * 0.5), hole - out * 0.25), [Vector2(1.55, 0.0), Vector2(1.2, 0.34), Vector2(0.0, 0.33)], 9, Color(0.05, 0.055, 0.04))
	for k in 9:
		var t := TAU * k / 9.0 + s.rng.randf_range(-0.2, 0.2)
		var side := face * Vector3(sin(t), cos(t), 0)
		s.deco(Vector3(s.rng.randf_range(0.5, 0.9), s.rng.randf_range(0.6, 1.2), 0.06), hole + side * 1.45 + out * 0.18, PALE.darkened(s.rng.randf_range(0.25, 0.5)), Basis(face.z, -t) * face * Basis(Vector3.RIGHT, s.rng.randf_range(0.4, 1.0)))
	for k in 7:  # 흘러내린 자국
		var ang := s.rng.randf_range(-0.22, 0.22) - 0.25
		for j in 5:
			var v := lerpf(0.0, -1.15, j / 4.0)
			var p := Vector3(sin(ang) * cos(v), sin(v), cos(ang) * cos(v))
			s.deco(Vector3(0.24, 1.3, 0.03), a + p * (r + 0.015), SLUDGE.darkened(0.2 + 0.05 * j), Basis(Vector3.UP, ang) * Basis(Vector3.RIGHT, -v))
	_puddle(s, Vector3(-6.4, 0, 3.6), 2.6)
	_puddle(s, Vector3(-3.4, 0, 4.6), 1.5)
	s.nodes.append({"kind": "smoke", "pos": hole + out * 0.4, "look": "leak"})
	# 배관과 밸브
	for x: float in [-6.0, 6.0]:
		PlantShapes.pipe(s, Vector3(x, 0.5, -1.0), Vector3(x, 0.5, 5.4), 0.26, PIPES[1])
	PlantShapes.pipe(s, Vector3(-6.3, 0.5, 5.4), Vector3(9.6, 0.5, 5.4), 0.3, PIPES[1])
	PlantShapes.solid(s, Vector3(16.2, 0.85, 0.7), Vector3(1.6, 0.42, 5.4))
	s.nodes.append({"kind": "device", "device": "valve", "step": "valve", "pos": Vector3(0.0, 0, 6.05), "yaw": 0.0})
	for x: float in [2.6, 7.4]:
		IndustryShapes._block(s, Vector3(0.6, 1.1, 0.6), Vector3(x, 0.55, 5.4), YELLOW.darkened(0.2))


## 증류탑: 키가 다른 기둥 셋과 철골 계단탑, 얽힌 관.
static func _distill(s: FacilityShapes) -> void:
	var cols := [[Vector3(-4.6, 0, 0), 1.55, 30.0, PALE], [Vector3(0.2, 0, -1.4), 1.25, 24.0, PALE.darkened(0.1)], [Vector3(4.2, 0, 0.6), 1.05, 17.0, PIPES[2].lightened(0.1)]]
	for c: Array in cols:
		var bands: Array = []
		for k in range(1, int(float(c[2]) / 3.2)):
			bands.append(k * 3.2)
		_column(s, c[0], c[1], c[2], c[3], bands, 14)
		var y := 7.0
		while y < float(c[2]) - 2.0:
			_ring_walk(s, c[0], c[1], y, 0.8)
			y += 6.4
		_streaks(s, c[0], float(c[1]) + 0.01, 1.0, float(c[2]) * 0.7, 6, RUST)
	PlantShapes.pipe(s, Vector3(-4.6, 29.6, 0), Vector3(-2.4, 30.6, -0.6), 0.34, PIPES[4])
	PlantShapes.pipe(s, Vector3(-2.4, 30.7, -0.6), Vector3(-2.4, 1.2, -0.6), 0.34, PIPES[4])
	PlantShapes.pipe(s, Vector3(0.2, 23.6, -1.4), Vector3(2.3, 24.2, -0.4), 0.28, PIPES[3])
	PlantShapes.pipe(s, Vector3(2.3, 24.3, -0.4), Vector3(2.3, 1.0, -0.4), 0.28, PIPES[3])
	PlantShapes.pipe(s, Vector3(4.2, 16.6, 0.6), Vector3(0.2, 14.4, -1.4), 0.24, PIPES[1])
	for x: float in [-2.4, 2.3]:
		PlantShapes.solid(s, Vector3(0.7, 4.0, 0.7), Vector3(x, 2.0, -0.5))
	# 응축기: 앞쪽에 누운 통 둘
	for e: float in [0.0, 1.0]:
		PlantShapes.pipe(s, Vector3(-3.0, 1.1 + e * 1.5, 3.4), Vector3(3.0, 1.1 + e * 1.5, 3.4), 0.62, PALE.darkened(0.15), 14)
	for x: float in [-2.2, 2.2]:
		s.deco(Vector3(0.3, 2.7, 1.1), Vector3(x, 1.3, 3.4), FacilityShapes.FRAMECOL)
	PlantShapes.solid(s, Vector3(6.2, 3.3, 1.4), Vector3(0, 1.65, 3.4))
	s.nodes.append({"kind": "beacon", "pos": Vector3(-4.6, 30.3, 0)})
	s.nodes.append({"kind": "smoke", "pos": Vector3(0.2, 24.3, -1.4), "look": "steam"})


## 배관 다리: X 방향 24m, 아래로 지나다닌다(높이 4.6m).
static func _pipe_rack(s: FacilityShapes) -> void:
	for k in 5:
		var x := -11.6 + k * 5.8
		for z: float in [-1.4, 1.4]:
			s.box(Vector3(0.26, 6.2, 0.26), Vector3(x, 3.0, z), FacilityShapes.FRAME)
		for y: float in [4.7, 6.0]:
			s.deco(Vector3(0.24, 0.3, 3.2), Vector3(x, y, 0), FacilityShapes.FRAMECOL)
		if k < 4:
			s._beam(Vector3(x, 4.7, -1.4), Vector3(x + 5.8, 6.0, -1.4), 0.09, FacilityShapes.FRAMECOL)
			s._beam(Vector3(x, 4.7, 1.4), Vector3(x + 5.8, 6.0, 1.4), 0.09, FacilityShapes.FRAMECOL)
	for e: Array in [[4.98, -1.05, 0.2, 0], [4.98, -0.45, 0.16, 1], [5.05, 0.2, 0.28, 2], [4.98, 0.95, 0.2, 4], [6.28, -0.9, 0.2, 3], [6.35, -0.1, 0.3, 0], [6.28, 0.8, 0.2, 1]]:
		PlantShapes.pipe(s, Vector3(-12.0, e[0], e[1]), Vector3(12.0, e[0], e[1]), e[2], PIPES[e[3]])
	for z: float in [-1.4, 1.4]:
		s.deco(Vector3(23.6, 0.2, 0.14), Vector3(0, 4.62, z), FacilityShapes.FRAMECOL)


# ---------------------------------------------------------------- 마당

## 폐수조: 누런 녹색 찌꺼기가 가득한 콘크리트 통. 둘레 벽이 높아 들어가지 못한다.
static func _sludge_pit(s: FacilityShapes) -> void:
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(14.0, 1.5, 0.35), Vector3(0, 0.55, e * 4.8), CONCRETE)
		s.box(Vector3(0.35, 1.5, 9.3), Vector3(e * 6.85, 0.55, 0), CONCRETE)
		MineShapes._rail(s, [Vector3(-6.85, 1.3, e * 4.8), Vector3(6.85, 1.3, e * 4.8)])
		MineShapes._rail(s, [Vector3(e * 6.85, 1.3, -4.8), Vector3(e * 6.85, 1.3, 4.8)])
	s.deco(Vector3(13.6, 0.1, 9.4), Vector3(0, 0.86, 0), SLUDGE)
	PlantShapes.solid(s, Vector3(13.6, 1.6, 9.4), Vector3(0, 0.5, 0))
	for k in 16:  # 뜬 거품과 찌꺼기
		var r := s.rng.randf_range(0.2, 0.9)
		PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU), Vector3(s.rng.randf_range(-5.8, 5.8), 0.9, s.rng.randf_range(-3.8, 3.8))), [Vector2(r, 0), Vector2(r * 0.7, 0.05), Vector2(0, 0.07)], 8, SLUDGE.lightened(s.rng.randf_range(0.05, 0.3)))
	PlantShapes.pipe(s, Vector3(-8.0, 2.3, -1.0), Vector3(-5.6, 2.1, -1.0), 0.45, RUST, 12)
	s.deco(Vector3(0.6, 1.2, 0.5), Vector3(-5.5, 1.35, -1.0), SLUDGE.lightened(0.1))
	s.box(Vector3(0.3, 2.4, 0.3), Vector3(-7.6, 1.1, -1.0), FacilityShapes.FRAME)
	s.nodes.append({"kind": "smoke", "pos": Vector3(0, 1.0, 0), "look": "fumes"})


## 제독소: 앞뒤가 트인 천막 안에 물 뿌리는 관과 방호 장비 보관함.
static func _decon_post(s: FacilityShapes) -> void:
	var w := 4.4
	var d := 6.4
	s.deco(Vector3(w, 0.05, d), Vector3(0, 0.04, 0), Color(0.62, 0.62, 0.56))
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.08, 2.3, d), Vector3(e * w * 0.5, 1.15, 0), FacilityShapes.DETAIL, true, Color(0.70, 0.67, 0.5))
		s.box(Vector3(2.5, 0.07, d + 0.3), Vector3(e * 1.13, 2.62, 0), FacilityShapes.DETAIL, true, Color(0.66, 0.42, 0.14), Basis(Vector3.BACK, -e * 0.28))
		for z: float in [-d * 0.5, 0.0, d * 0.5]:
			s.box(Vector3(0.1, 2.4, 0.1), Vector3(e * (w * 0.5 - 0.05), 1.2, z), FacilityShapes.FRAME)
	for z: float in [-1.1, 1.3]:  # 물 뿌리는 문
		for e: float in [-1.0, 1.0]:
			PlantShapes.pipe(s, Vector3(e * 1.95, 0.1, z), Vector3(e * 1.95, 2.25, z), 0.05, PIPES[2], 6)
			for y: float in [0.7, 1.3, 1.9]:
				s.deco(Vector3(0.12, 0.05, 0.05), Vector3(e * 1.88, y, z), DARK)
		PlantShapes.pipe(s, Vector3(-1.95, 2.25, z), Vector3(1.95, 2.25, z), 0.05, PIPES[2], 6)
	IndustryShapes._sign(s, "제독소", Vector3(0, 2.95, d * 0.5 + 0.12), 2.6, 0.5)
	s.loot("decon_locker", -1.75, 0.1, 90.0)
	s.loot("medcabinet", 1.95, 0.1, -90.0, 0.8)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, 2.5, 0), "mode": "always", "range": 8.0, "color": "#e9ffe0"})


## 약품 드럼통 무더기: 받침대 위에 선 것과 쓰러져 새는 것.
static func _chem_drums(s: FacilityShapes) -> void:
	var paint: Color = [YELLOW.darkened(0.1), GREEN.lightened(0.08), Color(0.24, 0.32, 0.42), RUST.lightened(0.1)][s.rng.randi() % 4]
	for x: float in [-1.0, 0.45]:
		s.box(Vector3(1.3, 0.14, 1.3), Vector3(x, 0.07, -0.3), FacilityShapes.DETAIL, false, FacilityShapes.WOOD)
		for i in 4:
			if s.rng.randf() < 0.86:
				_drum(s, Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU), Vector3(x + (i % 2 - 0.5) * 0.62, 0.14, -0.3 + (i / 2 - 0.5) * 0.62)), paint.darkened(s.rng.randf() * 0.2))
		PlantShapes.solid(s, Vector3(1.3, 1.0, 1.3), Vector3(x, 0.5, -0.3))
	for k in 1 + s.rng.randi() % 2:
		var a := s.rng.randf() * TAU
		var p := Vector3(-1.2 + k * 1.9, 0.3, 1.2)
		_drum(s, Transform3D(Basis(Vector3.UP, a) * Basis(Vector3.RIGHT, PI * 0.5), p - Basis(Vector3.UP, a) * Vector3(0, 0, 0.44)), paint)
		PlantShapes.solid(s, Vector3(0.58, 0.58, 0.88), p, a)
		_puddle(s, Vector3(p.x + 0.4, 0, p.z + 0.3), s.rng.randf_range(0.7, 1.2))


## 위험 표지: 두 기둥에 걸린 노란 판.
static func _hazard_sign(s: FacilityShapes) -> void:
	for x: float in [-0.9, 0.9]:
		s.box(Vector3(0.1, 2.5, 0.1), Vector3(x, 1.2, 0), FacilityShapes.FRAME)
	s.deco(Vector3(2.2, 1.3, 0.06), Vector3(0, 1.85, 0.04), YELLOW)
	s.deco(Vector3(2.06, 0.5, 0.02), Vector3(0, 1.5, 0.08), DARK)
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(0, 1.5, 0.1), "yaw": 0.0, "text": "독가스 위험", "size": 0.34, "fit": 1.95})
	for k in 3:  # 세모 안의 느낌표 대신 세 조각 날개
		var a := TAU * k / 3.0
		s.deco(Vector3(0.2, 0.17, 0.02), Vector3(sin(a) * 0.17, 2.16 + cos(a) * 0.17, 0.08), DARK, Basis(Vector3.BACK, -a))
	s.deco(Vector3(0.09, 0.09, 0.02), Vector3(0, 2.16, 0.085), DARK, Basis(Vector3.BACK, PI * 0.25))
