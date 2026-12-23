## 산업단지 건물 모양(순수 계산, FacilityShapes가 부름): 주조장·고로·창고·사일로·저장 탱크·컨테이너 야적장과 갠트리 크레인·화물 선로·사무동·재활용장.
## 형식과 기본 조각은 FacilityShapes, 둥근 모양은 PlantShapes, 사무동 뼈대는 CityShapes. +Z = 앞면. 하나뿐인 문은 2m 이상.
class_name IndustryShapes
extends RefCounted

const CONCRETE := FacilityShapes.CONCRETE
const METAL := FacilityShapes.METAL
const DARK := FacilityShapes.DARK
const RUST := FacilityShapes.RUST
const YELLOW := Color(0.68, 0.52, 0.14)
const IRON := Color(0.27, 0.23, 0.2)
const PALE := PlantShapes.PALE
const HOT := Color(1.0, 0.45, 0.12)
const FURNACE_H := 27.0


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"foundry": _foundry(s)
		"blast_furnace": _blast_furnace(s)
		"warehouse": _warehouse(s)
		"silos": _silos(s)
		"tank_farm": _tank_farm(s)
		"container_yard": _container_yard(s)
		"rail_yard": _rail_yard(s)
		"plant_office": _plant_office(s)
		"recycle_shed": _recycle_shed(s)
		_: return false
	return true


static func _block(s: FacilityShapes, size: Vector3, at: Vector3, c: Color, yaw := 0.0) -> void:
	s.box(size, at, FacilityShapes.DETAIL, true, c, Basis(Vector3.UP, yaw))


static func _sign(s: FacilityShapes, text: String, at: Vector3, width: float, size: float) -> void:
	s.deco(Vector3(width, size * 1.35, 0.12), at, PlantShapes.BLUE_DARK)
	s.nodes.append({"kind": "metro_sign", "pos": at + Vector3(0, 0, 0.08), "yaw": 0.0, "text": text, "size": size, "fit": width * 0.92})


## 큰 공장 지붕: 톱니 모양(한쪽은 유리창). 앞뒤로 늘어선 칸.
static func _saw_roof(s: FacilityShapes, w: float, d: float, h: float, bays: int) -> void:
	var step := w / bays
	s.box(Vector3(w + 0.5, 0.2, d + 0.5), Vector3(0, h + 0.1, 0), METAL)
	for i in bays:
		var x := -w * 0.5 + (i + 0.5) * step
		var rise := 1.7
		var tilt := Basis(Vector3.BACK, atan2(rise, step))
		s.box(Vector3(Vector2(step, rise).length(), 0.1, d + 0.3), Vector3(x, h + 0.2 + rise * 0.5, 0), METAL, true, Color.WHITE, tilt)
		var gx := x + step * 0.5
		s.deco(Vector3(0.06, rise - 0.1, d), Vector3(gx, h + 0.2 + rise * 0.5, 0), BuildingGen.GLASS.lightened(0.06))
		for k in 9:
			s.deco(Vector3(0.12, rise, 0.1), Vector3(gx + 0.02, h + 0.2 + rise * 0.5, (k / 8.0 - 0.5) * d), PlantShapes.BLUE_DARK)
		for e: float in [-1.0, 1.0]:  # 톱니 옆을 막는 세모
			var t := PackedVector3Array()
			var z := e * d * 0.5
			var ref := Vector3(x, h + 0.6, 0)
			BuildingGen._add_tri(t, Vector3(x - step * 0.5, h + 0.2, z), Vector3(gx, h + 0.2, z), Vector3(gx, h + 0.2 + rise, z), ref)
			s.tris.append([METAL, t, Color.WHITE])


# ---------------------------------------------------------------- 고로와 주조장

## 주조장: 뒤쪽 고로에서 나온 쇳물이 고랑을 따라 거푸집으로 흐르는 높은 홀. 원료 투입구·조작대·완성품 통이 있다.
static func _foundry(s: FacilityShapes) -> void:
	var w := 28.0
	var d := 16.0
	var h := 9.6
	var t := 0.3
	s.slab_floor(w - 0.4, d - 0.4)
	s.wall(Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-3.0, 3.0, 0.0, 5.0], [9.0, 11.4, 0.0, 2.4]], CONCRETE, t)
	s.wall(Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [[-2.6, 2.6, 0.0, 5.0]], CONCRETE, t)
	s.wall(Vector3(-w * 0.5 + t * 0.5, 0, 0), false, d - 2.0 * t, h, [[2.4, 4.8, 0.0, 2.4]], CONCRETE, t)
	s.wall(Vector3(w * 0.5 - t * 0.5, 0, 0), false, d - 2.0 * t, h, [], CONCRETE, t)
	for e: float in [-1.0, 1.0]:
		var o := Vector3(0, 0, e)
		s.deco(Vector3(w + 0.1, 2.0, 0.08), Vector3(0, h - 1.0, e * (d * 0.5 + 0.03)), RUST.lightened(0.08))
		PlantShapes._ribs(s, Vector3(0, 0, e * (d * 0.5 + 0.05)), o, w, h - 2.0, h, 1.0)
		for x: float in [-8.7, 8.7]:
			PlantShapes._window_band(s, Vector3(x, 6.2, e * d * 0.5), o, 9.4, 1.7, 9)
		PlantShapes._window_band(s, Vector3(e * w * 0.5, 6.2, 0), Vector3(e, 0, 0), 11.0, 1.7, 10)
	for x: float in [-13.9, -9.3, -4.6, 4.6, 9.3, 13.9]:
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(0.42, h - 2.0, 0.24), Vector3(x, (h - 2.0) * 0.5, e * (d * 0.5 + 0.08)), Color(0.5, 0.48, 0.44))
	_saw_roof(s, w, d, h, 5)
	s.door_trim(Vector3(0, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 6.0, 5.0, YELLOW.darkened(0.2))
	s.door_trim(Vector3(10.2, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 2.4, 2.4, PlantShapes.BLUE_DARK)
	_sign(s, "제철소", Vector3(0, 6.0, d * 0.5 + 0.12), 5.4, 1.1)
	# 쇳물 고랑: 고로 쪽 문에서 거푸집 자리로 갈라진다
	for e: Array in [[Vector3(0, 0, -5.4), Vector2(0.9, 4.4)], [Vector3(-4.0, 0, -2.9), Vector2(8.6, 0.8)]]:
		s.deco(Vector3(e[1].x, 0.1, e[1].y), e[0] + Vector3.UP * 0.06, IRON.darkened(0.45))
		s.deco(Vector3(maxf(e[1].x - 0.35, 0.3), 0.02, maxf(e[1].y - 0.35, 0.3)), e[0] + Vector3.UP * 0.12, Color(0.42, 0.19, 0.08))
	for i in 5:  # 거푸집
		_block(s, Vector3(1.1, 0.35, 2.2), Vector3(-7.6 + i * 1.7, 0.18, -0.9), IRON)
		s.deco(Vector3(0.8, 0.02, 1.9), Vector3(-7.6 + i * 1.7, 0.36, -0.9), Color(0.33, 0.31, 0.3) if i % 2 == 0 else Color(0.2, 0.18, 0.17))
	# 쇳물 바가지와 천장 기중기
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(5.6, 0.15, -3.4)), [Vector2(0.0, 0.0), Vector2(1.0, 0.05), Vector2(1.35, 2.1), Vector2(1.2, 2.1), Vector2(0.9, 0.5), Vector2(0.0, 0.5)], 14, IRON)
	PlantShapes.solid_round(s, Vector3(5.6, 0, -3.4), 1.35, 2.2)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w - 0.8, 0.4, 0.3), Vector3(0, 7.3, e * (d * 0.5 - 0.6)), FacilityShapes.FRAMECOL)
		s.deco(Vector3(0.6, 0.7, d - 1.2), Vector3(5.6 + e * 0.7, 7.8, 0), YELLOW)
	s.deco(Vector3(2.2, 0.6, 1.4), Vector3(5.6, 7.9, -3.4), YELLOW.darkened(0.3))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.05, 5.2, 0.05), Vector3(5.6 + e * 0.5, 5.0, -3.4), DARK)
	s.deco(Vector3(3.0, 0.24, 0.3), Vector3(5.6, 2.5, -3.4), DARK)
	# 원료 투입구: 비탈 통
	_block(s, Vector3(2.4, 1.5, 1.8), Vector3(-11.8, 0.75, -5.8), FacilityShapes.FRAMECOL)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.1, 1.0, 1.9), Vector3(-11.8 + e * 1.25, 1.9, -5.8), YELLOW.darkened(0.2), Basis(Vector3.BACK, -e * 0.35))
	s.nodes.append({"kind": "device", "device": "hopper", "step": "charge", "pos": Vector3(-11.8, 0, -4.4), "yaw": 0.0})
	# 조작실: 낮은 칸막이와 조작대
	s.wall(Vector3(10.6, 0, 1.0), true, 6.2, 2.7, [[-1.2, 1.2, 0.0, 2.3], [1.5, 2.8, 1.0, 2.1]], METAL, 0.12)
	s.wall(Vector3(7.5, 0, 4.3), false, 6.6, 2.7, [[-2.6, 2.4, 1.0, 2.1]], METAL, 0.12)
	_block(s, Vector3(2.6, 0.92, 0.7), Vector3(12.2, 0.46, 3.4), FacilityShapes.OLIVE_DARK, PI * 0.5)
	for k in 6:
		s.deco(Vector3(0.1, 0.02, 0.1), Vector3(12.25, 0.94, 2.5 + k * 0.22), [YELLOW, PlantShapes.RED, FacilityShapes.WHITE][k % 3])
	s.nodes.append({"kind": "device", "device": "lever", "step": "", "pos": Vector3(12.15, 0.92, 4.2), "yaw": -PI * 0.5})
	s.nodes.append({"kind": "device", "device": "tray", "step": "", "pos": Vector3(-7.4, 0, 2.6), "yaw": 0.0, "goods": true})
	s.loot("electric_cabinet", 9.2, 1.4, 0.0)
	s.loot("security_locker", 8.0, 7.3, 180.0, 0.8)
	s.loot("parts_crate", 12.6, -6.4, -30.0)
	s.loot("parts_crate", 11.0, -6.8, 10.0, 0.7)
	s.loot("toolbox", -13.0, 0.4, 90.0)
	s.loot("ore_bin", -8.8, -6.9, 0.0)
	s.loot("ore_bin", -6.6, -6.9, 0.0, 0.7)
	s.nodes.append({"kind": "plant_hum", "pos": Vector3(0, 2.0, -4.0)})
	for e: Array in [[-7.0, -2.0, "main"], [10.6, 4.0, "main"]]:
		s.nodes.append({"kind": "lamp", "pos": Vector3(e[0], 5.6 if e[0] < 0.0 else 2.75, e[1]), "mode": e[2], "range": 12.0, "color": "#ffe2b8"})
	for x: float in [-1.0, -6.0]:  # 돌고 있을 때의 쇳물 빛
		s.nodes.append({"kind": "lamp", "pos": Vector3(x, 0.4, -4.0), "mode": "power", "range": 9.0, "color": "#ff7a2a"})


## 고로: 단지에서 가장 높은 둥근 탑. 옆에 열풍로 셋과 비스듬한 원료 승강로. 송풍 밸브가 아래에 있다.
static func _blast_furnace(s: FacilityShapes) -> void:
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, -0.3, 0)), 5.4, 1.5, 18, Color(0.46, 0.44, 0.4))
	PlantShapes.lathe(s, Transform3D(), [Vector2(3.6, 1.2), Vector2(3.6, 4.4), Vector2(4.5, 6.6), Vector2(4.5, 9.0), Vector2(2.7, 19.6), Vector2(2.7, 21.4), Vector2(1.7, 23.0), Vector2(1.7, 25.0), Vector2(0.0, 25.3)], 18, IRON.lightened(0.06))
	for e: Array in [[4.4, 3.66], [6.6, 4.56], [9.0, 4.56], [12.0, 4.05], [15.5, 3.45], [19.6, 2.76]]:
		PlantShapes.lathe(s, Transform3D(), [Vector2(e[1], e[0]), Vector2(e[1] + 0.12, e[0]), Vector2(e[1] + 0.12, e[0] + 0.3), Vector2(e[1], e[0] + 0.3)], 18, IRON.darkened(0.25))
	for e: Array in [[9.2, 5.9, 4.5], [15.7, 4.6, 3.4], [21.4, 3.9, 2.6]]:  # 점검 발판과 난간
		PlantShapes.lathe(s, Transform3D(), [Vector2(e[2], e[0]), Vector2(e[1], e[0]), Vector2(e[1], e[0] + 0.12), Vector2(e[2], e[0] + 0.12)], 18, FacilityShapes.FRAMECOL)
		PlantShapes.lathe(s, Transform3D(), [Vector2(e[1] - 0.04, e[0] + 1.0), Vector2(e[1] + 0.03, e[0] + 1.0), Vector2(e[1] + 0.03, e[0] + 1.08), Vector2(e[1] - 0.04, e[0] + 1.08)], 18, YELLOW)
	# 둥근 송풍관과 바람구멍
	PlantShapes.lathe(s, Transform3D(), [Vector2(5.0, 5.0), Vector2(5.5, 5.0), Vector2(5.5, 5.5), Vector2(5.0, 5.5), Vector2(5.0, 5.0)], 18, RUST)
	for k in 8:
		var a := TAU * (k + 0.5) / 8.0
		var out := Vector3(sin(a), 0, cos(a))
		PlantShapes.pipe(s, out * 5.2 + Vector3.UP * 5.1, out * 3.7 + Vector3.UP * 3.0, 0.16, RUST.darkened(0.15), 6)
	PlantShapes.solid_round(s, Vector3.ZERO, 5.4, 1.2)
	PlantShapes.solid_round(s, Vector3.ZERO, 4.4, 20.0)
	# 쇳물이 나오는 곳(앞): 주조장으로 이어지는 고랑
	s.deco(Vector3(1.5, 1.3, 0.5), Vector3(0, 1.9, 3.6), DARK)
	s.deco(Vector3(0.7, 0.5, 0.3), Vector3(0, 1.75, 3.82), Color(0.5, 0.2, 0.07))
	s.deco(Vector3(0.9, 0.24, 4.4), Vector3(0, 0.86, 6.4), IRON.darkened(0.4), Basis(Vector3.RIGHT, 0.2))
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, 2.6, 5.0), "mode": "power", "range": 10.0, "color": "#ff7a2a"})
	# 열풍로 셋
	for i in 3:
		var at := Vector3(9.4, 0, -5.6 + i * 5.0)
		PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(2.05, -0.3), Vector2(2.05, 15.0), Vector2(1.7, 16.4), Vector2(0.9, 17.2), Vector2(0.0, 17.4)], 14, PALE.darkened(0.16 + i * 0.03))
		for y: float in [4.0, 8.0, 12.0, 15.0]:
			PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(2.05, y), Vector2(2.13, y), Vector2(2.13, y + 0.16), Vector2(2.05, y + 0.16)], 14, PALE.darkened(0.45))
		PlantShapes.solid_round(s, at, 2.05, 15.0)
		PlantShapes.pipe(s, at + Vector3(-1.9, 5.3, 0), Vector3(5.2, 5.3, at.z * 0.35), 0.42, RUST)
	PlantShapes.pipe(s, Vector3(9.4, 17.0, -5.6), Vector3(9.4, 17.0, 4.4), 0.45, PALE.darkened(0.3))
	# 위에서 내려오는 굵은 가스관
	PlantShapes.pipe(s, Vector3(0, 24.4, 0), Vector3(-3.4, FURNACE_H, 0), 0.55, RUST)
	PlantShapes.pipe(s, Vector3(-3.4, FURNACE_H, 0), Vector3(-8.6, 9.0, 3.4), 0.7, RUST)
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(-8.6, 0, 3.4)), [Vector2(0.4, 1.4), Vector2(1.8, 3.4), Vector2(1.8, 8.4), Vector2(0.7, 9.6), Vector2(0.0, 9.6)], 14, IRON.lightened(0.1))
	for a: float in [0.8, 2.4, 4.0, 5.6]:
		s.box(Vector3(0.2, 3.6, 0.2), Vector3(-8.6 + sin(a) * 1.3, 1.6, 3.4 + cos(a) * 1.3), FacilityShapes.FRAME)
	# 비스듬한 원료 승강로(뒤에서 꼭대기로)
	var lo := Vector3(-6.4, 0.4, -7.6)
	var hi := Vector3(-0.6, 24.0, -0.8)
	for e: float in [-0.6, 0.6]:
		s._beam(lo + Vector3(e, 0, 0), hi + Vector3(e, 0, 0), 0.26, FacilityShapes.FRAMECOL)
		s._beam(lo + Vector3(e, 1.5, 0), hi + Vector3(e, 1.5, 0), 0.14, FacilityShapes.FRAMECOL)
	for k in 13:
		var q := k / 12.0
		var p := lo.lerp(hi, q)
		s.deco(Vector3(1.3, 0.1, 0.14), p, FacilityShapes.FRAMECOL)
		if k < 12:
			for e: float in [-0.6, 0.6]:
				s._beam(p + Vector3(e, 0, 0), lo.lerp(hi, q + 1.0 / 12.0) + Vector3(e, 1.5, 0), 0.08, FacilityShapes.FRAMECOL)
	s.deco(Vector3(1.3, 1.2, 1.7), lo.lerp(hi, 0.42) + Vector3(0, 0.7, 0), RUST.lightened(0.1), Basis(Vector3.RIGHT, -0.9))
	_block(s, Vector3(2.6, 1.4, 1.6), Vector3(-6.4, 0.6, -7.9), FacilityShapes.FRAMECOL)
	# 송풍 밸브
	PlantShapes.pipe(s, Vector3(4.2, 0.9, 7.6), Vector3(9.4, 0.9, 7.6), 0.42, RUST)
	PlantShapes.pipe(s, Vector3(9.4, 0.9, 7.6), Vector3(9.4, 0.9, 5.6), 0.42, RUST)
	PlantShapes.solid(s, Vector3(5.4, 1.3, 0.8), Vector3(6.8, 0.65, 7.6))
	s.nodes.append({"kind": "device", "device": "valve", "step": "blast", "pos": Vector3(5.6, 0, 8.3), "yaw": 0.0})
	s.nodes.append({"kind": "beacon", "pos": Vector3(-3.4, FURNACE_H + 0.9, 0)})
	s.nodes.append({"kind": "smoke", "pos": Vector3(0, 25.6, 0), "look": "smoke"})


# ---------------------------------------------------------------- 창고와 야적장

## 창고: 큰 문 둘과 옆문, 높은 선반 여섯 줄.
static func _warehouse(s: FacilityShapes) -> void:
	var w := 26.0
	var d := 16.0
	var h := 6.6
	var t := 0.25
	s.slab_floor(w - 0.3, d - 0.3)
	s.wall(Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-9.0, -5.0, 0.0, 4.0], [5.0, 9.0, 0.0, 4.0]], METAL, t)
	s.wall(Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [[-1.1, 1.1, 0.0, 2.4]], METAL, t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - t * 0.5), 0, 0), false, d - 2.0 * t, h, [], METAL, t)
		PlantShapes._ribs(s, Vector3(0, 0, e * (d * 0.5 + 0.02)), Vector3(0, 0, e), w, 4.2 if e > 0.0 else 2.6, h, 0.8)
		PlantShapes._ribs(s, Vector3(e * (w * 0.5 + 0.02), 0, 0), Vector3(e, 0, 0), d, 0.0, h, 0.8)
		s.door_trim(Vector3(e * 7.0, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 4.0, 4.0, YELLOW.darkened(0.2))
		_block(s, Vector3(0.3, 1.0, 0.3), Vector3(e * 7.0 - 2.6, 0.5, d * 0.5 + 0.5), YELLOW)
		_block(s, Vector3(0.3, 1.0, 0.3), Vector3(e * 7.0 + 2.6, 0.5, d * 0.5 + 0.5), YELLOW)
	s._gable_roof(w, d, h, 11.0, METAL, METAL)
	_sign(s, "창고", Vector3(0, 5.2, d * 0.5 + 0.1), 5.2, 1.0)
	for x: float in [-10.6, -6.4, -2.2, 2.2, 6.4, 10.6]:  # 선반: 뒤쪽
		_rack(s, Vector3(x, 0, -2.6))
	for x: float in [-3.4, 0.0, 3.4]:
		_block(s, Vector3(1.2, 0.14, 1.0), Vector3(x, 0.08, 4.6), FacilityShapes.WOOD)
		if s.rng.randf() < 0.7:
			_block(s, Vector3(1.05, s.rng.randf_range(0.6, 1.3), 0.9), Vector3(x, 0.6, 4.6), Color(0.44, 0.35, 0.24), s.rng.randf_range(-0.1, 0.1))
	s.loot("parts_crate", -12.0, 5.6, 80.0, 0.8)
	s.loot("crate", 1.7, 6.6, 160.0, 0.8)
	s.loot("crate", -1.6, 2.4, 20.0, 0.7)
	s.loot("toolbox", 12.2, 4.0, -90.0, 0.8)
	s.loot("parts_crate", 11.8, 6.4, -120.0, 0.6)
	for x: float in [-7.0, 7.0]:
		s.nodes.append({"kind": "lamp", "pos": Vector3(x, 5.6, 1.0), "mode": "main", "range": 12.0, "color": "#ffeccf"})


## 높은 선반 한 줄(앞뒤로 긴 것). 아래 칸에 뒤질 상자가 있기도 하다.
static func _rack(s: FacilityShapes, at: Vector3) -> void:
	for z: float in [-3.4, 0.0, 3.4]:
		for x: float in [-0.55, 0.55]:
			s.deco(Vector3(0.1, 4.4, 0.1), at + Vector3(x, 2.2, z), PlantShapes.BLUE)
	for y: float in [0.25, 1.75, 3.25]:
		s.deco(Vector3(1.2, 0.08, 7.0), at + Vector3(0, y, 0), YELLOW.darkened(0.25))
		var z := -3.2
		while z < 3.0:
			var l := s.rng.randf_range(0.7, 1.3)
			if s.rng.randf() < 0.62 and (y > 1.0 or absf(z + l * 0.5) > 1.0):
				var hh := s.rng.randf_range(0.4, 1.1)
				s.deco(Vector3(s.rng.randf_range(0.7, 1.0), hh, l - 0.1), at + Vector3(0, y + 0.04 + hh * 0.5, z + l * 0.5), [Color(0.46, 0.36, 0.24), Color(0.36, 0.38, 0.36), Color(0.3, 0.36, 0.42), Color(0.5, 0.46, 0.36)][s.rng.randi() % 4].darkened(s.rng.randf() * 0.2))
			z += l + 0.08
	PlantShapes.solid(s, Vector3(1.2, 4.4, 7.0), at + Vector3.UP * 2.2)
	s.loot(["parts_crate", "crate", "crate", "toolbox"][s.rng.randi() % 4], at.x + 1.25, at.z + s.rng.randf_range(-2.0, 2.0), 90.0, 0.45)


## 곡물 사일로 넷과 위를 잇는 통로.
static func _silos(s: FacilityShapes) -> void:
	for i in 4:
		var at := Vector3(-9.6 + i * 6.4, 0, 0)
		PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(3.0, -0.3), Vector2(3.0, 18.0), Vector2(0.9, 20.0), Vector2(0.0, 20.0)], 18, PALE.darkened(0.08 * (i % 3)))
		for y in range(2, 18, 3):
			PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(3.0, y), Vector2(3.05, y), Vector2(3.05, y + 0.1), Vector2(3.0, y + 0.1)], 18, PALE.darkened(0.35))
		PlantShapes.solid_round(s, at, 3.0, 18.0)
		s.deco(Vector3(1.0, 1.9, 0.1), at + Vector3(0, 0.95, 3.0), RUST)
	s.deco(Vector3(22.0, 0.16, 1.4), Vector3(0, 20.4, 0), FacilityShapes.FRAMECOL)
	for e: float in [-0.65, 0.65]:
		s.deco(Vector3(22.0, 0.06, 0.06), Vector3(0, 21.4, e), YELLOW)
	s.deco(Vector3(3.0, 3.0, 2.6), Vector3(-11.0, 21.9, 0), METAL_GREY)
	PlantShapes.pipe(s, Vector3(-13.4, 0.5, 1.0), Vector3(-11.8, 21.0, 0.0), 0.5, RUST)
	PlantShapes.solid(s, Vector3(1.4, 4.0, 1.4), Vector3(-13.2, 2.0, 0.9))
	s.nodes.append({"kind": "beacon", "pos": Vector3(-11.0, 23.6, 0)})


const METAL_GREY := Color(0.42, 0.43, 0.42)


## 저장 탱크 셋: 낮고 넓은 통, 둘레 계단, 둑과 이어진 관.
static func _tank_farm(s: FacilityShapes) -> void:
	for i in 3:
		var at := Vector3(-13.0 + i * 13.0, 0, 0)
		var c: Color = [PALE, PALE.darkened(0.1), Color(0.5, 0.42, 0.32)][i]
		PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(5.2, -0.3), Vector2(5.2, 7.0), Vector2(0.0, 8.0)], 24, c)
		for y: float in [2.3, 4.6, 6.9]:
			PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(5.2, y), Vector2(5.28, y), Vector2(5.28, y + 0.14), Vector2(5.2, y + 0.14)], 24, c.darkened(0.35))
		PlantShapes.solid_round(s, at, 5.2, 7.0)
		for k in 22:  # 둘레를 도는 계단(장식)
			var a := 0.3 + k * 0.085
			s.deco(Vector3(0.8, 0.07, 0.42), at + Vector3(sin(a) * 5.65, 0.3 + k * 0.31, cos(a) * 5.65), FacilityShapes.FRAMECOL, Basis(Vector3.UP, a - PI * 0.5) * Basis(Vector3.UP, PI * 0.5))
			if k % 3 == 0:
				s.deco(Vector3(0.05, 1.0, 0.05), at + Vector3(sin(a) * 6.0, 0.8 + k * 0.31, cos(a) * 6.0), YELLOW)
		PlantShapes.pipe(s, at + Vector3(0, 0.6, 5.0), at + Vector3(0, 0.6, 7.4), 0.2, PlantShapes.RED)
	PlantShapes.pipe(s, Vector3(-13.0, 0.6, 7.4), Vector3(13.4, 0.6, 7.4), 0.22, PlantShapes.RED)
	PlantShapes.solid(s, Vector3(26.6, 0.9, 0.5), Vector3(0.2, 0.45, 7.4))
	for x: float in [-6.5, 6.5]:
		_block(s, Vector3(0.6, 1.1, 0.6), Vector3(x, 0.55, 7.4), YELLOW.darkened(0.2))


## 화물 컨테이너 하나(긴 쪽 = X). open이면 앞(+X)이 열려 들어갈 수 있다.
static func _container(s: FacilityShapes, at: Vector3, yaw: float, green: bool, open := false) -> void:
	var b := Basis(Vector3.UP, yaw)
	var mat := "container_green" if green else "container_red"
	var size := Vector3(6.0, 2.5, 2.44)
	if not open:
		s.box(size, at + Vector3.UP * size.y * 0.5, mat, true, Color.WHITE, b)
	else:
		s.box(Vector3(6.0, 0.12, 2.44), at + Vector3.UP * 0.06, mat, false, Color.WHITE, b)
		s.box(Vector3(6.0, 0.1, 2.44), at + Vector3.UP * 2.45, mat, true, Color.WHITE, b)
		for e: float in [-1.0, 1.0]:
			s.box(Vector3(6.0, 2.4, 0.08), at + b * Vector3(0, 1.25, e * 1.18), mat, true, Color.WHITE, b)
			s.box(Vector3(1.2, 2.3, 0.07), at + b * Vector3(3.3, 1.25, e * 1.7), mat, true, Color.WHITE, b * Basis(Vector3.UP, -e * 1.05))
		s.box(Vector3(0.08, 2.4, 2.4), at + b * Vector3(-2.96, 1.25, 0), mat, true, Color.WHITE, b)
	for x: float in [-2.94, 2.94]:
		for z: float in [-1.16, 1.16]:
			s.deco(Vector3(0.16, 2.54, 0.16), at + b * Vector3(x, 1.27, z), RUST.darkened(0.2), b)
	if not open:
		for k in 9:
			for z: float in [-1.23, 1.23]:
				s.deco(Vector3(0.12, 2.2, 0.05), at + b * Vector3(-2.5 + k * 0.625, 1.27, z), (Color(0.2, 0.27, 0.2) if green else Color(0.36, 0.15, 0.1)), b)


## 컨테이너 야적장: 두세 층으로 쌓은 컨테이너 줄 위를 갠트리 크레인이 가로지른다.
static func _container_yard(s: FacilityShapes) -> void:
	for row in 3:
		var z := -6.0 + row * 6.0
		for i in 4:
			var x := -11.4 + i * 7.6
			if row == 1 and i == 1:
				continue  # 열린 컨테이너 앞을 비워 드나들 수 있게
			if row == 1 and i == 2:
				_container(s, Vector3(x, 0, z), PI, s.rng.randf() < 0.5, true)  # 열린 것
				s.loot("crate", x + 1.9, z - 0.3, -90.0)
				s.loot("ammo_crate", x + 1.6, z + 0.75, 180.0, 0.6)
				continue
			if s.rng.randf() < 0.14:
				continue
			for level in 1 + s.rng.randi() % 3:
				_container(s, Vector3(x + s.rng.randf_range(-0.2, 0.2) * level, level * 2.54, z), s.rng.randf_range(-0.03, 0.03), s.rng.randf() < 0.5)
	s.loot("parts_crate", -7.6, 3.0, 0.0)
	s.loot("crate", 7.4, -3.0, 40.0, 0.8)
	# 갠트리 크레인
	var gx := 3.8
	for z: float in [-10.2, 10.2]:
		for e: float in [-1.0, 1.0]:
			s._beam(Vector3(gx + e * 2.6, 0.3, z), Vector3(gx + e * 0.9, 12.4, z), 0.5, YELLOW)
			PlantShapes.solid(s, Vector3(0.9, 3.0, 0.9), Vector3(gx + e * 2.5, 1.5, z))
			_block(s, Vector3(1.4, 0.7, 0.7), Vector3(gx + e * 2.6, 0.35, z), DARK)
		s._beam(Vector3(gx - 2.0, 4.4, z), Vector3(gx + 2.0, 4.4, z), 0.3, YELLOW)
		s.deco(Vector3(30.0, 0.12, 0.3), Vector3(0, 0.06, z), RUST)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.6, 1.1, 26.0), Vector3(gx + e * 0.9, 12.8, 0), YELLOW)
	for k in 13:
		s.deco(Vector3(1.4, 0.12, 0.14), Vector3(gx, 13.3, -12.0 + k * 2.0), YELLOW.darkened(0.25))
	s.deco(Vector3(2.8, 1.1, 2.2), Vector3(gx, 13.8, 3.0), METAL_GREY)
	s.deco(Vector3(1.5, 1.7, 1.5), Vector3(gx + 0.2, 11.2, 5.0), FacilityShapes.WHITE.darkened(0.2))
	s.deco(Vector3(1.54, 0.8, 1.54), Vector3(gx + 0.2, 11.4, 5.0), BuildingGen.GLASS)
	for e: float in [-0.7, 0.7]:
		s.deco(Vector3(0.05, 4.6, 0.05), Vector3(gx + e, 10.8, 1.6), DARK)
	s.deco(Vector3(3.2, 0.25, 1.2), Vector3(gx, 8.5, 1.6), YELLOW.darkened(0.3))
	s.nodes.append({"kind": "beacon", "pos": Vector3(gx, 14.6, 3.0)})


## 화물 선로: 끝에 멈춤막이가 있는 두 줄과 버려진 화차.
static func _rail_yard(s: FacilityShapes) -> void:
	for z: float in [-1.9, 1.9]:
		s.deco(Vector3(66.0, 0.1, 2.9), Vector3(0, 0.04, z), Color(0.33, 0.31, 0.28))
		for k in 60:
			s.deco(Vector3(0.24, 0.1, 2.4), Vector3(-32.6 + k * 1.1, 0.11, z), FacilityShapes.WOOD.darkened(0.35))
		for e: float in [-0.72, 0.72]:
			s.deco(Vector3(66.0, 0.13, 0.08), Vector3(0, 0.22, z + e), RUST.lightened(0.08))
		for x: float in [-32.6, 32.6]:
			_block(s, Vector3(0.6, 1.2, 2.2), Vector3(x, 0.6, z), PlantShapes.RED)
	for e: Array in [[-22.0, -1.9, 0], [-10.6, -1.9, 1], [0.8, -1.9, 0], [20.0, -1.9, 2], [-14.0, 1.9, 2], [8.0, 1.9, 1], [19.4, 1.9, 0]]:
		_wagon(s, Vector3(e[0], 0, e[1]), e[2])
	s.loot("ore_bin", -4.8, 1.7, 0.0)
	s.loot("ore_bin", 13.6, -1.7, 180.0)
	s.loot("crate", 26.8, 1.8, 90.0, 0.8)


## 화차 kind: 0 덮개 있는 것, 1 무개차(광석), 2 탱크차.
static func _wagon(s: FacilityShapes, at: Vector3, kind: int) -> void:
	var l := 10.2
	s.deco(Vector3(l, 0.3, 2.5), at + Vector3(0, 1.1, 0), FacilityShapes.FRAMECOL)
	for x: float in [-3.4, 3.4]:
		s.deco(Vector3(2.4, 0.4, 1.9), at + Vector3(x, 0.72, 0), DARK)
		for e: float in [-0.75, 0.75]:
			for z: float in [-0.72, 0.72]:
				PlantShapes.pipe(s, at + Vector3(x + e, 0.68, z - 0.07), at + Vector3(x + e, 0.68, z + 0.07), 0.44, RUST.darkened(0.25), 12)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.6, 0.2, 0.3), at + Vector3(e * (l * 0.5 + 0.3), 1.05, 0), DARK)
	PlantShapes.solid(s, Vector3(l, 2.6, 2.6), at + Vector3(0, 1.3, 0))
	var c: Color = [Color(0.36, 0.17, 0.12), Color(0.25, 0.3, 0.33), Color(0.18, 0.18, 0.18)][kind]
	match kind:
		0:
			s.box(Vector3(l, 2.5, 2.7), at + Vector3(0, 2.5, 0), "container_red", true)
			for k in 11:
				for z: float in [-1.38, 1.38]:
					s.deco(Vector3(0.1, 2.5, 0.08), at + Vector3(-5.0 + k, 2.5, z), c)
			for z: float in [-1.42, 1.42]:
				s.deco(Vector3(2.2, 2.2, 0.08), at + Vector3(0, 2.45, z), c.lightened(0.08))
			s.deco(Vector3(l + 0.1, 0.16, 2.3), at + Vector3(0, 3.82, 0), c.darkened(0.3))
		1:
			for z: float in [-1.3, 1.3]:
				s.box(Vector3(l, 1.4, 0.1), at + Vector3(0, 1.95, z), METAL)
				for k in 8:
					s.deco(Vector3(0.12, 1.4, 0.1), at + Vector3(-4.9 + k * 1.4, 1.95, z * 1.05), c)
			for x: float in [-l * 0.5, l * 0.5]:
				s.box(Vector3(0.1, 1.4, 2.6), at + Vector3(x, 1.95, 0), METAL)
			for k in 7:  # 실린 광석
				var r := s.rng.randf_range(0.8, 1.25)
				PlantShapes.lathe(s, Transform3D(Basis(), at + Vector3(-4.2 + k * 1.4, 1.5, s.rng.randf_range(-0.2, 0.2))), [Vector2(r, 0.6), Vector2(r * 0.5, 1.15), Vector2(0.0, 1.35)], 7, Color(0.33, 0.21, 0.15).darkened(s.rng.randf() * 0.2))
		2:
			PlantShapes.pipe(s, at + Vector3(-l * 0.48, 2.45, 0), at + Vector3(l * 0.48, 2.45, 0), 1.25, c.lightened(0.05), 16)
			PlantShapes.drum(s, Transform3D(Basis(), at + Vector3(0, 3.6, 0)), 0.5, 0.45, 12, c.lightened(0.12))
			for x: float in [-3.2, 3.2]:
				s.deco(Vector3(0.16, 2.6, 2.62), at + Vector3(x, 2.42, 0), c.darkened(0.4))
			PlantShapes.solid(s, Vector3(l, 1.3, 1.8), at + Vector3(0, 3.0, 0))


# ---------------------------------------------------------------- 사무동·재활용장

## 붉은 벽돌 사무동: 두 층과 옥상.
static func _plant_office(s: FacilityShapes) -> void:
	var c := CityShapes.make(s, 18.0, 9.0, {"floors": 2, "open": 2, "core": 5.4, "roof_access": true, "style": CityShapes.RIBBON, "wall": CityShapes.BRICK, "tint": Color(0.86, 0.82, 0.78)})
	c.walls({0: [[6.0, CityBuildings.DOOR, 2.4]]}, [[1, 0.0, 6.0]])
	c.slabs(["store_tiles", "metro_floor"])
	c.stairs()
	c.roof(0)
	for e: Array in [[Vector3(2.8, 1.5, 1.8), Vector3(-6.4, 0.75, -1.8)], [Vector3(1.8, 1.1, 1.6), Vector3(-2.2, 0.55, 2.6)]]:  # 옥상 기계(저격수 자리를 비워 둠)
		c.both(e[0], e[1] + Vector3.UP * c.height(), METAL_GREY)
		c.solid(e[0], e[1] + Vector3.UP * c.height())
	c.band(CityShapes.FLOOR, 0.3)
	CityBuildings._canopy(s, -3.0, 4.5, 3.6, DARK)
	_sign(s, "관리동", Vector3(-3.0, 3.7, 4.62), 3.6, 0.7)
	for k in 2:
		var y := k * CityShapes.FLOOR
		s.wall(Vector3(-2.6, y, -1.0), true, 12.2, CityBuildings.H, [[-4.6, -2.4, 0.0, 2.3], [1.4, 3.6, 0.0, 2.3]], CityShapes.WALL_IN, 0.12)
		s.wall(Vector3(-3.6, y, -2.6), false, 3.1, CityBuildings.H, [], CityShapes.WALL_IN, 0.12)
		s._desk(Vector3(-6.4, y, 2.2), 0.0)
		if k > 0:
			s._desk(Vector3(-2.4, y, 2.2), 0.0)
		s._desk(Vector3(-0.6, y, -3.0), PI)
		s.loot("file_cabinet", -8.3, 0.4, 90.0, 0.8, y)
		s.loot("file_cabinet", 1.6, -3.7, 0.0, 0.7, y)
		s.loot("security_locker" if k == 0 else "office_safe", -7.6, -3.9, 0.0, 0.9, y)
		s.loot("medcabinet", -5.0, -4.0, 0.0, 0.5, y)
		CityBuildings._litter(s, Rect2(-8, -3.5, 10, 7), y, 7)
		s.nodes.append({"kind": "lamp", "pos": Vector3(-3.0, y + 2.85, 2.0), "mode": "main", "range": 9.0, "color": "#ffeccf"})
	s.nodes.append({"kind": "device", "device": "breaker", "step": "breaker", "pos": Vector3(1.9, 0, -1.25 + 0.55), "yaw": 0.0})
	c.done()


## 재활용장: 앞이 트인 지붕 아래 재활용기와 고철 더미.
static func _recycle_shed(s: FacilityShapes) -> void:
	OutpostShapes._shed(s, 11.0, 7.0, 4.4, 3.7, 3)
	_sign(s, "재활용장", Vector3(0, 3.5, 3.95), 3.8, 0.7)
	recycler(s, Vector3(0.6, 0.03, -1.9), "plant")
	for k in 5:  # 고철 더미
		var at := Vector3(-4.2 + s.rng.randf() * 1.6, 0.2 + k * 0.16, -2.2 + s.rng.randf() * 1.8)
		s.deco(Vector3(s.rng.randf_range(0.6, 1.5), s.rng.randf_range(0.1, 0.5), s.rng.randf_range(0.4, 1.0)), at, [RUST, IRON, METAL_GREY, PlantShapes.BLUE][k % 4], Basis(Vector3.UP, s.rng.randf() * TAU) * Basis(Vector3.RIGHT, s.rng.randf_range(-0.4, 0.4)))
	PlantShapes.solid(s, Vector3(2.4, 1.0, 2.4), Vector3(-3.5, 0.5, -1.5))
	s.loot("toolbox", 4.4, -2.9, 0.0, 0.8)
	s.loot("parts_crate", 4.4, -0.8, -90.0, 0.7)
	s.nodes.append({"kind": "lamp", "pos": Vector3(0.6, 3.5, 0.0), "mode": "main", "range": 9.0, "color": "#ffe2b8"})


## 재활용기 노드와 길찾기에서만 막는 상자(충돌은 기계가 직접 가짐).
static func recycler(s: FacilityShapes, at: Vector3, rate: String) -> void:
	s.nodes.append({"kind": "recycler", "pos": at, "rate": rate})
	s.boxes.append({"size": Recycler.SIZE, "xform": Transform3D(Basis(), at + Vector3.UP * Recycler.SIZE.y * 0.5), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": false, "nav": true, "hidden": true})
