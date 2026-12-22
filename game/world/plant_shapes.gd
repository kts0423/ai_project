## 발전소 건물 모양(순수 계산, FacilityShapes가 부름): 터빈실·보일러동·굴뚝·냉각탑·저탄장과 석탄 컨베이어·제어동·변전소·기름 탱크·정비동.
## 형식과 기본 조각(상자·벽·상자 전리품)은 FacilityShapes와 같다. +Z = 앞면.
class_name PlantShapes
extends RefCounted

const BLUE := Color(0.27, 0.36, 0.43)
const BLUE_DARK := Color(0.17, 0.23, 0.28)
const GREEN := Color(0.33, 0.43, 0.36)
const PALE := Color(0.66, 0.66, 0.62)
const COAL := Color(0.075, 0.075, 0.08)
const RED := Color(0.55, 0.17, 0.13)
const STAIR_W := 1.9
const CHIMNEY_H := 36.0
const TOWER_H := 22.0


## 모르는 종류면 false.
static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"turbine_hall": _turbine_hall(s)
		"boiler_house": _boiler_house(s)
		"chimney": _chimney(s)
		"cooling_tower": _cooling_tower(s)
		"coal_yard": _coal_yard(s)
		"control_room": _control_room(s)
		"substation": _substation(s)
		"fuel_tanks": _fuel_tanks(s)
		"workshop": _workshop(s)
		"pylon": _pylon(s)
		_: return false
	return true


# ---------------------------------------------------------------- 둥근 모양

## 축(xf의 Y) 둘레로 돌린 모양. rings = [Vector2(반지름, 높이), …] 아래에서 위로. inward면 안쪽을 보는 면.
static func lathe(s: FacilityShapes, xf: Transform3D, rings: Array, segs: int, color: Color, mat := FacilityShapes.DETAIL, inward := false) -> void:
	var out := PackedVector3Array()
	var middle: float = (rings[0].y + rings[rings.size() - 1].y) * 0.5
	for r in rings.size() - 1:
		var a: Vector2 = rings[r]
		var b: Vector2 = rings[r + 1]
		var axis := middle if absf(a.y - b.y) < 0.001 else (a.y + b.y) * 0.5
		for k in segs:
			var t0 := TAU * k / segs
			var t1 := TAU * (k + 1) / segs
			var d0 := Vector3(sin(t0), 0, cos(t0))
			var d1 := Vector3(sin(t1), 0, cos(t1))
			var ref := Vector3(0, axis, 0)
			if inward:
				ref = (d0 + d1) * 0.5 * (maxf(a.x, b.x) + 2.0) + Vector3.UP * axis
			var pa := xf * (d0 * a.x + Vector3.UP * a.y)
			var pb := xf * (d1 * a.x + Vector3.UP * a.y)
			var pc := xf * (d1 * b.x + Vector3.UP * b.y)
			var pd := xf * (d0 * b.x + Vector3.UP * b.y)
			if a.x > 0.001:
				BuildingGen._add_tri(out, pa, pb, pc, xf * ref)
			if b.x > 0.001:
				BuildingGen._add_tri(out, pa, pc, pd, xf * ref)
	s.tris.append([mat, out, color])


## 기둥꼴(위아래 막힘).
static func drum(s: FacilityShapes, xf: Transform3D, r: float, h: float, segs: int, color: Color, mat := FacilityShapes.DETAIL) -> void:
	lathe(s, xf, [Vector2(0, 0), Vector2(r, 0), Vector2(r, h), Vector2(0, h)], segs, color, mat)


## a에서 b까지 관.
static func pipe(s: FacilityShapes, a: Vector3, b: Vector3, r: float, color: Color, segs := 8) -> void:
	var y := (b - a).normalized()
	var x := Vector3.RIGHT if absf(y.x) < 0.9 else Vector3.FORWARD
	var z := x.cross(y).normalized()
	x = y.cross(z).normalized()
	drum(s, Transform3D(Basis(x, y, z), a), r, a.distance_to(b), segs, color)


## 보이지 않는 충돌 상자.
static func solid(s: FacilityShapes, size: Vector3, pos: Vector3, yaw := 0.0) -> void:
	s.boxes.append({"size": size, "xform": Transform3D(Basis(Vector3.UP, yaw), pos), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})


## 둥근 것의 충돌: 정팔각형을 상자 두 개로.
static func solid_round(s: FacilityShapes, at: Vector3, r: float, h: float) -> void:
	for yaw: float in [0.0, PI * 0.25]:
		solid(s, Vector3(r * 1.86, h, r * 1.86 * 0.44), at + Vector3.UP * h * 0.5, yaw)
		solid(s, Vector3(r * 1.86, h, r * 1.86 * 0.44), at + Vector3.UP * h * 0.5, yaw + PI * 0.5)


## 창 띠: 벽 바깥에 붙인 유리와 창살(구멍은 뚫지 않음).
static func _window_band(s: FacilityShapes, at: Vector3, out: Vector3, w: float, h: float, cols: int) -> void:
	var side := Vector3.UP.cross(out)
	var b := Basis(side, Vector3.UP, out)
	s.deco(Vector3(w, h, 0.05), at + out * 0.02, BuildingGen.GLASS.lightened(0.04), b)
	for y: float in [-0.5, 0.0, 0.5]:
		s.deco(Vector3(w + 0.1, 0.09, 0.1), at + out * 0.04 + Vector3.UP * h * y, BLUE_DARK, b)
	for i in cols + 1:
		s.deco(Vector3(0.09, h, 0.1), at + out * 0.04 + side * (i / float(cols) - 0.5) * w, BLUE_DARK, b)
	for i in cols:  # 깨져 빈 칸
		if s.rng.randf() < 0.22:
			s.deco(Vector3(w / cols * 0.8, h * 0.4, 0.02), at + out * 0.05 + side * ((i + 0.5) / cols - 0.5) * w + Vector3.UP * h * (0.25 if s.rng.randf() < 0.5 else -0.25), FacilityShapes.DARK.darkened(0.5), b)


## 세로 골이 진 철판 벽의 골(보이기만).
static func _ribs(s: FacilityShapes, at: Vector3, out: Vector3, w: float, y0: float, y1: float, step: float) -> void:
	var side := Vector3.UP.cross(out)
	var b := Basis(side, Vector3.UP, out)
	var n := int(w / step)
	for i in n + 1:
		s.deco(Vector3(0.12, y1 - y0, 0.07), at + side * (i / float(n) - 0.5) * (w - 0.1) + Vector3.UP * (y0 + y1) * 0.5 + out * 0.03, BLUE.darkened(0.08), b)


# ---------------------------------------------------------------- 건물

## 터빈실: 큰 문이 있는 높은 공장 건물. 안에 터빈 발전기 두 대와 천장 기중기.
static func _turbine_hall(s: FacilityShapes) -> void:
	var w := 26.0
	var d := 13.0
	var h := 8.6
	var t := 0.3
	s.slab_floor(w - 0.4, d - 0.4)
	s.wall(Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-10.6, -9.4, 0.0, 2.3], [-2.2, 2.2, 0.0, 4.6]], FacilityShapes.CONCRETE, t)
	s.wall(Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [[8.6, 9.8, 0.0, 2.3]], FacilityShapes.CONCRETE, t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - t * 0.5), 0, 0), false, d - 2.0 * t, h, [], FacilityShapes.CONCRETE, t)
	# 위쪽 철판 띠와 창 띠
	for e: float in [-1.0, 1.0]:
		var o := Vector3(0, 0, e)
		s.deco(Vector3(w + 0.12, 2.3, 0.08), Vector3(0, 7.5, e * (d * 0.5 + 0.03)), BLUE)
		_ribs(s, Vector3(0, 0, e * (d * 0.5 + 0.05)), o, w, 6.4, 8.6, 0.9)
		for x: float in [-7.7, 7.7]:
			_window_band(s, Vector3(x, 5.2, e * d * 0.5), o, 9.0, 1.9, 9)
		s.deco(Vector3(0.08, 2.3, d + 0.12), Vector3(e * (w * 0.5 + 0.03), 7.5, 0), BLUE)
		_ribs(s, Vector3(e * (w * 0.5 + 0.05), 0, 0), Vector3(e, 0, 0), d, 6.4, 8.6, 0.9)
		_window_band(s, Vector3(e * w * 0.5, 5.2, 0), Vector3(e, 0, 0), 8.0, 1.9, 8)
	# 벽기둥
	for x: float in [-12.9, -8.6, -4.3, 4.3, 8.6, 12.9]:
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(0.4, 6.4, 0.24), Vector3(x, 3.1, e * (d * 0.5 + 0.08)), Color(0.5, 0.49, 0.45))
	s.box(Vector3(w + 0.6, 0.25, d + 0.6), Vector3(0, h + 0.125, 0), FacilityShapes.METAL)
	# 지붕 채광탑
	s.box(Vector3(w - 5.0, 1.5, 3.6), Vector3(0, h + 1.0, 0), FacilityShapes.METAL)
	for e: float in [-1.0, 1.0]:
		_window_band(s, Vector3(0, h + 1.05, e * 1.8), Vector3(0, 0, e), w - 6.0, 0.9, 16)
	s.box(Vector3(w - 4.4, 0.14, 4.4), Vector3(0, h + 1.8, 0), FacilityShapes.METAL)
	s.door_trim(Vector3(0, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 4.4, 4.6, FacilityShapes.YELLOW.darkened(0.25))
	s.door_trim(Vector3(-10.0, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 1.2, 2.3, BLUE_DARK)
	s.door_trim(Vector3(9.2, 0, -d * 0.5 + t * 0.5), Vector3(0, 0, -1), 1.2, 2.3, BLUE_DARK)
	# 터빈 발전기 두 대(받침·몸통·들어오는 증기관)
	for e: float in [-1.0, 1.0]:
		var c := Vector3(e * 7.2, 0, -1.2)
		s.box(Vector3(8.2, 0.9, 2.6), c + Vector3(0, 0.4, 0), FacilityShapes.CONCRETE)
		s.deco(Vector3(8.3, 0.08, 2.7), c + Vector3(0, 0.87, 0), FacilityShapes.YELLOW.darkened(0.2))
		var ax := Transform3D(Basis(Vector3(0, 1, 0), Vector3(-1, 0, 0), Vector3(0, 0, 1)), c + Vector3(3.9, 2.0, 0))
		lathe(s, ax, [Vector2(0, 0), Vector2(0.55, 0), Vector2(0.95, 0.5), Vector2(1.2, 1.7), Vector2(0.8, 2.1), Vector2(0, 2.1)], 14, GREEN)
		lathe(s, ax, [Vector2(0.42, 2.1), Vector2(0.42, 2.9)], 10, FacilityShapes.WHITE.darkened(0.25))
		lathe(s, ax, [Vector2(0, 2.8), Vector2(1.15, 2.9), Vector2(1.3, 3.2), Vector2(1.3, 5.9), Vector2(1.1, 6.3), Vector2(0.5, 6.4), Vector2(0.5, 7.4), Vector2(0, 7.4)], 14, BLUE)
		for x: float in [3.4, 4.3, 5.2]:
			lathe(s, ax, [Vector2(1.3, x), Vector2(1.38, x + 0.02), Vector2(1.38, x + 0.2), Vector2(1.3, x + 0.22)], 14, BLUE_DARK)
		solid(s, Vector3(7.6, 2.6, 2.4), c + Vector3(0, 1.9, 0))
		pipe(s, c + Vector3(3.0, 2.9, 0), c + Vector3(3.0, 7.9, 0), 0.3, PALE.darkened(0.15))
		pipe(s, c + Vector3(3.0, 7.7, 0), Vector3(-w * 0.5 + 0.2, 7.7, -1.2), 0.3, PALE.darkened(0.15))
		s.box(Vector3(0.9, 1.7, 0.5), c + Vector3(0.6, 0.85, 2.2), FacilityShapes.STEEL)  # 조작반
		for k in 4:
			s.deco(Vector3(0.12, 0.12, 0.02), c + Vector3(0.3 + k * 0.2, 1.35, 2.46), FacilityShapes.YELLOW if k % 2 == 0 else RED)
	# 천장 기중기
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w - 0.8, 0.35, 0.3), Vector3(0, 6.2, e * (d * 0.5 - 0.6)), FacilityShapes.FRAMECOL)
	s.deco(Vector3(0.7, 0.6, d - 1.2), Vector3(-1.6, 6.65, 0), FacilityShapes.YELLOW)
	s.deco(Vector3(1.1, 0.5, 0.9), Vector3(-1.6, 6.3, 0.8), FacilityShapes.YELLOW.darkened(0.25))
	s.deco(Vector3(0.05, 1.9, 0.05), Vector3(-1.6, 5.2, 0.8), FacilityShapes.DARK)
	s.deco(Vector3(0.3, 0.4, 0.14), Vector3(-1.6, 4.2, 0.8), FacilityShapes.DARK)
	s.nodes.append({"kind": "plant_hum", "pos": Vector3(0, 2.0, -1.2)})
	s.loot("electric_cabinet", -4.2, -d * 0.5 + t + 0.3, 0.0)
	s.loot("electric_cabinet", 0.6, -d * 0.5 + t + 0.3, 0.0, 0.8)
	s.loot("parts_crate", 1.6, -3.6, 20.0, 0.9)
	s.loot("parts_crate", 11.6, 3.6, -90.0)
	s.loot("toolbox", -11.8, 3.2, 90.0, 0.8)
	s.loot("toolbox", 4.4, 4.6, 200.0, 0.7)
	s.loot("shelf", 12.3, -3.6, -90.0, 0.8)


## 보일러동: 가장 높은 네모 건물. 안의 보일러 옆 계단을 올라간 단에 증기 밸브가 있다.
static func _boiler_house(s: FacilityShapes) -> void:
	var w := 12.6
	var d := 12.6
	var h := 15.0
	var t := 0.3
	s.slab_floor(w - 0.4, d - 0.4)
	s.wall(Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[1.2, 3.8, 0.0, 3.0]], FacilityShapes.CONCRETE, t)
	s.wall(Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [], FacilityShapes.CONCRETE, t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - t * 0.5), 0, 0), false, d - 2.0 * t, h, [[3.3, 4.7, 0.0, 2.3]] if e > 0.0 else [], FacilityShapes.CONCRETE, t)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w + 0.12, 6.4, 0.08), Vector3(0, 11.8, e * (d * 0.5 + 0.03)), BLUE)
		_ribs(s, Vector3(0, 0, e * (d * 0.5 + 0.05)), Vector3(0, 0, e), w, 8.6, 15.0, 0.9)
		s.deco(Vector3(0.08, 6.4, d + 0.12), Vector3(e * (w * 0.5 + 0.03), 11.8, 0), BLUE)
		_ribs(s, Vector3(e * (w * 0.5 + 0.05), 0, 0), Vector3(e, 0, 0), d, 8.6, 15.0, 0.9)
		_window_band(s, Vector3(0, 6.9, e * d * 0.5), Vector3(0, 0, e), 9.6, 2.2, 8)
		_window_band(s, Vector3(e * w * 0.5, 6.9, 0), Vector3(e, 0, 0), 9.6, 2.2, 8)
	s.box(Vector3(w + 0.5, 0.3, d + 0.5), Vector3(0, h + 0.15, 0), FacilityShapes.METAL)
	s.box(Vector3(4.2, 2.2, 3.6), Vector3(-2.4, h + 1.4, -2.0), FacilityShapes.METAL)
	for x: float in [2.0, 4.2]:
		drum(s, Transform3D(Basis(), Vector3(x, h + 0.3, 2.6)), 0.55, 2.3, 10, PALE.darkened(0.2))
	s.door_trim(Vector3(2.5, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 2.6, 3.0, FacilityShapes.YELLOW.darkened(0.25))
	s.door_trim(Vector3(w * 0.5 - t * 0.5, 0, 4.0), Vector3(1, 0, 0), 1.4, 2.3, BLUE_DARK)
	# 보일러: 왼쪽 뒤를 채운 큰 몸체와 배관
	s.box(Vector3(6.6, 11.0, 5.2), Vector3(-2.5, 5.4, -3.2), FacilityShapes.METAL)
	for y: float in [1.4, 3.6, 5.8, 8.0, 10.2]:
		s.deco(Vector3(6.8, 0.2, 5.4), Vector3(-2.5, y, -3.2), RED.darkened(0.25))
	for x: float in [-4.4, -2.5, -0.6]:  # 아궁이 문
		s.box(Vector3(1.0, 1.0, 0.16), Vector3(x, 1.1, -0.55), FacilityShapes.FRAME)
		s.deco(Vector3(0.7, 0.16, 0.04), Vector3(x, 1.1, -0.45), Color(0.62, 0.28, 0.1))
	pipe(s, Vector3(0.4, 9.4, -2.2), Vector3(w * 0.5 + 2.4, 9.4, -2.2), 0.42, PALE.darkened(0.15), 10)
	pipe(s, Vector3(w * 0.5 + 2.2, 9.6, -2.2), Vector3(w * 0.5 + 2.2, 7.3, -2.2), 0.42, PALE.darkened(0.15), 10)
	# 조작 단: 오른쪽 벽을 따라 뒤로 오르는 계단과 뒤쪽 단
	var y2 := 3.4
	var steps := 13
	var rise := y2 / steps
	var run := 0.31
	var x0 := w * 0.5 - t - STAIR_W * 0.5
	var z0 := 2.4
	for i in steps:
		var top := rise * (i + 1)
		var hh := top if i < 3 else rise * 2.2
		s.box(Vector3(STAIR_W, hh, run + 0.02), Vector3(x0, top - hh * 0.5, z0 - run * (i + 0.5)), FacilityShapes.FRAME)
	var z1 := z0 - run * steps  # 단 앞 끝
	var zb := -d * 0.5 + t
	var wide := 5.4
	s.box(Vector3(wide, 0.2, z1 - zb), Vector3(w * 0.5 - t - wide * 0.5, y2 - 0.1, (z1 + zb) * 0.5), FacilityShapes.STEEL)
	var rail := Vector3(w * 0.5 - t - (wide + STAIR_W) * 0.5, y2 + 0.5, z1 - 0.05)
	solid(s, Vector3(wide - STAIR_W, 1.0, 0.06), rail)
	for y: float in [0.0, 0.48]:
		s.deco(Vector3(wide - STAIR_W, 0.06, 0.06), rail + Vector3.UP * y, FacilityShapes.YELLOW.darkened(0.15))
	for k in 5:
		s.deco(Vector3(0.05, 1.0, 0.05), rail + Vector3((k / 4.0 - 0.5) * (wide - STAIR_W), 0, 0), FacilityShapes.YELLOW.darkened(0.15))
	for x: float in [rail.x - 1.6, rail.x + 1.6]:
		s.box(Vector3(0.18, y2, 0.18), Vector3(x, y2 * 0.5 - 0.1, z1 - 0.3), FacilityShapes.FRAME)
	pipe(s, Vector3(w * 0.5 - 2.6, y2 + 0.9, zb + 0.25), Vector3(0.8, y2 + 0.9, zb + 0.25), 0.2, RED)
	pipe(s, Vector3(w * 0.5 - 2.6, y2 - 0.1, zb + 0.25), Vector3(w * 0.5 - 2.6, 8.5, zb + 0.25), 0.2, RED)
	s.nodes.append({"kind": "device", "device": "valve", "step": "valve", "pos": Vector3(w * 0.5 - 2.6, y2, zb + 0.5), "yaw": 0.0})
	s.loot("toolbox", -0.6, 5.4, 180.0, 0.9)
	s.loot("parts_crate", -4.9, 4.8, 20.0, 0.9)
	s.loot("electric_cabinet", -w * 0.5 + t + 0.3, 2.6, 90.0, 0.9)
	s.loot("shelf", w * 0.5 - t - 0.35, zb + 0.9, -90.0, 0.8, y2)


## 굴뚝: 멀리서도 보이는 붉은·흰 띠. 보일러 쪽(+Z)으로 연도가 이어진다.
static func _chimney(s: FacilityShapes) -> void:
	var r := func(y: float) -> float: return lerpf(2.1, 1.25, y / CHIMNEY_H)
	drum(s, Transform3D(Basis(), Vector3(0, -0.3, 0)), 2.9, 1.5, 14, Color(0.5, 0.49, 0.45))
	var bands: Array = [[0.0, 9.0, PALE], [9.0, 18.0, PALE.darkened(0.06)], [18.0, 21.6, RED], [21.6, 25.2, FacilityShapes.WHITE], [25.2, 28.8, RED], [28.8, 32.4, FacilityShapes.WHITE], [32.4, CHIMNEY_H, RED]]
	for b: Array in bands:
		lathe(s, Transform3D(), [Vector2(r.call(b[0]), b[0]), Vector2(r.call(b[1]), b[1])], 14, b[2])
	lathe(s, Transform3D(), [Vector2(1.25, CHIMNEY_H), Vector2(1.42, CHIMNEY_H + 0.05), Vector2(1.42, CHIMNEY_H + 0.5), Vector2(1.0, CHIMNEY_H + 0.5)], 14, FacilityShapes.DARK)
	lathe(s, Transform3D(), [Vector2(0.0, CHIMNEY_H - 1.0), Vector2(1.0, CHIMNEY_H - 0.99), Vector2(1.0, CHIMNEY_H + 0.5)], 14, FacilityShapes.DARK.darkened(0.6), FacilityShapes.DETAIL, true)
	for y: float in [12.0, 24.0]:  # 점검 난간
		var rr: float = r.call(y)
		lathe(s, Transform3D(), [Vector2(rr, y), Vector2(rr + 0.7, y), Vector2(rr + 0.7, y + 0.12), Vector2(rr, y + 0.12)], 14, FacilityShapes.FRAMECOL)
		lathe(s, Transform3D(), [Vector2(rr + 0.66, y + 0.95), Vector2(rr + 0.72, y + 0.95), Vector2(rr + 0.72, y + 1.02), Vector2(rr + 0.66, y + 1.02)], 14, FacilityShapes.YELLOW.darkened(0.2))
	for x: float in [-0.25, 0.25]:  # 바깥 사다리(장식)
		s._beam(Vector3(x, 1.0, -2.25), Vector3(x, CHIMNEY_H - 0.5, -1.4), 0.06, FacilityShapes.FRAMECOL)
	for k in 34:
		var y := 1.5 + k
		s.deco(Vector3(0.5, 0.04, 0.04), Vector3(0, y, -lerpf(2.25, 1.4, (y - 1.0) / (CHIMNEY_H - 1.5))), FacilityShapes.FRAMECOL)
	solid_round(s, Vector3.ZERO, 2.9, 1.2)
	solid_round(s, Vector3.ZERO, 2.1, 9.0)
	# 연도
	s.box(Vector3(2.0, 2.2, 10.2), Vector3(0, 5.4, 6.6), FacilityShapes.METAL)
	for z: float in [3.2, 6.6, 10.0]:
		s.deco(Vector3(2.2, 2.4, 0.2), Vector3(0, 5.4, z), FacilityShapes.FRAMECOL)
	for z: float in [4.6, 9.0]:
		for x: float in [-0.8, 0.8]:
			s.box(Vector3(0.22, 4.4, 0.22), Vector3(x, 2.1, z), FacilityShapes.FRAME)
	s.nodes.append({"kind": "beacon", "pos": Vector3(1.42, CHIMNEY_H + 0.7, 0)})
	s.nodes.append({"kind": "smoke", "pos": Vector3(0, CHIMNEY_H + 0.6, 0), "look": "smoke"})


## 냉각탑: 허리가 잘록한 콘크리트 탑. 아래는 빗긴 기둥, 안에는 못 들어간다.
static func _cooling_tower(s: FacilityShapes) -> void:
	var yt := 16.0
	var rt := 5.7
	var cc := 11.0
	var prof := func(y: float) -> float: return rt * sqrt(1.0 + pow((y - yt) / cc, 2.0))
	var outer: Array = []
	var inner: Array = []
	for k in 9:
		var y := lerpf(2.6, TOWER_H, k / 8.0)
		outer.append(Vector2(prof.call(y), y))
		inner.append(Vector2(prof.call(y) - 0.3, y))
	lathe(s, Transform3D(), outer, 24, Color.WHITE, FacilityShapes.CONCRETE)
	lathe(s, Transform3D(), inner, 24, FacilityShapes.DARK, FacilityShapes.DETAIL, true)
	var top: float = prof.call(TOWER_H)
	lathe(s, Transform3D(), [Vector2(top, TOWER_H), Vector2(top + 0.22, TOWER_H), Vector2(top + 0.22, TOWER_H + 0.4), Vector2(top - 0.3, TOWER_H + 0.4)], 24, Color(0.5, 0.49, 0.45))
	var foot: float = prof.call(2.6)
	lathe(s, Transform3D(), [Vector2(foot + 0.12, 2.5), Vector2(foot + 0.12, 2.9)], 24, Color(0.42, 0.41, 0.38))
	lathe(s, Transform3D(), [Vector2(foot + 0.7, -0.3), Vector2(foot + 0.7, 0.9), Vector2(foot + 0.35, 0.9), Vector2(foot + 0.35, 0.3), Vector2(0, 0.3)], 24, Color(0.45, 0.44, 0.4))
	lathe(s, Transform3D(), [Vector2(0, 0.6), Vector2(foot + 0.34, 0.61)], 24, Color(0.12, 0.16, 0.15), FacilityShapes.DETAIL)
	for k in 24:
		var a := TAU * k / 24.0
		var a2 := a + (0.13 if k % 2 == 0 else -0.13)
		s._beam(Vector3(sin(a) * (foot + 0.5), 0.8, cos(a) * (foot + 0.5)), Vector3(sin(a2) * (foot - 0.05), 2.7, cos(a2) * (foot - 0.05)), 0.24, Color(0.5, 0.49, 0.45))
	var n := 14
	for k in n:
		var a := TAU * k / n
		solid(s, Vector3(TAU * foot / n + 0.5, 4.0, 0.7), Vector3(sin(a), 0, cos(a)) * (foot + 0.3) + Vector3.UP * 1.7, a)
	s.nodes.append({"kind": "smoke", "pos": Vector3(0, TOWER_H - 1.0, 0), "look": "steam"})


## 저탄장: 석탄 더미 셋, 투입구, 보일러동(+X -Z 쪽)으로 오르는 석탄 컨베이어.
static func _coal_yard(s: FacilityShapes) -> void:
	for p: Array in [[-3.6, 6.2, 4.6, 2.9], [3.2, 7.4, 3.8, 2.3], [-4.4, -1.6, 3.9, 2.5]]:  # [x, z, 반지름, 높이]
		var xf := Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU), Vector3(p[0], -0.1, p[1]))
		lathe(s, xf, [Vector2(p[2], 0), Vector2(p[2] * 0.78, p[3] * 0.34), Vector2(p[2] * 0.4, p[3] * 0.78), Vector2(0, p[3])], 9, COAL)
		solid_round(s, Vector3(p[0], -0.2, p[1]), p[2] * 0.82, p[3] * 0.55)
		for k in 7:
			var a := s.rng.randf() * TAU
			var q := Vector3(p[0] + sin(a) * p[2] * 1.02, 0.08, p[1] + cos(a) * p[2] * 1.02)
			s.deco(Vector3.ONE * s.rng.randf_range(0.18, 0.4), q, COAL.lightened(0.03), Basis(Vector3.UP, a) * Basis(Vector3.RIGHT, 0.6))
	# 받침벽
	s.box(Vector3(0.3, 1.8, 15.0), Vector3(-8.6, 0.7, 3.4), FacilityShapes.CONCRETE)
	s.box(Vector3(13.0, 1.8, 0.3), Vector3(-2.2, 0.7, 11.6), FacilityShapes.CONCRETE)
	# 투입구(깔때기)와 컨베이어
	var from := Vector3(3.4, 0.9, -5.2)
	var to := Vector3(13.4, 11.4, -20.6)
	s.box(Vector3(2.6, 1.2, 2.6), Vector3(3.4, 0.5, -4.4), FacilityShapes.FRAME)
	lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3(3.4, 1.1, -4.4)), [Vector2(1.2, 0), Vector2(2.1, 1.3), Vector2(2.1, 1.45), Vector2(1.9, 1.45)], 4, FacilityShapes.YELLOW.darkened(0.3))
	lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3(3.4, 1.1, -4.4)), [Vector2(0, 0.2), Vector2(1.9, 1.45)], 4, COAL, FacilityShapes.DETAIL, true)
	solid(s, Vector3(3.0, 1.5, 3.0), Vector3(3.4, 1.75, -4.4))
	s.nodes.append({"kind": "device", "device": "hopper", "step": "fuel", "pos": Vector3(3.4, 0, -2.6), "yaw": 0.0})
	var dir := (to - from).normalized()
	var b := Basis.looking_at(dir, Vector3.UP)
	var len := from.distance_to(to)
	var mid := (from + to) * 0.5
	s.deco(Vector3(1.9, 0.25, len), mid, FacilityShapes.FRAMECOL, b)
	s.boxes.append({"size": Vector3(2.0, 1.9, len - 5.0), "xform": Transform3D(b, mid + b * Vector3(0, 1.0, -2.5)), "mat": FacilityShapes.METAL, "color": Color.WHITE, "collide": false, "nav": false})
	s.deco(Vector3(1.0, 0.1, 5.4), from + dir * 2.4 + b.y * 0.3, COAL, b)
	for k: float in [0.3, 0.55, 0.8]:
		var p := from.lerp(to, k)
		for e: float in [-1.0, 1.0]:
			var q := p + b.x * e * 0.85
			s.box(Vector3(0.24, q.y + 0.2, 0.24), Vector3(q.x, q.y * 0.5 - 0.2, q.z), FacilityShapes.FRAME)
		s._beam(Vector3(p.x, 0.4, p.z) - b.x * 0.85, p + b.x * 0.85 - Vector3.UP * 0.3, 0.1, FacilityShapes.FRAMECOL)
		s._beam(Vector3(p.x, 0.4, p.z) + b.x * 0.85, p - b.x * 0.85 - Vector3.UP * 0.3, 0.1, FacilityShapes.FRAMECOL)
	s.loot("crate", 7.0, 1.6, 30.0, 0.7)


## 제어동: 넓은 창이 있는 한 층 건물. 안쪽 벽에 계기판, 가운데 시동 조작대.
static func _control_room(s: FacilityShapes) -> void:
	var w := 11.4
	var d := 8.4
	var h := 3.3
	s.slab_floor(w - 0.3, d - 0.3)
	s.wall(Vector3(0, 0, d * 0.5 - FacilityShapes.T * 0.5), true, w, h, [[-4.9, -1.3, 1.0, 2.4], [-0.5, 1.7, 0.0, 2.35], [2.3, 4.9, 1.0, 2.4]], FacilityShapes.PLASTER)
	s.window_trim(Vector3(-3.1, 1.7, d * 0.5 - FacilityShapes.T * 0.5), Vector3(0, 0, 1), 3.6, 1.4)
	s.window_trim(Vector3(3.6, 1.7, d * 0.5 - FacilityShapes.T * 0.5), Vector3(0, 0, 1), 2.6, 1.4)
	s.door_trim(Vector3(0.6, 0, d * 0.5 - FacilityShapes.T * 0.5), Vector3(0, 0, 1), 2.2, 2.35, BLUE_DARK)
	s.wall(Vector3(0, 0, -d * 0.5 + FacilityShapes.T * 0.5), true, w, h, [], FacilityShapes.PLASTER)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - FacilityShapes.T * 0.5), 0, 0), false, d - 2.0 * FacilityShapes.T, h, [[0.4, 2.4, 1.0, 2.4]], FacilityShapes.PLASTER)
		s.window_trim(Vector3(e * (w * 0.5 - FacilityShapes.T * 0.5), 1.7, 1.4), Vector3(e, 0, 0), 2.0, 1.4)
	s.base_band(w, d, 2.2)
	s.box(Vector3(w + 0.7, 0.3, d + 0.7), Vector3(0, h + 0.15, 0), FacilityShapes.CONCRETE)
	s.deco(Vector3(w + 0.76, 0.16, d + 0.76), Vector3(0, h + 0.24, 0), BLUE)
	s.box(Vector3(1.8, 1.0, 1.3), Vector3(-3.2, h + 0.8, -1.6), FacilityShapes.STEEL)
	s.deco(Vector3(0.07, 3.6, 0.07), Vector3(4.2, h + 2.1, -2.6), FacilityShapes.DARK)
	# 계기판 벽(뒤): 눈금·표시등
	var zb := -d * 0.5 + FacilityShapes.T
	s.box(Vector3(8.6, 2.3, 0.5), Vector3(-0.4, 1.15, zb + 0.27), FacilityShapes.STEEL)
	for i in 8:
		var x := -4.1 + i * 1.06
		s.deco(Vector3(0.96, 2.1, 0.03), Vector3(x, 1.18, zb + 0.53), GREEN.darkened(0.15 if i % 2 == 0 else 0.05))
		for k in 2:
			s.deco(Vector3(0.3, 0.3, 0.03), Vector3(x - 0.2 + k * 0.4, 1.8, zb + 0.55), FacilityShapes.WHITE)
			s.deco(Vector3(0.02, 0.14, 0.02), Vector3(x - 0.2 + k * 0.4, 1.84, zb + 0.57), FacilityShapes.DARK, Basis(Vector3.BACK, s.rng.randf_range(-1.1, 1.1)))
		for k in 4:
			s.deco(Vector3(0.07, 0.07, 0.03), Vector3(x - 0.27 + k * 0.18, 1.4, zb + 0.55), [RED, FacilityShapes.YELLOW, FacilityShapes.DARK, GREEN.lightened(0.2)][s.rng.randi() % 4])
		s.deco(Vector3(0.7, 0.4, 0.03), Vector3(x, 0.95, zb + 0.55), FacilityShapes.DARK)
	# 조작대
	s.box(Vector3(3.6, 0.8, 0.9), Vector3(-0.4, 0.4, -1.2), FacilityShapes.STEEL)
	s.box(Vector3(3.6, 0.1, 1.05), Vector3(-0.4, 0.86, -1.16), FacilityShapes.DETAIL, true, GREEN.darkened(0.1), Basis(Vector3.RIGHT, 0.12))
	for i in 9:
		s.deco(Vector3(0.1, 0.05, 0.1), Vector3(-1.9 + i * 0.2 + (1.6 if i > 4 else 0.0), 0.95, -1.05), [RED, FacilityShapes.YELLOW, FacilityShapes.WHITE][i % 3])
	s.nodes.append({"kind": "device", "device": "lever", "step": "start", "pos": Vector3(-0.4, 0.9, -1.1), "yaw": 0.0})
	s._desk(Vector3(-4.2, 0, 1.6), PI * 0.5)
	s.loot("electric_cabinet", 5.0, -3.1, -90.0, 0.9)
	s.loot("file_cabinet", -5.1, -2.2, 90.0, 0.9)
	s.loot("file_cabinet", 3.4, 3.6, 180.0, 0.7)
	s.loot("medcabinet", 5.3, -0.6, -90.0, 0.7)


## 변전소: 변압기 세 대와 높은 철 구조물, 애자와 늘어진 전선. 낮은 쇠울타리는 앞이 열려 있다.
static func _substation(s: FacilityShapes) -> void:
	for x: float in [-5.4, 0.0, 5.4]:
		s.box(Vector3(3.6, 0.35, 3.0), Vector3(x, 0.05, 0.6), FacilityShapes.CONCRETE)
		s.box(Vector3(2.2, 2.1, 1.5), Vector3(x, 1.25, 0.6), FacilityShapes.DETAIL, true, GREEN)
		for e: float in [-1.0, 1.0]:
			for k in 6:
				s.deco(Vector3(0.07, 1.5, 0.4), Vector3(x - 0.85 + k * 0.34, 1.2, 0.6 + e * 0.95), GREEN.darkened(0.18))
		pipe(s, Vector3(x - 1.2, 2.75, 0.6), Vector3(x + 1.0, 2.75, 0.6), 0.28, GREEN.darkened(0.1))
		for k in 3:
			lathe(s, Transform3D(Basis(), Vector3(x - 0.7 + k * 0.7, 2.3, 0.2)), [Vector2(0.14, 0), Vector2(0.14, 0.2), Vector2(0.09, 0.22), Vector2(0.14, 0.42), Vector2(0.09, 0.44), Vector2(0.13, 0.64), Vector2(0.04, 0.7), Vector2(0.04, 0.95), Vector2(0, 0.95)], 8, FacilityShapes.RUST.lightened(0.1))
	# 철 구조물
	for x: float in [-8.0, -2.7, 2.7, 8.0]:
		for dx: float in [-0.3, 0.3]:
			s._beam(Vector3(x + dx, -0.2, -4.2), Vector3(x + dx * 0.4, 7.6, -4.2), 0.12, FacilityShapes.FRAMECOL)
		for k in 6:
			var y := 0.4 + k * 1.2
			s._beam(Vector3(x - 0.3, y, -4.2), Vector3(x + 0.28, y + 1.1, -4.2), 0.06, FacilityShapes.FRAMECOL)
		solid(s, Vector3(0.7, 3.0, 0.3), Vector3(x, 1.4, -4.2))
	for y: float in [6.4, 7.6]:
		s._beam(Vector3(-8.2, y, -4.2), Vector3(8.2, y, -4.2), 0.14, FacilityShapes.FRAMECOL)
	for k in 14:
		s._beam(Vector3(-8.0 + k * 1.15, 6.4, -4.2), Vector3(-7.4 + k * 1.15, 7.6, -4.2), 0.06, FacilityShapes.FRAMECOL)
	for x: float in [-6.6, -5.4, -4.2, -1.2, 0.0, 1.2, 4.2, 5.4, 6.6]:
		s.deco(Vector3(0.16, 0.8, 0.16), Vector3(x, 5.95, -4.2), FacilityShapes.RUST.lightened(0.1))
		var foot := Vector3(roundf(x / 5.4) * 5.4 + (x - roundf(x / 5.4) * 5.4) * 0.58, 3.25, 0.2)
		var last := Vector3(x, 5.55, -4.2)
		for k in range(1, 6):  # 늘어진 선
			var u := k / 5.0
			var p := Vector3(x, 5.55, -4.2).lerp(foot, u) - Vector3.UP * sin(u * PI) * 0.35
			s._beam(last, p, 0.04, FacilityShapes.DARK)
			last = p
	# 쇠울타리(뒤와 양옆)
	for e: Array in [[Vector3(0, 0, -5.6), Vector3(17.6, 1.7, 0.08)], [Vector3(-8.8, 0, -1.0), Vector3(0.08, 1.7, 9.2)], [Vector3(8.8, 0, -1.0), Vector3(0.08, 1.7, 9.2)]]:
		var sz: Vector3 = e[1]
		solid(s, sz, (e[0] as Vector3) + Vector3.UP * 0.85)
		var long := maxf(sz.x, sz.z)
		var along := Vector3.RIGHT if sz.x > sz.z else Vector3.BACK
		for y: float in [0.15, 1.65]:
			s.deco(Vector3(maxf(sz.x, 0.07), 0.07, maxf(sz.z, 0.07)), (e[0] as Vector3) + Vector3.UP * y, FacilityShapes.FRAMECOL)
		for k in int(long / 0.32) + 1:
			s.deco(Vector3(0.035, 1.6, 0.035), (e[0] as Vector3) + along * (k * 0.32 - long * 0.5) + Vector3.UP * 0.9, FacilityShapes.FRAMECOL)
	for x: float in [-7.4, 7.4]:  # 위험 표지
		s.deco(Vector3(0.7, 0.6, 0.03), Vector3(x, 1.2, -5.66), FacilityShapes.YELLOW)
	s.box(Vector3(2.4, 2.2, 1.4), Vector3(-7.0, 1.1, 3.6), FacilityShapes.STEEL)
	s.loot("electric_cabinet", 7.4, 2.4, -90.0)
	s.loot("electric_cabinet", 2.7, -3.4, 0.0, 0.8)
	s.loot("parts_crate", -7.0, 4.75, 0.0, 0.8)


## 기름 탱크 두 개와 막는 둑.
static func _fuel_tanks(s: FacilityShapes) -> void:
	for z: float in [-3.7, 3.7]:
		var at := Vector3(0, 0, z)
		lathe(s, Transform3D(Basis(), at), [Vector2(3.0, -0.2), Vector2(3.0, 4.8), Vector2(1.6, 5.5), Vector2(0, 5.7)], 18, PALE if z < 0.0 else PALE.darkened(0.1))
		for y: float in [1.6, 3.2, 4.75]:
			lathe(s, Transform3D(Basis(), at), [Vector2(3.0, y), Vector2(3.06, y), Vector2(3.06, y + 0.1), Vector2(3.0, y + 0.1)], 18, PALE.darkened(0.35))
		s.deco(Vector3(1.4, 0.7, 0.05), at + Vector3(2.96, 2.4, 0), FacilityShapes.YELLOW, Basis(Vector3.UP, PI * 0.5))
		solid_round(s, at, 3.0, 5.0)
		for x: float in [-0.25, 0.25]:
			s._beam(at + Vector3(x, 0, 3.1), at + Vector3(x, 5.6, 3.1), 0.05, FacilityShapes.FRAMECOL)
		for k in 15:
			s.deco(Vector3(0.5, 0.04, 0.04), at + Vector3(0, 0.4 + k * 0.36, 3.1), FacilityShapes.FRAMECOL)
	pipe(s, Vector3(3.0, 0.5, -3.7), Vector3(3.4, 0.5, -3.7), 0.16, RED)
	pipe(s, Vector3(3.4, 0.5, -3.7), Vector3(3.4, 0.5, 3.7), 0.16, RED)


## 정비동: 앞이 트인 작업장과 부품 선반.
static func _workshop(s: FacilityShapes) -> void:
	var w := 11.0
	var d := 7.4
	var h := 3.6
	s.slab_floor(w - 0.3, d - 0.3)
	s.wall(Vector3(0, 0, -d * 0.5 + FacilityShapes.T * 0.5), true, w, h, [[-3.4, -1.8, 1.6, 2.6], [1.8, 3.4, 1.6, 2.6]], FacilityShapes.CONCRETE)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - FacilityShapes.T * 0.5), 0, 0), false, d - 2.0 * FacilityShapes.T, h, [], FacilityShapes.CONCRETE)
	s.wall(Vector3(0, 0, d * 0.5 - FacilityShapes.T * 0.5), true, w, h, [[-4.6, -0.6, 0.0, 3.0], [1.2, 2.6, 0.0, 2.3]], FacilityShapes.CONCRETE)
	s.door_trim(Vector3(-2.6, 0, d * 0.5 - FacilityShapes.T * 0.5), Vector3(0, 0, 1), 4.0, 3.0, FacilityShapes.YELLOW.darkened(0.25))
	s.door_trim(Vector3(1.9, 0, d * 0.5 - FacilityShapes.T * 0.5), Vector3(0, 0, 1), 1.4, 2.3, BLUE_DARK)
	s.box(Vector3(w + 0.7, 0.18, d + 0.7), Vector3(0, h + 0.1, 0), FacilityShapes.METAL)
	s.box(Vector3(3.0, 0.1, 0.9), Vector3(0.4, 0.92, -2.8), FacilityShapes.DETAIL, true, FacilityShapes.WOOD)
	for x: float in [-0.95, 1.75]:
		s.box(Vector3(0.12, 0.88, 0.8), Vector3(x, 0.44, -2.8), FacilityShapes.FRAME)
	s.deco(Vector3(2.6, 1.0, 0.05), Vector3(0.4, 2.1, -d * 0.5 + FacilityShapes.T + 0.03), FacilityShapes.WOOD.lightened(0.08))
	for k in 6:
		s.deco(Vector3(0.07, s.rng.randf_range(0.35, 0.7), 0.05), Vector3(-0.6 + k * 0.4, 2.1, -d * 0.5 + FacilityShapes.T + 0.08), FacilityShapes.FRAMECOL.lightened(0.2))
	s.loot("toolbox", 0.9, -2.8, 0.0, 1.0, 0.97)
	s.loot("shelf", 4.95, -1.6, -90.0)
	s.loot("shelf", 4.95, 0.6, -90.0, 0.8)
	s.loot("parts_crate", -4.6, -2.4, 40.0)
	s.loot("wardrobe", 4.1, -3.1, 0.0, 0.8)


## 송전탑: 팔 세 단과 애자.
static func _pylon(s: FacilityShapes) -> void:
	var h := 21.0
	var seg := 7
	var r := func(y: float) -> float: return lerpf(1.7, 0.42, minf(y / 13.0, 1.0))
	for k in seg:
		var ya := h * k / seg
		var yb := h * (k + 1) / seg
		for i in 4:
			var a := TAU * i / 4.0 + PI * 0.25
			var b := a + PI * 0.5
			var ra: float = r.call(ya)
			var rb: float = r.call(yb)
			var pa := Vector3(cos(a) * ra, ya, sin(a) * ra)
			var pb := Vector3(cos(a) * rb, yb, sin(a) * rb)
			var qa := Vector3(cos(b) * ra, ya, sin(b) * ra)
			var qb := Vector3(cos(b) * rb, yb, sin(b) * rb)
			s._beam(pa, pb, 0.13, PALE.darkened(0.25))
			s._beam(pa, qb, 0.06, PALE.darkened(0.3))
			s._beam(qa, pb, 0.06, PALE.darkened(0.3))
	for e: Array in [[14.0, 4.6], [16.8, 3.8], [19.6, 3.0]]:
		for side: float in [-1.0, 1.0]:
			s._beam(Vector3(0, e[0] + 0.7, 0), Vector3(side * e[1], e[0], 0), 0.1, PALE.darkened(0.25))
			s._beam(Vector3(0, e[0] - 0.1, 0), Vector3(side * e[1], e[0], 0), 0.1, PALE.darkened(0.25))
			s.deco(Vector3(0.16, 0.9, 0.16), Vector3(side * e[1], e[0] - 0.5, 0), FacilityShapes.RUST.lightened(0.1))
	for i in 4:
		var a := TAU * i / 4.0 + PI * 0.25
		s.box(Vector3(0.6, 0.5, 0.6), Vector3(cos(a) * 1.7, 0.0, sin(a) * 1.7), FacilityShapes.CONCRETE)
	solid(s, Vector3(2.4, 3.0, 2.4), Vector3(0, 1.4, 0))
	s.nodes.append({"kind": "beacon", "pos": Vector3(0, h + 0.2, 0)})
