## 작은 볼거리의 건물 모양(순수 계산, FacilityShapes가 부름): 주유소·농장·산불 감시탑·등대·채석장·추락한 수송기·야영지·난파선·중계소.
## 형식과 기본 조각(상자·벽·상자 전리품)은 FacilityShapes와 같다. +Z = 앞면.
class_name PlaceShapes
extends RefCounted

const T := FacilityShapes.T
const D := FacilityShapes.DETAIL
const PAINT_WHITE := Color(0.80, 0.78, 0.72)
const PAINT_RED := Color(0.56, 0.16, 0.12)
const ORANGE := Color(0.72, 0.33, 0.13)
const STEEL_GRAY := Color(0.42, 0.44, 0.45)
const SOIL := Color(0.19, 0.155, 0.12)
const HULL := Color(0.21, 0.32, 0.38)
const HULL_RED := Color(0.42, 0.17, 0.12)
const AIR_GREEN := Color(0.34, 0.38, 0.29)
const SOOT := Color(0.09, 0.085, 0.08)
const FIRE_TOP := 12.6
const LIGHT_TOP := 16.0
const LIGHT_R := 2.5


## 모르는 종류면 false.
static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"gas_shop": _gas_shop(s)
		"gas_canopy": _gas_canopy(s)
		"farm_barn": _farm_barn(s)
		"farm_field": _farm_field(s)
		"fire_tower": _fire_tower(s)
		"lighthouse": _lighthouse(s)
		"keeper_hut": _keeper_hut(s)
		"quarry_works": _quarry_works(s)
		"quarry_face": _quarry_face(s)
		"crash_front": _crash_front(s)
		"crash_tail": _crash_tail(s)
		"camp_site": _camp_site(s)
		"shipwreck": _shipwreck(s)
		"relay_hut": _relay_hut(s)
		_: return false
	return true


static func _solid(s: FacilityShapes, size: Vector3, pos: Vector3, basis := Basis()) -> void:
	s.boxes.append({"size": size, "xform": Transform3D(basis, pos), "mat": D, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})


## 바깥으로 살짝 나온 문·창 틀을 갖춘 네모 방. door = 문 폭, wins = 앞벽 창 [[u0, u1], …].
static func _room(s: FacilityShapes, w: float, d: float, h: float, door: float, wins: Array, mat: String) -> void:
	s.slab_floor(w - 0.3, d - 0.3)
	var front: Array = [[-door * 0.5, door * 0.5, 0.0, 2.3]]
	for u: Array in wins:
		front.append([u[0], u[1], 0.95, 2.1])
		s.window_trim(Vector3((u[0] + u[1]) * 0.5, 1.52, d * 0.5 - T * 0.5), Vector3.BACK, u[1] - u[0], 1.15)
	s.wall(Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, front, mat)
	s.wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [], mat)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - T * 0.5), 0, 0), false, d - 2.0 * T, h, [], mat)
	s.door_trim(Vector3(0, 0, d * 0.5 - T * 0.5), Vector3.BACK, door, 2.3)
	s.base_band(w, d, door)


# ---------------------------------------------------------------- 주유소

static func _gas_shop(s: FacilityShapes) -> void:
	var w := 11.0
	var d := 6.4
	var h := 3.2
	_room(s, w, d, h, 2.2, [[-4.7, -1.8], [1.8, 4.7]], FacilityShapes.PLASTER)
	s.box(Vector3(w + 0.4, 0.2, d + 0.4), Vector3(0, h + 0.1, 0), FacilityShapes.METAL)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w + 0.5, 0.62, 0.16), Vector3(0, h + 0.3, e * (d * 0.5 + 0.2)), ORANGE if e > 0.0 else PAINT_WHITE)
		s.deco(Vector3(0.16, 0.62, d + 0.5), Vector3(e * (w * 0.5 + 0.2), h + 0.3, 0), ORANGE)
	s.deco(Vector3(w + 0.52, 0.14, 0.18), Vector3(0, h + 0.12, d * 0.5 + 0.21), PAINT_WHITE)
	s.nodes.append({"kind": "metro_sign", "pos": Vector3(-2.9, h + 0.36, d * 0.5 + 0.3), "text": "주유소", "size": 0.44, "fit": 4.4})
	# 계산대와 진열대
	s.box(Vector3(2.8, 1.0, 0.7), Vector3(-3.2, 0.5, 1.1), D, true, FacilityShapes.WOOD)
	s.deco(Vector3(2.9, 0.06, 0.8), Vector3(-3.2, 1.03, 1.1), STEEL_GRAY)
	s.deco(Vector3(0.44, 0.34, 0.4), Vector3(-3.7, 1.22, 1.1), FacilityShapes.DARK)
	s.loot("shelf", 0.6, -2.6, 0.0)
	s.loot("shelf", 2.5, -2.6, 0.0, 0.8)
	s.loot("fridge", 4.7, -2.6, 0.0)
	s.loot("atm", -5.0, -0.9, 90.0)
	s.loot("toolbox", 4.7, 1.0, -90.0)
	s.loot("cabinet", -2.7, -2.7, 0.0, 0.7)
	s.deco(Vector3(0.7, 1.1, 0.7), Vector3(4.6, 0.55, d * 0.5 + 0.55), STEEL_GRAY)  # 얼음 통


static func _gas_canopy(s: FacilityShapes) -> void:
	var w := 11.0
	var d := 6.0
	var h := 4.5
	s.box(Vector3(w, 0.5, d), Vector3(0, h + 0.25, 0), FacilityShapes.METAL)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(w + 0.12, 0.44, 0.08), Vector3(0, h + 0.3, e * (d * 0.5 + 0.03)), ORANGE)
		s.deco(Vector3(0.08, 0.44, d + 0.12), Vector3(e * (w * 0.5 + 0.03), h + 0.3, 0), ORANGE)
		s.deco(Vector3(w + 0.14, 0.1, 0.1), Vector3(0, h + 0.3, e * (d * 0.5 + 0.04)), PAINT_WHITE)
	for x: float in [-3.0, 3.0]:
		s.box(Vector3(4.2, 0.16, 1.2), Vector3(x, 0.05, 0), FacilityShapes.CONCRETE)
		for u: float in [-1.7, 1.7]:
			s.box(Vector3(0.28, h, 0.28), Vector3(x + u, h * 0.5, 0), FacilityShapes.FRAME)
		# 주유기 두 대: 몸통·화면·호스(하나는 넘어짐)
		for u: float in [-0.7, 0.7]:
			var fallen := x > 0.0 and u > 0.0
			var b := Basis(Vector3.BACK, -1.32) if fallen else Basis()
			var at := Vector3(x + u + (0.5 if fallen else 0.0), 0.44 if fallen else 0.95, 0)
			s.box(Vector3(0.7, 1.65, 0.5), at, D, true, PAINT_WHITE.darkened(0.1), b)
			s.deco(Vector3(0.72, 0.36, 0.52), at + b * Vector3(0, 0.55, 0), ORANGE, b)
			for e: float in [-1.0, 1.0]:
				s.deco(Vector3(0.44, 0.26, 0.02), at + b * Vector3(0, 0.2, e * 0.26), FacilityShapes.DARK, b)
				s.deco(Vector3(0.07, 0.34, 0.1), at + b * Vector3(0.27, -0.12, e * 0.3), SOOT, b)
			if not fallen:
				s._beam(at + Vector3(0.36, 0.3, 0.1), at + Vector3(0.52, -0.62, 0.16), 0.04, SOOT)
				s._beam(at + Vector3(0.52, -0.62, 0.16), at + Vector3(0.36, -0.2, 0.3), 0.04, SOOT)
	# 길가 표지판
	var px := 9.6
	s.box(Vector3(0.3, 6.4, 0.3), Vector3(px, 3.1, 3.4), FacilityShapes.FRAME)
	s.deco(Vector3(0.36, 1.5, 2.6), Vector3(px, 5.7, 3.4), ORANGE)
	s.deco(Vector3(0.32, 1.2, 2.3), Vector3(px, 4.2, 3.4), PAINT_WHITE)
	for k in 3:
		s.deco(Vector3(0.34, 0.14, 1.7), Vector3(px, 3.85 + k * 0.34, 3.4), FacilityShapes.DARK)
	for e: float in [-1.0, 1.0]:
		s.nodes.append({"kind": "metro_sign", "pos": Vector3(px + e * 0.2, 5.7, 3.4), "yaw": e * PI * 0.5, "text": "주유소", "size": 0.7, "fit": 2.3})


# ---------------------------------------------------------------- 농장

static func _farm_barn(s: FacilityShapes) -> void:
	var w := 11.0
	var d := 8.2
	var h := 3.7
	s.box(Vector3(w - 0.3, 0.06, d - 0.3), Vector3.ZERO, FacilityShapes.FLOOR, false)
	s.wall(Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, [[-1.7, 1.7, 0.0, 3.0]], "shed_planks")
	s.wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [[-3.6, -2.4, 1.6, 2.6], [2.4, 3.6, 1.6, 2.6]], "shed_planks")
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - T * 0.5), 0, 0), false, d - 2.0 * T, h, [], "shed_planks")
	s._gable_roof(w, d, h, 33.0, FacilityShapes.METAL, "shed_planks")
	# 흰 테두리와 X자 문짝(양옆으로 열려 있음)
	for e: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			s.deco(Vector3(0.22, h, 0.22), Vector3(e * (w * 0.5 - 0.06), h * 0.5, z * (d * 0.5 - 0.06)), PAINT_WHITE)
		var c := Vector3(e * 2.75, 1.5, d * 0.5 + 0.09)
		s.deco(Vector3(1.8, 2.9, 0.08), c, PAINT_RED.darkened(0.15))
		for y: float in [-1.4, 1.4]:
			s.deco(Vector3(1.8, 0.14, 0.04), c + Vector3(0, y, 0.05), PAINT_WHITE)
		for a: float in [-1.0, 1.0]:
			s.deco(Vector3(0.14, 2.9, 0.04), c + Vector3(a * 0.83, 0, 0.05), PAINT_WHITE)
			s.deco(Vector3(0.12, 3.1, 0.03), c + Vector3(0, 0, 0.055), PAINT_WHITE, Basis(Vector3.BACK, a * 0.5))
	s.deco(Vector3(3.6, 0.16, 0.1), Vector3(0, 3.08, d * 0.5 + 0.04), PAINT_WHITE)
	# 안: 칸막이와 짚더미, 작업대
	for x: float in [-2.6, 2.6]:
		s.box(Vector3(0.1, 1.3, 2.8), Vector3(x, 0.65, -d * 0.5 + T + 1.4), "planks")
	for e: Array in [[-4.3, 0.4, 0.0], [-4.2, 0.4, 1.15], [-4.4, 1.2, 0.5], [3.4, 0.4, -3.1], [4.4, 0.4, -3.0]]:
		s.box(Vector3(1.4, 0.8, 1.0), Vector3(e[0], e[1], e[2]), D, true, Color(0.62, 0.50, 0.25).darkened(s.rng.randf() * 0.15), Basis(Vector3.UP, s.rng.randf_range(-0.08, 0.08)))
	s.loot("parts_crate", 0.0, -d * 0.5 + 0.75, 0.0)
	s.loot("toolbox", -1.7, -d * 0.5 + 0.6, 0.0)
	s.loot("crate", 4.5, 1.2, -90.0)
	s.loot("crate", 1.6, -d * 0.5 + 0.8, 8.0, 0.6)
	s.loot("wardrobe", 4.9, 2.7, -90.0, 0.7)
	# 사일로
	var at := Vector3(7.7, 0, -1.2)
	PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(1.6, -0.2), Vector2(1.6, 6.6), Vector2(1.35, 7.3), Vector2(0.7, 7.85), Vector2(0, 8.0)], 14, PAINT_WHITE.darkened(0.12))
	for y: float in [0.6, 1.9, 3.2, 4.5, 5.8]:
		PlantShapes.lathe(s, Transform3D(Basis(), at), [Vector2(1.6, y), Vector2(1.66, y), Vector2(1.66, y + 0.1), Vector2(1.6, y + 0.1)], 14, FacilityShapes.RUST)
	PlantShapes.solid_round(s, at, 1.6, 7.0)


static func _farm_field(s: FacilityShapes) -> void:
	for r in 5:
		var z := -4.2 + r * 2.1
		for k in 6:  # 이랑: 조금씩 어긋난 흙 두둑
			var x := -5.2 + k * 2.08
			var c := SOIL.lightened(s.rng.randf() * 0.05)
			var side := s.rng.randf_range(-0.06, 0.06)
			for e: float in [-1.0, 1.0]:  # 비스듬한 두 면이 만나 둥근 두둑
				s.deco(Vector3(2.16, 0.12, 0.62), Vector3(x, 0.05, z + side + e * 0.24), c, Basis(Vector3.RIGHT, e * s.rng.randf_range(0.36, 0.46)) * Basis(Vector3.UP, s.rng.randf_range(-0.03, 0.03)))
	# 울타리: 앞뒤와 바깥쪽, 군데군데 부서짐
	for e: Array in [[-6.0, -5.9, 6.6, -5.9], [6.9, -5.4, 6.9, 5.6], [6.4, 6.0, -6.0, 6.0]]:
		var a := Vector3(e[0], 0, e[1])
		var b := Vector3(e[2], 0, e[3])
		var n := int(a.distance_to(b) / 2.1)
		for i in n + 1:
			var p := a.lerp(b, i / float(n))
			s.box(Vector3(0.12, 1.25, 0.12), p + Vector3.UP * 0.5, "planks", true, Color.WHITE, Basis(Vector3.BACK, s.rng.randf_range(-0.07, 0.07)))
			if i < n and s.rng.randf() < 0.78:
				var q := a.lerp(b, (i + 1) / float(n))
				for y: float in [0.45, 0.9]:
					s._beam(p + Vector3.UP * (y + s.rng.randf_range(-0.06, 0.06)), q + Vector3.UP * (y + s.rng.randf_range(-0.06, 0.06)), 0.08, FacilityShapes.WOOD)
	# 허수아비
	var c := Vector3(-0.6, 0, -2.1)
	s.box(Vector3(0.09, 2.1, 0.09), c + Vector3.UP * 0.95, "planks")
	s.deco(Vector3(1.6, 0.08, 0.08), c + Vector3.UP * 1.5, FacilityShapes.WOOD)
	s.deco(Vector3(0.52, 0.7, 0.26), c + Vector3.UP * 1.3, Color(0.35, 0.28, 0.42))
	s.deco(Vector3(0.3, 0.32, 0.28), c + Vector3.UP * 1.87, FacilityShapes.BAG)
	PlantShapes.drum(s, Transform3D(Basis(Vector3.BACK, 0.1), c + Vector3.UP * 2.02), 0.34, 0.05, 10, FacilityShapes.WOOD.darkened(0.3))
	PlantShapes.drum(s, Transform3D(Basis(Vector3.BACK, 0.1), c + Vector3.UP * 2.05), 0.18, 0.2, 10, FacilityShapes.WOOD.darkened(0.3))


# ---------------------------------------------------------------- 산불 감시탑

## 바닥 판에 사다리 구멍(가운데 z = hz)을 비운다.
static func _holed_floor(s: FacilityShapes, half: float, hz: float, top: float, mat: String, thick := 0.16) -> void:
	var hh := PieceShapes.HATCH_HOLE * 0.5
	s._slab(-half, half, -half, hz - hh, top - thick, thick, mat)
	s._slab(-half, half, hz + hh, half, top - thick, thick, mat)
	s._slab(-half, -hh, hz - hh, hz + hh, top - thick, thick, mat)
	s._slab(hh, half, hz - hh, hz + hh, top - thick, thick, mat)


static func _fire_tower(s: FacilityShapes) -> void:
	var top := FIRE_TOP
	var foot := 2.5
	var head := 1.75
	var half := 2.5  # 난간 있는 둘레 바닥
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var a := Vector3(sx * foot, -0.3, sz * foot)
			var b := Vector3(sx * head, top, sz * head)
			s.boxes.append({"size": Vector3(0.26, 0.26, a.distance_to(b)), "xform": Transform3D(Basis.looking_at((b - a).normalized(), Vector3.RIGHT), (a + b) * 0.5), "mat": "wood_beam", "color": Color.WHITE, "collide": true, "nav": true})
			s.box(Vector3(0.9, 0.3, 0.9), Vector3(sx * foot, 0.0, sz * foot), FacilityShapes.CONCRETE)
	var lv := 4
	for k in lv:  # 층마다 가로대와 가새(사다리가 있는 앞쪽은 가로대만)
		var y0 := top * k / lv + 0.4
		var y1 := top * (k + 1) / lv - 0.1
		var r0 := lerpf(foot, head, y0 / top)
		var r1 := lerpf(foot, head, y1 / top)
		for i in 4:
			var q := Basis(Vector3.UP, PI * 0.5 * i)
			s._beam(q * Vector3(-r1, y1, r1), q * Vector3(r1, y1, r1), 0.14, FacilityShapes.WOOD.darkened(0.1))
			if i != 0:
				s._beam(q * Vector3(-r0, y0, r0), q * Vector3(r1, y1, r1), 0.1, FacilityShapes.WOOD)
				s._beam(q * Vector3(r0, y0, r0), q * Vector3(-r1, y1, r1), 0.1, FacilityShapes.WOOD)
	var hz := 1.75
	_holed_floor(s, half, hz, top, "planks")
	# 난간
	for e: float in [-1.0, 1.0]:
		for y: float in [0.5, 1.02]:
			s.deco(Vector3(half * 2.0, 0.09, 0.09), Vector3(0, top + y, e * (half - 0.05)), FacilityShapes.WOOD)
			s.deco(Vector3(0.09, 0.09, half * 2.0), Vector3(e * (half - 0.05), top + y, 0), FacilityShapes.WOOD)
		_solid(s, Vector3(half * 2.0, 1.05, 0.1), Vector3(0, top + 0.52, e * (half - 0.05)))
		_solid(s, Vector3(0.1, 1.05, half * 2.0), Vector3(e * (half - 0.05), top + 0.52, 0))
		for k in 5:
			s.deco(Vector3(0.1, 1.05, 0.1), Vector3(-half + 0.05 + k * (half - 0.05) * 0.5, top + 0.52, e * (half - 0.05)), FacilityShapes.WOOD.darkened(0.15))
	# 사방이 트인 감시 초소: 허리벽, 기둥, 모임지붕
	var c := Vector3(0, top, -0.75)
	var hw := 1.45
	var hd := 1.35
	s.box(Vector3(hw * 2.0, 0.95, 0.08), c + Vector3(0, 0.47, -hd), "planks")
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.08, 0.95, hd * 2.0), c + Vector3(e * hw, 0.47, 0), "planks")
		for z: float in [-1.0, 1.0]:
			s.box(Vector3(0.13, 2.3, 0.13), c + Vector3(e * hw, 1.15, z * hd), "wood_beam")
		s.deco(Vector3(0.05, 1.3, 0.05), c + Vector3(e * hw * 0.33, 1.6, -hd), FacilityShapes.WOOD)
	var roof := PackedVector3Array()
	var tip := c + Vector3(0, 3.5, 0)
	var q := [c + Vector3(-2.0, 2.3, -1.9), c + Vector3(2.0, 2.3, -1.9), c + Vector3(2.0, 2.3, 1.9), c + Vector3(-2.0, 2.3, 1.9)]
	for i in 4:
		BuildingGen._add_tri(roof, q[i], q[(i + 1) % 4], tip, c + Vector3(0, 2.4, 0))
	BuildingGen._add_quad(roof, q[0], q[1], q[2], q[3], tip)
	s.tris.append(["metal_sheet", roof, Color.WHITE])
	s.boxes.append({"size": Vector3(3.8, 0.3, 3.6), "xform": Transform3D(Basis(), c + Vector3(0, 2.5, 0)), "mat": D, "color": Color.WHITE, "collide": true, "nav": false, "hidden": true})
	s.nodes.append({"kind": "ladder", "pos": Vector3(0, top, hz), "height": top})
	s.nodes.append({"kind": "lookout", "pos": c + Vector3(0, 0, 0.1)})
	s.loot("army_locker", 1.05, -1.75, 0.0, 1.0, top)
	s.loot("crate", -0.85, -1.55, 0.0, 0.8, top)
	# 아래: 장작과 공구
	s.loot("toolbox", 3.6, -2.4, -60.0, 0.8)
	for r in 3:
		for k in 5 - r:
			PlantShapes.pipe(s, Vector3(-4.4, 0.13 + r * 0.22, -1.0 + k * 0.26 + r * 0.13), Vector3(-3.2, 0.13 + r * 0.22, -1.0 + k * 0.26 + r * 0.13), 0.12, FacilityShapes.WOOD.darkened(s.rng.randf() * 0.3), 6)
	_solid(s, Vector3(1.2, 0.7, 1.3), Vector3(-3.8, 0.35, -0.5))


# ---------------------------------------------------------------- 등대

static func _lighthouse(s: FacilityShapes) -> void:
	var top := LIGHT_TOP
	var n := 8
	var side := 2.0 * LIGHT_R * tan(PI / n)
	var bands := 5
	for i in n:
		var b := Basis(Vector3.UP, TAU * i / n)
		var out := b * Vector3.BACK
		var y0 := 2.4 if i == 0 else -0.3  # 앞면은 문
		_solid(s, Vector3(side + 0.1, top - y0, 0.3), out * LIGHT_R + Vector3.UP * (top + y0) * 0.5, b)
		for k in bands:
			var a0 := maxf(top * k / bands, y0)
			var a1 := top * (k + 1) / bands
			s.deco(Vector3(side + 0.12, a1 - a0, 0.3), out * LIGHT_R + Vector3.UP * (a0 + a1) * 0.5, PAINT_RED if k % 2 == 1 else PAINT_WHITE, b)
		if i % 2 == 1:
			s.deco(Vector3(0.5, 0.9, 0.06), out * (LIGHT_R + 0.16) + Vector3.UP * (4.4 + i * 1.3), FacilityShapes.DARK, b)
		if i != 0:
			s.deco(Vector3(side + 0.25, 0.5, 0.5), out * (LIGHT_R + 0.08) + Vector3.UP * 0.1, Color(0.4, 0.4, 0.38), b)
	s.door_trim(Vector3(0, 0, LIGHT_R), Vector3.BACK, side - 0.1, 2.4, FacilityShapes.DARK)
	s.slab_floor(3.6, 3.6)
	var half := 3.1
	var hz := 1.0
	_holed_floor(s, half, hz, top + 0.2, FacilityShapes.CONCRETE, 0.25)
	var y := top + 0.2
	for e: float in [-1.0, 1.0]:
		for u: float in [0.55, 1.05]:
			s.deco(Vector3(half * 2.0, 0.06, 0.06), Vector3(0, y + u, e * (half - 0.05)), FacilityShapes.DARK)
			s.deco(Vector3(0.06, 0.06, half * 2.0), Vector3(e * (half - 0.05), y + u, 0), FacilityShapes.DARK)
		_solid(s, Vector3(half * 2.0, 1.1, 0.1), Vector3(0, y + 0.55, e * (half - 0.05)))
		_solid(s, Vector3(0.1, 1.1, half * 2.0), Vector3(e * (half - 0.05), y + 0.55, 0))
		for k in 7:
			s.deco(Vector3(0.05, 1.1, 0.05), Vector3((k / 6.0 - 0.5) * (half * 2.0 - 0.1), y + 0.55, e * (half - 0.05)), FacilityShapes.DARK)
			s.deco(Vector3(0.05, 1.1, 0.05), Vector3(e * (half - 0.05), y + 0.55, (k / 6.0 - 0.5) * (half * 2.0 - 0.1)), FacilityShapes.DARK)
		for z: float in [-1.0, 1.0]:  # 등실 기둥
			s.box(Vector3(0.14, 2.7, 0.14), Vector3(e * 1.75, y + 1.35, z * 1.75), D, true, FacilityShapes.DARK)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI / 8.0), Vector3(0, y + 2.7, 0)), [Vector2(0, 0), Vector2(2.9, 0), Vector2(2.8, 0.25), Vector2(1.6, 1.1), Vector2(0.35, 1.7), Vector2(0.3, 2.1), Vector2(0, 2.3)], 8, PAINT_RED)
	_solid(s, Vector3(3.8, 0.4, 3.8), Vector3(0, y + 2.95, 0))
	s.nodes.append({"kind": "ladder", "pos": Vector3(0, y, hz), "height": y})
	# 등과 받침
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, y, -0.7)), 0.5, 1.0, 12, STEEL_GRAY)
	_solid(s, Vector3(0.8, 1.9, 0.8), Vector3(0, y + 0.95, -0.7))
	s.nodes.append({"kind": "light_beam", "pos": Vector3(0, y + 1.55, -0.7)})
	s.nodes.append({"kind": "lookout", "pos": Vector3(-2.2, y, 1.9), "yaw": PI * 0.75})
	s.loot("crate", -1.0, -1.1, 0.0)
	s.loot("toolbox", 1.2, -1.2, 0.0, 0.8)


static func _keeper_hut(s: FacilityShapes) -> void:
	var w := 5.8
	var d := 5.0
	var h := 2.7
	_room(s, w, d, h, 2.0, [], FacilityShapes.PLASTER)
	s._gable_roof(w, d, h, 30.0, "roof_tiles", FacilityShapes.PLASTER)
	s.deco(Vector3(1.9, 0.5, 0.85), Vector3(1.75, 0.35, -1.75), FacilityShapes.WOOD)
	s.deco(Vector3(1.8, 0.16, 0.8), Vector3(1.75, 0.66, -1.75), FacilityShapes.MATTRESS)
	_solid(s, Vector3(1.9, 0.7, 0.85), Vector3(1.75, 0.35, -1.75))
	s.loot("cabinet", -1.7, -2.0, 0.0)
	s.loot("wardrobe", -2.35, 0.2, 90.0)
	s.loot("medcabinet", 2.5, 0.5, -90.0, 0.7)
	s.loot("backpack", 0.2, -1.9, 20.0, 0.6)


# ---------------------------------------------------------------- 채석장

static func _quarry_works(s: FacilityShapes) -> void:
	var h := 7.6
	# 선별기 탑: 강철 뼈대와 깔때기
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			s.box(Vector3(0.3, h, 0.3), Vector3(sx * 1.9, h * 0.5 - 0.1, sz * 1.9), FacilityShapes.FRAME)
	for y: float in [2.6, 5.2]:
		for i in 4:
			var q := Basis(Vector3.UP, PI * 0.5 * i)
			s._beam(q * Vector3(-1.9, y, 1.9), q * Vector3(1.9, y, 1.9), 0.18, FacilityShapes.FRAMECOL)
			s._beam(q * Vector3(-1.9, y - 2.4, 1.9), q * Vector3(1.9, y, 1.9), 0.09, FacilityShapes.RUST)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3.ZERO), [Vector2(0.6, 3.4), Vector2(2.5, 5.4), Vector2(2.5, 7.0)], 4, FacilityShapes.YELLOW.darkened(0.25))
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3.ZERO), [Vector2(0.55, 3.4), Vector2(2.42, 5.4), Vector2(2.42, 7.0)], 4, FacilityShapes.RUST, D, true)
	s.box(Vector3(4.6, 0.16, 4.6), Vector3(0, h + 0.3, 0), FacilityShapes.METAL)
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.16, 1.2, 0.16), Vector3(e * 1.9, 7.2, 1.9), FacilityShapes.FRAMECOL)
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(0.1, -0.1, 0)), [Vector2(1.8, 0), Vector2(1.2, 0.7), Vector2(0.3, 1.25), Vector2(0, 1.3)], 9, Color(0.4, 0.38, 0.35))
	PlantShapes.solid_round(s, Vector3(0.1, 0, 0), 1.2, 0.9)
	# 컨베이어: 탑 위로 오르는 비탈
	var a := Vector3(8.0, 0.9, 1.6)
	var b := Vector3(1.6, 7.0, 0.0)
	var dir := (b - a).normalized()
	var bs := Basis.looking_at(dir, Vector3.UP)
	s.boxes.append({"size": Vector3(1.0, 0.16, a.distance_to(b)), "xform": Transform3D(bs, (a + b) * 0.5), "mat": D, "color": SOOT, "collide": true, "nav": false})
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.12, 0.34, a.distance_to(b)), (a + b) * 0.5 + bs * Vector3(e * 0.55, 0.05, 0), FacilityShapes.YELLOW.darkened(0.2), bs)
	for k in 3:
		var p := a.lerp(b, 0.15 + k * 0.27)
		for e: float in [-1.0, 1.0]:
			s.box(Vector3(0.12, p.y, 0.12), Vector3(p.x, p.y * 0.5 - 0.1, p.z + e * 0.5), FacilityShapes.FRAME)
	s.loot("ore_bin", -3.4, 1.2, -90.0)
	s.loot("ore_bin", 3.4, -2.2, 0.0, 0.8)
	s.loot("parts_crate", -3.2, -1.6, -80.0)
	s.loot("toolbox", 3.6, 3.2, -30.0)
	s.loot("army_locker", -3.2, -3.0, -110.0, 0.4)


## 깎아 낸 절벽: 어긋나게 쌓인 큰 바위 단(위로 갈수록 뒤로 물러남).
static func _quarry_face(s: FacilityShapes) -> void:
	for tier in 3:
		var x := -6.6 + tier * 0.7
		while x < 7.0 - tier * 0.7:
			var w := s.rng.randf_range(1.9, 3.2)
			var h := s.rng.randf_range(1.5, 2.1)
			var at := Vector3(x + w * 0.5, tier * 1.55 + h * 0.5 - 0.5, 1.3 - tier * 1.35 + s.rng.randf_range(-0.25, 0.25))
			_rock(s, at, Vector3(w * 1.12, h * 1.15, 2.6))
			x += w
	_solid(s, Vector3(13.6, 1.4, 4.6), Vector3(0.2, 0.6, 0.1))
	_solid(s, Vector3(12.4, 1.6, 3.2), Vector3(0.2, 2.0, -0.7))
	_solid(s, Vector3(10.8, 1.6, 2.0), Vector3(0.2, 3.5, -1.3))


## 모서리가 깨진 바윗덩이.
static func _rock(s: FacilityShapes, at: Vector3, size: Vector3) -> void:
	var b := Basis(Vector3.UP, s.rng.randf_range(-0.22, 0.22)) * Basis(Vector3.RIGHT, s.rng.randf_range(-0.1, 0.1))
	var rings: Array = []
	for r: Array in [[-0.5, 0.92], [-0.1, 1.0], [0.3, 0.92], [0.5, 0.66]]:
		var ring: Array = []
		for k in 8:
			var ang := TAU * (k + 0.5) / 8.0
			var c := Vector2(cos(ang), sin(ang))
			c /= maxf(absf(c.x), absf(c.y))  # 네모에 가깝게
			c *= 0.5 * float(r[1]) * s.rng.randf_range(0.84, 1.03)
			ring.append(at + b * Vector3(c.x * size.x, (float(r[0]) + s.rng.randf_range(-0.05, 0.05)) * size.y, c.y * size.z))
		rings.append(ring)
	var shade := Color(0.47, 0.44, 0.40).darkened(s.rng.randf() * 0.18)
	for r in 3:
		var t := PackedVector3Array()
		for k in 8:
			BuildingGen._add_quad(t, rings[r][k], rings[r][(k + 1) % 8], rings[r + 1][(k + 1) % 8], rings[r + 1][k], at)
		s.tris.append([D, t, shade.darkened((2 - r) * 0.05)])
	var cap := PackedVector3Array()
	for k in 8:
		BuildingGen._add_tri(cap, rings[3][k], rings[3][(k + 1) % 8], at + b * Vector3(0, size.y * 0.52, 0), at)
	s.tris.append([D, cap, shade.lightened(0.08)])


# ---------------------------------------------------------------- 추락한 수송기

## 누운 원통(축 = X). 안팎이 다 보이게 두 겹.
static func _tube(s: FacilityShapes, xf: Transform3D, x0: float, x1: float, r0: float, r1: float, color: Color) -> void:
	var lie := xf * Transform3D(Basis(Vector3.BACK, -PI * 0.5), Vector3(x0, 0, 0))
	PlantShapes.lathe(s, lie, [Vector2(r0, 0), Vector2(r1, x1 - x0)], 16, color)
	PlantShapes.lathe(s, lie, [Vector2(r0 - 0.07, 0), Vector2(r1 - 0.07, x1 - x0)], 16, color.darkened(0.45), D, true)


static func _crash_front(s: FacilityShapes) -> void:
	var r := 1.75
	var xf := Transform3D(Basis(Vector3.BACK, 0.03), Vector3(0, 1.45, 0))
	# 기수(-X) → 찢긴 끝(+X)
	_tube(s, xf, -4.6, -1.6, r, r, AIR_GREEN)
	_tube(s, xf, -1.6, -1.2, r + 0.02, r + 0.02, PAINT_WHITE.darkened(0.25))
	_tube(s, xf, -1.2, 3.4, r, r, AIR_GREEN)
	var nose := xf * Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(-4.6, 0, 0))
	PlantShapes.lathe(s, nose, [Vector2(r, 0), Vector2(1.62, 0.7), Vector2(1.25, 1.5), Vector2(0.7, 2.1), Vector2(0, 2.35)], 16, AIR_GREEN.darkened(0.12))
	for k in 4:  # 조종석 창
		var a := -0.75 + k * 0.5
		s.deco(Vector3(0.62, 0.05, 0.62), xf * Vector3(-5.45, 1.28 * cos(a), 1.36 * sin(a)), BuildingGen.GLASS, xf.basis * Basis(Vector3.RIGHT, a) * Basis(Vector3.BACK, 0.42))
	for k in 9:  # 찢긴 가장자리의 휜 철판과 뼈대
		var a := TAU * k / 9.0
		var out := Vector3(0, cos(a), sin(a))
		if out.y < -0.55:
			continue
		s.deco(Vector3(s.rng.randf_range(0.6, 1.3), 0.05, 0.62), xf * (Vector3(3.75, 0, 0) + out * (r + 0.1)), AIR_GREEN.darkened(s.rng.randf_range(0.2, 0.5)), xf.basis * Basis(Vector3.RIGHT, a) * Basis(Vector3.BACK, s.rng.randf_range(0.1, 0.6)))
	for x: float in [-3.4, -1.4, 0.6, 2.6]:
		for k in 7:
			var a := lerpf(-1.9, 1.9, k / 6.0)
			s.deco(Vector3(0.08, 0.08, 0.95), xf * Vector3(x, cos(a) * (r - 0.12), sin(a) * (r - 0.12)), STEEL_GRAY, xf.basis * Basis(Vector3.RIGHT, a))
	# 바닥과 벽 충돌
	s.box(Vector3(8.4, 0.12, 2.5), Vector3(-0.6, 0.3, 0), FacilityShapes.STEEL)
	for e: float in [-1.0, 1.0]:
		_solid(s, Vector3(8.6, 2.7, 0.2), Vector3(-0.6, 1.5, e * (r - 0.1)))
	_solid(s, Vector3(2.6, 2.8, 2.8), Vector3(-5.6, 1.4, 0))
	s.boxes.append({"size": Vector3(8.4, 0.2, 2.6), "xform": Transform3D(Basis(), Vector3(-0.6, 3.2, 0)), "mat": D, "color": Color.WHITE, "collide": true, "nav": false, "hidden": true})
	s.box(Vector3(1.1, 0.1, 2.3), Vector3(4.0, 0.12, 0), FacilityShapes.STEEL, true, Color.WHITE, Basis(Vector3.BACK, -0.3))  # 밟고 오르는 철판
	# 부러진 날개(한쪽은 땅에 박힘)와 엔진
	var wing := Basis(Vector3.RIGHT, 0.16) * Basis(Vector3.UP, 0.12)
	s.box(Vector3(2.5, 0.24, 6.4), Vector3(-0.8, 2.3, 4.7), D, true, AIR_GREEN.darkened(0.08), wing)
	s.deco(Vector3(0.5, 0.26, 6.2), Vector3(0.35, 2.3, 4.8), AIR_GREEN.darkened(0.3), wing)
	PlantShapes.pipe(s, Vector3(-2.6, 1.7, 5.4), Vector3(0.0, 1.7, 5.2), 0.52, AIR_GREEN.darkened(0.25), 12)
	for k in 3:
		s.deco(Vector3(0.06, 1.5, 0.22), Vector3(-2.7, 1.7, 5.4) + Basis(Vector3.RIGHT, TAU * k / 3.0 + 0.3) * Vector3(0, 0.75, 0), SOOT, Basis(Vector3.RIGHT, TAU * k / 3.0 + 0.3))
	s.deco(Vector3(2.0, 0.22, 2.2), Vector3(-0.2, 0.35, -3.0), AIR_GREEN.darkened(0.2), Basis(Vector3.RIGHT, -0.5) * Basis(Vector3.UP, 0.4))
	s.loot("ammo_crate", -3.6, -0.75, 0.0, 1.0, 0.36)
	s.loot("army_locker", -2.2, -1.05, 0.0, 0.9, 0.36)
	s.loot("med_crate", -3.4, 0.8, 180.0, 0.9, 0.36)
	s.loot("ammo_crate", 0.2, 0.95, 180.0, 0.7, 0.36)
	s.loot("army_locker", 1.4, -1.05, 0.0, 0.5, 0.36)


static func _crash_tail(s: FacilityShapes) -> void:
	var xf := Transform3D(Basis(Vector3.UP, 0.5) * Basis(Vector3.BACK, -0.1) * Basis(Vector3.RIGHT, 0.2), Vector3(0, 1.5, 0))
	_tube(s, xf, -2.4, 0.4, 1.6, 1.35, AIR_GREEN)
	_tube(s, xf, 0.4, 3.6, 1.35, 0.55, AIR_GREEN)
	s.boxes.append({"size": Vector3(1.7, 3.4, 0.2), "xform": xf * Transform3D(Basis(Vector3.BACK, -0.35), Vector3(2.9, 2.1, 0)), "mat": D, "color": AIR_GREEN.darkened(0.05), "collide": true, "nav": true})
	s.deco(Vector3(0.5, 1.0, 0.22), xf * Vector3(3.7, 3.0, 0), PAINT_WHITE.darkened(0.2), xf.basis * Basis(Vector3.BACK, -0.35))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(1.3, 0.14, 2.5), xf * Vector3(3.0, 0.35, e * 1.5), AIR_GREEN.darkened(0.12), xf.basis)
	_solid(s, Vector3(5.6, 2.4, 1.9), xf * Vector3(0.7, -0.3, 0), xf.basis)
	# 그을린 자국과 흩어진 철판
	for k in 7:
		var p := Vector3(s.rng.randf_range(-6.4, -1.8), 0.05, s.rng.randf_range(-2.6, 4.4))
		s.deco(Vector3(s.rng.randf_range(0.5, 1.3), 0.05, s.rng.randf_range(0.4, 0.9)), p, AIR_GREEN.darkened(s.rng.randf_range(0.1, 0.6)), Basis(Vector3.UP, s.rng.randf() * TAU) * Basis(Vector3.RIGHT, s.rng.randf_range(-0.3, 0.3)))
	s.loot("ammo_crate", -3.4, 1.2, 70.0)
	s.loot("army_locker", -2.0, 3.6, 200.0, 0.4)
	s.loot("parts_crate", 1.4, 3.0, 160.0)


# ---------------------------------------------------------------- 야영지

static func _tent(s: FacilityShapes, at: Vector3, yaw: float, c: Color) -> void:
	var q := Basis(Vector3.UP, yaw)
	var long := 2.7
	var hw := 1.15
	var h := 1.55
	var side := Vector2(hw, h).length()
	for e: float in [-1.0, 1.0]:
		var b := q * Basis(Vector3.BACK, e * atan2(h, hw) * -1.0)
		s.box(Vector3(side, 0.04, long), at + q * Vector3(e * hw * 0.5, h * 0.5, 0), D, true, c.darkened(0.0 if e > 0.0 else 0.12), b)
	var back := PackedVector3Array()
	BuildingGen._add_tri(back, at + q * Vector3(-hw, 0, -long * 0.5), at + q * Vector3(hw, 0, -long * 0.5), at + q * Vector3(0, h, -long * 0.5), at)
	s.tris.append([D, back, c.darkened(0.2)])
	s.deco(Vector3(hw * 1.8, 0.05, long * 0.94), at + Vector3.UP * 0.03, c.darkened(0.45), q)
	s.deco(Vector3(0.75, 0.1, 1.9), at + q * Vector3(0.05, 0.1, -0.2), FacilityShapes.OLIVE.darkened(0.1), q)
	for z: float in [-1.0, 1.0]:
		s._beam(at + q * Vector3(0, h, z * long * 0.5), at + q * Vector3(0, 0, z * (long * 0.5 + 0.8)), 0.02, PAINT_WHITE)


static func _camp_site(s: FacilityShapes) -> void:
	var cols := [Color(0.62, 0.32, 0.14), Color(0.24, 0.38, 0.45), Color(0.38, 0.42, 0.24)]
	_tent(s, Vector3(-3.6, 0, -1.8), 0.9, cols[s.rng.randi() % 3])
	_tent(s, Vector3(3.2, 0, -2.6), -0.7, cols[s.rng.randi() % 3])
	# 불 피운 자리와 통나무 의자
	for k in 9:
		var a := TAU * k / 9.0
		s.deco(Vector3(0.28, 0.22, 0.24), Vector3(cos(a) * 0.62, 0.06, sin(a) * 0.62 + 0.8), Color(0.42, 0.41, 0.39).darkened(s.rng.randf() * 0.2), Basis(Vector3.UP, -a + 0.3))
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 0.0, 0.8)), 0.5, 0.05, 10, SOOT)
	for k in 4:
		s._beam(Vector3(cos(k * 1.6) * 0.45, 0.06, 0.8 + sin(k * 1.6) * 0.45), Vector3(0, 0.3, 0.8), 0.08, SOOT.lightened(0.08))
	for e: Array in [[-1.6, 1.9, 0.6], [1.7, 1.7, -0.5]]:
		var q := Basis(Vector3.UP, e[2])
		var p := Vector3(e[0], 0.2, e[1])
		PlantShapes.pipe(s, p + q * Vector3(-0.85, 0, 0), p + q * Vector3(0.85, 0, 0), 0.2, FacilityShapes.WOOD.darkened(0.5), 10)
		_solid(s, Vector3(1.7, 0.4, 0.4), p, q)
	# 빨랫줄
	for x: float in [-1.6, 1.6]:
		s.box(Vector3(0.09, 1.9, 0.09), Vector3(x, 0.9, -4.6), "planks")
	s._beam(Vector3(-1.6, 1.75, -4.6), Vector3(1.6, 1.75, -4.6), 0.02, PAINT_WHITE)
	for k in 3:
		s.deco(Vector3(0.6, 0.75, 0.03), Vector3(-0.95 + k * 0.9, 1.36, -4.6), [Color(0.5, 0.5, 0.46), Color(0.42, 0.24, 0.2), Color(0.26, 0.32, 0.42)][k], Basis(Vector3.RIGHT, 0.08))
	s.loot("backpack", -2.3, 0.2, 40.0)
	s.loot("backpack", 1.7, -0.9, -30.0, 0.8)
	s.loot("crate", 4.7, 0.4, -70.0, 0.8)
	s.loot("cooler", -0.6, -2.6, 12.0)


# ---------------------------------------------------------------- 난파선

static func _shipwreck(s: FacilityShapes) -> void:
	var tilt := Transform3D(Basis(Vector3.UP, 0.06) * Basis(Vector3.RIGHT, 0.13) * Basis(Vector3.BACK, 0.035), Vector3(0, -0.55, -0.8))
	var stations := [[-7.4, 0.15, 3.3], [-6.4, 1.15, 3.0], [-4.6, 1.95, 2.7], [-1.5, 2.3, 2.5], [2.5, 2.3, 2.5], [5.4, 2.05, 2.6], [6.4, 1.75, 2.75]]  # [x, 반폭, 뱃전 높이]
	var paint := [[0.0, 0.0], [0.72, 0.28], [0.93, 0.55], [1.0, 1.0]]  # [폭 비율, 높이 비율] 용골 → 뱃전
	for i in stations.size() - 1:
		var a: Array = stations[i]
		var b: Array = stations[i + 1]
		for e: float in [-1.0, 1.0]:
			for k in 3:
				var pt := func(st: Array, r: Array) -> Vector3: return tilt * Vector3(st[0], float(st[2]) * float(r[1]), e * float(st[1]) * float(r[0]))
				var t := PackedVector3Array()
				var ref := tilt * Vector3((a[0] + b[0]) * 0.5, 2.2, 0)
				if i == 3 and e > 0.0 and k == 1:
					continue  # 옆구리에 난 구멍
				BuildingGen._add_quad(t, pt.call(a, paint[k]), pt.call(b, paint[k]), pt.call(b, paint[k + 1]), pt.call(a, paint[k + 1]), ref)
				s.tris.append([D, t, (HULL_RED if k == 0 else HULL).darkened(s.rng.randf() * 0.12)])
			# 뱃전 띠
			s._beam(tilt * Vector3(a[0], a[2], e * float(a[1])), tilt * Vector3(b[0], b[2], e * float(b[1])), 0.16, PAINT_WHITE.darkened(0.12))
		var mid := (float(a[1]) + float(b[1])) * 0.5
		var ln: float = b[0] - a[0]
		_solid(s, Vector3(ln, 1.9, mid * 1.8), tilt * Vector3((a[0] + b[0]) * 0.5, 0.95, 0), tilt.basis)
		s.box(Vector3(ln + 0.02, 0.1, mid * 1.86), tilt * Vector3((a[0] + b[0]) * 0.5, 1.95, 0), "planks", true, Color.WHITE, tilt.basis)
		for e: float in [-1.0, 1.0]:  # 뱃전 벽(오르는 자리는 비움)
			if not (e > 0.0 and i == 4):
				_solid(s, Vector3(ln, 0.7, 0.14), tilt * Vector3((a[0] + b[0]) * 0.5, 2.3, e * mid * 0.97), tilt.basis)
	# 고물 판
	var st: Array = stations[6]
	s.box(Vector3(0.12, 2.0, float(st[1]) * 1.8), tilt * Vector3(6.4, 1.75, 0), D, true, HULL.darkened(0.1), tilt.basis)
	# 조타실
	var c := Vector3(3.6, 2.0, -0.2)
	for e: Array in [[Vector3(0.1, 2.0, 2.3), Vector3(1.25, 1.0, 0)], [Vector3(2.5, 1.0, 0.1), Vector3(0, 0.5, -1.1)], [Vector3(0.1, 1.0, 2.3), Vector3(-1.2, 0.5, 0)]]:
		s.box(e[0], tilt * (c + (e[1] as Vector3)), D, true, PAINT_WHITE, tilt.basis)
	for sx: float in [-1.2, 1.2]:
		for sz: float in [-1.1, 1.1]:
			s.deco(Vector3(0.12, 2.0, 0.12), tilt * (c + Vector3(sx, 1.0, sz)), PAINT_WHITE.darkened(0.1), tilt.basis)
	s.box(Vector3(3.0, 0.12, 2.8), tilt * (c + Vector3(0, 2.06, 0)), D, true, HULL_RED, tilt.basis)
	# 부러진 돛대와 줄
	s._beam(tilt * Vector3(-1.6, 1.9, 0), tilt * Vector3(-1.8, 6.6, 0.1), 0.2, FacilityShapes.WOOD)
	s._beam(tilt * Vector3(-1.75, 5.6, 0.1), tilt * Vector3(1.6, 4.4, 0.6), 0.12, FacilityShapes.WOOD.darkened(0.1))
	_solid(s, Vector3(0.24, 4.4, 0.24), tilt * Vector3(-1.7, 4.0, 0), tilt.basis)
	s._beam(tilt * Vector3(-1.8, 6.4, 0.1), tilt * Vector3(-7.2, 3.3, 0), 0.03, SOOT)
	# 오르는 널판(앞쪽 뱃전으로)
	var p0 := Vector3(3.9, -0.1, 5.4)
	var p1 := tilt * Vector3(3.9, 2.05, 1.7)
	s.boxes.append({"size": Vector3(1.1, 0.1, p0.distance_to(p1)), "xform": Transform3D(Basis.looking_at((p1 - p0).normalized(), Vector3.UP), (p0 + p1) * 0.5), "mat": "planks", "color": Color.WHITE, "collide": true, "nav": true})
	# 떠밀려 온 화물
	s.loot("parts_crate", -4.6, 3.6, 25.0)
	s.loot("crate", -7.2, 3.0, -40.0)
	s.loot("crate", 6.6, 3.2, 15.0, 0.8)
	s.loot("cooler", 9.0, 0.4, 70.0, 0.8)
	s.loot("toolbox", 0.6, 0.2, 180.0, 1.0, (tilt * Vector3(0.6, 2.02, 1.0)).y)
	s.loot("backpack", 3.6, -0.7, 0.0, 0.7, (tilt * Vector3(3.6, 2.02, 0.1)).y)


# ---------------------------------------------------------------- 통신 중계소

static func _relay_hut(s: FacilityShapes) -> void:
	var w := 6.2
	var d := 5.0
	var h := 2.9
	_room(s, w, d, h, 2.0, [], FacilityShapes.CONCRETE)
	s.box(Vector3(w + 0.5, 0.24, d + 0.5), Vector3(0, h + 0.12, 0), FacilityShapes.CONCRETE)
	# 지붕의 접시 안테나와 태양광 판
	var dish := Transform3D(Basis(Vector3.UP, 0.6) * Basis(Vector3.RIGHT, 0.95), Vector3(-1.5, h + 1.35, -0.4))
	s.deco(Vector3(0.14, 1.2, 0.14), Vector3(-1.5, h + 0.8, -0.4), STEEL_GRAY)
	PlantShapes.lathe(s, dish, [Vector2(0, 0), Vector2(0.6, 0.1), Vector2(1.1, 0.4)], 14, PAINT_WHITE)
	PlantShapes.lathe(s, dish, [Vector2(0, 0.03), Vector2(0.6, 0.13), Vector2(1.1, 0.42)], 14, PAINT_WHITE.darkened(0.15), D, true)
	s.deco(Vector3(0.05, 0.9, 0.05), dish * Vector3(0, 0.5, 0), STEEL_GRAY, dish.basis)
	s.deco(Vector3(1.8, 0.06, 1.2), Vector3(1.5, h + 0.75, 0.3), Color(0.09, 0.13, 0.24), Basis(Vector3.RIGHT, 0.5))
	for x: float in [0.8, 2.2]:
		s.deco(Vector3(0.06, 0.8, 0.06), Vector3(x, h + 0.5, 0.0), STEEL_GRAY)
	# 안: 장비 선반
	for x: float in [-0.5, 0.35]:
		s.box(Vector3(0.75, 1.9, 0.55), Vector3(x, 0.95, -d * 0.5 + T + 0.32), D, true, FacilityShapes.DARK)
		for k in 6:
			s.deco(Vector3(0.62, 0.05, 0.02), Vector3(x, 0.4 + k * 0.25, -d * 0.5 + T + 0.61), [Color(0.3, 0.7, 0.35), Color(0.75, 0.5, 0.2)][k % 2])
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, h - 0.1, 0.2), "mode": "always", "range": 6.0, "color": "#cfe2ff"})
	s.loot("electric_cabinet", 1.5, -2.0, 0.0)
	s.loot("electric_cabinet", 2.6, -0.4, -90.0)
	s.loot("file_cabinet", -2.5, -0.6, 90.0)
	s.loot("security_locker", -1.6, -2.0, 0.0, 0.8)
	s.loot("toolbox", 2.5, 1.5, -90.0, 0.7)
	# 전선 다리(중계탑으로)
	s.deco(Vector3(5.4, 0.12, 0.3), Vector3(w * 0.5 + 2.4, 2.5, -0.6), STEEL_GRAY)
