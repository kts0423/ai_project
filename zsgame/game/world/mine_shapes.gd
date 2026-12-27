## 노천 광산 건물 모양(순수 계산, FacilityShapes가 부름): 거대 굴착기·광석 저장통·선별 탑과 더미·광산 트럭·현장 사무동.
## 형식과 기본 조각은 FacilityShapes, 둥근 모양은 PlantShapes. +Z = 앞면(정문 쪽). 굴착기는 -X 쪽 벽을 파고, 바닥(높이 0)은 구덩이 밑이다.
class_name MineShapes
extends RefCounted

const PAINT := Color(0.55, 0.44, 0.22)
const PAINT_DARK := Color(0.35, 0.29, 0.18)
const FRAME := Color(0.27, 0.28, 0.28)
const DARK := FacilityShapes.DARK
const RUST := FacilityShapes.RUST
const YELLOW := Color(0.68, 0.52, 0.14)
const EARTH := Color(0.36, 0.25, 0.16)
const GLASS := BuildingGen.GLASS

## 굴착기: 큰 갑판과 기관실 지붕(운전실) 높이, 구덩이 깊이
const DECK := 7.2
const ROOF := 11.9
const PIT := 7.0
const DECK_X := 13.0
## 먼 모양으로 바뀌는 거리와, 거기에 남길 조각의 크기(m³)·길이
const FAR_FROM := 190.0
const FAR_BULK := 0.15
const FAR_LONG := 12.0
const FAR_DARK := 0.25  # 땅과 비슷한 색이라 안개 속에서 윤곽이 묻히지 않게
const DECK_Z := 8.5
const STAIR_W := 1.9
const RUN := 0.31
## 버킷 바퀴 가운데와 반지름
const HUB := Vector3(-36.0, 4.4, 0.0)
const WHEEL_R := 4.4
const PIVOT := Vector3(-10.0, 9.1, 0.0)
const MAST := Vector3(-1.0, 31.5, 0.0)
## 광석이 떨어지는 곳(저장통 위)
const SPOUT := Vector3(-7.0, 13.8, 41.0)


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"excavator": _excavator(s)
		"ore_hopper": _ore_hopper(s)
		"crusher": _crusher(s)
		"haul_truck": _haul_truck(s)
		"spoil_row": _spoil_row(s)
		"mine_office": _mine_office(s)
		_: return false
	if type in ["excavator", "crusher"]:
		_far_shape(s)
	return true


## 멀리서 볼 모양: 한 점보다 가늘게 보이는 난간·격자·신발판을 뺀다(긴 줄과 보는 남긴다).
static func _far_shape(s: FacilityShapes) -> void:
	for b: Dictionary in s.boxes:
		var size: Vector3 = b["size"]
		if not b.get("hidden", false) and (size.x * size.y * size.z >= FAR_BULK or size[size.max_axis_index()] > FAR_LONG):
			FacilityShapes._add(s.far, b["mat"], BuildingGen.box_tris(size, b["xform"]), (b["color"] as Color).darkened(FAR_DARK))
	for e: Array in s.tris:
		var body := AABB((e[1] as PackedVector3Array)[0], Vector3.ZERO)
		for p: Vector3 in e[1]:
			body = body.expand(p)
		if body.get_longest_axis_size() > 1.8:
			FacilityShapes._add(s.far, e[0], e[1], (e[2] as Color).darkened(FAR_DARK))
	s.near_range = FAR_FROM


# ---------------------------------------------------------------- 공통 조각

## 사각 격자 보: a에서 b까지. half_w = 옆 반폭, h = 높이(아랫면이 a·b를 지남), n = 칸 수.
static func _truss(s: FacilityShapes, a: Vector3, b: Vector3, half_w: float, h: float, n: int, color: Color, thick := 0.26) -> void:
	var dir := (b - a).normalized()
	var side := dir.cross(Vector3.UP).normalized() * half_w
	var up := side.normalized().cross(dir).normalized() * h
	for e: float in [-1.0, 1.0]:
		s._beam(a + side * e, b + side * e, thick, color)
		s._beam(a + side * e + up, b + side * e + up, thick, color)
	for k in n + 1:
		var p := a.lerp(b, k / float(n))
		for e: float in [-1.0, 1.0]:
			s._beam(p + side * e, p + side * e + up, thick * 0.55, color)
			if k < n:
				var q := a.lerp(b, (k + 1) / float(n))
				s._beam(p + side * e + (up if k % 2 == 0 else Vector3.ZERO), q + side * e + (Vector3.ZERO if k % 2 == 0 else up), thick * 0.5, color)
		s._beam(p - side, p + side, thick * 0.5, color)
		s._beam(p - side + up, p + side + up, thick * 0.5, color)


## 난간: 점들을 잇는 두 줄 가로대와 기둥. 충돌은 구간마다 상자 하나.
static func _rail(s: FacilityShapes, pts: Array, color := YELLOW) -> void:
	for i in pts.size() - 1:
		var a: Vector3 = pts[i]
		var b: Vector3 = pts[i + 1]
		for y: float in [0.55, 1.05]:
			s._beam(a + Vector3.UP * y, b + Vector3.UP * y, 0.06, color)
		var n := maxi(1, int(round(a.distance_to(b) / 1.6)))
		for k in n + 1:
			s.deco(Vector3(0.06, 1.05, 0.06), a.lerp(b, k / float(n)) + Vector3.UP * 0.52, color)
		var dir := (b - a).normalized()
		s.boxes.append({"size": Vector3(0.08, 1.1, a.distance_to(b)), "xform": Transform3D(Basis.looking_at(dir, Vector3.UP), (a + b) * 0.5 + Vector3.UP * 0.55), "mat": FacilityShapes.DETAIL, "color": color, "collide": true, "nav": true, "hidden": true})


## 곧은 계단: from = 첫 단 앞 바닥 가운데, dir = 오르는 쪽(X 방향), rise만큼 오른다. 끝 x를 돌려준다.
static func _stairs(s: FacilityShapes, from: Vector3, dir: float, rise: float) -> float:
	var n := ceili(rise / 0.265)
	var step := rise / n
	for i in n:
		s.box(Vector3(RUN + 0.02, step * 1.6, STAIR_W), from + Vector3(dir * RUN * (i + 0.5), step * (i + 1) - step * 0.8, 0), FacilityShapes.STEEL)
	var top := from + Vector3(dir * RUN * n, rise, 0)
	for e: float in [-1.0, 1.0]:
		var off := Vector3(0, 0, e * (STAIR_W * 0.5 + 0.06))
		s._beam(from + off - Vector3.UP * 0.1, top + off - Vector3.UP * 0.25, 0.3, PAINT_DARK)
		_rail(s, [from + off, top + off])
	return top.x


## 무한궤도 한 짝(X 방향으로 길다). at = 바닥 가운데.
static func _track(s: FacilityShapes, at: Vector3, length: float, h: float, w: float) -> void:
	var r := h * 0.5
	var flat := length - h
	s.box(Vector3(flat, h - 0.3, w - 0.5), at + Vector3.UP * r, FacilityShapes.STEEL, false)
	for e: float in [-1.0, 1.0]:
		var hub := at + Vector3(e * flat * 0.5, r, 0)
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), hub + Vector3(0, 0, -(w - 0.4) * 0.5)), r - 0.16, w - 0.4, 12, FRAME)
		for z: float in [-1.0, 1.0]:
			PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), hub + Vector3(0, 0, z * (w * 0.5 - 0.14) - 0.08)), r * 0.5, 0.16, 8, PAINT_DARK)
	# 신발판: 둘레를 따라 한 장씩
	var round_len := PI * r
	var total := 2.0 * flat + 2.0 * round_len
	var n := int(total / 0.62)
	for i in n:
		var u := total * i / n
		var p: Vector3
		var a := 0.0
		if u < flat:
			p = Vector3(-flat * 0.5 + u, h - 0.06, 0)
		elif u < flat + round_len:
			a = (u - flat) / r
			p = Vector3(flat * 0.5 + sin(a) * (r - 0.06), r + cos(a) * (r - 0.06), 0)
		elif u < 2.0 * flat + round_len:
			p = Vector3(flat * 0.5 - (u - flat - round_len), 0.06, 0)
			a = PI
		else:
			a = PI + (u - 2.0 * flat - round_len) / r
			p = Vector3(-flat * 0.5 + sin(a) * (r - 0.06), r + cos(a) * (r - 0.06), 0)
		s.deco(Vector3(0.5, 0.14, w), at + p, DARK.lightened(0.06 if i % 2 == 0 else 0.1), Basis(Vector3.BACK, -a))
	for k in 5:  # 받침 바퀴
		for z: float in [-1.0, 1.0]:
			PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), at + Vector3((k / 4.0 - 0.5) * (flat - 1.0), 0.55, z * (w * 0.5 - 0.2) - 0.07)), 0.42, 0.14, 8, FRAME)
	PlantShapes.solid(s, Vector3(length - 0.5, h, w), at + Vector3.UP * r)


## 광석이나 흙 더미.
static func _heap(s: FacilityShapes, at: Vector3, r: float, h: float, color: Color) -> void:
	var xf := Transform3D(Basis(Vector3.UP, s.rng.randf() * TAU), at - Vector3.UP * 0.15)
	PlantShapes.lathe(s, xf, [Vector2(r, 0), Vector2(r * 0.8, h * 0.3), Vector2(r * 0.42, h * 0.75), Vector2(r * 0.12, h * 0.98), Vector2(0, h)], 13, color)
	PlantShapes.solid_round(s, at - Vector3.UP * 0.3, r * 0.74, h * 0.6)
	for k in 16:
		var a := s.rng.randf() * TAU
		var d := s.rng.randf_range(0.35, 1.08)
		var y := h * clampf(1.0 - d, 0.0, 0.8)
		s.deco(Vector3.ONE * s.rng.randf_range(0.18, 0.5), at + Vector3(sin(a) * r * d, y, cos(a) * r * d), color.lightened(s.rng.randf_range(0.0, 0.12)), Basis(Vector3.UP, a) * Basis(Vector3.RIGHT, a * 1.7))


## 운반 벨트가 든 다리: 격자 보 안에 벨트, 위에 덮개(roof).
static func _conveyor(s: FacilityShapes, a: Vector3, b: Vector3, n: int, roof := false) -> void:
	_truss(s, a, b, 1.1, 2.0, n, PAINT_DARK, 0.22)
	var dir := (b - a).normalized()
	var side := dir.cross(Vector3.UP).normalized()
	var up := side.cross(dir).normalized()
	var basis := Basis(side, up, -dir)
	var ln := a.distance_to(b)
	s.deco(Vector3(1.5, 0.1, ln), (a + b) * 0.5 + up * 0.28, FRAME, basis)
	for k in int(ln / 1.7):
		PlantShapes.pipe(s, a + dir * (0.8 + k * 1.7) - side * 0.75 + up * 0.36, a + dir * (0.8 + k * 1.7) + side * 0.75 + up * 0.36, 0.09, FRAME.lightened(0.12), 5)
	s.nodes.append({"kind": "ore_belt", "pos": (a + b) * 0.5 + up * 0.52, "basis": basis, "length": ln, "width": 1.25})
	if roof:
		s.box(Vector3(2.7, 0.08, ln - 1.0), (a + b) * 0.5 + up * 2.15, FacilityShapes.METAL, false, Color.WHITE, basis)
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(0.06, 0.8, ln - 1.0), (a + b) * 0.5 + side * e * 1.3 + up * 1.75, PAINT, basis)


# ---------------------------------------------------------------- 거대 굴착기

## 구덩이 바닥에 선 버킷 바퀴 굴착기(길이 약 70m, 높이 약 33m). 계단으로 갑판 → 기관실(연료) → 지붕 → 운전실(광석 고르기·조작대)로 오른다.
static func _excavator(s: FacilityShapes) -> void:
	_undercarriage(s)
	_deck(s)
	_machine_house(s)
	_cab(s)
	_boom(s)
	_mast(s)
	_discharge(s)


static func _undercarriage(s: FacilityShapes) -> void:
	for x: float in [-6.6, 6.6]:
		for z: float in [-7.0, -4.2, 4.2, 7.0]:
			_track(s, Vector3(x, 0, z), 9.6, 2.7, 1.9)
		for e: float in [-1.0, 1.0]:  # 무한궤도를 잡는 틀
			s.box(Vector3(2.2, 1.0, 5.4), Vector3(x, 2.9, e * 5.6), FacilityShapes.FRAME)
			PlantShapes.drum(s, Transform3D(Basis(), Vector3(x, 2.2, e * 5.6)), 0.9, 1.6, 10, FRAME)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(17.0, 1.1, 1.8), Vector3(0, 3.8, e * 5.6), FacilityShapes.DETAIL, true, PAINT)
		s.box(Vector3(1.8, 1.1, 11.0), Vector3(e * 6.6, 3.8, 0), FacilityShapes.DETAIL, true, PAINT)
		s._beam(Vector3(-6.6, 3.8, e * 5.6), Vector3(6.6, 3.8, -e * 5.6), 1.0, PAINT_DARK)
	# 도는 받침
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 3.6, 0)), 5.6, 1.1, 22, PAINT_DARK)
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(0, 4.7, 0)), 5.0, 0.8, 22, FRAME)
	PlantShapes.lathe(s, Transform3D(), [Vector2(5.3, 5.0), Vector2(5.45, 5.0), Vector2(5.45, 5.25), Vector2(5.3, 5.25)], 22, YELLOW)
	PlantShapes.solid_round(s, Vector3(0, 3.4, 0), 5.4, 2.2)


static func _deck(s: FacilityShapes) -> void:
	# 갑판: 두꺼운 보 틀 위에 철판. 보 사이가 아래에서 보인다
	s.box(Vector3(DECK_X * 2.0, 0.22, DECK_Z * 2.0), Vector3(0, DECK - 0.11, 0), FacilityShapes.STEEL)
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(DECK_X * 2.0, 1.3, 0.35), Vector3(0, DECK - 0.8, e * (DECK_Z - 0.2)), FacilityShapes.DETAIL, true, PAINT)
		s.box(Vector3(0.35, 1.3, DECK_Z * 2.0), Vector3(e * (DECK_X - 0.2), DECK - 0.8, 0), FacilityShapes.DETAIL, true, PAINT)
		s.box(Vector3(DECK_X * 2.0 - 0.8, 1.5, 0.6), Vector3(0, DECK - 0.95, e * 3.6), FacilityShapes.DETAIL, true, PAINT_DARK)
		for k in 9:  # 옆 보의 빗금
			s.deco(Vector3(0.7, 0.28, 0.03), Vector3(-DECK_X + 1.0 + k * 3.0, DECK - 0.42, e * (DECK_Z - 0.01)), YELLOW if k % 2 == 0 else DARK)
	for x: float in [-9.0, -4.5, 0.0, 4.5, 9.0]:
		s.deco(Vector3(0.3, 1.0, DECK_Z * 2.0 - 0.8), Vector3(x, DECK - 0.72, 0), PAINT_DARK)
	# 땅에서 갑판으로 오르는 계단(-Z 쪽 바깥)과 이음판
	var z := -(DECK_Z + 0.2 + STAIR_W * 0.5)
	var end := _stairs(s, Vector3(12.2, 0, z), -1.0, DECK)
	s.box(Vector3(2.3, 0.22, STAIR_W + 0.4), Vector3(end - 1.13, DECK - 0.11, z + 0.1), FacilityShapes.STEEL)
	for x: float in [end - 2.1, end - 0.2]:
		s.box(Vector3(0.24, 3.2, 0.24), Vector3(x, DECK - 1.8, z - 0.7), FacilityShapes.FRAME)
		s._beam(Vector3(x, DECK - 3.2, z - 0.7), Vector3(x, DECK - 1.3, -DECK_Z), 0.2, FRAME)
	_rail(s, [Vector3(end, DECK, z - STAIR_W * 0.5 - 0.05), Vector3(end - 2.25, DECK, z - STAIR_W * 0.5 - 0.05), Vector3(end - 2.25, DECK, -DECK_Z + 0.1)])
	# 갑판 난간: 계단 앞과 앞쪽 다리(붐 옆 통로)만 비운다
	var x0 := -DECK_X + 0.1
	var x1 := DECK_X - 0.1
	var z0 := -DECK_Z + 0.1
	var z1 := DECK_Z - 0.1
	_rail(s, [Vector3(end - 2.25, DECK, z0), Vector3(x0, DECK, z0), Vector3(x0, DECK, WALK_Z0)])
	_rail(s, [Vector3(x0, DECK, WALK_Z1), Vector3(x0, DECK, z1), Vector3(x1, DECK, z1), Vector3(x1, DECK, z0), Vector3(end, DECK, z0)])
	for e: Array in [[-11.6, 6.9, "barrel"], [11.4, 6.6, "box"], [11.6, -6.4, "box"]]:
		if e[2] == "box":
			s.box(Vector3(1.6, 1.3, 1.2), Vector3(e[0], DECK + 0.65, e[1]), FacilityShapes.STEEL)
		else:
			for k in 3:
				PlantShapes.drum(s, Transform3D(Basis(), Vector3(float(e[0]) + (k % 2) * 0.8, DECK, float(e[1]) - k * 0.55)), 0.32, 0.95, 9, RUST.lightened(k * 0.05))
			PlantShapes.solid(s, Vector3(1.5, 1.0, 1.8), Vector3(-11.3, DECK + 0.5, 6.4))
	s.loot("toolbox", -11.9, -7.6, 40.0, 1.0, DECK)
	s.loot("parts_crate", 9.6, 7.5, 180.0, 0.8, DECK)
	s.nodes.append({"kind": "lamp", "pos": Vector3(-3.3, DECK + 3.6, -4.0), "mode": "work", "range": 13.0, "color": "#ffdca6"})


const HX0 := -3.0
const HX1 := 12.0
const HZ := 4.6


## 기관실: 앞(-X)과 옆(+Z)에 문. 안에 큰 엔진 둘과 연료 주입구.
static func _machine_house(s: FacilityShapes) -> void:
	var h := ROOF - DECK - 0.22
	var t := 0.2
	var mid := (HX0 + HX1) * 0.5
	var w := HX1 - HX0
	s.wall(Vector3(HX0 + t * 0.5, DECK, 0), false, HZ * 2.0 - 2.0 * t, h, [[-1.1, 1.1, 0.0, 2.4]], FacilityShapes.METAL, t)
	s.wall(Vector3(HX1 - t * 0.5, DECK, 0), false, HZ * 2.0 - 2.0 * t, h, [[-2.4, 2.4, 1.8, 3.4]], FacilityShapes.METAL, t)
	s.wall(Vector3(mid, DECK, -HZ + t * 0.5), true, w, h, [[-5.5, -3.5, 2.0, 3.2], [-1.0, 1.0, 2.0, 3.2], [3.5, 5.5, 2.0, 3.2]], FacilityShapes.METAL, t)
	s.wall(Vector3(mid, DECK, HZ - t * 0.5), true, w, h, [[3.9, 6.1, 0.0, 2.4]], FacilityShapes.METAL, t)
	s.door_trim(Vector3(HX0 + t * 0.5, DECK, 0), Vector3(-1, 0, 0), 2.2, 2.4, YELLOW.darkened(0.2))
	s.door_trim(Vector3(mid + 5.0, DECK, HZ - t * 0.5), Vector3(0, 0, 1), 2.2, 2.4, YELLOW.darkened(0.2))
	for e: float in [-1.0, 1.0]:  # 페인트 띠와 골
		s.deco(Vector3(w + 0.06, 0.9, 0.05), Vector3(mid, ROOF - 0.7, e * (HZ + 0.02)), PAINT)
		s.deco(Vector3(0.05, 0.9, HZ * 2.0 + 0.06), Vector3(HX0 - 0.02 if e < 0.0 else HX1 + 0.02, ROOF - 0.7, 0), PAINT)
	for k in 30:
		s.deco(Vector3(0.12, h - 1.0, 0.06), Vector3(HX0 + 0.3 + k * 0.5, DECK + (h - 1.0) * 0.5, -HZ - 0.02), PAINT.darkened(0.12))
		if k * 0.5 < 8.2 or k * 0.5 > 11.0:
			s.deco(Vector3(0.12, h - 1.0, 0.06), Vector3(HX0 + 0.3 + k * 0.5, DECK + (h - 1.0) * 0.5, HZ + 0.02), PAINT.darkened(0.12))
	for x: float in [-4.5, 0.0, 4.5]:  # 뒤쪽 환기 창살
		for k in 5:
			s.deco(Vector3(2.0, 0.06, 0.2), Vector3(mid + x, DECK + 2.1 + k * 0.24, -HZ + 0.1), FRAME, Basis(Vector3.RIGHT, 0.5))
	for k in 7:
		s.deco(Vector3(0.2, 0.06, 4.8), Vector3(HX1 - 0.1, DECK + 1.9 + k * 0.24, 0), FRAME, Basis(Vector3.BACK, 0.5))
	# 지붕(위 갑판)
	s.box(Vector3(w + 0.5, 0.22, HZ * 2.0 + 0.5), Vector3(mid, ROOF - 0.11, 0), FacilityShapes.STEEL)
	# 갑판에서 지붕으로 오르는 계단(+Z 쪽 벽에 붙음)
	var sz := HZ + 0.36 + STAIR_W * 0.5
	var end := _stairs(s, Vector3(-3.4, DECK, sz), 1.0, ROOF - DECK)
	s.box(Vector3(2.3, 0.22, STAIR_W + 0.3), Vector3(end + 1.13, ROOF - 0.11, sz - 0.05), FacilityShapes.STEEL)
	s.box(Vector3(0.2, ROOF - DECK, 0.2), Vector3(end + 0.15, (ROOF + DECK) * 0.5 - 0.1, sz + 0.75), FacilityShapes.FRAME)
	_rail(s, [Vector3(end, ROOF, sz + STAIR_W * 0.5), Vector3(end + 2.2, ROOF, sz + STAIR_W * 0.5), Vector3(end + 2.2, ROOF, HZ + 0.2)])
	var zr := HZ + 0.15
	_rail(s, [Vector3(end + 2.2, ROOF, zr), Vector3(HX1 + 0.15, ROOF, zr), Vector3(HX1 + 0.15, ROOF, 1.9)])
	_rail(s, [Vector3(HX1 + 0.15, ROOF, -1.9), Vector3(HX1 + 0.15, ROOF, -zr), Vector3(HX0 - 0.15, ROOF, -zr)])
	_rail(s, [Vector3(HX0 - 0.15, ROOF, -2.0), Vector3(HX0 - 0.15, ROOF, zr), Vector3(end, ROOF, zr)])
	# 엔진 둘: 몸통·냉각 날개·배기관. 가운데와 양옆으로 지나다닌다
	for z: float in [-2.5, 2.2]:
		s.box(Vector3(5.6, 1.5, 1.5), Vector3(3.0, DECK + 0.75, z), FacilityShapes.DETAIL, true, Color(0.25, 0.33, 0.28))
		s.box(Vector3(1.3, 1.9, 1.7), Vector3(6.6, DECK + 0.95, z), FacilityShapes.STEEL)
		for k in 6:
			for e: float in [-1.0, 1.0]:
				PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, e * 0.5), Vector3(0.9 + k * 0.8, DECK + 1.4, z + e * 0.2)), 0.26, 0.6, 7, Color(0.3, 0.38, 0.32))
			s.deco(Vector3(0.16, 0.5, 1.56), Vector3(0.9 + k * 0.8, DECK + 0.5, z), DARK)
		PlantShapes.pipe(s, Vector3(0.6, DECK + 2.1, z), Vector3(5.8, DECK + 2.1, z), 0.16, RUST)
		PlantShapes.pipe(s, Vector3(5.4, DECK + 2.1, z), Vector3(5.4, ROOF + 2.6, z), 0.24, RUST)
		PlantShapes.pipe(s, Vector3(5.4, ROOF + 2.5, z), Vector3(6.1, ROOF + 3.0, z), 0.24, RUST.darkened(0.2))
		PlantShapes.solid(s, Vector3(0.6, 2.4, 0.6), Vector3(5.4, ROOF + 1.2, z))
		s.nodes.append({"kind": "smoke", "pos": Vector3(6.2, ROOF + 3.2, z), "look": "exhaust"})
	# 연료 탱크와 주입구(뒤 벽)
	PlantShapes.pipe(s, Vector3(10.9, DECK + 1.15, -4.0), Vector3(10.9, DECK + 1.15, 0.2), 0.85, Color(0.55, 0.2, 0.12), 14)
	PlantShapes.solid(s, Vector3(1.7, 2.0, 4.2), Vector3(10.9, DECK + 1.0, -1.9))
	for z: float in [-3.2, -0.6]:
		s.deco(Vector3(1.5, 0.5, 0.2), Vector3(10.9, DECK + 0.25, z), FRAME)
	s.nodes.append({"kind": "device", "device": "fueler", "step": "", "pos": Vector3(9.75, DECK, -1.9), "yaw": -PI * 0.5})
	s.loot("electric_cabinet", -2.4, -3.2, 90.0, 1.0, DECK)
	s.loot("toolbox", 0.6, -4.05, 0.0, 1.0, DECK)
	s.loot("fuel_crate", 10.9, 3.4, -90.0, 1.0, DECK)
	s.nodes.append({"kind": "plant_hum", "pos": Vector3(3.0, DECK + 1.6, 0), "sound": "excavator_engine", "lights": 5.0})
	for x: float in [1.0, 8.6]:
		s.nodes.append({"kind": "lamp", "pos": Vector3(x, ROOF - 0.35, 0), "mode": "work", "range": 9.0, "color": "#ffdca6"})
	# 지붕 위: 냉각기와 환기통
	s.box(Vector3(2.4, 1.3, 2.4), Vector3(9.6, ROOF + 0.65, -2.7), FacilityShapes.STEEL)
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(9.6, ROOF + 1.3, -2.7)), 0.95, 0.18, 14, DARK)
	for x: float in [-0.6, 1.6]:
		PlantShapes.lathe(s, Transform3D(Basis(), Vector3(x, ROOF, -3.6)), [Vector2(0.32, 0), Vector2(0.32, 0.9), Vector2(0.6, 1.0), Vector2(0.5, 1.4), Vector2(0, 1.5)], 10, PAINT_DARK)


const CX0 := -11.5
const CX1 := -5.7
const CZ0 := -6.8
const CZ1 := -2.0


## 운전실: 지붕에서 이어진 다리 끝, 앞이 넓은 유리창. 조작대와 광석 고르는 손잡이가 있다.
static func _cab(s: FacilityShapes) -> void:
	var cx := (CX0 + CX1) * 0.5
	var cz := (CZ0 + CZ1) * 0.5
	var w := CX1 - CX0
	var d := CZ1 - CZ0
	var h := 3.0
	var t := 0.14
	for x: float in [CX0 + 0.3, CX1 - 0.3]:
		for z: float in [CZ0 + 0.3, CZ1 - 0.3]:
			s.box(Vector3(0.35, ROOF - DECK - 0.3, 0.35), Vector3(x, (ROOF + DECK) * 0.5 - 0.15, z), FacilityShapes.FRAME)
	for z: float in [CZ0 + 0.3, CZ1 - 0.3]:
		s._beam(Vector3(CX0 + 0.3, DECK + 0.4, z), Vector3(CX1 - 0.3, ROOF - 0.5, z), 0.18, PAINT_DARK)
	s.box(Vector3(w + 0.3, 0.3, d + 0.3), Vector3(cx, ROOF - 0.15, cz), FacilityShapes.STEEL)
	s.deco(Vector3(w + 0.36, 0.34, d + 0.36), Vector3(cx, ROOF - 0.2, cz), PAINT)
	# 다리: 지붕에서 운전실 문까지
	s.box(Vector3(HX0 - CX1 + 0.2, 0.22, 2.4), Vector3((HX0 + CX1) * 0.5, ROOF - 0.11, -3.2), FacilityShapes.STEEL)
	for z: float in [-4.35, -2.05]:
		_rail(s, [Vector3(CX1 + 0.1, ROOF, z), Vector3(HX0 - 0.15, ROOF, z)])
	s.wall(Vector3(CX0 + t * 0.5, ROOF, cz), false, d - 2.0 * t, h, [[-2.0, 2.0, 0.85, 2.7]], FacilityShapes.METAL, t)
	s.wall(Vector3(CX1 - t * 0.5, ROOF, cz), false, d - 2.0 * t, h, [[0.1, 2.2, 0.0, 2.35]], FacilityShapes.METAL, t)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(cx, ROOF, CZ1 - t * 0.5 if e > 0.0 else CZ0 + t * 0.5), true, w, h, [[-2.5, 0.4, 0.85, 2.7]], FacilityShapes.METAL, t)
		for x: float in [-2.5, -1.05, 0.4]:
			s.deco(Vector3(0.08, 1.85, 0.2), Vector3(cx + x, ROOF + 1.78, CZ1 - 0.07 if e > 0.0 else CZ0 + 0.07), PAINT_DARK)
	for z: float in [-2.0, -0.65, 0.65, 2.0]:
		s.deco(Vector3(0.2, 1.85, 0.08), Vector3(CX0 + 0.07, ROOF + 1.78, cz + z), PAINT_DARK)
	s.deco(Vector3(0.02, 0.8, 1.2), Vector3(CX0 + 0.05, ROOF + 1.3, cz - 1.3), GLASS)
	s.box(Vector3(w + 0.9, 0.16, d + 0.7), Vector3(cx - 0.2, ROOF + h + 0.08, cz), FacilityShapes.STEEL)
	s.deco(Vector3(w + 0.96, 0.22, d + 0.76), Vector3(cx - 0.2, ROOF + h + 0.02, cz), PAINT)
	for z: float in [CZ0 + 0.5, CZ1 - 0.5]:  # 지붕 작업등
		s.deco(Vector3(0.3, 0.3, 0.5), Vector3(CX0 - 0.4, ROOF + h + 0.3, z), DARK)
		s.deco(Vector3(0.03, 0.22, 0.4), Vector3(CX0 - 0.56, ROOF + h + 0.3, z), FacilityShapes.WHITE)
	# 조작대: 앞 창 아래
	s.box(Vector3(0.75, 0.82, 3.6), Vector3(CX0 + 0.6, ROOF + 0.41, cz), FacilityShapes.STEEL)
	s.box(Vector3(0.9, 0.08, 3.7), Vector3(CX0 + 0.64, ROOF + 0.86, cz), FacilityShapes.DETAIL, true, Color(0.2, 0.24, 0.24), Basis(Vector3.BACK, -0.1))
	for k in 12:
		s.deco(Vector3(0.07, 0.04, 0.07), Vector3(CX0 + 0.5 + (k % 3) * 0.14, ROOF + 0.92, cz - 0.5 + (k / 3) * 0.16), [YELLOW, PlantShapes.RED, FacilityShapes.WHITE][(k * 5) % 3])
	for z: float in [-1.35, -0.95]:
		s.deco(Vector3(0.04, 0.3, 0.32), Vector3(CX0 + 0.36, ROOF + 1.06, cz + z), FacilityShapes.WHITE.darkened(0.1), Basis(Vector3.BACK, 0.3))
	s.nodes.append({"kind": "device", "device": "lever", "step": "", "pos": Vector3(CX0 + 0.72, ROOF + 0.9, cz + 1.1), "yaw": PI * 0.5})
	s.nodes.append({"kind": "device", "device": "picker", "step": "", "pos": Vector3(CX0 + 0.72, ROOF + 0.9, cz - 1.5), "yaw": PI * 0.5})
	s.box(Vector3(0.6, 0.5, 0.6), Vector3(CX0 + 2.0, ROOF + 0.25, cz - 0.2), FacilityShapes.DETAIL, true, DARK)  # 의자
	s.deco(Vector3(0.14, 0.8, 0.6), Vector3(CX0 + 2.32, ROOF + 0.85, cz - 0.2), DARK)
	s.loot("security_locker", CX1 - 0.45, CZ0 + 0.7, -90.0, 1.0, ROOF)
	s.loot("medcabinet", CX1 - 1.7, CZ0 + 0.3, 0.0, 0.8, ROOF)
	s.nodes.append({"kind": "lamp", "pos": Vector3(cx, ROOF + h - 0.06, cz), "mode": "work", "range": 7.5, "color": "#ffe9c8"})


const WALK_Z0 := 1.5
const WALK_Z1 := 3.7


## 붐(앞 팔): 격자 보와 벨트, 옆 통로, 끝에 버킷 바퀴.
static func _boom(s: FacilityShapes) -> void:
	var tip := Vector3(-30.8, 5.3, 0)
	_truss(s, PIVOT, tip, 1.2, 2.5, 9, PAINT, 0.34)
	for e: float in [-1.0, 1.0]:  # 굵은 옆 보와 바퀴를 잡는 팔
		s._beam(PIVOT + Vector3(1.0, 0.1, e * 1.25), tip + Vector3(0, 0.1, e * 1.25), 0.5, PAINT)
		s._beam(tip + Vector3(0.6, 0.2, e * 1.25), HUB + Vector3(-0.4, 0, e * 1.35), 0.62, PAINT_DARK)
		s._beam(tip + Vector3(0.4, 2.5, e * 1.2), HUB + Vector3(0, 0.2, e * 1.3), 0.3, PAINT_DARK)
		PlantShapes.pipe(s, HUB + Vector3(0, 0, e * 1.15), HUB + Vector3(0, 0, e * 1.95), 0.62, FRAME, 12)
	s.box(Vector3(2.4, 1.8, 1.5), HUB + Vector3(1.4, 0.9, -2.2), FacilityShapes.STEEL, false)  # 감속기
	# 회전축 둘레의 받침대와 낙하통
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(1.3, 3.0, 0.5), Vector3(PIVOT.x + 0.8, DECK + 1.5, e * 1.75), FacilityShapes.DETAIL, true, PAINT_DARK)
	s.box(Vector3(2.4, 2.6, 2.6), Vector3(-7.0, DECK + 1.3, 0.4), FacilityShapes.STEEL)
	s.deco(Vector3(2.6, 0.3, 2.8), Vector3(-7.0, DECK + 2.7, 0.4), YELLOW.darkened(0.2))
	var dir := (tip - PIVOT).normalized()
	var up := Vector3(-dir.y, dir.x, 0) * -1.0
	if up.y < 0.0:
		up = -up
	var a := PIVOT + dir * -1.6 + up * 0.75
	var b := tip + dir * 1.4 + up * 0.75
	s.nodes.append({"kind": "ore_belt", "pos": (a + b) * 0.5 + up * 0.16, "basis": Basis(dir.cross(up).normalized() * -1.0, up, dir), "length": a.distance_to(b), "width": 1.5})
	s.deco(Vector3(1.8, 0.12, a.distance_to(b)), (a + b) * 0.5, FRAME, Basis(dir.cross(up).normalized() * -1.0, up, dir))
	# 통로: 갑판 앞에서 바퀴 곁까지(+Z 쪽). 붐 밑면보다 조금 낮게
	var w0 := Vector3(-DECK_X, DECK, (WALK_Z0 + WALK_Z1) * 0.5)
	var w1 := Vector3(-30.6, 4.25, w0.z)
	var wd := (w1 - w0).normalized()
	var wb := Basis.looking_at(wd, Vector3.UP)
	s.box(Vector3(WALK_Z1 - WALK_Z0, 0.16, w0.distance_to(w1) + 0.1), (w0 + w1) * 0.5 - wb.y * 0.08, FacilityShapes.STEEL, true, Color.WHITE, wb)
	for e: float in [WALK_Z0 + 0.06, WALK_Z1 - 0.06]:
		_rail(s, [Vector3(w0.x, w0.y, e), Vector3(w1.x, w1.y, e)])
		s._beam(Vector3(w0.x, w0.y - 0.2, e), Vector3(w1.x, w1.y - 0.2, e), 0.24, PAINT_DARK)
	_rail(s, [Vector3(w1.x, w1.y, WALK_Z0 + 0.06), Vector3(w1.x, w1.y, WALK_Z1 - 0.06)])
	for k in 7:
		var p := w0.lerp(w1, (k + 0.6) / 7.0)
		s._beam(Vector3(p.x, p.y - 0.2, WALK_Z0), Vector3(p.x, p.y + 1.6, 1.25), 0.14, PAINT_DARK)
		s._beam(Vector3(p.x, p.y - 0.2, WALK_Z1), Vector3(p.x, p.y - 0.2, 0.0), 0.14, PAINT_DARK)
	s.loot("parts_crate", w1.x + 1.0, w0.z + 0.35, 180.0, 1.0, w1.y + 0.13)
	s.nodes.append({"kind": "bucket_wheel", "pos": HUB, "radius": WHEEL_R})
	s.nodes.append({"kind": "smoke", "pos": HUB + Vector3(-1.5, -2.0, 0), "look": "dig_dust"})
	s.nodes.append({"kind": "lamp", "pos": Vector3(-28.0, 9.4, 0), "mode": "work", "range": 16.0, "color": "#ffdca6"})


## 돛대와 버팀 줄, 뒤쪽 균형추.
static func _mast(s: FacilityShapes) -> void:
	for e: float in [-1.0, 1.0]:
		var foot := Vector3(-0.6, ROOF, e * 4.3)
		var back := Vector3(10.6, ROOF, e * 4.3)
		var top := MAST + Vector3(0, 0, e * 1.2)
		s._beam(foot, top, 0.6, PAINT)
		s._beam(back, top - Vector3(0, 0.6, 0), 0.46, PAINT)
		for k in 5:
			var q := (k + 0.5) / 6.0
			s._beam(foot.lerp(top, q), back.lerp(top, q), 0.2, PAINT_DARK)
			s._beam(foot.lerp(top, q), back.lerp(top, q + 1.0 / 6.0), 0.16, PAINT_DARK)
		PlantShapes.solid(s, Vector3(0.8, 3.0, 0.8), foot + Vector3(0, 1.5, -e * 0.2))
		PlantShapes.solid(s, Vector3(0.8, 3.0, 0.8), back + Vector3(-0.7, 1.5, -e * 0.2))
		# 버팀 줄: 붐 끝·붐 중간·균형추
		s._beam(top, Vector3(-30.0, 8.1, e * 1.15), 0.15, DARK)
		s._beam(top - Vector3(0, 1.2, 0), Vector3(-20.6, 9.7, e * 1.15), 0.13, DARK)
		s._beam(top, Vector3(28.0, 16.4, e * 1.5), 0.17, DARK)
	for k in 6:
		var q := k / 6.0
		var f0 := Vector3(-0.6, ROOF, 4.3).lerp(MAST + Vector3(0, 0, 1.2), q)
		s._beam(f0, Vector3(f0.x, f0.y, -f0.z), 0.24, PAINT_DARK)
		var f1 := Vector3(-0.6, ROOF, 4.3).lerp(MAST + Vector3(0, 0, 1.2), q + 1.0 / 6.0)
		if k > 0:
			s._beam(f0, Vector3(f1.x, f1.y, -f1.z), 0.16, PAINT_DARK)
	s.deco(Vector3(2.6, 0.2, 3.6), MAST + Vector3(0.2, 0.3, 0), FRAME)
	for e: float in [-1.0, 1.0]:
		PlantShapes.drum(s, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), MAST + Vector3(0, 0.1, e * 0.8 - 0.2)), 0.7, 0.4, 12, DARK)
	s.deco(Vector3(0.08, 1.4, 0.08), MAST + Vector3(0, 1.0, 0), FRAME)
	s.nodes.append({"kind": "beacon", "pos": MAST + Vector3(0, 1.8, 0)})
	# 뒤쪽 팔과 균형추
	var a := Vector3(11.0, ROOF + 0.4, 0)
	var b := Vector3(29.0, 14.0, 0)
	_truss(s, a, b, 1.5, 2.2, 6, PAINT, 0.32)
	s.box(Vector3(5.4, 4.6, 6.4), Vector3(28.6, 13.6, 0), FacilityShapes.CONCRETE, false)
	for x: float in [26.4, 30.8]:
		s.deco(Vector3(0.4, 4.9, 6.7), Vector3(x, 13.6, 0), PAINT_DARK)
	for k in 6:
		s.deco(Vector3(0.05, 0.6, 1.0), Vector3(31.32, 11.8, -2.6 + k * 1.04), YELLOW if k % 2 == 0 else DARK)
	s.nodes.append({"kind": "beacon", "pos": Vector3(31.0, 16.2, 0)})


## 뒤쪽 배출 다리: 갑판 앞 낙하통에서 구덩이 위 저장통까지.
static func _discharge(s: FacilityShapes) -> void:
	var a := Vector3(SPOUT.x, DECK + 2.4, 1.6)
	_conveyor(s, a, SPOUT, 13, true)
	s.box(Vector3(2.6, 2.4, 2.2), a + Vector3(0, -1.0, 0.8), FacilityShapes.DETAIL, true, PAINT_DARK)
	# 끝의 낙하통
	s.deco(Vector3(2.8, 2.6, 1.8), SPOUT + Vector3(0, 0.8, 0.2), PAINT)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), SPOUT + Vector3(0, -1.5, 0.1)), [Vector2(0.55, 0), Vector2(1.3, 1.2)], 4, FRAME)
	s.nodes.append({"kind": "smoke", "pos": SPOUT + Vector3(0, -1.6, 0.1), "look": "ore_fall"})
	# 가운데 받침 다리(비탈의 평평한 단 위)
	var at := Vector3(SPOUT.x, PIT - 3.5, 24.0)
	var q := (at.z - a.z) / (SPOUT.z - a.z)
	var high := lerpf(a.y, SPOUT.y, q)
	for e: float in [-1.0, 1.0]:
		for f: float in [-1.0, 1.0]:
			s.box(Vector3(0.4, 0.4, 0.4), at + Vector3(e * 2.4, 0.0, f * 1.6), FacilityShapes.CONCRETE)
			s._beam(at + Vector3(e * 2.4, 0, f * 1.6), Vector3(at.x + e * 1.1, high, at.z + f * 0.5), 0.36, PAINT)
			PlantShapes.solid(s, Vector3(0.6, 3.0, 0.6), at + Vector3(e * 2.2, 1.5, f * 1.5))
		for k in 3:
			var y := lerpf(at.y, high, (k + 1) / 4.0)
			var spread := lerpf(1.6, 0.5, (k + 1) / 4.0)
			var x := at.x + e * lerpf(2.4, 1.1, (k + 1) / 4.0)
			s._beam(Vector3(x, y, at.z - spread), Vector3(x, y, at.z + spread), 0.2, PAINT_DARK)
	for k in 3:
		var y := lerpf(at.y, high, (k + 1) / 4.0)
		var x := lerpf(2.4, 1.1, (k + 1) / 4.0)
		s._beam(Vector3(at.x - x, y, at.z), Vector3(at.x + x, y, at.z), 0.22, PAINT_DARK)
	# 돛대에서 배출 다리로 가는 줄
	for e: float in [-1.0, 1.0]:
		s._beam(MAST + Vector3(0, -0.8, 1.2), Vector3(SPOUT.x + e * 1.1, SPOUT.y + 1.2, SPOUT.z - 6.0), 0.12, DARK)


# ---------------------------------------------------------------- 저장통·선별 탑

## 광석 저장통: 네 다리 위의 큰 깔때기. 앞에 꺼내는 문(통)이 있다.
static func _ore_hopper(s: FacilityShapes) -> void:
	var top := 4.9
	for x: float in [-2.7, 2.7]:
		for z: float in [-2.7, 2.7]:
			s.box(Vector3(0.45, top, 0.45), Vector3(x, top * 0.5 - 0.2, z), FacilityShapes.FRAME)
			s.box(Vector3(0.9, 0.4, 0.9), Vector3(x, 0.05, z), FacilityShapes.CONCRETE)
	var turn := Basis(Vector3.UP, PI * 0.25)
	var r := 3.1 * sqrt(2.0)
	PlantShapes.lathe(s, Transform3D(turn), [Vector2(0.9, 1.3), Vector2(r, 3.1), Vector2(r, top + 0.3), Vector2(r - 0.25, top + 0.3)], 4, PAINT)
	PlantShapes.lathe(s, Transform3D(turn), [Vector2(1.2, 2.0), Vector2(r - 0.25, top + 0.3)], 4, PAINT_DARK, FacilityShapes.DETAIL, true)
	PlantShapes.lathe(s, Transform3D(), [Vector2(2.9, 3.9), Vector2(1.5, 4.8), Vector2(0, 5.5)], 11, EARTH.lightened(0.04))
	for y: float in [3.3, 4.2, 5.1]:
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(6.5, 0.16, 0.12), Vector3(0, y, e * 3.14), PAINT_DARK)
			s.deco(Vector3(0.12, 0.16, 6.5), Vector3(e * 3.14, y, 0), PAINT_DARK)
	PlantShapes.solid(s, Vector3(6.3, 3.0, 6.3), Vector3(0, 3.8, 0))
	PlantShapes.solid(s, Vector3(2.4, 2.4, 2.4), Vector3(0, 1.2, 0))
	# 꺼내는 문: 낮은 통과 광석
	s.box(Vector3(2.6, 0.9, 1.9), Vector3(0, 0.4, 2.3), FacilityShapes.STEEL)
	s.deco(Vector3(1.3, 1.1, 0.9), Vector3(0, 1.4, 1.5), PAINT_DARK, Basis(Vector3.RIGHT, 0.4))
	PlantShapes.lathe(s, Transform3D(Basis(), Vector3(0, 0.8, 2.3)), [Vector2(0.85, 0), Vector2(0.4, 0.3), Vector2(0, 0.42)], 9, EARTH)
	s.nodes.append({"kind": "device", "device": "bunker", "step": "", "pos": Vector3(1.75, 0, 3.0), "yaw": 0.0})
	IndustryShapes._sign(s, "광석 저장통", Vector3(0, 4.3, 3.24), 4.4, 0.8)
	for e: Array in [[-3.6, -2.6, 1.3], [3.7, -1.6, 1.1]]:
		_heap(s, Vector3(e[0], 0, e[1]), e[2], float(e[2]) * 0.6, EARTH.lightened(0.06))
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, 3.0, 3.5), "mode": "work", "range": 9.0, "color": "#ffdca6"})


## 선별 탑: 앞의 투입구에서 벨트로 올라간 광석이 탑에서 갈려 두 더미로 쌓인다(멈춰 있다).
static func _crusher(s: FacilityShapes) -> void:
	# 투입구(+Z)
	s.box(Vector3(6.0, 1.6, 5.0), Vector3(0, 0.6, 18.4), FacilityShapes.CONCRETE)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3(0, 1.3, 18.4)), [Vector2(2.0, 0), Vector2(3.7, 2.0), Vector2(3.5, 2.0)], 4, PAINT)
	PlantShapes.lathe(s, Transform3D(Basis(Vector3.UP, PI * 0.25), Vector3(0, 1.3, 18.4)), [Vector2(0, 1.0), Vector2(3.5, 2.0)], 4, EARTH, FacilityShapes.DETAIL, true)
	PlantShapes.solid(s, Vector3(5.2, 2.0, 5.2), Vector3(0, 2.2, 18.4))
	_conveyor(s, Vector3(0, 1.8, 15.6), Vector3(0, 12.6, -5.2), 8, true)
	for z: float in [9.0, 2.0]:
		var y := lerpf(1.8, 12.6, (15.6 - z) / 20.8)
		for e: float in [-1.0, 1.0]:
			s.box(Vector3(0.28, y, 0.28), Vector3(e * 1.05, y * 0.5 - 0.1, z), FacilityShapes.FRAME)
		s._beam(Vector3(-1.05, 0.4, z), Vector3(1.05, y - 0.4, z), 0.12, FRAME)
	# 탑: 기둥 틀 안에 골함석 상자 세 층
	var w := 8.0
	var tz := -8.0
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			s.box(Vector3(0.5, 15.6, 0.5), Vector3(x * w * 0.5, 7.6, tz + z * w * 0.5), FacilityShapes.FRAME)
	for e: Array in [[4.6, 3.2, 7.0], [9.0, 4.2, 7.6], [13.6, 3.6, 6.4]]:  # [가운데 높이, 높이, 폭]
		s.box(Vector3(e[2], e[1], e[2]), Vector3(0, e[0], tz), FacilityShapes.METAL)
		s.deco(Vector3(float(e[2]) + 0.1, 0.4, float(e[2]) + 0.1), Vector3(0, float(e[0]) + float(e[1]) * 0.5 - 0.2, tz), PAINT)
	for y: float in [3.0, 6.8, 11.4, 15.4]:
		s.deco(Vector3(w + 0.6, 0.24, w + 0.6), Vector3(0, y, tz), FRAME)
	for y: float in [6.9, 11.5]:
		for e: float in [-1.0, 1.0]:
			s._beam(Vector3(-w * 0.5, y + 1.0, tz + e * (w * 0.5 + 0.25)), Vector3(w * 0.5, y + 1.0, tz + e * (w * 0.5 + 0.25)), 0.07, YELLOW)
			s._beam(Vector3(e * (w * 0.5 + 0.25), y + 1.0, tz - w * 0.5), Vector3(e * (w * 0.5 + 0.25), y + 1.0, tz + w * 0.5), 0.07, YELLOW)
	for e: float in [-1.0, 1.0]:
		PlantShapes._window_band(s, Vector3(0, 9.4, tz + e * 3.8), Vector3(0, 0, e), 5.0, 1.3, 6)
	# 양쪽 배출 벨트와 광석 더미
	_conveyor(s, Vector3(-3.4, 4.2, tz), Vector3(-11.4, 7.4, tz - 5.0), 4)
	_conveyor(s, Vector3(3.4, 4.2, tz), Vector3(9.6, 7.4, tz - 7.6), 4)
	_heap(s, Vector3(-11.4, 0, tz - 5.0), 5.2, 5.0, Color(0.36, 0.2, 0.13))
	_heap(s, Vector3(9.8, 0, tz - 8.0), 5.2, 4.6, Color(0.34, 0.33, 0.31))
	_heap(s, Vector3(-9.5, 0, 6.0), 3.6, 2.6, EARTH)
	s.box(Vector3(3.4, 2.6, 2.6), Vector3(7.6, 1.3, 5.0), FacilityShapes.STEEL)
	s.loot("ore_bin", 7.4, 7.6, 0.0)
	s.loot("ore_bin", -4.6, 14.6, 90.0, 0.8)
	s.loot("electric_cabinet", 5.5, 4.6, -90.0, 0.9)
	s.loot("parts_crate", 2.2, 0.4, 20.0, 0.8)
	s.nodes.append({"kind": "beacon", "pos": Vector3(0, 16.0, tz)})


## 파낸 흙 더미 줄(구덩이 바닥과 단 위).
static func _spoil_row(s: FacilityShapes) -> void:
	for k in 4:
		var r := s.rng.randf_range(1.9, 2.7)
		_heap(s, Vector3(-6.0 + k * 4.0, 0, s.rng.randf_range(-0.4, 0.4)), r, r * 0.72, EARTH.lightened(0.08 + 0.03 * k))


# ---------------------------------------------------------------- 광산 트럭·사무동

## 버려진 초대형 광산 트럭(+X가 앞, 길이 약 10m). 타이어 하나가 사람보다 크다.
static func _haul_truck(s: FacilityShapes) -> void:
	var tire := Color(0.09, 0.09, 0.095)
	for e: Array in [[3.0, 2.35, 0.95], [-2.7, 2.2, 1.35]]:  # [x, z, 폭]
		for z: float in [-1.0, 1.0]:
			var at := Vector3(e[0], 1.55, z * float(e[1]))
			var b := Basis(Vector3.RIGHT, PI * 0.5)
			var half := float(e[2]) * 0.5
			PlantShapes.lathe(s, Transform3D(b, at), [Vector2(0, -half), Vector2(0.95, -half), Vector2(1.5, -half * 0.85), Vector2(1.62, -half * 0.45), Vector2(1.62, half * 0.45), Vector2(1.5, half * 0.85), Vector2(0.95, half), Vector2(0, half)], 18, tire)
			PlantShapes.drum(s, Transform3D(b, at + Vector3(0, 0, z * half - 0.05)), 0.8, 0.1, 12, PAINT_DARK)
			PlantShapes.drum(s, Transform3D(b, at + Vector3(0, 0, z * half - 0.02)), 0.34, 0.12, 8, FRAME)
			for k in 18:
				var a := TAU * k / 18.0
				s.deco(Vector3(0.2, 0.1, float(e[2]) * 0.94), at + Vector3(sin(a), cos(a), 0) * 1.6, tire.lightened(0.03), Basis(Vector3.BACK, -a))
			PlantShapes.solid(s, Vector3(3.0, 3.1, float(e[2])), at)
	s.box(Vector3(8.6, 0.8, 1.7), Vector3(0.2, 1.9, 0), FacilityShapes.DETAIL, true, FRAME)
	s.box(Vector3(2.6, 1.7, 3.4), Vector3(3.7, 2.7, 0), FacilityShapes.DETAIL, true, PAINT)
	s.deco(Vector3(0.12, 1.3, 2.6), Vector3(5.03, 2.6, 0), DARK)
	for k in 7:
		s.deco(Vector3(0.06, 1.2, 0.08), Vector3(5.1, 2.6, -1.1 + k * 0.37), FRAME.lightened(0.1))
	s.box(Vector3(1.4, 0.5, 5.4), Vector3(4.2, 3.7, 0), FacilityShapes.DETAIL, true, PAINT)
	s.box(Vector3(2.0, 1.7, 1.9), Vector3(3.5, 4.75, 1.5), FacilityShapes.DETAIL, true, PAINT)
	s.deco(Vector3(0.05, 0.9, 1.5), Vector3(4.52, 4.95, 1.5), GLASS)
	for z: float in [0.53, 2.47]:
		s.deco(Vector3(1.3, 0.85, 0.05), Vector3(3.7, 4.95, z), GLASS)
	_rail(s, [Vector3(4.8, 3.95, 0.3), Vector3(4.8, 3.95, -2.6), Vector3(3.2, 3.95, -2.6)])
	for z: float in [-1.9, 1.9]:
		s.deco(Vector3(0.1, 0.34, 0.5), Vector3(5.02, 3.6, z), FacilityShapes.WHITE)
	# 짐칸: 앞이 들린 큰 통과 운전실 덮개
	var tilt := Basis(Vector3.BACK, 0.1)
	var c := Vector3(-1.7, 3.6, 0)
	s.box(Vector3(6.6, 0.35, 4.6), c, FacilityShapes.DETAIL, true, PAINT_DARK, tilt)
	for z: float in [-1.0, 1.0]:
		s.box(Vector3(6.6, 1.7, 0.25), c + tilt * Vector3(0, 0.9, z * 2.35), FacilityShapes.DETAIL, true, PAINT, tilt)
		for k in 5:
			s.deco(Vector3(0.22, 1.7, 0.2), c + tilt * Vector3(-2.9 + k * 1.45, 0.85, z * 2.52), PAINT_DARK, tilt)
	s.box(Vector3(0.3, 2.2, 4.9), c + tilt * Vector3(3.3, 1.1, 0), FacilityShapes.DETAIL, true, PAINT, tilt)
	s.box(Vector3(2.7, 0.22, 4.9), c + tilt * Vector3(4.5, 2.2, 0), FacilityShapes.DETAIL, true, PAINT, tilt)
	if s.rng.randf() < 0.7:
		PlantShapes.lathe(s, Transform3D(tilt.scaled(Vector3(1.4, 1.0, 1.0)), c + tilt * Vector3(-0.4, 0.2, 0)), [Vector2(2.1, 0), Vector2(1.3, 0.95), Vector2(0, 1.7)], 9, EARTH)
	for k in 9:  # 사다리
		s.deco(Vector3(0.06, 0.05, 0.55), Vector3(5.12, 0.7 + k * 0.34, -2.1), YELLOW)
	for z: float in [-2.38, -1.82]:
		s.deco(Vector3(0.07, 3.2, 0.06), Vector3(5.12, 2.1, z), YELLOW)


## 현장 사무동: 컨테이너 사무실을 쌓은 두 층. 앞 계단으로 위층에 오른다.
static func _mine_office(s: FacilityShapes) -> void:
	var pale := Color(0.62, 0.62, 0.57)
	var h := 2.75
	var d := 5.0
	for lv in 2:
		var y := (h + 0.25) * lv
		for i in (3 if lv == 0 else 2):
			var x := -6.3 + i * 6.3
			var tone := PAINT if (i + lv) % 2 == 0 else Color(0.23, 0.33, 0.4)
			_cabin(s, Vector3(x, y, -1.0), 6.1, d, h, tone, pale, lv * 3 + i)
	# 위층 발코니와 계단(+Z 쪽)
	var y2 := h + 0.25
	s.box(Vector3(12.6, 0.2, 2.0), Vector3(-3.15, y2 - 0.1, 2.55), FacilityShapes.STEEL)
	for x: float in [-9.2, -3.2, 2.9]:
		s.box(Vector3(0.18, y2, 0.18), Vector3(x, y2 * 0.5 - 0.1, 3.4), FacilityShapes.FRAME)
	var n := ceili(y2 / 0.265)
	_stairs(s, Vector3(-9.45 - n * RUN, 0, 2.55), 1.0, y2)
	_rail(s, [Vector3(-9.4, y2, 3.5), Vector3(3.1, y2, 3.5), Vector3(3.1, y2, 1.5)])
	IndustryShapes._sign(s, "노천 광산", Vector3(6.3, 4.4, 1.62), 5.4, 0.95)
	s.box(Vector3(5.8, 1.6, 0.12), Vector3(6.3, 3.8, 1.5), FacilityShapes.STEEL, false)
	s.deco(Vector3(0.07, 3.0, 0.07), Vector3(-8.6, y2 + h + 1.5, -2.6), DARK)
	for k in 3:
		s.deco(Vector3(0.8 - k * 0.2, 0.04, 0.04), Vector3(-8.6, y2 + h + 2.7 - k * 0.4, -2.6), DARK)
	# 1층: 회의실·탈의실·식당, 2층: 소장실·기록실
	s._desk(Vector3(-6.6, 0, -2.2), 0.0)
	s.loot("file_cabinet", -8.8, -1.6, 90.0, 0.9)
	s.loot("medcabinet", -4.2, -3.2, 0.0, 0.8)
	for x: float in [-1.8, -0.6, 0.6]:
		s.loot("security_locker", x, -3.0, 0.0, 0.7)
	s.loot("toolbox", 2.2, -2.6, -90.0, 0.8)
	s.box(Vector3(2.6, 0.08, 0.9), Vector3(6.2, 0.76, -1.6), FacilityShapes.DETAIL, true, FacilityShapes.WOOD)
	for x: float in [5.2, 7.2]:
		s.box(Vector3(0.1, 0.74, 0.8), Vector3(x, 0.37, -1.6), FacilityShapes.FRAME)
	s.loot("fridge", 8.7, -2.7, -90.0, 0.9)
	s.loot("cabinet", 4.0, -3.0, 0.0, 0.8)
	s._desk(Vector3(-6.2, y2, -2.2), 0.0)
	s.loot("office_safe", -8.7, -2.8, 45.0, 1.0, y2)
	s.loot("file_cabinet", -4.0, -3.0, 0.0, 0.8, y2)
	s._desk(Vector3(0.4, y2, -2.2), 0.0)
	s.loot("file_cabinet", 2.4, -2.4, -90.0, 0.9, y2)
	s.loot("parts_crate", -2.0, -2.9, 0.0, 0.7, y2)


## 컨테이너 사무실 한 칸: 앞에 너비 2m 문과 창.
static func _cabin(s: FacilityShapes, at: Vector3, w: float, d: float, h: float, tone: Color, pale: Color, index: int) -> void:
	var t := 0.14
	s.box(Vector3(w, 0.12, d), at + Vector3(0, 0.0, 0), FacilityShapes.FLOOR, at.y > 0.1)
	var win := 1.2
	s.wall(at + Vector3(0, 0, d * 0.5 - t * 0.5), true, w, h, [[-2.6, -0.6, 0.0, 2.2], [win - 0.8, win + 0.8, 1.0, 2.1]], FacilityShapes.METAL, t)
	s.wall(at + Vector3(0, 0, -d * 0.5 + t * 0.5), true, w, h, [[-0.8, 0.8, 1.1, 2.1]], FacilityShapes.METAL, t)
	for e: float in [-1.0, 1.0]:
		s.wall(at + Vector3(e * (w * 0.5 - t * 0.5), 0, 0), false, d - 2.0 * t, h, [], FacilityShapes.METAL, t)
	s.door_trim(at + Vector3(-1.6, 0, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 2.0, 2.2, tone.darkened(0.2))
	s.window_trim(at + Vector3(win, 1.55, d * 0.5 - t * 0.5), Vector3(0, 0, 1), 1.6, 1.1, index % 2 == 0)
	s.window_trim(at + Vector3(0, 1.6, -d * 0.5 + t * 0.5), Vector3(0, 0, -1), 1.6, 1.0, true)
	s.box(Vector3(w + 0.1, 0.18, d + 0.1), at + Vector3(0, h + 0.09, 0), FacilityShapes.STEEL)
	for y: float in [0.12, h - 0.1]:
		s.deco(Vector3(w + 0.06, 0.24, d + 0.06) if y > 1.0 else Vector3(w + 0.04, 0.16, 0.06), at + Vector3(0, y, 0.0 if y > 1.0 else -d * 0.5), tone)
	for e: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			s.deco(Vector3(0.18, h, 0.18), at + Vector3(e * (w * 0.5 - 0.06), h * 0.5, z * (d * 0.5 - 0.06)), tone)
	for k in 10:
		var x := -w * 0.5 + 0.3 + k * (w - 0.6) / 9.0
		if absf(x) > 0.95:
			s.deco(Vector3(0.1, h - 0.4, 0.05), at + Vector3(x, h * 0.5, -d * 0.5 - 0.01), pale)
