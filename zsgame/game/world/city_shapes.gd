## 대도시 건물의 뼈대(순수 계산, CityBuildings가 부름): 외벽·창·층 바닥·계단실·옥상.
## 건물 하나를 두 벌로 만든다: 가까울 때 그리는 것(들어가는 층의 뚫린 벽·실내·장식)과 멀 때 그리는 것(창까지 재질이 그리는 상자 하나).
## 그래서 수십 층 건물도 멀리서는 삼각형 수십 개, 그리기 한 번이다. 들어갈 수 없는 위층은 가까워도 상자로 둔다.
## 좌표는 건물 기준(+Z = 앞면, 바닥 0). 벽 길이는 창 한 칸(3m)의 배수로 할 것.
class_name CityShapes
extends RefCounted

const FLOOR := 3.3
const T := 0.3
const SLAB := 0.3
enum { BRICK, TAN_BRICK, CONCRETE, PLASTER }
enum { APARTMENT, RIBBON, SLIM, CURTAIN, BLANK }
## 창 모양: [칸 너비, 창 너비, 창 아래 높이, 창 높이]. facade.gdshader의 STYLES와 같아야 한다.
const STYLES := [[3.0, 1.5, 0.95, 1.45], [3.0, 2.7, 0.8, 1.9], [3.0, 1.3, 0.7, 1.8], [1.5, 1.4, 0.12, 3.06]]
## 계단실: 한 번 꺾어 오르는 계단. 폭, 참 깊이, 한 번 오르는 길이
const CORE_W := 4.2
const LANDING := 1.9
const RUN := 2.4
const CORE_D := LANDING + RUN
## 가까운 모양을 그리는 거리(m, 건물 크기의 반을 더해 씀)
const NEAR := 58.0
const FACADE := "facade"
const FACADE_CUT := "facade_cut"
const WALL_IN := "city_wall"

const FRAME := Color(0.2, 0.21, 0.2)
const TRIM := Color(0.5, 0.48, 0.43)

var s: FacilityShapes
var w := 0.0
var d := 0.0
var floors := 1
## 들어갈 수 있는 층 수
var open := 1
var wall := CONCRETE
var style := RIBBON
var tint := Color.WHITE
var seed_f := 0.0
var core := NAN  ## 계단실 가운데 x(없으면 NAN)
var roof_access := false
## 1층만 다른 창 모양(상점·로비)
var ground_style := -1
var _near := {}
var _cut := {}
var _far := {}


static func _bucket() -> Dictionary:
	return {"verts": PackedVector3Array(), "normals": PackedVector3Array(), "uvs": PackedVector2Array(), "uvs2": PackedVector2Array(), "colors": PackedColorArray()}


static func make(shapes: FacilityShapes, width: float, depth: float, opts: Dictionary) -> CityShapes:
	var c := CityShapes.new()
	c.s = shapes
	c.w = width
	c.d = depth
	for k: String in opts:
		c.set(k, opts[k])
	c.seed_f = float(shapes.rng.randi() % 997)
	c._near = _bucket()
	c._cut = _bucket()
	c._far = _bucket()
	return c


func height() -> float:
	return floors * FLOOR


## 네 벽 [왼쪽 아래 모서리(밖에서 볼 때), 벽을 따라가는 방향, 바깥 방향, 길이]
func sides() -> Array:
	return [
		[Vector3(-w * 0.5, 0, d * 0.5), Vector3.RIGHT, Vector3.BACK, w], [Vector3(w * 0.5, 0, -d * 0.5), Vector3.LEFT, Vector3.FORWARD, w],
		[Vector3(w * 0.5, 0, d * 0.5), Vector3.FORWARD, Vector3.RIGHT, d], [Vector3(-w * 0.5, 0, -d * 0.5), Vector3.BACK, Vector3.LEFT, d],
	]


## 외벽 한 조각(u0~u1, v0~v1). 무늬는 벽 기준 자리에 맞으므로 조각을 나눠도 이어진다.
func panel(to: Dictionary, side: Array, u0: float, u1: float, v0: float, v1: float, kind: int, inset := 0.0) -> void:
	if u1 - u0 < 0.005 or v1 - v0 < 0.005:
		return
	var along: Vector3 = side[1]
	var n: Vector3 = side[2]
	var o: Vector3 = side[0] - n * inset
	var a := o + along * u0 + Vector3.UP * v0
	var b := o + along * u1 + Vector3.UP * v0
	var c := o + along * u1 + Vector3.UP * v1
	var e := o + along * u0 + Vector3.UP * v1
	# 배열을 사전에서 꺼내 고치고 다시 넣는다(사전 안의 Packed 배열은 as로 바꾸면 사본이 됨)
	var verts: PackedVector3Array = to["verts"]
	var normals: PackedVector3Array = to["normals"]
	var uvs: PackedVector2Array = to["uvs"]
	var uvs2: PackedVector2Array = to["uvs2"]
	var colors: PackedColorArray = to["colors"]
	verts.append_array([e, c, b, e, b, a])
	var ta := Vector2(u0, v0)
	var tb := Vector2(u1, v0)
	var tc := Vector2(u1, v1)
	var te := Vector2(u0, v1)
	uvs.append_array([te, tc, tb, te, tb, ta])
	var info := Vector2(wall + kind * 8, seed_f)
	for i in 6:
		normals.append(n)
		uvs2.append(info)
		colors.append(tint)
	to["verts"] = verts
	to["normals"] = normals
	to["uvs"] = uvs
	to["uvs2"] = uvs2
	to["colors"] = colors


## 사각형 면 하나(재질 mat). toward = 보이는 쪽.
func face(mat: String, a: Vector3, b: Vector3, c: Vector3, e: Vector3, toward: Vector3, color := Color.WHITE) -> void:
	var t := PackedVector3Array()
	BuildingGen._add_quad(t, a, b, c, e, (a + b + c + e) * 0.25 - toward)
	s.tris.append([mat, t, color])


## 보이지 않는 충돌·길찾기 상자.
func solid(size: Vector3, pos: Vector3, nav := true, basis := Basis()) -> void:
	s.boxes.append({"size": size, "xform": Transform3D(basis, pos), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": nav, "hidden": true})


# ---------------------------------------------------------------- 외벽

## 층마다의 벽. doors = {변 번호: [[가운데 u, 너비, 높이], …]}(1층). blank = 창을 내지 않을 자리 [[변, u0, u1], …].
func walls(doors: Dictionary, blank: Array = []) -> void:
	var list := sides()
	for i in 4:
		var side: Array = list[i]
		var gs := ground_style if ground_style >= 0 else style
		panel(_far, side, 0.0, side[3], -0.3, FLOOR, gs)
		panel(_far, side, 0.0, side[3], FLOOR, height(), style)
		for k in open:
			_open_wall(side, k, gs if k == 0 else style, doors.get(i, []) if k == 0 else [], blank.filter(func(b: Array) -> bool: return b[0] == i))
		if open < floors:
			panel(_near, side, 0.0, side[3], open * FLOOR, height(), gs if open == 0 else style)
	if open < floors:
		var y0 := open * FLOOR
		solid(Vector3(w, height() - y0 + (0.3 if open == 0 else 0.0), d), Vector3(0, (height() + y0) * 0.5 - (0.15 if open == 0 else 0.0), 0), open == 0)


## 들어가는 층의 벽: 창이 뚫린 벽 면(안팎), 창 자리의 틀 그림, 충돌은 창 아래·위 띠와 창 사이 기둥만.
func _open_wall(side: Array, k: int, kind: int, doors: Array, blank: Array) -> void:
	var y := k * FLOOR
	var length: float = side[3]
	var along: Vector3 = side[1]
	var out: Vector3 = side[2]
	var st: Array = STYLES[kind]
	var holes: Array = []  # [u0, u1, 아래, 위, 문인지]
	for dr: Array in doors:
		holes.append([dr[0] - dr[1] * 0.5, dr[0] + dr[1] * 0.5, -0.3, dr[2], true])
	for i in int(round(length / st[0])):
		var u0: float = i * st[0] + (st[0] - st[1]) * 0.5
		var u1: float = u0 + st[1]
		if u0 < T + 0.05 and kind == CURTAIN or u1 > length - T - 0.05 and kind == CURTAIN:
			continue
		if holes.any(func(h: Array) -> bool: return h[4] and u1 > h[0] - 0.15 and u0 < h[1] + 0.15):
			continue
		if blank.any(func(b: Array) -> bool: return u1 > b[1] and u0 < b[2]):
			continue
		holes.append([u0, u1, st[2], st[2] + st[3], false])
	holes.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var top := FLOOR
	var bottom := -0.3 if k == 0 else 0.0
	var u := 0.0
	var piers: Array = []
	for h: Array in holes + [[length, length, 0.0, 0.0, false]]:
		if h[0] - u > 0.005:
			piers.append([u, h[0]])
		u = h[1]
	for p: Array in piers:
		_wall_faces(side, p[0], p[1], y + bottom, y + top)
	for h: Array in holes:
		if not h[4]:
			_wall_faces(side, h[0], h[1], y + bottom, y + h[2])
			panel(_cut, side, h[0], h[1], y + h[2], y + h[3], kind, 0.12)
		_wall_faces(side, h[0], h[1], y + h[3], y + top)
		_reveal(side, h, y)
	# 충돌: 문 사이를 잇는 아래 띠, 온 벽의 위 띠, 창 사이 기둥
	var mid: Vector3 = side[0] - out * T * 0.5
	var basis := Basis(along, Vector3.UP, out)
	var sill: float = st[2]
	var hi: float = st[2] + st[3]
	var spans: Array = []
	u = 0.0
	for h: Array in holes:
		if h[4]:
			spans.append([u, h[0]])
			u = h[1]
			hi = minf(hi, h[3])
	spans.append([u, length])
	for sp: Array in spans:
		if sp[1] - sp[0] > 0.02:
			solid(Vector3(sp[1] - sp[0], sill - bottom, T), mid + along * (sp[0] + sp[1]) * 0.5 + Vector3.UP * (y + (sill + bottom) * 0.5), true, basis)
	solid(Vector3(length, top - hi, T), mid + along * length * 0.5 + Vector3.UP * (y + (hi + top) * 0.5), true, basis)
	for p: Array in piers:
		solid(Vector3(p[1] - p[0], hi - sill, T), mid + along * (p[0] + p[1]) * 0.5 + Vector3.UP * (y + (hi + sill) * 0.5), true, basis)


## 벽 조각의 바깥 면과 안쪽 면.
func _wall_faces(side: Array, u0: float, u1: float, v0: float, v1: float) -> void:
	if u1 - u0 < 0.005 or v1 - v0 < 0.005:
		return
	panel(_near, side, u0, u1, v0, v1, BLANK)
	var along: Vector3 = side[1]
	var out: Vector3 = side[2]
	var o: Vector3 = side[0] - out * T
	face(WALL_IN, o + along * u0 + Vector3.UP * v0, o + along * u1 + Vector3.UP * v0, o + along * u1 + Vector3.UP * v1, o + along * u0 + Vector3.UP * v1, -out)


## 창·문 구멍의 옆면·윗면·아랫면(벽 두께).
func _reveal(side: Array, h: Array, y: float) -> void:
	var along: Vector3 = side[1]
	var out: Vector3 = side[2]
	var o: Vector3 = side[0]
	var v0 := y + maxf(h[2], 0.0)
	var v1: float = y + h[3]
	var p := func(u: float, v: float, deep: float) -> Vector3: return o + along * u + Vector3.UP * v - out * deep
	var c := TRIM.darkened(0.15)
	face(FacilityShapes.DETAIL, p.call(h[0], v0, 0.0), p.call(h[0], v0, T), p.call(h[0], v1, T), p.call(h[0], v1, 0.0), along, c)
	face(FacilityShapes.DETAIL, p.call(h[1], v0, 0.0), p.call(h[1], v0, T), p.call(h[1], v1, T), p.call(h[1], v1, 0.0), -along, c)
	face(FacilityShapes.DETAIL, p.call(h[0], v1, 0.0), p.call(h[1], v1, 0.0), p.call(h[1], v1, T), p.call(h[0], v1, T), Vector3.DOWN, c)
	if not h[4]:
		face(FacilityShapes.DETAIL, p.call(h[0], v0, 0.0), p.call(h[1], v0, 0.0), p.call(h[1], v0, T), p.call(h[0], v0, T), Vector3.UP, c)


# ---------------------------------------------------------------- 층·계단·옥상

## 1층 바닥과 위층 바닥. mats = 층마다 바닥 재질(모자라면 마지막 것). holes = [[층, Rect2], …] 뚫린 곳(그 층 바닥).
func slabs(mats: Array, holes: Array = []) -> void:
	var inner := Rect2(-w * 0.5 + T, -d * 0.5 + T, w - 2.0 * T, d - 2.0 * T)
	s.box(Vector3(inner.size.x, 0.08, inner.size.y), Vector3(0, 0.02, 0), mats[0], false)
	for k in range(1, open + 1):
		var y := k * FLOOR
		var cuts: Array = []
		if not is_nan(core) and (k < open or roof_access):
			cuts.append(core_rect())
		for h: Array in holes:
			if h[0] == k:
				cuts.append(h[1])
		var parts: Array = [inner]
		for c: Rect2 in cuts:
			var next: Array = []
			for r: Rect2 in parts:
				next.append_array(minus(r, c))
			parts = next
		var mat: String = mats[mini(k, mats.size() - 1)]
		for r: Rect2 in parts:
			var m := r.get_center()
			var walk := k < open or roof_access
			s.boxes.append({"size": Vector3(r.size.x, SLAB, r.size.y), "xform": Transform3D(Basis(), Vector3(m.x, y - SLAB * 0.5, m.y)), "mat": mat if walk else FacilityShapes.CONCRETE, "color": Color.WHITE, "collide": true, "nav": walk, "hidden": true})
			if k < open or roof_access:
				face(mat if k < open else FacilityShapes.CONCRETE, Vector3(r.position.x, y, r.position.y), Vector3(r.end.x, y, r.position.y), Vector3(r.end.x, y, r.end.y), Vector3(r.position.x, y, r.end.y), Vector3.UP)
			face(WALL_IN, Vector3(r.position.x, y - SLAB, r.position.y), Vector3(r.end.x, y - SLAB, r.position.y), Vector3(r.end.x, y - SLAB, r.end.y), Vector3(r.position.x, y - SLAB, r.end.y), Vector3.DOWN)
		for c: Rect2 in cuts:  # 뚫린 곳의 옆면(바닥 두께)
			for e: Array in [[c.position, Vector2(c.end.x, c.position.y), Vector3.BACK], [Vector2(c.position.x, c.end.y), c.end, Vector3.FORWARD], [c.position, Vector2(c.position.x, c.end.y), Vector3.RIGHT], [Vector2(c.end.x, c.position.y), c.end, Vector3.LEFT]]:
				var a := Vector3(e[0].x, y, e[0].y)
				var b := Vector3(e[1].x, y, e[1].y)
				face(FacilityShapes.CONCRETE, a, b, b + Vector3.DOWN * SLAB, a + Vector3.DOWN * SLAB, e[2])


## a에서 b를 뺀 사각형들.
static func minus(a: Rect2, b: Rect2) -> Array:
	var i := a.intersection(b)
	if i.size.x < 0.01 or i.size.y < 0.01:
		return [a]
	var out: Array = []
	for r: Rect2 in [Rect2(a.position, Vector2(a.size.x, i.position.y - a.position.y)), Rect2(Vector2(a.position.x, i.end.y), Vector2(a.size.x, a.end.y - i.end.y)),
			Rect2(Vector2(a.position.x, i.position.y), Vector2(i.position.x - a.position.x, i.size.y)), Rect2(Vector2(i.end.x, i.position.y), Vector2(a.end.x - i.end.x, i.size.y))]:
		if r.size.x > 0.01 and r.size.y > 0.01:
			out.append(r)
	return out


## 계단실이 차지하는 곳(뒷벽에 붙는다).
func core_rect() -> Rect2:
	return Rect2(core - CORE_W * 0.5, -d * 0.5 + T, CORE_W, CORE_D)


## 계단실: 층마다 왼쪽으로 반 층 올라 참에서 돌아 오른쪽으로 마저 오른다. 양옆은 벽, 앞은 트여 있다.
## 더 못 올라가는 계단(위층이 막힌 건물)은 만들지 않는다.
func stairs() -> void:
	var r := core_rect()
	var ups := open if roof_access else open - 1
	var zb := r.position.y
	var zf := r.end.y
	var half := (CORE_W - 0.12) * 0.5
	var rise := FLOOR * 0.5
	var slope := atan2(rise, RUN)
	var long := Vector2(RUN, rise).length()
	var steps := 9
	for k in ups:
		var y := k * FLOOR
		for f in 2:  # 0 = 왼쪽 오르막(뒤로), 1 = 오른쪽 오르막(앞으로)
			var x := r.position.x + half * 0.5 if f == 0 else r.end.x - half * 0.5
			var y0 := y + rise * f
			var tilt := Basis(Vector3.RIGHT, slope if f == 0 else -slope)
			var mid := Vector3(x, y0 + rise * 0.5, zf - RUN * 0.5)
			solid(Vector3(half, 0.2, long), mid + tilt * Vector3(0, -0.1, 0), true, tilt)
			s.deco(Vector3(half, 0.1, long), mid + tilt * Vector3(0, -0.24, 0), Color(0.42, 0.41, 0.38), tilt)
			for i in steps:
				var z0 := zf - RUN * i / steps if f == 0 else zf - RUN + RUN * i / steps
				var z1 := z0 - RUN / steps if f == 0 else z0 + RUN / steps
				var top := y0 + rise * (i + 1) / steps - 0.04
				var low := top - rise / steps - 0.1
				var xa := x - half * 0.5
				var xb := x + half * 0.5
				face(FacilityShapes.CONCRETE, Vector3(xa, top, z0), Vector3(xb, top, z0), Vector3(xb, top, z1), Vector3(xa, top, z1), Vector3.UP)
				face(FacilityShapes.CONCRETE, Vector3(xa, low, z0), Vector3(xb, low, z0), Vector3(xb, top, z0), Vector3(xa, top, z0), Vector3(0, 0, z0 - z1).normalized())
		s.box(Vector3(CORE_W, 0.2, LANDING), Vector3(core, y + rise - 0.1, zb + LANDING * 0.5), FacilityShapes.CONCRETE)
		# 두 계단 사이의 난간 벽
		solid(Vector3(0.12, FLOOR, RUN), Vector3(core, y + FLOOR * 0.5, zf - RUN * 0.5))
		for f in 2:
			var tilt := Basis(Vector3.RIGHT, slope if f == 0 else -slope)
			s.deco(Vector3(0.07, 0.07, long), Vector3(core, y + rise * (f + 0.5) + 0.95, zf - RUN * 0.5), FRAME, tilt)
			for i in 3:
				var q := (i + 0.5) / 3.0
				s.deco(Vector3(0.04, 0.95, 0.04), Vector3(core, y + rise * (f + (q if f == 0 else 1.0 - q)) + 0.48, zf - RUN * q), FRAME)
	var tops := ups + (1 if roof_access else 1)
	for k in tops:
		if k >= open and not roof_access:
			break
		var y := k * FLOOR
		var h := FLOOR - SLAB if k < open else 2.6
		for e: float in [-1.0, 1.0]:
			s.box(Vector3(0.15, h, CORE_D), Vector3(core + e * (CORE_W * 0.5 + 0.075), y + h * 0.5, (zb + zf) * 0.5), WALL_IN)
	if ups > 0:  # 맨 위: 내려가는 왼쪽 구멍 앞의 난간
		var y := ups * FLOOR
		solid(Vector3(half, 1.0, 0.1), Vector3(r.position.x + half * 0.5, y + 0.5, zf - 0.05))
		s.deco(Vector3(half, 0.06, 0.06), Vector3(r.position.x + half * 0.5, y + 1.0, zf - 0.05), FRAME)
		s.deco(Vector3(half, 0.05, 0.04), Vector3(r.position.x + half * 0.5, y + 0.55, zf - 0.05), FRAME)
	if roof_access:  # 옥상 계단실 지붕과 뒷벽
		var y := open * FLOOR
		s.box(Vector3(CORE_W + 0.7, 0.2, CORE_D + 0.7), Vector3(core, y + 2.7, (zb + zf) * 0.5), FacilityShapes.CONCRETE)
		s.box(Vector3(CORE_W + 0.3, 2.6, 0.2), Vector3(core, y + 1.3, zb - 0.1), FacilityShapes.CONCRETE)


## 옥상 바닥·난간·기계. 멀리서도 보이는 큰 것은 두 벌 모두에 넣는다.
func roof(gear := 2) -> void:
	var y := height()
	var q := func(to_near: bool, a: Vector3, b: Vector3, c: Vector3, e: Vector3, n: Vector3, col: Color) -> void:
		if to_near:
			face(FacilityShapes.DETAIL, a, b, c, e, n, col)
		else:
			far_face(a, b, c, e, n, col)
	var x := w * 0.5
	var z := d * 0.5
	var pave := Color(0.3, 0.29, 0.27)
	if not roof_access or open < floors:
		q.call(true, Vector3(-x, y, -z), Vector3(x, y, -z), Vector3(x, y, z), Vector3(-x, y, z), Vector3.UP, pave)
	q.call(false, Vector3(-x, y, -z), Vector3(x, y, -z), Vector3(x, y, z), Vector3(-x, y, z), Vector3.UP, pave)
	for side: Array in sides():
		var out: Vector3 = side[2]
		var m: Vector3 = side[0] + (side[1] as Vector3) * float(side[3]) * 0.5
		var b := Basis(side[1], Vector3.UP, out)
		both(Vector3(float(side[3]) + 0.3, 0.9, 0.3), m + Vector3.UP * (y + 0.3) , TRIM.darkened(0.1), b)
		if roof_access and open == floors:
			solid(Vector3(side[3], 1.0, 0.3), m + Vector3.UP * (y + 0.35), true, b)
	var rng := RandomNumberGenerator.new()
	rng.seed = int(seed_f)
	for i in gear:
		var size := Vector3(rng.randf_range(1.6, 3.4), rng.randf_range(1.0, 2.6), rng.randf_range(1.4, 2.6))
		var at := Vector3(rng.randf_range(-x + 2.6, x - 2.6), y + size.y * 0.5, rng.randf_range(0.0, z - 2.4) if not is_nan(core) else rng.randf_range(-z + 2.4, z - 2.4))
		both(size, at, Color(0.4, 0.41, 0.4).darkened(rng.randf() * 0.25))
		if roof_access:
			solid(size, at)
		else:
			s.deco(Vector3(size.x * 0.7, 0.12, size.z * 0.7), at + Vector3.UP * (size.y * 0.5 + 0.06), FRAME)


## 가까운 모양과 먼 모양에 모두 넣는 색 상자.
func both(size: Vector3, at: Vector3, color: Color, basis := Basis()) -> void:
	s.deco(size, at, color, basis)
	var t := BuildingGen.box_tris(size, Transform3D(basis, at))
	BuildingGen._add_tris(s.far, FacilityShapes.DETAIL, t, color)


func far_face(a: Vector3, b: Vector3, c: Vector3, e: Vector3, n: Vector3, color: Color) -> void:
	var t := PackedVector3Array()
	BuildingGen._add_quad(t, a, b, c, e, (a + b + c + e) * 0.25 - n)
	BuildingGen._add_tris(s.far, FacilityShapes.DETAIL, t, color)


## 벽을 두르는 돌림띠(가까울 때만).
func band(y: float, size := 0.35, deep := 0.14, color := TRIM) -> void:
	for side: Array in sides():
		var m: Vector3 = side[0] + (side[1] as Vector3) * float(side[3]) * 0.5
		s.deco(Vector3(float(side[3]) + deep * 2.0, size, deep), m + (side[2] as Vector3) * deep * 0.5 + Vector3.UP * y, color, Basis(side[1], Vector3.UP, side[2]))


## 모은 외벽을 넘긴다(FacilityShapes.finish가 메시로 묶음).
func done() -> void:
	s.facade = {FACADE: _near, FACADE_CUT: _cut}
	if not (_far["verts"] as PackedVector3Array).is_empty():
		s.far[FACADE] = _far
	s.near_range = NEAR + Vector2(w, d).length() * 0.5
