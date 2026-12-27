## 건축 부품의 모양과 맞물리는 자리(소켓). 데이터 없이 계산만 한다.
## 길이는 m, 격자 한 변 3m. 모든 덩어리(solid)는 볼록 기둥 하나: 같은 수의 점으로 된 고리 두 개.
##   {"verts": 앞 고리 n개 + 뒤 고리 n개, "n": n, "box": {size, xform}(직육면체일 때만), "panel": 겉모습 정보}
## 부품 기준점: 토대·바닥 = 윗면 가운데, 벽류·계단·지붕 = 바닥 가운데, 경사로·토대 계단 = 붙는 모서리 가운데, 문 = 문틀 바닥 가운데.
class_name PieceShapes
extends RefCounted

const G := 3.0
const H := 3.0
const T := 0.2
const FLOOR_T := 0.2
const DOOR_W := 1.2
const DOOR_H := 2.2
const FRAME_BEAM := 0.2  # 벽 틀 기둥 폭
const HALF_H := 1.5
const LOW_H := 1.0
const HATCH_RIM := 0.3  # 바닥 틀 테두리 폭
const HATCH_HOLE := 1.1  # 사다리 해치의 구멍 한 변
const STAIR_STEPS := 10
const STAIR_W := 2.2
const FLIGHT_W := 1.3  # 꺾이는 계단 한 줄 폭
const STEP_THICK := 0.36
const SPIRAL_R := 1.4
const ROOF_RISE := 1.5
const ROOF_T := 0.16
const PIER_T := 0.55  # 선착장 판의 두께(배가 밑으로 끼지 않게 수면 가까이까지)
const PIER_POST := 0.24
const GARAGE_W := 6.0  # 차고 문틀은 토대 두 칸 너비
const GARAGE_H := 4.5
const GARAGE_BEAM := 0.25
const DROP := 1.5  # 경사로·토대 계단이 내려가는 높이
const APOTHEM := 0.8660254  # 정삼각형(한 변 3m) 가운데에서 변까지
const CIRCUM := 1.7320508  # 가운데에서 꼭짓점까지

## 세모 부품
const TRIS := ["foundation_tri", "floor_tri", "floor_tri_frame", "roof_tri"]
## 벽류의 높이
const WALL_HEIGHTS := {"wall_half": HALF_H, "wall_low": LOW_H, "garage_frame": GARAGE_H}


# ---------------------------------------------------------------- 덩어리

static func box(size: Vector3, center: Vector3, basis := Basis()) -> Dictionary:
	var h := size * 0.5
	return prism(PackedVector2Array([Vector2(-h.x, -h.y), Vector2(h.x, -h.y), Vector2(h.x, h.y), Vector2(-h.x, h.y)]), -h.z, h.z, Transform3D(basis, center))


## 평면 도형(시계 반대 방향, 지역 XY)을 z0~z1로 밀어낸 기둥.
static func prism(outline: PackedVector2Array, z0: float, z1: float, xf := Transform3D()) -> Dictionary:
	var verts := PackedVector3Array()
	for z: float in [z1, z0]:
		for p in outline:
			verts.append(xf * Vector3(p.x, p.y, z))
	var out := {"verts": verts, "n": outline.size(), "panel": {"outline": outline, "z0": z0, "z1": z1, "xform": xf}}
	if outline.size() == 4 and _is_rect(outline):
		var lo := outline[0]
		var hi := outline[2]
		out["box"] = {"size": Vector3(hi.x - lo.x, hi.y - lo.y, z1 - z0), "xform": xf * Transform3D(Basis(), Vector3((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, (z0 + z1) * 0.5))}
	return out


static func _is_rect(o: PackedVector2Array) -> bool:
	return is_equal_approx(o[0].y, o[1].y) and is_equal_approx(o[1].x, o[2].x) and is_equal_approx(o[2].y, o[3].y) and is_equal_approx(o[3].x, o[0].x)


## 위 고리(위에서 볼 때 시계 반대 방향)와 아래 고리로 된 덩어리(경사로처럼 두께가 고르지 않은 것).
static func hull(top: PackedVector3Array, bottom: PackedVector3Array) -> Dictionary:
	return {"verts": top + bottom, "n": top.size()}


## 바닥처럼 누운 판의 자리: 지역 XY 평면을 XZ 평면에 눕히고 +Z가 위.
static func flat(origin := Vector3.ZERO) -> Transform3D:
	return Transform3D(Basis(Vector3.RIGHT, Vector3.FORWARD, Vector3.UP), origin)


## 덩어리의 면들(점 번호 배열, 바깥에서 볼 때 시계 방향).
static func faces(s: Dictionary) -> Array:
	var n: int = s["n"]
	var v: PackedVector3Array = s["verts"]
	var center := Vector3.ZERO
	for p in v:
		center += p / v.size()
	var out: Array = [range(n), range(n, 2 * n)]
	for i in n:
		out.append([i, (i + 1) % n, n + (i + 1) % n, n + i])
	for f: Array in out:
		if face_normal(v, f).dot(v[f[0]] - center) < 0.0:
			f.reverse()
	return out


## 면의 바깥 방향(점 순서가 바깥에서 볼 때 시계 방향일 때).
static func face_normal(v: PackedVector3Array, f: Array) -> Vector3:
	return (v[f[2]] - v[f[0]]).cross(v[f[1]] - v[f[0]]).normalized()


static func tris(s: Dictionary) -> PackedVector3Array:
	var v: PackedVector3Array = s["verts"]
	var out := PackedVector3Array()
	for f: Array in faces(s):
		for i in range(1, f.size() - 1):
			out.append_array([v[f[0]], v[f[i]], v[f[i + 1]]])
	return out


## 덩어리들을 한 메시로(면마다 각진 법선, 재질은 쓰는 쪽에서).
static func mesh_of(list: Array, mesh: ArrayMesh = null) -> ArrayMesh:
	var pos := PackedVector3Array()
	var nor := PackedVector3Array()
	for s: Dictionary in list:
		var v: PackedVector3Array = s["verts"]
		for f: Array in faces(s):
			var n := face_normal(v, f)
			for i in range(1, f.size() - 1):
				pos.append_array([v[f[0]], v[f[i]], v[f[i + 1]]])
				nor.append_array([n, n, n])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = pos
	arrays[Mesh.ARRAY_NORMAL] = nor
	var out := mesh if mesh != null else ArrayMesh.new()
	out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return out


static func collision_shape(s: Dictionary) -> CollisionShape3D:
	var cs := CollisionShape3D.new()
	if s.has("box"):
		var b := BoxShape3D.new()
		b.size = s["box"]["size"]
		cs.shape = b
		cs.transform = s["box"]["xform"]
	else:
		var c := ConvexPolygonShape3D.new()
		c.points = s["verts"]
		cs.shape = c
	return cs


# ---------------------------------------------------------------- 바닥 도형

static func is_tri(type: String) -> bool:
	return type in TRIS


## 토대·바닥·지붕의 바닥 도형(지역 XZ를 (x, -z)로 본 시계 반대 방향, 첫 변이 +Z 쪽).
static func deck_outline(tri: bool) -> PackedVector2Array:
	if tri:
		return PackedVector2Array([Vector2(-G * 0.5, -APOTHEM), Vector2(G * 0.5, -APOTHEM), Vector2(0, CIRCUM)])
	return PackedVector2Array([Vector2(-G * 0.5, -G * 0.5), Vector2(G * 0.5, -G * 0.5), Vector2(G * 0.5, G * 0.5), Vector2(-G * 0.5, G * 0.5)])


## 변마다 자리 하나: 원점 = 변 가운데, +Z = 바깥, X = 변 방향.
static func deck_edges(tri: bool) -> Array[Transform3D]:
	var out: Array[Transform3D] = []
	var sides := 3 if tri else 4
	for i in sides:
		var b := Basis(Vector3.UP, i * TAU / sides)
		out.append(Transform3D(b, b * Vector3(0, 0, APOTHEM if tri else G * 0.5)))
	return out


## 볼록 도형을 안쪽으로 d만큼 줄인다.
static func inset(o: PackedVector2Array, d: float) -> PackedVector2Array:
	var out := PackedVector2Array()
	var n := o.size()
	for i in n:
		var a := (o[i] - o[(i - 1 + n) % n]).normalized()
		var b := (o[(i + 1) % n] - o[i]).normalized()
		var na := Vector2(-a.y, a.x)
		var nb := Vector2(-b.y, b.x)
		out.append(o[i] + (na + nb) * (d / (1.0 + na.dot(nb))))
	return out


## 테두리: 변마다 사다리꼴 하나(바깥 도형과 안쪽 도형 사이).
static func ring(outer: PackedVector2Array, width: float, z0: float, z1: float, xf: Transform3D) -> Array:
	var inner := inset(outer, width)
	var out: Array = []
	var n := outer.size()
	for i in n:
		var j := (i + 1) % n
		out.append(prism(PackedVector2Array([outer[i], outer[j], inner[j], inner[i]]), z0, z1, xf))
	return out


# ---------------------------------------------------------------- 부품 모양

static func wall_height(type: String) -> float:
	return float(WALL_HEIGHTS.get(type, H))


## 부품의 충돌 덩어리들. depth = 토대 깊이, sides = 지붕 옆 막이(1 = 왼쪽, 2 = 오른쪽)나 철조망이 얹힌 담(OuterShapes.WIRE_FIT). tier는 외곽 부품만 본다.
static func solids(type: String, depth := 1.0, sides := 0, tier := "wood") -> Array:
	match type:
		"foundation", "foundation_tri":
			return [prism(deck_outline(is_tri(type)), -depth, 0.0, flat())]
		"pier":
			var out: Array = [prism(deck_outline(false), -PIER_T, 0.0, flat())]
			var side := G * 0.5 - 0.22
			for x: float in [-side, side]:
				for z: float in [-side, side]:
					out.append(box(Vector3(PIER_POST, maxf(depth - PIER_T, 0.1), PIER_POST), Vector3(x, -(depth + PIER_T) * 0.5, z)))
			return out
		"floor", "floor_tri":
			return [prism(deck_outline(is_tri(type)), -FLOOR_T, 0.0, flat())]
		"floor_frame", "floor_tri_frame":
			return ring(deck_outline(is_tri(type)), HATCH_RIM, -FLOOR_T, 0.0, flat())
		"wall", "wall_half", "wall_low":
			var h := wall_height(type)
			return [box(Vector3(G, h, T), Vector3(0, h * 0.5, 0))]
		"doorway":
			var side := (G - DOOR_W) * 0.5
			return [
				box(Vector3(side, H, T), Vector3(-(DOOR_W + side) * 0.5, H * 0.5, 0)),
				box(Vector3(side, H, T), Vector3((DOOR_W + side) * 0.5, H * 0.5, 0)),
				box(Vector3(DOOR_W, H - DOOR_H, T), Vector3(0, (H + DOOR_H) * 0.5, 0)),
			]
		"window":
			var side := (G - DOOR_W) * 0.5
			return [
				box(Vector3(side, H, T), Vector3(-(DOOR_W + side) * 0.5, H * 0.5, 0)),
				box(Vector3(side, H, T), Vector3((DOOR_W + side) * 0.5, H * 0.5, 0)),
				box(Vector3(DOOR_W, 1.0, T), Vector3(0, 0.5, 0)),
				box(Vector3(DOOR_W, 1.0, T), Vector3(0, 2.5, 0)),
			]
		"wall_frame":
			return [
				box(Vector3(FRAME_BEAM, H, T), Vector3(-(G - FRAME_BEAM) * 0.5, H * 0.5, 0)),
				box(Vector3(FRAME_BEAM, H, T), Vector3((G - FRAME_BEAM) * 0.5, H * 0.5, 0)),
				box(Vector3(G - FRAME_BEAM * 2.0, FRAME_BEAM, T), Vector3(0, H - FRAME_BEAM * 0.5, 0)),
			]
		"garage_frame":
			var inner := GARAGE_W - GARAGE_BEAM * 2.0
			return [
				box(Vector3(GARAGE_BEAM, GARAGE_H, T), Vector3(-(GARAGE_W - GARAGE_BEAM) * 0.5, GARAGE_H * 0.5, 0)),
				box(Vector3(GARAGE_BEAM, GARAGE_H, T), Vector3((GARAGE_W - GARAGE_BEAM) * 0.5, GARAGE_H * 0.5, 0)),
				box(Vector3(inner, GARAGE_BEAM, T), Vector3(0, GARAGE_H - GARAGE_BEAM * 0.5, 0)),
			]
		"stairs":
			var out: Array = []
			var rise := H / STAIR_STEPS
			var run := G / STAIR_STEPS
			for i in STAIR_STEPS:
				var top := (i + 1) * rise
				out.append(box(Vector3(STAIR_W, top, run), Vector3(0, top * 0.5, G * 0.5 - (i + 0.5) * run)))
			return out
		"stairs_l", "stairs_u":
			return _turning_stairs(type == "stairs_u")
		"stairs_spiral":
			return _spiral_stairs()
		"ramp":
			var hw := G * 0.5
			var low := -DROP - 0.5
			return [hull(PackedVector3Array([Vector3(-hw, -DROP, G), Vector3(hw, -DROP, G), Vector3(hw, 0, 0), Vector3(-hw, 0, 0)]),
				PackedVector3Array([Vector3(-hw, low, G), Vector3(hw, low, G), Vector3(hw, low, 0), Vector3(-hw, low, 0)]))]
		"foundation_steps":
			var out: Array = []
			var n := roundi(DROP / 0.3)
			for i in n:
				var top := -(i + 1) * 0.3
				var h := DROP + 0.5 + top
				if h > 0.01:
					out.append(box(Vector3(G, h, 0.36), Vector3(0, top - h * 0.5, (i + 0.5) * 0.36)))
			return out
		"roof", "roof_tri":
			return _roof(is_tri(type), sides)
		"door":
			return [box(Vector3(DOOR_W - 0.02, DOOR_H - 0.02, 0.08), Vector3((DOOR_W - 0.02) * 0.5 + 0.01, (DOOR_H - 0.02) * 0.5, 0))]
		"double_door":
			var w := (G - FRAME_BEAM * 2.0) * 0.5
			var h := H - FRAME_BEAM
			return [
				box(Vector3(w - 0.02, h - 0.02, 0.1), Vector3(-w * 0.5, (h - 0.02) * 0.5, 0)),
				box(Vector3(w - 0.02, h - 0.02, 0.1), Vector3(w * 0.5, (h - 0.02) * 0.5, 0)),
			]
		"garage_door":
			return [box(Vector3(GARAGE_W - GARAGE_BEAM * 2.0 - 0.04, GARAGE_H - GARAGE_BEAM - 0.03, 0.12), Vector3(0, (GARAGE_H - GARAGE_BEAM - 0.03) * 0.5, 0))]
		"spikes":
			return [box(Vector3(2.4, 0.9, 0.5), Vector3(0, 0.45, 0))]
		"ladder_hatch":
			return _hatch()
	return OuterShapes.solids(type, tier, depth, sides)


## 바닥 틀에 끼우는 사다리 해치: 뚜껑, 구멍 둘레 판 넷, 아래층까지 내려가는 사다리. 원점 = 윗면 가운데, 사다리는 -Z 쪽.
static func _hatch() -> Array:
	var lie := Basis(Vector3.RIGHT, -PI * 0.5)
	var inner := G - HATCH_RIM * 2.0
	var side := (inner - HATCH_HOLE) * 0.5
	var off := (inner - side) * 0.5
	var out: Array = [box(Vector3(HATCH_HOLE - 0.03, HATCH_HOLE - 0.03, 0.07), Vector3(0, -0.055, 0), lie)]
	for x: float in [-off, off]:
		out.append(box(Vector3(side, inner - 0.01, 0.13), Vector3(x, -0.085, 0), lie))
	for z: float in [-off, off]:
		out.append(box(Vector3(HATCH_HOLE, side, 0.13), Vector3(0, -0.085, z), lie))
	var h := H - 0.2
	var rail := box(Vector3(0.52, h, 0.08), Vector3(0, -0.16 - h * 0.5, -HATCH_HOLE * 0.5 + 0.06))
	rail["ladder"] = true
	out.append(rail)
	return out


## 덩어리마다 경첩 {pivot: 도는 축이 지나는 점, axis: 축, turn: 열릴 때 도는 각도(라디안, 0 = 안 움직임)}. solids와 같은 순서.
static func hinges(type: String, tier := "wood", swing := 1) -> Array:
	if type == "outer_gate":
		return OuterShapes.hinges(tier, swing)
	if type == "ladder_hatch":
		var out: Array = [{"pivot": Vector3(0, -0.02, HATCH_HOLE * 0.5), "axis": Vector3.RIGHT, "turn": deg_to_rad(100.0)}]
		for i in 5:
			out.append({"pivot": Vector3.ZERO, "axis": Vector3.UP, "turn": 0.0})
		return out
	if type == "garage_door":  # 위쪽 가장자리를 축으로 안(-Z)으로 들려 천장 밑에 눕는다
		return [{"pivot": Vector3(0, GARAGE_H - GARAGE_BEAM - 0.1, 0), "axis": Vector3.RIGHT, "turn": PI * 0.5}]
	if type == "double_door":
		var w := (G - FRAME_BEAM * 2.0) * 0.5
		return [{"pivot": Vector3(-w, 0, 0), "axis": Vector3.UP, "turn": -PI * 0.5}, {"pivot": Vector3(w, 0, 0), "axis": Vector3.UP, "turn": PI * 0.5}]
	return [{"pivot": Vector3.ZERO, "axis": Vector3.UP, "turn": -PI * 0.5}]


## ㄱ자(한 번 꺾임)·ㄷ자(되돌아 나옴) 계단. +Z 쪽 왼편에서 올라가기 시작한다.
static func _turning_stairs(back: bool) -> Array:
	var out: Array = []
	var rise := H / STAIR_STEPS
	var x := -G * 0.5 + FLIGHT_W * 0.5
	var first := 5 if not back else 5
	var run := (G - FLIGHT_W) / first
	for i in first:
		out.append(_step(Vector3(FLIGHT_W, 0, run), Vector3(x, (i + 1) * rise, G * 0.5 - (i + 0.5) * run)))
	var y := first * rise
	if back:
		out.append(_step(Vector3(G, 0, FLIGHT_W), Vector3(0, y, -G * 0.5 + FLIGHT_W * 0.5)))
		for i in STAIR_STEPS - first:
			out.append(_step(Vector3(FLIGHT_W, 0, run), Vector3(-x, y + (i + 1) * rise, -G * 0.5 + FLIGHT_W + (i + 0.5) * run)))
	else:
		out.append(_step(Vector3(FLIGHT_W, 0, FLIGHT_W), Vector3(x, y, -G * 0.5 + FLIGHT_W * 0.5)))
		for i in STAIR_STEPS - first:
			out.append(_step(Vector3(run, 0, FLIGHT_W), Vector3(-G * 0.5 + FLIGHT_W + (i + 0.5) * run, y + (i + 1) * rise, -G * 0.5 + FLIGHT_W * 0.5)))
	return out


## 윗면이 top 높이인 디딤판(바닥 아래로는 내려가지 않음).
static func _step(size: Vector3, top: Vector3) -> Dictionary:
	var h := minf(STEP_THICK, top.y)
	return box(Vector3(size.x, h, size.z), top - Vector3(0, h * 0.5, 0))


static func _spiral_stairs() -> Array:
	var out: Array = []
	var post := PackedVector2Array()
	for i in 8:
		post.append(Vector2.from_angle(i * TAU / 8.0) * 0.14)
	out.append(prism(post, 0.0, H, flat()))
	var rise := H / STAIR_STEPS
	var turn := TAU / STAIR_STEPS
	for i in STAIR_STEPS:
		var a0 := PI * 1.5 + i * turn  # +Z 쪽에서 시작
		var o := PackedVector2Array([Vector2.from_angle(a0) * 0.1])
		for k in 3:
			o.append(Vector2.from_angle(a0 + turn * k * 0.5) * SPIRAL_R)
		o.append(Vector2.from_angle(a0 + turn) * 0.1)
		var top := (i + 1) * rise
		out.append(prism(o, top - minf(0.2, top), top, flat()))
	return out


## 지붕: +Z 변이 낮고 안쪽(세모는 꼭짓점)으로 갈수록 ROOF_RISE만큼 높아진다.
static func _roof(tri: bool, sides: int) -> Array:
	var o := deck_outline(tri)
	var low := APOTHEM if tri else G * 0.5
	var run := APOTHEM + CIRCUM if tri else G
	var top := PackedVector3Array()
	var bottom := PackedVector3Array()
	for p in o:
		var y := ROOF_RISE * (low + p.y) / run
		top.append(Vector3(p.x, y + ROOF_T, -p.y))
		bottom.append(Vector3(p.x, y, -p.y))
	var out: Array = [hull(top, bottom)]
	# 옆 막이: 낮은 끝에서 높은 끝까지의 세모 벽
	var ends := [[Vector2(o[0].x, o[0].y), o[o.size() - 1]], [Vector2(o[1].x, o[1].y), o[2]]]
	for k in 2:
		if sides & (1 << k) == 0:
			continue
		var a := Vector3(ends[k][0].x, 0, -ends[k][0].y)
		var b := Vector3(ends[k][1].x, 0, -ends[k][1].y)
		var dir := (b - a).normalized()
		var xf := Transform3D(Basis(dir, Vector3.UP, dir.cross(Vector3.UP)), a)
		out.append(prism(PackedVector2Array([Vector2.ZERO, Vector2(run if not tri else G, 0), Vector2(run if not tri else G, ROOF_RISE)]), -T * 0.5, T * 0.5, xf))
	return out


# ---------------------------------------------------------------- 소켓

## parent 부품에 child 부품을 붙일 수 있는 자리들 [{"xform", "flip": 앞뒤로 뒤집을 수 있음, "view": 보는 방향에 맞춰 고름}].
static func sockets(parent: String, pc: String, child: String, cc: String) -> Array:
	var out: Array = []
	var tri := is_tri(parent)
	match pc:
		"foundation", "floor":
			if cc == pc:
				for e in deck_edges(tri):
					out.append(_sock(e * Transform3D(Basis(Vector3.UP, PI), Vector3.ZERO) * _from_edge(is_tri(child))))
			elif child == "garage_frame":  # 나란한 두 칸의 가운데: 이 칸의 변에서 반 칸 옆
				for e in deck_edges(tri) if not tri else []:
					for x: float in [-G * 0.5, G * 0.5]:
						out.append(_sock(e * Transform3D(Basis(), Vector3(x, 0, 0)), true))
			elif cc == "wall":
				for e in deck_edges(tri):
					out.append(_sock(e, true))
			elif cc == "stairs" and not tri or cc == "roof" and is_tri(child) == tri:
				var n := 3 if tri else 4
				for q in n:
					out.append(_sock(Transform3D(Basis(Vector3.UP, q * TAU / n), Vector3.ZERO), false, true))
			elif child == "ladder_hatch" and parent == "floor_frame":
				for q in 4:
					out.append(_sock(Transform3D(Basis(Vector3.UP, q * PI * 0.5), Vector3.ZERO), false, true))
			elif cc == "ramp" and pc == "foundation":
				for e in deck_edges(tri):
					out.append(_sock(e))
		"wall":
			for x: float in [-G * 0.5, G * 0.5] if parent == "garage_frame" else [0.0]:
				var top := Vector3(x, wall_height(parent), 0)
				if parent == "wall_low" or child == "garage_frame":
					break
				if cc == "wall":
					out.append(_sock(Transform3D(Basis(), top), true))
				elif cc == "floor" or cc == "roof":
					for turn: float in [0.0, PI]:
						out.append(_sock(Transform3D(Basis(Vector3.UP, turn), top) * _from_edge(is_tri(child))))
			if child == "door" and parent == "doorway":
				out.append(_sock(Transform3D(Basis(), Vector3(-DOOR_W * 0.5, 0, 0))))
				out.append(_sock(Transform3D(Basis(Vector3.UP, PI), Vector3(DOOR_W * 0.5, 0, 0))))
			elif child == "double_door" and parent == "wall_frame" or child == "garage_door" and parent == "garage_frame":
				out.append(_sock(Transform3D(), true))
		"outer":
			if cc == "wire":
				out.append(_sock(Transform3D(Basis(), Vector3(0, OuterShapes.WIRE_AT, 0)), true))
		"roof":
			if child == "roof" and parent == "roof":
				out.append(_sock(Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0, -G))))  # 맞배: 높은 변끼리 맞댐
				out.append(_sock(Transform3D(Basis(), Vector3(0, ROOF_RISE, -G))))  # 같은 기울기로 이어 올림
				for x: float in [-G, G]:
					out.append(_sock(Transform3D(Basis(), Vector3(x, 0, 0))))
			elif child == "roof_tri" and parent == "roof_tri":
				var apex := Vector3(0, 0, -CIRCUM)
				for turn: float in [-PI / 3.0, PI / 3.0]:
					var b := Basis(Vector3.UP, turn)
					out.append(_sock(Transform3D(b, apex - b * apex)))
	return out


static func _sock(xf: Transform3D, flip := false, view := false) -> Dictionary:
	return {"xform": xf, "flip": flip, "view": view}


## 첫 변을 원점에 두는 부품 변환(변 바깥이 +Z).
static func _from_edge(tri: bool) -> Transform3D:
	return Transform3D(Basis(), Vector3(0, 0, -(APOTHEM if tri else G * 0.5)))


## 같은 자리로 볼 회전 주기(라디안).
static func yaw_period(type: String, cls: String) -> float:
	match cls:
		"foundation", "floor":
			return TAU / 3.0 if is_tri(type) else PI * 0.5
		"wall", "wire":
			return PI
	return TAU


## 겨눈 곳과 견줄 부품의 대표 점(지역).
static func anchor(type: String, cls: String) -> Vector3:
	match cls:
		"wall":
			return Vector3(0, minf(wall_height(type) * 0.5, 1.0), 0)
		"roof":
			return Vector3(0, ROOF_RISE * 0.5, 0)
		"stairs":
			return Vector3(0, 0.5, 0)
		"ramp":
			return Vector3(0, -DROP * 0.5, G * 0.4)
		"door":
			if type == "ladder_hatch":
				return Vector3.ZERO
			return Vector3(0.0 if type in ["double_door", "garage_door"] else DOOR_W * 0.5, 1.1, 0)
	return Vector3.ZERO


## 겹침 검사용 덩어리들(이웃 부품과 맞닿는 면은 피하도록 줄임).
static func query_solids(type: String, cls: String) -> Array:
	match type:
		"garage_frame":
			var x := GARAGE_W * 0.5 - 0.2
			return [
				box(Vector3(0.1, GARAGE_H - 0.4, T - 0.06), Vector3(-x, (GARAGE_H - 0.3) * 0.5 + 0.05, 0)),
				box(Vector3(0.1, GARAGE_H - 0.4, T - 0.06), Vector3(x, (GARAGE_H - 0.3) * 0.5 + 0.05, 0)),
			]
		"garage_door":
			return [box(Vector3(GARAGE_W - GARAGE_BEAM * 2.0 - 0.1, GARAGE_H - GARAGE_BEAM - 0.2, 0.08), Vector3(0, (GARAGE_H - GARAGE_BEAM) * 0.5, 0))]
		"foundation", "foundation_tri", "pier":
			return [prism(inset(deck_outline(is_tri(type)), 0.05), 0.05, 2.45, flat())]
		"floor", "floor_tri":
			return [prism(inset(deck_outline(is_tri(type)), 0.25), -FLOOR_T + 0.03, -0.03, flat())]
		"floor_frame", "floor_tri_frame":
			# 가운데는 비어 있어 계단·사다리가 지나가도 됨. 테두리 안쪽만 본다
			return ring(inset(deck_outline(is_tri(type)), 0.2), HATCH_RIM - 0.2, -FLOOR_T + 0.03, -0.03, flat())
		"doorway", "wall_frame", "window", "wall", "wall_half", "wall_low":
			# 위쪽 0.3m는 비움(벽 위에 걸친 바닥과 닿지 않게)
			var h := wall_height(type)
			return [box(Vector3(G - 0.5, h - 0.4, T - 0.06), Vector3(0, (h - 0.3) * 0.5 + 0.05, 0))]
		"stairs":
			return [box(Vector3(STAIR_W - 0.1, H - 0.2, G - 0.5), Vector3(0, H * 0.5, 0))]
		"stairs_l", "stairs_u", "stairs_spiral":
			return [box(Vector3(G - 0.5, H - 0.4, G - 0.5), Vector3(0, H * 0.5, 0))]
		"roof":
			var tilt := atan2(ROOF_RISE, G)
			return [box(Vector3(G - 0.6, 0.08, G - 0.7), Vector3(0, ROOF_RISE * 0.5 + ROOF_T * 0.5, 0), Basis(Vector3.RIGHT, tilt))]
		"roof_tri":
			var tilt := atan2(ROOF_RISE, APOTHEM + CIRCUM)
			return [prism(inset(deck_outline(true), 0.35), 0.0, 0.08, Transform3D(Basis(Vector3.RIGHT, tilt), Vector3(0, ROOF_RISE / 3.0 + 0.04, 0)) * flat())]
		"ramp", "foundation_steps":
			return [box(Vector3(G - 0.3, 1.2, 1.3), Vector3(0, 0.2, 1.0))]
		"door":
			return [box(Vector3(DOOR_W - 0.1, DOOR_H - 0.1, 0.06), Vector3(DOOR_W * 0.5, DOOR_H * 0.5, 0))]
		"double_door":
			return [box(Vector3(G - FRAME_BEAM * 2.0 - 0.1, H - FRAME_BEAM - 0.1, 0.08), Vector3(0, (H - FRAME_BEAM) * 0.5, 0))]
		"spikes":
			return [box(Vector3(2.3, 0.6, 0.45), Vector3(0, 0.6, 0))]
		"ladder_hatch":
			return [box(Vector3(2.0, 0.08, 2.0), Vector3(0, -0.1, 0)), box(Vector3(0.6, H - 0.7, 0.2), Vector3(0, -H * 0.5, -HATCH_HOLE * 0.5 + 0.1))]
	return OuterShapes.query_solids(type)
