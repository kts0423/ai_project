## 청크 하나의 도로 메시(순수 계산, 작업 스레드에서 호출).
## 아스팔트 띠는 도로 높이(TerrainGen.road_height) 위로 lift만큼 띄우고, 가장자리는 아래로 늘어뜨려 틈이 안 보이게 한다.
## 2m 구간마다 가운데 점이 들어 있는 청크가 그 구간을 맡는다(이웃 청크와 겹치거나 비지 않음).
class_name RoadMesh
extends RefCounted

const STEP := 2.0
const ACROSS: Array[float] = [-1.0, -0.5, 0.0, 0.5, 1.0]  # 반폭 비율(가로로 5점: 굽은 도로 높이를 따라가게)
const SKIRT := 0.2
const BRIDGE_THICK := 0.55  ## 다리 상판 두께
const RAIL_HEIGHT := 0.95  ## 다리 난간 높이
const NAV_REACH := 3.0  ## 길찾기 원본에 넣는 이웃 구간의 폭(굽기 테두리 1m + 몸 반지름보다 넉넉히)
const DASH_HALF_WIDTH := 0.08
const DASH_RAISE := 0.012


## {verts, normals, colors(아스팔트), collision(윗면 삼각형), nav_deck(다리 길찾기 면), marks, marks_normals(중앙선)}. 좌표는 청크 기준.
static func build(g: TerrainGen, cx: int, cz: int, near_roads: Array[Vector2i]) -> Dictionary:
	var rn := g.roads
	var o := g.chunk_origin(cx, cz)
	var out := Mesh3.new()
	var me := Vector2i(cx, cz)
	var dash: Array = g.cfg["roads"]["center_dash"]  # [길이, 간격]
	var rect := Rect2(o.x, o.z, g.chunk_size, g.chunk_size)
	for road in near_roads:
		var lf := rn.lift(road)
		for run: Vector2i in _owned_runs(g, road, rect, me):
			# 앞뒤로 한 줄씩 더 만들어 법선을 이웃 점으로 계산한다(청크 경계에서도 같은 법선)
			var rows: Array = []
			for i in range(run.x - 1, run.y + 3):
				rows.append(_row(g, road, i * STEP, lf, o))
			_fill_normals(rows)
			rows = rows.slice(1, rows.size() - 1)
			for i in run.y - run.x + 1:
				var ra: Array = rows[i]
				var rb: Array = rows[i + 1]
				for j in ACROSS.size() - 1:
					_quad(out, ra[j], ra[j + 1], rb[j + 1], rb[j], Vector3.UP, true)
				var on_bridge := rn.is_bridge(road, (run.x + i + 0.5) * STEP)
				# 가장자리 늘어뜨림(바깥을 향함). 다리는 두꺼운 상판
				for e: int in [0, ACROSS.size() - 1]:
					var a: Dictionary = ra[e]
					var b: Dictionary = rb[e]
					var outward: Vector3 = a["out"] * signf(ACROSS[e])
					var drop := Vector3(0, BRIDGE_THICK if on_bridge else SKIRT, 0)
					var a2 := {"p": a["p"] - drop, "n": outward, "c": a["c"]}
					var b2 := {"p": b["p"] - drop, "n": outward, "c": b["c"]}
					var a1 := {"p": a["p"], "n": outward, "c": a["c"]}
					var b1 := {"p": b["p"], "n": outward, "c": b["c"]}
					_quad(out, a1, b1, b2, a2, outward, false)
				if on_bridge:
					_bridge_part(out, g, ra, rb, run.x + i, o)
		# 중앙 점선(다른 도로와 겹치는 교차로 안은 그리지 않음)
		var dl := float(dash[0])
		var period := dl + float(dash[1])
		for q in rn.steps_in(road, rect.grow(dl), period):
			var ta := q * period
			var mid := rn.point(road, ta + dl * 0.5)
			if g.chunk_of(Vector3(mid.x, 0.0, mid.y)) != me:
				continue
			var crossing := false
			for other in near_roads:
				if other != road and rn.distance(other, mid.x, mid.y) < rn.half_width + 1.5:
					crossing = true
					break
			if crossing:
				continue
			var subs := maxi(1, int(ceil(dl)))
			for s in subs:
				var s0 := ta + dl * s / subs
				var s1 := ta + dl * (s + 1) / subs
				var p0 := _mark_pts(g, road, s0, lf, o)
				var p1 := _mark_pts(g, road, s1, lf, o)
				_mark_quad(out, p0[0], p0[1], p1[1], p1[0])
	var made := out.to_dict()
	made["nav_deck"] = _nav_deck(g, near_roads, rect, me, o, out)
	return made


## 다리가 지나는 청크의 길찾기용 도로 면(다리가 없으면 빈 배열). 이웃 청크가 맡은 구간도 경계 너머 NAV_REACH만큼 넣는다:
## 굽기는 면의 끝을 몸 반지름만큼 깎으므로, 자기 구간만 넣으면 다리 한가운데의 청크 경계에 틈이 생겨 길이 끊긴다.
static func _nav_deck(g: TerrainGen, near_roads: Array[Vector2i], rect: Rect2, me: Vector2i, o: Vector3, own: Mesh3) -> PackedVector3Array:
	var rn := g.roads
	var extra := Mesh3.new()
	var bridge := not own.rails.is_empty()
	for road in near_roads:
		for i in rn.steps_in(road, rect.grow(NAV_REACH + rn.half_width), STEP):
			var mid := rn.point(road, (i + 0.5) * STEP)
			if g.chunk_of(Vector3(mid.x, 0.0, mid.y)) == me:
				continue
			bridge = bridge or rn.is_bridge(road, (i + 0.5) * STEP)
			var lf := rn.lift(road)
			var ra := _row(g, road, i * STEP, lf, o)
			var rb := _row(g, road, (i + 1) * STEP, lf, o)
			for j in ACROSS.size() - 1:
				_quad(extra, ra[j], ra[j + 1], rb[j + 1], rb[j], Vector3.UP, true)
	return own.collision + extra.collision if bridge else PackedVector3Array()


## 이 청크가 맡는 구간들을 이어진 묶음 (첫 번호, 끝 번호)로.
static func _owned_runs(g: TerrainGen, road: Vector2i, rect: Rect2, me: Vector2i) -> Array[Vector2i]:
	var runs: Array[Vector2i] = []
	for i in g.roads.steps_in(road, rect.grow(STEP), STEP):
		var mid := g.roads.point(road, (i + 0.5) * STEP)
		if g.chunk_of(Vector3(mid.x, 0.0, mid.y)) != me:
			continue
		if not runs.is_empty() and runs[-1].y == i - 1:
			runs[-1].y = i
		else:
			runs.append(Vector2i(i, i))
	return runs


## 다리 한 구간: 상판 밑면, 양쪽 난간(기둥·가로대), 8m마다 물속까지 내려가는 교각.
static func _bridge_part(m: Mesh3, g: TerrainGen, ra: Array, rb: Array, i: int, o: Vector3) -> void:
	var last := ACROSS.size() - 1
	var gray := Color(0.42, 0.41, 0.39)
	var down := Vector3(0, BRIDGE_THICK, 0)
	var under: Array = []
	for p: Vector3 in [ra[0]["p"], ra[last]["p"], rb[last]["p"], rb[0]["p"]]:
		under.append({"p": p - down, "n": Vector3.DOWN, "c": gray})
	_quad(m, under[0], under[1], under[2], under[3], Vector3.DOWN, false)
	for e: int in [0, last]:
		var inward: Vector3 = -(ra[e]["out"] as Vector3) * signf(ACROSS[e]) * 0.12
		var a: Vector3 = ra[e]["p"] + inward
		var b: Vector3 = rb[e]["p"] + inward
		_beam(m, a + Vector3(0, RAIL_HEIGHT, 0), b + Vector3(0, RAIL_HEIGHT, 0), 0.07, gray)
		_beam(m, a + Vector3(0, RAIL_HEIGHT * 0.5, 0), b + Vector3(0, RAIL_HEIGHT * 0.5, 0), 0.05, gray)
		_beam(m, a - Vector3(0, 0.1, 0), a + Vector3(0, RAIL_HEIGHT + 0.05, 0), 0.07, gray)
		m.rails.append({"a": a, "b": b})
		if i % 4 == 0:
			var foot: Vector3 = ra[e]["p"] + inward * 6.0
			var bed := g.height(foot.x + o.x, foot.z + o.z) - 0.5
			if foot.y - bed > 1.0:
				_beam(m, Vector3(foot.x, bed, foot.z), foot - down, 0.3, gray)


## 두 점을 잇는 네모 기둥(반폭 r). 양 끝은 막지 않는다.
static func _beam(m: Mesh3, a: Vector3, b: Vector3, r: float, c: Color) -> void:
	var dir := (b - a).normalized()
	var side := dir.cross(Vector3.UP)
	side = Vector3.RIGHT if side.length() < 0.1 else side.normalized()
	var up := side.cross(dir).normalized()
	for f: Array in [[side, up], [up, -side], [-side, -up], [-up, side]]:
		var n: Vector3 = f[0]
		var t: Vector3 = f[1]
		var q: Array = []
		for p: Vector3 in [a + (n - t) * r, a + (n + t) * r, b + (n + t) * r, b + (n - t) * r]:
			q.append({"p": p, "n": n, "c": c})
		_quad(m, q[0], q[1], q[2], q[3], n, false)


## t 위치의 가로 단면 점들 [{p(청크 기준), n(법선), c(색), out(+쪽 바깥 방향)}].
static func _row(g: TerrainGen, road: Vector2i, t: float, lf: float, o: Vector3) -> Array:
	var rn := g.roads
	var c := rn.point(road, t)
	var nrm := rn.normal(road, t)
	var row: Array = []
	for a in ACROSS:
		var p := c + nrm * (a * rn.half_width)
		var y := g.road_height(p.x, p.y) + lf
		var shade := 0.92 + g.detail_noise.get_noise_2d(p.x * 0.35, p.y * 0.35) * 0.18
		if absf(a) > 0.99:
			shade *= 0.86
		var col := Color(0.34 * shade, 0.34 * shade, 0.35 * shade)
		col = GroundPaint.road_dust(g, p.x, p.y, col, absf(a))
		row.append({"p": Vector3(p.x - o.x, y, p.y - o.z), "n": Vector3.UP, "c": col, "out": Vector3(nrm.x, 0.0, nrm.y)})
	return row


## 매끈한 법선: 앞뒤 줄·좌우 점의 차이로(도로 높이를 다시 계산하지 않음). 첫·끝 줄은 계산용이라 그대로 둔다.
static func _fill_normals(rows: Array) -> void:
	var w := ACROSS.size()
	for i in range(1, rows.size() - 1):
		for j in w:
			var along: Vector3 = rows[i + 1][j]["p"] - rows[i - 1][j]["p"]
			var across: Vector3 = rows[i][mini(j + 1, w - 1)]["p"] - rows[i][maxi(j - 1, 0)]["p"]
			var n := along.cross(across).normalized()
			if n.y < 0.0:
				n = -n
			rows[i][j]["n"] = n


static func _mark_pts(g: TerrainGen, road: Vector2i, t: float, lf: float, o: Vector3) -> Array:
	var rn := g.roads
	var c := rn.point(road, t)
	var nrm := rn.normal(road, t)
	var pts: Array = []
	for s: float in [-1.0, 1.0]:
		var p := c + nrm * (s * DASH_HALF_WIDTH)
		pts.append(Vector3(p.x - o.x, g.road_height(p.x, p.y) + lf + DASH_RAISE, p.y - o.z))
	return pts


## 사각형 a-b-c-d를 삼각형 둘로. face 방향(위 또는 바깥)을 앞면으로 감는다(Godot 앞면 = 시계 방향).
## (Packed 배열은 함수 인자로는 참조로 넘어가지만, as 변환은 복사본을 만든다 → 배열을 인자로 받는다)
static func _quad(m: Mesh3, a: Dictionary, b: Dictionary, c: Dictionary, d: Dictionary, face: Vector3, top: bool) -> void:
	for tri: Array in [[a, b, c], [a, c, d]]:
		var p0: Vector3 = tri[0]["p"]
		var p1: Vector3 = tri[1]["p"]
		var p2: Vector3 = tri[2]["p"]
		if (p2 - p0).cross(p1 - p0).dot(face) < 0.0:
			tri = [tri[0], tri[2], tri[1]]
		for v: Dictionary in tri:
			m.verts.append(v["p"])
			m.normals.append(v["n"])
			m.colors.append(v["c"])
			if top:
				m.collision.append(v["p"])


static func _mark_quad(m: Mesh3, a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> void:
	for tri: Array in [[a, b, c], [a, c, d]]:
		var p0: Vector3 = tri[0]
		var p1: Vector3 = tri[1]
		var p2: Vector3 = tri[2]
		if (p2 - p0).cross(p1 - p0).y < 0.0:
			tri = [p0, p2, p1]
		for v: Vector3 in tri:
			m.marks.append(v)
			m.marks_normals.append(Vector3.UP)


## 만드는 중인 배열 묶음.
class Mesh3:
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var collision := PackedVector3Array()
	var marks := PackedVector3Array()
	var marks_normals := PackedVector3Array()
	var rails: Array = []  # 다리 난간 충돌 [{a, b}](바닥 높이의 두 끝)

	func to_dict() -> Dictionary:
		return {"rails": rails, "verts": verts, "normals": normals, "colors": colors, "collision": collision, "marks": marks, "marks_normals": marks_normals}
