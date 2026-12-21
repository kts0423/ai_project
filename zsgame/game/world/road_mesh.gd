## 청크 하나의 도로 메시(순수 계산, 작업 스레드에서 호출).
## 아스팔트 띠는 도로 높이(TerrainGen.road_height) 위로 lift만큼 띄우고, 가장자리는 아래로 늘어뜨려 틈이 안 보이게 한다.
## 2m 구간마다 가운데 점이 들어 있는 청크가 그 구간을 맡는다(이웃 청크와 겹치거나 비지 않음).
class_name RoadMesh
extends RefCounted

const STEP := 2.0
const ACROSS: Array[float] = [-1.0, -0.5, 0.0, 0.5, 1.0]  # 반폭 비율(가로로 5점: 굽은 도로 높이를 따라가게)
const SKIRT := 0.2
const DASH_HALF_WIDTH := 0.08
const DASH_RAISE := 0.012


## 도로를 띄우는 높이. 교차로에서 두 띠가 겹쳐도 깜박이지 않게 Z 도로를 조금 더 띄운다.
static func lift(g: TerrainGen, road: Vector2i) -> float:
	return float(g.cfg["roads"]["lift"]) + (0.025 if road.x == 1 else 0.0)


## {verts, normals, colors(아스팔트), collision(윗면 삼각형), marks, marks_normals(중앙선)}. 좌표는 청크 기준.
static func build(g: TerrainGen, cx: int, cz: int, near_roads: Array[Vector2i]) -> Dictionary:
	var rn := g.roads
	var o := g.chunk_origin(cx, cz)
	var out := Mesh3.new()
	var me := Vector2i(cx, cz)
	var dash: Array = g.cfg["roads"]["center_dash"]  # [길이, 간격]
	for road in near_roads:
		var t_lo := o.x if road.x == 0 else o.z
		var n_seg := int(round(g.chunk_size / STEP))
		var lf := lift(g, road)
		var rows: Array = []
		var owned := false
		for i in n_seg:
			var mid := rn.point(road, t_lo + (i + 0.5) * STEP)
			if g.chunk_of(Vector3(mid.x, 0.0, mid.y)) == me:
				owned = true
				break
		if not owned:
			continue
		# 앞뒤로 한 줄씩 더 만들어 법선을 이웃 점으로 계산한다(청크 경계에서도 같은 법선)
		for i in range(-1, n_seg + 2):
			rows.append(_row(g, road, t_lo + i * STEP, lf, o))
		_fill_normals(rows)
		rows = rows.slice(1, rows.size() - 1)
		for i in n_seg:
			var mid := rn.point(road, t_lo + (i + 0.5) * STEP)
			if g.chunk_of(Vector3(mid.x, 0.0, mid.y)) != me:
				continue
			var ra: Array = rows[i]
			var rb: Array = rows[i + 1]
			for j in ACROSS.size() - 1:
				_quad(out, ra[j], ra[j + 1], rb[j + 1], rb[j], Vector3.UP, true)
			# 가장자리 늘어뜨림(바깥을 향함)
			for e: int in [0, ACROSS.size() - 1]:
				var a: Dictionary = ra[e]
				var b: Dictionary = rb[e]
				var outward: Vector3 = a["out"] * signf(ACROSS[e])
				var a2 := {"p": a["p"] - Vector3(0, SKIRT, 0), "n": outward, "c": a["c"]}
				var b2 := {"p": b["p"] - Vector3(0, SKIRT, 0), "n": outward, "c": b["c"]}
				var a1 := {"p": a["p"], "n": outward, "c": a["c"]}
				var b1 := {"p": b["p"], "n": outward, "c": b["c"]}
				_quad(out, a1, b1, b2, a2, outward, false)
		# 중앙 점선(다른 도로와 겹치는 교차로 안은 그리지 않음)
		var dl := float(dash[0])
		var period := dl + float(dash[1])
		for q in range(floori((t_lo - dl) / period), ceili((t_lo + g.chunk_size) / period) + 1):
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
	return out.to_dict()


## t 위치의 가로 단면 점들 [{p(청크 기준), n(법선), c(색), out(+쪽 바깥 방향)}].
static func _row(g: TerrainGen, road: Vector2i, t: float, lf: float, o: Vector3) -> Array:
	var rn := g.roads
	var c := rn.point(road, t)
	var nrm := rn.normal(road, t)
	var row: Array = []
	for a in ACROSS:
		var p := c + nrm * (a * rn.half_width)
		var y := g.road_height(p.x, p.y) + lf
		var shade := 0.92 + g._detail_noise.get_noise_2d(p.x * 0.35, p.y * 0.35) * 0.18
		if absf(a) > 0.99:
			shade *= 0.86
		var col := Color(0.34 * shade, 0.34 * shade, 0.35 * shade)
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

	func to_dict() -> Dictionary:
		return {"verts": verts, "normals": normals, "colors": colors, "collision": collision, "marks": marks, "marks_normals": marks_normals}
