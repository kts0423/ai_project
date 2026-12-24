## 지하철 노선(순수 계산, 월드 판 7~): 큰 시설마다 역 하나, 모든 역을 한 바퀴 도는 터널 하나. TerrainGen.metro()가 한 번만 만들어 둔다.
## - 역 자리: 시설 정문 앞, 담장과 도로 사이(FacilityGen이 부지를 고를 때 stand_for로 정한다). 시설 안 배치와 상관없어 새 시설에도 그대로 생긴다.
## - 순서: 역들의 가운데에서 본 방위 순서 → 어떤 개수든 서로 엇갈리지 않는 고리가 된다. 역마다 앞뒤 어느 쪽으로 나갈지는 다음 역 방향으로 정한다.
## - 길: 섬 격자 위 최단 경로. 땅이 너무 낮아 터널을 덮지 못하는 곳(강바닥·바다)과 시설 지하실, 먼저 놓은 터널은 피한다.
##   그다음 곧은 구간으로 줄이고 모퉁이를 둥글게 돈다.
## - 높이: 두 역 사이를 곧게 잇되, 땅을 cover만큼 덮는 선 아래로 내려간다(기울기 max_grade 이하).
class_name MetroMap
extends RefCounted

const DATA_PATH := "res://data/metro.json"
## 길찾기에서 막는 폭(m): 다른 터널, 시설 지하실, 다른 역
const TUNNEL_GAP := 36.0
const BASEMENT_GAP := 14.0
const STATION_GAP := 58.0
## 옆방 크기: 터널 벽에서 안쪽으로 depth, 폭 width, 높이
const ROOM_SIZE := Vector3(7.0, 3.0, 5.0)
const ROOM_OPENING := 3.4
## 다듬을 때 그대로 두는 양 끝 점 수(8m 간격)
const FIXED_ENDS := 3
## 굽이의 가장 작은 반지름(m)으로 삼는 목표
const MIN_RADIUS := 50.0

static var _cfg: Dictionary = {}

var stations: Array = []  ## 역(시설과 같은 형식의 Dictionary + t, dir, facility)
var line: PathLine  ## 고리. h = 선로 바닥 높이
var index: PathIndex
var rooms: Array = []  ## 옆방 [{id, kind, t, side, xform(방 기준 → 월드, +Z = 터널 쪽), seed}]
var posts: Array = []  ## 터널 좀비 자리 [[종류, 월드 위치], …]
var half_width := 2.8
var height := 4.6
var build_ms := 0.0
## 역을 뺀 터널 구간 [{t0, t1}] (t1은 한 바퀴를 넘을 수 있음)
var runs: Array = []


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(DATA_PATH)
	return _cfg


## 이 월드의 노선. 역이 둘보다 적으면 null. sites = 이을 시설들(비우면 월드의 모든 시설).
static func compute(g: TerrainGen, sites: Array = []) -> MetroMap:
	var list: Array = []
	for f: Dictionary in sites if not sites.is_empty() else g.atlas.facilities():
		if f.has("station"):
			list.append(f["station"])
	if list.size() < 2:
		return null
	var m := MetroMap.new()
	var t0 := Time.get_ticks_usec()
	m._build(g, list)
	m.build_ms = (Time.get_ticks_usec() - t0) / 1000.0
	return m


# ---------------------------------------------------------------- 역 자리

## 시설 f의 역 자리(시설 기준 입구 가운데). 정문 앞 길가에서 진입로·도로·강을 피해 고른다.
static func stand_for(g: TerrainGen, f: Dictionary) -> Vector2:
	var sc: Dictionary = cfg()["station"]
	var half := Vector2(sc["half"][0], sc["half"][1])
	var lhalf: Vector2 = f["lhalf"]
	var best := Vector2(18.0, lhalf.y + 6.6)
	var best_score := INF
	for x: float in [17.0, -17.0, 22.0, -22.0, 28.0, -28.0, 34.0, -34.0]:
		for z: float in [6.6, 9.0, 11.4]:
			var c := Vector2(x, lhalf.y + z)
			var score := absf(x) * 0.02 + z * 0.02
			for i in 7:
				for j in 3:
					var w := FacilityGen.to_world(f, c + Vector2((i / 3.0 - 1.0) * (half.x + 0.6), (j - 1.0) * (half.y + 0.6)))
					for e: Array in g.island.roads.near(w.x, w.y):
						score += maxf(g.roads.half_width + g.roads.shoulder * 0.7 - float(e[1]), 0.0) * 10.0
			# 승강장 위의 땅이 얇아지지 않게
			for i in 9:
				for j in 3:
					var w := FacilityGen.to_world(f, c + Vector2(float(sc["track_x"]) + (i / 4.0 - 1.0) * float(sc["hall_half"]) * 1.4, 8.0 + j * 6.0))
					score += maxf(float(f["pad_h"]) - 2.0 - g.island.coarse(w.x, w.y), 0.0) * 4.0
					if not g.island.rivers.near(w.x, w.y).is_empty():
						score += 6.0
			if score < best_score:
				best_score = score
				best = c
	return best


## 역 하나(시설과 같은 형식). at = 시설 기준 입구 가운데.
static func make_station(g: TerrainGen, f: Dictionary, at: Vector2) -> Dictionary:
	var sc: Dictionary = cfg()["station"]
	var s := {
		"id": "m_%s" % f["kind"], "kind": "metro_station", "facility": f["id"], "name": f["name"], "def": station_def(str(f["def"]["color"]), bool(f["def"].get("safe", false))),
		"center": FacilityGen.to_world(f, at), "yaw": f["yaw"], "pad_h": f["pad_h"], "lhalf": Vector2(26.0, 19.0),
		"seed": hash([g.seed_value, f["kind"], "metro"]), "metro": true,
	}
	s["xform"] = Transform3D(Basis(Vector3.UP, s["yaw"]), Vector3(s["center"].x, s["pad_h"], s["center"].y))
	s["under"] = Underground.summary(s["def"])
	var all: Rect2 = s["under"]["rect"]
	all = all.merge(Rect2(-float(sc["half"][0]), -float(sc["half"][1]), float(sc["half"][0]) * 2.0, float(sc["half"][1]) * 2.0))
	s["reach_rect"] = FacilityGen.bounds(s, all.size * 0.5, all.get_center()).grow(2.0)
	return s


static var _defs: Dictionary = {}
static var _defs_mutex := Mutex.new()


## 화면과 이름판에 쓰는 역 이름("발전소 역").
static func station_name(s: Dictionary) -> String:
	return L.t("%s 역") % L.t(str(s["name"]))


## 역 설계(벽의 색 띠만 시설 색으로 바꾼 것).
## safe = 안전 거점 앞 역: 과학자와 좀비 없이 비어 있다.
static func station_def(stripe: String, safe := false) -> Dictionary:
	_defs_mutex.lock()
	if not _defs.has(stripe):
		var d: Dictionary = (cfg()["station"] as Dictionary).duplicate(true)
		for lv: Dictionary in d["underground"]["levels"]:
			for room: Dictionary in lv["rooms"]:
				room["stripe"] = stripe
		if safe:
			d["guards"] = []
			d["residents"] = []
		_defs[stripe] = d
	var out: Dictionary = _defs[stripe]
	_defs_mutex.unlock()
	return out


# ---------------------------------------------------------------- 노선

func _build(g: TerrainGen, list: Array) -> void:
	var lc: Dictionary = cfg()["line"]
	half_width = float(lc["half_width"])
	height = float(lc["height"])
	stations = _in_order(list)
	var ctrl := _route(g, lc)
	line = PathLine.smooth_from(ctrl, true, 0)
	_locate_stations()
	_profile(g, lc)
	var lines: Array[PathLine] = [line]
	index = PathIndex.new(lines, half_width + ROOM_SIZE.z + 2.0)
	_place_rooms(g, lc)
	_place_posts(g, lc)


## 역들을 가운데에서 본 방위 순서로 놓고, 역마다 나가는 쪽(dir = 선로 X 방향의 부호)을 정한다.
static func _in_order(list: Array) -> Array:
	var mid := Vector2.ZERO
	for s: Dictionary in list:
		mid += (s["center"] as Vector2) / list.size()
	var out := list.duplicate()
	out.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return ((a["center"] as Vector2) - mid).angle() < ((b["center"] as Vector2) - mid).angle())
	for i in out.size():
		var s: Dictionary = out[i]
		var here: Vector2 = s["center"]
		var ahead := ((out[(i + 1) % out.size()]["center"] as Vector2) - here).normalized()
		var behind := ((out[i - 1]["center"] as Vector2) - here).normalized()
		s["dir"] = 1.0 if (ahead - behind).dot(axis_of(s)) >= 0.0 else -1.0
	# 한 역씩 뒤집어 보며 덜 꺾이는 쪽으로 고친다
	var best := _turning(out)
	for pass_i in 3:
		for s: Dictionary in out:
			s["dir"] = -float(s["dir"])
			var now := _turning(out)
			if now < best - 0.001:
				best = now
			else:
				s["dir"] = -float(s["dir"])
	return out


## 역을 나와 다음 역으로 들어갈 때까지 꺾는 정도의 합(되돌아가는 모퉁이일수록 크게 친다).
static func _turning(out: Array) -> float:
	var sum := 0.0
	for i in out.size():
		var a: Dictionary = out[i]
		var b: Dictionary = out[(i + 1) % out.size()]
		var p0 := track_point(a, 94.0 * float(a["dir"]))
		var p1 := track_point(b, -94.0 * float(b["dir"]))
		sum += pow((axis_of(a) * float(a["dir"])).angle_to(p1 - p0), 2.0) + pow((p1 - p0).angle_to(axis_of(b) * float(b["dir"])), 2.0)
	return sum


## 역 기준 +X의 월드 방향.
static func axis_of(s: Dictionary) -> Vector2:
	return Vector2(cos(s["yaw"]), -sin(s["yaw"]))


## 역 선로 위의 점(월드 XZ). u = 승강장 가운데에서 역의 +X로 간 거리.
static func track_point(s: Dictionary, u: float) -> Vector2:
	var sc: Dictionary = cfg()["station"]
	return FacilityGen.to_world(s, Vector2(float(sc["track_x"]) + u, float(sc["track_z"])))


static func track_h(s: Dictionary) -> float:
	return float(s["pad_h"]) + float(cfg()["station"]["track_y"])


## 역을 차례로 도는 꺾은선(모퉁이는 이미 둥글다).
func _route(g: TerrainGen, lc: Dictionary) -> PackedVector2Array:
	var isl := g.island
	var hall := float(cfg()["station"]["hall_half"])
	var lead := float(lc["lead"])
	var a := AStarGrid2D.new()
	a.region = Rect2i(0, 0, isl.n, isl.n)
	a.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ALWAYS
	a.update()
	# 칸마다 둘레까지 본 가장 낮은 땅(강바닥 포함)에서 터널 천장까지의 여유를 뺀 높이 = 선로 바닥의 위쪽 한계
	var roof := PackedFloat32Array()
	roof.resize(isl.n * isl.n)
	for j in isl.n:
		for i in isl.n:
			var low := INF
			for q: Vector2i in [Vector2i.ZERO, Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1)]:
				low = minf(low, isl.land[clampi(j + q.y, 0, isl.n - 1) * isl.n + clampi(i + q.x, 0, isl.n - 1)])
			roof[j * isl.n + i] = low - height - float(lc["cover"])
	var always := PackedInt32Array()  # 늘 막힌 칸: 시설 지하실
	for f: Dictionary in g.atlas.facilities():
		if not (f["under"] as Dictionary).is_empty():
			var r: Rect2 = f["under"]["rect"]
			_cells_in(isl, FacilityGen.bounds(f, r.size * 0.5, r.get_center()).grow(BASEMENT_GAP), always)
	var out := PackedVector2Array()
	var used := PackedInt32Array()
	for i in stations.size():
		var s: Dictionary = stations[i]
		var e: Dictionary = stations[(i + 1) % stations.size()]
		var d0: Vector2 = axis_of(s) * float(s["dir"])
		var d1: Vector2 = axis_of(e) * float(e["dir"])
		var p0 := track_point(s, (hall + lead) * float(s["dir"]))
		var p1 := track_point(e, -(hall + lead) * float(e["dir"]))
		# 다음 역 쪽을 볼 때까지 둥글게 돈 다음부터 길을 찾는다
		var head := _swing(p0, d0, p1, float(lc["corner"]))
		var tail := _swing(p1, -d1, head[head.size() - 1], float(lc["corner"]))
		var legs := _search(isl, a, roof, always, used, head[head.size() - 1], tail[tail.size() - 1], track_h(s), track_h(e), float(lc["max_grade"]), i)
		tail.reverse()
		var way := PackedVector2Array([track_point(s, hall * float(s["dir"]))]) + head + legs.slice(1, legs.size() - 1) + tail
		way.append(track_point(e, -hall * float(e["dir"])))
		var bent := _soften(_round_corners(way, float(lc["corner"])))
		out.append_array(bent)
		for k in range(0, bent.size() - 1):
			var n := ceili(bent[k].distance_to(bent[k + 1]) / 12.0)
			for q in n:
				var p := bent[k].lerp(bent[k + 1], float(q) / n)
				_cells_in(isl, Rect2(p, Vector2.ZERO).grow(TUNNEL_GAP), used)
	return out


## p에서 dir로 나와 반지름 r로 돌면서 to 쪽을 보게 될 때까지의 점들(p 포함).
static func _swing(p: Vector2, dir: Vector2, to: Vector2, r: float) -> PackedVector2Array:
	var out := PackedVector2Array([p])
	for k in 15:
		var turn := dir.angle_to(to - p)
		if absf(turn) < 0.3:
			break
		dir = dir.rotated(signf(turn) * 0.24)
		p += dir * r * 0.24
		out.append(p)
	return out


## 두 점 사이의 곧은 구간들(첫 점과 끝 점 포함).
func _search(isl: IslandMap, a: AStarGrid2D, roof: PackedFloat32Array, always: PackedInt32Array, used: PackedInt32Array, p0: Vector2, p1: Vector2, h0: float, h1: float, grade: float, leg: int) -> PackedVector2Array:
	var c0 := _cell(isl, p0)
	var c1 := _cell(isl, p1)
	for slack: float in [0.8, 1.0, 1.4, 99.0]:  # 길이 없으면 더 가파르게도 본다(마지막은 낮은 땅도 지나되 비싸게)
		a.fill_solid_region(a.region, false)
		a.fill_weight_scale_region(a.region, 1.0)
		for j in isl.n:
			for i in isl.n:
				var p := isl.origin + Vector2(i, j) * isl.cell
				var need := maxf(h0 - p.distance_to(p0) * grade * slack, h1 - p.distance_to(p1) * grade * slack)
				if roof[j * isl.n + i] < need:
					a.set_point_solid(Vector2i(i, j))
		for k in always:
			a.set_point_solid(Vector2i(k % isl.n, k / isl.n))
		for k in used:
			a.set_point_solid(Vector2i(k % isl.n, k / isl.n))
		for k in stations.size():
			var cells := PackedInt32Array()
			var near := k == leg or k == (leg + 1) % stations.size()
			_cells_in(isl, Rect2(track_point(stations[k], 0.0), Vector2.ZERO).grow(STATION_GAP * (0.8 if near else 1.6)), cells)
			for q in cells:
				a.set_point_solid(Vector2i(q % isl.n, q / isl.n))
		for c: Vector2i in [c0, c1]:
			for dz in range(-1, 2):
				for dx in range(-1, 2):
					a.set_point_solid(c + Vector2i(dx, dz), false)
		var ids := a.get_id_path(c0, c1)
		if ids.size() >= 2:
			return _pull(isl, a, ids, p0, p1)
	push_warning("MetroMap: 역 사이 길을 못 찾음 %s -> %s" % [p0, p1])
	return PackedVector2Array([p0, p1])


## 격자 길을 곧은 구간으로 줄인다(막힌 칸을 지나지 않는 한 멀리 있는 점과 바로 잇는다).
func _pull(isl: IslandMap, a: AStarGrid2D, ids: Array[Vector2i], p0: Vector2, p1: Vector2) -> PackedVector2Array:
	var pts := PackedVector2Array()
	for c in ids:
		pts.append(isl.origin + Vector2(c) * isl.cell)
	pts[0] = p0
	pts[pts.size() - 1] = p1
	var out := PackedVector2Array([p0])
	var i := 0
	while i < pts.size() - 1:
		var j := pts.size() - 1
		while j > i + 1 and not _is_open(isl, a, pts[i], pts[j]):
			j -= 1
		out.append(pts[j])
		i = j
	return out


func _is_open(isl: IslandMap, a: AStarGrid2D, p: Vector2, q: Vector2) -> bool:
	var n := ceili(p.distance_to(q) / (isl.cell * 0.5))
	for k in range(1, n):
		if a.is_point_solid(_cell(isl, p.lerp(q, float(k) / n))):
			return false
	return true


static func _cell(isl: IslandMap, p: Vector2) -> Vector2i:
	return Vector2i(((p - isl.origin) / isl.cell).round()).clamp(Vector2i.ONE, Vector2i(isl.n - 2, isl.n - 2))


static func _cells_in(isl: IslandMap, r: Rect2, out: PackedInt32Array) -> void:
	var lo := _cell(isl, r.position)
	var hi := _cell(isl, r.end)
	for j in range(lo.y, hi.y + 1):
		for i in range(lo.x, hi.x + 1):
			out.append(j * isl.n + i)


## 꺾인 점마다 앞뒤로 corner(m, 이웃 점까지의 절반 이하)만큼을 곡선으로 바꾼다. 첫 점과 끝 점은 그대로.
static func _round_corners(way: PackedVector2Array, corner: float) -> PackedVector2Array:
	var pts := PackedVector2Array()  # 겹친 점은 하나로
	for p in way:
		if pts.is_empty() or pts[pts.size() - 1].distance_to(p) > 1.0:
			pts.append(p)
	var out := PackedVector2Array([pts[0]])
	for i in range(1, pts.size() - 1):
		var p := pts[i]
		var last := i == pts.size() - 2
		var ra := minf(corner, pts[i - 1].distance_to(p) * (0.9 if i == 1 else 0.5))
		var rb := minf(corner, pts[i + 1].distance_to(p) * (0.9 if last else 0.5))
		var a := p.move_toward(pts[i - 1], ra)
		var b := p.move_toward(pts[i + 1], rb)
		for k in 13:
			var u := k / 12.0
			out.append(a.lerp(p, u).lerp(p.lerp(b, u), u))
	out.append(pts[pts.size() - 1])
	return out


## 좁게 꺾이는 곳을 편다: 8m 간격으로 다시 나눠 이웃 점의 가운데로 조금씩 옮긴다. 역에서 곧게 나오는 양 끝은 그대로.
static func _soften(way: PackedVector2Array) -> PackedVector2Array:
	var pts := PackedVector2Array([way[0]])
	var left := 8.0
	for i in way.size() - 1:
		var a := way[i]
		while a.distance_to(way[i + 1]) >= left:
			a = a.move_toward(way[i + 1], left)
			pts.append(a)
			left = 8.0
		left -= a.distance_to(way[i + 1])
	pts.append(way[way.size() - 1])
	var n := pts.size()
	for pass_i in 160:
		var tight := PackedByteArray()  # 너무 좁게 도는 점과 그 이웃만 편다
		tight.resize(n)
		var any := false
		for i in range(2, n - 2):
			if absf((pts[i] - pts[i - 2]).angle_to(pts[i + 2] - pts[i])) > 16.0 / MIN_RADIUS:
				any = true
				for k in range(maxi(i - 3, 0), mini(i + 4, n)):
					tight[k] = 1
		if not any:
			break
		var src := pts.duplicate()
		for i in range(FIXED_ENDS, n - FIXED_ENDS):
			if tight[i] == 1:
				pts[i] = src[i] * 0.5 + (src[i - 1] + src[i + 1]) * 0.25
	return pts


## 역마다 승강장 가운데의 길이 좌표 t를 적고, 역 사이 터널 구간을 정한다.
func _locate_stations() -> void:
	for s: Dictionary in stations:
		s["t"] = _t_of(track_point(s, 0.0))
	var hall := float(cfg()["station"]["hall_half"])
	runs = []
	for i in stations.size():
		var t0 := float(stations[i]["t"]) + hall
		var t1 := float(stations[(i + 1) % stations.size()]["t"]) - hall
		runs.append({"t0": t0, "t1": t1 if t1 > t0 else t1 + line.length()})


func _t_of(p: Vector2) -> float:
	var best := INF
	var best_t := 0.0
	for i in line.pts.size() - 1:
		var q := Geometry2D.get_closest_point_to_segment(p, line.pts[i], line.pts[i + 1])
		var d := q.distance_squared_to(p)
		if d < best:
			best = d
			best_t = (i + q.distance_to(line.pts[i]) / maxf(line.pts[i].distance_to(line.pts[i + 1]), 0.001)) * PathLine.STEP
	return best_t


# ---------------------------------------------------------------- 높이

func _profile(g: TerrainGen, lc: Dictionary) -> void:
	var n := line.pts.size() - 1  # 고리: 끝 점 = 첫 점
	var grade := float(lc["max_grade"]) * PathLine.STEP
	var top := PackedFloat32Array()  # 넘으면 안 되는 높이
	top.resize(n)
	for i in n:
		var low := INF
		for side: float in [-1.0, 0.0, 1.0]:
			var p := line.pts[i] + line.tan[i].orthogonal() * side * (half_width + 1.0)
			low = minf(low, g.natural_height(p.x, p.y))
			for e: Array in g.island.roads.near(p.x, p.y):
				if e[1] < 14.0:
					low = minf(low, g.road_height(p.x, p.y))
		top[i] = low - height - float(lc["cover"])
	var hold := ceili((float(cfg()["station"]["hall_half"]) + 10.0) / PathLine.STEP)
	var goal := PackedFloat32Array()
	goal.resize(n)
	var pinned := PackedByteArray()
	pinned.resize(n)
	for k in stations.size():
		var s: Dictionary = stations[k]
		var e: Dictionary = stations[(k + 1) % stations.size()]
		var t0 := float(s["t"])
		var span := fposmod(float(e["t"]) - t0, line.length())
		var i0 := roundi(t0 / PathLine.STEP)
		var count := roundi(span / PathLine.STEP)
		for q in count + 1:
			var u := clampf(float(q - hold) / maxf(count - hold * 2, 1.0), 0.0, 1.0)
			goal[(i0 + q) % n] = lerpf(track_h(s), track_h(e), u)
			if q <= hold or q >= count - hold:
				pinned[(i0 + q) % n] = 1
	var h := goal.duplicate()
	for i in n:
		if pinned[i] == 0:
			h[i] = minf(h[i], top[i] - 0.4)
	# 기울기를 넘는 곳은 이웃을 낮춘다(고리라 두 바퀴씩). 역은 움직이지 않는다.
	for pass_i in 2:
		for i in n * 2:
			var a := i % n
			if pinned[a] == 0:
				h[a] = minf(h[a], h[(a + n - 1) % n] + grade)
		for i in range(n * 2 - 1, -1, -1):
			var a := i % n
			if pinned[a] == 0:
				h[a] = minf(h[a], h[(a + 1) % n] + grade)
	# 역에서 너무 가파르게 내려가야 하는 곳은 얕아지더라도 기울기를 지킨다
	for pass_i in 2:
		for i in n * 2:
			var a := i % n
			if pinned[a] == 0:
				h[a] = maxf(h[a], h[(a + n - 1) % n] - grade)
		for i in range(n * 2 - 1, -1, -1):
			var a := i % n
			if pinned[a] == 0:
				h[a] = maxf(h[a], h[(a + 1) % n] - grade)
	# 꺾이는 곳을 부드럽게(평균은 기울기를 키우지 않는다)
	for pass_i in 2:
		var src := h.duplicate()
		for i in n:
			if pinned[i] == 1:
				continue
			var r := 0
			while r < 5 and pinned[(i + r + 1) % n] == 0 and pinned[(i - r - 1 + n) % n] == 0:
				r += 1
			var sum := 0.0
			for k in range(-r, r + 1):
				sum += src[(i + k + n) % n]
			h[i] = sum / (r * 2 + 1)
	h.append(h[0])
	line.h = h
	top.append(top[0])
	line.ground = top


# ---------------------------------------------------------------- 옆방과 좀비 자리

func _place_rooms(g: TerrainGen, lc: Dictionary) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, "metro_rooms"])
	var kinds: Dictionary = cfg()["rooms"]
	var weights := {}
	for k: String in kinds:
		if not k.begins_with("_"):
			weights[k] = kinds[k]["weight"]
	for r: Dictionary in runs:
		var t := float(r["t0"]) + rng.randf_range(60.0, 110.0)
		while t < float(r["t1"]) - 60.0:
			var i := int(line.wrap_t(t) / PathLine.STEP)
			var mid := (i + 0.5) * PathLine.STEP
			# 곧은 곳에만 낸다(벽과 방이 어긋나지 않게)
			if absf(line.tangent(mid - 8.0).angle_to(line.tangent(mid + 8.0))) < 0.06:
				var side := 1.0 if rng.randf() < 0.5 else -1.0
				var dir := (line.pts[i + 1] - line.pts[i]).normalized()
				var out := dir.orthogonal() * side  # 터널에서 방 쪽
				var at := (line.pts[i] + line.pts[i + 1]) * 0.5 + out * (half_width + ROOM_SIZE.z * 0.5)
				var z := Vector3(-out.x, 0, -out.y)
				var kind := TerrainGen.pick_weighted(rng, weights)
				rooms.append({"id": "m_r%d" % rooms.size(), "kind": kind, "seg": i, "t": mid, "side": side, "seed": rng.randi(),
					"xform": Transform3D(Basis(Vector3.UP.cross(z), Vector3.UP, z), Vector3(at.x, line.height_at(mid), at.y))})
				t += rng.randf_range(float(lc["room_gap"][0]), float(lc["room_gap"][1]))
			else:
				t += 12.0


func _place_posts(g: TerrainGen, lc: Dictionary) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, "metro_posts"])
	for r: Dictionary in runs:
		var t := float(r["t0"]) + rng.randf_range(24.0, 40.0)
		while t < float(r["t1"]) - 20.0:
			var p := line.point(t) + line.tangent(t).orthogonal() * rng.randf_range(-1.4, 1.4)
			posts.append([TerrainGen.pick_weighted(rng, lc["posts"]), Vector3(p.x, line.height_at(t), p.y)])
			t += rng.randf_range(float(lc["post_gap"][0]), float(lc["post_gap"][1]))
	for room: Dictionary in rooms:
		for e: Array in cfg()["rooms"][room["kind"]]["posts"]:
			posts.append([e[0], (room["xform"] as Transform3D) * Vector3(e[1], 0.0, e[2])])


# ---------------------------------------------------------------- 묻기

## 길이 좌표 t가 역이 아닌 터널 안인지(입구에서 margin보다 안쪽).
func in_run(t: float, margin := 0.0) -> bool:
	for r: Dictionary in runs:
		var u := float(r["t0"]) + fposmod(t - float(r["t0"]), line.length())
		if u >= float(r["t0"]) + margin and u <= float(r["t1"]) - margin:
			return true
	return false


## 점 i와 i+1 사이 구간에서 터널인 부분들 [[t0, t1, 앞이 역 입구인지, 뒤가 역 입구인지], …](역 안은 뺀다).
func open_parts(i: int) -> Array:
	var out: Array = []
	var a := i * PathLine.STEP
	var b := a + PathLine.STEP
	for r: Dictionary in runs:
		for lap: float in [0.0, line.length()]:  # 구간 끝이 한 바퀴를 넘는 경우
			var t0 := maxf(a, float(r["t0"]) - lap)
			var t1 := minf(b, float(r["t1"]) - lap)
			if t1 - t0 > 0.01:
				out.append([t0, t1, absf(t0 - float(r["t0"]) + lap) < 0.001, absf(t1 - float(r["t1"]) + lap) < 0.001])
	return out

## 월드 점이 터널이나 옆방 안이면 지하 공간(Underground.at 형식), 아니면 {}.
func space_at(p: Vector3, grow := 0.5) -> Dictionary:
	var near := index.near(p.x, p.z)
	if near.is_empty():
		return {}
	var t: float = near[0][2]
	var h := line.height_at(t)
	if p.y < h - 3.0 or p.y > h + height + 0.6:
		return {}
	if near[0][1] > half_width + grow and room_at(p, grow).is_empty():
		return {}
	return {"top": h + 20.0, "low": h, "temp_c": float(cfg()["line"]["temp_c"]), "facility": {}, "metro": true, "t": t}


## 이 눈 자리에서 선로가 보일 수 있는지(터널·옆방·승강장 안). 땅 위와 표 사는 곳에서는 터널을 그리지 않는다.
static func sees_tracks(g: TerrainGen, eye: Vector3) -> bool:
	var space := Underground.at(g, eye, 1.0)
	if space.is_empty():
		return false
	var f: Dictionary = space["facility"]
	return f.is_empty() or (f.has("metro") and eye.y < float(f["pad_h"]) - 7.4)


func room_at(p: Vector3, grow := 0.0) -> Dictionary:
	for r: Dictionary in rooms:
		var xf: Transform3D = r["xform"]
		if xf.origin.distance_squared_to(p) > 64.0:
			continue
		var q := xf.affine_inverse() * p
		if absf(q.x) <= ROOM_SIZE.x * 0.5 + grow and absf(q.z) <= ROOM_SIZE.z * 0.5 + grow:
			return r
	return {}


## 선로 위의 자세(t에서의 위치와 앞 방향, 선로 바닥 높이). half = 앞뒤 바퀴 사이의 절반.
func pose(t: float, half := 2.4) -> Transform3D:
	var a := line.point(t - half)
	var b := line.point(t + half)
	var pa := Vector3(a.x, line.height_at(t - half), a.y)
	var pb := Vector3(b.x, line.height_at(t + half), b.y)
	return Transform3D(Basis.looking_at(pb - pa), (pa + pb) * 0.5)


## a에서 b까지 고리를 따라 간 가장 짧은 거리(부호 = 방향).
func along(a: float, b: float) -> float:
	var l := line.length()
	return fposmod(b - a + l * 0.5, l) - l * 0.5


## t에서 가장 가까운 역.
func nearest_station(t: float) -> Dictionary:
	var best := {}
	var best_d := INF
	for s: Dictionary in stations:
		var d := absf(along(t, float(s["t"])))
		if d < best_d:
			best_d = d
			best = s
	return best


## 진행 방향(way 1 또는 -1)의 다음 역.
func next_station(t: float, way: float) -> Dictionary:
	var best := {}
	var best_d := INF
	for s: Dictionary in stations:
		var d := fposmod((float(s["t"]) - t) * way - 6.0, line.length())
		if d < best_d:
			best_d = d
			best = s
	return best


func station(id: String) -> Dictionary:
	for s: Dictionary in stations:
		if s["id"] == id:
			return s
	return {}
