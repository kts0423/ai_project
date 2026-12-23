## 섬의 강과 도로가 지나갈 길을 정한다(IslandMap이 만들 때 한 번만 부름).
## 격자 위 A*(AStarGrid2D)에 칸마다 지나가기 어려운 정도를 주고, 나온 길을 매끈하게 다듬는다.
class_name IslandPaths
extends RefCounted

## 산길이 일주 도로에서 갈라지는 자리(한 바퀴 = 1, 첫 산길 기준)
const CROSS_AT: Array[float] = [0.0, 0.25, 0.75, 0.12, 0.62, 0.37, 0.87]

static func _grid_for(m: IslandMap) -> AStarGrid2D:
	var a := AStarGrid2D.new()
	a.region = Rect2i(0, 0, m.n, m.n)
	a.cell_size = Vector2.ONE
	a.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ALWAYS
	a.update()
	return a


static func _to_cell(m: IslandMap, p: Vector2) -> Vector2i:
	var c := Vector2i(((p - m.origin) / m.cell).round())
	return c.clamp(Vector2i.ZERO, Vector2i(m.n - 1, m.n - 1))


static func _to_world(m: IslandMap, c: Vector2i) -> Vector2:
	return m.origin + Vector2(c) * m.cell


# ---------------------------------------------------------------- 강

static func make_rivers(m: IslandMap) -> Array[PathLine]:
	var rc: Dictionary = m.cfg["rivers"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([m.seed_value, "rivers"])
	var astar := _grid_for(m)
	var keep := _start_area(m)
	for j in m.n:
		for i in m.n:
			var h := m.grid[j * m.n + i]
			var c := Vector2i(i, j)
			if keep.has_point(_to_world(m, c)):
				astar.set_point_solid(c)  # 시작점과 첫 마을은 강이 비껴간다
			else:
				astar.set_point_weight_scale(c, 1.0 + pow(maxf(h - m.sea, 0.0) / 6.0, 2.0))
	var out: Array[PathLine] = []
	var owner: Dictionary = {}  # 칸 -> [길 번호] (먼저 만든 강에 합쳐지기)
	for src in _river_sources(m, rng, rc):
		var target := _sea_target(m, src, rng, keep)
		var ids := astar.get_id_path(_to_cell(m, src), target)
		if ids.size() < 12:
			continue
		var cells := PackedVector2Array()
		var joined := -1
		for c: Vector2i in ids:
			cells.append(_to_world(m, c))
			if owner.has(c):
				joined = owner[c]
				break
			if m.grid[c.y * m.n + c.x] < m.sea - 1.2:
				break
		if cells.size() < 12:
			continue
		var line := _river_line(m, cells, rc, rng, out[joined] if joined >= 0 else null)
		for c: Vector2i in ids:
			if c == _to_cell(m, cells[cells.size() - 1]):
				break
			owner[c] = out.size()
			astar.set_point_weight_scale(c, 1.0)
		out.append(line)
	return out


## 시작점·첫 마을이 있는 구역(강이 지나가지 않음).
static func _start_area(m: IslandMap) -> Rect2:
	var rc: Dictionary = m.cfg["roads"]
	return Rect2(float(rc["start_x"][0]) - 20.0, float(rc["start_z"]) - 110.0, float(rc["start_x"][1]) - float(rc["start_x"][0]) + 40.0, 420.0)


static func _river_sources(m: IslandMap, rng: RandomNumberGenerator, rc: Dictionary) -> PackedVector2Array:
	var lo := float(rc["source_height"][0])
	var hi := float(rc["source_height"][1])
	var out := PackedVector2Array()
	var cand := PackedVector2Array()
	for j in range(0, m.n, 2):
		for i in range(0, m.n, 2):
			var h := m.grid[j * m.n + i]
			if h >= lo and h <= hi:
				cand.append(_to_world(m, Vector2i(i, j)))
	var gap := float(rc["source_gap"])
	for attempt in 200:
		if out.size() >= int(rc["count"]) or cand.is_empty():
			break
		var p := cand[rng.randi() % cand.size()]
		var ok := true
		for q in out:
			# 샘끼리 떨어지고, 섬 중심에서 본 방향도 달라야 강이 섬 곳곳에 퍼진다
			if p.distance_to(q) < gap or absf(angle_difference((p - m.center).angle(), (q - m.center).angle())) < 0.7:
				ok = false
				break
		if ok:
			out.append(p)
	return out


## 샘에서 섬 바깥쪽으로 나가다 처음 만나는 바다 칸.
static func _sea_target(m: IslandMap, src: Vector2, rng: RandomNumberGenerator, keep: Rect2) -> Vector2i:
	var dir := (src - m.center).normalized().rotated(rng.randf_range(-0.5, 0.5))
	for turn in 12:
		var d := dir.rotated((turn + 1) / 2 * 0.35 * (1.0 if turn % 2 == 0 else -1.0))
		var p := src
		while m.coarse(p.x, p.y) > m.sea - 3.0 and p.distance_to(m.center) < m.radius * 2.0:
			p += d * m.cell
		if not keep.grow(60.0).has_point(p):
			return _to_cell(m, p)
	return _to_cell(m, src + dir * m.radius)


## 격자 길 -> 강: 구불구불하게 흔들고, 수면은 내려가기만 하게, 폭과 깊이는 하류로 갈수록 크게.
static func _river_line(m: IslandMap, cells: PackedVector2Array, rc: Dictionary, rng: RandomNumberGenerator, into: PathLine) -> PathLine:
	var ctrl := PackedVector2Array()
	var phase := rng.randf() * TAU
	for i in range(0, cells.size(), 3):
		var p := cells[i]
		if i > 0 and i < cells.size() - 3:
			var dir := (cells[mini(i + 3, cells.size() - 1)] - cells[i - 3]).normalized()
			p += dir.orthogonal() * sin(phase + i * 0.55) * 11.0
		ctrl.append(p)
	if ctrl[ctrl.size() - 1] != cells[cells.size() - 1]:
		ctrl.append(cells[cells.size() - 1])
	var line := PathLine.smooth_from(ctrl, false)
	var cnt := line.pts.size()
	var end_h := m.sea
	if into != null:
		# 합쳐지는 강의 수면에 맞춘다
		var last := line.pts[cnt - 1]
		var best := INF
		for i in into.pts.size():
			var d := into.pts[i].distance_squared_to(last)
			if d < best:
				best = d
				end_h = into.h[i]
	line.h.resize(cnt)
	line.half_w.resize(cnt)
	line.depth.resize(cnt)
	var low := INF
	for i in cnt:
		low = maxf(minf(low, m.shape(line.pts[i].x, line.pts[i].y) - 0.9), end_h)
		line.h[i] = low
	# 계단처럼 떨어지는 곳을 완만하게(내려가기만 하는 수열의 이동 평균은 여전히 내려가기만 한다)
	for pass_i in 2:
		var src := line.h.duplicate()
		for i in cnt:
			var sum := 0.0
			for k in range(-6, 7):
				sum += src[clampi(i + k, 0, cnt - 1)]
			line.h[i] = sum / 13.0
	line.h[cnt - 1] = end_h
	for i in cnt:
		var f := float(i) / (cnt - 1)
		line.half_w[i] = lerpf(float(rc["half_width"][0]), float(rc["half_width"][1]), f if into == null else f * 0.5)
		line.depth[i] = lerpf(float(rc["depth"][0]), float(rc["depth"][1]), f if into == null else f * 0.6)
	return line


# ---------------------------------------------------------------- 도로

static func make_roads(m: IslandMap) -> Array[PathLine]:
	var rc: Dictionary = m.cfg["roads"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([m.seed_value, "roads"])
	var astar := _grid_for(m)
	var land := PackedFloat32Array()  # 강을 판 뒤 높이
	land.resize(m.n * m.n)
	for j in m.n:
		for i in m.n:
			var h := m.grid[j * m.n + i]
			var p := _to_world(m, Vector2i(i, j))
			land[j * m.n + i] = m.carve_rivers(h, m.rivers.near(p.x, p.y)) if h > m.sea else h
	for j in m.n:
		for i in m.n:
			var c := Vector2i(i, j)
			var h := land[j * m.n + i]
			if h < m.sea + 1.2 and m.grid[j * m.n + i] < m.sea + 1.2:
				astar.set_point_solid(c)
				continue
			var ex := absf(m.grid[j * m.n + mini(i + 1, m.n - 1)] - m.grid[j * m.n + maxi(i - 1, 0)])
			var ez := absf(m.grid[mini(j + 1, m.n - 1) * m.n + i] - m.grid[maxi(j - 1, 0) * m.n + i])
			var slope := (ex + ez) / (2.0 * m.cell)
			var w := 1.0 + pow(slope * 9.0, 2.0)
			if not m.rivers.near(_to_world(m, c).x, _to_world(m, c).y).is_empty():
				w += 5.0  # 강을 따라가지 말고 가로질러 건넌다
			astar.set_point_weight_scale(c, w)
	var out: Array[PathLine] = []
	var ring := _ring_cells(m, astar, rc)
	out.append(PathLine.smooth_from(ring, true))
	var apart := int(rc["keep_apart"])
	_mark(m, astar, out[0], apart)
	# 산길: 일주 도로의 한쪽에서 반대쪽으로
	var ring_pts := out[0].pts
	var cnt := ring_pts.size() - 1
	var base := rng.randf()
	var pass_at := _inner_pass(m, astar)
	for k in int(rc["crossings"]):
		# 0번: 한쪽 해안 → 섬 가운데 → 반대쪽 해안, 그다음: 해안 → 섬 가운데(먼저 놓인 길을 만나면 거기서 끝남)
		var a := _good_junction(m, out[0], int((base + CROSS_AT[k % CROSS_AT.size()]) * cnt) % cnt)
		var ids := astar.get_id_path(_to_cell(m, ring_pts[a]), pass_at)
		if k == 0:
			var b := _good_junction(m, out[0], (a + cnt / 2) % cnt)
			ids.append_array(astar.get_id_path(pass_at, _to_cell(m, ring_pts[b])).slice(1))
		var line := _crossing(m, ids, out)
		if line != null:
			out.append(line)
			_mark(m, astar, line, apart)
	m.land = land
	for i in out.size():
		_road_profile(m, out[i], rc, out.slice(0, i))
	return out


## 섬 가운데에서 지나가기 쉬운 자리(산과 산 사이 골짜기).
static func _inner_pass(m: IslandMap, astar: AStarGrid2D) -> Vector2i:
	var mid := _to_cell(m, m.center)
	var best := mid
	var best_w := INF
	for dz in range(-22, 23, 2):
		for dx in range(-22, 23, 2):
			var w := 0.0
			for k: Vector2i in [Vector2i.ZERO, Vector2i(3, 0), Vector2i(-3, 0), Vector2i(0, 3), Vector2i(0, -3)]:
				w += astar.get_point_weight_scale(mid + Vector2i(dx, dz) + k)
			w += Vector2(dx, dz).length() * 0.12 + m.grid[(mid.y + dz) * m.n + mid.x + dx] * 0.1
			if w < best_w:
				best_w = w
				best = mid + Vector2i(dx, dz)
	return best


## 이미 놓인 길 둘레 apart칸은 비싸게: 새 길이 옆에 나란히 붙지 않는다.
static func _mark(m: IslandMap, astar: AStarGrid2D, line: PathLine, apart: int) -> void:
	var seen: Dictionary = {}
	for i in range(0, line.pts.size(), 3):
		var c := _to_cell(m, line.pts[i])
		for dz in range(-apart, apart + 1):
			for dx in range(-apart, apart + 1):
				var q := c + Vector2i(dx, dz)
				if seen.has(q) or not astar.region.has_point(q) or astar.is_point_solid(q):
					continue
				seen[q] = true
				astar.set_point_weight_scale(q, astar.get_point_weight_scale(q) + 7.0)


## 해안에서 안쪽으로 일정 거리인 점들을 돌아가며 잇는다. 시작점 뒤 구간은 정해진 자리(첫 마을)를 지난다.
static func _ring_cells(m: IslandMap, astar: AStarGrid2D, rc: Dictionary) -> PackedVector2Array:
	var want := float(rc["ring_inland"])
	var z0 := float(rc["start_z"])
	var x0 := float(rc["start_x"][0])
	var x1 := float(rc["start_x"][1])
	var stops := PackedVector2Array()
	var count := int(rc["ring_points"])
	for k in range(1, count):  # 남쪽(시작점)을 뺀 나머지 방향, 남쪽 → 동쪽 → 북쪽 → 서쪽
		var ang := PI * 0.5 - TAU * k / count
		var dir := Vector2(cos(ang), sin(ang))
		var best := Vector2.ZERO
		var best_score := INF
		var d := m.radius * 1.7
		while d > m.radius * 0.35:
			var p := m.center + dir * d
			d -= m.cell
			if _to_cell(m, p) != Vector2i(((p - m.origin) / m.cell).round()):
				continue
			if astar.is_point_solid(_to_cell(m, p)) or not m.rivers.near(p.x, p.y).is_empty():
				continue
			var score := absf(m.inland(p.x, p.y) - want) + m.coarse(p.x, p.y) * 2.0
			if score < best_score:
				best_score = score
				best = p
		if best_score < INF:
			stops.append(best)
	var pts := PackedVector2Array()
	var x := x0
	while x <= x1 + 0.1:  # 시작 구간은 곧게(약간만 굽음)
		pts.append(Vector2(x, z0 + sin((x - x0) / (x1 - x0) * PI) * 6.0 - 3.0))
		x += 45.0
	var fixed := pts.size()
	var from := pts[pts.size() - 1]
	stops.append(pts[0])
	for s in stops:
		var ids := astar.get_id_path(_to_cell(m, from), _to_cell(m, s))
		for i in range(3, ids.size() - (3 if s == pts[0] else 0), 3):
			pts.append(_to_world(m, ids[i]))
		from = pts[pts.size() - 1] if s != pts[0] else s
	return _relax(_cut_spurs(pts, fixed), fixed)


## 갔던 길로 되돌아 나오는 곁가지를 잘라 낸다(앞쪽 fixed개 점은 그대로).
static func _cut_spurs(pts: PackedVector2Array, fixed: int) -> PackedVector2Array:
	var out := pts.slice(0, fixed)
	var i := fixed
	while i < pts.size():
		out.append(pts[i])
		var skip := i
		for j in range(i + 3, mini(i + 26, pts.size())):
			if pts[j].distance_to(pts[i]) < 60.0:
				skip = j
		i = skip + 1
	return out


## 고리 길의 뾰족한 모퉁이를 편다(앞쪽 fixed개 점은 그대로).
static func _relax(pts: PackedVector2Array, fixed: int) -> PackedVector2Array:
	var cnt := pts.size()
	for pass_i in 4:
		var src := pts.duplicate()
		for i in range(fixed, cnt):
			pts[i] = src[i] * 0.5 + (src[i - 1] + src[(i + 1) % cnt]) * 0.25
	return pts


## 갈림길 자리: 시작 구간·강가를 피해 옆으로 옮긴다.
static func _good_junction(m: IslandMap, ring: PathLine, i: int) -> int:
	var cnt := ring.pts.size() - 1
	var keep := _start_area(m).grow(40.0)
	for k in range(0, cnt, 4):
		var j := (i + k) % cnt
		if not keep.has_point(ring.pts[j]) and m.rivers.near(ring.pts[j].x, ring.pts[j].y).is_empty():
			return j
	return i


## 산길 하나: 양 끝은 기존 길의 가운데 선에 정확히 붙는다. 중간에 다른 길을 만나면 거기서 끝난다.
static func _crossing(m: IslandMap, ids: Array[Vector2i], existing: Array[PathLine]) -> PathLine:
	if ids.size() < 14:
		return null
	var pts := PackedVector2Array()
	pts.append(_nearest_on(existing, _to_world(m, ids[0])))
	var i := 3
	while i < ids.size() - 1:
		var p := _to_world(m, ids[i])
		var q := _nearest_on(existing, p)
		if i > 8 and p.distance_to(q) < 40.0:
			break
		if i > 3 or p.distance_to(q) > 30.0:
			pts.append(p)
		i += 3
	pts.append(_nearest_on(existing, _to_world(m, ids[mini(i, ids.size() - 1)])))
	if pts.size() < 6:
		return null
	pts = _cut_spurs(pts, 1)
	for pass_i in 2:
		var src := pts.duplicate()
		for k in range(2, pts.size() - 2):
			pts[k] = src[k] * 0.5 + (src[k - 1] + src[k + 1]) * 0.25
	return PathLine.smooth_from(pts, false)


static func _nearest_on(lines: Array[PathLine], p: Vector2) -> Vector2:
	var best := INF
	var out := p
	for l in lines:
		for q in l.pts:
			var d := q.distance_squared_to(p)
			if d < best:
				best = d
				out = q
	return out


## 도로 높이: 땅을 따라가되 매끈하게, 최대 기울기 안에서. 강을 건너는 구간은 다리로 띄운다. before = 먼저 정한 길들(갈림길 높이를 맞춤).
static func _road_profile(m: IslandMap, line: PathLine, rc: Dictionary, before: Array[PathLine]) -> void:
	var cnt := line.pts.size()
	line.h.resize(cnt)
	var marks := PackedByteArray()  # 1 = 물 위(다리)
	marks.resize(cnt)
	var need := PackedFloat32Array()  # 다리: 이 높이 이상
	need.resize(cnt)
	need.fill(-INF)
	for i in cnt:
		var p := line.pts[i]
		var near := m.rivers.near(p.x, p.y)
		line.h[i] = maxf(m.carve_rivers(m.shape(p.x, p.y), near), m.sea + 1.8)
		for e: Array in near:
			var rl: PathLine = m.rivers.lines[e[0]]
			var ri := int(e[2] / PathLine.STEP)
			if e[1] < rl.half_w[ri] + 6.0:
				marks[i] = 1
				need[i] = maxf(need[i], rl.h[ri] + float(rc["bridge_clearance"]))
	var wrap := cnt - 1
	for pass_i in 3:
		var src := line.h.duplicate()
		for i in cnt:
			var sum := 0.0
			for k in range(-9, 10):
				sum += src[posmod(i + k, wrap) if line.closed else clampi(i + k, 0, cnt - 1)]
			line.h[i] = sum / 19.0
	for i in cnt:
		line.h[i] = maxf(line.h[i], need[i])
	var g := float(rc["max_grade"]) * PathLine.STEP
	if not line.closed:
		for e: int in [0, cnt - 1]:
			var pin := _height_on(before, line.pts[e])
			for i in cnt:
				var far := absi(i - e)
				# 갈림길 바로 앞 12m는 큰길 높이 그대로, 그 뒤로는 최대 기울기 안에서만 벌어진다
				var room := maxf(far - 3, 0.0) * g
				line.h[i] = clampf(line.h[i], pin - room, pin + room)
	var lo := line.h.duplicate()
	var hi := line.h.duplicate()
	for lap in (2 if line.closed else 1):
		for i in range(1, cnt):
			lo[i] = minf(lo[i], lo[i - 1] + g)
			hi[i] = maxf(hi[i], hi[i - 1] - g)
		for i in range(cnt - 2, -1, -1):
			lo[i] = minf(lo[i], lo[i + 1] + g)
			hi[i] = maxf(hi[i], hi[i + 1] - g)
		if line.closed:
			lo[0] = minf(lo[0], lo[cnt - 1])
			lo[cnt - 1] = lo[0]
			hi[0] = maxf(hi[0], hi[cnt - 1])
			hi[cnt - 1] = hi[0]
	for i in cnt:
		line.h[i] = (lo[i] + hi[i]) * 0.5
	# 다리 높이는 지키되 앞뒤 오르막도 최대 기울기 안에서
	for i in cnt:
		if need[i] > line.h[i]:
			for k in range(-80, 81):
				var q := posmod(i + k, wrap) if line.closed else i + k
				if q >= 0 and q < cnt:
					line.h[q] = maxf(line.h[q], need[i] - absi(k) * g)
	if line.closed:
		line.h[cnt - 1] = line.h[0]
	line.ground.resize(cnt)
	for i in cnt:
		var near_bridge := 4
		for k in range(-3, 4):
			var q := posmod(i + k, wrap) if line.closed else clampi(i + k, 0, cnt - 1)
			if marks[q] == 1:
				near_bridge = mini(near_bridge, absi(k))
		line.ground[i] = TerrainGen.smooth01(near_bridge / 4.0)


static func _height_on(lines: Array[PathLine], p: Vector2) -> float:
	var best := INF
	var out := 0.0
	for l in lines:
		for i in l.pts.size():
			var d := l.pts[i].distance_squared_to(p)
			if d < best:
				best = d
				out = l.h[i]
	return out
