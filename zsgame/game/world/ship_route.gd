## 화물선이 다니는 길(순수 계산, 작업 스레드에서 호출): 섬 둘레의 깊은 물만 이어서 먼바다 → 멈출 곳들 → 먼바다로 가는 매끈한 길을 찾고,
## 떠난 뒤 흐른 시간으로 배의 자리를 정한다. 그래서 저장은 길의 점들과 시간 하나면 된다.
class_name ShipRoute
extends RefCounted

const CELL := 40.0
const STEP := 10.0  # 길 점의 간격(m)
const SMOOTH := 9  # 앞뒤로 이만큼의 점을 고르게 편다
const DEEP := 6.5  # 배가 다닐 물의 깊이(m)
const OUT := 20  # 지도 밖 먼바다도 이만큼의 칸까지 다닌다
const RAYS := 720
const LEAN := 0.5  # 고리가 들고 나는 가장 큰 기울기(tan)
const CHORD := 24.0  # 뱃머리 방향을 재는 앞뒤 거리(m)

var points := PackedVector2Array()
## 멈추는 곳까지의 거리(m)
var stops: Array[float] = []
var speed := 6.0
var accel := 0.25
var stop_sec := 150.0


func _init(p_cfg: Dictionary) -> void:
	speed = float(p_cfg["speed"])
	accel = float(p_cfg["accel"])
	stop_sec = float(p_cfg["stop_sec"])


## 길을 찾는다. here = 플레이어(첫 멈춤을 그 앞바다로), avoid = 비켜 갈 곳 [[자리, 반지름], …].
## 섬 가운데에서 본 방향마다 "밖에서 다가올 때 처음 얕아지는 곳"을 재어 섬을 감싸는 매끈한 고리를 만들고, 그 한 토막을 따라간다.
## 막힌 만에 들어가지 않고 어느 섬에서나 완만하게 돈다.
static func compute(isl: IslandMap, cfg: Dictionary, here: Vector2, avoid: Array, seed_v: int) -> ShipRoute:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_v
	var ring := _ring(isl, float(cfg["keep_off"]), avoid)
	var inside := Rect2(isl.origin, Vector2.ONE * isl.n * isl.cell).grow(-float(cfg["inside"]))
	var spot := func(a: float) -> Vector2: return _on_ring(isl.center, ring, a)
	var home := (here - isl.center).angle()
	var first := home
	for k in RAYS:  # 사람이 배를 몰고 갈 수 있는 곳 가운데 플레이어 쪽에 가장 가까운 방향
		first = home + (k / 2 + 1) * (1.0 if k % 2 == 0 else -1.0) * TAU / RAYS
		if inside.has_point(spot.call(first)):
			break
	var way := 1.0 if rng.randf() < 0.5 else -1.0
	var angles: Array[float] = [first]
	var gap: Array = cfg["stop_gap"]
	for k in int(cfg["stops"]) - 1:
		var best := INF
		var low := INF
		for tries in 10:  # 뭍에 가까운 곳을 고른다
			var a := _walk_ring(isl.center, ring, angles[-1], way, rng.randf_range(float(gap[0]), float(gap[1])))
			var p: Vector2 = spot.call(a)
			var cost := isl.from_shore(p) + (0.0 if inside.has_point(p) else 5000.0)
			if cost < low:
				low = cost
				best = a
		angles.append(best)
	var r := ShipRoute.new(cfg)
	var far := float(cfg["sail_in"])
	var lead := PackedVector2Array()
	for part: Array in [[angles[0], -way], [angles[-1], way]]:  # 먼바다에서 비스듬히 다가오고 비스듬히 멀어진다
		var leg := PackedVector2Array()
		var a: float = part[0]
		for d in range(int(STEP), int(far) + 1, int(STEP)):
			a = _walk_ring(isl.center, ring, a, part[1], STEP)
			var p: Vector2 = spot.call(a)
			leg.append(p + (p - isl.center).normalized() * float(d * d) / (far * 1.2))
		if part[1] == -way:
			leg.reverse()
			lead = leg
		else:
			var raw := lead.duplicate()
			var on := angles[0]
			while (angles[-1] - on) * way > 0.0:
				raw.append(spot.call(on))
				on = _walk_ring(isl.center, ring, on, way, STEP)
			raw.append_array(leg)
			r.points = _smooth(raw)
	var marks: Array[Vector2] = []
	for a in angles:
		marks.append(spot.call(a))
	r._find_stops(marks)
	return r


## 방향마다 섬 가운데에서 고리까지의 거리(m).
static func _ring(isl: IslandMap, keep: float, avoid: Array) -> PackedFloat32Array:
	var n := int(isl.n * isl.cell / CELL) + OUT * 2
	var off := _clearance(isl, n, avoid)
	var ring := PackedFloat32Array()
	ring.resize(RAYS)
	for k in RAYS:
		var dir := Vector2.from_angle(TAU * k / RAYS)
		var r := n * CELL * 0.72
		while r > 100.0:
			var c := Vector2i(((isl.center + dir * r - isl.origin) / CELL + Vector2(OUT, OUT)).floor())
			if c.x >= 0 and c.y >= 0 and c.x < n and c.y < n and off[c.y * n + c.x] < keep:
				break
			r -= CELL * 0.5
		ring[k] = r + CELL * 0.5
	# 앞뒤로 완만하게만 들고 나게 한다(늘 바깥쪽으로 고치므로 얕은 곳에 다가가지 않는다)
	for lap in 2:
		for k in RAYS:
			ring[k] = maxf(ring[k], ring[k - 1] * (1.0 - LEAN * TAU / RAYS))
		for k in range(RAYS - 1, -1, -1):
			ring[k] = maxf(ring[k], ring[(k + 1) % RAYS] * (1.0 - LEAN * TAU / RAYS))
	return ring


static func _on_ring(center: Vector2, ring: PackedFloat32Array, a: float) -> Vector2:
	var f := fposmod(a, TAU) / TAU * RAYS
	var i := int(f)
	return center + Vector2.from_angle(a) * lerpf(ring[i % RAYS], ring[(i + 1) % RAYS], f - i)


## a에서 way쪽으로 고리를 따라 d(m)쯤 간 방향.
static func _walk_ring(center: Vector2, ring: PackedFloat32Array, a: float, way: float, d: float) -> float:
	var p := _on_ring(center, ring, a)
	while d > 0.0:
		a += way * minf(d, STEP) / maxf(p.distance_to(center), 200.0)
		var q := _on_ring(center, ring, a)
		d -= maxf(q.distance_to(p), 1.0)
		p = q
	return a


static func _at(isl: IslandMap, c: Vector2i) -> Vector2:
	return isl.origin + (Vector2(c) + Vector2(0.5, 0.5) - Vector2(OUT, OUT)) * CELL


## 칸마다 얕은 물·비켜 갈 곳까지의 대략 거리(m). 두 번 훑는 거리 변환이라 빠르다.
static func _clearance(isl: IslandMap, n: int, avoid: Array) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(n * n)
	for j in n:
		for i in n:
			var p := _at(isl, Vector2i(i, j))
			out[j * n + i] = 0.0 if isl.coarse(p.x, p.y) > isl.sea - DEEP else 9999.0
	for e: Array in avoid:
		for j in n:
			for i in n:
				out[j * n + i] = minf(out[j * n + i], maxf(_at(isl, Vector2i(i, j)).distance_to(e[0]) - float(e[1]), 0.0))
	var slant := CELL * 1.4142
	for way: int in [1, -1]:
		for jj in n:
			var j := jj if way > 0 else n - 1 - jj
			for ii in n:
				var i := ii if way > 0 else n - 1 - ii
				var d := out[j * n + i]
				if i - way >= 0 and i - way < n:
					d = minf(d, out[j * n + i - way] + CELL)
				var q := j - way
				if q >= 0 and q < n:
					d = minf(d, out[q * n + i] + CELL)
					if i > 0:
						d = minf(d, out[q * n + i - 1] + slant)
					if i < n - 1:
						d = minf(d, out[q * n + i + 1] + slant)
				out[j * n + i] = d
	return out


static func _smooth(raw: PackedVector2Array) -> PackedVector2Array:
	var curve := Curve2D.new()
	curve.bake_interval = STEP * 0.5
	for p in raw:
		curve.add_point(p)
	var even := PackedVector2Array()
	var length := curve.get_baked_length()
	var n := maxi(int(length / STEP), 2)
	for k in n + 1:
		even.append(curve.sample_baked(length * k / n))
	for pass_i in 2:
		var next := PackedVector2Array()
		for k in even.size():
			var w := mini(SMOOTH, mini(k, even.size() - 1 - k))
			var sum := Vector2.ZERO
			for q in range(k - w, k + w + 1):
				sum += even[q]
			next.append(sum / (w * 2 + 1))
		even = next
	return even


func _find_stops(marks: Array[Vector2]) -> void:
	stops.clear()
	var from := 0
	for m in marks:
		var best := from
		for k in range(from, points.size()):
			if points[k].distance_to(m) < points[best].distance_to(m):
				best = k
		stops.append(_length_to(best))
		from = best + 1


func _length_to(k: int) -> float:
	var sum := 0.0
	for i in range(1, k + 1):
		sum += points[i].distance_to(points[i - 1])
	return sum


## 10m를 가는 동안 가장 크게 도는 각(도).
func sharpest() -> float:
	var out := 0.0
	var before := pose(0.0, 0.0).basis.z
	for s in range(10, int(length()), 10):
		var now := pose(s, 0.0).basis.z
		out = maxf(out, rad_to_deg(before.angle_to(now)))
		before = now
	return out


func length() -> float:
	return _length_to(points.size() - 1)


## 멈춤과 멈춤 사이의 거리들(마지막은 먼바다까지).
func _legs() -> Array[float]:
	var out: Array[float] = []
	var before := 0.0
	for s in stops + [length()]:
		out.append(maxf(float(s) - before, 1.0))
		before = float(s)
	return out


## 거리 d를 서서히 빨라졌다 느려지며 가는 시간.
func leg_sec(d: float) -> float:
	var ramp := speed * speed / accel
	return d / speed + speed / accel if d > ramp else 2.0 * sqrt(d / accel)


func total_sec() -> float:
	var sum := stop_sec * stops.size()
	for d in _legs():
		sum += leg_sec(d)
	return sum


## 떠난 지 t초 뒤 {s 간 거리, v 속도, stop 멈춰 선 곳(-1 = 가는 중), left 닻을 올리기까지, legs 마친 구간 수}
func when(t: float) -> Dictionary:
	var legs := _legs()
	var gone := 0.0
	for i in legs.size():
		var d := legs[i]
		var sec := leg_sec(d)
		if t < sec:
			return {"s": gone + _eased(d, t), "v": _eased(d, t + 0.05) / 0.05 - _eased(d, t) / 0.05, "stop": -1, "left": 0.0, "legs": i}
		t -= sec
		gone += d
		if i < stops.size():
			if t < stop_sec:
				return {"s": gone, "v": 0.0, "stop": i, "left": stop_sec - t, "legs": i + 1}
			t -= stop_sec
	return {"s": gone, "v": 0.0, "stop": -1, "left": 0.0, "legs": legs.size()}


func _eased(d: float, t: float) -> float:
	var sec := leg_sec(d)
	t = clampf(t, 0.0, sec)
	var top := minf(speed, sqrt(d * accel))
	var ramp := top / accel
	if t < ramp:
		return 0.5 * accel * t * t
	if t > sec - ramp:
		return d - 0.5 * accel * (sec - t) * (sec - t)
	return 0.5 * accel * ramp * ramp + top * (t - ramp)


func point(s: float) -> Vector2:
	if s <= 0.0:
		return points[0] + (points[0] - points[1]).normalized() * -s
	for i in range(1, points.size()):
		var d := points[i].distance_to(points[i - 1])
		if s <= d:
			return points[i - 1].lerp(points[i], s / maxf(d, 0.001))
		s -= d
	return points[-1] + (points[-1] - points[-2]).normalized() * s


## 간 거리 s에서 배의 변환(sea = 수면 높이).
func pose(s: float, sea: float) -> Transform3D:
	var p := point(s)
	var dir := point(s + CHORD) - point(s - CHORD)
	return Transform3D(Basis(Vector3.UP, atan2(dir.x, dir.y)), Vector3(p.x, sea, p.y))


func save() -> Dictionary:
	var pts: Array = []
	for p in points:
		pts.append([snappedf(p.x, 0.1), snappedf(p.y, 0.1)])
	return {"points": pts, "stops": stops.duplicate()}


static func restore(cfg: Dictionary, d: Dictionary) -> ShipRoute:
	var r := ShipRoute.new(cfg)
	for p: Variant in d.get("points", []):
		if p is Array and (p as Array).size() == 2:
			r.points.append(Vector2(p[0], p[1]))
	for v: Variant in d.get("stops", []):
		r.stops.append(float(v))
	return r if r.points.size() > 2 and not r.stops.is_empty() else null
