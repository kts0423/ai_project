## 동굴의 굴 모양(순수 계산, 작업 스레드에서 호출). 입구는 바위 언덕, 안은 굴과 방이 이어진 땅속이다. 동굴마다 시드로 새로 짠다.
## 좌표는 볼거리 기준(+Z = 입구가 열린 쪽), 높이 0 = 입구 앞 땅. 규칙은 data/places.json 종류마다 "cave".
## 굴끼리는 위에서 봐도 겹치지 않는다(지하 판정·길찾기가 단순해진다). 땅 밖으로 나오거나 강·바다·지하철에 닿는 모양은 버리고 다시 짠다.
## - layout = {segs 굴, rooms 방, ores, boxes, posts(좀비), glows(빛), spikes(돌고드름), low 가장 낮은 바닥, rect 차지하는 네모}
## - 모양은 "빈 곳까지의 거리" 함수(void_at) 하나로 정하고 CaveMesh가 그 겉면을 메시로 만든다.
class_name CaveGen
extends RefCounted

## 입구: 바위 언덕 [가운데, 반지름], 땅에 뚫는 구멍 [x0, z0, x1, z1], 비탈길의 꺾이는 점들
const MOUND_AT := Vector3(0.0, -0.2, -3.4)
const MOUND_R := Vector3(6.4, 5.2, 8.4)
## 언덕 앞을 자른 절벽의 자리(z). 굴 입구 위에 바위가 두껍게 남는다.
const MOUND_FRONT := 2.4
const HOLE := Rect2(-2.9, -7.6, 5.8, 8.3)
const RAMP: Array[Vector3] = [Vector3(0, 0, 11.0), Vector3(0, 0, 1.0), Vector3(0, -3.9, -7.6)]
const RAMP_W := 2.15
const RAMP_H := 3.0
## 천장 위에 남아야 하는 흙의 두께(m)와 굴 사이 바위의 두께(m)
const COVER := 1.7
const APART := 2.6
const MAX_SLOPE := 0.46
const LAYOUT_TRIES := 10
## 벽이 울퉁불퉁한 정도(m). 바닥은 걷기 좋게 조금만.
const ROUGH := 0.5
const ROUGH_FLOOR := 0.1

static var _noise: FastNoiseLite
static var _noise_lock := Mutex.new()


static func noise() -> FastNoiseLite:
	_noise_lock.lock()
	if _noise == null:
		var n := FastNoiseLite.new()
		n.seed = 4711
		n.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
		n.frequency = 0.16
		n.fractal_octaves = 2
		_noise = n
	_noise_lock.unlock()
	return _noise


static func is_cave(f: Dictionary) -> bool:
	return f.has("cave")


## 이 자리(spot)에 들어가는 동굴 모양. 못 찾으면 {}.
static func compute(g: TerrainGen, spot: Dictionary, cc: Dictionary) -> Dictionary:
	# 언덕 뒤가 입구보다 낮으면 바위가 떠 보인다
	for x: float in [-5.0, 0.0, 5.0]:
		var back := FacilityGen.to_world(spot, Vector2(x, -13.0))
		if g.natural_height(back.x, back.y) < float(spot["pad_h"]) - 0.4:
			return {}
	var c: Vector2 = spot["center"]
	for k in LAYOUT_TRIES:
		var rng := RandomNumberGenerator.new()
		rng.seed = hash([g.seed_value, roundi(c.x * 10.0), roundi(c.y * 10.0), k, "cave"])
		var out := _dig(cc, rng)
		if not out.is_empty() and _fits(g, spot, out):
			_fill(cc, out, rng)
			return out
	return {}


# ---------------------------------------------------------------- 굴 짜기

## 굴 하나 = {a, b(바닥 가운데), w 반너비, h 높이, ra, rb(양 끝에서 바닥이 평평한 길이)}. 방 하나 = {at 바닥 가운데, r, h, from 입구에서 걸어온 거리, links [방향]}.
static func _dig(cc: Dictionary, rng: RandomNumberGenerator) -> Dictionary:
	var out := {"segs": [], "rooms": []}
	out["segs"].append(_seg(RAMP[0], RAMP[1], RAMP_W, RAMP_H, 0.0, 0.0))
	out["segs"].append(_seg(RAMP[1], RAMP[2], RAMP_W, RAMP_H, 0.0, 0.0))
	var heading := PI + rng.randf_range(-0.35, 0.35)  # 0 = +Z
	var first := _add_room(cc, out, RAMP[2], 0.6, 12.0, heading, rng, float(cc["first"]))
	if first < 0:
		return {}
	var at := first
	for i in rng.randi_range(int(cc["main"][0]), int(cc["main"][1])) - 1:
		var next := -1
		for k in 8:
			var turn := rng.randf_range(0.25, 1.05) * (1.0 if rng.randf() < 0.5 else -1.0)
			next = _branch(cc, out, at, heading + turn, rng)
			if next >= 0:
				heading += turn
				break
		if next < 0:
			return {}
		at = next
	var last := at
	var sides := rng.randi_range(int(cc["side"][0]), int(cc["side"][1]))
	for i in sides:
		var done := false
		for k in 14:
			var from := rng.randi_range(0, (out["rooms"] as Array).size() - 1)
			if from == last and (out["rooms"] as Array).size() > 2:
				continue
			if _branch(cc, out, from, rng.randf() * TAU, rng) >= 0:
				done = true
				break
		if not done:
			return {}
	return out


static func _seg(a: Vector3, b: Vector3, w: float, h: float, ra: float, rb: float) -> Dictionary:
	return {"a": a, "b": b, "w": w, "h": h, "ra": ra, "rb": rb, "len": Vector2(b.x - a.x, b.z - a.z).length()}


static func _branch(cc: Dictionary, out: Dictionary, from: int, heading: float, rng: RandomNumberGenerator) -> int:
	var room: Dictionary = out["rooms"][from]
	var id := _add_room(cc, out, room["at"], room["r"], room["from"], heading, rng, rng.randf_range(float(cc["drop"][0]), float(cc["drop"][1])))
	if id >= 0:
		(room["links"] as Array).append(heading)
	return id


## from에서 heading 쪽으로 굴을 내고 그 끝에 방을 만든다. 다른 굴에 닿으면 -1.
static func _add_room(cc: Dictionary, out: Dictionary, from: Vector3, from_r: float, walked: float, heading: float, rng: RandomNumberGenerator, drop: float) -> int:
	var r := rng.randf_range(float(cc["radius"][0]), float(cc["radius"][1]))
	var w := rng.randf_range(float(cc["width"][0]), float(cc["width"][1]))
	var gap := rng.randf_range(float(cc["step"][0]), float(cc["step"][1]))
	var length := maxf(from_r + r + gap, from_r + r + drop / MAX_SLOPE)
	var dir := Vector3(sin(heading), 0, cos(heading))
	var at := from + dir * length - Vector3.UP * drop
	var seg := _seg(from, at, w, rng.randf_range(float(cc["tall"][0]), float(cc["tall"][1])), from_r, r)
	# 새 굴의 시작 방(또는 비탈길 끝)은 맞닿아 있으므로 뺀다
	var a := Vector2(from.x, from.z) + Vector2(dir.x, dir.z) * minf(from_r + 1.0, length)
	var b := Vector2(at.x, at.z)
	for s: Dictionary in out["segs"]:
		var c := Vector2(s["a"].x, s["a"].z)
		var d := Vector2(s["b"].x, s["b"].z)
		if (s["b"] as Vector3).is_equal_approx(from):  # 들어온 굴: 새 방만 떨어져 있으면 된다
			if Geometry2D.get_closest_point_to_segment(b, c, d).distance_to(b) < r + s["w"] + APART:
				return -1
			continue
		if (s["a"] as Vector3).is_equal_approx(from):  # 같은 방에서 나간 굴: 방향이 충분히 다를 것
			if absf(Vector2(d - c).angle_to(b - c)) < 0.9 or Geometry2D.get_closest_point_to_segment(b, c, d).distance_to(b) < r + s["w"] + APART:
				return -1
			continue
		var pts := Geometry2D.get_closest_points_between_segments(a, b, c, d)
		if pts[0].distance_to(pts[1]) < w + s["w"] + APART or Geometry2D.get_closest_point_to_segment(b, c, d).distance_to(b) < r + s["w"] + APART:
			return -1
	for o: Dictionary in out["rooms"]:
		var c := Vector2(o["at"].x, o["at"].z)
		if c.distance_to(b) < r + o["r"] + APART:
			return -1
		if not (o["at"] as Vector3).is_equal_approx(from) and Geometry2D.get_closest_point_to_segment(c, a, b).distance_to(c) < w + o["r"] + APART:
			return -1
	if at.z > MOUND_AT.z - 2.0 and absf(at.x) < 14.0 + r:  # 입구 앞마당 밑으로 되돌아오지 않게
		return -1
	out["segs"].append(seg)
	out["rooms"].append({"at": at, "r": r, "h": rng.randf_range(float(cc["high"][0]), float(cc["high"][1])), "from": walked + length, "links": [heading + PI]})
	return (out["rooms"] as Array).size() - 1


## 땅속에 다 들어가는지: 천장 위의 흙, 강·바다·지하철과의 거리.
static func _fits(g: TerrainGen, spot: Dictionary, out: Dictionary) -> bool:
	var pad: float = spot["pad_h"]
	var checks: Array = []  # [점(바닥), 높이, 옆 폭]
	for i in range(2, (out["segs"] as Array).size()):
		var s: Dictionary = out["segs"][i]
		for k in 5:
			var t := k / 4.0
			checks.append([_floor_point(s, t), s["h"], s["w"]])
	for r: Dictionary in out["rooms"]:
		for k in 8:
			var d := Vector3(sin(TAU * k / 8.0), 0, cos(TAU * k / 8.0)) * float(r["r"]) * 0.7
			checks.append([(r["at"] as Vector3) + d, float(r["h"]) * 0.8, r["r"] * 0.3])
		checks.append([r["at"], r["h"], r["r"]])
	var m := g.atlas.metro()
	for e: Array in checks:
		var p: Vector3 = e[0]
		var w := FacilityGen.to_world(spot, Vector2(p.x, p.z))
		var top := g.natural_height(w.x, w.y)
		if Vector2(p.x, p.z).length() < 24.0:  # 입구를 고르며 깎인 땅
			top = minf(top, pad)
			var off := (p - MOUND_AT) / MOUND_R  # 입구 언덕의 바위
			top += maxf(MOUND_AT.y + MOUND_R.y * sqrt(maxf(1.0 - off.x * off.x - off.z * off.z, 0.0)) - 0.5, 0.0)
		var near := g.island.roads.near(w.x, w.y)
		if not near.is_empty():
			top = minf(top, g.road_height(w.x, w.y))
		if top < g.island.sea + 0.6 or top - (pad + p.y + float(e[1])) < COVER:
			return false
		if g.atlas.river_near(Rect2(w, Vector2.ZERO).grow(float(e[2]))):
			return false
		if m != null:
			for q: Array in m.index.near(w.x, w.y):
				if float(q[1]) < float(e[2]) + m.half_width + 9.0 and absf(m.line.height_at(q[2]) - (pad + p.y)) < 11.0:
					return false
	var box := Rect2(-7.0, -12.0, 14.0, 20.0)
	var low := 0.0
	for r: Dictionary in out["rooms"]:
		box = box.merge(Rect2(r["at"].x, r["at"].z, 0, 0).grow(float(r["r"]) + 1.0))
		low = minf(low, r["at"].y)
	out["rect"] = box
	out["low"] = low
	return true


# ---------------------------------------------------------------- 안에 놓는 것

## 방 벽을 따라 자리를 잡아 광맥·상자를 놓고, 좀비·빛·돌고드름을 채운다. 귀한 것("deep")은 입구에서 먼 방부터.
static func _fill(cc: Dictionary, out: Dictionary, rng: RandomNumberGenerator) -> void:
	var slots: Array = []  # [방 번호, 각도]
	var rooms: Array = out["rooms"]
	for i in rooms.size():
		var r: Dictionary = rooms[i]
		var n := int(TAU * (float(r["r"]) - 1.2) / 3.0)
		var start := rng.randf() * TAU
		for k in n:
			var a := start + TAU * k / n
			var open := (r["links"] as Array).any(func(l: float) -> bool: return absf(angle_difference(a, l)) < asin(clampf(3.5 / float(r["r"]), 0.0, 1.0)))
			if not open:
				slots.append([i, a, float(r["from"]) + rng.randf_range(-9.0, 9.0)])
	slots.sort_custom(func(a: Array, b: Array) -> bool: return a[2] > b[2])
	out["ores"] = []
	out["boxes"] = []
	out["posts"] = []
	out["glows"] = []
	out["spikes"] = []
	var used: Array[Vector3] = []
	for e: Array in cc["fill"]:  # [무엇, 종류, [적어도, 많아도], 깊은 곳부터인지]
		for k in rng.randi_range(int(e[2][0]), int(e[2][1])):
			if slots.is_empty():
				break
			var pick := 0 if e[3] else rng.randi_range(0, slots.size() - 1)
			var slot: Array = slots.pop_at(pick)
			var r: Dictionary = rooms[slot[0]]
			var d := Vector3(sin(slot[1]), 0, cos(slot[1]))
			var back: float = {"ore": 1.25, "box": 1.05, "glow": 1.0}[e[0]]
			var p: Vector3 = (r["at"] as Vector3) + d * (float(r["r"]) - back)
			used.append(p)
			match str(e[0]):
				"ore": out["ores"].append([e[1], p, rng.randf_range(0.95, 1.2), rng.randi()])
				"box": out["boxes"].append([e[1], p, slot[1] + PI + rng.randf_range(-0.25, 0.25), rng.randi()])
				"glow": out["glows"].append([e[1], p, rng.randi()])
	var by_depth := rooms.duplicate()
	by_depth.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return a["from"] > b["from"])
	for e: Array in cc["posts"]:  # [좀비, 몇 마리, 깊은 곳부터인지]
		for k in int(e[1]):
			var r: Dictionary = by_depth[k % by_depth.size()] if e[2] else rooms[rng.randi_range(0, rooms.size() - 1)]
			var p := Vector3.ZERO
			for t in 12:
				p = (r["at"] as Vector3) + Vector3(sin(rng.randf() * TAU), 0, cos(rng.randf() * TAU)) * float(r["r"]) * 0.42
				if not (out["posts"] as Array).any(func(o: Array) -> bool: return (o[1] as Vector3).distance_to(p) < 1.4):
					break
			out["posts"].append([e[0], p])
	for r: Dictionary in rooms:
		for k in int(float(r["r"]) * float(cc["spikes"])):
			var a := rng.randf() * TAU
			var far := sqrt(rng.randf()) * 0.86
			var p := (r["at"] as Vector3) + Vector3(sin(a), 0, cos(a)) * float(r["r"]) * far
			var up := rng.randf() < 0.35
			if up:  # 솟은 돌은 벽 쪽에만, 길과 놓인 것을 피해
				if far < 0.62 or (r["links"] as Array).any(func(l: float) -> bool: return absf(angle_difference(a, l)) < 0.75) or used.any(func(u: Vector3) -> bool: return u.distance_to(p) < 1.7):
					continue
			var tall := rng.randf_range(0.5, 1.5) if up else rng.randf_range(0.5, minf(1.7, float(r["h"]) - 2.9))
			out["spikes"].append([p, up, tall, rng.randf_range(0.14, 0.3) * (1.0 + tall * 0.4), rng.randi()])


# ---------------------------------------------------------------- 묻기

## 굴 s의 t(0~1) 자리 바닥. 양 끝 방 안에서는 평평하고 그 사이만 기운다.
static func _floor_point(s: Dictionary, t: float) -> Vector3:
	var a: Vector3 = s["a"]
	var b: Vector3 = s["b"]
	return Vector3(lerpf(a.x, b.x, t), _floor_at(s, t), lerpf(a.z, b.z, t))


static func _floor_at(s: Dictionary, t: float) -> float:
	var l: float = s["len"]
	var slope: float = l - s["ra"] - s["rb"]
	return lerpf(s["a"].y, s["b"].y, clampf((t * l - s["ra"]) / maxf(slope, 0.01), 0.0, 1.0))


## 빈 곳까지의 거리(m, 음수 = 굴 안). p = 볼거리 기준.
static func void_at(c: Dictionary, p: Vector3) -> float:
	var n := noise()
	var best := 9.0
	for s: Dictionary in c["segs"]:
		best = minf(best, seg_void(s, p, n))
	for r: Dictionary in c["rooms"]:
		best = minf(best, room_void(r, p, n))
	return best


static func seg_void(s: Dictionary, p: Vector3, n: FastNoiseLite) -> float:
	var a: Vector3 = s["a"]
	var b: Vector3 = s["b"]
	var dx := b.x - a.x
	var dz := b.z - a.z
	var l: float = s["len"]
	var along := ((p.x - a.x) * dx + (p.z - a.z) * dz) / l
	var t := clampf(along / l, 0.0, 1.0)
	var ox := p.x - a.x - dx * t
	var oz := p.z - a.z - dz * t
	var side := sqrt(ox * ox + oz * oz)
	var w: float = s["w"]
	if side > w + 1.6:
		return side - w
	var fl := _floor_at(s, t)
	var up := p.y - fl
	var h: float = s["h"]
	var half := h * 0.7
	var qx := side / w
	var qy := (up - h * 0.3) / half
	# 시작점 뒤로는 파지 않는다: 이어지는 비탈 바닥에 턱이 생긴다
	return maxf(_rough((sqrt(qx * qx + qy * qy) - 1.0) * minf(w, half), up, p, n), -along)


static func room_void(r: Dictionary, p: Vector3, n: FastNoiseLite) -> float:
	var at: Vector3 = r["at"]
	var ox := p.x - at.x
	var oz := p.z - at.z
	var rr: float = r["r"]
	var side := sqrt(ox * ox + oz * oz)
	if side > rr + 1.6:
		return side - rr
	var up := p.y - at.y
	var h: float = r["h"]
	var qx := side / rr
	var qy := maxf(up, 0.0) / h
	return _rough((sqrt(qx * qx + qy * qy) - 1.0) * minf(rr, h), up, p, n)


## 벽과 천장은 울퉁불퉁하게, 바닥은 평평하게 자른다.
static func _rough(d: float, up: float, p: Vector3, n: FastNoiseLite) -> float:
	if d > 1.6 or d < -1.6 and up > 1.6:
		return d
	var k := n.get_noise_3d(p.x, p.y, p.z)
	return maxf(d + k * ROUGH * clampf(up / 1.2, 0.25, 1.0), k * ROUGH_FLOOR - up)


## 볼거리 기준 점이 굴이나 방 안인지(옆으로 grow만큼 넓게).
static func inside(c: Dictionary, p: Vector3, grow := 0.5) -> bool:
	if not (c["rect"] as Rect2).grow(grow).has_point(Vector2(p.x, p.z)):
		return false
	for r: Dictionary in c["rooms"]:
		var at: Vector3 = r["at"]
		if p.y > at.y - 3.0 and p.y < at.y + float(r["h"]) + 0.8 and Vector2(p.x - at.x, p.z - at.z).length() < float(r["r"]) + grow:
			return true
	for s: Dictionary in c["segs"]:
		var a: Vector3 = s["a"]
		var d := Vector2(s["b"].x - a.x, s["b"].z - a.z)
		var q := Vector2(p.x - a.x, p.z - a.z)
		var t := clampf(q.dot(d) / d.length_squared(), 0.0, 1.0)
		if q.distance_to(d * t) < float(s["w"]) + grow:
			var fl := _floor_at(s, t)
			if p.y > fl - 3.0 and p.y < fl + float(s["h"]) + 0.8:
				return true
	return false


## 월드 점이 동굴 안이면 지하 공간(Underground.at 형식), 아니면 {}.
static func space_at(g: TerrainGen, p: Vector3, grow := 0.5) -> Dictionary:
	for f: Dictionary in g.atlas.caves():
		var y := p.y - float(f["pad_h"])
		if y > -Underground.BELOW or y < float(f["cave"]["low"]) - 3.0:
			continue
		var q := FacilityGen.to_local(f, Vector2(p.x, p.z))
		if inside(f["cave"], Vector3(q.x, y, q.y), grow):
			return {"top": f["pad_h"], "low": float(f["pad_h"]) + float(f["cave"]["low"]), "temp_c": float(f["def"]["cave"]["temp_c"]), "facility": f, "cave": true}
	return {}


## 이 눈 자리에서 굴 안이 보일 수 있는지: 땅속이거나 입구 가까이.
static func is_seen(f: Dictionary, eye: Vector3) -> bool:
	var q := FacilityGen.to_local(f, Vector2(eye.x, eye.z))
	var y := eye.y - float(f["pad_h"])
	if y < 0.5:
		return (f["cave"]["rect"] as Rect2).grow(6.0).has_point(q) and y > float(f["cave"]["low"]) - 6.0
	return y < 12.0 and q.distance_to(Vector2(0, 2)) < 45.0 and q.y > -12.0
