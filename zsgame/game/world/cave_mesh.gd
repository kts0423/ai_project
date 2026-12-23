## 동굴의 겉면 메시(순수 계산, 작업 스레드에서 호출): CaveGen의 거리 함수를 격자로 재서 겉면을 잇는다(surface nets: 칸마다 점 하나).
## 입구 바위 언덕과 굴 안이 한 메시로 이어진다. 결과는 청크마다 제 몫만 나눠 건물 데이터로 넘긴다.
class_name CaveMesh
extends RefCounted

const CELL := 0.75
const MATERIAL := "cave"
## 바위 바닥이 고른 땅보다 이만큼 낮아 땅 밑에 숨는다(m)
const SINK := 0.06
## 이보다 안쪽(-z)의 면은 땅속 몫: 멀리서는 그리지 않는다
const DEEP_Z := -8.5
const KEEP := 6

static var _done: Dictionary = {}  # [시드, id] -> build 결과
static var _lock := Mutex.new()


## 동굴 하나의 메시 {verts, normals, faces(충돌·길찾기, 돌고드름 뺌)}(볼거리 기준). 최근 몇 개를 기억한다.
static func shared(f: Dictionary) -> Dictionary:
	var key := "%s|%d|%s" % [f["id"], int(f["seed"]), f["center"]]
	_lock.lock()
	if not _done.has(key):
		if _done.size() >= KEEP:
			_done.erase(_done.keys()[0])
		_done[key] = build(f["cave"])
	var out: Dictionary = _done[key]
	_lock.unlock()
	return out


static func build(c: Dictionary) -> Dictionary:
	var n := CaveGen.noise()
	var rect: Rect2 = (c["rect"] as Rect2).grow(1.5)
	var lo := Vector3(rect.position.x, float(c["low"]) - 1.5, rect.position.y)
	var nx := ceili(rect.size.x / CELL) + 1
	var nz := ceili(rect.size.y / CELL) + 1
	var ny := ceili((6.5 - lo.y) / CELL) + 1
	var field := PackedFloat32Array()  # 빈 곳까지의 거리
	field.resize(nx * ny * nz)
	field.fill(9.0)
	# 줄(y, z)마다 살펴볼 x 범위
	var from := PackedInt32Array()
	var to := PackedInt32Array()
	from.resize(ny * nz)
	to.resize(ny * nz)
	from.fill(nx)
	to.fill(-1)
	for s: Dictionary in c["segs"]:
		var a: Vector3 = s["a"]
		var b: Vector3 = s["b"]
		var g := float(s["w"]) + 1.6
		var box := AABB(a, Vector3.ZERO).expand(b)
		_mark(field, from, to, lo, nx, ny, nz, AABB(box.position - Vector3(g, 1.6, g), box.size + Vector3(g * 2.0, float(s["h"]) + 3.2, g * 2.0)), s)
	for r: Dictionary in c["rooms"]:
		var g := float(r["r"]) + 1.6
		_mark(field, from, to, lo, nx, ny, nz, AABB((r["at"] as Vector3) - Vector3(g, 1.6, g), Vector3(g * 2.0, float(r["h"]) + 3.2, g * 2.0)), r)
	# 바위: 땅(높이 -SINK 아래)과 입구 언덕에서 빈 곳을 뺀 것. 음수 = 바위 속
	# 살펴보지 않은 곳은 땅 밑이면 바위, 위면 하늘
	var solid := PackedFloat32Array()
	for k in ny:
		var layer := PackedFloat32Array()
		layer.resize(nx * nz)
		layer.fill(clampf(lo.y + k * CELL + SINK, -1.0, 1.0))
		solid.append_array(layer)
	var mound := AABB(CaveGen.MOUND_AT - CaveGen.MOUND_R - Vector3(1.6, 0, 1.6), CaveGen.MOUND_R * 2.0 + Vector3(3.2, 1.6, 3.2))
	for k in ny:
		var y := lo.y + k * CELL
		for j in nz:
			var z := lo.z + j * CELL
			var row := k * nz + j
			var hill := y > -1.6 and z > mound.position.z and z < mound.end.z
			if hill:
				from[row] = mini(from[row], maxi(floori((mound.position.x - lo.x) / CELL), 0))
				to[row] = maxi(to[row], mini(ceili((mound.end.x - lo.x) / CELL), nx - 1))
			for i in range(from[row], to[row] + 1):
				var q := (k * nz + j) * nx + i
				var rock := y + SINK
				if hill:
					var x := lo.x + i * CELL
					var e := Vector3(x, y, z) - CaveGen.MOUND_AT
					var bump := n.get_noise_3d(x * 1.3 + 90.0, y * 1.3, z * 1.3)
					var d := ((e / CaveGen.MOUND_R).length() - 1.0) * CaveGen.MOUND_R.y + bump * 1.1
					d = maxf(d, z + y * 0.22 - CaveGen.MOUND_FRONT + bump * 0.8)
					rock = minf(rock, d)
				solid[q] = maxf(rock, -field[q])
	return _surface(c, solid, from, to, lo, nx, ny, nz)


static func _mark(field: PackedFloat32Array, from: PackedInt32Array, to: PackedInt32Array, lo: Vector3, nx: int, ny: int, nz: int, box: AABB, what: Dictionary) -> void:
	var i0 := maxi(floori((box.position.x - lo.x) / CELL), 0)
	var i1 := mini(ceili((box.end.x - lo.x) / CELL), nx - 1)
	var is_seg := what.has("a")
	var n := CaveGen.noise()
	for k in range(maxi(floori((box.position.y - lo.y) / CELL), 0), mini(ceili((box.end.y - lo.y) / CELL), ny - 1) + 1):
		var y := lo.y + k * CELL
		for j in range(maxi(floori((box.position.z - lo.z) / CELL), 0), mini(ceili((box.end.z - lo.z) / CELL), nz - 1) + 1):
			var z := lo.z + j * CELL
			var row := k * nz + j
			from[row] = mini(from[row], i0)
			to[row] = maxi(to[row], i1)
			var q := row * nx
			for i in range(i0, i1 + 1):
				var p := Vector3(lo.x + i * CELL, y, z)
				var d := CaveGen.seg_void(what, p, n) if is_seg else CaveGen.room_void(what, p, n)
				if d < field[q + i]:
					field[q + i] = d


## 겉면 잇기: 부호가 바뀌는 칸마다 점 하나, 부호가 바뀌는 격자 변마다 네모 하나.
static func _surface(c: Dictionary, field: PackedFloat32Array, from: PackedInt32Array, to: PackedInt32Array, lo: Vector3, nx: int, ny: int, nz: int) -> Dictionary:
	var at := {}  # 칸 -> 점 번호
	var pts := PackedVector3Array()
	var steps := [1, nx * nz, nx]  # x, y, z 방향 이웃
	var sx: int = steps[0]
	var sy: int = steps[1]
	var sz: int = steps[2]
	var corners := [0, sx, sz, sx + sz, sy, sy + sx, sy + sz, sy + sx + sz]
	var spot := [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(1, 0, 1), Vector3(0, 1, 0), Vector3(1, 1, 0), Vector3(0, 1, 1), Vector3(1, 1, 1)]
	var edges := [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]
	var cells := PackedInt32Array()
	for k in ny - 1:
		for j in nz - 1:
			var row := k * nz + j
			for i in range(from[row], mini(to[row], nx - 2) + 1):
				var q := row * nx + i
				var solid := field[q] < 0.0
				var mixed := false
				for m in range(1, 8):
					if (field[q + corners[m]] < 0.0) != solid:
						mixed = true
						break
				if not mixed:
					continue
				var sum := Vector3.ZERO
				var cnt := 0
				for e: Array in edges:
					var a := field[q + corners[e[0]]]
					var b := field[q + corners[e[1]]]
					if (a < 0.0) != (b < 0.0):
						sum += (spot[e[0]] as Vector3).lerp(spot[e[1]], a / (a - b))
						cnt += 1
				at[q] = pts.size()
				pts.append(lo + (Vector3(i, k, j) + sum / cnt) * CELL)
				cells.append(q)
	var smooth := PackedVector3Array()
	smooth.resize(pts.size())
	var quads: Array[PackedInt32Array] = []
	var hole := CaveGen.HOLE.grow(0.5)
	for q in cells:
		var base := field[q] < 0.0
		for axis in 3:
			if (field[q + steps[axis]] < 0.0) == base:
				continue
			var u: int = steps[(axis + 1) % 3]
			var v: int = steps[(axis + 2) % 3]
			if not (at.has(q - u) and at.has(q - v) and at.has(q - u - v)):
				continue
			var ids := PackedInt32Array([at[q], at[q - u], at[q - u - v], at[q - v]])
			var p0 := pts[ids[0]]
			var p1 := pts[ids[1]]
			var p2 := pts[ids[2]]
			var p3 := pts[ids[3]]
			# 고른 땅 밑에 숨는 평평한 면은 뺀다(땅 구멍 자리만 남김)
			if absf(p0.y + SINK) < 0.09 and absf(p1.y + SINK) < 0.09 and absf(p2.y + SINK) < 0.09 and absf(p3.y + SINK) < 0.09:
				var mid := (p0 + p1 + p2 + p3) * 0.25
				if not hole.has_point(Vector2(mid.x, mid.z)):
					continue
			var nrm := (p2 - p0).cross(p1 - p3)
			var out := Vector3.ZERO
			out[axis] = 1.0 if base else -1.0  # 바위에서 빈 곳으로
			if nrm.dot(out) < 0.0:
				nrm = -nrm
				ids = PackedInt32Array([ids[3], ids[2], ids[1], ids[0]])
			for id in ids:
				smooth[id] += nrm
			quads.append(ids)
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	for ids in quads:
		var a := pts[ids[0]]
		var b := pts[ids[1]]
		var d := pts[ids[2]]
		var e := pts[ids[3]]
		# 앞면은 시계 방향: 법선 = (c - a) x (b - a). 짧은 대각선으로 나눈다
		var order := [0, 1, 2, 0, 2, 3] if a.distance_squared_to(d) <= b.distance_squared_to(e) else [1, 2, 3, 1, 3, 0]
		for m: int in order:
			verts.append(pts[ids[m]])
			normals.append(smooth[ids[m]].normalized())
	var solid := verts.size()
	for s: Array in c["spikes"]:
		_spike(c, s, verts, normals)
	return {"verts": verts, "normals": normals, "solid": solid}


## 돌고드름(천장)과 솟은 돌(바닥). 뾰족한 일곱모 뿔.
static func _spike(c: Dictionary, s: Array, verts: PackedVector3Array, normals: PackedVector3Array) -> void:
	var p: Vector3 = s[0]
	var up: bool = s[1]
	var n := CaveGen.noise()
	if not up:
		var y := p.y + 1.6
		if CaveGen.void_at(c, Vector3(p.x, y, p.z)) > -0.3:
			return
		while CaveGen.void_at(c, Vector3(p.x, y, p.z)) < 0.0 and y < p.y + 9.0:
			y += 0.12
		p.y = y + 0.25
	else:
		p.y -= 0.2
	var dir := 1.0 if up else -1.0
	var tall: float = s[2] + 0.3
	var rng := RandomNumberGenerator.new()
	rng.seed = int(s[4])
	var lean := Vector3(rng.randf_range(-0.12, 0.12), 0, rng.randf_range(-0.12, 0.12))
	var rings: Array = []
	for e: Array in [[0.0, 1.35], [0.3, 0.8], [0.65, 0.42], [1.0, 0.04]]:
		var ring: Array = []
		for k in 7:
			var a := TAU * k / 7.0
			var r: float = float(s[3]) * e[1] * (1.0 + n.get_noise_3d(p.x * 9.0 + cos(a) * 6.0, tall * e[0] * 8.0, p.z * 9.0 + sin(a) * 6.0) * 0.6)
			ring.append(p + Vector3(cos(a) * r, dir * tall * e[0], sin(a) * r) + lean * tall * e[0])
		rings.append(ring)
	for i in 3:
		for k in 7:
			var q := (k + 1) % 7
			var a: Vector3 = rings[i][k]
			var b: Vector3 = rings[i][q]
			var d: Vector3 = rings[i + 1][q]
			var e: Vector3 = rings[i + 1][k]
			var axis := p + Vector3.UP * dir * tall * (i + 0.5) / 3.0
			for tri: Array in [[a, b, d], [a, d, e]]:
				var nrm := ((tri[2] - tri[0]) as Vector3).cross(tri[1] - tri[0])
				if nrm.dot((tri[0] + tri[1] + tri[2]) / 3.0 - axis) < 0.0:
					tri = [tri[0], tri[2], tri[1]]
				for v: Vector3 in tri:
					verts.append(v)
					normals.append(((v - axis) * Vector3(1, 0.2, 1)).normalized())


# ---------------------------------------------------------------- 청크에 놓기

## 청크 me의 몫을 out(FacilityGen.chunk_parts 형식)에 더한다. 겉면은 가운데가 든 청크가 맡고, 이웃에는 그 둘레의 길찾기 면만 넘긴다.
static func chunk_parts(g: TerrainGen, f: Dictionary, me: Vector2i, rect: Rect2, to_chunk: Transform3D, out: Dictionary) -> void:
	var c: Dictionary = f["cave"]
	var box: Rect2 = c["rect"]
	if not FacilityGen.bounds(f, box.size * 0.5, box.get_center()).intersects(rect.grow(FacilityGen.NAV_EDGE)):
		return
	var data := shared(f)
	var verts := to_chunk * (data["verts"] as PackedVector3Array)
	var local: PackedVector3Array = data["verts"]
	var normals: PackedVector3Array = data["normals"]
	var turn := to_chunk.basis
	var side := g.chunk_size
	var solid: int = data["solid"]
	var part := [_empty(), _empty()]  # [입구, 땅속]
	var edge := PackedVector3Array()
	var reach := FacilityGen.NAV_EDGE + CELL
	for k in range(0, verts.size(), 3):
		var mx := (verts[k].x + verts[k + 1].x + verts[k + 2].x) / 3.0
		var mz := (verts[k].z + verts[k + 1].z + verts[k + 2].z) / 3.0
		if mx < -reach or mz < -reach or mx > side + reach or mz > side + reach:
			continue
		if mx < 0.0 or mz < 0.0 or mx >= side or mz >= side:
			if k < solid:
				for i in 3:
					edge.append(verts[k + i])
			continue
		var p: Dictionary = part[1 if local[k].z < DEEP_Z and local[k].y < -0.5 else 0]
		for i in 3:
			p["verts"].append(verts[k + i])
			p["normals"].append(turn * normals[k + i])
			p["colors"].append(Color(daylight(local[k + i]), 0, 0))
			if k < solid:
				p["faces"].append(verts[k + i])
	out["nav"].append_array(edge)
	for i in 2:
		var p: Dictionary = part[i]
		var s := FacilityShapes.new()
		s.id = "%s_" % f["id"]
		if i == 1:
			_dress(g, f, me, to_chunk, s)
		if (p["verts"] as PackedVector3Array).is_empty() and s.boxes.is_empty() and s.nodes.is_empty() and s.containers.is_empty():
			continue
		if i == 1:
			s.nodes.append({"kind": "depths", "pos": Vector3.ZERO, "level": 0})
		var b := s.finish("cave_deep" if i == 1 else "cave_mouth", Transform3D.IDENTITY)
		for n: Dictionary in b["nodes"]:
			n["facility"] = f["id"]
			n["key"] = "%s_c%d" % [f["id"], i]
		if not (p["verts"] as PackedVector3Array).is_empty():
			b["mesh"][MATERIAL] = {"verts": p["verts"], "normals": p["normals"], "colors": p["colors"], "color": Color.GRAY, "texture": MATERIAL}
			b["faces"] = p["faces"]
			var walk: PackedVector3Array = b["nav_faces"]
			walk.append_array(p["faces"])
			b["nav_faces"] = walk
		out["buildings"].append(b)


## 이 자리에 닿는 하늘빛(0~1). 밖에서 굴 안을 들여다볼 때 깊은 벽이 하늘빛으로 훤해 보이지 않게 셰이더가 쓴다.
static func daylight(p: Vector3) -> float:
	return maxf(smoothstep(-13.0, -1.0, p.z) * smoothstep(-6.5, -1.5, p.y), smoothstep(-0.4, 1.0, p.y))


static func _empty() -> Dictionary:
	return {"verts": PackedVector3Array(), "normals": PackedVector3Array(), "colors": PackedColorArray(), "faces": PackedVector3Array()}


## 상자·빛·갱목.
static func _dress(g: TerrainGen, f: Dictionary, me: Vector2i, to_chunk: Transform3D, s: FacilityShapes) -> void:
	var c: Dictionary = f["cave"]
	var turn := float(f["yaw"])
	var mine := func(p: Vector3) -> bool: return g.chunk_of_xz(FacilityGen.to_world(f, Vector2(p.x, p.z))) == me
	for i in (c["boxes"] as Array).size():
		var e: Array = c["boxes"][i]
		if mine.call(e[1]):
			s.containers.append({"id": "%s_box%d" % [f["id"], i], "kind": e[0], "pos": to_chunk * (e[1] as Vector3), "yaw": float(e[2]) + turn, "seed": e[3]})
	for e: Array in c["glows"]:
		if mine.call(e[1]):
			s.nodes.append({"kind": "cave_glow", "look": e[0], "pos": to_chunk * (e[1] as Vector3), "yaw": float(int(e[2]) % 628) * 0.01})
	if not bool(f["def"]["cave"].get("timber", false)):
		return
	for i in range(2, (c["segs"] as Array).size()):  # 갱목: 굴을 받치는 기둥 둘과 들보
		var seg: Dictionary = c["segs"][i]
		var l: float = seg["len"]
		var fwd := Vector3(seg["b"].x - seg["a"].x, 0, seg["b"].z - seg["a"].z).normalized()
		var across := Vector3(fwd.z, 0, -fwd.x)
		var look := (to_chunk.basis * Basis(across, Vector3.UP, across.cross(Vector3.UP))).orthonormalized()
		var u := float(seg["ra"]) + 0.8
		while u < l - float(seg["rb"]) - 0.2:
			var p := CaveGen._floor_point(seg, u / l)
			if mine.call(p):
				var half := float(seg["w"]) * 0.8
				for e: float in [-1.0, 1.0]:
					s.box(Vector3(0.22, 2.7, 0.22), to_chunk * (p + across * e * half + Vector3.UP * 1.2), "wood_beam", true, Color.WHITE, look)
				s.box(Vector3(half * 2.0 + 0.7, 0.24, 0.24), to_chunk * (p + Vector3.UP * 2.62), "wood_beam", false, Color.WHITE, look)
			u += 4.6


## 동굴 안 자원(PlaceGen.chunk_objects 형식의 [종류, 청크 기준 자리, 크기, 시드, id]).
static func chunk_ores(g: TerrainGen, f: Dictionary, me: Vector2i, o: Vector3) -> Array:
	var out: Array = []
	for i in (f["cave"]["ores"] as Array).size():
		var e: Array = f["cave"]["ores"][i]
		var p := (f["xform"] as Transform3D) * (e[1] as Vector3)
		if g.chunk_of_xz(Vector2(p.x, p.z)) == me:
			out.append([e[0], p - o - Vector3.UP * 0.12, e[2], e[3], "%s_ore%d" % [f["id"], i]])
	return out
