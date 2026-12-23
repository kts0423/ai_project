## 시설 마당: 담장·정문·바닥판·모래주머니·깃대(순수 계산). pick(x, z)는 그 자리를 맡을 FacilityShapes를 돌려준다(이 청크 밖이면 null).
class_name FacilityYard
extends RefCounted

const PANEL := 4.0
const FENCE_H := 2.5
const FENCE_T := 0.18
const SLAB := 4.0


## 콘크리트 판 담장, 기둥, 위로 기운 철조망. 정문과 무너진 곳은 비우고 부서진 조각을 둔다.
static func fence(f: Dictionary, pick: Callable) -> void:
	var fc: Dictionary = f["def"].get("fence", {})
	if fc.is_empty():
		return
	var h: Vector2 = (f["lhalf"] as Vector2) - Vector2.ONE * float(fc["inset"])
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([f["seed"], "fence"])
	var metal: bool = fc.get("style", "") == "metal"  # 공장 울타리(골함석)
	# 변: [이름, 가운데, 벽을 따라가는 방향, 바깥 방향, 반길이]
	var sides: Array = [
		["front", Vector3(0, 0, h.y), Vector3.RIGHT, Vector3.BACK, h.x], ["back", Vector3(0, 0, -h.y), Vector3.RIGHT, Vector3.FORWARD, h.x],
		["left", Vector3(-h.x, 0, 0), Vector3.BACK, Vector3.LEFT, h.y], ["right", Vector3(h.x, 0, 0), Vector3.BACK, Vector3.RIGHT, h.y],
	]
	for e: Array in sides:
		var gaps: Array = []
		if e[0] == "front":
			gaps.append([0.0, float(fc["gate_half"]), true])
		for b: Array in fc["breaches"]:
			if b[0] == e[0]:
				gaps.append([float(b[1]), float(b[2]), false])
		var along: Vector3 = e[2]
		var out: Vector3 = e[3]
		var basis := Basis(along, Vector3.UP, along.cross(Vector3.UP))
		# 빈 곳 사이의 구간마다 판을 고르게 나눈다
		gaps.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
		var u := -float(e[4])
		var spans: Array = []
		for gp: Array in gaps:
			spans.append([u, gp[0] - gp[1]])
			u = gp[0] + gp[1]
		spans.append([u, float(e[4])])
		for sp: Array in spans:
			var n := maxi(1, int(round((sp[1] - sp[0]) / PANEL)))
			var w: float = (sp[1] - sp[0]) / n
			for i in n + 1:
				var pu: float = sp[0] + w * i
				var pp: Vector3 = e[1] + along * pu
				var s: FacilityShapes = pick.call(pp.x, pp.z)
				if s != null:
					_post(s, pp, basis, out)
				if i == n:
					break
				var c: Vector3 = pp + along * w * 0.5
				var tone := rng.randf_range(0.0, 0.18)
				s = pick.call(c.x, c.z)
				if s != null:
					if metal:
						_metal_panel(s, c, basis, w, tone)
					else:
						_panel(s, c, basis, out, w, tone)
		for gp: Array in gaps:
			var c: Vector3 = e[1] + along * float(gp[0])
			if gp[2]:
				_gate(f, pick, c, float(gp[1]))
			else:
				_breach(pick, c, basis, out, float(gp[1]), rng)


static func _post(s: FacilityShapes, at: Vector3, basis: Basis, out: Vector3) -> void:
	s.box(Vector3(0.28, FENCE_H + 0.45, 0.28), at + Vector3.UP * (FENCE_H * 0.5 - 0.1), FacilityShapes.CONCRETE)
	var lean := (Vector3.UP + out * 0.8).normalized()
	s.deco(Vector3(0.05, 0.05, 0.75), at + Vector3.UP * (FENCE_H + 0.1) + lean * 0.36, FacilityShapes.DARK, Basis.looking_at(lean, basis.x))


static func _panel(s: FacilityShapes, at: Vector3, basis: Basis, out: Vector3, w: float, tone: float) -> void:
	s.box(Vector3(w - 0.26, FENCE_H + 0.3, FENCE_T), at + Vector3.UP * (FENCE_H * 0.5 - 0.15), FacilityShapes.CONCRETE, true, Color.WHITE, basis)
	var c := Color(0.5, 0.49, 0.45).darkened(tone)
	s.deco(Vector3(w - 0.26, 0.14, FENCE_T + 0.08), at + Vector3.UP * (FENCE_H + 0.03), c, basis)
	s.deco(Vector3(w - 0.26, 0.3, FENCE_T + 0.1), at + Vector3.UP * 0.1, c.darkened(0.2), basis)
	var lean := (Vector3.UP + out * 0.8).normalized()
	for k in 3:
		s.deco(Vector3(w, 0.022, 0.022), at + Vector3.UP * (FENCE_H + 0.1) + lean * (0.22 + k * 0.24), Color(0.38, 0.36, 0.33), basis)


## 공장 울타리: 골이 진 철판과 위아래 가로대.
static func _metal_panel(s: FacilityShapes, at: Vector3, basis: Basis, w: float, tone: float) -> void:
	s.box(Vector3(w - 0.26, FENCE_H - 0.2, 0.08), at + Vector3.UP * (FENCE_H * 0.5), FacilityShapes.METAL, true, Color.WHITE, basis)
	var c := PlantShapes.BLUE.darkened(tone)
	var n := int(w / 0.5)
	for i in n:
		s.deco(Vector3(0.14, FENCE_H - 0.25, 0.14), at + basis.x * ((i + 0.5) / n - 0.5) * (w - 0.3) + Vector3.UP * (FENCE_H * 0.5), c, basis)
	for y: float in [0.35, FENCE_H - 0.1]:
		s.deco(Vector3(w, 0.1, 0.18), at + Vector3.UP * y, FacilityShapes.FRAMECOL, basis)


## 무너진 곳: 기울어 쓰러진 판과 낮은 조각(넘어 다닐 수 있는 높이).
static func _breach(pick: Callable, at: Vector3, basis: Basis, out: Vector3, half: float, rng: RandomNumberGenerator) -> void:
	var lie := out * rng.randf_range(1.5, 1.9)
	var tilt := rng.randf_range(-0.12, 0.12)
	var parts: Array = []
	for i in 9:
		parts.append([Vector3(rng.randf_range(0.3, 0.9), rng.randf_range(0.12, 0.3), rng.randf_range(0.3, 0.7)), basis.x * rng.randf_range(-half, half) + out * rng.randf_range(-1.0, 1.6), rng.randf() * TAU])
	var s: FacilityShapes = pick.call(at.x, at.z)
	if s == null:
		return
	s.box(Vector3(minf(half * 1.5, 3.4), 0.16, 2.3), at + lie + Vector3.UP * 0.05, FacilityShapes.CONCRETE, false, Color.WHITE, Basis(Vector3.UP, tilt) * basis)
	for p: Array in parts:
		s.deco(p[0], at + p[1] + Vector3.UP * 0.05, Color(0.5, 0.49, 0.45).darkened(0.12), Basis(Vector3.UP, p[2]) * Basis(Vector3.RIGHT, 0.2))


## 정문: 양쪽 문기둥, 열린 채 멈춘 철문, 부러진 차단기, 위쪽 간판.
static func _gate(f: Dictionary, pick: Callable, at: Vector3, half: float) -> void:
	var s: FacilityShapes = pick.call(at.x, at.z)
	if s == null:
		return
	for e: float in [-1.0, 1.0]:
		s.box(Vector3(0.8, 4.4, 0.8), at + Vector3(e * (half + 0.1), 2.0, 0), FacilityShapes.CONCRETE)
		s.deco(Vector3(0.95, 0.2, 0.95), at + Vector3(e * (half + 0.1), 4.25, 0), FacilityShapes.OLIVE_DARK)
		for k in 4:
			s.deco(Vector3(0.84, 0.2, 0.84), at + Vector3(e * (half + 0.1), 0.25 + k * 0.4, 0), FacilityShapes.YELLOW if k % 2 == 0 else FacilityShapes.DARK)
		# 안쪽으로 열린 철문(살 6개)
		var b := Basis(Vector3.UP, e * 1.25)
		var hinge := at + Vector3(e * (half - 0.35), 0, -0.45)
		var dir := b * Vector3(-e, 0, 0)
		for y: float in [0.25, 1.25, 2.3]:
			s.deco(Vector3(half - 0.5, 0.07, 0.06), hinge + dir * (half - 0.5) * 0.5 + Vector3.UP * y, FacilityShapes.FRAMECOL, b)
		for k in 8:
			s.deco(Vector3(0.05, 2.1, 0.05), hinge + dir * (half - 0.5) * (k / 7.0) + Vector3.UP * 1.28, FacilityShapes.FRAMECOL, b)
		s.boxes.append({"size": Vector3(half - 0.5, 2.2, 0.1), "xform": Transform3D(b, hinge + dir * (half - 0.5) * 0.5 + Vector3.UP * 1.2), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})
	# 가로 간판
	s.box(Vector3(half * 2.0 + 1.0, 0.75, 0.24), at + Vector3(0, 4.7, 0), FacilityShapes.STEEL)
	s.deco(Vector3(half * 1.3, 0.12, 0.26), at + Vector3(0, 4.82, 0), FacilityShapes.WHITE)
	s.deco(Vector3(half * 0.9, 0.09, 0.26), at + Vector3(0, 4.58, 0), FacilityShapes.WHITE.darkened(0.2))
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(0.5, 0.5, 0.26), at + Vector3(e * half * 0.88, 4.7, 0), FacilityShapes.YELLOW, Basis(Vector3.BACK, PI * 0.25))
	# 차단기
	s.box(Vector3(0.35, 1.05, 0.35), at + Vector3(half - 0.7, 0.5, -3.4), FacilityShapes.STEEL)
	for k in 6:
		s.deco(Vector3(0.62, 0.1, 0.08), at + Vector3(half - 0.9, 1.0, -3.4) + Vector3(-0.31 - k * 0.6, 0.1 + k * 0.16, 0), Color(0.62, 0.16, 0.12) if k % 2 == 0 else FacilityShapes.WHITE, Basis(Vector3.BACK, -0.26))


## 바닥판: 4m 판으로 나눠 판마다 명암을 달리하고, 가끔 빠진 판을 둔다. 진입로도 여기서 깐다.
static func paving(f: Dictionary, pick: Callable) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([f["seed"], "paving"])
	var list: Array = (f["def"]["paving"] as Array).duplicate()
	var w: Dictionary = f["driveway"]
	list.append({"rect": [-4.0, w["z0"], 4.0, float(w["z1"]) - 2.6], "tone": "asphalt"})
	var layer := 0
	for p: Dictionary in list:
		var r: Array = p["rect"]
		var asphalt: bool = p["tone"] == "asphalt"
		layer += 1
		var nx := maxi(1, int(round((r[2] - r[0]) / SLAB)))
		var nz := maxi(1, int(round((r[3] - r[1]) / SLAB)))
		var size := Vector2((r[2] - r[0]) / nx, (r[3] - r[1]) / nz)
		for j in nz:
			for i in nx:
				var c := Vector2(r[0] + (i + 0.5) * size.x, r[1] + (j + 0.5) * size.y)
				var roll := rng.randf()
				var tone := rng.randf_range(-0.05, 0.05)
				var tilt := Basis(Vector3.RIGHT, rng.randf_range(-0.004, 0.004)) * Basis(Vector3.BACK, rng.randf_range(-0.004, 0.004))
				if not asphalt and roll < 0.05:
					continue
				var s: FacilityShapes = pick.call(c.x, c.y)
				if s == null:
					continue
				var v := (0.27 if asphalt else 0.55) + tone
				s.box(Vector3(size.x - (0.0 if asphalt else 0.05), 0.08, size.y - (0.0 if asphalt else 0.05)), Vector3(c.x, 0.012 + 0.002 * (layer % 4), c.y), FacilityShapes.PAVING, false, Color(v, v * 0.99, v * 0.95), tilt if not asphalt else Basis())
	var hp: Array = f["def"].get("helipad", [])
	if not hp.is_empty():
		var c := Vector3(hp[0], 0.075, hp[1])
		var s: FacilityShapes = pick.call(c.x, c.z)
		if s != null:
			for k in 32:
				var a := TAU * k / 32.0
				s.deco(Vector3(TAU * float(hp[2]) / 32.0 + 0.05, 0.02, 0.35), c + Vector3(sin(a), 0, cos(a)) * float(hp[2]), FacilityShapes.WHITE, Basis(Vector3.UP, a))
			for e: float in [-1.0, 1.0]:
				s.deco(Vector3(0.7, 0.02, 4.6), c + Vector3(e * 1.5, 0, 0), FacilityShapes.WHITE)
			s.deco(Vector3(2.4, 0.02, 0.7), c, FacilityShapes.WHITE)
	if f["def"].has("streets"):
		return
	# 정문 앞 정지선과 중앙 점선
	for k in 7:
		var c := Vector3(0, 0.075, 10.0 + k * 4.4)
		var s: FacilityShapes = pick.call(c.x, c.z)
		if s != null and absf(c.z - 34.0) > 2.5:
			s.deco(Vector3(0.14, 0.012, 2.2), c, FacilityShapes.YELLOW.darkened(0.15))


## 도시 바닥(def streets): 차도와 보도·풀밭, 연석, 차선, 횡단보도, 맨홀과 땜질 자국. 땅은 평평하고 그림만 얹는다.
## x = 세로 거리들의 가운데 x, z = 가로 거리들의 가운데 z, half = 차도 반폭, walk = 보도 폭, lawns = 풀밭 [x0, z0, x1, z1].
const CELL := 8.0


static func streets(f: Dictionary, pick: Callable) -> void:
	var st: Dictionary = f["def"].get("streets", {})
	if st.is_empty():
		return
	var h: Vector2 = f["lhalf"]
	var rh := float(st["half"])
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([f["seed"], "streets"])
	var lawns := lawn_rects(f)
	var xs := _cuts(h.x, st["x"], rh, lawns.map(func(r: Rect2) -> Vector2: return Vector2(r.position.x, r.end.x)))
	var zs := _cuts(h.y, st["z"], rh, lawns.map(func(r: Rect2) -> Vector2: return Vector2(r.position.y, r.end.y)))
	var in_road := func(v: float, list: Array) -> bool: return list.any(func(c: float) -> bool: return absf(v - c) < rh)
	for j in zs.size() - 1:
		for i in xs.size() - 1:
			var r := Rect2(xs[i], zs[j], xs[i + 1] - xs[i], zs[j + 1] - zs[j])
			var c := r.get_center()
			var road: bool = in_road.call(c.x, st["x"]) or in_road.call(c.y, st["z"])
			var tone := rng.randf_range(-0.04, 0.04)
			var worn := rng.randf()
			if not road and lawns.any(func(l: Rect2) -> bool: return l.has_point(c)):
				continue
			var s: FacilityShapes = pick.call(c.x, c.y)
			if s == null:
				continue
			var v := (0.34 if road else 0.62) + tone
			_flat(s, FacilityShapes.STREET if road else FacilityShapes.WALK, r, 0.045, Color(v, v * 0.99, v * 0.96))
			if road and worn < 0.3:  # 땜질한 자리
				var q := Vector2(rng.randf_range(1.0, 3.0), rng.randf_range(0.8, 2.4))
				_flat(s, FacilityShapes.STREET, Rect2(c - q * 0.5, q), 0.052, Color(0.2, 0.2, 0.195))
			for k in rng.randi() % 3 if rng.randf() < 0.45 else 0:  # 날린 종이와 부서진 조각
				var at := Vector3(rng.randf_range(r.position.x, r.end.x), 0.056, rng.randf_range(r.position.y, r.end.y))
				var turn := Basis(Vector3.UP, rng.randf() * TAU)
				if rng.randf() < 0.6:
					s.deco(Vector3(0.24, 0.006, 0.32), at, FacilityShapes.WHITE.darkened(rng.randf() * 0.35), turn)
				else:
					s.deco(Vector3(rng.randf_range(0.15, 0.4), 0.14, 0.2), at, Color(0.45, 0.44, 0.4).darkened(rng.randf() * 0.3), turn)
			if road and worn > 0.93:  # 맨홀
				PlantShapes.lathe(s, Transform3D(Basis(), Vector3(c.x + 1.0, 0, c.y)), [Vector2(0.38, 0.0), Vector2(0.38, 0.062), Vector2(0.0, 0.062)], 14, Color(0.2, 0.19, 0.18))
	for along_z: bool in [true, false]:
		var mine: Array = st["x"] if along_z else st["z"]
		var cross: Array = st["z"] if along_z else st["x"]
		var far: float = h.y if along_z else h.x
		var put := func(across: float, u: float, size: Vector3, y: float, color: Color) -> void:
			var p := Vector3(across, y, u) if along_z else Vector3(u, y, across)
			var s: FacilityShapes = pick.call(p.x, p.z)
			if s != null:
				s.deco(size if along_z else Vector3(size.z, size.y, size.x), p, color)
		for m: float in mine:
			var u := -far + CELL * 0.5
			while u < far:  # 연석
				if not cross.any(func(k: float) -> bool: return absf(u - k) < rh + 0.1):
					for e: float in [-1.0, 1.0]:
						put.call(m + e * (rh + 0.08), u, Vector3(0.18, 0.2, CELL * 0.25), 0.04, Color(0.56, 0.55, 0.51).darkened(rng.randf() * 0.15))
				u += CELL * 0.25
			u = -far + 2.0
			while u < far:  # 가운데 점선
				if not cross.any(func(k: float) -> bool: return absf(u - k) < rh + 5.0) and rng.randf() < 0.85:
					put.call(m, u, Vector3(0.14, 0.012, 2.2), 0.05, FacilityShapes.YELLOW.darkened(0.2))
				u += 4.6
			for k: float in cross:  # 횡단보도
				for e: float in [-1.0, 1.0]:
					var at := k + e * (rh + 1.9)
					for i in 7:
						if absf(at) < far and rng.randf() < 0.88:
							put.call(m + (i - 3) * rh * 0.27, at, Vector3(0.5, 0.012, 2.4), 0.05, FacilityShapes.WHITE.darkened(0.12 + rng.randf() * 0.15))


static func _cuts(half: float, roads: Array, rh: float, extra: Array) -> Array:
	var marks: Array = [-half, half]
	for c: float in roads:
		marks.append_array([c - rh, c + rh])
	for e: Vector2 in extra:
		marks.append_array([e.x, e.y])
	marks.sort()
	var out: Array = [marks[0]]
	for i in range(1, marks.size()):
		var a: float = marks[i - 1]
		var n := int(ceilf((marks[i] - a) / CELL - 0.01))
		for k in n:
			out.append(lerpf(a, marks[i], (k + 1.0) / n))
	return out


static func lawn_rects(f: Dictionary) -> Array[Rect2]:
	var out: Array[Rect2] = []
	for r: Array in f["def"].get("streets", {}).get("lawns", []):
		out.append(Rect2(r[0], r[1], r[2] - r[0], r[3] - r[1]))
	return out


static func _flat(s: FacilityShapes, mat: String, r: Rect2, y: float, color: Color) -> void:
	var t := PackedVector3Array()
	var a := Vector3(r.position.x, y, r.position.y)
	var e := Vector3(r.end.x, y, r.end.y)
	BuildingGen._add_quad(t, a, Vector3(e.x, y, a.z), e, Vector3(a.x, y, e.z), (a + e) * 0.5 + Vector3.DOWN)
	s.tris.append([mat, t, color])


## 진입로 끝에서 도로 가장자리까지: 땅 모양을 따라 벌어지는 포장면(도로 기울기와 맞게 높이를 읽는다).
static func apron(g: TerrainGen, f: Dictionary, pick: Callable) -> void:
	var z0 := float(f["driveway"]["z1"]) - 2.7
	var z1 := float(f["driveway"]["z1"]) + 0.5
	var s: FacilityShapes = pick.call(0.0, (z0 + z1) * 0.5)
	if s == null:
		return
	const NX := 8
	const NZ := 4
	var pts: Array = []
	for j in NZ + 1:
		var k := j / float(NZ)
		for i in NX + 1:
			var p := Vector2((i / float(NX) * 2.0 - 1.0) * (4.0 + 2.6 * k * k), lerpf(z0, z1, k))
			var w := FacilityGen.to_world(f, p)
			pts.append(Vector3(p.x, g.height(w.x, w.y) - float(f["pad_h"]) + 0.055, p.y))
	var t := PackedVector3Array()
	for j in NZ:
		for i in NX:
			var a := j * (NX + 1) + i
			var under: Vector3 = (pts[a] + pts[a + NX + 2]) * 0.5 + Vector3.DOWN
			BuildingGen._add_quad(t, pts[a], pts[a + 1], pts[a + NX + 2], pts[a + NX + 1], under)
	s.tris.append([FacilityShapes.PAVING, t, Color(0.27, 0.267, 0.257)])


## 모래주머니 담과 깃대.
static func yard_items(f: Dictionary, pick: Callable) -> void:
	var i := 0
	for b: Array in f["def"].get("sandbags", []):
		i += 1
		var s: FacilityShapes = pick.call(b[0], b[1])
		if s != null:
			s.rng.seed = hash([f["seed"], "bags", i])
			s.sandbags(Vector3(b[0], 0, b[1]), deg_to_rad(float(b[2])), float(b[3]), int(b[4]))
	var fp: Array = f["def"].get("flagpole", [])
	if not fp.is_empty():
		var s: FacilityShapes = pick.call(fp[0], fp[1])
		if s != null:
			var p := Vector3(fp[0], 0, fp[1])
			s.box(Vector3(1.6, 0.35, 1.6), p + Vector3.UP * 0.1, FacilityShapes.CONCRETE)
			s.box(Vector3(0.11, 9.0, 0.11), p + Vector3.UP * 4.6, FacilityShapes.DETAIL, true, FacilityShapes.WHITE)
			for k in 4:  # 찢어진 깃발
				s.deco(Vector3(0.45, 0.95 - k * 0.12, 0.02), p + Vector3(0.28 + k * 0.42, 8.4 - k * 0.09, 0.05 * (k % 2)), FacilityShapes.OLIVE.lightened(0.05 * (k % 2)), Basis(Vector3.UP, 0.25 if k % 2 == 0 else -0.25))
