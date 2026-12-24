## 큰 시설의 지하층(순수 계산, 작업 스레드에서 호출 가능). 화면 전환 없이 땅에 난 구멍의 계단으로 걸어 내려간다.
## - 자리: facilities.json "underground". 좌표는 시설 기준(+Z = 정문 쪽), 높이 0 = 시설 땅.
##   holes = 땅에 뚫는 사각형들 [[x0, z0, x1, z1], …]. levels = 층 [{y 바닥, rooms, doors, stairs}].
##   방 = {id, kit(가구 종류, LabRooms), rect, h 천장 높이, wall_h 벽 높이(계단실처럼 위층까지 트인 방), open_top·open_floor 뚫린 곳}.
##   방끼리는 변을 맞대고, 방마다 자기 쪽 반 벽을 세운다. 문 [x, z, 너비, (높이)]는 그 변에 걸친 방 모두에 구멍을 낸다.
## - 땅 구멍: ChunkBuilder.build_chunk가 땅 메시·충돌·길찾기 면에서 구멍 안쪽만 잘라 낸다(cut). 높이맵 height()는 그대로라
##   "여기가 지하인가"는 높이가 아니라 at()으로 물어야 한다(물·구조·온도·빛이 이걸 쓴다).
class_name Underground
extends RefCounted

const WALL_T := 0.15  # 방 하나가 세우는 반 벽 두께
const SLAB := 0.25
const DOOR_H := 2.4
const RISE := 0.2
const RUN := 0.3
## 시설 땅보다 이만큼(m) 내려가면 지하로 친다
const BELOW := 0.6
## 이만큼 내려가면 바깥 빛이 전혀 안 든다
const DARK_DEPTH := 3.4


# ---------------------------------------------------------------- 묻기

## 시설 정의에서 자주 쓰는 값을 미리 뽑아 둔다(FacilityGen._facility가 부름). 지하가 없으면 {}.
static func summary(def: Dictionary) -> Dictionary:
	if not def.has("underground"):
		return {}
	var u: Dictionary = def["underground"]
	var all := Rect2()
	var low := 0.0
	var levels: Array = []
	for lv: Dictionary in u["levels"]:
		var r := Rect2()
		var openings: Array[Vector2] = []
		for room: Dictionary in lv["rooms"]:
			r = to_rect(room["rect"]) if r.size == Vector2.ZERO else r.merge(to_rect(room["rect"]))
			for k: String in ["open_top", "open_floor"]:
				for o: Array in room.get(k, []):
					openings.append(to_rect(o).get_center())
		all = r if all.size == Vector2.ZERO else all.merge(r)
		low = minf(low, float(lv["y"]))
		levels.append({"y": float(lv["y"]), "rect": r, "openings": openings})
	return {"rect": all, "low": low, "holes": (u["holes"] as Array).map(to_rect), "levels": levels, "temp_c": float(u.get("temp_c", 14.0))}


static func to_rect(a: Array) -> Rect2:
	return Rect2(a[0], a[1], a[2] - a[0], a[3] - a[1])


## 월드 점 p가 든 지하 공간 {top 위쪽 땅 높이, low 가장 낮은 바닥, temp_c, facility}. 지하가 아니면 {}. grow = 옆으로 더 넓게 볼 폭(m).
## 지하철 터널은 facility가 빈 채로 {metro, t}가 더 있다(MetroMap.space_at). 다른 종류의 지하를 더하려면 여기서 같은 형식으로 돌려주면
## 물·구조·온도·빛·소리가 모두 따라온다.
static func at(g: TerrainGen, p: Vector3, grow := 0.5) -> Dictionary:
	var m := g.atlas.metro()
	if m != null:
		var tunnel := m.space_at(p, grow)
		if not tunnel.is_empty():
			return tunnel
	var cave := CaveGen.space_at(g, p, grow)
	if not cave.is_empty():
		return cave
	for f: Dictionary in g.atlas.facilities() + g.atlas.metro_stations():
		var u: Dictionary = f["under"]
		if u.is_empty() or p.y > float(f["pad_h"]) - BELOW or p.y < float(f["pad_h"]) + float(u["low"]) - 3.0:
			continue
		if (u["rect"] as Rect2).grow(grow).has_point(FacilityGen.to_local(f, Vector2(p.x, p.z))):
			return {"top": f["pad_h"], "low": float(f["pad_h"]) + float(u["low"]), "temp_c": u["temp_c"], "facility": f}
	return {}


## 바깥 빛에서 얼마나 멀어졌는지(0 = 땅 위, 1 = 완전히 지하).
static func depth(g: TerrainGen, p: Vector3) -> float:
	var space := at(g, p)
	return 0.0 if space.is_empty() else clampf((float(space["top"]) - BELOW - p.y) / (DARK_DEPTH - BELOW), 0.0, 1.0)


# ---------------------------------------------------------------- 땅 구멍

## 삼각형 목록에서 시설의 구멍 안쪽을 잘라 낸다. origin = 청크 원점. normals·colors는 비워 두면 다루지 않는다.
## 바뀐 {verts, normals, colors}를 돌려준다. 구멍에 안 걸리는 면은 그대로다.
static func cut(f: Dictionary, origin: Vector3, verts: PackedVector3Array, normals := PackedVector3Array(), colors := PackedColorArray(), mix := PackedColorArray()) -> Dictionary:
	var out := {"verts": verts, "normals": normals, "colors": colors, "mix": mix}
	for hole: Rect2 in f["under"]["holes"]:
		out = _cut_one(f, hole, origin, out)
	return out


static func _cut_one(f: Dictionary, hole: Rect2, origin: Vector3, mesh: Dictionary) -> Dictionary:
	var verts: PackedVector3Array = mesh["verts"]
	var normals: PackedVector3Array = mesh["normals"]
	var colors: PackedColorArray = mesh["colors"]
	var mix: PackedColorArray = mesh["mix"]
	var world := FacilityGen.bounds(f, hole.size * 0.5, hole.get_center())
	var box := Rect2(world.position - Vector2(origin.x, origin.z), world.size)
	var out_v := PackedVector3Array()
	var out_n := PackedVector3Array()
	var out_c := PackedColorArray()
	var out_m := PackedColorArray()
	var shade := not normals.is_empty()
	var o2 := Vector2(origin.x, origin.z)
	for k in range(0, verts.size(), 3):
		var a := verts[k]
		var b := verts[k + 1]
		var c := verts[k + 2]
		var x0 := minf(a.x, minf(b.x, c.x))
		var x1 := maxf(a.x, maxf(b.x, c.x))
		var z0 := minf(a.z, minf(b.z, c.z))
		var z1 := maxf(a.z, maxf(b.z, c.z))
		if not (x1 > box.position.x and x0 < box.end.x and z1 > box.position.y and z0 < box.end.y):
			for i in 3:
				out_v.append(verts[k + i])
				if shade:
					out_n.append(normals[k + i])
					out_c.append(colors[k + i])
					out_m.append(mix[k + i])
			continue
		var tris: Array[Vector3] = [a, b, c]
		tris = _outside(tris, hole, func(v: Vector3) -> Vector2: return FacilityGen.to_local(f, Vector2(v.x, v.z) + o2))
		for v in tris:
			out_v.append(v)
			if shade:  # 잘린 점의 법선·색은 원래 삼각형 안에서 보간
				var w := Geometry3D.get_triangle_barycentric_coords(Vector3(v.x, 0, v.z), Vector3(a.x, 0, a.z), Vector3(b.x, 0, b.z), Vector3(c.x, 0, c.z))
				out_n.append((normals[k] * w.x + normals[k + 1] * w.y + normals[k + 2] * w.z).normalized())
				out_c.append(colors[k] * w.x + colors[k + 1] * w.y + colors[k + 2] * w.z)
				out_m.append(mix[k] * w.x + mix[k + 1] * w.y + mix[k + 2] * w.z)
	return {"verts": out_v, "normals": out_n, "colors": out_c, "mix": out_m}


## 삼각형에서 사각형 밖의 부분(삼각형들). 네 변마다 바깥쪽을 떼어 내고 남은 안쪽은 버린다.
static func _outside(tri: Array[Vector3], r: Rect2, local: Callable) -> Array[Vector3]:
	var out: Array[Vector3] = []
	var rest := tri
	for side in 4:
		var dist := func(v: Vector3) -> float:  # 양수 = 그 변의 바깥
			var p: Vector2 = local.call(v)
			match side:
				0: return r.position.x - p.x
				1: return p.x - r.end.x
				2: return r.position.y - p.y
			return p.y - r.end.y
		var beyond := _clip(rest, dist, 1.0)
		for i in range(1, beyond.size() - 1):
			if (beyond[i] - beyond[0]).cross(beyond[i + 1] - beyond[0]).length_squared() > 1e-8:
				out.append_array([beyond[0], beyond[i], beyond[i + 1]])
		rest = _clip(rest, dist, -1.0)
		if rest.size() < 3:
			break
	return out


## 볼록 다각형에서 dist*sign >= 0인 쪽만 남긴다(꼭짓점 순서 유지).
static func _clip(poly: Array[Vector3], dist: Callable, sign_v: float) -> Array[Vector3]:
	var out: Array[Vector3] = []
	for i in poly.size():
		var a := poly[i]
		var b := poly[(i + 1) % poly.size()]
		var da: float = dist.call(a) * sign_v
		var db: float = dist.call(b) * sign_v
		if da >= 0.0:
			out.append(a)
		if (da > 0.0 and db < 0.0) or (da < 0.0 and db > 0.0):
			out.append(a.lerp(b, da / (da - db)))
	return out


# ---------------------------------------------------------------- 모양

## 지하 한 층(건물 하나와 같은 형식). 좌표는 시설 기준 그대로라 xform은 시설 변환을 쓴다.
static func build_level(def: Dictionary, index: int, seed_v: int, prefix: String, xform: Transform3D) -> Dictionary:
	var lv: Dictionary = def["underground"]["levels"][index]
	var s := FacilityShapes.new()
	s.rng.seed = seed_v
	s.id = prefix
	var y := float(lv["y"])
	for room: Dictionary in lv["rooms"]:
		_room(s, room, y, lv["doors"])
	for d: Array in lv["doors"]:
		_door_frame(s, d, y, lv["rooms"])
	for st: Dictionary in lv.get("stairs", []):
		_stairs(s, st, y)
	for room: Dictionary in lv["rooms"]:
		LabRooms.furnish(s, room, y + float(room.get("lift", 0.0)))
	for n: Dictionary in lv.get("nodes", []):  # 셔터·장치·등처럼 노드로 만드는 것(좌표를 데이터에 적음)
		var spec := n.duplicate()
		spec["pos"] = Vector3(n["at"][0], y + n["at"][1], n["at"][2])
		spec["yaw"] = deg_to_rad(float(n.get("yaw_deg", 0.0)))
		if n.has("size"):
			spec["size"] = Vector3(n["size"][0], n["size"][1], n["size"][2])
		s.nodes.append(spec)
	s.nodes.append({"kind": "depths", "pos": Vector3.ZERO, "level": index})
	return s.finish("under_%d" % index, xform)


## y = 층 바닥. 방 바닥은 lift만큼 높을 수 있고(승강장으로 이어지는 방), 문턱(문 다섯째 값)은 층 바닥에서 잰다.
static func _room(s: FacilityShapes, room: Dictionary, level_y: float, doors: Array) -> void:
	var r := to_rect(room["rect"])
	var lift := float(room.get("lift", 0.0))
	var y := level_y + lift
	var h := float(room["h"])
	var wall_h := float(room.get("wall_h", h + 0.1))
	var wall := str(room.get("wall", FacilityShapes.LAB_WALL))
	for p: Rect2 in _minus(r, room.get("open_floor", [])):
		s.box(Vector3(p.size.x, SLAB, p.size.y), Vector3(p.get_center().x, y - SLAB * 0.5, p.get_center().y), str(room.get("floor", FacilityShapes.LAB_FLOOR)))
	for p: Rect2 in _minus(r, room.get("open_top", [])):  # 천장은 길찾기에 넣지 않는다(밟을 일이 없음)
		s.boxes.append({"size": Vector3(p.size.x, 0.2, p.size.y), "xform": Transform3D(Basis(), Vector3(p.get_center().x, y + h + 0.1, p.get_center().y)), "mat": FacilityShapes.LAB_CEILING, "color": Color.WHITE, "collide": true, "nav": false})
	var c := r.get_center()
	var stripe := Color.from_string(str(room.get("stripe", "#3f6b78")), Color.GRAY)
	for e: Array in [[true, r.position.y, 1.0], [true, r.end.y, -1.0], [false, r.position.x, 1.0], [false, r.end.x, -1.0]]:  # [X 방향 벽인지, 변의 자리, 방 안쪽]
		var along_x: bool = e[0]
		var line: float = e[1]
		var span := r.size.x if along_x else r.size.y
		var mid := c.x if along_x else c.y
		var cuts: Array = []
		for d: Array in doors:
			var across: float = d[1] if along_x else d[0]
			var u: float = (d[0] if along_x else d[1]) - mid
			if absf(across - line) < 0.2 and absf(u) + d[2] * 0.5 < span * 0.5 + 0.01:
				var sill := maxf((float(d[4]) if d.size() > 4 else 0.0) - lift, 0.0)
				cuts.append([u - d[2] * 0.5, u + d[2] * 0.5, sill, sill + (float(d[3]) if d.size() > 3 else DOOR_H)])
		var inward: float = line + e[2] * WALL_T * 0.5
		var base := Vector3(mid, y, inward) if along_x else Vector3(inward, y, mid)
		s.wall(base, along_x, span, wall_h, cuts, wall, WALL_T)
		if h <= 6.0:
			_skirting(s, base, along_x, span, cuts, e[2], stripe)


## 벽 아래 걸레받이와 허리 높이 색 띠(문 자리는 비움).
static func _skirting(s: FacilityShapes, base: Vector3, along_x: bool, span: float, cuts: Array, inward: float, stripe: Color) -> void:
	var sorted := cuts.duplicate()
	sorted.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var u := -span * 0.5
	var parts: Array = []
	for cu: Array in sorted:
		parts.append([u, cu[0]])
		u = cu[1]
	parts.append([u, span * 0.5])
	for p: Array in parts:
		var w: float = p[1] - p[0]
		if w < 0.1:
			continue
		var m: float = (p[0] + p[1]) * 0.5
		var off := inward * WALL_T * 0.5
		for e: Array in [[0.08, 0.16, 0.03, Color(0.2, 0.22, 0.24)], [1.15, 0.12, 0.012, stripe]]:
			var size := Vector3(w, e[1], e[2]) if along_x else Vector3(e[2], e[1], w)
			s.deco(size, base + (Vector3(m, e[0], off) if along_x else Vector3(off, e[0], m)), e[3])


## 두 방 사이 문틀. 벽 두께(반 벽 두 장)를 감싼다.
static func _door_frame(s: FacilityShapes, d: Array, y: float, rooms: Array) -> void:
	var w: float = d[2]
	var h: float = d[3] if d.size() > 3 else DOOR_H
	var along_x := false
	for room: Dictionary in rooms:
		var r := to_rect(room["rect"])
		if (absf(r.position.y - d[1]) < 0.2 or absf(r.end.y - d[1]) < 0.2) and d[0] > r.position.x and d[0] < r.end.x:
			along_x = true
	var b := Basis() if along_x else Basis(Vector3.UP, PI * 0.5)
	var at_v := Vector3(d[0], y + (float(d[4]) if d.size() > 4 else 0.0), d[1])
	var c := Color(0.26, 0.29, 0.31)
	for k: float in [-1.0, 1.0]:
		s.deco(Vector3(0.1, h, WALL_T * 2.0 + 0.08), at_v + b * Vector3(k * (w * 0.5 - 0.03), h * 0.5, 0), c, b)
	s.deco(Vector3(w, 0.12, WALL_T * 2.0 + 0.08), at_v + Vector3.UP * (h - 0.03), c, b)
	s.deco(Vector3(w - 0.14, 0.02, WALL_T * 2.0 + 0.06), at_v + Vector3.UP * 0.005, Color(0.42, 0.36, 0.14), b)


## 곧은 계단: top = 위쪽 끝 가운데 [x, z], dir = 내려가는 방향 [x, z], to = 위층 바닥 높이, base = 아래쪽 끝이 층 바닥보다 높은 정도.
static func _stairs(s: FacilityShapes, st: Dictionary, y: float) -> void:
	var drop := float(st["to"]) - y - float(st.get("base", 0.0))
	var n := int(ceil(drop / RISE - 0.001))
	var rise := drop / n
	var dir := Vector3(st["dir"][0], 0, st["dir"][1])
	var w := float(st["width"])
	var top := Vector3(st["top"][0], float(st["to"]), st["top"][1])
	var side := Vector3(absf(dir.z), 0, absf(dir.x))
	var length := Vector3(absf(dir.x), 0, absf(dir.z))
	for i in n - 1:
		var up := -rise * (i + 1)
		var tall := minf(rise * 2.2, drop + up)
		s.box(side * w + length * (RUN + 0.02) + Vector3.UP * tall, top + dir * RUN * (i + 0.5) + Vector3.UP * (up - tall * 0.5), FacilityShapes.CONCRETE)
		s.deco(side * (w - 0.1) + length * 0.05 + Vector3.UP * 0.02, top + dir * (RUN * (i + 1) - 0.03) + Vector3.UP * (up + 0.004), Color(0.62, 0.5, 0.14))
	# 양쪽 벽 손잡이
	var run := RUN * (n - 1)
	var slope := (dir * run - Vector3.UP * (drop - rise)).normalized()
	for k: float in [-1.0, 1.0]:
		var mid := top + dir * run * 0.5 + side * k * (w * 0.5 - 0.09) + Vector3.UP * (-(drop - rise) * 0.5 + 0.85)
		s.deco(Vector3(0.05, 0.05, Vector2(run, drop - rise).length()), mid, Color(0.6, 0.62, 0.6), Basis.looking_at(slope))


## 사각형에서 뚫린 곳들을 뺀 조각들.
static func _minus(r: Rect2, holes: Array) -> Array[Rect2]:
	var out: Array[Rect2] = [r]
	for h: Array in holes:
		var o := to_rect(h)
		var next: Array[Rect2] = []
		for p in out:
			var i := p.intersection(o)
			if i.size.x <= 0.0 or i.size.y <= 0.0:
				next.append(p)
				continue
			for q: Rect2 in [
				Rect2(p.position.x, p.position.y, p.size.x, i.position.y - p.position.y), Rect2(p.position.x, i.end.y, p.size.x, p.end.y - i.end.y),
				Rect2(p.position.x, i.position.y, i.position.x - p.position.x, i.size.y), Rect2(i.end.x, i.position.y, p.end.x - i.end.x, i.size.y)]:
				if q.size.x > 0.01 and q.size.y > 0.01:
					next.append(q)
		out = next
	return out
