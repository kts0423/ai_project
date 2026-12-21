## 건물 모양 생성(순수 계산, 작업 스레드에서 호출 가능).
## 결과는 건물 기준 좌표: 앞면(문)이 +Z, 바닥 높이 0. 벽은 상자, 박공지붕 끝은 삼각기둥.
class_name BuildingGen
extends RefCounted

const T := 0.2  # 벽 두께
const DOOR_H := 2.2


## site: TerrainGen 건물 부지, tcfg: buildings.json의 종류 정의, id_prefix: 상자 저장 키 앞부분
static func build(site: Dictionary, tcfg: Dictionary, id_prefix: String) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = int(site["seed"])
	var size: Array = tcfg["size"]
	var w := float(size[0])
	var d := float(size[1])
	var h := float(tcfg.get("wall_height", 2.8))
	var door_w := float(tcfg.get("door_width", 1.6))
	var ruin := bool(tcfg.get("ruin", false))
	var windows := bool(tcfg.get("windows", false))
	var boxes: Array = []
	var prisms: Array = []
	# 앞벽(문), 뒷벽, 옆벽 둘
	var win_lo := 1.0
	var win_hi := 2.0
	var door_h := float(tcfg.get("door_height", DOOR_H))
	_wall(boxes, Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, [[-door_w * 0.5, door_w * 0.5, 0.0, door_h]], ruin, rng)
	var back_open: Array = []
	if windows and w >= 6.0:
		back_open = [[-w * 0.25 - 0.6, -w * 0.25 + 0.6, win_lo, win_hi], [w * 0.25 - 0.6, w * 0.25 + 0.6, win_lo, win_hi]]
	_wall(boxes, Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, back_open, ruin, rng)
	var side_open: Array = [[-0.6, 0.6, win_lo, win_hi]] if windows else []
	for sx: float in [-1.0, 1.0]:
		_wall(boxes, Vector3(sx * (w * 0.5 - T * 0.5), 0, 0), false, d - 2.0 * T, h, side_open, ruin, rng)
	# 실내 바닥(보이기만 함, 밟는 면은 평평하게 깎은 지형)
	boxes.append(_box(Vector3(w - 2.0 * T, 0.04, d - 2.0 * T), Vector3(0, 0.0, 0), "floor", false, false))
	# 지붕
	match str(tcfg.get("roof", "none")):
		"flat":
			boxes.append(_box(Vector3(w + 0.3, 0.15, d + 0.3), Vector3(0, h + 0.075, 0), "roof", true, false))
		"gable":
			var a := deg_to_rad(float(tcfg.get("roof_pitch_deg", 28.0)))
			var over := 0.4
			var run := d * 0.5 + over
			var length := run / cos(a)
			var ridge := h + d * 0.5 * tan(a)
			for s: float in [-1.0, 1.0]:
				var theta := a if s > 0.0 else -a
				var basis := Basis(Vector3.RIGHT, theta)
				var bottom_mid := Vector3(0, (h - over * tan(a) + ridge) * 0.5, s * run * 0.5)
				var center := bottom_mid + basis * Vector3(0, 0.075, 0)
				boxes.append({"size": Vector3(w + 0.6, 0.15, length), "xform": Transform3D(basis, center), "mat": "roof", "collide": true, "nav": false})
			for sx: float in [-1.0, 1.0]:
				var x := sx * (w * 0.5 - T * 0.5)
				prisms.append({"tri": [Vector2(-d * 0.5, h), Vector2(d * 0.5, h), Vector2(0, ridge)], "x0": x - T * 0.5, "x1": x + T * 0.5, "mat": "wall"})
	# 상자
	var containers: Array = []
	var idx := 0
	for c: Dictionary in tcfg.get("containers", []):
		var chance := float(c.get("chance", 1.0))
		var keep := rng.randf() < chance
		var cseed := rng.randi()
		idx += 1
		if not keep:
			continue
		var p: Array = c["pos"]
		containers.append({
			"id": "%s%d" % [id_prefix, idx],
			"kind": str(c["kind"]),
			"pos": Vector3(float(p[0]), 0.0, float(p[1])),
			"yaw": deg_to_rad(float(c.get("yaw_deg", 0.0))),
			"seed": cseed,
		})
	# 메시·길찾기 면
	var colors: Dictionary = tcfg.get("colors", {})
	var mesh := {}
	var nav_faces := PackedVector3Array()
	for b: Dictionary in boxes:
		var tris := box_tris(b["size"], b["xform"])
		_add_tris(mesh, str(b["mat"]), tris)
		if b["nav"]:
			nav_faces.append_array(tris)
	for pr: Dictionary in prisms:
		_add_tris(mesh, str(pr["mat"]), prism_tris(pr["tri"], pr["x0"], pr["x1"]))
	var textures: Dictionary = tcfg.get("textures", {})
	for m: String in mesh:
		mesh[m]["color"] = Color.from_string(str(colors.get(m, "#777777")), Color.GRAY)
		mesh[m]["texture"] = str(textures.get(m, ""))
	return {
		"type": str(site["type"]),
		"xform": Transform3D(Basis(Vector3.UP, float(site["yaw"])), site["origin"]),
		"boxes": boxes,
		"mesh": mesh,
		"nav_faces": nav_faces,
		"containers": containers,
	}


static func _box(sz: Vector3, pos: Vector3, mat: String, collide: bool, nav: bool) -> Dictionary:
	return {"size": sz, "xform": Transform3D(Basis(), pos), "mat": mat, "collide": collide, "nav": nav}


## 벽 하나: center는 벽 바닥 중심, along_x면 X축 방향 벽. openings = [[u0, u1, 아래, 위], ...] (벽 중심 기준 u)
static func _wall(out: Array, center: Vector3, along_x: bool, length: float, height: float, openings: Array, ruin: bool, rng: RandomNumberGenerator) -> void:
	var cuts := openings.duplicate()
	cuts.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var pieces: Array = []
	var u := -length * 0.5
	for o: Array in cuts:
		if o[0] > u:
			pieces.append([u, o[0], 0.0, height])
		if o[2] > 0.0:
			pieces.append([o[0], o[1], 0.0, o[2]])
		if o[3] < height:
			pieces.append([o[0], o[1], o[3], height])
		u = o[1]
	if u < length * 0.5:
		pieces.append([u, length * 0.5, 0.0, height])
	for p: Array in pieces:
		var u0: float = p[0]
		var u1: float = p[1]
		var y0: float = p[2]
		var y1: float = p[3]
		if ruin:
			if y0 > 0.0:
				continue  # 폐허: 창·문 위쪽 벽은 무너짐
			# 긴 벽은 1.2~2m 조각으로 나눠 높이를 들쭉날쭉하게, 일부는 빠짐
			var a := u0
			while a < u1 - 0.01:
				var b := minf(a + rng.randf_range(1.2, 2.0), u1)
				if u1 - b < 0.5:
					b = u1
				if rng.randf() >= 0.2:
					_wall_piece(out, center, along_x, a, b, 0.0, rng.randf_range(0.9, height))
				a = b
		else:
			_wall_piece(out, center, along_x, u0, u1, y0, y1)


static func _wall_piece(out: Array, center: Vector3, along_x: bool, u0: float, u1: float, y0: float, y1: float) -> void:
	if y0 <= 0.0:
		y0 = -0.25  # 땅에 살짝 묻어 틈이 안 보이게
	var len_u := u1 - u0
	var mid := (u0 + u1) * 0.5
	var sz := Vector3(len_u, y1 - y0, T) if along_x else Vector3(T, y1 - y0, len_u)
	var pos := center + (Vector3(mid, 0, 0) if along_x else Vector3(0, 0, mid)) + Vector3(0, (y0 + y1) * 0.5, 0)
	out.append(_box(sz, pos, "wall", true, true))


## 상자 삼각형(정점 36개). 바깥쪽이 앞면(Godot 기준 시계 방향).
static func box_tris(sz: Vector3, xf: Transform3D) -> PackedVector3Array:
	var hx := sz.x * 0.5
	var hy := sz.y * 0.5
	var hz := sz.z * 0.5
	var c := [
		Vector3(-hx, -hy, -hz), Vector3(hx, -hy, -hz), Vector3(hx, hy, -hz), Vector3(-hx, hy, -hz),
		Vector3(-hx, -hy, hz), Vector3(hx, -hy, hz), Vector3(hx, hy, hz), Vector3(-hx, hy, hz),
	]
	var quads := [[0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [3, 2, 6, 7], [4, 5, 1, 0]]
	var out := PackedVector3Array()
	for q: Array in quads:
		_add_quad(out, xf * c[q[0]], xf * c[q[1]], xf * c[q[2]], xf * c[q[3]], xf.origin)
	return out


## 삼각기둥(박공 끝). tri = (z, y) 세 점, x0~x1 두께.
static func prism_tris(tri: Array, x0: float, x1: float) -> PackedVector3Array:
	var a0 := Vector3(x0, tri[0].y, tri[0].x)
	var b0 := Vector3(x0, tri[1].y, tri[1].x)
	var c0 := Vector3(x0, tri[2].y, tri[2].x)
	var a1 := Vector3(x1, tri[0].y, tri[0].x)
	var b1 := Vector3(x1, tri[1].y, tri[1].x)
	var c1 := Vector3(x1, tri[2].y, tri[2].x)
	var centroid := (a0 + b0 + c0 + a1 + b1 + c1) / 6.0
	var out := PackedVector3Array()
	_add_tri(out, a0, b0, c0, centroid)
	_add_tri(out, a1, b1, c1, centroid)
	_add_quad(out, a0, b0, b1, a1, centroid)
	_add_quad(out, b0, c0, c1, b1, centroid)
	_add_quad(out, c0, a0, a1, c1, centroid)
	return out


## 볼록 도형의 면: inside 점에서 바깥을 향하도록 감는 방향을 맞춘다.
static func _add_tri(out: PackedVector3Array, a: Vector3, b: Vector3, c: Vector3, inside: Vector3) -> void:
	var n := (c - a).cross(b - a)
	if n.dot((a + b + c) / 3.0 - inside) < 0.0:
		out.append_array([a, c, b])
	else:
		out.append_array([a, b, c])


static func _add_quad(out: PackedVector3Array, a: Vector3, b: Vector3, c: Vector3, d: Vector3, inside: Vector3) -> void:
	_add_tri(out, a, b, c, inside)
	_add_tri(out, a, c, d, inside)


static func _add_tris(mesh: Dictionary, mat: String, tris: PackedVector3Array) -> void:
	if not mesh.has(mat):
		mesh[mat] = {"verts": PackedVector3Array(), "normals": PackedVector3Array()}
	var e: Dictionary = mesh[mat]
	var verts: PackedVector3Array = e["verts"]
	var normals: PackedVector3Array = e["normals"]
	for i in range(0, tris.size(), 3):
		var n := (tris[i + 2] - tris[i]).cross(tris[i + 1] - tris[i]).normalized()
		verts.append_array([tris[i], tris[i + 1], tris[i + 2]])
		normals.append_array([n, n, n])
	e["verts"] = verts
	e["normals"] = normals
