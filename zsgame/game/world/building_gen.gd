## 건물 모양 생성(순수 계산, 작업 스레드에서 호출 가능).
## 결과는 건물 기준 좌표: 앞면(문)이 +Z, 바닥 높이 0. 벽은 상자, 박공지붕 끝은 삼각기둥.
## 겉모습 장식(창틀·문틀·밑단·굴뚝·간판 등, v0.21)은 "detail" 재질 한 면에 정점 색으로 모은다(그리기 호출 +1).
## 장식은 판자로 막은 창만 충돌이 있고 나머지는 보이기만 한다. 길찾기 면·상자 배치·벽 조각은 장식과 무관하게 그대로.
class_name BuildingGen
extends RefCounted

const T := 0.2  # 벽 두께
const DOOR_H := 2.2
const SNOW_ON_ROOF := 0.09  # 눈 지대 지붕에 쌓인 눈 두께


## site: TerrainGen 건물 부지, tcfg: buildings.json의 종류 정의, id_prefix: 상자 저장 키 앞부분, snowy: 지붕에 눈이 쌓인 곳(보이기만 함)
static func build(site: Dictionary, tcfg: Dictionary, id_prefix: String, snowy := false) -> Dictionary:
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
	# 창 자리(장식용): 벽 가운데 면 위의 창 가운데 바닥 점, 바깥 방향, 벽을 따라가는 방향
	var win_list: Array = []
	for o: Array in back_open:
		win_list.append({"p": Vector3((o[0] + o[1]) * 0.5, 0, -d * 0.5 + T * 0.5), "n": Vector3(0, 0, -1), "t": Vector3.RIGHT, "half": (o[1] - o[0]) * 0.5, "y0": o[2], "y1": o[3]})
	for o: Array in side_open:
		for sx: float in [-1.0, 1.0]:
			win_list.append({"p": Vector3(sx * (w * 0.5 - T * 0.5), 0, (o[0] + o[1]) * 0.5), "n": Vector3(sx, 0, 0), "t": Vector3.BACK, "half": (o[1] - o[0]) * 0.5, "y0": o[2], "y1": o[3]})
	var roof_slabs: Array = []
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
				roof_slabs.append(boxes[-1])
			for sx: float in [-1.0, 1.0]:
				var x := sx * (w * 0.5 - T * 0.5)
				prisms.append({"tri": [Vector2(-d * 0.5, h), Vector2(d * 0.5, h), Vector2(0, ridge)], "x0": x - T * 0.5, "x1": x + T * 0.5, "mat": "wall"})
	if snowy:
		for b: Dictionary in boxes.filter(func(e: Dictionary) -> bool: return e["mat"] == "roof"):
			var xf: Transform3D = b["xform"]
			var s: Vector3 = b["size"]
			boxes.append({"size": Vector3(s.x + 0.06, SNOW_ON_ROOF, s.z + 0.04), "xform": Transform3D(xf.basis, xf * Vector3(0, (s.y + SNOW_ON_ROOF) * 0.5, 0)), "mat": "roof_snow", "collide": false, "nav": false})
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
	# 겉모습 장식: 따로 정한 난수만 써서 벽·상자 배치는 장식 유무와 상관없이 같다
	var drng := RandomNumberGenerator.new()
	drng.seed = hash([int(site["seed"]), "details"])
	var dcfg: Dictionary = tcfg.get("details", {})
	if not dcfg.is_empty():
		_details(boxes, dcfg, drng, w, d, h, door_w, door_h, win_list, roof_slabs, tcfg)
	# 메시·길찾기 면
	var colors: Dictionary = tcfg.get("colors", {})
	var mesh := {}
	var nav_faces := PackedVector3Array()
	for b: Dictionary in boxes:
		var tris := box_tris(b["size"], b["xform"])
		_add_tris(mesh, str(b["mat"]), tris, b.get("color", Color.WHITE))
		if b["nav"]:
			nav_faces.append_array(tris)
	for pr: Dictionary in prisms:
		_add_tris(mesh, str(pr["mat"]), prism_tris(pr["tri"], pr["x0"], pr["x1"]))
	var textures: Dictionary = tcfg.get("textures", {})
	for m: String in mesh:
		mesh[m]["color"] = Color.from_string(str(colors.get(m, "#777777")), Color.GRAY)
		mesh[m]["texture"] = str(textures.get(m, ""))
	if mesh.has("roof_snow"):
		mesh["roof_snow"]["texture"] = "roof_snow"
	if mesh.has("detail"):
		mesh["detail"]["texture"] = DETAIL_TEXTURE
	# 벽 색 변화(주택·상점): 텍스처 색에 곱한다
	var tints: Array = tcfg.get("wall_tints", [])
	if mesh.has("wall") and not tints.is_empty():
		mesh["wall"]["tint"] = Color.from_string(str(tints[drng.randi() % tints.size()]), Color.WHITE)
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


static func _add_tris(mesh: Dictionary, mat: String, tris: PackedVector3Array, color := Color.WHITE) -> void:
	if not mesh.has(mat):
		mesh[mat] = {"verts": PackedVector3Array(), "normals": PackedVector3Array()}
		if mat == "detail":
			mesh[mat]["colors"] = PackedColorArray()
	var e: Dictionary = mesh[mat]
	var verts: PackedVector3Array = e["verts"]
	var normals: PackedVector3Array = e["normals"]
	for i in range(0, tris.size(), 3):
		var n := (tris[i + 2] - tris[i]).cross(tris[i + 1] - tris[i]).normalized()
		verts.append_array([tris[i], tris[i + 1], tris[i + 2]])
		normals.append_array([n, n, n])
	e["verts"] = verts
	e["normals"] = normals
	if e.has("colors"):
		var cols: PackedColorArray = e["colors"]
		for i in tris.size():
			cols.append(color)
		e["colors"] = cols


# --- 겉모습 장식(v0.21) ---

## 장식 면의 표면 키(materials.json "detail": 밝게 올린 회반죽 사진에 정점 색을 곱해 잔무늬만 남김).
const DETAIL_TEXTURE := "detail"
const GLASS := Color(0.16, 0.2, 0.23)
const BOARD := Color(0.47, 0.36, 0.25)
const RUBBLE_CLEAR := 0.65  # 잔해가 상자와 겹치지 않게 비우는 거리(폐허 상자 가장 큰 반대각선) + 잔해 반경


## 장식 상자 하나. basis 열 = (벽 따라, 위, 바깥).
static func _dbox(out: Array, size: Vector3, pos: Vector3, color: Color, basis := Basis(), collide := false) -> void:
	out.append({"size": size, "xform": Transform3D(basis, pos), "mat": "detail", "color": color, "collide": collide, "nav": false})


static func _col(dcfg: Dictionary, key: String, fallback: String) -> Color:
	return Color.from_string(str(dcfg.get(key, fallback)), Color.from_string(fallback, Color.GRAY))


static func _details(out: Array, dcfg: Dictionary, rng: RandomNumberGenerator, w: float, d: float, h: float, door_w: float, door_h: float, wins: Array, roof_slabs: Array, tcfg: Dictionary) -> void:
	var trim := _col(dcfg, "trim", "#c8c2b2")
	var ruin := bool(tcfg.get("ruin", false))
	# 창: 틀과 창턱, 그리고 판자로 막았거나(충돌 있음) 깨진 유리 조각
	var boarded := float(dcfg.get("boarded", 0.35))
	for win: Dictionary in ([] if ruin else wins):
		var p: Vector3 = win["p"]
		var n: Vector3 = win["n"]
		var t: Vector3 = win["t"]
		var half: float = win["half"]
		var y0: float = win["y0"]
		var y1: float = win["y1"]
		var b := Basis(t, Vector3.UP, n)
		_dbox(out, Vector3(half * 2.0 + 0.2, 0.1, T + 0.08), p + Vector3.UP * (y1 + 0.05), trim, b)
		_dbox(out, Vector3(half * 2.0 + 0.3, 0.08, T + 0.2), p + Vector3.UP * (y0 - 0.04) + n * 0.06, trim, b)
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(0.1, y1 - y0, T + 0.08), p + t * s * (half + 0.05) + Vector3.UP * ((y0 + y1) * 0.5), trim, b)
		if rng.randf() < boarded:
			for k in 3:
				var yy := y0 + 0.17 + k * 0.33
				var tilt := Basis(n, rng.randf_range(-0.14, 0.14))
				_dbox(out, Vector3(half * 2.0 + 0.3, 0.16, 0.035), p + n * (T * 0.5 + 0.03) + Vector3.UP * yy, BOARD.darkened(rng.randf_range(0.0, 0.25)), tilt * b, true)
		else:
			# 깨진 유리: 틀 가장자리에 남은 조각 몇 개(보이기만)
			for k in rng.randi_range(2, 4):
				var corner := Vector2(rng.randf_range(-1.0, 1.0), rng.randf_range(-1.0, 1.0))
				if absf(corner.x) < 0.7 and absf(corner.y) < 0.7:
					corner = corner.normalized() if corner.length() > 0.01 else Vector2(1, 1)
				var sz := Vector3(rng.randf_range(0.12, 0.3), rng.randf_range(0.15, 0.35), 0.012)
				var c := p + t * clampf(corner.x, -1.0, 1.0) * (half - sz.x * 0.35) + Vector3.UP * ((y0 + y1) * 0.5 + clampf(corner.y, -1.0, 1.0) * ((y1 - y0) * 0.5 - sz.y * 0.35))
				_dbox(out, sz, c, GLASS, Basis(n, rng.randf_range(-0.6, 0.6)) * b)
	if ruin:
		_rubble(out, dcfg, rng, w, d, door_w, tcfg.get("containers", []))
		return
	var front := Vector3(0, 0, d * 0.5 - T * 0.5)
	var fb := Basis(Vector3.RIGHT, Vector3.UP, Vector3.BACK)
	# 문틀
	if bool(dcfg.get("door_frame", true)):
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(0.12, door_h + 0.12, T + 0.08), front + Vector3(s * (door_w * 0.5 + 0.06), (door_h + 0.12) * 0.5, 0), trim, fb)
		_dbox(out, Vector3(door_w + 0.24, 0.12, T + 0.08), front + Vector3(0, door_h + 0.06, 0), trim, fb)
	# 밑단(바깥 벽 아래 띠, 문 자리는 비움)
	if dcfg.has("base"):
		var base := _col(dcfg, "base", "#6e6a62")
		var bh := 0.45
		var by := bh * 0.5 - 0.1
		var seg := (w * 0.5 + 0.04) - (door_w * 0.5 + 0.12)
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(seg, bh, 0.06), Vector3(s * (door_w * 0.5 + 0.12 + seg * 0.5), by, d * 0.5 + 0.01), base)
		_dbox(out, Vector3(w + 0.08, bh, 0.06), Vector3(0, by, -d * 0.5 - 0.01), base)
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(0.06, bh, d + 0.08), Vector3(s * (w * 0.5 + 0.01), by, 0), base)
	# 모서리 기둥
	if bool(dcfg.get("corners", false)):
		var cc := _col(dcfg, "corner", str(dcfg.get("trim", "#c8c2b2")))
		for sx: float in [-1.0, 1.0]:
			for sz: float in [-1.0, 1.0]:
				_dbox(out, Vector3(0.16, h + 0.1, 0.16), Vector3(sx * (w * 0.5 - 0.04), h * 0.5 - 0.05, sz * (d * 0.5 - 0.04)), cc)
	# 안쪽으로 열린 문짝(앞벽 안쪽 면에 붙음, 보이기만)
	if dcfg.has("door_leaf"):
		var lw := minf(0.9, door_w * 0.6)
		_dbox(out, Vector3(lw, door_h - 0.06, 0.05), Vector3(-(door_w * 0.5 + lw * 0.5 + 0.02), (door_h - 0.06) * 0.5, d * 0.5 - T - 0.03), _col(dcfg, "door_leaf", "#5b4231"))
	# 박공지붕: 처마 끝판·박공 끝판, 굴뚝
	if not roof_slabs.is_empty():
		for slab: Dictionary in roof_slabs:
			var sxf: Transform3D = slab["xform"]
			var ssz: Vector3 = slab["size"]
			var sb := sxf.basis
			var outward := 1.0 if (sb * Vector3.BACK).z * sxf.origin.z >= 0.0 else -1.0
			# 처마 끝(슬래브의 낮은 쪽 가장자리)
			_dbox(out, Vector3(ssz.x + 0.02, 0.2, 0.05), sxf * Vector3(0, -0.05, outward * (ssz.z * 0.5 + 0.02)), trim, sb)
			for s: float in [-1.0, 1.0]:
				_dbox(out, Vector3(0.05, 0.24, ssz.z), sxf * Vector3(s * (ssz.x * 0.5 + 0.02), -0.05, 0), trim, sb)
		if dcfg.has("chimney"):
			var a := deg_to_rad(float(tcfg.get("roof_pitch_deg", 28.0)))
			var ridge := h + d * 0.5 * tan(a)
			var cz := -d * 0.25
			var roof_y := ridge - absf(cz) * tan(a)
			var top := ridge + 0.7
			var cx := (1.0 if rng.randf() < 0.5 else -1.0) * (w * 0.5 - 1.3)
			var bottom := roof_y - 0.4
			var stone := _col(dcfg, "chimney", "#6a6560")
			_dbox(out, Vector3(0.6, top - bottom, 0.6), Vector3(cx, (top + bottom) * 0.5, cz), stone)
			_dbox(out, Vector3(0.74, 0.1, 0.74), Vector3(cx, top + 0.05, cz), stone.darkened(0.3))
	# 상점: 옥상 난간, 간판, 진열창
	if dcfg.has("parapet"):
		var pc := _col(dcfg, "parapet", "#7d786c")
		var ph := 0.45
		var py := h + 0.15 + ph * 0.5
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(w + 0.3, ph, 0.15), Vector3(0, py, s * (d * 0.5 + 0.075)), pc)
			_dbox(out, Vector3(0.15, ph, d + 0.0), Vector3(s * (w * 0.5 + 0.075), py, 0), pc)
	if dcfg.has("sign"):
		var colors: Array = dcfg["sign"] if dcfg["sign"] is Array else [dcfg["sign"]]
		var sc := Color.from_string(str(colors[rng.randi() % colors.size()]), Color.DARK_RED)
		var sw := w * 0.55
		var sy := door_h + (h - door_h) * 0.5
		var sh := minf(0.6, (h - door_h) - 0.15)
		_dbox(out, Vector3(sw, sh, 0.08), Vector3(0, sy, d * 0.5 + 0.04), sc)
		for k in [-1.0, 1.0]:
			_dbox(out, Vector3(sw * 0.8, 0.05, 0.02), Vector3(0, sy + k * sh * 0.22, d * 0.5 + 0.09), sc.lightened(0.45))
	if bool(dcfg.get("display", false)):
		var x0 := door_w * 0.5 + 0.5
		var x1 := w * 0.5 - 0.6
		if x1 - x0 > 1.0:
			for s: float in [-1.0, 1.0]:
				var cx := s * (x0 + x1) * 0.5
				var pw := x1 - x0
				var c := Vector3(cx, 1.5, d * 0.5 + 0.015)
				_dbox(out, Vector3(pw, 1.4, 0.03), c, GLASS)
				_dbox(out, Vector3(pw + 0.16, 0.08, 0.06), c + Vector3(0, 0.74, 0.01), trim)
				_dbox(out, Vector3(pw + 0.16, 0.08, 0.06), c + Vector3(0, -0.74, 0.01), trim)
				for e: float in [-1.0, 0.0, 1.0]:
					_dbox(out, Vector3(0.08, 1.4, 0.06), c + Vector3(e * pw * 0.5, 0, 0.01), trim)
				if rng.randf() < boarded:
					for k in 3:
						_dbox(out, Vector3(pw + 0.2, 0.18, 0.035), c + Vector3(0, -0.45 + k * 0.45, 0.05), BOARD.darkened(rng.randf_range(0.0, 0.25)), Basis(Vector3.BACK, rng.randf_range(-0.08, 0.08)))
	# 차고: 말아 올린 셔터 함과 양옆 레일
	if bool(dcfg.get("rollup", false)):
		var rc := _col(dcfg, "rollup_color", "#5d5a55")
		_dbox(out, Vector3(door_w + 0.3, 0.38, 0.36), Vector3(0, door_h + 0.22, d * 0.5 + 0.18), rc)
		for s: float in [-1.0, 1.0]:
			_dbox(out, Vector3(0.09, door_h, 0.1), Vector3(s * (door_w * 0.5 + 0.045), door_h * 0.5, d * 0.5 + 0.05), rc)


## 폐허 잔해: 안쪽 바닥에 낮은 콘크리트 조각(보이기만). 조각 전체가 벽 안쪽에 들어오고,
## 문에서 안쪽으로 들어가는 길(문 폭 + 양옆 0.15m, 앞벽 ~ 가운데 0.5m 뒤)과 상자 자리는 비운다.
static func _rubble(out: Array, dcfg: Dictionary, rng: RandomNumberGenerator, w: float, d: float, door_w: float, containers: Array) -> void:
	var rc := _col(dcfg, "rubble_color", "#77746c")
	var made := 0
	var tries := 0
	var want := int(dcfg.get("rubble", 0))
	while made < want and tries < want * 8:
		tries += 1
		var sz := Vector3(rng.randf_range(0.3, 0.9), rng.randf_range(0.08, 0.25), rng.randf_range(0.3, 0.8))
		var r := Vector2(sz.x, sz.z).length() * 0.5  # 어느 방향으로 돌려도 이 반경 안
		var x := rng.randf_range(-w * 0.5 + T + r, w * 0.5 - T - r)
		var z := rng.randf_range(-d * 0.5 + T + r, d * 0.5 - T - r)
		var yaw := rng.randf() * TAU
		var tilt := rng.randf_range(-0.15, 0.15)
		var shade := rng.randf_range(0.0, 0.2)
		if absf(x) - r < door_w * 0.5 + 0.15 and z + r > -0.5:
			continue
		var near_box := false
		for c: Dictionary in containers:
			var cp: Array = c["pos"]
			if Vector2(x - float(cp[0]), z - float(cp[1])).length() < RUBBLE_CLEAR + r:
				near_box = true
		if near_box:
			continue
		var b := Basis(Vector3.UP, yaw) * Basis(Vector3.RIGHT, tilt)
		_dbox(out, sz, Vector3(x, sz.y * 0.5 - 0.05, z), rc.darkened(shade), b)
		made += 1
