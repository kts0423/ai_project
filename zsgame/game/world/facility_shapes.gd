## 큰 시설의 건물 모양(순수 계산, 작업 스레드에서 호출 가능). 결과 형식은 BuildingGen.build와 같고
## 노드로 만들 것(고정 사다리·발전기·셔터 문)을 "nodes"에 더한다. 건물 기준 좌표: 앞면(문)이 +Z, 바닥 높이 0.
## 발전소는 PlantShapes, 연구시설은 LabShapes, 지하철은 MetroShapes가 모양을 맡는다. 벽·가구는 충돌과 길찾기 면이 있고, 장식(색 = 정점 색, 재질 "detail")은 보이기만 한다.
class_name FacilityShapes
extends RefCounted

const CONCRETE := "base_concrete"
const FLOOR := "concrete_floor"
const METAL := "metal_sheet"
const STEEL := "steel_plate"
const FRAME := "steel_frame"
const PLASTER := "army_plaster"
const DETAIL := "detail"
const PAVING := "yard_slab"
const STREET := "street"
const WALK := "sidewalk"
## 정점 색을 쓰는 재질
const COLORED := [DETAIL, PAVING, STREET, WALK]
const LAB_WALL := "lab_wall"
const LAB_FLOOR := "lab_floor"
const LAB_CEILING := "lab_ceiling"

const OLIVE := Color(0.33, 0.36, 0.24)
const OLIVE_DARK := Color(0.23, 0.26, 0.17)
const CANVAS := Color(0.44, 0.45, 0.31)
const BAG := Color(0.53, 0.50, 0.41)
const WHITE := Color(0.82, 0.81, 0.76)
const RUST := Color(0.36, 0.24, 0.17)
const DARK := Color(0.13, 0.14, 0.15)
const WOOD := Color(0.42, 0.32, 0.22)
const YELLOW := Color(0.78, 0.62, 0.16)
const MATTRESS := Color(0.55, 0.55, 0.48)

const T := 0.22

var boxes: Array = []
var prisms: Array = []
var tris: Array = []  # [재질, 삼각형들, 색] (상자가 아닌 모양)
var containers: Array = []
var nodes: Array = []
var rng := RandomNumberGenerator.new()
var id := ""
## 대도시 건물(CityShapes)만 씀: 외벽 면들 {재질: 정점들}, 멀 때 그릴 메시, 가까운 모양을 그리는 거리
var facade := {}
var far := {}
var near_range := 0.0
var _n := 0


static var _shared := {}  # 최근에 만든 건물 [종류, 시드, 앞부분] -> 결과
static var _shared_lock := Mutex.new()
const SHARED_MAX := 48


## build와 같지만 최근 것을 다시 쓴다: 큰 건물은 걸친 청크마다·먼 풍경에서도 필요해서 여러 번 만들지 않게(작업 스레드에서 함께 씀).
static func build_shared(type: String, seed_v: int, prefix: String, xform: Transform3D) -> Dictionary:
	var key := [type, seed_v, prefix]
	_shared_lock.lock()
	var hit: Variant = _shared.get(key)
	_shared_lock.unlock()
	if hit == null:
		hit = build(type, seed_v, prefix, Transform3D())
		_shared_lock.lock()
		if _shared.size() >= SHARED_MAX:
			_shared.erase(_shared.keys()[0])
		_shared[key] = hit
		_shared_lock.unlock()
	var out: Dictionary = (hit as Dictionary).duplicate()
	out["xform"] = xform
	out["nodes"] = (hit["nodes"] as Array).map(func(n: Dictionary) -> Dictionary: return n.duplicate())
	return out


## 종류별 건물. seed_v = 이 건물의 시드, prefix = 상자 저장 키 앞부분.
static func build(type: String, seed_v: int, prefix: String, xform: Transform3D) -> Dictionary:
	var s := FacilityShapes.new()
	s.rng.seed = seed_v
	s.id = prefix
	match type:
		"guardhouse": s._guardhouse()
		"barracks": s._barracks()
		"armory": s._armory()
		"command": s._command()
		"tower": s._tower()
		"motor_pool": s._motor_pool()
		"med_tent": s._med_tent()
		"generator": s._generator()
		"radio_mast": s._radio_mast()
		_:
			if not SecureShapes.build(type, s) and not PlantShapes.build(type, s) and not LabShapes.build(type, s) and not MetroShapes.build(type, s) and not OutpostShapes.build(type, s) and not CityBuildings.build(type, s) and not IndustryShapes.build(type, s) and not PlaceShapes.build(type, s) and not SeaShapes.build(type, s) and not MineShapes.build(type, s) and not ChemShapes.build(type, s) and not RigShapes.build(type, s) and not HeliportShapes.build(type, s):
				push_error("FacilityShapes: 모르는 건물 %s" % type)
	return s.finish(type, xform)


## 모은 상자·모양을 재질별 메시와 길찾기 면으로 합친다(BuildingGen과 같은 형식).
func finish(type: String, xform: Transform3D) -> Dictionary:
	var mesh := {}
	var nav_faces := PackedVector3Array()
	for b: Dictionary in boxes:
		var t := BuildingGen.box_tris(b["size"], b["xform"])
		if not b.get("hidden", false):  # 보이지 않는 충돌 상자(모래주머니·침대 묶음)
			_add(mesh, b["mat"], t, b["color"])
		if b["nav"]:
			nav_faces.append_array(t)
	for p: Dictionary in prisms:
		_add(mesh, p["mat"], BuildingGen.prism_tris(p["tri"], p["x0"], p["x1"]), Color.WHITE)
	for e: Array in tris:
		_add(mesh, e[0], e[1], e[2])
	for m: String in facade:
		if not (facade[m]["verts"] as PackedVector3Array).is_empty():
			mesh[m] = facade[m]
	for list: Dictionary in [mesh, far]:
		for m: String in list:
			list[m]["color"] = Color.GRAY
			list[m]["texture"] = m
	var out := {"type": type, "xform": xform, "boxes": boxes, "mesh": mesh, "nav_faces": nav_faces, "containers": containers, "nodes": nodes}
	if not far.is_empty():
		out["mesh_far"] = far
		out["near_range"] = near_range
	return out


## 재질 mat 면에 더한다. 정점 색을 쓰는 재질(장식·바닥판)만 색을 적는다.
static func _add(mesh: Dictionary, mat: String, t: PackedVector3Array, color: Color) -> void:
	if mat in COLORED and not mesh.has(mat):
		mesh[mat] = {"verts": PackedVector3Array(), "normals": PackedVector3Array(), "colors": PackedColorArray()}
	BuildingGen._add_tris(mesh, mat, t, color)


# ---------------------------------------------------------------- 기본 조각

func box(size: Vector3, pos: Vector3, mat: String, solid := true, color := Color.WHITE, basis := Basis()) -> void:
	boxes.append({"size": size, "xform": Transform3D(basis, pos), "mat": mat, "color": color, "collide": solid, "nav": solid})


## 보이기만 하는 색 상자.
func deco(size: Vector3, pos: Vector3, color: Color, basis := Basis()) -> void:
	box(size, pos, DETAIL, false, color, basis)


## 벽 하나. at = 벽 바닥 가운데, along_x면 X 방향. openings = [[u0, u1, 아래, 위], …](벽 가운데 기준, 위아래는 벽 바닥 기준).
func wall(at: Vector3, along_x: bool, length: float, height: float, openings: Array, mat: String, thick := T) -> void:
	var cuts := openings.duplicate()
	cuts.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var u := -length * 0.5
	for o: Array in cuts:
		_piece(at, along_x, u, o[0], 0.0, height, mat, thick)
		_piece(at, along_x, o[0], o[1], 0.0, o[2], mat, thick)
		_piece(at, along_x, o[0], o[1], o[3], height, mat, thick)
		u = o[1]
	_piece(at, along_x, u, length * 0.5, 0.0, height, mat, thick)


func _piece(at: Vector3, along_x: bool, u0: float, u1: float, y0: float, y1: float, mat: String, thick: float) -> void:
	if u1 - u0 < 0.01 or y1 - y0 < 0.01:
		return
	if y0 <= 0.0 and at.y <= 0.01:
		y0 = -0.3  # 땅에 묻어 틈이 안 보이게
	var mid := (u0 + u1) * 0.5
	var size := Vector3(u1 - u0, y1 - y0, thick) if along_x else Vector3(thick, y1 - y0, u1 - u0)
	box(size, at + Vector3(mid if along_x else 0.0, (y0 + y1) * 0.5, 0.0 if along_x else mid), mat)


## 창 하나의 틀과 쇠창살(보이기만). at = 창 가운데, out = 바깥 방향.
func window_trim(at: Vector3, out: Vector3, w: float, h: float, bars := false) -> void:
	var side := Vector3.UP.cross(out)
	var b := Basis(side, Vector3.UP, out)
	deco(Vector3(w + 0.24, 0.1, T + 0.12), at + Vector3.UP * (h * 0.5 + 0.05), OLIVE_DARK, b)
	deco(Vector3(w + 0.3, 0.08, T + 0.2), at - Vector3.UP * (h * 0.5 + 0.04), OLIVE_DARK, b)
	for s: float in [-1.0, 1.0]:
		deco(Vector3(0.1, h, T + 0.12), at + side * s * (w * 0.5 + 0.05), OLIVE_DARK, b)
	if bars:
		for i in 4:
			deco(Vector3(0.035, h, 0.035), at + side * (i - 1.5) * w / 4.0, DARK, b)
	elif rng.randf() < 0.5:
		deco(Vector3(0.05, h, 0.03), at, OLIVE_DARK, b)
		deco(Vector3(w * 0.42, h * 0.55, 0.012), at + side * w * 0.25 + Vector3.UP * h * 0.2, BuildingGen.GLASS, b)


## 문틀(보이기만). at = 문 바닥 가운데.
func door_trim(at: Vector3, out: Vector3, w: float, h: float, color := OLIVE_DARK) -> void:
	var side := Vector3.UP.cross(out)
	var b := Basis(side, Vector3.UP, out)
	for s: float in [-1.0, 1.0]:
		deco(Vector3(0.12, h + 0.1, T + 0.1), at + side * s * (w * 0.5 + 0.06) + Vector3.UP * (h + 0.1) * 0.5, color, b)
	deco(Vector3(w + 0.24, 0.12, T + 0.1), at + Vector3.UP * (h + 0.06), color, b)


## 파밍 상자. yaw = 앞면이 볼 방향(도, 0 = +Z). chance에 못 들면 비워 둔다(난수 순서는 같게).
func loot(kind: String, x: float, z: float, yaw_deg := 0.0, chance := 1.0, y := 0.0) -> void:
	_n += 1
	var keep := rng.randf() < chance
	var cseed := rng.randi()
	if keep:
		containers.append({"id": "%s%d" % [id, _n], "kind": kind, "pos": Vector3(x, y, z), "yaw": deg_to_rad(yaw_deg), "seed": cseed})


## 바닥 판(보이기만, 밟는 면은 평평하게 고른 땅).
func slab_floor(w: float, d: float) -> void:
	box(Vector3(w, 0.06, d), Vector3(0, 0.0, 0), FLOOR, false)


## 콘크리트 밑단.
func base_band(w: float, d: float, door_w: float, h := 0.4) -> void:
	var c := Color(0.36, 0.35, 0.32)
	var seg := (w - door_w) * 0.5 - 0.1
	for s: float in [-1.0, 1.0]:
		deco(Vector3(seg, h, 0.06), Vector3(s * (door_w * 0.5 + 0.12 + seg * 0.5), h * 0.5 - 0.1, d * 0.5 + 0.02), c)
		deco(Vector3(0.06, h, d + 0.08), Vector3(s * (w * 0.5 + 0.02), h * 0.5 - 0.1, 0), c)
	deco(Vector3(w + 0.08, h, 0.06), Vector3(0, h * 0.5 - 0.1, -d * 0.5 - 0.02), c)


## 모래주머니 하나(양 끝이 조여진 납작한 자루). 정점은 mat "detail"에 모은다.
static func bag_tris(xf: Transform3D, size := Vector3(0.56, 0.2, 0.3)) -> PackedVector3Array:
	var h := size * 0.5
	var rings: Array = []
	for e: Array in [[-1.0, 0.55, 0.62], [-0.72, 0.96, 1.0], [0.72, 0.96, 1.0], [1.0, 0.55, 0.62]]:  # [자리, 높이 비율, 폭 비율]
		var pts: Array = []
		for c: Vector2 in [Vector2(1, -0.5), Vector2(1, 0.5), Vector2(0.78, 1), Vector2(-0.78, 1), Vector2(-1, 0.5), Vector2(-1, -0.5), Vector2(-0.78, -1), Vector2(0.78, -1)]:
			pts.append(xf * Vector3(e[0] * h.x, c.y * h.y * e[1], c.x * h.z * e[2]))
		rings.append(pts)
	var out := PackedVector3Array()
	var c := xf.origin
	for r in 3:
		for k in 8:
			var n := (k + 1) % 8
			BuildingGen._add_quad(out, rings[r][k], rings[r][n], rings[r + 1][n], rings[r + 1][k], c)
	for r: int in [0, 3]:
		for k in range(1, 7):
			BuildingGen._add_tri(out, rings[r][0], rings[r][k], rings[r][k + 1], c)
	return out


## 모래주머니 담: at에서 dir 방향으로 length만큼, rows줄. 충돌은 상자 하나.
func sandbags(at: Vector3, yaw: float, length: float, rows := 4) -> void:
	var b := Basis(Vector3.UP, yaw)
	var n := maxi(1, int(round(length / 0.52)))
	for r in rows:
		var odd := r % 2
		for i in n + odd:
			var u := (i - (n + odd - 1) * 0.5) * 0.52
			var jitter := Basis(Vector3.UP, rng.randf_range(-0.09, 0.09))
			var p := at + b * Vector3(u, 0.1 + r * 0.19, rng.randf_range(-0.025, 0.025))
			tris.append([DETAIL, bag_tris(Transform3D(b * jitter, p), Vector3(0.55, 0.205, 0.38)), BAG.darkened(rng.randf_range(0.0, 0.22))])
	boxes.append({"size": Vector3(length + 0.2, rows * 0.19 + 0.1, 0.36), "xform": Transform3D(b, at + Vector3.UP * (rows * 0.095)), "mat": DETAIL, "color": BAG.darkened(0.35), "collide": true, "nav": true, "hidden": true})


# ---------------------------------------------------------------- 건물
# 방에 들어가는 하나뿐인 문은 너비 2m 이상: 시설이 비스듬히 놓이면 그보다 좁은 문은 좀비 길찾기에서 막힌다.

## 초소: 정문 옆 작은 방. 세 면이 창.
func _guardhouse() -> void:
	var w := 3.4
	var d := 3.0
	var h := 2.7
	slab_floor(w - 0.3, d - 0.3)
	wall(Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, [[-1.1, 1.1, 1.0, 2.1]], PLASTER)
	wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [[-1.0, 1.0, 0.0, 2.2]], PLASTER)
	for s: float in [-1.0, 1.0]:
		wall(Vector3(s * (w * 0.5 - T * 0.5), 0, 0), false, d - 2.0 * T, h, [[-0.8, 0.8, 1.0, 2.1]], PLASTER)
		window_trim(Vector3(s * (w * 0.5 - T * 0.5), 1.55, 0), Vector3(s, 0, 0), 1.6, 1.1)
	window_trim(Vector3(0, 1.55, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 2.2, 1.1)
	door_trim(Vector3(0, 0, -d * 0.5 + T * 0.5), Vector3(0, 0, -1), 2.0, 2.2)
	box(Vector3(w + 0.7, 0.16, d + 0.7), Vector3(0, h + 0.08, 0), METAL)
	deco(Vector3(w + 0.74, 0.1, d + 0.74), Vector3(0, h + 0.02, 0), OLIVE_DARK)
	box(Vector3(1.7, 0.06, 0.5), Vector3(-0.4, 0.82, d * 0.5 - T - 0.28), DETAIL, true, WOOD)
	for x: float in [-1.15, 0.35]:
		deco(Vector3(0.06, 0.8, 0.4), Vector3(x, 0.4, d * 0.5 - T - 0.28), WOOD.darkened(0.2))
	loot("army_locker", 1.1, 0.95, 180.0, 0.8)


## 막사: 이층 침대가 늘어선 긴 방. 앞 가운데 문과 옆문.
func _barracks() -> void:
	var w := 18.0
	var d := 8.0
	var h := 3.0
	slab_floor(w - 0.3, d - 0.3)
	var front: Array = [[-1.0, 1.0, 0.0, 2.3]]
	var back: Array = []
	for x: float in [-7.0, -4.2, 4.2, 7.0]:
		front.append([x - 0.6, x + 0.6, 1.1, 2.1])
		window_trim(Vector3(x, 1.6, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 1.2, 1.0)
	for x: float in [-7.0, -3.5, 0.0, 3.5, 7.0]:
		back.append([x - 0.6, x + 0.6, 1.1, 2.1])
		window_trim(Vector3(x, 1.6, -d * 0.5 + T * 0.5), Vector3(0, 0, -1), 1.2, 1.0)
	wall(Vector3(0, 0, d * 0.5 - T * 0.5), true, w, h, front, PLASTER)
	wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, back, PLASTER)
	wall(Vector3(-w * 0.5 + T * 0.5, 0, 0), false, d - 2.0 * T, h, [], PLASTER)
	wall(Vector3(w * 0.5 - T * 0.5, 0, 0), false, d - 2.0 * T, h, [[-0.75, 0.75, 0.0, 2.2]], PLASTER)
	door_trim(Vector3(0, 0, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 2.0, 2.3)
	door_trim(Vector3(w * 0.5 - T * 0.5, 0, 0), Vector3(1, 0, 0), 1.5, 2.2)
	base_band(w, d, 1.8)
	_gable_roof(w, d, h, 17.0, METAL, PLASTER)
	# 침대: 앞뒤 벽에 붙여 가운데 통로를 비운다(몇 개는 넘어지거나 빠짐)
	for x: float in [-7.9, -5.6, -3.3, 3.3, 5.6]:
		for s: float in [-1.0, 1.0]:
			var roll := rng.randf()
			if roll < 0.16:
				continue
			_bunk(Vector3(x, 0, s * (d * 0.5 - T - 1.12)), roll > 0.86)
	for x: float in [-6.75, -4.45, 4.45]:
		loot("army_locker", x, -d * 0.5 + T + 0.3, 0.0, 0.85)
		loot("army_locker", x, d * 0.5 - T - 0.3, 180.0, 0.6)
	loot("ammo_crate", 1.6, -d * 0.5 + T + 0.4, 0.0, 0.5)
	loot("med_crate", -1.7, -d * 0.5 + T + 0.5, 8.0, 0.35)


func _bunk(at: Vector3, broken: bool) -> void:
	var tilt := Basis(Vector3.BACK, 0.0 if not broken else 0.22)
	for s: float in [-1.0, 1.0]:
		for e: float in [-1.0, 1.0]:
			deco(Vector3(0.06, 1.7, 0.06), at + Vector3(s * 0.44, 0.85, e * 0.96), FRAMECOL)
	boxes.append({"size": Vector3(0.94, 0.5, 2.0), "xform": Transform3D(Basis(), at + Vector3.UP * 0.25), "mat": DETAIL, "color": FRAMECOL, "collide": true, "nav": true, "hidden": true})
	for y: float in [0.38, 1.36]:
		var b := tilt if y > 1.0 else Basis()
		box(Vector3(0.9, 0.05, 1.96), at + Vector3.UP * y, DETAIL, y > 1.0, FRAMECOL, b)
		if rng.randf() < 0.8:
			deco(Vector3(0.84, 0.13, 1.8), at + b * Vector3(0, 0.09, 0) + Vector3.UP * y, MATTRESS.darkened(rng.randf_range(0.0, 0.3)), b)
		if rng.randf() < 0.55:
			deco(Vector3(0.88, 0.05, 1.05), at + b * Vector3(0, 0.17, 0.35) + Vector3.UP * y, OLIVE.darkened(rng.randf_range(0.0, 0.2)), b)


const FRAMECOL := Color(0.29, 0.31, 0.3)


## 박공지붕(완만한 물매)과 처마 끝판.
func _gable_roof(w: float, d: float, h: float, pitch_deg: float, mat: String, gable_mat: String) -> void:
	var a := deg_to_rad(pitch_deg)
	var over := 0.45
	var run := d * 0.5 + over
	var length := run / cos(a)
	var ridge := h + d * 0.5 * tan(a)
	for s: float in [-1.0, 1.0]:
		var basis := Basis(Vector3.RIGHT, a * s)
		var mid := Vector3(0, (h - over * tan(a) + ridge) * 0.5, s * run * 0.5) + basis * Vector3(0, 0.06, 0)
		boxes.append({"size": Vector3(w + 0.7, 0.12, length), "xform": Transform3D(basis, mid), "mat": mat, "color": Color.WHITE, "collide": true, "nav": false})
		deco(Vector3(w + 0.74, 0.18, 0.05), Vector3(0, h - over * tan(a) + 0.04, s * run), OLIVE_DARK)
		var x := s * (w * 0.5 - T * 0.5)
		prisms.append({"tri": [Vector2(-d * 0.5, h), Vector2(d * 0.5, h), Vector2(0, ridge)], "x0": x - T * 0.5, "x1": x + T * 0.5, "mat": gable_mat})
	deco(Vector3(w + 0.72, 0.1, 0.3), Vector3(0, ridge + 0.13, 0), OLIVE_DARK)


## 무기고: 두꺼운 콘크리트 벽, 창 없이 높은 환기 틈만. 앞 셔터는 비상 발전기를 돌려야 열린다.
func _armory() -> void:
	var w := 11.0
	var d := 8.0
	var h := 3.4
	var thick := 0.42
	slab_floor(w - 0.6, d - 0.6)
	wall(Vector3(0, 0, d * 0.5 - thick * 0.5), true, w, h, [[-1.4, 1.4, 0.0, 2.6]], CONCRETE, thick)
	wall(Vector3(0, 0, -d * 0.5 + thick * 0.5), true, w, h, [[-3.6, -2.4, 2.65, 2.95], [2.4, 3.6, 2.65, 2.95]], CONCRETE, thick)
	for s: float in [-1.0, 1.0]:
		wall(Vector3(s * (w * 0.5 - thick * 0.5), 0, 0), false, d - 2.0 * thick, h, [], CONCRETE, thick)
		# 벽 버팀 기둥
		for z: float in [-2.6, 0.0, 2.6]:
			box(Vector3(0.35, h - 0.5, 0.5), Vector3(s * (w * 0.5 + 0.16), (h - 0.5) * 0.5 - 0.15, z), CONCRETE)
	box(Vector3(w + 0.5, 0.35, d + 0.5), Vector3(0, h + 0.175, 0), CONCRETE)
	for s: float in [-1.0, 1.0]:
		box(Vector3(w + 0.5, 0.5, 0.25), Vector3(0, h + 0.6, s * (d * 0.5 + 0.125)), CONCRETE)
		box(Vector3(0.25, 0.5, d), Vector3(s * (w * 0.5 + 0.125), h + 0.6, 0), CONCRETE)
	# 셔터 둘레: 강철 틀과 노란·검은 빗금
	var zf := d * 0.5
	for s: float in [-1.0, 1.0]:
		box(Vector3(0.24, 2.9, 0.3), Vector3(s * 1.52, 1.35, zf + 0.1), FRAME)
		for k in 7:
			deco(Vector3(0.2, 0.2, 0.02), Vector3(s * 1.52, 0.3 + k * 0.38, zf + 0.262), YELLOW if k % 2 == 0 else DARK, Basis(Vector3.BACK, 0.4))
	box(Vector3(3.4, 0.5, 0.5), Vector3(0, 2.86, zf + 0.12), FRAME)
	deco(Vector3(2.4, 0.42, 0.04), Vector3(0, 3.02 + 0.42, zf + 0.02), OLIVE_DARK)
	for x: float in [-0.75, -0.25, 0.25, 0.75]:
		deco(Vector3(0.3, 0.12, 0.02), Vector3(x, 3.44, zf + 0.05), WHITE)
	nodes.append({"kind": "shutter", "pos": Vector3(0, 0, zf - thick * 0.5), "size": Vector3(2.8, 2.62, 0.1)})
	# 안: 벽을 따라 무기 거치대, 가운데 탄약 상자 더미
	for x: float in [-3.6, -1.2, 1.2, 3.6]:
		loot("weapon_rack", x, -d * 0.5 + thick + 0.3, 0.0, 1.0 if absf(x) < 2.0 else 0.6)
	loot("weapon_rack", -w * 0.5 + thick + 0.3, -0.6, 90.0, 0.7)
	loot("ammo_crate", 4.3, -1.2, -90.0)
	loot("ammo_crate", 4.3, 0.2, -90.0)
	loot("ammo_crate", 4.3, 1.6, -90.0, 0.7)
	loot("army_locker", -4.55, 2.3, 90.0)
	box(Vector3(2.4, 0.08, 1.0), Vector3(-0.2, 0.92, -0.4), STEEL)
	for x: float in [-1.25, 0.85]:
		box(Vector3(0.1, 0.9, 0.9), Vector3(x, 0.45, -0.4), FRAME)
	loot("ammo_crate", -0.5, -0.4, 12.0, 0.8, 0.97)


## 지휘소: 두 층. 뒤쪽 벽을 따라 계단, 옥상 난간과 안테나.
func _command() -> void:
	var w := 13.0
	var d := 9.0
	var h := 3.2
	var fl := 0.25  # 층 바닥 두께
	var y2 := h + fl
	slab_floor(w - 0.3, d - 0.3)
	for k in 2:
		var y := y2 * k
		var front: Array = [[-0.95, 0.95, 0.0, 2.35]] if k == 0 else [[-0.9, 0.9, 1.0, 2.2]]
		if k == 1:
			window_trim(Vector3(0, y + 1.6, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 1.8, 1.2)
		for x: float in [-4.6, -2.6, 2.6, 4.6]:
			front.append([x - 0.6, x + 0.6, 1.0, 2.2])
			window_trim(Vector3(x, y + 1.6, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 1.2, 1.2, k == 0)
		wall(Vector3(0, y, d * 0.5 - T * 0.5), true, w, h, front, PLASTER)
		var back: Array = [[3.3, 4.7, 1.0, 2.2]]
		window_trim(Vector3(4.0, y + 1.6, -d * 0.5 + T * 0.5), Vector3(0, 0, -1), 1.4, 1.2, k == 0)
		wall(Vector3(0, y, -d * 0.5 + T * 0.5), true, w, h, back, PLASTER)
		for s: float in [-1.0, 1.0]:
			var open: Array = [[0.6, 2.2, 1.0, 2.2]]
			window_trim(Vector3(s * (w * 0.5 - T * 0.5), y + 1.6, 1.4), Vector3(s, 0, 0), 1.6, 1.2, k == 0)
			wall(Vector3(s * (w * 0.5 - T * 0.5), y, 0), false, d - 2.0 * T, h, open, PLASTER)
	door_trim(Vector3(0, 0, d * 0.5 - T * 0.5), Vector3(0, 0, 1), 1.9, 2.35)
	base_band(w, d, 1.9)
	for s: float in [-1.0, 1.0]:  # 층 사이 띠(바깥 면에만)
		deco(Vector3(w + 0.1, 0.3, 0.06), Vector3(0, h + 0.12, s * (d * 0.5 + 0.02)), OLIVE_DARK)
		deco(Vector3(0.06, 0.3, d + 0.1), Vector3(s * (w * 0.5 + 0.02), h + 0.12, 0), OLIVE_DARK)
	# 현관 덮개
	box(Vector3(3.2, 0.14, 1.5), Vector3(0, 2.75, d * 0.5 + 0.75), CONCRETE)
	for s: float in [-1.0, 1.0]:
		box(Vector3(0.16, 2.9, 0.16), Vector3(s * 1.4, 1.3, d * 0.5 + 1.35), FRAME)
	# 계단: 왼쪽에서 오른쪽으로 올라간다(뒤 벽에 붙음). 위층 바닥은 그 자리만 비운다
	var steps := 13
	var rise := y2 / steps
	var run := 0.31
	const STAIR_W := 1.9  # 좀비(반지름 0.5)가 어느 방향으로 놓여도 지나갈 폭
	var sx0 := -w * 0.5 + T + 1.6
	var sz := -d * 0.5 + T + STAIR_W * 0.5
	for i in steps:
		var top := rise * (i + 1)
		box(Vector3(run + 0.02, top if i < 3 else rise * 2.2, STAIR_W), Vector3(sx0 + run * (i + 0.5), top - (top if i < 3 else rise * 2.2) * 0.5, sz), CONCRETE)
	var hx0 := sx0 + run * 1.0
	var hx1 := sx0 + run * steps
	var hz1 := sz + STAIR_W * 0.5 + 0.1
	var iw := w - 2.0 * T
	var id2 := d - 2.0 * T
	var xl := -iw * 0.5
	var xr := iw * 0.5
	var zb := -id2 * 0.5
	var zf := id2 * 0.5
	_slab(xl, hx0, zb, hz1, h, fl, CONCRETE)
	_slab(hx1, xr, zb, hz1, h, fl, CONCRETE)
	_slab(xl, xr, hz1, zf, h, fl, CONCRETE)
	# 계단 구멍 난간
	box(Vector3(hx1 - hx0, 0.06, 0.06), Vector3((hx0 + hx1) * 0.5, y2 + 1.0, hz1 + 0.05), DETAIL, true, FRAMECOL)
	boxes.append({"size": Vector3(hx1 - hx0, 1.0, 0.08), "xform": Transform3D(Basis(), Vector3((hx0 + hx1) * 0.5, y2 + 0.5, hz1 + 0.05)), "mat": DETAIL, "color": FRAMECOL, "collide": true, "nav": true, "hidden": true})
	box(Vector3(0.06, 1.0, hz1 - zb), Vector3(hx0 - 0.05, y2 + 0.5, (zb + hz1) * 0.5), DETAIL, true, FRAMECOL)
	var posts := 7
	for i in posts + 1:
		deco(Vector3(0.05, 1.0, 0.05), Vector3(lerpf(hx0, hx1, i / float(posts)), y2 + 0.5, hz1 + 0.05), FRAMECOL)
	# 옥상
	box(Vector3(w + 0.4, 0.25, d + 0.4), Vector3(0, y2 + h + 0.125, 0), CONCRETE)
	for s: float in [-1.0, 1.0]:
		deco(Vector3(w + 0.4, 0.55, 0.18), Vector3(0, y2 + h + 0.5, s * (d * 0.5 + 0.11)), OLIVE_DARK)
		deco(Vector3(0.18, 0.55, d + 0.2), Vector3(s * (w * 0.5 + 0.11), y2 + h + 0.5, 0), OLIVE_DARK)
	var roof_y := y2 + h + 0.25
	deco(Vector3(1.6, 0.9, 1.1), Vector3(-3.6, roof_y + 0.45, -2.0), Color(0.45, 0.46, 0.44))
	for e: Array in [[3.4, -2.2, 4.4], [4.3, -1.4, 3.2]]:
		deco(Vector3(0.07, e[2], 0.07), Vector3(e[0], roof_y + e[2] * 0.5, e[1]), DARK)
		for k in 3:
			deco(Vector3(0.9 - k * 0.2, 0.04, 0.04), Vector3(e[0], roof_y + e[2] - 0.3 - k * 0.45, e[1]), DARK)
	# 1층: 상황판·책상·서류함
	_desk(Vector3(3.4, 0, 0.4), 0.0)
	_desk(Vector3(3.4, 0, -1.7), 0.0)
	_desk(Vector3(-3.6, 0, 1.6), PI * 0.5)
	loot("file_cabinet", 6.0, 3.2, -90.0)
	loot("file_cabinet", 6.0, -0.6, -90.0, 0.8)
	loot("file_cabinet", 1.2, zb + 0.35, 0.0, 0.8)
	loot("medcabinet", xl + 0.2, 0.0, 90.0, 0.7)
	loot("army_locker", -1.9, zf - 0.35, 180.0, 0.7)
	# 2층: 작전 지도 탁자, 무전 책상
	box(Vector3(2.8, 0.1, 1.6), Vector3(0.6, y2 + 0.86, 1.4), DETAIL, true, WOOD)
	deco(Vector3(2.3, 0.02, 1.2), Vector3(0.6, y2 + 0.92, 1.4), Color(0.66, 0.62, 0.47))
	deco(Vector3(0.9, 0.022, 0.5), Vector3(0.2, y2 + 0.921, 1.3), Color(0.38, 0.45, 0.3), Basis(Vector3.UP, 0.4))
	for x: float in [-0.65, 1.85]:
		box(Vector3(0.1, 0.8, 1.4), Vector3(x, y2 + 0.41, 1.4), DETAIL, true, WOOD.darkened(0.2))
	_desk(Vector3(4.4, y2, -2.6), 0.0)
	deco(Vector3(0.9, 0.42, 0.38), Vector3(4.1, y2 + 1.0, -2.75), OLIVE_DARK)
	for k in 3:
		deco(Vector3(0.09, 0.09, 0.02), Vector3(3.85 + k * 0.22, y2 + 1.06, -2.55), YELLOW.darkened(0.2))
	loot("file_cabinet", 6.0, 0.0, -90.0, 0.9, y2)
	loot("command_safe", 5.7, 3.3, 180.0, 1.0, y2)
	loot("army_locker", -3.0, zf - 0.35, 180.0, 0.9, y2)
	loot("ammo_crate", -5.0, 2.2, 90.0, 0.6, y2)


## 층 바닥 한 조각(x0~x1, z0~z1, 아랫면 y).
func _slab(x0: float, x1: float, z0: float, z1: float, y: float, thick: float, mat: String) -> void:
	box(Vector3(x1 - x0, thick, z1 - z0), Vector3((x0 + x1) * 0.5, y + thick * 0.5, (z0 + z1) * 0.5), mat)


func _desk(at: Vector3, yaw: float) -> void:
	var b := Basis(Vector3.UP, yaw)
	box(Vector3(1.6, 0.06, 0.75), at + Vector3.UP * 0.76, DETAIL, true, WOOD, b)
	for s: float in [-1.0, 1.0]:
		box(Vector3(0.38, 0.72, 0.68), at + b * Vector3(s * 0.58, 0.36, 0), DETAIL, true, WOOD.darkened(0.18), b)
	if rng.randf() < 0.7:
		deco(Vector3(0.3, 0.02, 0.22), at + b * Vector3(rng.randf_range(-0.4, 0.4), 0.8, 0.1), WHITE, b * Basis(Vector3.UP, rng.randf_range(-0.6, 0.6)))
	if rng.randf() < 0.6:  # 넘어진 의자
		var p := at + b * Vector3(rng.randf_range(-0.5, 0.5), 0.22, 0.9)
		var q := Basis(Vector3.UP, rng.randf() * TAU) * Basis(Vector3.RIGHT, PI * 0.5)
		deco(Vector3(0.42, 0.05, 0.42), p, OLIVE, q)
		deco(Vector3(0.42, 0.5, 0.05), p + q * Vector3(0, 0.28, -0.2), OLIVE, q)


## 망루: 네 기둥 위의 초소. 사다리로 올라간다.
func _tower() -> void:
	var top := TOWER_TOP
	var half := 1.75
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			box(Vector3(0.24, top + 0.3, 0.24), Vector3(sx * (half - 0.15), top * 0.5 - 0.25, sz * (half - 0.15)), FRAME)
			box(Vector3(0.14, 2.3, 0.14), Vector3(sx * (half - 0.12), top + 1.15, sz * (half - 0.12)), FRAME, false)
	# 비스듬한 버팀대
	var span := (half - 0.15) * 2.0
	for k in 2:
		var y0 := 0.5 + k * 2.35
		var ln := Vector2(span, 2.1).length()
		var a := atan2(2.1, span)
		for s: float in [-1.0, 1.0]:
			for e: float in [-1.0, 1.0]:
				if s > 0.0:
					continue  # 사다리가 있는 앞쪽(+Z)은 비워 둔다
				deco(Vector3(ln, 0.09, 0.07), Vector3(0, y0 + 1.05, s * (half - 0.15)), FRAMECOL, Basis(Vector3.BACK, a * e))
			for e: float in [-1.0, 1.0]:
				deco(Vector3(0.07, 0.09, ln), Vector3(s * (half - 0.15), y0 + 1.05, 0), FRAMECOL, Basis(Vector3.RIGHT, a * e))
	# 바닥(사다리 구멍을 비움). 구멍 가운데 = (0, HOLE_Z)
	var hh := PieceShapes.HATCH_HOLE * 0.5
	var z0 := TOWER_HOLE_Z - hh
	var z1 := TOWER_HOLE_Z + hh
	_slab(-half, half, -half, z0, top - 0.16, 0.16, "planks")
	_slab(-half, half, z1, half, top - 0.16, 0.16, "planks")
	_slab(-half, -hh, z0, z1, top - 0.16, 0.16, "planks")
	_slab(hh, half, z0, z1, top - 0.16, 0.16, "planks")
	# 허리벽과 지붕
	for s: float in [-1.0, 1.0]:
		box(Vector3(half * 2.0, 1.0, 0.09), Vector3(0, top + 0.5, s * (half - 0.05)), METAL)
		box(Vector3(0.09, 1.0, half * 2.0), Vector3(s * (half - 0.05), top + 0.5, 0), METAL)
		deco(Vector3(half * 2.0 + 0.06, 0.08, 0.16), Vector3(0, top + 1.02, s * (half - 0.05)), OLIVE_DARK)
		deco(Vector3(0.16, 0.08, half * 2.0 + 0.06), Vector3(s * (half - 0.05), top + 1.02, 0), OLIVE_DARK)
	for s: float in [-1.0, 1.0]:
		var b := Basis(Vector3.RIGHT, 0.32 * s)
		boxes.append({"size": Vector3(half * 2.0 + 0.8, 0.08, half + 0.55), "xform": Transform3D(b, Vector3(0, top + 2.55, s * (half * 0.5 + 0.16))), "mat": METAL, "color": Color.WHITE, "collide": true, "nav": false})
	# 탐조등
	deco(Vector3(0.36, 0.36, 0.3), Vector3(half - 0.4, top + 1.24, -half + 0.1), DARK, Basis(Vector3.UP, -0.5) * Basis(Vector3.RIGHT, 0.35))
	deco(Vector3(0.28, 0.28, 0.02), Vector3(half - 0.33, top + 1.18, -half - 0.05), WHITE, Basis(Vector3.UP, -0.5) * Basis(Vector3.RIGHT, 0.35))
	nodes.append({"kind": "ladder", "pos": Vector3(0, top, TOWER_HOLE_Z), "height": top})
	loot("ammo_crate", -0.9, -1.25, 0.0, 0.9, top)
	loot("army_locker", 1.3, -1.35, 0.0, 0.35, top)


const TOWER_TOP := 5.4
const TOWER_HOLE_Z := 0.95


## 정비고: 앞이 트인 큰 지붕. 칸 사이 기둥, 뒤쪽 작업대.
func _motor_pool() -> void:
	var w := 18.0
	var d := 9.5
	var h := 4.4
	slab_floor(w, d)
	wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [[-7.6, -5.6, 2.2, 3.2], [-1.0, 1.0, 2.2, 3.2], [5.6, 7.6, 2.2, 3.2]], CONCRETE)
	for s: float in [-1.0, 1.0]:
		wall(Vector3(s * (w * 0.5 - T * 0.5), 0, 0), false, d - T, h, [[-3.4, -2.0, 0.0, 2.3]] if s > 0.0 else [], CONCRETE)
	for x: float in [-3.0, 3.0]:
		box(Vector3(0.35, h, 0.35), Vector3(x, h * 0.5 - 0.1, d * 0.5 - 0.25), FRAME)
		for k in 5:
			deco(Vector3(0.37, 0.16, 0.37), Vector3(x, 0.3 + k * 0.32, d * 0.5 - 0.25), YELLOW if k % 2 == 0 else DARK)
	box(Vector3(w + 0.8, 0.22, d + 1.2), Vector3(0, h + 0.11, 0.3), METAL)
	box(Vector3(w, 0.45, 0.3), Vector3(0, h - 0.22, d * 0.5 - 0.25), FRAME)
	deco(Vector3(w + 0.84, 0.3, 0.06), Vector3(0, h + 0.1, d * 0.5 + 0.92), OLIVE_DARK)
	# 정비 도구와 리프트
	box(Vector3(3.2, 0.1, 0.8), Vector3(6.4, 0.9, -d * 0.5 + 0.7), STEEL)
	for x: float in [5.0, 7.8]:
		box(Vector3(0.12, 0.88, 0.7), Vector3(x, 0.44, -d * 0.5 + 0.7), FRAME)
	deco(Vector3(3.2, 0.9, 0.05), Vector3(6.4, 1.6, -d * 0.5 + T + 0.03), WOOD.darkened(0.3))
	for k in 6:
		deco(Vector3(0.07, 0.35, 0.04), Vector3(5.2 + k * 0.48, 1.6 + rng.randf_range(-0.12, 0.12), -d * 0.5 + T + 0.08), FRAMECOL)
	loot("toolbox", 6.0, -d * 0.5 + 0.7, 0.0, 1.0, 0.95)
	loot("toolbox", -8.2, -3.6, 90.0)
	loot("crate", 0.0, -d * 0.5 + 0.9, 6.0)
	loot("crate", 1.3, -d * 0.5 + 0.9, -4.0, 0.7)
	loot("toolbox", 8.2, 1.4, -90.0, 0.7)


## 의무 천막: 천 지붕, 침상, 의무 상자.
func _med_tent() -> void:
	var w := 7.4
	var d := 5.2
	var side_h := 1.55
	var ridge := 2.9
	box(Vector3(w - 0.2, 0.05, d - 0.2), Vector3.ZERO, DETAIL, false, Color(0.34, 0.35, 0.28))
	var a := atan2(ridge - side_h, d * 0.5)
	var ln := Vector2(d * 0.5 + 0.25, (ridge - side_h) * (1.0 + 0.5 / d)).length()
	for s: float in [-1.0, 1.0]:
		var b := Basis(Vector3.RIGHT, a * s)
		boxes.append({"size": Vector3(w, 0.05, ln), "xform": Transform3D(b, Vector3(0, (side_h + ridge) * 0.5 - 0.04, s * (d * 0.25 + 0.06))), "mat": DETAIL, "color": CANVAS, "collide": true, "nav": false})
		box(Vector3(w, side_h, 0.05), Vector3(0, side_h * 0.5, s * d * 0.5), DETAIL, true, CANVAS.darkened(0.08))
		# 흰 바탕 붉은 십자
		var out := b * Vector3.UP
		var c := Vector3(0, (side_h + ridge) * 0.5, s * d * 0.25) + out * 0.03
		deco(Vector3(1.3, 0.012, 1.3), c, WHITE, b)
		deco(Vector3(0.95, 0.02, 0.28), c + out * 0.002, Color(0.6, 0.13, 0.1), b)
		deco(Vector3(0.28, 0.02, 0.95), c + out * 0.002, Color(0.6, 0.13, 0.1), b)
	# 막힌 뒤쪽 끝(-X)과 반쯤 걷힌 앞쪽(+X)
	box(Vector3(0.05, side_h, d), Vector3(-w * 0.5, side_h * 0.5, 0), DETAIL, true, CANVAS.darkened(0.14))
	tris.append([DETAIL, BuildingGen.prism_tris([Vector2(-d * 0.5, side_h), Vector2(d * 0.5, side_h), Vector2(0, ridge)], -w * 0.5 - 0.025, -w * 0.5 + 0.025), CANVAS.darkened(0.14)])
	for s: float in [-1.0, 1.0]:
		box(Vector3(0.05, side_h, 1.35), Vector3(w * 0.5, side_h * 0.5, s * (d * 0.5 - 0.68)), DETAIL, true, CANVAS.darkened(0.14))
	for x: float in [-w * 0.5 + 0.1, 0.0, w * 0.5 - 0.1]:
		deco(Vector3(0.07, ridge, 0.07), Vector3(x, ridge * 0.5 - 0.05, 0), WOOD)
	# 말뚝과 줄
	for s: float in [-1.0, 1.0]:
		for x: float in [-w * 0.5, 0.0, w * 0.5]:
			var p0 := Vector3(x, side_h, s * d * 0.5)
			var p1 := Vector3(x, 0.0, s * (d * 0.5 + 1.1))
			deco(Vector3(0.02, 0.02, p0.distance_to(p1)), (p0 + p1) * 0.5, WHITE.darkened(0.3), Basis.looking_at(p1 - p0, Vector3.RIGHT))
	for x: float in [-2.3, -0.3]:
		box(Vector3(1.9, 0.07, 0.75), Vector3(x, 0.45, -1.9), DETAIL, true, MATTRESS)
		deco(Vector3(1.8, 0.4, 0.05), Vector3(x, 0.22, -1.6), FRAMECOL)
		if rng.randf() < 0.6:
			deco(Vector3(0.7, 0.02, 0.5), Vector3(x + 0.2, 0.49, -1.9), Color(0.36, 0.08, 0.07), Basis(Vector3.UP, rng.randf() * 0.8))
	loot("med_crate", 2.4, -1.9, 0.0)
	loot("med_crate", -2.9, 1.9, 180.0, 0.75)
	loot("medcabinet", -0.8, 2.3, 180.0, 0.7)


## 비상 발전기: 지붕만 있는 기계실. 고쳐서 돌리면 무기고 셔터가 열린다.
func _generator() -> void:
	var w := 5.0
	var d := 3.8
	var h := 2.7
	slab_floor(w, d)
	wall(Vector3(0, 0, -d * 0.5 + T * 0.5), true, w, h, [], CONCRETE)
	wall(Vector3(-w * 0.5 + T * 0.5, 0, 0), false, d - 2.0 * T, h, [], CONCRETE)
	for x: float in [-w * 0.5 + 0.15, w * 0.5 - 0.15]:
		box(Vector3(0.18, h, 0.18), Vector3(x, h * 0.5 - 0.1, d * 0.5 - 0.15), FRAME)
	box(Vector3(w + 0.6, 0.14, d + 0.6), Vector3(0, h + 0.07, 0), METAL)
	nodes.append({"kind": "generator", "pos": Vector3(-0.4, 0, -0.55)})
	# 연료통과 전선
	for x: float in [1.6, 2.1]:
		for k in 1 + int(x < 2.0):
			var c := Vector3(x, 0.45 + k * 0.92, -1.25)
			deco(Vector3(0.44, 0.88, 0.44), c, RUST if x < 2.0 else OLIVE)
			deco(Vector3(0.44, 0.88, 0.44), c, RUST if x < 2.0 else OLIVE, Basis(Vector3.UP, PI * 0.25))
	boxes.append({"size": Vector3(1.0, 1.8, 0.5), "xform": Transform3D(Basis(), Vector3(1.85, 0.9, -1.25)), "mat": DETAIL, "color": RUST, "collide": true, "nav": true, "hidden": true})
	deco(Vector3(0.06, 2.3, 0.06), Vector3(-1.9, 1.35, -d * 0.5 + T + 0.05), DARK)
	box(Vector3(0.6, 0.8, 0.22), Vector3(-1.9, 1.35, -d * 0.5 + T + 0.12), STEEL, false)
	loot("toolbox", 1.7, 0.9, -90.0, 0.8)


## 통신탑: 멀리서도 보이는 격자 철탑(높이 24m). 꼭대기 붉은 등.
func _radio_mast() -> void:
	var h := 24.0
	var seg := 8
	var r0 := 0.95
	var r1 := 0.28
	box(Vector3(2.6, 0.5, 2.6), Vector3(0, 0.05, 0), CONCRETE)
	for k in seg:
		var ya := h * k / seg + 0.3
		var yb := h * (k + 1) / seg + 0.3
		var ra := lerpf(r0, r1, k / float(seg))
		var rb := lerpf(r0, r1, (k + 1) / float(seg))
		for i in 4:
			var a := TAU * i / 4.0 + PI * 0.25
			var b := a + PI * 0.5
			var pa := Vector3(cos(a) * ra, ya, sin(a) * ra)
			var pb := Vector3(cos(a) * rb, yb, sin(a) * rb)
			var qa := Vector3(cos(b) * ra, ya, sin(b) * ra)
			var qb := Vector3(cos(b) * rb, yb, sin(b) * rb)
			_beam(pa, pb, 0.1, FRAMECOL)
			_beam(pa, qb, 0.05, FRAMECOL)
			_beam(pb, qb, 0.05, RUST if k % 2 == 0 else FRAMECOL)
	boxes.append({"size": Vector3(1.4, 6.0, 1.4), "xform": Transform3D(Basis(), Vector3(0, 3.2, 0)), "mat": DETAIL, "color": FRAMECOL, "collide": true, "nav": true, "hidden": true})
	deco(Vector3(0.06, 3.0, 0.06), Vector3(0, h + 1.8, 0), WHITE)
	for e: Array in [[17.0, 0.3], [19.5, 2.3], [21.0, 4.2]]:
		var b := Basis(Vector3.UP, e[1])
		deco(Vector3(1.1, 1.1, 0.12), Vector3(0, e[0], 0) + b * Vector3(0, 0, 0.75), WHITE.darkened(0.15), b)
		deco(Vector3(0.7, 0.7, 0.14), Vector3(0, e[0], 0) + b * Vector3(0, 0, 0.76), WHITE.darkened(0.3), b * Basis(Vector3.BACK, PI * 0.25))
	nodes.append({"kind": "beacon", "pos": Vector3(0, h + 3.35, 0)})


func _beam(a: Vector3, b: Vector3, thick: float, color: Color) -> void:
	var dir := (b - a).normalized()
	var up := Vector3.RIGHT if absf(dir.y) > 0.9 else Vector3.UP
	deco(Vector3(thick, thick, a.distance_to(b)), (a + b) * 0.5, color, Basis.looking_at(dir, up))
