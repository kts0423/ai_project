## 놓을 자리 고르기: 맞물리는 곳·땅 높이·겹침·받침과 안정도를 본다.
class_name PiecePlacer
extends RefCounted

var bs: BuildingSystem

const MATCH_POS := 0.06
const MATCH_ANGLE := 0.05
const QUERY_MASK := 1 | 4 | 8 | 16
const GROUND_MASK := 1
## 겨눈 곳에서 이만큼 안에 있는 자리로 달라붙는다(m)
const SNAP_DISTANCE := 2.2
## 가장 가까운 자리가 차 있으면, 이만큼 더 먼 빈 자리까지는 대신 고른다(m)
const SNAP_SLACK := 0.5
const SNAP_SLACK_DECK := 1.5  # 토대·바닥은 대표 점이 판 가운데라 더 멀다
const SNAP_REACH := 6.5
## 허공을 겨눌 때 토대를 놓을 거리와, 땅에서 띄울 수 있는 높이(m)
const FREE_DISTANCE := 4.5
const MAX_LIFT := 1.6
## 선착장: 수면에서 판 윗면까지의 높이와, 이보다 낮게는 이어 붙일 수 없는 높이, 기둥이 닿을 수 있는 깊이(m)
const PIER_OVER := 0.6
const PIER_LOW := 0.5
const PIER_DEPTH := 9.0
const MAX_FOUNDATION_DEPTH := 4.0
## 외곽 담: 한 칸 안의 땅 높이 차이가 이보다 크면 못 세운다. 담은 가장 낮은 땅까지 묻히고, 가장 높은 땅 위로도 3.6m 넘게 솟는다(m)
const OUTER_SLOPE := 2.3
const OUTER_LIFT := 1.3  # 담의 기준 높이가 가장 낮은 땅보다 높을 수 있는 만큼
const OUTER_SINK := 1.1  # 가장 높은 땅보다 낮을 수 있는 만큼
const GATE_SLOPE := 0.7  # 대문은 문짝이 도는 자리까지 이만큼은 평평해야 한다
const OUTER_REACH := 5.0  # 겨눈 곳에서 이 안에 있는 담 끝에 이어 붙인다
const HANG_GAP := 0.4  # 벽에 걸 때 이만큼 앞에서 벽을 더듬는다
## 물이 이보다 깊은 곳에는 토대·기계를 놓을 수 없다(m)
const MAX_BUILD_WATER := 1.2


func _init(o: BuildingSystem) -> void:
	bs = o


## 배치 판정. aim = 레이캐스트 결과(collider, position, normal)에 시선(from, dir)을 더한 것. 맞은 것이 없으면 시선만.
## 결과: {ok, reason, xform, depth, supporters, grounded, stability}
func evaluate(type: String, aim: Dictionary, viewer_pos: Vector3, viewer_yaw: float, rot_steps := 0) -> Dictionary:
	var res := {"ok": false, "reason": "", "xform": Transform3D.IDENTITY, "depth": 1.0, "supporters": [], "grounded": false, "stability": 0.0}
	if not StructureDB.has_piece(type):
		res["reason"] = L.t("알 수 없는 부품")
		return res
	if aim.get("collider") == null and not aim.has("dir"):
		res["reason"] = L.t("놓을 곳을 바라보세요")
		return res
	var cls := StructureDB.piece_class(type)
	var snapped := false
	var reason := ""
	if cls == "machine" or (cls == "sign" and not OuterShapes.is_hung(type)):
		reason = _place_machine(type, aim, viewer_yaw, rot_steps, res)
	elif cls == "sign":
		reason = _place_hung(type, aim, res)
	elif cls == "wire":
		reason = _place_wire(aim, res)
	elif cls == "outer":
		reason = _place_outer(type, aim, viewer_yaw, rot_steps, res)
	else:
		var sock := _find_snap(type, cls, aim, viewer_pos, viewer_yaw, rot_steps)
		if not sock.is_empty():
			res["xform"] = sock["xform"]
			snapped = true
			if sock["taken"]:
				res["reason"] = L.t("다른 물체와 겹칩니다")
				return res
		else:
			reason = _place_free(type, cls, aim, viewer_yaw, rot_steps, res)
	if reason.is_empty() and cls == "foundation":
		reason = _fit_foundation(type, snapped, res)
	elif reason.is_empty() and cls == "ramp":
		reason = _fit_ramp(res)
	if not reason.is_empty():
		res["reason"] = reason
		return res
	if cls == "machine" and aim.get("collider") is StructurePiece and not res["grounded"]:
		res["xform"] = _slide_in(type, res["xform"])
	var xf: Transform3D = res["xform"]
	if type != "pier" and (StructureDB.is_grounded(type) or res["grounded"] or cls == "machine") and too_deep(xf.origin):
		res["reason"] = L.t("물이 너무 깊습니다")
		return res
	if cls == "outer" and OuterShapes.ends(xf).any(func(e: Vector3) -> bool: return too_deep(e)):
		res["reason"] = L.t("물이 너무 깊습니다")
		return res
	if in_facility(xf.origin) or (cls == "outer" and OuterShapes.ends(xf).any(in_facility)):
		res["reason"] = L.t("시설 안에는 지을 수 없습니다")
		return res
	if (cls == "foundation" and _is_taken(type, cls, xf, _near(xf.origin))) or (_outer_blocked(type, xf) if cls == "outer" else _overlaps(type, cls, xf)):
		res["reason"] = L.t("다른 물체와 겹칩니다")
		return res
	var sup := bs.find_supporters(type, xf)
	res["supporters"] = sup
	if type == "garage_frame" and sup.size() < 2:
		res["reason"] = L.t("나란한 토대 두 칸이 필요합니다")
		return res
	var apart := float(MachineDB.get_def(type).get("outpost", {}).get("apart", 0.0)) if cls == "machine" else 0.0
	if apart > 0.0 and bs.pieces.values().any(func(p: StructurePiece) -> bool: return p.type == type and p.global_position.distance_to(xf.origin) < apart):
		res["reason"] = L.t("다른 전진 기지에서 %dm 넘게 떨어져야 합니다") % int(apart)
		return res
	if StructureDB.is_grounded(type) or res["grounded"]:
		res["stability"] = 1.0
	else:
		if sup.is_empty():
			res["reason"] = L.t("받칠 것이 없습니다")
			return res
		res["stability"] = bs._stability_from(cls, sup)
		if res["stability"] < BuildingSystem.MIN_STABILITY:
			res["reason"] = L.t("안정도가 너무 낮습니다")
			return res
	res["ok"] = true
	return res


func too_deep(at: Vector3) -> bool:
	var cm := bs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if bs.is_inside_tree() else null
	return cm != null and cm.gen != null and cm.gen.island != null and at.y < cm.gen.water_level(at.x, at.z) + 0.5 and cm.gen.water_depth(at.x, at.z) > MAX_BUILD_WATER


## 이 자리의 수면 높이. 물이 없는 월드(시험장)면 -INF.
func _water_top(at: Vector3) -> float:
	var cm := bs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if bs.is_inside_tree() else null
	if cm == null or cm.gen == null or cm.gen.island == null or cm.gen.water_depth(at.x, at.z) <= 0.0:
		return -INF
	return cm.gen.water_level(at.x, at.z)


## 군사시설 같은 큰 시설의 담장 안과 지하철역 입구에는 짓지 못한다(주둔 좀비·전리품 자리).
func in_facility(at: Vector3) -> bool:
	var cm := bs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if bs.is_inside_tree() else null
	return cm != null and cm.gen != null and (not cm.gen.atlas.facility_at(at.x, at.z, 3.0).is_empty() or not cm.gen.atlas.station_at(at.x, at.z, 2.0).is_empty() or cm.gen.atlas.in_metro(at) or not cm.gen.atlas.cave_at(at).is_empty())


## 기계 자리. 놓을 수 없으면 까닭을 돌려준다.
func _place_machine(type: String, aim: Dictionary, viewer_yaw: float, rot_steps: int, res: Dictionary) -> String:
	var col: Object = aim.get("collider")
	if col == null:
		return L.t("놓을 곳을 바라보세요")
	var hit: Vector3 = aim["position"]
	var normal: Vector3 = aim.get("normal", Vector3.UP)
	var face_yaw := viewer_yaw + PI + rot_steps * PI * 0.5
	var flat := bool(MachineDB.get_def(type).get("flat", false))
	if col is StructurePiece and not flat and bool(MachineDB.get_def(col.type).get("flat", false)) and normal.y > 0.9:
		# 깔아 둔 양탄자 위: 그 밑의 바닥에 놓는 셈으로 친다
		var yaw := _yaw_of(col.global_transform.basis)
		var turns := roundi(wrapf(face_yaw - yaw, -PI, PI) / (PI * 0.5))
		res["xform"] = Transform3D(Basis(Vector3.UP, yaw + turns * PI * 0.5), Vector3(hit.x, col.global_position.y, hit.z))
		return L.t("땅에만 설치할 수 있습니다") if bool(MachineDB.get_def(type).get("ground_only", false)) else ""
	if bool(MachineDB.get_def(type).get("over_garden", false)) and col is StructurePiece and MachineDB.get_def(col.type).has("garden"):
		# 식물 전등: 바라본 텃밭 위에 걸친다
		res["xform"] = Transform3D(Basis(Vector3.UP, _yaw_of(col.global_transform.basis) + (rot_steps % 2) * PI * 0.5), col.global_position)
		res["grounded"] = col.grounded
		return ""
	if flat and not col is StructurePiece:
		return L.t("토대나 바닥 위에 깔아야 합니다")
	if col is StructurePiece:
		if not StructureDB.piece_class(col.type) in ["foundation", "floor"] or normal.y < 0.9:
			return L.t("토대·바닥 위나 평평한 땅에 놓아야 합니다")
		if bool(MachineDB.get_def(type).get("ground_only", false)):
			return L.t("땅에만 설치할 수 있습니다")
		# 토대 방향에 맞춰 90도 단위로
		var base_yaw := _yaw_of(col.global_transform.basis)
		var k := roundi(wrapf(face_yaw - base_yaw, -PI, PI) / (PI * 0.5))
		res["xform"] = Transform3D(Basis(Vector3.UP, base_yaw + k * PI * 0.5), hit)
		return ""
	if col is ResourceNode or col is LootContainer or (col is Node and (col as Node).is_in_group("no_build")):
		return L.t("여기에는 놓을 수 없습니다")
	if normal.y < 0.9:
		return L.t("너무 가파른 곳")
	res["xform"] = Transform3D(Basis(Vector3.UP, face_yaw), hit)
	res["grounded"] = true
	return ""


## 방 안에 놓을 때 벽이나 다른 가구에 조금 걸리면, 걸리지 않는 가장 가까운 자리로 밀어 준다. 벽 너머로는 밀지 않는다.
func _slide_in(type: String, xf: Transform3D) -> Transform3D:
	if not _overlaps(type, "machine", xf):
		return xf
	var space := bs.get_world_3d().direct_space_state
	var up := Vector3.UP * 0.35
	for r: float in [0.15, 0.3, 0.45, 0.6]:
		for k in 8:
			var to := xf.translated(xf.basis * Vector3(0, 0, r).rotated(Vector3.UP, k * PI * 0.25))
			if _overlaps(type, "machine", to):
				continue
			var ray := PhysicsRayQueryParameters3D.create(xf.origin + up, to.origin + up, 1 | 16)
			ray.hit_from_inside = true
			if space.intersect_ray(ray).is_empty():
				return to
	return xf


## 외곽 담과 대문: 가까운 담 끝에 이어 붙이고(겨눈 쪽으로 15도씩 꺾임), 없으면 겨눈 땅에 바로 세운다. 높이는 땅에 맞춘다.
func _place_outer(type: String, aim: Dictionary, viewer_yaw: float, rot_steps: int, res: Dictionary) -> String:
	var col: Object = aim.get("collider")
	if col == null:
		return L.t("놓을 곳을 바라보세요")
	if col is StructurePiece and StructureDB.piece_class(col.type) != "outer":
		return L.t("땅에만 설치할 수 있습니다")
	var hit: Vector3 = aim["position"]
	var near: Array[StructurePiece] = []
	for id: int in bs.pieces:
		if StructureDB.piece_class(bs.pieces[id].type) == "outer" and bs.pieces[id].global_position.distance_to(hit) < OUTER_REACH + OuterShapes.W * 2.5:
			near.append(bs.pieces[id])
	var tips: Array = []  # [끝 자리, 그 담]
	for p in near:
		for e in OuterShapes.ends(p.global_transform):
			tips.append([e, p])
	var best: Array = []
	var best_d := OUTER_REACH
	for t: Array in tips:
		var d := _flat_gap(t[0], hit)
		if d < best_d and not _is_free_tip(t, tips):
			d += 1.5  # 빈 끝 먼저
		if d < best_d:
			best = t
			best_d = d
	var xf := Transform3D(Basis(Vector3.UP, viewer_yaw + PI + rot_steps * PI / 6.0), hit)
	var level: Variant = null
	if not best.is_empty():
		var other := tips.filter(func(t: Array) -> bool:
			return t[1] != best[1] and absf(_flat_gap(t[0], best[0]) - OuterShapes.W) < OuterShapes.CLOSE_GAP and _is_free_tip(t, tips)).map(func(t: Array) -> Vector3: return t[0])
		xf = OuterShapes.follow(best[1].global_transform, best[0], hit, other)
		if rot_steps % 2 == 1:
			xf.basis = xf.basis * Basis(Vector3.UP, PI)
		level = best[1].global_position.y
	res["xform"] = xf
	res["depth"] = OuterShapes.DEEP
	for p in near:
		if Vector2(p.global_position.x - xf.origin.x, p.global_position.z - xf.origin.z).length() < 1.5:
			return L.t("다른 물체와 겹칩니다")
	return _fit_outer(type, level, res)


static func _flat_gap(a: Vector3, b: Vector3) -> float:
	return Vector2(a.x - b.x, a.z - b.z).length()


## 다른 담이 이어지지 않은 끝인가.
static func _is_free_tip(t: Array, tips: Array) -> bool:
	for o: Array in tips:
		if o[1] != t[1] and _flat_gap(o[0], t[0]) < 0.6:
			return false
	return true


## 담의 기준 높이: 이웃한 담과 윗면이 나란하게, 땅이 많이 오르내리면 한 단씩 높낮이를 둔다.
func _fit_outer(type: String, level: Variant, res: Dictionary) -> String:
	var xf: Transform3D = res["xform"]
	var gate := type == "outer_gate"
	var lo := INF
	var hi := -INF
	for z: float in [-2.2, 0.0, 2.2] if gate else [0.0]:
		for x: float in [-2.9, -1.5, 0.0, 1.5, 2.9]:
			var g: Variant = _ground_at(xf * Vector3(x, 0, z), xf.origin.y)
			if g == null:
				return L.t("아래에 땅이 없습니다")
			if g == INF:
				return L.t("기존 건물 위에는 지을 수 없습니다")
			lo = minf(lo, g)
			hi = maxf(hi, g)
	if hi - lo > (GATE_SLOPE if gate else OUTER_SLOPE):
		return L.t("대문은 평평한 땅에 세워야 합니다") if gate else L.t("경사가 너무 심합니다")
	xf.origin.y = hi if gate else clampf((lo + hi) * 0.5 if level == null else float(level), hi - OUTER_SINK, lo + OUTER_LIFT)
	res["xform"] = xf
	return ""


## 담·대문 자리에 땅과 다른 담을 뺀 무언가가 있는가. 담끼리는 겹쳐도 된다(모서리와 둘레 닫기).
func _outer_blocked(type: String, xf: Transform3D) -> bool:
	for s: Dictionary in StructureDB.query_solids(type):
		var cs := PieceShapes.collision_shape(s)
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = cs.shape
		q.transform = xf * cs.transform
		q.collision_mask = QUERY_MASK
		cs.free()
		for r: Dictionary in bs.get_world_3d().direct_space_state.intersect_shape(q, 32):
			var c := r["collider"] as Node
			if c is StructurePiece and StructureDB.piece_class((c as StructurePiece).type) in ["outer", "wire"]:
				continue
			if c is StaticBody3D and not c is StructurePiece and not c is ResourceNode and not c is LootContainer and (c as StaticBody3D).collision_layer & GROUND_MASK and not c.is_in_group("no_build"):
				continue  # 땅
			return true
	return false


## 담 위의 철조망: 담이나 대문의 아무 곳이나 바라보면 된다.
func _place_wire(aim: Dictionary, res: Dictionary) -> String:
	var host := aim.get("collider") as StructurePiece
	if host != null and host.type == "wire_top":
		return L.t("이미 철조망이 있습니다")
	if host == null or StructureDB.piece_class(host.type) != "outer":
		return L.t("높은 담이나 대문을 바라보세요")
	res["xform"] = host.global_transform * Transform3D(Basis(), Vector3(0, OuterShapes.WIRE_AT, 0))
	return L.t("이미 철조망이 있습니다") if bs.wire_on(host) != null else ""


## 벽에 거는 간판과 액자: 네 귀퉁이가 모두 벽에 닿아야 한다.
func _place_hung(type: String, aim: Dictionary, res: Dictionary) -> String:
	var host := aim.get("collider") as StructurePiece
	var normal: Vector3 = aim.get("normal", Vector3.UP)
	if host == null or not _holds_sign(host) or absf(normal.y) > 0.3:
		return L.t("벽이나 담을 바라보세요")
	var z := Vector3(normal.x, 0, normal.z).normalized()
	var xf := Transform3D(Basis(Vector3.UP.cross(z), Vector3.UP, z), aim["position"])
	res["xform"] = xf
	var size: Array = OuterShapes.HUNG[type]
	var near := _near(xf.origin)
	for x: float in [-0.45, 0.45]:
		for y: float in [-0.45, 0.45]:
			var at := xf * Vector3(x * float(size[0]), y * float(size[1]), 0)
			if not near.any(func(p: StructurePiece) -> bool: return _holds_sign(p) and _touches(p, at, z)):
				return L.t("벽에 다 붙지 않습니다")
	return ""


static func _holds_sign(p: StructurePiece) -> bool:
	return StructureDB.piece_class(p.type) in ["wall", "outer"] and not p.is_door()


## 점 at이 벽 p의 겉면(바깥 방향 z)에 붙어 있는가.
static func _touches(p: StructurePiece, at: Vector3, z: Vector3) -> bool:
	return absf(_face_gap(p, at, z, HANG_GAP)) < 0.09


## at에서 벽 겉면까지의 거리(+ 벽이 앞에 있음). 닿는 면이 없으면 INF.
static func _face_gap(p: StructurePiece, at: Vector3, z: Vector3, from: float) -> float:
	var inv := p.global_transform.affine_inverse()
	var best := INF
	for s: Dictionary in StructureDB.solids(p.type, p.depth, 0, p.tier):
		best = minf(best, OuterShapes.ray_hit(s, inv * (at + z * from), inv.basis * -z))
	return from - best if best != INF else INF


## 다른 부품에 붙지 않고 땅에 바로 놓는 자리(토대·가시 울타리).
func _place_free(type: String, cls: String, aim: Dictionary, viewer_yaw: float, rot_steps: int, res: Dictionary) -> String:
	var col: Object = aim.get("collider")
	if not StructureDB.is_free_placeable(type) or (col is StructurePiece and cls != "spikes"):
		if cls == "ramp":
			return L.t("토대 모서리에 붙여야 합니다")
		return L.t("토대·벽·바닥에 붙여야 합니다") if not col is StructurePiece else L.t("여기에는 붙일 수 없습니다")
	var step := PI / 3.0 if PieceShapes.is_tri(type) else PI * 0.5
	var basis := Basis(Vector3.UP, viewer_yaw + rot_steps * step)
	if cls == "foundation" and aim.has("dir"):
		# 시선을 따라 FREE_DISTANCE까지: 땅보다 높으면 그만큼 띄운다(위를 볼수록 높은 토대)
		var from: Vector3 = aim["from"]
		var dir: Vector3 = aim["dir"]
		var along := FREE_DISTANCE
		if col != null:
			along = minf(along, from.distance_to(aim["position"]))
		res["xform"] = Transform3D(basis, from + dir * along)
		res["free"] = true
		return ""
	if col == null:
		return L.t("놓을 곳을 바라보세요")
	if (aim.get("normal", Vector3.UP) as Vector3).y < 0.6:
		return L.t("너무 가파른 곳")
	res["xform"] = Transform3D(basis, aim["position"] - (Vector3(0, 0.05, 0) if cls == "spikes" else Vector3.ZERO))
	return ""


## 토대: 지면 높이에 맞춰 윗면 높이와 깊이를 정한다.
func _fit_foundation(type: String, snapped: bool, res: Dictionary) -> String:
	var xf: Transform3D = res["xform"]
	var hs := _ground_heights(xf, PieceShapes.is_tri(type))
	if hs.is_empty():
		return L.t("아래에 땅이 없습니다")
	if hs.has(INF):
		return L.t("기존 건물 위에는 지을 수 없습니다")
	var hi: float = hs.max()
	var lo: float = hs.min()
	var top := xf.origin.y
	var pier := type == "pier"
	var water := _water_top(xf.origin) if pier else -INF
	if not snapped:
		top = maxf(hi + 0.1, water + PIER_OVER)
		if res.get("free", false):
			top = clampf(xf.origin.y, top, maxf(hi, water) + MAX_LIFT)
	if hi > top + 0.05:
		return L.t("땅이 토대보다 높습니다")
	if top < water + PIER_LOW:
		return L.t("선착장이 물에 잠깁니다")
	var depth := top - lo + 0.5
	if pier and depth > PIER_DEPTH:
		return L.t("물이 너무 깊습니다")
	if not pier and depth > MAX_FOUNDATION_DEPTH:
		return L.t("경사가 너무 심합니다")
	xf.origin.y = top
	res["depth"] = depth
	res["xform"] = xf
	return ""


## 경사로·토대 계단: 아래쪽 끝이 땅에 닿아야 오르내릴 수 있다.
func _fit_ramp(res: Dictionary) -> String:
	var xf: Transform3D = res["xform"]
	var foot := xf * Vector3(0, 0, PieceShapes.G * 0.6)
	var g: Variant = _ground_at(foot, xf.origin.y)
	if g == null or g == INF or float(g) < xf.origin.y - PieceShapes.DROP - 0.45:
		return L.t("아래쪽 끝이 땅에 닿지 않습니다")
	if float(g) > xf.origin.y - 0.15:
		return L.t("땅과 높이가 같아 필요 없습니다")
	return ""


func _near(at: Vector3, radius := BuildingSystem.NEIGHBOR_RADIUS) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	for id: int in bs.pieces:
		if bs.pieces[id].global_position.distance_squared_to(at) <= radius * radius:
			out.append(bs.pieces[id])
	return out


func _overlaps(type: String, cls: String, xf: Transform3D) -> bool:
	var space := bs.get_world_3d().direct_space_state
	# 가운데가 뚫린 바닥 틀은 계단이 올라오는 자리라 계단과 겹쳐도 된다
	var skip: Array[RID] = []
	if cls == "floor" and type.ends_with("_frame"):
		for id: int in bs.pieces:
			if StructureDB.piece_class(bs.pieces[id].type) == "stairs" and bs.pieces[id].global_position.distance_to(xf.origin) < BuildingSystem.NEIGHBOR_RADIUS:
				skip.append(bs.pieces[id].get_rid())
	var rug := cls == "machine" and bool(MachineDB.get_def(type).get("flat", false))
	if rug:  # 양탄자는 열린 문 밑으로도 깔린다
		for p in _near(xf.origin):
			if StructureDB.piece_class(p.type) == "door":
				skip.append(p.get_rid())
	for s: Dictionary in StructureDB.query_solids(type):
		var cs := PieceShapes.collision_shape(s)
		var params := PhysicsShapeQueryParameters3D.new()
		params.shape = cs.shape
		params.exclude = skip
		params.transform = xf * cs.transform
		# 가시 울타리·경사로는 경사진 땅에 묻히므로 지형(1층)은 빼고 본다
		params.collision_mask = QUERY_MASK & ~1 if cls in ["spikes", "ramp"] else QUERY_MASK
		if rug:
			params.collision_mask &= ~4  # 양탄자는 선 자리에도 깐다
		cs.free()
		if not space.intersect_shape(params, 1).is_empty():
			return true
	return false


## 겨눈 곳에 가장 가까운 소켓 {"xform", "taken": 이미 같은 부품이 있음}. 없으면 {}.
func _find_snap(type: String, cls: String, aim: Dictionary, viewer_pos: Vector3, viewer_yaw: float, rot_steps: int) -> Dictionary:
	var hit: Variant = aim.get("position") if aim.get("collider") != null else null
	var from: Vector3 = aim.get("from", Vector3.ZERO)
	var dir: Vector3 = aim.get("dir", Vector3.ZERO)
	var reach := from.distance_to(hit) if hit != null else SNAP_REACH
	var center: Vector3 = hit if hit != null else from + dir * reach
	var anchor := PieceShapes.anchor(type, cls)
	var view_fwd := Vector3(-sin(viewer_yaw), 0, -cos(viewer_yaw))
	var best := {}
	var best_free := {}
	var near := _near(center, BuildingSystem.NEIGHBOR_RADIUS + SNAP_DISTANCE)
	for p in near:
		var facing := -INF
		var view_pick := {}
		for s: Dictionary in StructureDB.sockets(p.type, type):
			var xf: Transform3D = p.global_transform * (s["xform"] as Transform3D)
			if s["view"]:
				# 같은 자리의 여러 방향 가운데 보는 쪽으로 오르는 것 하나만
				var f := (-xf.basis.z).dot(view_fwd)
				if f > facing + 0.001:
					facing = f
					view_pick = {"xform": xf}
				continue
			if s["flip"]:
				xf.basis = _face_viewer(xf, viewer_pos, rot_steps)
			_consider_snap(type, cls, xf, anchor, hit, from, dir, reach, near, best, best_free)
		if not view_pick.is_empty():
			var xf: Transform3D = view_pick["xform"]
			var step := TAU / 3.0 if PieceShapes.is_tri(type) else PI * 0.5
			xf.basis = xf.basis * Basis(Vector3.UP, rot_steps * step)
			_consider_snap(type, cls, xf, anchor, hit, from, dir, reach, near, best, best_free)
	if best.is_empty():
		return {}
	var slack := SNAP_SLACK_DECK if cls in ["foundation", "floor"] else SNAP_SLACK
	if best["taken"] and not best_free.is_empty() and best_free["score"] <= best["score"] + slack:
		return best_free
	return best


func _consider_snap(type: String, cls: String, xf: Transform3D, anchor: Vector3, hit: Variant, from: Vector3, dir: Vector3, reach: float, near: Array[StructurePiece], best: Dictionary, best_free: Dictionary) -> void:
	var at := xf * anchor
	var score := INF
	if hit != null:
		score = minf(at.distance_to(hit), xf.origin.distance_to(hit))
	if dir != Vector3.ZERO:
		# 시선이 스쳐 지나가는 빈자리(벽 사이 허공 등)도 고를 수 있게. 맞은 것 너머는 보지 않는다
		var along := (at - from).dot(dir)
		if along > 0.5 and along < minf(reach + 1.0, SNAP_REACH):
			score = minf(score, at.distance_to(from + dir * along) + 0.25)
	if score > SNAP_DISTANCE:
		return
	if not best.is_empty() and score >= best["score"] - 0.001 and not best_free.is_empty() and score >= best_free["score"] - 0.001:
		return
	var found := {"xform": xf, "score": score, "taken": _is_taken(type, cls, xf, near)}
	if best.is_empty() or score < best["score"] - 0.001:
		best.merge(found, true)
	if not found["taken"] and (best_free.is_empty() or score < best_free["score"] - 0.001):
		best_free.merge(found, true)


## 벽류: 앞면(+Z)이 보는 사람 쪽으로. 회전 키를 누르면 뒤집는다.
static func _face_viewer(xf: Transform3D, viewer_pos: Vector3, rot_steps: int) -> Basis:
	var turn := xf.basis.z.dot(viewer_pos - xf.origin) < 0.0
	if rot_steps % 2 == 1:
		turn = not turn
	return xf.basis * Basis(Vector3.UP, PI) if turn else xf.basis


## 그 자리를 같은 종류 부품이 이미 차지했는가. 토대·바닥은 네모와 세모가 조금이라도 겹치면 찬 자리로 본다.
static func _is_taken(type: String, cls: String, xf: Transform3D, near: Array[StructurePiece]) -> bool:
	for p in near:
		if StructureDB.piece_class(p.type) != cls:
			continue
		var d := p.global_position - xf.origin
		if cls == "wall" and (type == "garage_frame") != (p.type == "garage_frame"):
			# 너비 6m 문틀이 걸친 두 칸의 벽 자리
			var wide := xf if type == "garage_frame" else p.global_transform
			var q := wide.affine_inverse() * (p.global_position if type == "garage_frame" else xf.origin)
			if absf(q.z) < 0.1 and absf(q.x) < 2.0 and q.y > -0.1 and q.y < PieceShapes.GARAGE_H - 0.1:
				return true
		if d.length_squared() < 0.01 and PieceShapes.is_tri(p.type) == PieceShapes.is_tri(type):
			return true
		if cls == "foundation" or (cls == "floor" and absf(d.y) < 0.2):
			if d.x * d.x + d.z * d.z < 12.0 and _decks_overlap(type, xf, p):
				return true
	return false


## 두 판이 위에서 볼 때 겹치는가(맞닿은 변은 겹침이 아님).
static func _decks_overlap(type: String, xf: Transform3D, p: StructurePiece) -> bool:
	var rel := p.global_transform.affine_inverse() * xf
	var mine := PackedVector2Array()
	for c in PieceShapes.inset(PieceShapes.deck_outline(PieceShapes.is_tri(type)), 0.05):
		var v := rel * Vector3(c.x, 0, -c.y)
		mine.append(Vector2(v.x, -v.z))
	return not Geometry2D.intersect_polygons(mine, PieceShapes.deck_outline(PieceShapes.is_tri(p.type))).is_empty()


## 꼭짓점들과 가운데의 지면 높이(구조물 제외). 하나라도 땅이 없으면 빈 배열, 기존 건물 위면 INF가 들어 있다.
func _ground_heights(xf: Transform3D, tri: bool) -> Array:
	var spots: Array[Vector3] = [Vector3.ZERO]
	for c in PieceShapes.inset(PieceShapes.deck_outline(tri), 0.05):
		spots.append(Vector3(c.x, 0, -c.y))
	var out: Array = []
	for p in spots:
		var g: Variant = _ground_at(xf * p, xf.origin.y)
		if g == null:
			return []
		out.append(g)
	return out


## 한 점의 땅 높이. 땅이 없으면 null, 기존 건물 위면 INF.
func _ground_at(w: Vector3, y: float) -> Variant:
	var space := bs.get_world_3d().direct_space_state
	var q := PhysicsRayQueryParameters3D.create(Vector3(w.x, y + 6.0, w.z), Vector3(w.x, y - 60.0, w.z), GROUND_MASK)
	var r := space.intersect_ray(q)
	# 나무·바위·상자는 땅이 아니므로 건너뛰고 그 아래를 본다(겹침은 따로 검사)
	var tries := 0
	while not r.is_empty() and tries < 4 and (r["collider"] is ResourceNode or r["collider"] is LootContainer):
		q.exclude = q.exclude + [r["rid"]]
		r = space.intersect_ray(q)
		tries += 1
	if r.is_empty():
		return null
	if r["collider"] is Node and (r["collider"] as Node).is_in_group("no_build"):
		return INF
	return r["position"].y


static func _yaw_of(b: Basis) -> float:
	return atan2(b.z.x, b.z.z)


func offers(p: StructurePiece, type: String, xf: Transform3D) -> bool:
	var period := PieceShapes.yaw_period(type, StructureDB.piece_class(type))
	for s: Dictionary in StructureDB.sockets(p.type, type):
		var g: Transform3D = p.global_transform * (s["xform"] as Transform3D)
		if g.origin.distance_to(xf.origin) <= MATCH_POS and _yaw_match(g.basis, xf.basis, period):
			return true
	return false


static func _yaw_match(a: Basis, b: Basis, period: float) -> bool:
	var ya := atan2(-a.z.x, -a.z.z)
	var yb := atan2(-b.z.x, -b.z.z)
	var d := fposmod(ya - yb, period)
	return d < MATCH_ANGLE or period - d < MATCH_ANGLE
