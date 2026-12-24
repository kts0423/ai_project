## 플레이어 건축물 관리: 배치 판정(소켓 맞춤·지면·겹침·안정도), 강화·수리·철거, 붕괴, 저장.
## 판정과 변경은 GameCommands를 통해서만 호출한다(서버 권한 구조).
class_name BuildingSystem
extends Node3D

const PERSIST_KEY := "structures"
const MATCH_POS := 0.06
const MATCH_ANGLE := 0.05
const NEIGHBOR_RADIUS := 5.1  # 차고 문틀(높이 4.5m) 위의 바닥까지 닿는 거리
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
## 안정도(0~1): 땅에 박힌 토대가 1. 받치는 부품을 하나 거칠 때마다 줄고, MIN_STABILITY보다 낮은 자리에는 놓을 수 없다.
const MIN_STABILITY := 0.1
## 이보다 낮아지면 무너진다(놓을 때보다 조금 너그럽게).
const COLLAPSE_STABILITY := 0.05
## [받는 부품 class][받치는 부품 class] → 전달 비율. 바닥·지붕은 받침 여럿의 합, 나머지는 가장 튼튼한 받침 하나.
const STABILITY_SHARE := {
	"wall": {"foundation": 0.95, "floor": 0.9, "wall": 0.88},
	"floor": {"wall": 0.5, "floor": 0.35},
	"roof": {"wall": 0.5, "roof": 0.35, "foundation": 0.95, "floor": 0.9},
	"stairs": {"foundation": 0.95, "floor": 0.9},
	"ramp": {"foundation": 1.0},
	"door": {"wall": 1.0, "floor": 1.0},
	"machine": {"foundation": 1.0, "floor": 1.0},
	"wire": {"outer": 1.0},
	"sign": {"foundation": 1.0, "floor": 1.0, "wall": 1.0, "outer": 1.0},
}
## 외곽 담: 한 칸 안의 땅 높이 차이가 이보다 크면 못 세운다. 담은 가장 낮은 땅까지 묻히고, 가장 높은 땅 위로도 3.6m 넘게 솟는다(m)
const OUTER_SLOPE := 2.3
const OUTER_LIFT := 1.3  # 담의 기준 높이가 가장 낮은 땅보다 높을 수 있는 만큼
const OUTER_SINK := 1.1  # 가장 높은 땅보다 낮을 수 있는 만큼
const GATE_SLOPE := 0.7  # 대문은 문짝이 도는 자리까지 이만큼은 평평해야 한다
const OUTER_REACH := 5.0  # 겨눈 곳에서 이 안에 있는 담 끝에 이어 붙인다
const HANG_GAP := 0.4  # 벽에 걸 때 이만큼 앞에서 벽을 더듬는다
const STABILITY_CAP := 0.97  # 여럿이 받쳐도 가장 튼튼한 받침보다 튼튼할 수는 없다

signal piece_placed(piece: StructurePiece)
signal piece_removed(piece_id: int, collapsed: bool)
## 모두 지움(불러오기 직전 등) / 불러오기로 한꺼번에 다시 만듦. 개별 신호는 보내지 않는다.
signal pieces_cleared
signal pieces_reloaded

var pieces: Dictionary = {}  # id -> StructurePiece
var next_id := 1
var debris := DebrisField.new()  ## 부서지고 무너지는 조각의 물리
var _quiet := false  # 불러오는 중에는 무너져도 조각을 만들지 않는다


func _ready() -> void:
	debris.name = "Debris"
	add_child(debris)
	add_to_group("persist")
	add_to_group("building_system")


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
	if type != "pier" and (StructureDB.is_grounded(type) or res["grounded"] or cls == "machine") and _too_deep(xf.origin):
		res["reason"] = L.t("물이 너무 깊습니다")
		return res
	if cls == "outer" and OuterShapes.ends(xf).any(func(e: Vector3) -> bool: return _too_deep(e)):
		res["reason"] = L.t("물이 너무 깊습니다")
		return res
	if _in_facility(xf.origin) or (cls == "outer" and OuterShapes.ends(xf).any(_in_facility)):
		res["reason"] = L.t("시설 안에는 지을 수 없습니다")
		return res
	if (cls == "foundation" and _is_taken(type, cls, xf, _near(xf.origin))) or (_outer_blocked(type, xf) if cls == "outer" else _overlaps(type, cls, xf)):
		res["reason"] = L.t("다른 물체와 겹칩니다")
		return res
	var sup := find_supporters(type, xf)
	res["supporters"] = sup
	if type == "garage_frame" and sup.size() < 2:
		res["reason"] = L.t("나란한 토대 두 칸이 필요합니다")
		return res
	var apart := float(MachineDB.get_def(type).get("outpost", {}).get("apart", 0.0)) if cls == "machine" else 0.0
	if apart > 0.0 and pieces.values().any(func(p: StructurePiece) -> bool: return p.type == type and p.global_position.distance_to(xf.origin) < apart):
		res["reason"] = L.t("다른 전진 기지에서 %dm 넘게 떨어져야 합니다") % int(apart)
		return res
	if StructureDB.is_grounded(type) or res["grounded"]:
		res["stability"] = 1.0
	else:
		if sup.is_empty():
			res["reason"] = L.t("받칠 것이 없습니다")
			return res
		res["stability"] = _stability_from(cls, sup)
		if res["stability"] < MIN_STABILITY:
			res["reason"] = L.t("안정도가 너무 낮습니다")
			return res
	res["ok"] = true
	return res


## 물이 이보다 깊은 곳에는 토대·기계를 놓을 수 없다(m)
const MAX_BUILD_WATER := 1.2


func _too_deep(at: Vector3) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if is_inside_tree() else null
	return cm != null and cm.gen != null and cm.gen.island != null and at.y < cm.gen.water_level(at.x, at.z) + 0.5 and cm.gen.water_depth(at.x, at.z) > MAX_BUILD_WATER


## 이 자리의 수면 높이. 물이 없는 월드(시험장)면 -INF.
func _water_top(at: Vector3) -> float:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if is_inside_tree() else null
	if cm == null or cm.gen == null or cm.gen.island == null or cm.gen.water_depth(at.x, at.z) <= 0.0:
		return -INF
	return cm.gen.water_level(at.x, at.z)


## 군사시설 같은 큰 시설의 담장 안과 지하철역 입구에는 짓지 못한다(주둔 좀비·전리품 자리).
func _in_facility(at: Vector3) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if is_inside_tree() else null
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
	var space := get_world_3d().direct_space_state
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
	for id: int in pieces:
		if StructureDB.piece_class(pieces[id].type) == "outer" and pieces[id].global_position.distance_to(hit) < OUTER_REACH + OuterShapes.W * 2.5:
			near.append(pieces[id])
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
		for r: Dictionary in get_world_3d().direct_space_state.intersect_shape(q, 32):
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
	return L.t("이미 철조망이 있습니다") if wire_on(host) != null else ""


## 이 담(대문) 위의 철조망. 없으면 null.
func wire_on(host: StructurePiece) -> StructurePiece:
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if p.type == "wire_top" and p.supporters.has(host.piece_id):
			return p
	return null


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


## 등급이 오르거나 새로 이어진 뒤: 철조망을 밑의 담에 맞추고, 걸린 간판을 바뀐 겉면으로 옮긴다.
func settle_on(host: StructurePiece) -> void:
	if StructureDB.piece_class(host.type) != "outer":
		return
	for p: StructurePiece in pieces.values():
		if not p.supporters.has(host.piece_id):
			continue
		if p.type == "wire_top":
			p.set_roof_sides((2 if host.is_outer_gate() else 0) + (1 if host.tier == "stone" else 0))
		elif OuterShapes.is_hung(p.type):
			var z := p.global_basis.z
			var gap := _face_gap(host, p.global_position, z, 1.2)
			if gap != INF and absf(gap) > 0.01:
				p.global_position += z * gap


## at이 외곽 담으로 둘러싸였는가(24방향 가운데 적어도 23방향이 80m 안에서 담에 막힘).
func walled_in(at: Vector3) -> bool:
	var ring: Array[Transform3D] = []
	for p: StructurePiece in pieces.values():
		if StructureDB.piece_class(p.type) == "outer" and p.global_position.distance_squared_to(at) < 6400.0:
			ring.append(p.global_transform)
	if ring.size() < 4:
		return false
	var open := 0
	for i in 24:
		var far := at + Vector3.FORWARD.rotated(Vector3.UP, (i + 0.37) * TAU / 24.0) * 80.0
		if not ring.any(func(xf: Transform3D) -> bool: return OuterShapes.crosses(at, far, xf)):
			open += 1
			if open > 1:
				return false
	return true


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


func _near(at: Vector3, radius := NEIGHBOR_RADIUS) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	for id: int in pieces:
		if pieces[id].global_position.distance_squared_to(at) <= radius * radius:
			out.append(pieces[id])
	return out


func _overlaps(type: String, cls: String, xf: Transform3D) -> bool:
	var space := get_world_3d().direct_space_state
	# 가운데가 뚫린 바닥 틀은 계단이 올라오는 자리라 계단과 겹쳐도 된다
	var skip: Array[RID] = []
	if cls == "floor" and type.ends_with("_frame"):
		for id: int in pieces:
			if StructureDB.piece_class(pieces[id].type) == "stairs" and pieces[id].global_position.distance_to(xf.origin) < NEIGHBOR_RADIUS:
				skip.append(pieces[id].get_rid())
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
	var near := _near(center, NEIGHBOR_RADIUS + SNAP_DISTANCE)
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
	var space := get_world_3d().direct_space_state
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


## xf 자리에 type 부품을 놓으면 받쳐 줄 기존 부품 id들.
func find_supporters(type: String, xf: Transform3D) -> Array[int]:
	var cls := StructureDB.piece_class(type)
	var out: Array[int] = []
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if p.global_position.distance_to(xf.origin) > NEIGHBOR_RADIUS:
			continue
		if cls == "machine" or (cls == "sign" and not OuterShapes.is_hung(type)):
			if _carries_machine(p, xf.origin):
				out.append(id)
		elif cls == "sign":
			if _holds_sign(p) and _touches(p, xf.origin, xf.basis.z):
				out.append(id)
		elif _offers(p, type, xf):
			out.append(id)
	return out


## 토대·바닥 윗면에 기계 기준점이 올라가 있는가.
func _carries_machine(p: StructurePiece, point: Vector3) -> bool:
	if not StructureDB.piece_class(p.type) in ["foundation", "floor"] or p.type.ends_with("_frame"):
		return false
	var local := p.global_transform.affine_inverse() * point
	var deck := PieceShapes.inset(PieceShapes.deck_outline(PieceShapes.is_tri(p.type)), -0.05)
	return absf(local.y) <= 0.1 and Geometry2D.is_point_in_polygon(Vector2(local.x, -local.z), deck)


static func _yaw_of(b: Basis) -> float:
	return atan2(b.z.x, b.z.z)


func _grounded(p: StructurePiece) -> bool:
	return StructureDB.is_grounded(p.type) or p.grounded


func _offers(p: StructurePiece, type: String, xf: Transform3D) -> bool:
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


## 받침들의 안정도로 정해지는 안정도.
func _stability_from(cls: String, supporters: Array) -> float:
	var share: Dictionary = STABILITY_SHARE.get(cls, {})
	var best := 0.0
	var best_single := 0.0
	var sum := 0.0
	for id: int in supporters:
		var s: StructurePiece = pieces.get(id)
		if s == null:
			continue
		var part := s.stability * float(share.get(StructureDB.piece_class(s.type), 0.0))
		best = maxf(best, s.stability)
		best_single = maxf(best_single, part)
		sum += part
	return minf(sum, best * STABILITY_CAP) if cls in ["floor", "roof"] else best_single


## 실제 배치(판정은 이미 통과했다고 가정).
func place(type: String, xf: Transform3D, depth := 1.0, tier := "", p_id := 0, grounded := false) -> StructurePiece:
	var piece := StructurePiece.new()
	var id := p_id if p_id > 0 else next_id
	next_id = maxi(next_id, id + 1)
	piece.setup(id, type, tier if not tier.is_empty() else StructureDB.default_tier(type), depth)
	piece.grounded = grounded
	piece.transform = xf
	add_child(piece)
	pieces[id] = piece
	piece.destroyed.connect(_on_piece_destroyed)
	_link(piece)
	recompute_stability(false)
	_refresh_roof_sides(piece)
	for host_id in piece.supporters:
		settle_on(pieces[host_id])
	piece_placed.emit(piece)
	if not piece.nav_solids().is_empty():  # 벽에 걸린 것은 길과 상관없다
		EventBus.structure_nav_changed.emit(piece.nav_rect())
	return piece


## 새 부품과 이웃 사이의 지지 관계를 양쪽으로 연결한다.
func _link(piece: StructurePiece) -> void:
	piece.supporters = find_supporters(piece.type, piece.global_transform)
	for id: int in pieces:
		var other: StructurePiece = pieces[id]
		if other == piece or other.global_position.distance_to(piece.global_position) > NEIGHBOR_RADIUS:
			continue
		if _offers(piece, other.type, other.global_transform) and not other.supporters.has(piece.piece_id):
			other.supporters.append(piece.piece_id)


## 땅에서부터 이어지는 안정도를 다시 계산한다. 버틸 수 없는 부품 목록을 돌려주고, collapse면 부순다.
## floor_limit = 이 안정도 아래가 무너짐(불러올 때는 0에 가깝게: 예전 저장의 높은 건물이 갑자기 무너지지 않게).
func recompute_stability(collapse := true, floor_limit := COLLAPSE_STABILITY) -> Array[StructurePiece]:
	var queue: Array[int] = []
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		p.stability = 1.0 if _grounded(p) else 0.0
		if not _grounded(p):
			queue.append(id)
	# 0에서 시작해 늘어나기만 하므로 순서와 상관없이 같은 값으로 멈춘다
	var changed := true
	var guard := 0
	while changed and guard < 200:
		changed = false
		guard += 1
		for id in queue:
			var p: StructurePiece = pieces[id]
			var v := _stability_from(StructureDB.piece_class(p.type), p.supporters)
			if v > p.stability + 0.002:
				p.stability = v
				changed = true
	var loose: Array[StructurePiece] = []
	for id in queue:
		if pieces[id].stability < floor_limit:
			loose.append(pieces[id])
	if collapse and not loose.is_empty():
		for p in loose:
			if not _quiet:
				debris.drop_piece(p)
			_remove(p, true)
		# 무너진 부품이 받치던 것도 이어서
		loose.append_array(recompute_stability(true, floor_limit))
	return loose


## 지붕 옆 막이: 같은 방향 지붕이 옆에 이어지지 않은 쪽만 세모 벽으로 막는다.
func _refresh_roof_sides(around: StructurePiece) -> void:
	if StructureDB.piece_class(around.type) != "roof":
		return
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if StructureDB.piece_class(p.type) == "roof" and p.global_position.distance_to(around.global_position) <= NEIGHBOR_RADIUS:
			p.set_roof_sides(_roof_sides(p))


func _roof_sides(p: StructurePiece) -> int:
	var sides := 3
	for id: int in pieces:
		var o: StructurePiece = pieces[id]
		if o == p or o.type != p.type or absf(o.global_position.y - p.global_position.y) > 0.05 or o.is_queued_for_deletion():
			continue
		var rel := p.global_transform.affine_inverse() * o.global_transform
		var yaw := absf(wrapf(_yaw_of(rel.basis), -PI, PI))
		var near := yaw < 0.05 and absf(absf(rel.origin.x) - PieceShapes.G) < 0.1 and absf(rel.origin.z) < 0.1
		if p.type == "roof_tri":
			near = absf(yaw - PI / 3.0) < 0.05 and rel.origin.length() < PieceShapes.G
		if near:
			sides &= ~(1 if rel.origin.x < 0.0 else 2)
	return sides


func _on_piece_destroyed(piece: StructurePiece) -> void:
	destroy(piece, piece.hit_from, 4.5 if piece.hit_from != null else 2.2)


## 부품을 부순다(내구도 0, 철거). 받침이 끊긴 부품도 무너진다. 무너진 부품 수를 돌려준다.
## from = 때린 쪽(조각이 반대쪽으로 튄다), power = 조각이 튀는 속도(m/s).
func destroy(piece: StructurePiece, from: Variant = null, power := 1.6) -> int:
	if piece == null or not pieces.has(piece.piece_id):
		return 0
	Sfx.play("break", piece.global_position + Vector3.UP * 0.5)
	Fx.burst("debris", piece.global_position + Vector3.UP * 0.8)
	Fx.burst("dust", piece.global_position + Vector3.UP * 0.3)
	debris.shatter_piece(piece, from, power)
	_remove(piece, false)
	return recompute_stability(true).size()


func _remove(piece: StructurePiece, collapsed: bool) -> void:
	var id := piece.piece_id
	if not pieces.has(id):
		return
	pieces.erase(id)
	for other_id: int in pieces:
		pieces[other_id].supporters.erase(id)
	var area := piece.nav_rect()
	var in_way := not piece.nav_solids().is_empty()
	_refresh_roof_sides(piece)
	if piece.is_inside_tree():
		piece.get_parent().remove_child(piece)
	piece.queue_free()
	piece_removed.emit(id, collapsed)
	if in_way:
		EventBus.structure_nav_changed.emit(area)


## 놓인 기계를 같은 자리에서 다른 종류로 바꾼다(작업대 키우기). 번호와 남은 내구도 비율은 그대로.
func swap_machine(piece: StructurePiece, type: String) -> StructurePiece:
	var frac := piece.hp / piece.max_hp()
	var xf := piece.global_transform
	var id := piece.piece_id
	var on_ground := piece.grounded
	_remove(piece, false)
	var out := place(type, xf, 1.0, "", id, on_ground)
	out.hp = out.max_hp() * frac
	return out


## 이어진 같은 종류(벽끼리, 바닥끼리 …)의 부품들. 한꺼번에 칠할 때 쓴다. 자기 자신이 첫째, 가까운 것부터 limit개까지.
func connected_same(piece: StructurePiece, limit: int) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = [piece]
	var cls := StructureDB.piece_class(piece.type)
	if cls == "machine":
		return out
	var left: Array = pieces.values().filter(func(p: StructurePiece) -> bool:
		return p != piece and StructureDB.piece_class(p.type) == cls and DecorDB.can_paint(p))
	var i := 0
	while i < out.size() and out.size() < limit:
		var from := out[i].global_position
		for p: StructurePiece in left.duplicate():
			if p.global_position.distance_to(from) <= PieceShapes.G + 0.1:
				left.erase(p)
				out.append(p)
				if out.size() >= limit:
					break
		i += 1
	return out


func get_piece(id: int) -> StructurePiece:
	return pieces.get(id)


## tier로 올리는 재료(비우면 바로 다음 등급). 올릴 수 없으면 {}.
func upgrade_cost(piece: StructurePiece, tier := "") -> Dictionary:
	var nt := tier if not tier.is_empty() else StructureDB.next_tier(piece.type, piece.tier)
	return StructureDB.cost(piece.type, nt) if StructureDB.higher_tiers(piece.type, piece.tier).has(nt) else {}


## 놓인 부품을 다음 방향으로 돌린다(벽은 앞뒤, 계단·지붕은 90도·세모는 120도). 돌릴 수 없는 부품이면 false.
func rotate_piece(piece: StructurePiece) -> bool:
	var step := 0.0
	match StructureDB.piece_class(piece.type):
		"outer":
			piece.global_transform = piece.global_transform * Transform3D(Basis(Vector3.UP, PI), Vector3.ZERO)
			EventBus.structure_nav_changed.emit(piece.nav_rect())
			return true
		"wall":
			step = PI
		"stairs", "roof":
			step = TAU / 3.0 if PieceShapes.is_tri(piece.type) else PI * 0.5
		"door":
			if not piece.has_ladder():
				return false
			step = PI * 0.5
		_:
			return false
	var xf := piece.global_transform
	for i in 3:
		xf.basis = xf.basis * Basis(Vector3.UP, step)
		var sup := find_supporters(piece.type, xf)
		sup.erase(piece.piece_id)
		if sup.is_empty() or _stability_from(StructureDB.piece_class(piece.type), sup) < MIN_STABILITY:
			continue  # 벽 위 지붕처럼 그 방향으로는 받침이 없는 경우
		if xf.basis.is_equal_approx(piece.global_basis):
			return false
		piece.global_transform = xf
		for other_id: int in pieces:
			pieces[other_id].supporters.erase(piece.piece_id)
		_link(piece)
		recompute_stability(true)
		_refresh_roof_sides(piece)
		EventBus.structure_nav_changed.emit(piece.nav_rect())
		return true
	return false


func repair_cost(piece: StructurePiece) -> Dictionary:
	var missing := 1.0 - piece.hp / piece.max_hp()
	if missing <= 0.001:
		return {}
	var out := {}
	var c := StructureDB.cost(piece.type, piece.tier)
	for k: String in c:
		out[k] = maxi(1, ceili(c[k] * StructureDB.repair_cost_ratio * missing))
	return out


func refund(piece: StructurePiece) -> Dictionary:
	var out := {}
	var c := StructureDB.cost(piece.type, piece.tier)
	for k: String in c:
		var n := floori(c[k] * StructureDB.refund_ratio * piece.hp / piece.max_hp())
		if n > 0:
			out[k] = n
	return out


func clear_all() -> void:
	for id: int in pieces.keys():
		var p: StructurePiece = pieces[id]
		if p.is_inside_tree():
			p.get_parent().remove_child(p)
		p.queue_free()
	pieces.clear()
	debris.clear()
	pieces_cleared.emit()
	EventBus.structure_nav_changed.emit(Rect2())


# --- 저장 ---

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	var ids := pieces.keys()
	ids.sort()
	for id: int in ids:
		list.append(pieces[id].save_state())
	return {"next_id": next_id, "pieces": list}


func load_state(d: Dictionary) -> void:
	clear_all()
	next_id = maxi(1, int(d.get("next_id", 1)))
	var list: Variant = d.get("pieces", [])
	if typeof(list) != TYPE_ARRAY:
		return
	for e: Variant in list:
		if typeof(e) != TYPE_DICTIONARY:
			continue
		var type := str(e.get("type", ""))
		var tier := str(e.get("tier", ""))
		var id := int(e.get("id", 0))
		if not StructureDB.has_piece(type) or not StructureDB.tiers_for(type).has(tier) or id <= 0 or pieces.has(id):
			continue
		var piece := StructurePiece.new()
		piece.setup(id, type, tier, float(e.get("depth", 1.0)))
		piece.transform = StructurePiece.xform_from_state(e)
		piece.hp = clampf(float(e.get("hp", piece.max_hp())), 1.0, piece.max_hp())
		piece.is_open = bool(e.get("open", false))
		piece.grounded = bool(e.get("grounded", false))
		piece.set_decor(str(e.get("finish", "")), str(e.get("color", "")))
		piece.set_mark(int(e.get("mark", 0)))
		piece.swing = -1 if int(e.get("swing", 1)) < 0 else 1
		add_child(piece)
		pieces[id] = piece
		piece.destroyed.connect(_on_piece_destroyed)
		next_id = maxi(next_id, id + 1)
	for id: int in pieces:
		pieces[id].supporters = find_supporters(pieces[id].type, pieces[id].global_transform)
	for p: StructurePiece in pieces.values():
		settle_on(p)
	_quiet = true
	recompute_stability(true, 0.001)
	_quiet = false
	for id: int in pieces:
		if StructureDB.piece_class(pieces[id].type) == "roof":
			pieces[id].set_roof_sides(_roof_sides(pieces[id]))
	pieces_reloaded.emit()
	EventBus.structure_nav_changed.emit(Rect2())
