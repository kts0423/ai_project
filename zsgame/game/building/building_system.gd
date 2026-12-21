## 플레이어 건축물 관리: 배치 판정(소켓 맞춤·지면·겹침·지지), 강화·수리·철거, 붕괴, 저장.
## 판정과 변경은 GameCommands를 통해서만 호출한다(서버 권한 구조).
class_name BuildingSystem
extends Node3D

const PERSIST_KEY := "structures"
const MATCH_POS := 0.06
const MATCH_ANGLE := 0.05
const MAX_FLOOR_HOPS := 1
const NEIGHBOR_RADIUS := 4.8
const QUERY_MASK := 1 | 4 | 8 | 16
const GROUND_MASK := 1

signal piece_placed(piece: StructurePiece)
signal piece_removed(piece_id: int, collapsed: bool)
## 모두 지움(불러오기 직전 등) / 불러오기로 한꺼번에 다시 만듦. 개별 신호는 보내지 않는다.
signal pieces_cleared
signal pieces_reloaded

var pieces: Dictionary = {}  # id -> StructurePiece
var next_id := 1


func _ready() -> void:
	add_to_group("persist")
	add_to_group("building_system")


## 배치 판정. aim = 레이캐스트 결과(collider, position, normal).
## 결과: {ok, reason, xform, depth, supporters}
func evaluate(type: String, aim: Dictionary, viewer_pos: Vector3, viewer_yaw: float, rot_steps := 0) -> Dictionary:
	var res := {"ok": false, "reason": "", "xform": Transform3D.IDENTITY, "depth": 1.0, "supporters": [], "grounded": false}
	if not StructureDB.has_piece(type):
		res["reason"] = L.t("알 수 없는 부품")
		return res
	if aim.is_empty() or aim.get("collider") == null:
		res["reason"] = L.t("놓을 곳을 바라보세요")
		return res
	var cls := StructureDB.piece_class(type)
	var col: Object = aim["collider"]
	var hit: Vector3 = aim["position"]
	var normal: Vector3 = aim.get("normal", Vector3.UP)
	var xf := Transform3D.IDENTITY
	var snapped := false
	if cls == "machine":
		var face_yaw := viewer_yaw + PI + rot_steps * PI * 0.5
		if col is StructurePiece:
			if not StructureDB.piece_class(col.type) in ["foundation", "floor"] or normal.y < 0.9:
				res["reason"] = L.t("토대·바닥 위나 평평한 땅에 놓아야 합니다")
				return res
			if bool(MachineDB.get_def(type).get("ground_only", false)):
				res["reason"] = L.t("땅에만 설치할 수 있습니다")
				return res
			# 토대 방향에 맞춰 90도 단위로
			var base_yaw := _yaw_of(col.global_transform.basis)
			var k := roundi(wrapf(face_yaw - base_yaw, -PI, PI) / (PI * 0.5))
			xf = Transform3D(Basis(Vector3.UP, base_yaw + k * PI * 0.5), hit)
		else:
			if col is ResourceNode or col is LootContainer or (col is Node and (col as Node).is_in_group("no_build")):
				res["reason"] = L.t("여기에는 놓을 수 없습니다")
				return res
			if normal.y < 0.9:
				res["reason"] = L.t("너무 가파른 곳")
				return res
			xf = Transform3D(Basis(Vector3.UP, face_yaw), hit)
			res["grounded"] = true
	elif col is StructurePiece and not StructureDB.sockets(col.type, cls).is_empty():
		xf = _pick_socket(col, cls, hit, viewer_pos, viewer_yaw, rot_steps)
		snapped = true
	elif StructureDB.is_free_placeable(type) and (cls == "spikes" or not col is StructurePiece):
		if normal.y < 0.6:
			res["reason"] = L.t("너무 가파른 곳")
			return res
		xf = Transform3D(Basis(Vector3.UP, viewer_yaw + rot_steps * PI * 0.5), hit)
	else:
		res["reason"] = L.t("토대·벽·바닥에 붙여야 합니다") if not col is StructurePiece else L.t("여기에는 붙일 수 없습니다")
		return res
	res["xform"] = xf
	# 토대: 지면 높이에 맞춰 윗면 높이와 깊이를 정한다
	if cls == "foundation":
		var hs := _ground_heights(xf)
		if hs.is_empty():
			res["reason"] = L.t("아래에 땅이 없습니다")
			return res
		if hs.has(INF):
			res["reason"] = L.t("기존 건물 위에는 지을 수 없습니다")
			return res
		var hi: float = hs.max()
		var lo: float = hs.min()
		var top := xf.origin.y if snapped else hi + 0.1
		if hi > top + 0.05:
			res["reason"] = L.t("땅이 토대보다 높습니다")
			return res
		var depth := top - lo + 0.5
		if depth > 4.0:
			res["reason"] = L.t("경사가 너무 심합니다")
			return res
		xf.origin.y = top
		res["depth"] = depth
		res["xform"] = xf
	elif cls == "spikes":
		xf.origin.y -= 0.05
		res["xform"] = xf
	# 겹침
	var q := StructureDB.query_box(type)
	var shape := BoxShape3D.new()
	shape.size = q["size"]
	var params := PhysicsShapeQueryParameters3D.new()
	params.shape = shape
	params.transform = xf * (q["xform"] as Transform3D)
	# 가시 울타리는 경사진 땅에도 놓이므로 지형(1층)은 빼고 본다
	params.collision_mask = QUERY_MASK & ~1 if cls == "spikes" else QUERY_MASK
	var hits := get_world_3d().direct_space_state.intersect_shape(params, 4)
	if not hits.is_empty():
		res["reason"] = L.t("다른 물체와 겹칩니다")
		return res
	# 지지
	var sup := find_supporters(type, xf)
	res["supporters"] = sup
	if not StructureDB.is_grounded(type) and not res["grounded"]:
		if sup.is_empty():
			res["reason"] = L.t("받칠 것이 없습니다")
			return res
		if cls == "floor" and _floor_hops_from(sup) > MAX_FLOOR_HOPS:
			res["reason"] = L.t("받침 없이 너무 멀리 뻗었습니다")
			return res
	res["ok"] = true
	return res


func _pick_socket(parent: StructurePiece, cls: String, hit: Vector3, viewer_pos: Vector3, viewer_yaw: float, rot_steps: int) -> Transform3D:
	var best: Dictionary = {}
	var best_d := INF
	var view_fwd := Vector3(-sin(viewer_yaw), 0, -cos(viewer_yaw))
	for s: Dictionary in StructureDB.sockets(parent.type, cls):
		var g: Transform3D = parent.global_transform * (s["xform"] as Transform3D)
		var d := g.origin.distance_to(hit)
		if cls == "stairs":
			# 같은 자리의 4방향 중 바라보는 방향으로 오르는 것
			d = -(-g.basis.z).dot(view_fwd)
		if d < best_d - 0.001:
			best_d = d
			best = s
	var xf: Transform3D = parent.global_transform * (best["xform"] as Transform3D)
	if best.get("flip", false):
		# 벽류: 앞면(+Z)이 보는 사람 쪽으로
		if xf.basis.z.dot(viewer_pos - xf.origin) < 0.0:
			xf.basis = xf.basis * Basis(Vector3.UP, PI)
		if rot_steps % 2 == 1:
			xf.basis = xf.basis * Basis(Vector3.UP, PI)
	elif cls == "stairs" and rot_steps != 0:
		xf.basis = xf.basis * Basis(Vector3.UP, rot_steps * PI * 0.5)
	return xf


## 모서리 4곳과 가운데의 지면 높이(구조물 제외). 하나라도 땅이 없으면 빈 배열.
func _ground_heights(xf: Transform3D) -> Array:
	var space := get_world_3d().direct_space_state
	var out: Array = []
	var h := StructureDB.G * 0.5 - 0.05
	for p: Vector3 in [Vector3(-h, 0, -h), Vector3(h, 0, -h), Vector3(h, 0, h), Vector3(-h, 0, h), Vector3.ZERO]:
		var w := xf * p
		var q := PhysicsRayQueryParameters3D.create(Vector3(w.x, xf.origin.y + 6.0, w.z), Vector3(w.x, xf.origin.y - 60.0, w.z), GROUND_MASK)
		var r := space.intersect_ray(q)
		# 나무·바위·상자는 땅이 아니므로 건너뛰고 그 아래를 본다(겹침은 따로 검사)
		var tries := 0
		while not r.is_empty() and tries < 4 and (r["collider"] is ResourceNode or r["collider"] is LootContainer):
			q.exclude = q.exclude + [r["rid"]]
			r = space.intersect_ray(q)
			tries += 1
		if r.is_empty():
			return []
		if r["collider"] is Node and (r["collider"] as Node).is_in_group("no_build"):
			return [INF]
		out.append(r["position"].y)
	return out


## xf 자리에 type 부품을 놓으면 받쳐 줄 기존 부품 id들.
func find_supporters(type: String, xf: Transform3D) -> Array[int]:
	var cls := StructureDB.piece_class(type)
	var out: Array[int] = []
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if p.global_position.distance_to(xf.origin) > NEIGHBOR_RADIUS:
			continue
		if cls == "machine":
			if _carries_machine(p, xf.origin):
				out.append(id)
		elif _offers(p, cls, type, xf):
			out.append(id)
	return out


## 토대·바닥 윗면에 기계 기준점이 올라가 있는가.
func _carries_machine(p: StructurePiece, point: Vector3) -> bool:
	if not StructureDB.piece_class(p.type) in ["foundation", "floor"]:
		return false
	var local := p.global_transform.affine_inverse() * point
	var h := StructureDB.G * 0.5 + 0.05
	return absf(local.x) <= h and absf(local.z) <= h and absf(local.y) <= 0.1


static func _yaw_of(b: Basis) -> float:
	return atan2(-b.z.x, -b.z.z)


func _grounded(p: StructurePiece) -> bool:
	return StructureDB.is_grounded(p.type) or p.grounded


func _offers(p: StructurePiece, cls: String, type: String, xf: Transform3D) -> bool:
	var period := _yaw_period(cls)
	for s: Dictionary in StructureDB.sockets(p.type, cls):
		var g: Transform3D = p.global_transform * (s["xform"] as Transform3D)
		if g.origin.distance_to(xf.origin) > MATCH_POS:
			continue
		if _yaw_match(g.basis, xf.basis, period):
			return true
	return false


static func _yaw_period(cls: String) -> float:
	match cls:
		"foundation", "floor":
			return PI * 0.5
		"wall":
			return PI
	return TAU


static func _yaw_match(a: Basis, b: Basis, period: float) -> bool:
	var ya := atan2(-a.z.x, -a.z.z)
	var yb := atan2(-b.z.x, -b.z.z)
	var d := fposmod(ya - yb, period)
	return d < MATCH_ANGLE or period - d < MATCH_ANGLE


func _floor_hops_from(sup: Array[int]) -> int:
	var best := 1 << 20
	for id in sup:
		var s: StructurePiece = pieces.get(id)
		if s == null:
			continue
		var sc := StructureDB.piece_class(s.type)
		if sc == "wall":
			best = 0
		elif sc == "floor":
			best = mini(best, s.hops + 1)
	return best


## 실제 배치(판정은 이미 통과했다고 가정).
func place(type: String, xf: Transform3D, depth := 1.0, tier := "", p_id := 0, grounded := false) -> StructurePiece:
	var piece := StructurePiece.new()
	var id := p_id if p_id > 0 else next_id
	next_id = maxi(next_id, id + 1)
	piece.setup(id, type, tier if not tier.is_empty() else StructureDB.first_tier(type), depth)
	piece.grounded = grounded
	piece.transform = xf
	add_child(piece)
	pieces[id] = piece
	piece.destroyed.connect(_on_piece_destroyed)
	_link(piece)
	recompute_stability(false)
	piece_placed.emit(piece)
	EventBus.structure_nav_changed.emit(piece.nav_rect())
	return piece


## 새 부품과 이웃 사이의 지지 관계를 양쪽으로 연결한다.
func _link(piece: StructurePiece) -> void:
	piece.supporters = find_supporters(piece.type, piece.global_transform)
	var cls := StructureDB.piece_class(piece.type)
	for id: int in pieces:
		var other: StructurePiece = pieces[id]
		if other == piece or other.global_position.distance_to(piece.global_position) > NEIGHBOR_RADIUS:
			continue
		var ocls := StructureDB.piece_class(other.type)
		if _offers(piece, ocls, other.type, other.global_transform) and not other.supporters.has(piece.piece_id):
			other.supporters.append(piece.piece_id)
	if cls == "floor":
		piece.hops = _floor_hops_from(piece.supporters)


## 땅에서부터 지지가 이어지는지 다시 계산. 끊긴 부품 목록을 돌려주고, collapse면 부순다.
func recompute_stability(collapse := true) -> Array[StructurePiece]:
	var state := {}  # id -> hops
	for id: int in pieces:
		if _grounded(pieces[id]):
			state[id] = 0
	var changed := true
	var guard := 0
	while changed and guard < 1000:
		changed = false
		guard += 1
		for id: int in pieces:
			var p: StructurePiece = pieces[id]
			if _grounded(p):
				continue
			var is_floor := StructureDB.piece_class(p.type) == "floor"
			var best := 1 << 20
			for s_id in p.supporters:
				if not state.has(s_id):
					continue
				var s: StructurePiece = pieces.get(s_id)
				if s == null:
					continue
				var h := 0
				if is_floor:
					h = (int(state[s_id]) + 1) if StructureDB.piece_class(s.type) == "floor" else 0
				best = mini(best, h)
			if best <= (MAX_FLOOR_HOPS if is_floor else 0) and (not state.has(id) or best < int(state[id])):
				state[id] = best
				changed = true
	var loose: Array[StructurePiece] = []
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if state.has(id):
			p.hops = int(state[id])
		else:
			loose.append(p)
	if collapse:
		for p in loose:
			_remove(p, true)
	return loose


func _on_piece_destroyed(piece: StructurePiece) -> void:
	destroy(piece)


## 부품을 부순다(내구도 0, 철거). 받침이 끊긴 부품도 무너진다. 무너진 부품 수를 돌려준다.
func destroy(piece: StructurePiece) -> int:
	if piece == null or not pieces.has(piece.piece_id):
		return 0
	Sfx.play("break", piece.global_position + Vector3.UP * 0.5)
	Fx.burst("debris", piece.global_position + Vector3.UP * 0.8)
	Fx.burst("dust", piece.global_position + Vector3.UP * 0.3)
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
	if piece.is_inside_tree():
		piece.get_parent().remove_child(piece)
	piece.queue_free()
	piece_removed.emit(id, collapsed)
	EventBus.structure_nav_changed.emit(area)


func get_piece(id: int) -> StructurePiece:
	return pieces.get(id)


func upgrade_cost(piece: StructurePiece) -> Dictionary:
	var nt := StructureDB.next_tier(piece.type, piece.tier)
	return StructureDB.cost(piece.type, nt) if not nt.is_empty() else {}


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
		add_child(piece)
		pieces[id] = piece
		piece.destroyed.connect(_on_piece_destroyed)
		next_id = maxi(next_id, id + 1)
	for id: int in pieces:
		pieces[id].supporters = find_supporters(pieces[id].type, pieces[id].global_transform)
	recompute_stability(true)
	pieces_reloaded.emit()
	EventBus.structure_nav_changed.emit(Rect2())
