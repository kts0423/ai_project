## 플레이어 건축물 관리: 배치 판정(소켓 맞춤·지면·겹침·안정도), 강화·수리·철거, 붕괴, 저장.
## 판정과 변경은 GameCommands를 통해서만 호출한다(서버 권한 구조).
class_name BuildingSystem
extends Node3D

const PERSIST_KEY := "structures"
const NEIGHBOR_RADIUS := 5.1  # 차고 문틀(높이 4.5m) 위의 바닥까지 닿는 거리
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
const STABILITY_CAP := 0.97  # 여럿이 받쳐도 가장 튼튼한 받침보다 튼튼할 수는 없다

signal piece_placed(piece: StructurePiece)
signal piece_removed(piece_id: int, collapsed: bool)
## 모두 지움(불러오기 직전 등) / 불러오기로 한꺼번에 다시 만듦. 개별 신호는 보내지 않는다.
signal pieces_cleared
signal pieces_reloaded

var placer := PiecePlacer.new(self)  ## 놓을 자리 고르기
var pieces: Dictionary = {}  # id -> StructurePiece
var next_id := 1
var debris := DebrisField.new()  ## 부서지고 무너지는 조각의 물리
var _quiet := false  # 불러오는 중에는 무너져도 조각을 만들지 않는다


func _ready() -> void:
	debris.name = "Debris"
	add_child(debris)
	add_to_group("persist")
	add_to_group("building_system")


## 이 담(대문) 위의 철조망. 없으면 null.
func wire_on(host: StructurePiece) -> StructurePiece:
	for id: int in pieces:
		var p: StructurePiece = pieces[id]
		if p.type == "wire_top" and p.supporters.has(host.piece_id):
			return p
	return null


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
			var gap := PiecePlacer._face_gap(host, p.global_position, z, 1.2)
			if gap != INF and absf(gap) > 0.01:
				p.global_position += z * gap
				p.tell_changed()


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
			if PiecePlacer._holds_sign(p) and PiecePlacer._touches(p, xf.origin, xf.basis.z):
				out.append(id)
		elif placer.offers(p, type, xf):
			out.append(id)
	return out


## 토대·바닥 윗면에 기계 기준점이 올라가 있는가.
func _carries_machine(p: StructurePiece, point: Vector3) -> bool:
	if not StructureDB.piece_class(p.type) in ["foundation", "floor"] or p.type.ends_with("_frame"):
		return false
	var local := p.global_transform.affine_inverse() * point
	var deck := PieceShapes.inset(PieceShapes.deck_outline(PieceShapes.is_tri(p.type)), -0.05)
	return absf(local.y) <= 0.1 and Geometry2D.is_point_in_polygon(Vector2(local.x, -local.z), deck)


func _grounded(p: StructurePiece) -> bool:
	return StructureDB.is_grounded(p.type) or p.grounded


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
	_settle_new(piece)
	piece.tell_changed()
	return piece


## 새 부품과 이웃 사이의 지지 관계를 양쪽으로 연결한다.
func _link(piece: StructurePiece) -> void:
	piece.supporters = find_supporters(piece.type, piece.global_transform)
	for id: int in pieces:
		var other: StructurePiece = pieces[id]
		if other == piece or other.global_position.distance_to(piece.global_position) > NEIGHBOR_RADIUS:
			continue
		if placer.offers(piece, other.type, other.global_transform) and not other.supporters.has(piece.piece_id):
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
		var yaw := absf(wrapf(PiecePlacer._yaw_of(rel.basis), -PI, PI))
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
	Net.world.sound("break", piece.global_position + Vector3.UP * 0.5)
	Net.world.burst("debris", piece.global_position + Vector3.UP * 0.8)
	Net.world.burst("dust", piece.global_position + Vector3.UP * 0.3)
	debris.shatter_piece(piece, from, power)
	_remove(piece, false)
	return recompute_stability(true).size()


func _remove(piece: StructurePiece, collapsed: bool) -> void:
	var id := piece.piece_id
	if not pieces.has(id):
		return
	pieces.erase(id)
	Net.world.note(NetWorld.PIECES, id, NetWorld.FELL if collapsed else NetWorld.BROKEN)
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
	out.tell_changed()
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
			piece.tell_changed()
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
		piece.tell_changed()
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


## 저장된 상태로 부품 하나를 세운다. 읽을 수 없거나 그 번호가 이미 있으면 null.
func _raise(e: Variant) -> StructurePiece:
	if not _is_piece_state(e) or pieces.has(int(e["id"])):
		return null
	var id := int(e["id"])
	var piece := StructurePiece.new()
	piece.setup(id, str(e["type"]), str(e["tier"]), float(e.get("depth", 1.0)))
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
	return piece


static func _is_piece_state(e: Variant) -> bool:
	return e is Dictionary and int(e.get("id", 0)) > 0 and StructureDB.has_piece(str(e.get("type", ""))) and StructureDB.tiers_for(str(e["type"])).has(str(e.get("tier", "")))


## 손님: 방장이 보낸 것을 따른다 {번호: 상태, 또는 없어진 까닭(NetWorld)}. 무너질지는 방장이 이미 정했으므로 여기서는 셈하지 않는다.
func follow(part: Dictionary) -> void:
	for id: Variant in part:
		var piece := get_piece(int(id))
		var e: Variant = part[id]
		if e is int:
			if piece != null:
				if e == NetWorld.FELL:
					debris.drop_piece(piece)
				else:
					debris.shatter_piece(piece, null, 1.6)
				_remove(piece, e == NetWorld.FELL)
		elif _is_piece_state(e) and int(e["id"]) == int(id):
			if piece != null and piece.type == str(e["type"]):
				piece.follow(e)
				settle_on(piece)
				_refresh_roof_sides(piece)
				continue
			if piece != null:
				_remove(piece, false)
			var made := _raise(e)
			_link(made)
			_settle_new(made)
	recompute_stability(false)


## 막 세워 이웃과 이은 부품: 지붕 옆 막이와 걸린 것을 맞추고 알린다.
func _settle_new(piece: StructurePiece) -> void:
	_refresh_roof_sides(piece)
	for host_id in piece.supporters:
		settle_on(pieces[host_id])
	piece_placed.emit(piece)
	if not piece.nav_solids().is_empty():  # 벽에 걸린 것은 길과 상관없다
		EventBus.structure_nav_changed.emit(piece.nav_rect())


func load_state(d: Dictionary) -> void:
	clear_all()
	next_id = maxi(1, int(d.get("next_id", 1)))
	var list: Variant = d.get("pieces", [])
	if typeof(list) != TYPE_ARRAY:
		return
	for e: Variant in list:
		_raise(e)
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
