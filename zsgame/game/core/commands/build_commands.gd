## 건축 요청: 놓기·올리기·돌리기·칠하기·수리·철거·문 여닫기.
class_name BuildCommands
extends CommandGroup

const GARAGE_REACH := 12.0  # 차를 탄 채 차고 문을 여닫을 수 있는 거리(m)


## 건축 메뉴 항목(부품 또는 기계)이 잠겼는지 확인.
func _place_tech_ok(player: Node, type: String) -> bool:
	return GameCommands.craft.tech_ok(player, "machines" if StructureDB.machine_menu.has(type) else "pieces", type)


## 부품 배치(항상 첫 등급으로). aim = 플레이어 시선 레이캐스트 결과 + 시선(from, dir)과 그때 선 자리(stand)·몸 방향(yaw). 결과 {ok, reason, piece}
func request_place(player: Node, type: String, aim: Dictionary, rot_steps := 0) -> Dictionary:
	if Net.body.asks(player, &"request_place", [type, aim, rot_steps]):
		return {"ok": false, "reason": "", "piece": null}
	var out := {"ok": false, "reason": "", "piece": null}
	var bs := _building_system()
	if not _alive(player) or bs == null:
		out["reason"] = L.t("지금은 지을 수 없습니다")
		return out
	if aim.is_empty() or (aim.has("position") and player.get_eye_position().distance_to(aim["position"]) > MAX_BUILD_DISTANCE):
		out["reason"] = L.t("너무 멉니다")
		return out
	if not _place_tech_ok(player, type):
		out["reason"] = L.t("연구 필요")
		return out
	var ev := bs.placer.evaluate(type, aim, aim.get("stand", player.global_position), aim.get("yaw", player.rotation.y), rot_steps)
	if not ev["ok"]:
		out["reason"] = ev["reason"]
		player.tell(ev["reason"])
		return out
	var tier := StructureDB.first_tier(type)
	var c := StructureDB.cost(type, tier)
	if not _has_all(player, c):
		out["reason"] = L.t("재료 부족: %s") % lack_text(player, c)
		player.tell(out["reason"])
		return out
	_take_all(player, c)
	out["piece"] = bs.place(type, ev["xform"], ev["depth"], tier, 0, bool(ev.get("grounded", false)))
	if out["piece"] != null:
		Net.world.sound("build_place", out["piece"].global_position)
		Net.world.burst("dust", out["piece"].global_position + Vector3.UP * 0.2)
		if out["piece"].is_bed():
			GameCommands.rest.set_home_bed(player, out["piece"])
		EventBus.structure_built.emit(type)
	out["ok"] = true
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return out


func _piece_ok(player: Node, piece: Node) -> bool:
	if not _alive(player) or not is_instance_valid(piece) or not piece is StructurePiece:
		return false
	var bs := _building_system()
	if bs == null or bs.get_piece(piece.piece_id) != piece:
		return false
	var eye: Vector3 = player.get_eye_position()
	return eye.distance_to(piece.closest_point(eye)) <= MAX_BUILD_DISTANCE


## 등급 올리기(잔가지→나무→돌→철→강철). tier를 비우면 바로 다음 등급, 정하면 중간을 건너뛰고 그 등급으로.
func request_upgrade(player: Node, piece: Node, tier := "") -> bool:
	if Net.body.asks(player, &"request_upgrade", [piece, tier]):
		return false
	if not _piece_ok(player, piece):
		return false
	var nt := tier if not tier.is_empty() else StructureDB.next_tier(piece.type, piece.tier)
	if not StructureDB.higher_tiers(piece.type, piece.tier).has(nt):
		player.tell(L.t("더 강화할 수 없습니다"))
		return false
	if not GameCommands.craft.tech_ok(player, "tiers", nt):
		return false
	var c := StructureDB.cost(piece.type, nt)
	if not _has_all(player, c):
		player.tell(L.t("재료 부족: %s") % lack_text(player, c))
		return false
	_take_all(player, c)
	piece.set_tier(nt)
	_building_system().settle_on(piece)
	Net.world.sound(Sfx.hit_sound_for_tier(nt), piece.global_position + Vector3.UP)
	player.tell(L.josa(L.t("%s(으)로 강화") % piece.display_name()))
	EventBus.structure_upgraded.emit(piece)
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return true


## 놓인 부품 돌리기(벽 앞뒤, 계단·지붕 방향). 재료는 들지 않는다.
func request_rotate(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_rotate", [piece]):
		return false
	if not _piece_ok(player, piece):
		return false
	if not _building_system().rotate_piece(piece):
		player.tell(L.t("이 부품은 돌릴 수 없습니다"))
		return false
	Net.world.sound("build_place", piece.global_position)
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return true


## 칠할 수 없는 까닭. 칠할 수 있으면 "".
func paint_block(piece: StructurePiece) -> String:
	if DecorDB.can_paint(piece):
		return ""
	return L.t("칠할 수 없는 물건입니다") if piece.is_machine() or piece.is_outer() or StructureDB.piece_class(piece.type) == "spikes" else L.t("칠하려면 먼저 망치로 강화하세요")


## 페인트 붓: 색("" = 원래 색)이나 겉면("" = 등급 기본)을 바꾼다. null이면 그대로 둔다. 재료는 들지 않는다.
## area면 이어진 같은 종류를 모두. 바뀐 부품 수.
func request_paint(player: Node, piece: Node, color: Variant, finish: Variant = null, area := false) -> int:
	if Net.body.asks(player, &"request_paint", [piece, color, finish, area]):
		return 0
	if not _piece_ok(player, piece):
		return 0
	var why := paint_block(piece)
	if why.is_empty() and color is String and not color.is_empty() and not (DecorDB.has_color(color) and player.tech.knows_paint(color)):
		why = L.t("모르는 색입니다. 페인트 통을 찾아 여세요")
	if not why.is_empty():
		player.tell(why)
		return 0
	var list: Array[StructurePiece] = [piece]
	if area:
		list = _building_system().connected_same(piece, DecorDB.area_max())
	var n := 0
	for p in list:
		var c: String = p.color if color == null else color
		var f: String = p.finish if finish == null else finish
		if not f.is_empty() and not DecorDB.has_finish(f, p.tier):
			continue  # 등급이 달라 이 겉면이 없는 부품
		if c == p.color and f == p.finish:
			continue
		p.set_decor(f, c)
		n += 1
	if n > 0:
		Net.world.sound("brush", piece.global_position + Vector3.UP)
		if n > 1:
			player.tell(L.t("%d개를 꾸몄습니다") % n)
	return n


## 간판·액자의 그림 고르기. 재료는 들지 않는다.
func request_set_mark(player: Node, piece: Node, mark: int) -> bool:
	if Net.body.asks(player, &"request_set_mark", [piece, mark]):
		return false
	if not _piece_ok(player, piece) or mark < 0 or mark >= OuterShapes.marks_for(piece.type).size() or piece.mark == mark:
		return false
	piece.set_mark(mark)
	Net.world.sound("brush", piece.global_position)
	return true


func request_repair(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_repair", [piece]):
		return false
	if not _piece_ok(player, piece):
		return false
	var c := _building_system().repair_cost(piece)
	if c.is_empty():
		player.tell(L.t("수리할 필요가 없습니다"))
		return false
	if not _has_all(player, c):
		player.tell(L.t("재료 부족: %s") % lack_text(player, c))
		return false
	_take_all(player, c)
	piece.repair_full()
	Net.world.sound("build_place", piece.global_position)
	player.tell(L.t("%s 수리 완료") % piece.display_name())
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return true


## 철거: 현재 내구도 비율만큼 재료 일부를 돌려받는다. 받치던 부품은 무너진다.
func request_demolish(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_demolish", [piece]):
		return false
	if not _piece_ok(player, piece):
		return false
	var bs := _building_system()
	var back := bs.refund(piece)
	var pname: String = piece.display_name()
	# 기계 안의 물건(붙은 컨베이어 위 물건 포함)도 돌려받는다
	var fs := _factory()
	var wear := {}
	if fs != null and piece.is_machine():
		FactorySim._merge(back, fs.detach_machine(piece.piece_id))
		wear = fs.sim.last_removed_wear
	_give_or_drop(player, back, piece.global_position + Vector3.UP * 0.5, wear)
	var fell := bs.destroy(piece)
	player.tell(L.t("%s 철거%s") % [pname, (L.t(" (받침 잃은 %d개 붕괴)") % fell) if fell > 0 else ""])
	return true


func request_toggle_door(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_toggle_door", [piece]):
		return false
	if not _alive(player) or not is_instance_valid(piece) or not piece is StructurePiece or not piece.is_door():
		return false
	if player.seat.driving != null:  # 차 안에서는 가까운 차고 문·대문만(request_garage)
		if not piece.is_drive_door() or garage_ahead(player) != piece:
			return false
	elif not _in_reach(player, piece):
		return false
	if piece.is_open and piece.is_hole_blocked():
		player.tell(L.t("문 밑에 무언가 있어 닫을 수 없습니다") if piece.is_drive_door() else L.t("해치에 누가 있어 닫을 수 없습니다"))
		return false
	var who: Vector3 = player.seat.driving.global_position if player.seat.driving != null else player.global_position
	if not piece.is_open and piece.is_outer_gate() and piece.is_sweep_blocked(piece.swing_from(who)):
		player.tell(L.t("문이 열릴 자리에 차가 있습니다"))
		return false
	piece.set_open(not piece.is_open, who)
	EventBus.noise_emitted.emit(piece.global_position, 3.0)
	Net.world.sound(piece.door_sound(), piece.global_position + Vector3.UP)
	return true


## 차를 탄 채 여닫을 수 있는 차고 문이나 대문: GARAGE_REACH 안에서 가장 가까운 것. 없으면 null.
func garage_ahead(player: Node) -> StructurePiece:
	var bs := _building_system()
	if bs == null or player.seat.driving == null:
		return null
	var at: Vector3 = player.seat.driving.global_position
	var best: StructurePiece = null
	var best_d := GARAGE_REACH
	for p: StructurePiece in bs.pieces.values():
		if p.is_drive_door():
			var d := p.closest_point(at).distance_to(at)
			if d < best_d:
				best = p
				best_d = d
	return best
