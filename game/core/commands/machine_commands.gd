## 기계와 보관함 요청: 넣고 꺼내기·제작법·분류기·전기 장치·연결선.
class_name MachineCommands
extends CommandGroup


func request_open_machine(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_open_machine", [piece]):
		return false
	if _machine_ok(player, piece) == null:
		return false
	player.on_screen(EventBus.machine_opened, piece)
	return true


## 플레이어 → 기계. 넣은 개수.
func request_machine_insert(player: Node, piece: Node, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_machine_insert", [piece, item, qty]):
		return 0
	var m := _machine_ok(player, piece)
	if m == null:
		return 0
	var have: int = player.inventory.count_item(item)
	var want := have if qty < 0 else mini(qty, have)
	var n := _factory().sim.insert(m, item, want, player.inventory.peek_wear(item, want))
	if n > 0:
		player.inventory.remove_item(item, n)
		var sound := Garden.insert_sound(m, item)
		if not sound.is_empty():
			Net.world.sound(sound, m.pos + Vector3.UP * 0.5)
		player.tell(L.t("%s x%d 넣음") % [ItemDB.get_display_name(item), n])
	elif want > 0:
		player.tell(L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return n


## 빠른 칸을 뺀 가방의 물건을 보관함에 모두 넣는다(빠른 칸에도 있는 종류는 남김). 넣은 종류 수.
func request_machine_insert_all(player: Node, piece: Node) -> int:
	if Net.body.asks(player, &"request_machine_insert_all", [piece]):
		return 0
	var m := _machine_ok(player, piece)
	if m == null:
		return 0
	var kinds := 0
	for item in _factory().sim.bag_items_for(m, player.inventory):
		var have: int = player.inventory.count_item(item)
		var n := _factory().sim.insert(m, item, have, player.inventory.peek_wear(item, have))
		if n > 0:
			player.inventory.remove_item(item, n)
			kinds += 1
	player.tell(L.t("%d종 넣음") % kinds if kinds > 0 else L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return kinds


## 둘레 보관함들(가까운 것부터). 손이 닿는 보관함에서만 쓸 수 있고, 아니면 빈 목록.
func _stores_around(player: Node, piece: Node) -> Array[FactorySim.Machine]:
	var none: Array[FactorySim.Machine] = []
	var m := _machine_ok(player, piece)
	return StorageNet.near(_factory().sim, m.pos) if StorageNet.is_store(m) else none


## 가방의 물건을 둘레 보관함의 제자리로 나눠 넣는다(빠른 칸 물건은 남김). StorageNet.put_away의 결과.
func request_put_away(player: Node, piece: Node) -> Dictionary:
	if Net.body.asks(player, &"request_put_away", [piece]):
		return {"kinds": 0, "stores": 0, "left": 0}
	var stores := _stores_around(player, piece)
	var r := StorageNet.put_away(_factory().sim, stores, player.inventory) if not stores.is_empty() else {"kinds": 0, "stores": 0, "left": 0}
	if stores.is_empty():
		return r
	if r["kinds"] > 0:
		player.tell(L.t("보관함 %d곳에 %d종을 나눠 넣었습니다") % [r["stores"], r["kinds"]])
	if r["left"] > 0:
		player.tell(L.t("%d종은 넣을 곳이 없습니다. 보관함에 맡을 갈래를 정하거나 하나를 먼저 넣어 두세요") % r["left"])
	elif r["kinds"] == 0:
		player.tell(L.t("나눠 넣을 물건이 없습니다"))
	return r


## 둘레 보관함끼리 물건을 제자리로 옮긴다. 옮긴 개수.
func request_tidy(player: Node, piece: Node) -> int:
	if Net.body.asks(player, &"request_tidy", [piece]):
		return 0
	var stores := _stores_around(player, piece)
	if stores.is_empty():
		return 0
	var n := StorageNet.tidy(_factory().sim, stores)
	player.tell(L.t("보관함 %d곳을 정리했습니다(옮긴 물건 %d개)") % [stores.size(), n] if n > 0 else L.t("이미 정리되어 있습니다"))
	return n


## 보관함이 맡을 갈래를 켜고 끈다(정리할 때만 쓰고, 손이나 컨베이어로 넣는 것은 막지 않는다).
func request_store_group(player: Node, piece: Node, group: String) -> bool:
	if Net.body.asks(player, &"request_store_group", [piece, group]):
		return false
	var m := _machine_ok(player, piece)
	if not StorageNet.is_store(m) or not ItemGroups.IDS.has(group):
		return false
	if not m.keeps.erase(group):
		m.keeps[group] = true
	_factory().refresh_sign(piece.piece_id)
	return true


## 둘레 보관함 어디에 있든 꺼낸다(모아 보기). piece는 손이 닿는 보관함. 꺼낸 개수.
func request_take_around(player: Node, piece: Node, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_take_around", [piece, item, qty]):
		return 0
	var sim := _factory().sim if _factory() != null else null
	var got := 0
	for m in _stores_around(player, piece):
		var want: int = player.inventory.room_for(item)
		if qty >= 0:
			want = mini(want, qty - got)
		if want <= 0:
			break
		var n := sim.take(m, item, want)
		if n > 0:
			player.inventory.add_item(item, n, sim.last_taken_wear)
			got += n
	player.tell(L.t("%s x%d 꺼냄") % [ItemDB.get_display_name(item), got] if got > 0 else L.t("인벤토리가 가득 찼습니다"))
	return got


## 기계 → 플레이어. 꺼낸 개수(인벤토리가 차면 나머지는 기계에 남음).
func request_machine_take(player: Node, piece: Node, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_machine_take", [piece, item, qty]):
		return 0
	var m := _machine_ok(player, piece)
	if m == null:
		return 0
	var fs := _factory()
	var have := int(m.outputs.get(item, 0)) + int(m.inputs.get(item, 0))
	var want := have if qty < 0 else mini(qty, have)
	if want <= 0:
		return 0
	# 들어가는 만큼만 꺼낸다(무기·도구는 닳은 정도 그대로)
	var n: int = fs.sim.take(m, item, mini(want, player.inventory.room_for(item)))
	if n > 0:
		player.inventory.add_item(item, n, fs.sim.last_taken_wear)
		if m.def.has("garden") and not CropDB.of_item(item).is_empty():
			Net.world.sound("harvest_crop", m.pos + Vector3.UP * 0.5)
	if n > 0:
		player.tell(L.t("%s x%d 꺼냄") % [ItemDB.get_display_name(item), n])
	else:
		player.tell(L.t("인벤토리가 가득 찼습니다"))
	return n


func request_machine_recipe(player: Node, piece: Node, recipe_id: String) -> bool:
	if Net.body.asks(player, &"request_machine_recipe", [piece, recipe_id]):
		return false
	var m := _machine_ok(player, piece)
	if m == null:
		return false
	if m.def.has("garden"):
		if not _factory().sim.set_recipe(m, recipe_id):
			return false
		player.tell(L.t("다음에 심기: %s") % CropDB.crop_name(recipe_id))
		return true
	if not GameCommands.craft.tech_ok(player, "recipes", recipe_id):
		return false
	if not _factory().sim.set_recipe(m, recipe_id):
		return false
	player.tell(L.t("제작법: %s") % CraftingDB.get_display_name(recipe_id))
	return true


## 이 기계(자원 분류기)에서 나가는 컨베이어. 아니면 null.
func _link_from(player: Node, piece: Node, link_id: int) -> FactorySim.Link:
	var m := _machine_ok(player, piece)
	var l: FactorySim.Link = _factory().sim.links.get(link_id) if m != null else null
	return l if l != null and l.from_id == m.id else null


## 자원 분류기에서 나가는 컨베이어에 아이템을 맡기거나 뺀다("" = 모두 빼고 나머지를 보냄).
func request_sorter_pick(player: Node, piece: Node, link_id: int, item: String, on := true) -> bool:
	if Net.body.asks(player, &"request_sorter_pick", [piece, link_id, item, on]):
		return false
	var l := _link_from(player, piece, link_id)
	return l != null and _factory().sim.set_pick(l, item, on)


## 맡긴 아이템을 most개까지만 채우고 least개로 줄면 다시 채운다(most 0 = 제한 없음).
func request_sorter_limit(player: Node, piece: Node, link_id: int, item: String, least: int, most: int) -> bool:
	if Net.body.asks(player, &"request_sorter_limit", [piece, link_id, item, least, most]):
		return false
	var l := _link_from(player, piece, link_id)
	return l != null and _factory().sim.set_limit(l, item, least, most)


## 스위치·타이머·배터리 계기에 같은 전력망의 기계를 맡기거나 뺀다.
func request_control_targets(player: Node, piece: Node, ids: Array, on: bool) -> bool:
	if Net.body.asks(player, &"request_control_targets", [piece, ids, on]):
		return false
	var m := _machine_ok(player, piece)
	return m != null and PowerControl.set_targets(_factory().sim, m, ids, on)


## 타이머의 시각, 배터리 계기의 양을 정한다(turns_on이면 켜는 쪽).
func request_control_mark(player: Node, piece: Node, turns_on: bool, value: int) -> bool:
	if Net.body.asks(player, &"request_control_mark", [piece, turns_on, value]):
		return false
	var m := _machine_ok(player, piece)
	if m == null or not PowerControl.set_mark(m, turns_on, value):
		return false
	Net.world.sound("timer_dial", piece.global_position + Vector3.UP)
	return true


## 전력 분배기로 기계가 전기를 받는 순위(1~3)를 정한다.
func request_power_rank(player: Node, piece: Node, ids: Array, rank: int) -> bool:
	if Net.body.asks(player, &"request_power_rank", [piece, ids, rank]):
		return false
	var m := _machine_ok(player, piece)
	return m != null and PowerControl.set_rank(_factory().sim, m, ids, rank)


## 전력 분배기의 순위 하나를 통째로 끄거나 다시 켠다.
func request_power_row(player: Node, piece: Node, row: int) -> bool:
	if Net.body.asks(player, &"request_power_row", [piece, row]):
		return false
	var m := _machine_ok(player, piece)
	if m == null or not m.def.has("splitter") or row < 1 or row > PowerControl.RANKS:
		return false
	var opened: bool = m.closed_rows.erase(row)
	if not opened:
		m.closed_rows[row] = true
	_factory().looks.touch_looks()
	Net.world.sound("switch_on" if opened else "switch_off", piece.global_position + Vector3.UP)
	return true


func request_machine_toggle(player: Node, piece: Node) -> bool:
	if Net.body.asks(player, &"request_machine_toggle", [piece]):
		return false
	var m := _machine_ok(player, piece)
	if m == null:
		return false
	m.enabled = not m.enabled
	if m.def.has("control") or m.def.has("splitter"):
		_factory().looks.touch_looks()
		Net.world.sound("switch_on" if m.enabled else "switch_off", piece.global_position + Vector3.UP)
	player.tell("%s %s" % [MachineDB.machine_name(m.type), L.t("켬") if m.enabled else L.t("끔")])
	return true


## 무전기로 구조 요청(최종 목표). 결과 {ok, reason}
func request_call_rescue(player: Node, piece: Node) -> Dictionary:
	if Net.body.asks(player, &"request_call_rescue", [piece]):
		return {"ok": false, "reason": ""}
	var m := _machine_ok(player, piece)
	if m == null or not bool(m.def.get("radio", false)):
		return {"ok": false, "reason": L.t("무전기를 바라보세요")}
	var eg := player.get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
	if eg == null:
		return {"ok": false, "reason": L.t("지금은 구조를 요청할 수 없습니다")}
	var r := eg.call_rescue(piece)
	if not r["ok"]:
		player.tell(str(r["reason"]))
	return r


## 컨베이어 설치: from 기계에서 to 기계로. 결과 {ok, reason, link_id}
func request_link(player: Node, from: Node, to: Node) -> Dictionary:
	if Net.body.asks(player, &"request_link", [from, to]):
		return {"ok": false, "reason": "", "link_id": 0}
	var out := {"ok": false, "reason": "", "link_id": 0}
	var fs := _factory()
	if not _alive(player) or fs == null:
		out["reason"] = L.t("지금은 지을 수 없습니다")
		return out
	if not (from is StructurePiece and to is StructurePiece and is_instance_valid(from) and is_instance_valid(to)):
		out["reason"] = L.t("기계를 바라보세요")
		return out
	if fs.machine_piece(from.piece_id) != from or fs.machine_piece(to.piece_id) != to:
		out["reason"] = L.t("기계에만 연결할 수 있습니다")
		return out
	if not GameCommands.craft.tech_ok(player, "machines", "conveyor"):
		out["reason"] = L.t("연구 필요")
		return out
	if player.get_eye_position().distance_to(to.global_position) > MAX_BUILD_DISTANCE + 1.5:
		out["reason"] = L.t("너무 멉니다")
		return out
	var ev := fs.evaluate_link(from, to)
	if not ev["ok"]:
		out["reason"] = ev["reason"]
		player.tell(ev["reason"])
		return out
	var c: Dictionary = ev["cost"]
	if not _has_all(player, c):
		out["reason"] = L.t("재료 부족: %s") % lack_text(player, c)
		player.tell(out["reason"])
		return out
	_take_all(player, c)
	out["link_id"] = fs.create_link(from, to)
	out["ok"] = true
	Net.world.sound("build_place", to.global_position)
	EventBus.structure_built.emit(StructureDB.CONVEYOR)
	player.tell(L.t("컨베이어 연결: %s → %s (%.1fm)") % [from.display_name(), to.display_name(), ev["length"]])
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return out


## 컨베이어 철거: 재료 절반과 위에 있던 물건을 돌려받는다.
func request_unlink(player: Node, link_id: int) -> bool:
	if Net.body.asks(player, &"request_unlink", [link_id]):
		return false
	var fs := _factory()
	if not _alive(player) or fs == null:
		return false
	var v := fs.link_view(link_id)
	if v == null:
		return false
	var mid := (v.start + v.end) * 0.5
	if player.get_eye_position().distance_to(mid) > MAX_BUILD_DISTANCE + v.length * 0.5:
		return false
	var back := {}
	var c := fs.link_cost(link_id)
	for k: String in c:
		var n := floori(int(c[k]) * StructureDB.refund_ratio)
		if n > 0:
			back[k] = n
	FactorySim._merge(back, fs.remove_link(link_id))
	_give_or_drop(player, back, mid + Vector3.UP * 0.3, fs.sim.last_removed_wear)
	player.tell(L.t("컨베이어 철거"))
	return true
