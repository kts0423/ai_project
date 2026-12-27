## 시설과 볼거리의 장치 요청: 발전기·금고·봉인 상자·열차·굴착기·전망대.
class_name SiteCommands
extends CommandGroup


## 감시탑·등대의 쌍안경으로 둘러본다. 새로 드러난 볼거리 수(-1 = 못 함).
func request_lookout(player: Node, node: Node) -> int:
	if Net.body.asks(player, &"request_lookout", [node]):
		return 0
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var places := PlaceSystem.find(get_tree())
	if not _alive(player) or not is_instance_valid(node) or not node is Lookout or not _in_reach(player, node) or cm == null or places == null:
		return -1
	var f := cm.gen.atlas.built_site(node.place)
	if f.is_empty():
		return -1
	var n := places.look_around(cm.gen, node.global_position, float(f["def"].get("lookout", 0.0)))
	if n > 0:
		player.tell(L.t("멀리 볼거리 %d곳이 보입니다. 지도에 ?로 표시했습니다") % n)
		player.hear("discover")
	else:
		player.tell(L.t("둘러보아도 새로 보이는 곳이 없습니다"))
	return n


## 큰 시설의 비상 발전기: 처음엔 수리 도구 하나로 고치고 시동을 건다. 고쳐 둔 것은 바로 다시 건다.
func request_start_generator(player: Node, gen: Node) -> bool:
	if Net.body.asks(player, &"request_start_generator", [gen]):
		return false
	if not _alive(player) or not is_instance_valid(gen) or not gen is FacilityGenerator or not _in_reach(player, gen):
		return false
	var sys := FacilitySystem.find(get_tree())
	if sys == null or not sys.runs_on_generator(gen.facility) or sys.power(gen.facility) != FacilitySystem.POWER_OFF:
		return false
	var need := not bool(sys.state_of(gen.facility)["repaired"])
	if need and player.inventory.count_item(FacilityGenerator.REPAIR_ITEM) < 1:
		player.tell(L.t("%s가 필요합니다") % ItemDB.get_display_name(FacilityGenerator.REPAIR_ITEM))
		return false
	if not sys.start_generator(gen.facility):
		return false
	if need:
		player.inventory.remove_item(FacilityGenerator.REPAIR_ITEM, 1)
	return true


## 발전소 조작 장치: 투입구는 필요한 물건을 넣고, 밸브는 열고, 조작대는 준비가 끝났으면 시동을 건다.
func request_use_device(player: Node, dev: Node) -> bool:
	if Net.body.asks(player, &"request_use_device", [dev]):
		return false
	if not _alive(player) or not is_instance_valid(dev) or not dev is FacilityDevice or not _in_reach(player, dev):
		return false
	var sys := FacilitySystem.find(get_tree())
	if sys == null or dev.is_done():
		return false
	if DigWork.is_dig(sys.facility(dev.facility)):
		return _use_dig(player, sys, dev)
	if dev.kind == "tray":
		return _take_yield(player, sys, dev)
	if sys.power(dev.facility) != FacilitySystem.POWER_OFF:
		return false
	if dev.kind == "lever":
		if not sys.missing_steps(dev.facility).is_empty():
			player.tell(dev.get_interaction_prompt())
			return false
		return sys.start_generator(dev.facility)
	var needs := sys.step_needs(dev.facility, dev.step)
	for id: String in needs:
		if player.inventory.count_item(id) < int(needs[id]):
			player.tell(L.t("%s가 필요합니다") % ("%s %d" % [ItemDB.get_display_name(id), int(needs[id])]))
			return false
	for id: String in needs:
		player.inventory.remove_item(id, int(needs[id]))
	sys.do_step(dev.facility, dev.step)
	Net.world.sound("build_place", dev.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(dev.global_position, BUILD_NOISE)
	return true


## 보안 창고 문: 등급에 맞는 카드 한 장을 쓰고 연다. 안쪽에서는 카드 없이 열린다.
func request_open_vault(player: Node, door: Node) -> bool:
	if Net.body.asks(player, &"request_open_vault", [door]):
		return false
	if not _alive(player) or not is_instance_valid(door) or not door is SecureDoor or not door.can_interact() or not _in_reach(player, door):
		return false
	var at: Vector3 = door.global_position + Vector3.UP * 1.4
	if door.is_inside(player.get_eye_position()):
		door.let_out()
		return true
	var rs := Restock.find(get_tree())
	if rs == null or not player.inventory.remove_item(door.card(), 1):
		Net.world.sound("card_deny", at)
		player.tell(L.t("%s가 필요합니다") % ItemDB.get_display_name(door.card()))
		return false
	Net.world.sound("card_ok", at)
	rs.open_vault(door.facility, door.tier)
	EventBus.noise_emitted.emit(at, BUILD_NOISE)
	return true


## 시설 사건·화물선·대형 시추대의 잠긴 상자: 잠금을 풀기 시작한다. 경보가 울린다.
func request_unlock_crate(player: Node, crate: Node) -> bool:
	if Net.body.asks(player, &"request_unlock_crate", [crate]):
		return false
	if not _alive(player) or not is_instance_valid(crate) or not crate is LockedCrate or not crate.is_locked() or not _in_reach(player, crate):
		return false
	if crate.keeper != null:
		return crate.keeper.start_unlock()
	var ev := SiteEvents.find(get_tree())
	return ev != null and ev.start_unlock()


## 승강장 호출기: 열차를 부른다. 열차에 실린 숯이 모자라면 그만큼 넣는다.
func request_call_train(player: Node, box: Node) -> bool:
	if Net.body.asks(player, &"request_call_train", [box]):
		return false
	if not _alive(player) or not is_instance_valid(box) or not box is MetroCall or not _in_reach(player, box):
		return false
	var sys := MetroSystem.find(get_tree())
	if sys == null or not sys.call_state(box.station).is_empty():
		return false
	var need := sys.call_cost(box.station)
	if need > 0:
		if player.inventory.count_item(sys.fuel_item()) < need:
			player.tell(L.t("%s가 필요합니다") % ("%s %d" % [ItemDB.get_display_name(sys.fuel_item()), need]))
			return false
		player.inventory.remove_item(sys.fuel_item(), need)
		sys.fuel += need
	return sys.call_to(box.station)


## 열차: 조작대를 잡거나, 화구에 숯을 넣거나, 선로에서 올라탄다.
func request_use_train(player: Node, part: Node) -> bool:
	if Net.body.asks(player, &"request_use_train", [part]):
		return false
	if not _alive(player) or not is_instance_valid(part) or not part is MetroTrainPart or not part.can_interact() or not _in_reach(player, part):
		return false
	var sys := MetroSystem.find(get_tree())
	match part.kind:
		"controls":
			return sys.board(player, part.way)
		"step":
			player.global_position = sys.train.global_transform * Vector3(part.way * 0.5, MetroTrain.FLOOR_Y + 0.05, 0)
			player.velocity = Vector3.ZERO
			return true
	var n: int = mini(sys.room_for_fuel(), player.inventory.count_item(sys.fuel_item()))
	if n <= 0:
		player.tell(L.t("%s가 필요합니다") % ItemDB.get_display_name(sys.fuel_item()))
		return false
	player.inventory.remove_item(sys.fuel_item(), n)
	sys.fuel += n
	Net.world.sound("build_place", part.global_position + Vector3.UP)
	return true


## 거대 굴착기의 장치: 연료 넣기·광석 고르기·켜고 끄기·저장통에서 꺼내기.
func _use_dig(player: Node, sys: FacilitySystem, dev: Node) -> bool:
	var f := sys.facility(dev.facility)
	var at: Vector3 = dev.global_position + Vector3.UP
	match str(dev.kind):
		"fueler":
			var c: Dictionary = DigWork.cfg(f)["fuel"]
			var item := str(c["item"])
			var free := DigWork.room(sys, f)
			var n := mini(mini(player.inventory.count_item(item), int(c["put"])), free)
			if n <= 0:
				player.tell(L.t("탱크가 가득 찼습니다") if free <= 0 else L.t("%s가 필요합니다") % ItemDB.get_display_name(item))
				return false
			player.inventory.remove_item(item, n)
			DigWork.add_fuel(sys, f, n)
			Net.world.sound("build_place", at)
		"picker":
			player.tell(L.t("캘 광석: %s") % ItemDB.get_display_name(DigWork.pick_next(sys, f)))
			Net.world.sound("build_place", at)
		"lever":
			if not DigWork.toggle(sys, f, player):
				return false
			Net.world.sound("siren" if DigWork.running(sys, f) else "build_place", at)
		"bunker":
			if DigWork.bin_count(sys, f) <= 0:
				return false
			var got := DigWork.take(sys, f, player.inventory)
			if got.is_empty():
				player.tell(L.t("인벤토리가 가득 찼습니다"))
				return false
			for k: String in got:
				player.on_screen(EventBus.item_picked_up, k, got[k])
		_: return false
	EventBus.noise_emitted.emit(at, BUILD_NOISE)
	return true


## 시설이 만들어 낸 것(백신)을 가방에 들어가는 만큼 꺼낸다.
func _take_yield(player: Node, sys: FacilitySystem, dev: Node) -> bool:
	var id := sys.yield_item(dev.facility)
	var want := sys.yield_left(dev.facility)
	var got: int = want - player.inventory.add_item(id, want)
	if got <= 0:
		player.tell(L.t("인벤토리가 가득 찼습니다"))
		return false
	sys.take_yield(dev.facility, got)
	player.on_screen(EventBus.item_picked_up, id, got)
	return true
