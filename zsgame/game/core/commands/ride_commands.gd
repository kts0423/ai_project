## 말·차·배를 타고 고치고 싣는 요청.
class_name RideCommands
extends CommandGroup


## 말: 안장이 있으면 타고, 없으면 가진 안장을 얹는다.
func request_horse(player: Node, horse: Animal) -> bool:
	if Net.body.asks(player, &"request_horse", [horse]):
		return false
	if not _alive(player) or horse.ride == null or horse.is_dead() or not _in_reach(player, horse.hitbox()):
		return false
	if horse.ride.saddled:
		return horse.ride.mount(player)
	if player.inventory.count_item("saddle") <= 0:
		player.tell(L.t("안장이 있어야 탈 수 있습니다 (가죽으로 제작)"))
		return false
	player.inventory.remove_item("saddle", 1)
	horse.ride.saddled = true
	horse.ride.owned = true
	horse.home = horse.global_position
	horse.figure.refresh_model()
	player.hear("gear_cloth")
	player.tell(L.t("안장을 얹었습니다. 이제 탈 수 있습니다"))
	return true


## slot 칸의 먹이를 말에게 하나 준다.
func request_feed(player: Node, horse: Animal, slot: int) -> bool:
	if Net.body.asks(player, &"request_feed", [horse, slot]):
		return false
	var s: Variant = player.inventory.get_slot(slot) if _alive(player) else null
	if s == null or horse.ride == null or horse.is_dead() or not _in_reach(player, horse.hitbox()):
		return false
	var food := AnimalDB.feed(s["id"])
	if food.is_empty():
		return false
	if not horse.ride.eat(food):
		player.tell(L.t("말이 배가 부릅니다"))
		return false
	player.inventory.take_from_slot(slot, 1)
	horse.nibble()
	player.tell(L.t("말에게 %s 먹임 (배부름 %d%%)") % [ItemDB.get_display_name(s["id"]), roundi(horse.ride.fed)])
	return true


## 타고 있는 것에서 내린다.
func request_get_off(player: Node) -> bool:
	if Net.body.asks(player, &"request_get_off", []):
		return false
	if not player.seat.is_mounted():
		return false
	player.seat.get_off()
	return true


# --- 고쳐 타는 차 ---

## 버려진 차에 가진 부품을 달기 시작한다. 달 것이 하나도 없으면 무엇이 필요한지 알려 준다.
func request_fix_wreck(player: Node, wreck: Node) -> Vehicle:
	if Net.body.asks(player, &"request_fix_wreck", [wreck]):
		return null
	if not _alive(player) or not is_instance_valid(wreck) or not wreck.can_interact() or not wreck.is_fixable() or not _in_reach(player, wreck):
		return null
	var sys := VehicleSystem.find(get_tree())
	if sys == null:
		return null
	var parts := VehicleDB.found_parts(wreck.kind, wreck.loot_seed)
	var need: Dictionary = VehicleDB.get_def(wreck.kind)["parts"]
	var usable := need.keys().any(func(item: String) -> bool: return int(parts[item]) < int(need[item]) and player.inventory.count_item(item) > 0)
	if not usable:
		player.tell(L.t("고치려면: %s. 다른 차와 공구함을 뒤지거나 '자동차 정비'를 연구해 만드세요") % VehicleDB.missing_text(wreck.kind, parts))
		return null
	var car := sys.take_wreck(wreck)
	_service(player, car)
	return car


## 보닛을 열어 가진 부품·연료·철판을 넣는다. 쓴 것이 있으면 true.
func request_service_vehicle(player: Node, car: Vehicle) -> bool:
	if Net.body.asks(player, &"request_service_vehicle", [car]):
		return false
	if not _alive(player) or car.is_driven() or not _in_reach(player, car):
		return false
	return _service(player, car)


func _service(player: Node, car: Vehicle) -> bool:
	var ready := car.is_complete()
	var used := car.service(func(item: String) -> int: return player.inventory.count_item(item))
	var names: PackedStringArray = []
	for item: String in used:
		player.inventory.remove_item(item, int(used[item]))
		names.append("%s x%d" % [ItemDB.get_display_name(item), int(used[item])])
	if used.is_empty():
		if not ready:
			player.tell(L.t("필요한 부품: %s") % VehicleDB.missing_text(car.kind, car.parts))
		elif car is Boat and (car as Boat).is_row():
			player.tell(L.t("%s이(가) 필요합니다") % ItemDB.get_display_name(car.fix_item()))
		elif car.fuel < float(car.def["tank"]) - 1.0 or car.hp < car.max_hp():
			player.tell(L.t("연료나 철판이 없습니다"))
		else:
			player.tell(L.t("손볼 곳이 없습니다"))
		return false
	Net.world.sound("build_place", car.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(car.global_position, BUILD_NOISE)
	player.tell(L.t("%s: %s 넣음") % [car.display_name(), ", ".join(names)])
	if car.is_complete() and not ready:
		player.tell(L.t("다 고쳤습니다. 연료를 넣고 문에서 타세요") if car.fuel <= 0.0 else L.t("다 고쳤습니다. 문에서 타세요"))
	return true


func request_drive(player: Node, car: Vehicle) -> bool:
	if Net.body.asks(player, &"request_drive", [car]):
		return false
	return _alive(player) and _in_reach(player, car) and car.board(player)


## 모는 사람이 전조등을 켜고 끈다.
func request_lights(player: Node) -> void:
	if Net.body.asks(player, &"request_lights", []):
		return
	if _is_driving(player):
		player.seat.driving.toggle_lights()


func request_honk(player: Node) -> void:
	if Net.body.asks(player, &"request_honk", []):
		return
	if _is_driving(player):
		player.seat.driving.honk()


func _is_driving(player: Node) -> bool:
	return _alive(player) and player.seat.driving != null and player.seat.place == 0


## 끼이거나 뒤집히거나 물에 빠진 차를 가까운 평평한 땅으로 옮긴다.
func request_recover_vehicle(player: Node, car: Vehicle) -> bool:
	if Net.body.asks(player, &"request_recover_vehicle", [car]):
		return false
	if not _alive(player) or not (car.is_stranded() or (car.driver == player and car.wedged)):
		return false
	if not car.is_driven() and not _in_reach(player, car):
		return false
	var ok := car.recover()
	if car is Boat:
		player.tell(L.t("배를 물에 띄웠습니다") if ok else L.t("가까이에 배를 띄울 물이 없습니다"))
		return ok
	if car is Heli:
		player.tell(L.t("헬기를 평평한 땅에 세웠습니다") if ok else L.t("둘레에 헬기를 세울 자리가 없습니다"))
		return ok
	player.tell(L.t("차를 끌어냈습니다") if ok else L.t("둘레에 차를 세울 자리가 없습니다"))
	return ok


func request_open_trunk(player: Node, car: Vehicle) -> bool:
	if Net.body.asks(player, &"request_open_trunk", [car]):
		return false
	if not _trunk_ok(player, car):
		return false
	player.on_screen(EventBus.trunk_opened, car)
	return true


func _trunk_ok(player: Node, car: Vehicle) -> bool:
	return _alive(player) and is_instance_valid(car) and not car.is_driven() and _in_reach(player, car)


## 가방 → 짐칸. 넣은 개수.
func request_trunk_put(player: Node, car: Vehicle, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_trunk_put", [car, item, qty]):
		return 0
	if not _trunk_ok(player, car):
		return 0
	var have: int = player.inventory.count_item(item)
	var want := have if qty < 0 else mini(qty, have)
	var n := Vehicle.sim().insert(car.trunk(), item, want, player.inventory.peek_wear(item, want))
	if n > 0:
		player.inventory.remove_item(item, n)
		car.refresh_look()
	elif want > 0:
		player.tell(L.t("짐칸이 가득 찼습니다"))
	return n


## 빠른 칸을 뺀 가방의 물건을 모두 짐칸에. 넣은 종류 수.
func request_trunk_put_all(player: Node, car: Vehicle) -> int:
	if Net.body.asks(player, &"request_trunk_put_all", [car]):
		return 0
	if not _trunk_ok(player, car):
		return 0
	var kinds := 0
	for item in Vehicle.sim().bag_items_for(car.trunk(), player.inventory):
		var have: int = player.inventory.count_item(item)
		var n := Vehicle.sim().insert(car.hold, item, have, player.inventory.peek_wear(item, have))
		if n > 0:
			player.inventory.remove_item(item, n)
			kinds += 1
	car.refresh_look()
	player.tell(L.t("%d종 넣음") % kinds if kinds > 0 else L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return kinds


## 짐칸 → 가방. 꺼낸 개수.
func request_trunk_take(player: Node, car: Vehicle, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_trunk_take", [car, item, qty]):
		return 0
	if not _trunk_ok(player, car):
		return 0
	var want: int = player.inventory.room_for(item)
	if qty >= 0:
		want = mini(want, qty)
	var n := Vehicle.sim().take(car.trunk(), item, want) if want > 0 else 0
	if n > 0:
		player.inventory.add_item(item, n, Vehicle.sim().last_taken_wear)
		car.refresh_look()
	else:
		player.tell(L.t("인벤토리가 가득 찼습니다"))
	return n


## 짐칸의 짐을 차 둘레 보관함으로 한 번에 내린다: 제자리부터, 없으면 갈래를 정하지 않은 보관함. {moved, stores, left}
func request_unload(player: Node, car: Vehicle) -> Dictionary:
	if Net.body.asks(player, &"request_unload", [car]):
		return {"moved": 0, "stores": 0, "left": 0}
	var r := {"moved": 0, "stores": 0, "left": 0}
	if not _trunk_ok(player, car):
		return r
	var stores: Array[FactorySim.Machine] = []
	if _factory() != null:
		stores = StorageNet.near(_factory().sim, car.global_position)
	if stores.is_empty():
		player.tell(L.t("차 둘레 %dm 안에 보관함이 없습니다") % int(StorageNet.RADIUS))
		return r
	r = ServiceBay.unload(_factory().sim, stores, car)
	_unloaded(player, r)
	return r


# --- 탈것 정비대 ---

func _bay_ok(player: Node, bay: Node, car: Variant) -> bool:
	return _machine_ok(player, bay) != null and MachineDB.get_def(bay.type).has("service") and is_instance_valid(car) and car is Vehicle and ServiceBay.cars_near(bay).has(car)


## 정비대 곁의 차를 보관함의 재료로 손본다. 쓴 것이 있으면 true.
func request_bay_service(player: Node, bay: Node, car: Variant) -> bool:
	if Net.body.asks(player, &"request_bay_service", [bay, car]):
		return false
	if not _bay_ok(player, bay, car):
		return false
	var sim := _factory().sim
	var used := ServiceBay.service(sim, StorageNet.near(sim, bay.global_position), car)
	if used.is_empty():
		player.tell(L.t("보관함에 필요한 재료가 없습니다"))
		return false
	_serviced(player, bay, car, used)
	return true


func _serviced(player: Node, bay: Node3D, car: Vehicle, used: Dictionary) -> void:
	Net.world.sound("build_place", car.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(bay.global_position, BUILD_NOISE)
	player.tell(L.t("%s 손봄: %s") % [car.display_name(), ServiceBay.used_text(used)])


func request_bay_unload(player: Node, bay: Node, car: Variant) -> Dictionary:
	if Net.body.asks(player, &"request_bay_unload", [bay, car]):
		return {"moved": 0, "stores": 0, "left": 0}
	if not _bay_ok(player, bay, car):
		return {"moved": 0, "stores": 0, "left": 0}
	var sim := _factory().sim
	var stores := StorageNet.near(sim, bay.global_position)
	if stores.is_empty():
		player.tell(L.t("가까운 보관함이 없습니다"))
		return {"moved": 0, "stores": 0, "left": car.cargo_count()}
	var r := ServiceBay.unload(sim, stores, car)
	_unloaded(player, r)
	return r


func _unloaded(player: Node, r: Dictionary) -> void:
	if r["moved"] > 0:
		player.tell(L.t("보관함 %d곳에 짐 %d개를 내렸습니다") % [r["stores"], r["moved"]])
	if r["left"] > 0:
		player.tell(L.t("짐 %d개는 넣을 자리가 없습니다") % r["left"])


## 켜 둔 정비대 곁에 차를 세웠을 때(VehicleSystem이 부름). player = 세운 사람. 부품이 모자란 차에는 손대지 않는다.
func auto_service(player: Player, bay: StructurePiece, car: Vehicle) -> void:
	var sim := _factory().sim
	var stores := StorageNet.near(sim, bay.global_position)
	if stores.is_empty():
		return
	if car.cargo_count() > 0:
		_unloaded(player, ServiceBay.unload(sim, stores, car, true))
	if car.is_complete():
		var used := ServiceBay.service(sim, stores, car)
		if not used.is_empty():
			_serviced(player, bay, car, used)
		elif car.hp_percent() < 70 or car.fuel < float(car.def["tank"]) * 0.3:
			player.tell(L.t("탈것 정비대: 보관함에 연료나 수리 재료가 없어 손보지 못했습니다"))


# ---------------------------------------------------------------- 헬기

## 조립품을 앞의 평평한 땅에 펴 놓는다. 자리가 없으면 null.
func _place_heli(player: Node, slot: int, id: String) -> Heli:
	var sys := VehicleSystem.find(get_tree())
	if sys == null or player.seat.is_mounted():
		return null
	var heli := sys.deploy(VehicleDB.heli_of_item(id), player.global_position, player.rotation.y)
	if heli == null:
		player.tell(L.t("날개가 걸리지 않을 넓고 평평한 땅을 바라보고 쓰세요"))
		return null
	player.inventory.take_from_slot(slot, 1)
	Net.world.sound("build_place", heli.global_position + Vector3.UP)
	player.tell(L.t("%s를 조립했습니다. 엔진 쪽에서 연료를 넣고 타세요") % heli.display_name())
	return heli


# ---------------------------------------------------------------- 배

## 가진 배를 앞의 물에 띄운다. 띄울 물이 없으면 null.
func _launch_boat(player: Node, slot: int, id: String) -> Boat:
	var sys := VehicleSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if sys == null or cm == null or player.seat.is_mounted():
		return null
	var boat := sys.launch(VehicleDB.boat_of_item(id), player.global_position, player.rotation.y) if cm.gen.island != null else null
	if boat == null:
		player.tell(L.t("물가에서 물을 바라보고 쓰세요. 배를 띄울 만큼 깊은 물이 앞에 없습니다"))
		return null
	player.inventory.take_from_slot(slot, 1)
	Net.world.sound("splash", boat.global_position)
	player.tell(L.t("%s을 띄웠습니다") % boat.display_name() if boat.is_row() else L.t("%s를 띄웠습니다. 뒤쪽 엔진에 연료를 넣으세요") % boat.display_name())
	return boat


## 빈 뗏목을 거두어 가방에 넣는다.
func request_pack_boat(player: Node, boat: Boat) -> bool:
	if Net.body.asks(player, &"request_pack_boat", [boat]):
		return false
	if not _alive(player) or not is_instance_valid(boat) or not boat.is_empty() or not boat.is_row() or boat.cargo_count() > 0 or boat.hp < boat.max_hp() or not _in_reach(player, boat):
		return false
	if player.inventory.add_item(boat.def["kit"], 1) > 0:
		player.tell(L.t("가방이 가득 찼습니다"))
		return false
	boat.queue_free()
	player.hear("pickup")
	return true
