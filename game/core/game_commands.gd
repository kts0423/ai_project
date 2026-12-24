## 게임 상태를 바꾸는 요청의 단일 입구.
## 지금은 로컬에서 바로 실행하지만, 멀티플레이 때는 서버가 같은 검증을 거쳐 실행한다(서버 권한 구조).
extends Node

const MAX_INTERACT_DISTANCE := 3.5
const LAYER_WORLD := 1
const LAYER_ZOMBIE := 8
const LAYER_STRUCTURE := 16
const MAX_BUILD_DISTANCE := 7.0
const BUILD_NOISE := 8.0
const GARAGE_REACH := 12.0  # 차를 탄 채 차고 문을 여닫을 수 있는 거리(m)
const HARVEST_STAMINA := 4.0
const HARVEST_NOISE := 9.0
const LOOT_NOISE := 4.0
## 잠: 시간 건너뛰기 한 단계(실제 초 기준), 못 자게 막는 좀비 거리(가까이 있음 / 쫓아오는 중)
const SLEEP_STEP := 1.0
const SLEEP_ZOMBIE_NEAR := 14.0
const SLEEP_ZOMBIE_CHASE := 35.0


## 줍기 요청. 실제로 주운 개수를 돌려준다(0 = 거부 또는 가득 참).
func request_pickup(player: Node, pickup: Node) -> int:
	if not _alive(player) or not is_instance_valid(pickup):
		return 0
	if not pickup.can_interact() or not _in_reach(player, pickup):
		return 0
	var id: String = pickup.item_id
	if not ItemDB.has_item(id):
		return 0
	var qty: int = pickup.quantity
	var leftover: int = player.inventory.add_item(id, qty, [pickup.durability] if pickup.durability > 0 else [])
	var picked := qty - leftover
	if picked <= 0:
		EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
		return 0
	pickup.set_remaining(leftover)
	EventBus.item_picked_up.emit(id, picked)
	EventBus.notification.emit(L.t("%s x%d 획득") % [ItemDB.get_display_name(id), picked])
	EventBus.noise_emitted.emit(pickup.global_position, 2.0)
	return picked


## 채집 요청. 얻은 주된 자원 개수를 돌려준다. 도구 힘·약점은 HarvestDB·ResourceNode 규칙.
## 휘둘러 캐는 대상(나무·바위·광맥)은 바라보는 곳이 약점 표시면 더 얻고, 다 베면 플레이어 반대쪽으로 쓰러진다.
func request_harvest(player: Node, node: Node) -> int:
	if not _alive(player) or not is_instance_valid(node) or not node is ResourceNode:
		return 0
	var res := node as ResourceNode
	if not res.can_interact() or not _in_reach(player, res):
		return 0
	var tool: String = player.equipped_id
	if not HarvestDB.can_harvest(res.kind, tool):
		EventBus.notification.emit(L.t("%s: 곡괭이가 있어야 캘 수 있습니다") % res.display_name())
		return 0
	if player.inventory.room_for(res.item_id) <= 0:
		EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
		return 0
	if not player.stats.spend_stamina(HARVEST_STAMINA):
		EventBus.notification.emit(L.t("스태미나가 부족합니다"))
		return 0
	var def := HarvestDB.def(res.kind)
	var eye: Vector3 = player.get_eye_position()
	var on_weak := res.aims_at_weak(eye, player.get_aim_direction())
	var want := mini(HarvestDB.amount(res.kind, tool, res.weak_bonus(on_weak)), res.remaining)
	var got: int = want - player.inventory.add_item(res.item_id, want)
	var at := res.to_global(res.weak_pos) if on_weak else _harvest_point(player, res)
	var away: Vector3 = res.global_position - player.global_position
	away.y = 0.0
	if ItemDB.get_tool(tool).has(str(def.get("skill", ""))):
		wear_equipped(player)  # 도구로 캐면 도구가 닳는다
	Sfx.play("hit_weak" if on_weak else str(def.get("sound", "hit_wood")), at)
	Fx.burst(str(def.get("fx", "chips_wood")), at, (eye - at).normalized())
	res.take_yield(got, away.normalized() if away.length() > 0.05 else player.get_aim_direction())
	EventBus.item_picked_up.emit(res.item_id, got)
	EventBus.harvested.emit(res.item_id, got, on_weak)
	if res.remaining > 0:
		res.refresh_weak(eye, on_weak)
	else:
		_finish_harvest(player, res, def, at)
	EventBus.noise_emitted.emit(res.global_position, HARVEST_NOISE)
	return got


# --- 동물 ---

## 시체를 한 번 자른다. 얻은 것 {아이템: 개수}. 인벤토리에 다 안 들어가면 곁에 떨어뜨린다.
func request_butcher(player: Node, animal: Animal) -> Dictionary:
	if not _alive(player) or not is_instance_valid(animal) or not animal.is_dead() or not animal.is_active() or not _in_reach(player, animal.hitbox()):
		return {}
	if not player.stats.spend_stamina(float(AnimalDB.cfg()["butcher"]["stamina"])):
		EventBus.notification.emit(L.t("스태미나가 부족합니다"))
		return {}
	var tool: String = player.equipped_id
	var at := animal.global_position + Vector3.UP * 0.35
	var got := animal.cut(AnimalDB.butcher_share(tool))
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	for id: String in got:
		var left: int = player.inventory.add_item(id, got[id])
		if left > 0 and root != null:
			root.toss(id, left, at + Vector3.UP * 0.4, Vector3(randf_range(-1, 1), 2.0, randf_range(-1, 1)))
		if got[id] > left:
			EventBus.item_picked_up.emit(id, got[id] - left)
			EventBus.harvested.emit(id, got[id] - left, false)
	if (AnimalDB.cfg()["butcher"]["tools"] as Dictionary).has(tool) and tool != "":
		wear_equipped(player)
	Sfx.play("butcher", at)
	Fx.burst("blood", at, Vector3.UP)
	EventBus.noise_emitted.emit(at, LOOT_NOISE)
	return got


## 말: 안장이 있으면 타고, 없으면 가진 안장을 얹는다.
func request_horse(player: Node, horse: Animal) -> bool:
	if not _alive(player) or horse.ride == null or horse.is_dead() or not _in_reach(player, horse.hitbox()):
		return false
	if horse.ride.saddled:
		return horse.ride.mount(player)
	if player.inventory.count_item("saddle") <= 0:
		EventBus.notification.emit(L.t("안장이 있어야 탈 수 있습니다 (가죽으로 제작)"))
		return false
	player.inventory.remove_item("saddle", 1)
	horse.ride.saddled = true
	horse.ride.owned = true
	horse.home = horse.global_position
	horse.refresh_model()
	Sfx.play_ui("gear_cloth")
	EventBus.notification.emit(L.t("안장을 얹었습니다. 이제 탈 수 있습니다"))
	return true


## slot 칸의 먹이를 말에게 하나 준다.
func request_feed(player: Node, horse: Animal, slot: int) -> bool:
	var s: Variant = player.inventory.get_slot(slot) if _alive(player) else null
	if s == null or horse.ride == null or horse.is_dead() or not _in_reach(player, horse.hitbox()):
		return false
	var food := AnimalDB.feed(s["id"])
	if food.is_empty():
		return false
	if not horse.ride.eat(food):
		EventBus.notification.emit(L.t("말이 배가 부릅니다"))
		return false
	player.inventory.take_from_slot(slot, 1)
	horse.nibble()
	EventBus.notification.emit(L.t("말에게 %s 먹임 (배부름 %d%%)") % [ItemDB.get_display_name(s["id"]), roundi(horse.ride.fed)])
	return true


# --- 고쳐 타는 차 ---

## 버려진 차에 가진 부품을 달기 시작한다. 달 것이 하나도 없으면 무엇이 필요한지 알려 준다.
func request_fix_wreck(player: Node, wreck: Node) -> Vehicle:
	if not _alive(player) or not is_instance_valid(wreck) or not wreck.can_interact() or not wreck.is_fixable() or not _in_reach(player, wreck):
		return null
	var sys := VehicleSystem.find(get_tree())
	if sys == null:
		return null
	var parts := VehicleDB.found_parts(wreck.kind, wreck.loot_seed)
	var need: Dictionary = VehicleDB.get_def(wreck.kind)["parts"]
	var usable := need.keys().any(func(item: String) -> bool: return int(parts[item]) < int(need[item]) and player.inventory.count_item(item) > 0)
	if not usable:
		EventBus.notification.emit(L.t("고치려면: %s. 다른 차와 공구함을 뒤지거나 '자동차 정비'를 연구해 만드세요") % VehicleDB.missing_text(wreck.kind, parts))
		return null
	var car := sys.take_wreck(wreck)
	_service(player, car)
	return car


## 보닛을 열어 가진 부품·연료·철판을 넣는다. 쓴 것이 있으면 true.
func request_service_vehicle(player: Node, car: Vehicle) -> bool:
	if not _alive(player) or car.driver != null or not _in_reach(player, car):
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
			EventBus.notification.emit(L.t("필요한 부품: %s") % VehicleDB.missing_text(car.kind, car.parts))
		elif car is Boat and (car as Boat).is_row():
			EventBus.notification.emit(L.t("%s이(가) 필요합니다") % ItemDB.get_display_name(car.fix_item()))
		elif car.fuel < float(car.def["tank"]) - 1.0 or car.hp < car.max_hp():
			EventBus.notification.emit(L.t("연료나 철판이 없습니다"))
		else:
			EventBus.notification.emit(L.t("손볼 곳이 없습니다"))
		return false
	Sfx.play("build_place", car.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(car.global_position, BUILD_NOISE)
	EventBus.notification.emit(L.t("%s: %s 넣음") % [car.display_name(), ", ".join(names)])
	if car.is_complete() and not ready:
		EventBus.notification.emit(L.t("다 고쳤습니다. 연료를 넣고 문에서 타세요") if car.fuel <= 0.0 else L.t("다 고쳤습니다. 문에서 타세요"))
	return true


func request_drive(player: Node, car: Vehicle) -> bool:
	return _alive(player) and _in_reach(player, car) and car.board(player)


## 끼이거나 뒤집히거나 물에 빠진 차를 가까운 평평한 땅으로 옮긴다.
func request_recover_vehicle(player: Node, car: Vehicle) -> bool:
	if not _alive(player) or not (car.is_stranded() or (car.driver == player and car.wedged)):
		return false
	if car.driver == null and not _in_reach(player, car):
		return false
	var ok := car.recover()
	if car is Boat:
		EventBus.notification.emit(L.t("배를 물에 띄웠습니다") if ok else L.t("가까이에 배를 띄울 물이 없습니다"))
		return ok
	EventBus.notification.emit(L.t("차를 끌어냈습니다") if ok else L.t("둘레에 차를 세울 자리가 없습니다"))
	return ok


func request_open_trunk(player: Node, car: Vehicle) -> bool:
	if not _trunk_ok(player, car):
		return false
	EventBus.trunk_opened.emit(car)
	return true


func _trunk_ok(player: Node, car: Vehicle) -> bool:
	return _alive(player) and is_instance_valid(car) and car.driver == null and _in_reach(player, car)


## 가방 → 짐칸. 넣은 개수.
func request_trunk_put(player: Node, car: Vehicle, item: String, qty := -1) -> int:
	if not _trunk_ok(player, car):
		return 0
	var have: int = player.inventory.count_item(item)
	var want := have if qty < 0 else mini(qty, have)
	var n := Vehicle.sim().insert(car.trunk(), item, want, player.inventory.peek_wear(item, want))
	if n > 0:
		player.inventory.remove_item(item, n)
		car.refresh_look()
	elif want > 0:
		EventBus.notification.emit(L.t("짐칸이 가득 찼습니다"))
	return n


## 빠른 칸을 뺀 가방의 물건을 모두 짐칸에. 넣은 종류 수.
func request_trunk_put_all(player: Node, car: Vehicle) -> int:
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
	EventBus.notification.emit(L.t("%d종 넣음") % kinds if kinds > 0 else L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return kinds


## 짐칸 → 가방. 꺼낸 개수.
func request_trunk_take(player: Node, car: Vehicle, item: String, qty := -1) -> int:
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
		EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
	return n


## 짐칸의 짐을 차 둘레 보관함으로 한 번에 내린다: 제자리부터, 없으면 갈래를 정하지 않은 보관함. {moved, stores, left}
func request_unload(player: Node, car: Vehicle) -> Dictionary:
	var r := {"moved": 0, "stores": 0, "left": 0}
	if not _trunk_ok(player, car):
		return r
	var stores: Array[FactorySim.Machine] = []
	if _factory() != null:
		stores = StorageNet.near(_factory().sim, car.global_position)
	if stores.is_empty():
		EventBus.notification.emit(L.t("차 둘레 %dm 안에 보관함이 없습니다") % int(StorageNet.RADIUS))
		return r
	r = ServiceBay.unload(_factory().sim, stores, car)
	_unloaded(r)
	return r


# --- 탈것 정비대 ---

func _bay_ok(player: Node, bay: Node, car: Variant) -> bool:
	return _machine_ok(player, bay) != null and MachineDB.get_def(bay.type).has("service") and is_instance_valid(car) and car is Vehicle and ServiceBay.cars_near(bay).has(car)


## 정비대 곁의 차를 보관함의 재료로 손본다. 쓴 것이 있으면 true.
func request_bay_service(player: Node, bay: Node, car: Variant) -> bool:
	if not _bay_ok(player, bay, car):
		return false
	var sim := _factory().sim
	var used := ServiceBay.service(sim, StorageNet.near(sim, bay.global_position), car)
	if used.is_empty():
		EventBus.notification.emit(L.t("보관함에 필요한 재료가 없습니다"))
		return false
	_serviced(bay, car, used)
	return true


func _serviced(bay: Node3D, car: Vehicle, used: Dictionary) -> void:
	Sfx.play("build_place", car.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(bay.global_position, BUILD_NOISE)
	EventBus.notification.emit(L.t("%s 손봄: %s") % [car.display_name(), ServiceBay.used_text(used)])


func request_bay_unload(player: Node, bay: Node, car: Variant) -> Dictionary:
	if not _bay_ok(player, bay, car):
		return {"moved": 0, "stores": 0, "left": 0}
	var sim := _factory().sim
	var stores := StorageNet.near(sim, bay.global_position)
	if stores.is_empty():
		EventBus.notification.emit(L.t("가까운 보관함이 없습니다"))
		return {"moved": 0, "stores": 0, "left": car.cargo_count()}
	var r := ServiceBay.unload(sim, stores, car)
	_unloaded(r)
	return r


func _unloaded(r: Dictionary) -> void:
	if r["moved"] > 0:
		EventBus.notification.emit(L.t("보관함 %d곳에 짐 %d개를 내렸습니다") % [r["stores"], r["moved"]])
	if r["left"] > 0:
		EventBus.notification.emit(L.t("짐 %d개는 넣을 자리가 없습니다") % r["left"])


## 켜 둔 정비대 곁에 차를 세웠을 때(VehicleSystem이 부름). 부품이 모자란 차에는 손대지 않는다.
func auto_service(bay: StructurePiece, car: Vehicle) -> void:
	var sim := _factory().sim
	var stores := StorageNet.near(sim, bay.global_position)
	if stores.is_empty():
		return
	if car.cargo_count() > 0:
		_unloaded(ServiceBay.unload(sim, stores, car, true))
	if car.is_complete():
		var used := ServiceBay.service(sim, stores, car)
		if not used.is_empty():
			_serviced(bay, car, used)
		elif car.hp_percent() < 70 or car.fuel < float(car.def["tank"]) * 0.3:
			EventBus.notification.emit(L.t("탈것 정비대: 보관함에 연료나 수리 재료가 없어 손보지 못했습니다"))


var _harvest_rng := RandomNumberGenerator.new()


## 다 캤을 때 덤(들어가는 만큼만)과 효과.
func _finish_harvest(player: Node, res: ResourceNode, def: Dictionary, at: Vector3) -> void:
	for id: String in def.get("finish", {}):
		var n := int(def["finish"][id])
		var got: int = n - player.inventory.add_item(id, n)
		if got > 0:
			EventBus.item_picked_up.emit(id, got)
			EventBus.harvested.emit(id, got, false)
	for id: String in def.get("chance", {}):  # 운이 좋으면 더 나오는 것(드럼통)
		if _harvest_rng.randf() < float(def["chance"][id]) and player.inventory.add_item(id, 1) == 0:
			EventBus.item_picked_up.emit(id, 1)
			EventBus.harvested.emit(id, 1, false)
	if int(def.get("stages", 0)) > 0:
		Sfx.play("ore_break", at)
		Fx.burst("debris", res.global_position + Vector3.UP * 0.4)


## 바라보는 곳의 겉면(효과를 낼 자리). 조준선이 비껴가면 자원의 가슴 높이.
func _harvest_point(player: Node, res: ResourceNode) -> Vector3:
	var from: Vector3 = player.get_eye_position()
	var q := PhysicsRayQueryParameters3D.create(from, from + player.get_aim_direction() * MAX_INTERACT_DISTANCE, LAYER_WORLD, [player.get_rid()])
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(q)
	return hit["position"] if not hit.is_empty() and hit["collider"] == res else res.global_position + Vector3.UP


## 파밍 상자 뒤지기: 처음이면 내용물을 정하고, 들어가는 만큼 가져온다. 가져온 총 개수를 돌려준다.
func request_loot(player: Node, container: Node) -> int:
	if not _alive(player) or not is_instance_valid(container):
		return 0
	if not container.can_interact() or (container is LootContainer and container.is_locked()) or not _in_reach(player, container):
		return 0
	container.ensure_rolled()
	var left: Array = []
	var got_parts: PackedStringArray = []
	var total := 0
	for e: Dictionary in container.items:
		var id: String = e["item"]
		var qty: int = e["qty"]
		var leftover: int = player.inventory.add_item(id, qty)
		var got := qty - leftover
		if got > 0:
			total += got
			got_parts.append("%s x%d" % [ItemDB.get_display_name(id), got])
			EventBus.item_picked_up.emit(id, got)
		if leftover > 0:
			left.append({"item": id, "qty": leftover})
	container.set_items(left)
	EventBus.container_looted.emit()
	var cname: String = container.display_name()
	if total > 0:
		EventBus.notification.emit(L.t("%s: %s 획득") % [cname, ", ".join(got_parts)])
	elif left.is_empty():
		EventBus.notification.emit(L.t("%s: 비어 있음") % cname)
	if not left.is_empty():
		var names := left.map(func(e: Dictionary) -> String: return "%s x%d" % [ItemDB.get_display_name(e["item"]), int(e["qty"])])
		EventBus.notification.emit(L.t("인벤토리가 가득 차 남긴 것: %s") % ", ".join(names))
	EventBus.noise_emitted.emit(container.global_position, LOOT_NOISE)
	return total


## 인벤토리 칸의 아이템 사용: 소비 아이템이면 먹고, 입는 것이면 입고, 무기·도구면 장착/해제.
## 결과: "used", "worn", "equipped", "unequipped", "" (실패)
func request_use_slot(player: Node, slot: int) -> String:
	if not _alive(player):
		return ""
	var s: Variant = player.inventory.get_slot(slot)
	if s == null:
		return ""
	var id: String = s["id"]
	var effects := ItemDB.get_use_effects(id)
	var body := player.get_focused() as AnimalBody
	if body != null and body.animal.ride != null and not body.animal.is_dead() and not AnimalDB.feed(id).is_empty():  # 말을 바라보고 먹이를 쓰면 말이 먹는다
		return "fed" if request_feed(player, body.animal, slot) else ""
	if not BlueprintDB.recipe_of(id).is_empty():
		return "learned" if _learn_blueprint(player, slot, id) else ""
	if id == DecorDB.PAINT_CAN:
		return "paint" if _open_paint(player, slot) else ""
	if id == STASH_NOTE:
		return "read" if _read_stash_note(player, slot) else ""
	if id == BOTTLE_LETTER:
		return "read" if _read_letter(player, slot) else ""
	if not VehicleDB.boat_of_item(id).is_empty():
		return "launched" if _launch_boat(player, slot, id) != null else ""
	if effects.has("filter"):
		return "used" if request_change_filter(player) else ""
	if effects.has("repair"):
		return _use_repair_kit(player, slot, float(effects["repair"]))
	if not ItemDB.get_part(id).is_empty():
		return "fitted" if _fit_from_bag(player, id) else ""
	if not effects.is_empty():
		if not player.stats.apply_effects(effects):
			if effects.has("splint"):
				EventBus.notification.emit(L.t("부러진 곳이 없습니다"))
			return ""
		player.inventory.slots[slot]["count"] -= 1
		if player.inventory.slots[slot]["count"] <= 0:
			player.inventory.slots[slot] = null
		player.inventory.changed.emit()
		EventBus.notification.emit(L.t("%s 사용") % ItemDB.get_display_name(id))
		if player.stats.last_upset:
			EventBus.notification.emit(L.t("배탈이 났습니다. 날고기와 날생선은 모닥불에 구워 드세요") if id in ["raw_meat", "small_fish", "trout", "mackerel", "amberjack"] else L.t("배탈이 났습니다. 빗물은 모닥불에 끓여 마시세요"))
		return "used"
	if not ItemDB.get_wear(id).is_empty():
		return "worn" if request_wear(player, slot) else ""
	if id == Flashlight.ITEM:
		return "light" if player.flashlight.toggle() else ""
	return request_equip(player, id)


## 페인트 통을 열어 아직 모르는 색 하나를 배운다. 모두 알면 쓰지 않는다.
func _open_paint(player: Node, slot: int) -> bool:
	var left: Array = player.tech.unknown_paints()
	if left.is_empty():
		EventBus.notification.emit(L.t("이미 모든 색을 압니다"))
		return false
	var id: String = left.pick_random()
	player.inventory.take_from_slot(slot, 1)
	player.tech.paints[id] = true
	EventBus.notification.emit(L.t("새 색을 배웠습니다: %s (페인트 붓으로 칠하기)") % DecorDB.color_name(id))
	Sfx.play_ui("craft_done")
	return true


## 숨긴 물건 쪽지
const FILTER_ITEM := "mask_filter"
const STASH_NOTE := "stash_note"
const BOTTLE_LETTER := "bottle_letter"


## 쪽지를 읽어 숨긴 물건의 자리를 지도에 표시한다.
func _read_stash_note(player: Node, slot: int) -> bool:
	var places := PlaceSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if places == null or cm == null or cm.gen.island == null:
		EventBus.notification.emit(L.t("이 월드에는 지도가 없습니다(새 게임의 섬에서 쓸 수 있음)"))
		return false
	if not places.can_read():
		EventBus.notification.emit(L.t("이미 찾고 있는 숨긴 물건이 %d곳입니다. 지도의 ×부터 찾아보세요") % places.stashes.size())
		return false
	var from := Vector2(player.global_position.x, player.global_position.z)
	var at := places.read_note(cm.gen, from)
	if at == Vector2.INF:
		EventBus.notification.emit(L.t("쪽지의 그림이 이 근처와 맞지 않습니다. 다른 곳에서 다시 보세요"))
		return false
	player.inventory.take_from_slot(slot, 1)
	var to := at - from
	EventBus.notification.emit(L.t("숨긴 물건: %s쪽 약 %dm, 지도에 × 표시") % [GuardSystem.compass(Vector3(to.x, 0, to.y)), roundi(to.length() / 10.0) * 10])
	Sfx.play_ui("discover")
	return true


## 유리병 편지: 아직 모르는 앞바다 볼거리 하나를 지도에 드러낸다. 남은 곳이 없으면 숨긴 물건 쪽지와 같다.
func _read_letter(player: Node, slot: int) -> bool:
	var places := PlaceSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if places == null or cm == null or cm.gen.island == null:
		EventBus.notification.emit(L.t("이 월드에는 지도가 없습니다(새 게임의 섬에서 쓸 수 있음)"))
		return false
	var from := Vector2(player.global_position.x, player.global_position.z)
	var f := places.reveal_sea(cm.gen, from)
	if f.is_empty():
		return _read_stash_note(player, slot)
	player.inventory.take_from_slot(slot, 1)
	var to: Vector2 = f["center"] - from
	EventBus.notification.emit(L.t("편지에 적힌 바다 위의 자리: %s쪽 약 %dm, 지도에 ? 표시") % [GuardSystem.compass(Vector3(to.x, 0, to.y)), roundi(to.length() / 10.0) * 10])
	Sfx.play_ui("discover")
	return true


# ---------------------------------------------------------------- 배

## 가진 배를 앞의 물에 띄운다. 띄울 물이 없으면 null.
func _launch_boat(player: Node, slot: int, id: String) -> Boat:
	var sys := VehicleSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if sys == null or cm == null or player.is_mounted():
		return null
	var boat := sys.launch(VehicleDB.boat_of_item(id), player.global_position, player.rotation.y) if cm.gen.island != null else null
	if boat == null:
		EventBus.notification.emit(L.t("물가에서 물을 바라보고 쓰세요. 배를 띄울 만큼 깊은 물이 앞에 없습니다"))
		return null
	player.inventory.take_from_slot(slot, 1)
	Sfx.play("splash", boat.global_position)
	EventBus.notification.emit(L.t("%s을 띄웠습니다") % boat.display_name() if boat.is_row() else L.t("%s를 띄웠습니다. 뒤쪽 엔진에 연료를 넣으세요") % boat.display_name())
	return boat


## 빈 뗏목을 거두어 가방에 넣는다.
func request_pack_boat(player: Node, boat: Boat) -> bool:
	if not _alive(player) or not is_instance_valid(boat) or boat.driver != null or not boat.is_row() or boat.cargo_count() > 0 or boat.hp < boat.max_hp() or not _in_reach(player, boat):
		return false
	if player.inventory.add_item(boat.def["kit"], 1) > 0:
		EventBus.notification.emit(L.t("가방이 가득 찼습니다"))
		return false
	boat.queue_free()
	Sfx.play_ui("pickup")
	return true


# ---------------------------------------------------------------- 낚시

## 바라보는 물에 찌를 던진다. 던졌으면 true.
func request_cast(player: Player) -> bool:
	if not _alive(player) or not FishingDB.is_rod(player.equipped_id) or player.fishing.active() or player.water.swimming or player.attack_cooldown_left > 0.0:
		return false
	var spot := cast_spot(player)
	if spot.is_empty():
		EventBus.notification.emit(L.t("물에 던지세요. 너무 얕거나 막힌 곳에는 던질 수 없습니다"))
		return false
	player.attack_cooldown_left = 0.4
	player.fishing.cast(player, spot["at"], spot["water"], player.fishing.current_bait(player.inventory))
	return true


## 던지면 찌가 떨어질 물 {at, water}. 낚을 수 없으면 {}.
func cast_spot(player: Player) -> Dictionary:
	var g := player.water.gen_of(player)
	if g == null:
		return {}
	var span: Array = FishingDB.cfg()["cast"]["range"]
	var eye := player.get_eye_position()
	var dir := player.get_aim_direction()
	var flat := Vector3(dir.x, 0, dir.z).normalized()
	var far := float(span[1])
	if dir.y < -0.05:  # 바라보는 곳의 수면까지. 멀거나 수평이면 가장 멀리
		far = clampf((eye.y - g.water_level(eye.x + flat.x * 6.0, eye.z + flat.z * 6.0)) / -dir.y * Vector2(dir.x, dir.z).length(), float(span[0]), far)
	while far >= float(span[0]) - 0.01:
		var at := eye + flat * far
		var water := FishingDB.water_at(g, at)
		if not water.is_empty():
			at.y = g.water_level(at.x, at.z)
			var q := PhysicsRayQueryParameters3D.create(eye, at + Vector3.UP * 0.1, 1 | 16, player.own_rids())
			if player.get_world_3d().direct_space_state.intersect_ray(q).is_empty():
				return {"at": at, "water": water}
		far -= 1.0
	return {}


func lose_bait(player: Player, bait: String) -> void:
	if not bait.is_empty():
		player.inventory.remove_item(bait, 1)


## 줄이 끊어짐: 미끼를 잃고 낚싯대가 더 닳는다.
func break_line(player: Player, bait: String) -> void:
	lose_bait(player, bait)
	Sfx.play_ui("line_snap")
	EventBus.notification.emit(L.t("줄이 끊어졌습니다. 줄이 붉어지면 잠깐 놓으세요"))
	wear_equipped(player, 4)


## 끌어온 것을 챙긴다. 가방이 가득 차면 발밑에 놓인다.
func request_land_fish(player: Player, got: Dictionary, bait: String) -> bool:
	if not _alive(player) or got.is_empty() or not ItemDB.has_item(str(got.get("item", ""))):
		return false
	lose_bait(player, bait)
	var id: String = got["item"]
	EventBus.notification.emit((L.t("낚았습니다: %s") if float(got["power"]) > 0.0 else L.t("건져 올렸습니다: %s")) % "%s x%d" % [ItemDB.get_display_name(id), int(got["n"])])
	_give_or_drop(player, {id: int(got["n"])}, player.global_position + Vector3.UP * 0.6)
	Sfx.play_ui("fish_land")
	EventBus.noise_emitted.emit(player.global_position, 6.0)
	wear_equipped(player)
	return true


## 감시탑·등대의 쌍안경으로 둘러본다. 새로 드러난 볼거리 수(-1 = 못 함).
func request_lookout(player: Node, node: Node) -> int:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var places := PlaceSystem.find(get_tree())
	if not _alive(player) or not is_instance_valid(node) or not node is Lookout or not _in_reach(player, node) or cm == null or places == null:
		return -1
	var f := cm.gen.built_site(node.place)
	if f.is_empty():
		return -1
	var n := places.look_around(cm.gen, node.global_position, float(f["def"].get("lookout", 0.0)))
	if n > 0:
		EventBus.notification.emit(L.t("멀리 볼거리 %d곳이 보입니다. 지도에 ?로 표시했습니다") % n)
		Sfx.play_ui("discover")
	else:
		EventBus.notification.emit(L.t("둘러보아도 새로 보이는 곳이 없습니다"))
	return n


## 설계도를 읽어 제작법을 배운다. 이미 알면 쓰지 않는다.
func _learn_blueprint(player: Node, slot: int, id: String) -> bool:
	var recipe := BlueprintDB.recipe_of(id)
	if not player.tech.can_learn(recipe):
		EventBus.notification.emit(L.t("이미 아는 제작법입니다: %s") % CraftingDB.get_display_name(recipe))
		return false
	player.inventory.take_from_slot(slot, 1)
	_finish_learning(player, recipe)
	return true


func _finish_learning(player: Node, recipe: String) -> void:
	player.tech.learn(recipe)
	EventBus.notification.emit(L.t("제작법을 배웠습니다: %s") % CraftingDB.get_display_name(recipe))
	Sfx.play_ui("craft_done")
	EventBus.blueprint_learned.emit(recipe)


## 작업대에서 물건 하나를 뜯어보고 제작법을 배운다(물건과 고철이 든다).
func request_analyze(player: Node, recipe: String) -> bool:
	if not _alive(player):
		return false
	if not player.tech.can_learn(recipe):
		EventBus.notification.emit(L.t("이미 아는 제작법입니다: %s") % CraftingDB.get_display_name(recipe))
		return false
	var fs := _factory()
	if fs == null or fs.bench_level(player.global_position) < 1:
		EventBus.notification.emit(L.t("작업대 근처에서 뜯어볼 수 있습니다"))
		return false
	var c := BlueprintDB.analyze_cost(recipe)
	if not _has_all(player, c):
		EventBus.notification.emit(L.t("재료 부족: %s") % _lack_text(player, c))
		return false
	_take_all(player, c)
	_finish_learning(player, recipe)
	return true


## 인벤토리 칸의 옷·방어구를 입는다. 그 부위에 입고 있던 것은 그 칸으로 돌아온다.
func request_wear(player: Node, slot: int) -> bool:
	var s: Variant = player.inventory.get_slot(slot) if _alive(player) else null
	if s == null or WornGear.slot_of(s["id"]).is_empty():
		return false
	var inv: Inventory = player.inventory
	if WornGear.slot_of(s["id"]) == "back":
		var keep := inv.used_slots() - (1 if player.gear.worn_id("back").is_empty() else 0)
		if keep > player.inventory_slots + int(ItemDB.get_wear(s["id"]).get("slots", 0)):
			EventBus.notification.emit(L.t("가방에 든 것이 많아 이 배낭으로 바꿀 수 없습니다"))
			return false
	inv.slots[slot] = null
	var before: Dictionary = player.gear.put_on(s)
	if not before.is_empty():
		if inv.is_slot_empty(slot) and slot < inv.slot_count:
			inv.slots[slot] = {"id": before["id"], "count": 1, "dur": before["dur"]}
		else:
			inv.add_item(before["id"], 1, [before["dur"]])
	inv.changed.emit()
	Sfx.play_ui("gear_metal" if bool(ItemDB.get_wear(s["id"]).get("hard", false)) else "gear_cloth")
	EventBus.notification.emit(L.t("%s 입음") % ItemDB.get_display_name(s["id"]))
	return true


## 입은 것을 벗어 인벤토리에 넣는다. 자리가 없으면 벗지 못한다.
func request_take_off(player: Node, gear_slot: String) -> bool:
	if not _alive(player) or player.gear.worn_id(gear_slot).is_empty():
		return false
	var id: String = player.gear.worn_id(gear_slot)
	if player.inventory.room_for(id) <= 0:
		EventBus.notification.emit(L.t("인벤토리에 자리가 없어 벗을 수 없습니다"))
		return false
	if player.inventory.used_slots() + 1 > player.inventory.slot_count - int(ItemDB.get_wear(id).get("slots", 0)):
		EventBus.notification.emit(L.t("가방에 든 것이 많아 배낭을 벗을 수 없습니다"))
		return false
	var item: Dictionary = player.gear.take_off(gear_slot)
	player.inventory.add_item(id, 1, [item["dur"]])
	Sfx.play_ui("gear_metal" if bool(ItemDB.get_wear(id).get("hard", false)) else "gear_cloth")
	EventBus.notification.emit(L.t("%s 벗음") % ItemDB.get_display_name(id))
	return true


## 강물을 그 자리에서 마신다. 끓이지 않은 물이라 배탈이 날 수 있다(효과 = data/survival.json river_water).
func request_drink_river(player: Node) -> bool:
	if not _alive(player) or player.stats.thirst >= player.stats.max_of("thirst") - 1.0:
		return false
	if not player.stats.apply_effects(player.stats.cfg.get("river_water", {})):
		return false
	Sfx.play_ui("drink")
	if player.stats.last_upset:
		EventBus.notification.emit(L.t("배탈이 났습니다. 강물은 급할 때만 마시세요"))
	return true


## 마을 손 펌프의 물을 마신다. 땅속 물이라 배탈이 나지 않는다(효과 = data/survival.json pump_water).
func request_drink_pump(player: Node, pump: Node) -> bool:
	if not _alive(player) or not pump is WaterPump or not _in_reach(player, pump) or player.stats.thirst >= player.stats.max_of("thirst") - 1.0:
		return false
	if not player.stats.apply_effects(player.stats.cfg.get("pump_water", {})):
		return false
	(pump as WaterPump).pump()
	Sfx.play("pour_water", pump.global_position)
	Sfx.play_ui("drink")
	return true


## 큰 시설의 비상 발전기: 처음엔 수리 도구 하나로 고치고 시동을 건다. 고쳐 둔 것은 바로 다시 건다.
func request_start_generator(player: Node, gen: Node) -> bool:
	if not _alive(player) or not is_instance_valid(gen) or not gen is FacilityGenerator or not _in_reach(player, gen):
		return false
	var sys := FacilitySystem.find(get_tree())
	if sys == null or not sys.runs_on_generator(gen.facility) or sys.power(gen.facility) != FacilitySystem.POWER_OFF:
		return false
	var need := not bool(sys.state_of(gen.facility)["repaired"])
	if need and player.inventory.count_item(FacilityGenerator.REPAIR_ITEM) < 1:
		EventBus.notification.emit(L.t("%s가 필요합니다") % ItemDB.get_display_name(FacilityGenerator.REPAIR_ITEM))
		return false
	if not sys.start_generator(gen.facility):
		return false
	if need:
		player.inventory.remove_item(FacilityGenerator.REPAIR_ITEM, 1)
	return true


## 발전소 조작 장치: 투입구는 필요한 물건을 넣고, 밸브는 열고, 조작대는 준비가 끝났으면 시동을 건다.
func request_use_device(player: Node, dev: Node) -> bool:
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
			EventBus.notification.emit(dev.get_interaction_prompt())
			return false
		return sys.start_generator(dev.facility)
	var needs := sys.step_needs(dev.facility, dev.step)
	for id: String in needs:
		if player.inventory.count_item(id) < int(needs[id]):
			EventBus.notification.emit(L.t("%s가 필요합니다") % ("%s %d" % [ItemDB.get_display_name(id), int(needs[id])]))
			return false
	for id: String in needs:
		player.inventory.remove_item(id, int(needs[id]))
	sys.do_step(dev.facility, dev.step)
	Sfx.play("build_place", dev.global_position + Vector3.UP)
	EventBus.noise_emitted.emit(dev.global_position, BUILD_NOISE)
	return true


## 보안 창고 문: 등급에 맞는 카드 한 장을 쓰고 연다. 안쪽에서는 카드 없이 열린다.
func request_open_vault(player: Node, door: Node) -> bool:
	if not _alive(player) or not is_instance_valid(door) or not door is SecureDoor or not door.can_interact() or not _in_reach(player, door):
		return false
	var at: Vector3 = door.global_position + Vector3.UP * 1.4
	if door.is_inside(player.get_eye_position()):
		door.let_out()
		return true
	var rs := Restock.find(get_tree())
	if rs == null or not player.inventory.remove_item(door.card(), 1):
		Sfx.play("card_deny", at)
		EventBus.notification.emit(L.t("%s가 필요합니다") % ItemDB.get_display_name(door.card()))
		return false
	Sfx.play("card_ok", at)
	rs.open_vault(door.facility, door.tier)
	EventBus.noise_emitted.emit(at, BUILD_NOISE)
	return true


## 쓰러진 자리에 남은 가방: 들어가는 만큼 돌려받는다. 돌려받은 칸 수.
func request_take_bag(player: Node, bag: Node) -> int:
	if not _alive(player) or not is_instance_valid(bag) or not bag is DropBag or not bag.can_interact() or not _in_reach(player, bag):
		return 0
	var left: Array = []
	for s: Dictionary in bag.items:
		var n: int = player.inventory.add_item(s["id"], int(s["count"]), [int(s["dur"])] if s.has("dur") else [])
		if n > 0:
			var rest := s.duplicate()
			rest["count"] = n
			left.append(rest)
	var got: int = bag.items.size() - left.size()
	bag.items = left
	Sfx.play("bag_open", bag.global_position)
	if left.is_empty():
		EventBus.notification.emit(L.t("떨어뜨린 물건을 모두 되찾았습니다"))
		DeathBags.find(get_tree()).remove(bag)
	else:
		EventBus.notification.emit(L.t("가방이 가득 차 %d칸을 남겼습니다") % left.size())
	return got


## 시설 사건·화물선·대형 시추대의 잠긴 상자: 잠금을 풀기 시작한다. 경보가 울린다.
func request_unlock_crate(player: Node, crate: Node) -> bool:
	if not _alive(player) or not is_instance_valid(crate) or not crate is LockedCrate or not crate.is_locked() or not _in_reach(player, crate):
		return false
	if crate.keeper != null:
		return crate.keeper.start_unlock()
	var ev := SiteEvents.find(get_tree())
	return ev != null and ev.start_unlock()


## 승강장 호출기: 열차를 부른다. 열차에 실린 숯이 모자라면 그만큼 넣는다.
func request_call_train(player: Node, box: Node) -> bool:
	if not _alive(player) or not is_instance_valid(box) or not box is MetroCall or not _in_reach(player, box):
		return false
	var sys := MetroSystem.find(get_tree())
	if sys == null or not sys.call_state(box.station).is_empty():
		return false
	var need := sys.call_cost(box.station)
	if need > 0:
		if player.inventory.count_item(sys.fuel_item()) < need:
			EventBus.notification.emit(L.t("%s가 필요합니다") % ("%s %d" % [ItemDB.get_display_name(sys.fuel_item()), need]))
			return false
		player.inventory.remove_item(sys.fuel_item(), need)
		sys.fuel += need
	return sys.call_to(box.station)


## 열차: 조작대를 잡거나, 화구에 숯을 넣거나, 선로에서 올라탄다.
func request_use_train(player: Node, part: Node) -> bool:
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
		EventBus.notification.emit(L.t("%s가 필요합니다") % ItemDB.get_display_name(sys.fuel_item()))
		return false
	player.inventory.remove_item(sys.fuel_item(), n)
	sys.fuel += n
	Sfx.play("build_place", part.global_position + Vector3.UP)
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
				EventBus.notification.emit(L.t("탱크가 가득 찼습니다") if free <= 0 else L.t("%s가 필요합니다") % ItemDB.get_display_name(item))
				return false
			player.inventory.remove_item(item, n)
			DigWork.add_fuel(sys, f, n)
			Sfx.play("build_place", at)
		"picker":
			EventBus.notification.emit(L.t("캘 광석: %s") % ItemDB.get_display_name(DigWork.pick_next(sys, f)))
			Sfx.play("build_place", at)
		"lever":
			if not DigWork.toggle(sys, f):
				return false
			Sfx.play("siren" if DigWork.running(sys, f) else "build_place", at)
		"bunker":
			if DigWork.bin_count(sys, f) <= 0:
				return false
			var got := DigWork.take(sys, f, player.inventory)
			if got.is_empty():
				EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
				return false
			for k: String in got:
				EventBus.item_picked_up.emit(k, got[k])
		_: return false
	EventBus.noise_emitted.emit(at, BUILD_NOISE)
	return true


## 시설이 만들어 낸 것(백신)을 가방에 들어가는 만큼 꺼낸다.
func _take_yield(player: Node, sys: FacilitySystem, dev: Node) -> bool:
	var id := sys.yield_item(dev.facility)
	var want := sys.yield_left(dev.facility)
	var got: int = want - player.inventory.add_item(id, want)
	if got <= 0:
		EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
		return false
	sys.take_yield(dev.facility, got)
	EventBus.item_picked_up.emit(id, got)
	return true


## 인벤토리 칸 옮기기(빠른 칸 정리). 같은 물건이면 합치고 다르면 맞바꾼다.
func request_move_slot(player: Node, from: int, to: int) -> bool:
	return _alive(player) and player.inventory.move_slot(from, to)


## 묶음에서 qty개를 떼어 다른 칸에 놓는다(to = -1이면 빈칸). 놓은 칸 번호, 못 했으면 -1.
func request_split_slot(player: Node, from: int, qty: int, to := -1) -> int:
	if not _alive(player):
		return -1
	var at: int = player.inventory.split_slot(from, qty, to)
	if at < 0 and to < 0:
		EventBus.notification.emit(L.t("나누어 놓을 빈칸이 없습니다"))
	return at


## 수리 도구: 손에 든 무기·도구의 내구도를 최대치의 ratio만큼 되살린다. 든 것이 멀쩡하면 입은 것 가운데 가장 닳은 것을 고친다.
## 쓰고 있는 방독면의 필터를 가방의 새것으로 간다. auto = 필터가 다 돼 저절로 가는 것(갈 것이 없어도 조용히 실패).
func request_change_filter(player: Node, auto := false) -> bool:
	if not _alive(player):
		return false
	var worn: String = player.gear.worn_id("face")
	if not WornGear.is_filter(worn):
		if not auto:
			EventBus.notification.emit(L.t("방독면을 먼저 쓰세요"))
		return false
	if player.gear.condition("face") > 0.97:
		EventBus.notification.emit(L.t("필터가 아직 새것입니다"))
		return false
	if player.inventory.count_item(FILTER_ITEM) < 1:
		return false
	player.inventory.remove_item(FILTER_ITEM, 1)
	player.gear.refill_filter()
	Sfx.play_ui("filter_swap")
	EventBus.notification.emit(L.t("새 필터로 갈았습니다 (남은 필터 %d개)") % player.inventory.count_item(FILTER_ITEM))
	return true


func _use_repair_kit(player: Node, slot: int, ratio: float) -> String:
	var eq: String = player.equipped_id
	var ws: int = player.inventory.first_slot_of(eq) if ItemDB.has_durability(eq) else -1
	var mx := ItemDB.get_max_durability(eq)
	var cur: int = player.inventory.get_durability(ws) if ws >= 0 else 0
	if ws < 0 or cur >= mx:
		var worn: String = player.gear.most_worn_slot()
		if not worn.is_empty():
			player.inventory.take_from_slot(slot, 1)
			var ratio_now: float = player.gear.repair(worn, ratio)
			Sfx.play_ui("craft_done")
			EventBus.notification.emit(L.t("%s 수리 (내구도 %d%%)") % [ItemDB.get_display_name(player.gear.worn_id(worn)), roundi(100.0 * ratio_now)])
			return "used"
		if ws < 0:
			EventBus.notification.emit(L.t("고칠 무기나 도구를 손에 드세요"))
		else:
			EventBus.notification.emit(L.t("이미 멀쩡합니다: %s") % ItemDB.get_display_name(eq))
		return ""
	player.inventory.slots[slot]["count"] -= 1
	if player.inventory.slots[slot]["count"] <= 0:
		player.inventory.slots[slot] = null
	var now := mini(mx, cur + ceili(mx * ratio))
	player.inventory.set_durability(ws, now)  # changed 신호도 여기서
	Sfx.play_ui("craft_done")
	EventBus.notification.emit(L.t("%s 수리 (내구도 %d%%)") % [ItemDB.get_display_name(eq), roundi(100.0 * now / mx)])
	return "used"


## 손에 든 무기·도구를 amount만큼 닳게 한다. 0이 되면 부서져 없어진다(같은 물건이 더 있으면 그것을 든다). 부서졌으면 true.
func wear_equipped(player: Node, amount := 1) -> bool:
	var id: String = player.equipped_id
	if id.is_empty() or not ItemDB.has_durability(id):
		return false
	var slot: int = player.inventory.first_slot_of(id)
	if slot < 0:
		return false
	var mx := ItemDB.get_max_durability(id)
	var before: int = player.inventory.get_durability(slot)
	var after := before - amount
	if after <= 0:
		player.inventory.slots[slot] = null
		player.inventory.changed.emit()  # 마지막 하나였으면 Player가 맨손으로 바꾼다
		Sfx.play_ui("break", -4.0)
		EventBus.notification.emit(L.josa(L.t("%s이(가) 부서졌습니다") % ItemDB.get_display_name(id)))
		return true
	player.inventory.set_durability(slot, after)
	if before * 5 > mx and after * 5 <= mx:
		EventBus.notification.emit(L.t("%s 내구도가 얼마 남지 않았습니다 (%d%%). 수리 도구로 고치세요") % [ItemDB.get_display_name(id), roundi(100.0 * after / mx)])
	return false


## 손에 들 수 있는 물건인가(무기·총·도구·건축 도구).
func can_equip(item_id: String) -> bool:
	return not (ItemDB.get_weapon(item_id).is_empty() and ItemDB.get_tool(item_id).is_empty() and not ItemDB.is_gun(item_id) and ItemDB.get_throwable(item_id).is_empty() and ItemDB.get_bow(item_id).is_empty() and ItemDB.get_build_tool(item_id).is_empty() and not FishingDB.is_rod(item_id))


func request_equip(player: Node, item_id: String) -> String:
	if not _alive(player):
		return ""
	if item_id.is_empty() or player.equipped_id == item_id:
		player.set_equipped("")
		EventBus.notification.emit(L.t("맨손"))
		return "unequipped"
	if player.inventory.count_item(item_id) <= 0:
		return ""
	if not can_equip(item_id):
		return ""
	player.set_equipped(item_id)
	EventBus.notification.emit(L.t("%s 장착") % ItemDB.get_display_name(item_id))
	return "equipped"


## times번까지 이어서 만든다(재료나 칸이 떨어지면 거기까지). 하나도 못 만들면 까닭을 알리고 false.
func request_craft(player: Node, recipe_id: String, times := 1) -> bool:
	if not _alive(player):
		return false
	if not CraftingDB.is_hand_recipe(recipe_id):
		EventBus.notification.emit(L.t("기계에서만 만들 수 있습니다"))
		return false
	if not _tech_ok(player, "recipes", recipe_id):
		return false
	if not CraftingDB.has_inputs(player.inventory, recipe_id):
		EventBus.notification.emit(L.t("재료가 부족합니다"))
		return false
	var made := 0
	# 많이 만들 때 하나마다 화면을 새로 쓰지 않게, 바뀜 신호는 끝난 뒤 한 번만
	player.inventory.set_block_signals(true)
	while made < times and CraftingDB.craft(player.inventory, recipe_id):
		made += 1
		EventBus.item_crafted.emit(recipe_id)
	player.inventory.set_block_signals(false)
	player.inventory.changed.emit()
	if made == 0:
		EventBus.notification.emit(L.t("인벤토리 공간이 부족합니다"))
		return false
	EventBus.notification.emit(L.t("%s 제작 완료") % CraftingDB.get_display_name(recipe_id) + (" ×%d" % made if made > 1 else ""))
	Sfx.play_ui("craft_done")
	EventBus.noise_emitted.emit(player.global_position, 3.0)
	return true


## 기술로 잠겨 있으면 알림을 띄우고 false.
func _tech_ok(player: Node, kind: String, id: String) -> bool:
	var need: String = player.tech.lock_text(kind, id)
	if need.is_empty():
		return true
	EventBus.notification.emit(need)
	return false


## 건축 메뉴 항목(부품 또는 기계)이 잠겼는지 확인.
func _place_tech_ok(player: Node, type: String) -> bool:
	return _tech_ok(player, "machines" if StructureDB.machine_menu.has(type) else "pieces", type)


## 기술 연구: 선행 기술·작업대 근처·재료를 확인하고 재료를 써서 해금한다.
func request_research(player: Node, tech_id: String) -> bool:
	if not _alive(player):
		return false
	var block: String = player.tech.research_block(tech_id)
	if not block.is_empty():
		EventBus.notification.emit(block)
		return false
	var fs := _factory()
	var bench := fs.bench_level(player.global_position) if fs != null else 0
	if bench < 1:
		EventBus.notification.emit(L.t("작업대 근처에서 연구할 수 있습니다"))
		return false
	if bench < TechDB.bench_of(tech_id):
		EventBus.notification.emit(L.t("%d단계 작업대가 필요합니다. 연구 목록 맨 위에서 작업대를 키우세요") % TechDB.bench_of(tech_id))
		return false
	var c: Dictionary = TechDB.get_tech(tech_id)["cost"]
	if not _has_all(player, c):
		EventBus.notification.emit(L.t("재료 부족: %s") % _lack_text(player, c))
		return false
	_take_all(player, c)
	player.tech.unlock(tech_id)
	EventBus.notification.emit(L.t("연구 완료: %s (%s)") % [TechDB.tech_name(tech_id), L.t(TechDB.get_tech(tech_id)["desc"])])
	Sfx.play_ui("craft_done")
	EventBus.tech_unlocked.emit(tech_id)
	return true


## 가까운 작업대를 그 자리에서 다음 단계로 키운다(탐험에서 찾은 부품이 든다).
func request_upgrade_bench(player: Node) -> bool:
	var fs := _factory()
	if not _alive(player) or fs == null:
		return false
	var bench := fs.bench_near(player.global_position)
	if bench == null:
		EventBus.notification.emit(L.t("작업대가 가까이 없습니다"))
		return false
	var nxt := MachineDB.next_stage(bench.type)
	if nxt.is_empty():
		EventBus.notification.emit(L.t("더 키울 수 없습니다"))
		return false
	if not _has_all(player, nxt["cost"]):
		EventBus.notification.emit(L.t("재료 부족: %s") % _lack_text(player, nxt["cost"]))
		return false
	_take_all(player, nxt["cost"])
	var made := fs.building().swap_machine(bench, str(nxt["type"]))
	Sfx.play("build_place", made.global_position)
	EventBus.notification.emit(L.t("작업대를 키웠습니다: %s") % made.display_name())
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	EventBus.structure_built.emit(made.type)
	return true


## 근접 공격. 쿨다운·스태미나 검사 후 조준 방향으로 광선 판정. 나무·바위·광맥을 맞히면 캔다(harvested = 얻은 개수).
func request_melee(player: Node) -> Dictionary:
	var result := {"attacked": false, "hit": false, "target": null, "damage": 0.0, "harvested": 0}
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return result
	var w: Dictionary = player.get_weapon_stats()
	var from: Vector3 = player.get_eye_position()
	var to: Vector3 = from + player.get_aim_direction() * float(w["range"])
	var q := PhysicsRayQueryParameters3D.create(from, to, LAYER_WORLD | LAYER_ZOMBIE | LAYER_STRUCTURE | ZombieHitbox.LAYER, player.own_rids())
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(q)
	var node := hit.get("collider") as ResourceNode
	if node != null and node.is_strike():  # 스태미나는 채집 쪽 값으로 쓴다
		player.attack_cooldown_left = float(w["cooldown"])
		result["attacked"] = true
		result["harvested"] = request_harvest(player, node)
		return result
	if not player.stats.spend_stamina(float(w["stamina"])):
		return result
	player.attack_cooldown_left = float(w["cooldown"])
	result["attacked"] = true
	EventBus.noise_emitted.emit(player.global_position, float(w["noise"]))
	_push_loose(player, from, to if hit.is_empty() else hit["position"], float(w["damage"]) * Creature.HIT_PUSH)
	if hit.is_empty():
		return result
	provoke(hit["collider"])
	var target := ZombieHitbox.owner_of(hit["collider"])
	if target != null and target.has_method("take_damage"):
		if target is Creature:
			(target as Creature).note_hit(hit["position"], player.get_aim_direction() * float(w["damage"]) * Creature.HIT_PUSH)
		var dmg: float = target.take_damage(float(w["damage"]) * player.stats.arm_strength(), player)
		target.hit_fx(hit["position"], hit["normal"])
		result["hit"] = true
		result["target"] = target
		result["damage"] = dmg
		wear_equipped(player)
	return result


# --- 던지기·버리기 ---

const THROW_UP := 0.12  # 겨눈 곳보다 조금 위로 던진다
const DROP_SPEED := 3.2


## 든 물건(사제 폭탄)을 던진다. 몸이 움직이던 속도가 더해진다. 던졌으면 그 몸체.
func request_throw(player: Node) -> ThrownBomb:
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return null
	var id: String = player.equipped_id
	var t := ItemDB.get_throwable(id)
	if t.is_empty() or player.inventory.count_item(id) <= 0:
		return null
	if not player.stats.spend_stamina(float(t.get("stamina", 8.0))):
		return null
	player.attack_cooldown_left = float(t.get("cooldown", 1.1))
	var eye: Vector3 = player.get_eye_position()
	var dir: Vector3 = (player.get_aim_direction() + Vector3.UP * THROW_UP).normalized()
	var from := eye + dir * 0.45
	if AreaHit.is_covered(player.get_world_3d().direct_space_state, eye, from):  # 벽에 붙어 서면 손앞에서 떨어뜨린다
		from = eye
	var bomb := ThrownBomb.throw(player.get_parent(), id, from, dir * float(t.get("speed", 14.0)) + player.velocity * 0.7, player)
	player.inventory.remove_item(id, 1)
	return bomb


## slot 칸의 물건을 qty개(-1 = 전부) 앞으로 던져 버린다. 버린 물건.
func request_drop(player: Node, slot: int, qty := -1) -> Pickup:
	if not _alive(player):
		return null
	var inv: Inventory = player.inventory
	var s: Variant = inv.get_slot(slot)
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if s == null or root == null:
		return null
	var id: String = s["id"]
	var n: int = int(s["count"]) if qty < 0 else mini(qty, int(s["count"]))
	if n <= 0:
		return null
	var dur := inv.get_durability(slot)
	inv.take_from_slot(slot, n)
	var aim: Vector3 = player.get_aim_direction()
	var eye: Vector3 = player.get_eye_position()
	var from: Vector3 = eye + Vector3.DOWN * 0.3
	if not AreaHit.is_covered(player.get_world_3d().direct_space_state, from, from + aim * 0.6):
		from += aim * 0.4
	Sfx.play_ui("swing", -6.0)
	return root.toss(id, n, from, (aim + Vector3.UP * 0.35).normalized() * DROP_SPEED + player.velocity * 0.7, dur)


# --- 총 ---

const GUN_PUSH_MAX := 130.0  # 산탄 한 발이 몸을 미는 힘의 위 한계(피해로 셈)

## 산탄 퍼짐용 난수(시험에서 시드 고정 가능)
var shoot_rng := RandomNumberGenerator.new()


## 사격. 결과: fired(쐈는지), hits(맞힌 좀비 수), damage(준 피해 합), headshots(머리 맞힌 탄 수),
## empty(탄약이 아예 없음), reloading(탄창이 비어 재장전 시작).
## 벽·지형·나무에 막히고, 피해는 좀비에게만 준다. 총소리는 멀리까지 들려 좀비를 끌어모은다.
func request_shoot(player: Node) -> Dictionary:
	var result := {"fired": false, "hits": 0, "damage": 0.0, "headshots": 0, "empty": false, "reloading": false}
	if not _alive(player):
		return result
	var id: String = player.equipped_id
	var g: Dictionary = player.kit.stats(id)
	if g.is_empty() or player.attack_cooldown_left > 0.0 or player.is_reloading():
		return result
	if player.get_mag(id) <= 0:
		if request_reload(player):
			result["reloading"] = true
		else:
			result["empty"] = true
			player.attack_cooldown_left = 0.3
			Sfx.play_ui("dry_fire")
			EventBus.notification.emit(L.t("탄약 없음: %s") % ItemDB.get_display_name(player.gun_ammo(id)))
		return result
	player.set_mag(id, player.get_mag(id) - 1)
	player.attack_cooldown_left = float(g["cooldown"])
	result["fired"] = true
	var from: Vector3 = player.get_eye_position()
	var aim: Vector3 = player.get_aim_direction()
	var space: PhysicsDirectSpaceState3D = player.get_world_3d().direct_space_state
	var spread := deg_to_rad(float(g.get("spread_deg", 0.0))) * float(player.aiming.spread_multiplier(g, player.stats.arm_penalty()))
	if g.has("bolts"):
		_shoot_bolt(player, g, _spread_dir(aim, spread))
		return result
	var per_target := {}  # 맞은 몸 -> [피해 합, 처음 맞은 곳, 법선, 그중 머리에 맞은 피해]
	for i in int(g.get("pellets", 1)):
		var dir := _spread_dir(aim, spread)
		var q := PhysicsRayQueryParameters3D.create(from, from + dir * float(g["range"]), LAYER_WORLD | LAYER_ZOMBIE | LAYER_STRUCTURE | ZombieHitbox.LAYER, player.own_rids())
		var hit := space.intersect_ray(q)
		_push_loose(player, from, q.to if hit.is_empty() else hit["position"], float(g["damage"]) * Creature.HIT_PUSH)
		if hit.is_empty():
			continue
		var target := ZombieHitbox.owner_of(hit["collider"])
		if target != null and target.has_method("take_damage") and target.has_method("is_head_hit"):
			var dmg := float(g["damage"]) * GunKit.reach_ratio(g, from.distance_to(hit["position"]))
			if not per_target.has(target):
				per_target[target] = [0.0, hit["position"], hit["normal"], 0.0]
			if target.is_head_hit(hit["position"]):
				dmg *= float(g.get("headshot", 1.0))
				result["headshots"] += 1
				per_target[target][3] += dmg
			per_target[target][0] += dmg
		else:
			provoke(hit["collider"])
			Fx.burst("impact", hit["position"], hit["normal"])
	for target: Object in per_target:
		var e: Array = per_target[target]
		result["hits"] += 1
		if target is Creature:
			(target as Creature).note_hit(e[1], aim * minf(e[0], GUN_PUSH_MAX) * Creature.HIT_PUSH)
		result["damage"] += target.take_damage(e[0], player, e[3])
		target.hit_fx(e[1], e[2])
	Sfx.play(str(g.get("sound", "turret_shot")), from)
	EventBus.noise_emitted.emit(player.global_position, float(g["noise"]))
	wear_equipped(player)
	return result


# --- 활 ---

const ARROW_FROM := 0.35  # 눈앞 이만큼에서 화살이 나간다(벽에 붙어 서면 눈에서)
const DRAW_NOISE := 2.0


## 활을 당기기 시작해도 되는가: 화살과 스태미나가 있어야 한다. 쓸 화살 id, 안 되면 "".
func request_draw(player: Node) -> String:
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return ""
	var b := ItemDB.get_bow(player.equipped_id)
	if b.is_empty():
		return ""
	var id: String = player.current_arrow()
	if id.is_empty():
		Sfx.play_ui("dry_fire", -4.0)
		EventBus.notification.emit(L.t("화살 없음: 제작 창에서 만들 수 있습니다"))
		return ""
	if not player.stats.spend_stamina(float(b["stamina"])):
		return ""
	Sfx.play_ui("bow_draw")
	EventBus.noise_emitted.emit(player.global_position, DRAW_NOISE)
	return id


## 당긴 활을 놓는다. draw = 당긴 정도(0~1): 약하게 당기면 느리고 약하고 덜 정확하다. 날아가는 화살, 못 쏘면 null.
func request_loose(player: Node, draw: float) -> Arrow:
	if not _alive(player):
		return null
	var b := ItemDB.get_bow(player.equipped_id)
	var id: String = player.current_arrow()
	if b.is_empty() or id.is_empty() or draw < float(b["min_draw"]):
		return null
	player.attack_cooldown_left = float(b["cooldown"])
	player.inventory.remove_item(id, 1)
	var k := clampf(draw, 0.0, 1.0)
	var aim: Vector3 = player.get_aim_direction()
	var from := _launch_point(player)
	var dir := _spread_dir(aim, deg_to_rad(float(b.get("spread_deg", 0.0))) * (1.0 - k))
	var arrow := Arrow.shoot(player.get_parent(), id, from, dir * float(b["speed"]) * lerpf(0.4, 1.0, k), player, shoot_rng, lerpf(0.3, 1.0, k), float(b.get("headshot", 1.0)))
	Sfx.play_ui("bow_shot")
	EventBus.noise_emitted.emit(player.global_position, float(b["noise"]))
	wear_equipped(player)
	return arrow


## 가진 화살 가운데 다음 종류를 쓴다. 바뀐 화살 id(하나뿐이면 그대로).
func request_switch_arrow(player: Node) -> String:
	if not _alive(player):
		return ""
	var have: Array = player.usable_arrows()
	if have.is_empty():
		return ""
	var next: String = have[(have.find(player.current_arrow()) + 1) % have.size()]
	if next != player.current_arrow():
		player.set_arrow(next)
		Sfx.play_ui("pickup", -6.0)
		EventBus.notification.emit(L.t("쓸 화살: %s") % ItemDB.get_display_name(next))
	return next


## 총알·휘두르기가 지나간 길에 있는 조각·시체·바닥 물건을 민다(막지는 않는다).
func _push_loose(player: Node, from: Vector3, to: Vector3, impulse: float) -> void:
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, Blast.PUSH_MASK))
	var b := hit.get("collider") as RigidBody3D
	if b != null and not b.freeze:
		b.sleeping = false
		b.apply_impulse((to - from).normalized() * minf(impulse, b.mass * 6.0), hit["position"] - b.global_position)


## 조준 방향에서 최대 spread(라디안)만큼 무작위로 벗어난 방향.
func _spread_dir(aim: Vector3, spread: float) -> Vector3:
	if spread <= 0.0:
		return aim
	var side := aim.cross(Vector3.UP)
	if side.length() < 0.01:
		side = aim.cross(Vector3.RIGHT)
	side = side.normalized()
	var up := side.cross(aim).normalized()
	var r := spread * sqrt(shoot_rng.randf())  # 원 안에 고르게
	var a := shoot_rng.randf() * TAU
	return (aim + (side * cos(a) + up * sin(a)) * tan(r)).normalized()


## 재장전 시작. 시작했으면 true(탄창이 가득 찼거나 탄약이 없으면 false). 끝나는 처리는 complete_reload.
func request_reload(player: Node) -> bool:
	if not _alive(player) or player.is_reloading():
		return false
	var id: String = player.equipped_id
	var g: Dictionary = player.kit.stats(id)
	if g.is_empty() or player.get_mag(id) >= int(g["magazine"]):
		return false
	var ammo: String = player.gun_ammo(id)
	if player.inventory.count_item(ammo) <= 0:
		EventBus.notification.emit(L.t("탄약 없음: %s") % ItemDB.get_display_name(ammo))
		return false
	player.start_reload(id, float(g["reload"]) * player.stats.arm_slowdown())
	Sfx.play_ui(str(g.get("reload_sound", "reload")))
	EventBus.noise_emitted.emit(player.global_position, 3.0)
	return true


## 재장전 시간이 다 되면 Player가 부른다: 인벤토리 탄약을 탄창으로 옮긴다. 옮긴 수.
func complete_reload(player: Node, id: String) -> int:
	var g: Dictionary = player.kit.stats(id)
	if g.is_empty() or not _alive(player) or player.equipped_id != id:
		return 0
	var ammo: String = player.gun_ammo(id)
	var take := mini(int(g["magazine"]) - player.get_mag(id), player.inventory.count_item(ammo))
	if take <= 0:
		return 0
	if g.has("bolts"):
		player.loaded_bolt = ammo
	player.inventory.remove_item(ammo, take)
	player.set_mag(id, player.get_mag(id) + take)
	return take


# --- 석궁·던지는 창 ---

func _shoot_bolt(player: Node, g: Dictionary, dir: Vector3) -> void:
	var id: String = player.loaded_bolt if not player.loaded_bolt.is_empty() else str(g["ammo"])
	player.loaded_bolt = ""
	Arrow.shoot(player.get_parent(), id, _launch_point(player), dir * float(g["speed"]), player, shoot_rng, 1.0, float(g.get("headshot", 1.0)))
	Sfx.play(str(g["sound"]), player.get_eye_position())
	EventBus.noise_emitted.emit(player.global_position, float(g["noise"]))
	wear_equipped(player)


## 눈앞의 쏘는 자리(벽에 붙어 서면 눈).
func _launch_point(player: Node) -> Vector3:
	var eye: Vector3 = player.get_eye_position()
	var from: Vector3 = eye + player.get_aim_direction() * ARROW_FROM
	return eye if AreaHit.is_covered(player.get_world_3d().direct_space_state, eye, from) else from


## 장전된 석궁의 볼트를 다른 종류로 바꾼다: 든 것을 가방에 돌려놓고 새로 당긴다. 시작했으면 true.
func request_switch_bolt(player: Node) -> bool:
	var id: String = player.equipped_id
	if not _alive(player) or player.is_reloading() or player.get_mag(id) <= 0 or not ItemDB.get_gun(id).has("bolts"):
		return false
	var others: Array = player.usable_bolts(id).filter(func(b: String) -> bool: return b != player.loaded_bolt)
	if others.is_empty():
		return false
	player.set_mag(id, 0)
	player.bolt_id = others[0]
	_give_or_drop(player, {player.loaded_bolt: 1}, player.get_eye_position())
	player.loaded_bolt = ""
	EventBus.notification.emit(L.t("쓸 볼트: %s") % ItemDB.get_display_name(player.bolt_id))
	return request_reload(player)


## 든 창을 던진다. 맞으면 닳고, 박히거나 떨어져 다시 주울 수 있다. 날아가는 창, 못 던지면 null.
func request_hurl(player: Node) -> Arrow:
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return null
	var id: String = player.equipped_id
	var h := ItemDB.get_hurl(id)
	var slot: int = player.inventory.first_slot_of(id)
	if h.is_empty() or slot < 0 or not player.stats.spend_stamina(float(h["stamina"])):
		return null
	player.attack_cooldown_left = float(h["cooldown"])
	var dur: int = player.inventory.get_durability(slot) - int(h["wear"])
	var spear := Arrow.shoot(player.get_parent(), id, _launch_point(player), player.get_aim_direction() * float(h["speed"]) * player.stats.arm_strength() + player.velocity * 0.5, player, shoot_rng, player.stats.arm_strength(), float(h["headshot"]))
	spear.durability = maxi(dur, 1)
	spear.last_throw = dur <= 0
	player.inventory.take_from_slot(slot, 1)
	Sfx.play_ui("spear_throw")
	EventBus.noise_emitted.emit(player.global_position, float(h["noise"]))
	return spear


# --- 총 부착물 ---

## 가방의 부착물을 총에 단다. 그 자리에 있던 것은 가방으로 돌아온다. 달았으면 true.
func request_fit(player: Node, gun: String, part: String) -> bool:
	if not _alive(player) or not GunKit.fits(gun, part) or player.inventory.count_item(gun) <= 0:
		return false
	if player.kit.get_part(gun, GunKit.slot_of(part)) == part or not player.inventory.remove_item(part, 1):
		return false
	var before: String = player.kit.put(gun, GunKit.slot_of(part), part)
	_after_fit(player, gun, [] if before.is_empty() else [before])
	Sfx.play_ui("attach_part")
	EventBus.notification.emit(L.t("%s에 달았습니다: %s") % [ItemDB.get_display_name(gun), ItemDB.get_display_name(part)])
	return true


## 총에서 떼어 가방에 넣는다. 뗐으면 true.
func request_unfit(player: Node, gun: String, slot: String) -> bool:
	if not _alive(player) or player.kit.get_part(gun, slot).is_empty():
		return false
	var part: String = player.kit.put(gun, slot, "")
	_after_fit(player, gun, [part])
	Sfx.play_ui("attach_part")
	EventBus.notification.emit(L.t("뗐습니다: %s") % ItemDB.get_display_name(part))
	return true


## 부착물을 쓰면: 든 총에 맞으면 그 총에, 아니면 가방에서 그 자리가 빈 총에 단다.
func _fit_from_bag(player: Node, part: String) -> bool:
	var guns: Array = []
	for s: Variant in player.inventory.slots:
		if s != null and GunKit.fits(s["id"], part) and player.kit.get_part(s["id"], GunKit.slot_of(part)) != part and not guns.has(s["id"]):
			guns.append(s["id"])
	if guns.is_empty():
		EventBus.notification.emit(L.t("이것을 달 수 있는 총이 가방에 없습니다: %s") % ItemDB.get_display_name(part))
		return false
	var empty := guns.filter(func(g: String) -> bool: return player.kit.get_part(g, GunKit.slot_of(part)).is_empty())
	var gun: String = player.equipped_id if guns.has(player.equipped_id) else str((empty if not empty.is_empty() else guns)[0])
	return request_fit(player, gun, part)


## 총이 가방에서 없어졌을 때(버림·보관·부서짐): 달려 있던 것은 가방에 남는다.
func keep_parts(player: Node, gun: String) -> void:
	var off: Array = player.kit.strip(gun)
	_after_fit(player, gun, off)
	EventBus.notification.emit(L.t("부착물을 떼어 두었습니다: %s") % ", ".join(off.map(func(id: String) -> String: return ItemDB.get_display_name(id))))


## 뗀 것을 돌려주고, 작아진 탄창에서 넘치는 탄을 가방으로 옮긴다.
func _after_fit(player: Node, gun: String, off: Array) -> void:
	var back := {}
	for id: String in off:
		back[id] = int(back.get(id, 0)) + 1
	var g: Dictionary = player.kit.stats(gun)
	var over: int = player.get_mag(gun) - int(g["magazine"])
	if over > 0:
		player.set_mag(gun, int(g["magazine"]))
		back[str(g["ammo"])] = over
	player.refit(gun)
	_give_or_drop(player, back, player.get_eye_position() + Vector3.DOWN * 0.3)


# --- 건축 ---

func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _building_system() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


func _has_all(player: Node, c: Dictionary) -> bool:
	for k: String in c:
		if player.inventory.count_item(k) < int(c[k]):
			return false
	return true


## 모자란 재료만 "가진 수/필요한 수"로.
func _lack_text(player: Node, c: Dictionary) -> String:
	var out: PackedStringArray = []
	for item: String in c:
		var have: int = player.inventory.count_item(item)
		if have < int(c[item]):
			out.append("%s %d/%d" % [ItemDB.get_display_name(item), have, int(c[item])])
	return ", ".join(out)


func _take_all(player: Node, c: Dictionary) -> void:
	for k: String in c:
		player.inventory.remove_item(k, int(c[k]))


## 부품 배치(항상 첫 등급으로). aim = 플레이어 시선 레이캐스트 결과 + 시선(from, dir). 결과 {ok, reason, piece}
func request_place(player: Node, type: String, aim: Dictionary, rot_steps := 0) -> Dictionary:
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
	var ev := bs.evaluate(type, aim, player.global_position, player.rotation.y, rot_steps)
	if not ev["ok"]:
		out["reason"] = ev["reason"]
		EventBus.notification.emit(ev["reason"])
		return out
	var tier := StructureDB.first_tier(type)
	var c := StructureDB.cost(type, tier)
	if not _has_all(player, c):
		out["reason"] = L.t("재료 부족: %s") % _lack_text(player, c)
		EventBus.notification.emit(out["reason"])
		return out
	_take_all(player, c)
	out["piece"] = bs.place(type, ev["xform"], ev["depth"], tier, 0, bool(ev.get("grounded", false)))
	if out["piece"] != null:
		Sfx.play("build_place", out["piece"].global_position)
		Fx.burst("dust", out["piece"].global_position + Vector3.UP * 0.2)
		if out["piece"].is_bed():
			set_home_bed(player, out["piece"])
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
	if not _piece_ok(player, piece):
		return false
	var nt := tier if not tier.is_empty() else StructureDB.next_tier(piece.type, piece.tier)
	if not StructureDB.higher_tiers(piece.type, piece.tier).has(nt):
		EventBus.notification.emit(L.t("더 강화할 수 없습니다"))
		return false
	if not _tech_ok(player, "tiers", nt):
		return false
	var c := StructureDB.cost(piece.type, nt)
	if not _has_all(player, c):
		EventBus.notification.emit(L.t("재료 부족: %s") % _lack_text(player, c))
		return false
	_take_all(player, c)
	piece.set_tier(nt)
	_building_system().settle_on(piece)
	Sfx.play(Sfx.hit_sound_for_tier(nt), piece.global_position + Vector3.UP)
	EventBus.notification.emit(L.josa(L.t("%s(으)로 강화") % piece.display_name()))
	EventBus.structure_upgraded.emit(piece)
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return true


## 놓인 부품 돌리기(벽 앞뒤, 계단·지붕 방향). 재료는 들지 않는다.
func request_rotate(player: Node, piece: Node) -> bool:
	if not _piece_ok(player, piece):
		return false
	if not _building_system().rotate_piece(piece):
		EventBus.notification.emit(L.t("이 부품은 돌릴 수 없습니다"))
		return false
	Sfx.play("build_place", piece.global_position)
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
	if not _piece_ok(player, piece):
		return 0
	var why := paint_block(piece)
	if why.is_empty() and color is String and not color.is_empty() and not (DecorDB.has_color(color) and player.tech.knows_paint(color)):
		why = L.t("모르는 색입니다. 페인트 통을 찾아 여세요")
	if not why.is_empty():
		EventBus.notification.emit(why)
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
		Sfx.play("brush", piece.global_position + Vector3.UP)
		if n > 1:
			EventBus.notification.emit(L.t("%d개를 꾸몄습니다") % n)
	return n


## 간판·액자의 그림 고르기. 재료는 들지 않는다.
func request_set_mark(player: Node, piece: Node, mark: int) -> bool:
	if not _piece_ok(player, piece) or mark < 0 or mark >= OuterShapes.marks_for(piece.type).size() or piece.mark == mark:
		return false
	piece.set_mark(mark)
	Sfx.play("brush", piece.global_position)
	return true


func request_repair(player: Node, piece: Node) -> bool:
	if not _piece_ok(player, piece):
		return false
	var c := _building_system().repair_cost(piece)
	if c.is_empty():
		EventBus.notification.emit(L.t("수리할 필요가 없습니다"))
		return false
	if not _has_all(player, c):
		EventBus.notification.emit(L.t("재료 부족: %s") % _lack_text(player, c))
		return false
	_take_all(player, c)
	piece.repair_full()
	Sfx.play("build_place", piece.global_position)
	EventBus.notification.emit(L.t("%s 수리 완료") % piece.display_name())
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return true


## 철거: 현재 내구도 비율만큼 재료 일부를 돌려받는다. 받치던 부품은 무너진다.
func request_demolish(player: Node, piece: Node) -> bool:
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
	EventBus.notification.emit(L.t("%s 철거%s") % [pname, (L.t(" (받침 잃은 %d개 붕괴)") % fell) if fell > 0 else ""])
	return true


## 인벤토리에 넣고, 넘치면 바닥에 떨어뜨린다. wear = 닳은 무기·도구의 내구도(아이템 -> [내구도, ...]).
func _give_or_drop(player: Node, items: Dictionary, pos: Vector3, wear: Dictionary = {}) -> void:
	for k: String in items:
		var worn: Array = wear.get(k, [])
		var left: int = player.inventory.add_item(k, int(items[k]), worn)
		if left > 0:
			var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
			if root == null:
				continue
			if ItemDB.has_durability(k):
				var rest := worn.slice(int(items[k]) - left)  # 인벤토리에 들어간 만큼 앞에서 썼음
				for j in left:
					root.toss(k, 1, pos, _scatter(), int(rest[j]) if j < rest.size() else -1)
			else:
				root.toss(k, left, pos, _scatter())


func _scatter() -> Vector3:
	return Vector3(randf_range(-1.2, 1.2), 2.0, randf_range(-1.2, 1.2))


# --- 자동화 ---

func _machine_ok(player: Node, piece: Node, reach := MAX_INTERACT_DISTANCE + 1.0) -> FactorySim.Machine:
	if not _alive(player) or not is_instance_valid(piece) or not piece is StructurePiece or not piece.is_machine():
		return null
	var fs := _factory()
	if fs == null or fs.machine_piece(piece.piece_id) != piece:
		return null
	var center: Vector3 = piece.global_position + Vector3.UP * (MachineDB.size_of(piece.type).y * 0.5)
	if player.get_eye_position().distance_to(center) > reach:
		return null
	return fs.sim.get_machine(piece.piece_id)


## 상인·생존자·자판기와 거래 시작(손이 닿는 거리에서만): 거래 창을 연다.
func request_talk(player: Node, shop: Node) -> bool:
	if not _shop_ok(player, shop):
		return false
	if shop is Recycler:
		shop.open_for(player.inventory)
	else:
		shop.on_talk()
	EventBus.survivor_opened.emit(shop)
	return true


## 교환 index를 times번까지. 한 번이라도 바꿨으면 true.
func request_trade(player: Node, shop: Node, index: int, times := 1) -> bool:
	if not _shop_ok(player, shop):
		return false
	var done := 0
	var why := ""
	while done < times:
		why = shop.trade(player.inventory, index)
		if why != "":
			break
		done += 1
	if done == 0:
		EventBus.notification.emit(L.t("교환할 수 없습니다: %s") % why)
		return false
	var o: Dictionary = shop.offers()[index]
	EventBus.notification.emit((L.t("재활용: %s → %s") if shop is Recycler else L.t("교환: %s → %s")) % [TradeCounter.items_text(o["give"], done), TradeCounter.items_text(o["get"], done)])
	Sfx.play_ui("pickup")
	return true


## 마을 생존자를 기지로 부른다.
func request_invite(player: Node, who: Node) -> bool:
	var home := SettlerSystem.find(get_tree())
	if home == null or not who is Survivor or who.outpost or not who.visible or not _shop_ok(player, who):
		return false
	var why := home.invite_block(who)
	if why != "":
		EventBus.notification.emit(why)
		return false
	home.invite(who)
	Sfx.play_ui("craft_done")
	EventBus.settlers_changed.emit()
	return true


## 기지에 사는 생존자에게 말을 건다: 일 맡기는 창을 연다.
func request_settler(player: Node, body: Node) -> bool:
	if not body is SettlerBody or not _shop_ok(player, body):
		return false
	body.on_talk()
	EventBus.settler_opened.emit(body)
	return true


func request_settler_job(player: Node, body: Node, job: String) -> bool:
	if not body is SettlerBody or not _shop_ok(player, body) or not body.sys.set_job(body.who, job):
		return false
	EventBus.notification.emit(L.t("%s: 알았어. %s 맡을게") % [body.who.display_name(), SettlerDB.job_name(job)])
	return true


func request_settler_leave(player: Node, body: Node) -> bool:
	if not body is SettlerBody or not _shop_ok(player, body):
		return false
	body.sys.dismiss(body.who)
	EventBus.settlers_changed.emit()
	return true


func _shop_ok(player: Node, shop: Node) -> bool:
	if player == null or not is_instance_valid(shop) or not (shop is Survivor or shop is SettlerBody or shop is VendingMachine or shop is Recycler) or not shop.is_inside_tree():
		return false
	var center: Vector3 = (shop as Node3D).global_position + Vector3.UP * 1.0
	if player.get_eye_position().distance_to(center) > float(SurvivorDB.value("talk_range", 3.5)) + 0.8:
		return false
	if shop.outpost and SafeZone.is_hostile(get_tree()):
		EventBus.notification.emit(L.t("적대 상태라 거래해 주지 않습니다"))
		return false
	return true


## 플레이어가 상인·자판기를 때리거나 쐈다(경비를 맞힌 것은 Scientist가 스스로 안다).
func provoke(collider: Object) -> void:
	if collider is Survivor or collider is VendingMachine:
		collider.on_attacked_by_player()


## 기계 창 열기(상태는 바꾸지 않음).
# --- 잠 ---

## 이 침대를 쓰러진 뒤 일어날 자리로 정한다(놓거나 누울 때).
func set_home_bed(player: Node, piece: StructurePiece) -> void:
	if player.home_bed != piece.piece_id:
		player.home_bed = piece.piece_id
		EventBus.notification.emit(L.t("이제 쓰러지면 이 천막에서 일어납니다") if piece.is_camp() else L.t("이제 쓰러지면 이 침대에서 일어납니다"))


## 침대에서 잔다: 피로가 다 풀리고 밤이 지날 때까지(최대 sleep_max_sec) 시간을 건너뛴다. 그동안 기계도 돌아가고,
## 허기·갈증은 천천히 줄고 감염은 그대로 진행한다. 습격 시각이 되거나 몸이 나빠지면 깬다.
## 결과: slept(잤는지), hours(잔 게임 시간), reason(rested·max·raid·hurt·died 또는 못 잔 이유).
func request_sleep(player: Node, piece: Node) -> Dictionary:
	var res := {"slept": false, "hours": 0.0, "reason": ""}
	if _machine_ok(player, piece) == null or not bool(MachineDB.get_def(piece.type).get("bed", false)):
		return res
	set_home_bed(player, piece)
	player.stats.comfort = _factory().comfort_at(piece.global_position, player.is_sheltered())
	var why := sleep_blocker(player)
	if not why.is_empty():
		res["reason"] = why
		match why:
			"not_tired":
				EventBus.notification.emit(L.t("아직 졸리지 않습니다 (피로 %d%%)") % roundi(player.stats.fatigue))
			"raid":
				EventBus.notification.emit(L.t("습격 중에는 잘 수 없습니다"))
			"rescue":
				EventBus.notification.emit(L.t("구조를 기다리는 동안에는 잘 수 없습니다"))
			"zombies":
				EventBus.notification.emit(L.t("근처에 좀비가 있어 잘 수 없습니다"))
			"air":
				EventBus.notification.emit(L.t("공기가 독해 잘 수 없습니다"))
			"animals":
				EventBus.notification.emit(L.t("사나운 짐승이 가까이 있어 잘 수 없습니다"))
			"scientists":
				EventBus.notification.emit(L.t("무장 과학자들이 찾고 있어 잘 수 없습니다"))
		return res
	var st: SurvivalStats = player.stats
	var fcfg: Dictionary = st.cfg["fatigue"]
	var fs := _factory()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var fire: float = player.warmth() + float(MachineDB.get_def(piece.type).get("camp", {}).get("warmth_c", 0.0))
	var max_sec := float(fcfg["sleep_max_sec"])
	var wake_hp := float(fcfg["wake_health_below"])
	var start_hp := st.health
	var slept := 0.0
	var reason := "max"
	var settlers := SettlerSystem.find(get_tree())
	while slept < max_sec:
		if rd != null and rd.raid_due():
			reason = "raid"
			break
		WorldTime.advance(SLEEP_STEP)
		if fs != null and not fs.sim.machines.is_empty():
			fs.advance(SLEEP_STEP)
		if settlers != null:
			settlers.skip(SLEEP_STEP)
		st.sleep_tick(SLEEP_STEP, player.feel(player.local_temperature(), fire))
		slept += SLEEP_STEP
		if st.dead:
			reason = "died"
			break
		if st.fatigue <= 0.0 and not WorldTime.is_night():  # 다 쉬었어도 한밤중에 깨우지 않는다
			reason = "rested"
			break
		if st.health < wake_hp and st.health < start_hp:
			reason = "hurt"
			break
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		cm.skip_time(slept)
	if settlers != null:
		settlers.end_skip()
	var hours := slept * 24.0 / float(WorldTime.cfg["time"]["day_length_sec"])
	player.velocity = Vector3.ZERO
	res = {"slept": true, "hours": hours, "reason": reason}
	match reason:
		"rested":
			EventBus.notification.emit(L.t("%.1f시간 잤습니다. 개운합니다") % hours)
		"max":
			EventBus.notification.emit(L.t("%.1f시간 잤습니다") % hours)
		"raid":
			EventBus.notification.emit(L.t("습격이 다가와 잠에서 깼습니다 (%.1f시간)") % hours)
		"hurt":
			EventBus.notification.emit(L.t("몸이 좋지 않아 잠에서 깼습니다 (%.1f시간)") % hours)
	EventBus.player_slept.emit(hours, reason)
	return res


## 지금 잘 수 없는 이유(없으면 ""): not_tired, raid, rescue, zombies, scientists, animals.
func sleep_blocker(player: Node) -> String:
	var st: SurvivalStats = player.stats
	if st.fatigue < float(st.cfg["fatigue"]["sleep_need_min"]) and not WorldTime.is_night():
		return "not_tired"
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	if rd != null and rd.active:
		return "raid"
	var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
	if eg != null and eg.called and not eg.rescued:
		return "rescue"
	if player.breathing.air > Breathing.NOTICE_AIR:
		return "air"
	var sp := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	if sp != null:
		var pos: Vector3 = player.global_position
		for z: Zombie in sp.get_active():
			if z.is_dead():
				continue
			var d := z.global_position.distance_to(pos)
			if d < SLEEP_ZOMBIE_NEAR or (d < SLEEP_ZOMBIE_CHASE and z.state in [Zombie.State.CHASE, Zombie.State.ATTACK]):
				return "zombies"
	for s in Scientist.everyone:
		if s.state in [Scientist.State.COMBAT, Scientist.State.SEARCH] and s.global_position.distance_to(player.global_position) < SLEEP_ZOMBIE_CHASE:
			return "scientists"
	for a in Animal.everyone:
		if a.state == Animal.State.HUNT and a.global_position.distance_to(player.global_position) < SLEEP_ZOMBIE_CHASE:
			return "animals"
	return ""


func request_open_machine(player: Node, piece: Node) -> bool:
	if _machine_ok(player, piece) == null:
		return false
	EventBus.machine_opened.emit(piece)
	return true


## 플레이어 → 기계. 넣은 개수.
func request_machine_insert(player: Node, piece: Node, item: String, qty := -1) -> int:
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
			Sfx.play(sound, m.pos + Vector3.UP * 0.5)
		EventBus.notification.emit(L.t("%s x%d 넣음") % [ItemDB.get_display_name(item), n])
	elif want > 0:
		EventBus.notification.emit(L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return n


## 빠른 칸을 뺀 가방의 물건을 보관함에 모두 넣는다(빠른 칸에도 있는 종류는 남김). 넣은 종류 수.
func request_machine_insert_all(player: Node, piece: Node) -> int:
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
	EventBus.notification.emit(L.t("%d종 넣음") % kinds if kinds > 0 else L.t("넣을 수 없습니다(가득 참 또는 받지 않음)"))
	return kinds


## 둘레 보관함들(가까운 것부터). 손이 닿는 보관함에서만 쓸 수 있고, 아니면 빈 목록.
func _stores_around(player: Node, piece: Node) -> Array[FactorySim.Machine]:
	var none: Array[FactorySim.Machine] = []
	var m := _machine_ok(player, piece)
	return StorageNet.near(_factory().sim, m.pos) if StorageNet.is_store(m) else none


## 가방의 물건을 둘레 보관함의 제자리로 나눠 넣는다(빠른 칸 물건은 남김). StorageNet.put_away의 결과.
func request_put_away(player: Node, piece: Node) -> Dictionary:
	var stores := _stores_around(player, piece)
	var r := StorageNet.put_away(_factory().sim, stores, player.inventory) if not stores.is_empty() else {"kinds": 0, "stores": 0, "left": 0}
	if stores.is_empty():
		return r
	if r["kinds"] > 0:
		EventBus.notification.emit(L.t("보관함 %d곳에 %d종을 나눠 넣었습니다") % [r["stores"], r["kinds"]])
	if r["left"] > 0:
		EventBus.notification.emit(L.t("%d종은 넣을 곳이 없습니다. 보관함에 맡을 갈래를 정하거나 하나를 먼저 넣어 두세요") % r["left"])
	elif r["kinds"] == 0:
		EventBus.notification.emit(L.t("나눠 넣을 물건이 없습니다"))
	return r


## 둘레 보관함끼리 물건을 제자리로 옮긴다. 옮긴 개수.
func request_tidy(player: Node, piece: Node) -> int:
	var stores := _stores_around(player, piece)
	if stores.is_empty():
		return 0
	var n := StorageNet.tidy(_factory().sim, stores)
	EventBus.notification.emit(L.t("보관함 %d곳을 정리했습니다(옮긴 물건 %d개)") % [stores.size(), n] if n > 0 else L.t("이미 정리되어 있습니다"))
	return n


## 보관함이 맡을 갈래를 켜고 끈다(정리할 때만 쓰고, 손이나 컨베이어로 넣는 것은 막지 않는다).
func request_store_group(player: Node, piece: Node, group: String) -> bool:
	var m := _machine_ok(player, piece)
	if not StorageNet.is_store(m) or not ItemGroups.IDS.has(group):
		return false
	if not m.keeps.erase(group):
		m.keeps[group] = true
	_factory().refresh_sign(piece.piece_id)
	return true


## 둘레 보관함 어디에 있든 꺼낸다(모아 보기). piece는 손이 닿는 보관함. 꺼낸 개수.
func request_take_around(player: Node, piece: Node, item: String, qty := -1) -> int:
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
	EventBus.notification.emit(L.t("%s x%d 꺼냄") % [ItemDB.get_display_name(item), got] if got > 0 else L.t("인벤토리가 가득 찼습니다"))
	return got


## 가방 정리: 빠른 칸은 두고 나머지를 합쳐 갈래 순서로 늘어놓는다.
func request_sort_bag(player: Node) -> void:
	if _alive(player):
		player.inventory.sort_bag(Inventory.HOTBAR_SLOTS)


## 기계 → 플레이어. 꺼낸 개수(인벤토리가 차면 나머지는 기계에 남음).
func request_machine_take(player: Node, piece: Node, item: String, qty := -1) -> int:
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
			Sfx.play("harvest_crop", m.pos + Vector3.UP * 0.5)
	if n > 0:
		EventBus.notification.emit(L.t("%s x%d 꺼냄") % [ItemDB.get_display_name(item), n])
	else:
		EventBus.notification.emit(L.t("인벤토리가 가득 찼습니다"))
	return n


func request_machine_recipe(player: Node, piece: Node, recipe_id: String) -> bool:
	var m := _machine_ok(player, piece)
	if m == null:
		return false
	if m.def.has("garden"):
		if not _factory().sim.set_recipe(m, recipe_id):
			return false
		EventBus.notification.emit(L.t("다음에 심기: %s") % CropDB.crop_name(recipe_id))
		return true
	if not _tech_ok(player, "recipes", recipe_id):
		return false
	if not _factory().sim.set_recipe(m, recipe_id):
		return false
	EventBus.notification.emit(L.t("제작법: %s") % CraftingDB.get_display_name(recipe_id))
	return true


## 이 기계(자원 분류기)에서 나가는 컨베이어. 아니면 null.
func _link_from(player: Node, piece: Node, link_id: int) -> FactorySim.Link:
	var m := _machine_ok(player, piece)
	var l: FactorySim.Link = _factory().sim.links.get(link_id) if m != null else null
	return l if l != null and l.from_id == m.id else null


## 자원 분류기에서 나가는 컨베이어에 아이템을 맡기거나 뺀다("" = 모두 빼고 나머지를 보냄).
func request_sorter_pick(player: Node, piece: Node, link_id: int, item: String, on := true) -> bool:
	var l := _link_from(player, piece, link_id)
	return l != null and _factory().sim.set_pick(l, item, on)


## 맡긴 아이템을 most개까지만 채우고 least개로 줄면 다시 채운다(most 0 = 제한 없음).
func request_sorter_limit(player: Node, piece: Node, link_id: int, item: String, least: int, most: int) -> bool:
	var l := _link_from(player, piece, link_id)
	return l != null and _factory().sim.set_limit(l, item, least, most)


## 스위치·타이머·배터리 계기에 같은 전력망의 기계를 맡기거나 뺀다.
func request_control_targets(player: Node, piece: Node, ids: Array, on: bool) -> bool:
	var m := _machine_ok(player, piece)
	return m != null and PowerControl.set_targets(_factory().sim, m, ids, on)


## 타이머의 시각, 배터리 계기의 양을 정한다(turns_on이면 켜는 쪽).
func request_control_mark(player: Node, piece: Node, turns_on: bool, value: int) -> bool:
	var m := _machine_ok(player, piece)
	if m == null or not PowerControl.set_mark(m, turns_on, value):
		return false
	Sfx.play("timer_dial", piece.global_position + Vector3.UP)
	return true


## 전력 분배기로 기계가 전기를 받는 순위(1~3)를 정한다.
func request_power_rank(player: Node, piece: Node, ids: Array, rank: int) -> bool:
	var m := _machine_ok(player, piece)
	return m != null and PowerControl.set_rank(_factory().sim, m, ids, rank)


## 전력 분배기의 순위 하나를 통째로 끄거나 다시 켠다.
func request_power_row(player: Node, piece: Node, row: int) -> bool:
	var m := _machine_ok(player, piece)
	if m == null or not m.def.has("splitter") or row < 1 or row > PowerControl.RANKS:
		return false
	var opened: bool = m.closed_rows.erase(row)
	if not opened:
		m.closed_rows[row] = true
	_factory().touch_looks()
	Sfx.play("switch_on" if opened else "switch_off", piece.global_position + Vector3.UP)
	return true


func request_machine_toggle(player: Node, piece: Node) -> bool:
	var m := _machine_ok(player, piece)
	if m == null:
		return false
	m.enabled = not m.enabled
	if m.def.has("control") or m.def.has("splitter"):
		_factory().touch_looks()
		Sfx.play("switch_on" if m.enabled else "switch_off", piece.global_position + Vector3.UP)
	EventBus.notification.emit("%s %s" % [MachineDB.machine_name(m.type), L.t("켬") if m.enabled else L.t("끔")])
	return true


## 무전기로 구조 요청(최종 목표). 결과 {ok, reason}
func request_call_rescue(player: Node, piece: Node) -> Dictionary:
	var m := _machine_ok(player, piece)
	if m == null or not bool(m.def.get("radio", false)):
		return {"ok": false, "reason": L.t("무전기를 바라보세요")}
	var eg := player.get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
	if eg == null:
		return {"ok": false, "reason": L.t("지금은 구조를 요청할 수 없습니다")}
	var r := eg.call_rescue(piece)
	if not r["ok"]:
		EventBus.notification.emit(str(r["reason"]))
	return r


## 컨베이어 설치: from 기계에서 to 기계로. 결과 {ok, reason, link_id}
func request_link(player: Node, from: Node, to: Node) -> Dictionary:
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
	if not _tech_ok(player, "machines", "conveyor"):
		out["reason"] = L.t("연구 필요")
		return out
	if player.get_eye_position().distance_to(to.global_position) > MAX_BUILD_DISTANCE + 1.5:
		out["reason"] = L.t("너무 멉니다")
		return out
	var ev := fs.evaluate_link(from, to)
	if not ev["ok"]:
		out["reason"] = ev["reason"]
		EventBus.notification.emit(ev["reason"])
		return out
	var c: Dictionary = ev["cost"]
	if not _has_all(player, c):
		out["reason"] = L.t("재료 부족: %s") % _lack_text(player, c)
		EventBus.notification.emit(out["reason"])
		return out
	_take_all(player, c)
	out["link_id"] = fs.create_link(from, to)
	out["ok"] = true
	Sfx.play("build_place", to.global_position)
	EventBus.structure_built.emit(StructureDB.CONVEYOR)
	EventBus.notification.emit(L.t("컨베이어 연결: %s → %s (%.1fm)") % [from.display_name(), to.display_name(), ev["length"]])
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	return out


## 컨베이어 철거: 재료 절반과 위에 있던 물건을 돌려받는다.
func request_unlink(player: Node, link_id: int) -> bool:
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
	EventBus.notification.emit(L.t("컨베이어 철거"))
	return true


func request_toggle_door(player: Node, piece: Node) -> bool:
	if not _alive(player) or not is_instance_valid(piece) or not piece is StructurePiece or not piece.is_door():
		return false
	if player.driving != null:  # 차 안에서는 가까운 차고 문·대문만(request_garage)
		if not piece.is_drive_door() or garage_ahead(player) != piece:
			return false
	elif not _in_reach(player, piece):
		return false
	if piece.is_open and piece.is_hole_blocked():
		EventBus.notification.emit(L.t("문 밑에 무언가 있어 닫을 수 없습니다") if piece.is_drive_door() else L.t("해치에 누가 있어 닫을 수 없습니다"))
		return false
	var who: Vector3 = player.driving.global_position if player.driving != null else player.global_position
	if not piece.is_open and piece.is_outer_gate() and piece.is_sweep_blocked(piece.swing_from(who)):
		EventBus.notification.emit(L.t("문이 열릴 자리에 차가 있습니다"))
		return false
	piece.set_open(not piece.is_open, who)
	EventBus.noise_emitted.emit(piece.global_position, 3.0)
	Sfx.play(piece.door_sound(), piece.global_position + Vector3.UP)
	return true


## 차를 탄 채 여닫을 수 있는 차고 문이나 대문: GARAGE_REACH 안에서 가장 가까운 것. 없으면 null.
func garage_ahead(player: Node) -> StructurePiece:
	var bs := _building_system()
	if bs == null or player.driving == null:
		return null
	var at: Vector3 = player.driving.global_position
	var best: StructurePiece = null
	var best_d := GARAGE_REACH
	for p: StructurePiece in bs.pieces.values():
		if p.is_drive_door():
			var d := p.closest_point(at).distance_to(at)
			if d < best_d:
				best = p
				best_d = d
	return best


## 전리품 떨어뜨리기. loot = [{"item","chance","min","max"}]. 떨어뜨린 Pickup 목록을 돌려준다.
func drop_loot(pos: Vector3, loot: Array, rng: RandomNumberGenerator) -> Array:
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	var out: Array = []
	if root == null:
		return out
	for entry: Variant in loot:
		if typeof(entry) != TYPE_DICTIONARY or rng.randf() > float(entry.get("chance", 0.0)):
			continue
		var n := rng.randi_range(int(entry.get("min", 1)), int(entry.get("max", 1)))
		var offset := Vector3(rng.randf_range(-0.4, 0.4), 0.25, rng.randf_range(-0.4, 0.4))
		var p: Pickup = root.toss(str(entry["item"]), n, pos + offset + Vector3.UP * 0.5, Vector3(offset.x * 3.0, 2.2, offset.z * 3.0))
		if p != null:
			p.left_sec = root.LOOT_SEC
			out.append(p)
	return out


func _alive(player: Node) -> bool:
	return is_instance_valid(player) and not player.stats.dead


func _in_reach(player: Node, target: Node3D) -> bool:
	var eye: Vector3 = player.get_eye_position()
	var p := target.global_position
	if target.has_method("closest_point"):
		p = target.closest_point(eye)  # 차량처럼 큰 상자는 가장 가까운 면까지
	return eye.distance_to(p) <= MAX_INTERACT_DISTANCE
