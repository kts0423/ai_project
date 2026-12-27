## 줍기·채집·짐승 자르기·상자 뒤지기·물 마시기·낚시 요청.
class_name GatherCommands
extends CommandGroup

const HARVEST_STAMINA := 4.0
const HARVEST_NOISE := 9.0
const LOOT_NOISE := 4.0

var _harvest_rng := RandomNumberGenerator.new()


## 줍기 요청. 실제로 주운 개수를 돌려준다(0 = 거부 또는 가득 참).
func request_pickup(player: Node, pickup: Node) -> int:
	if Net.body.asks(player, &"request_pickup", [pickup]):
		return 0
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
		player.tell(L.t("인벤토리가 가득 찼습니다"))
		return 0
	pickup.set_remaining(leftover)
	player.on_screen(EventBus.item_picked_up, id, picked)
	player.tell(L.t("%s x%d 획득") % [ItemDB.get_display_name(id), picked])
	EventBus.noise_emitted.emit(pickup.global_position, 2.0)
	return picked


## 채집 요청. 얻은 주된 자원 개수를 돌려준다. 도구 힘·약점은 HarvestDB·ResourceNode 규칙.
## 휘둘러 캐는 대상(나무·바위·광맥)은 바라보는 곳이 약점 표시면 더 얻고, 다 베면 플레이어 반대쪽으로 쓰러진다.
func request_harvest(player: Node, node: Node) -> int:
	if Net.body.asks(player, &"request_harvest", [node]):
		return 0
	if not _alive(player) or not is_instance_valid(node) or not node is ResourceNode:
		return 0
	var res := node as ResourceNode
	if not res.can_interact() or not _in_reach(player, res):
		return 0
	var tool: String = player.equipped_id
	if not HarvestDB.can_harvest(res.kind, tool):
		player.tell(L.t("%s: 곡괭이가 있어야 캘 수 있습니다") % res.display_name())
		return 0
	if player.inventory.room_for(res.item_id) <= 0:
		player.tell(L.t("인벤토리가 가득 찼습니다"))
		return 0
	if not player.stats.spend_stamina(HARVEST_STAMINA):
		player.tell(L.t("스태미나가 부족합니다"))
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
		GameCommands.items.wear_equipped(player)  # 도구로 캐면 도구가 닳는다
	Net.world.sound("hit_weak" if on_weak else str(def.get("sound", "hit_wood")), at)
	Net.world.burst(str(def.get("fx", "chips_wood")), at, (eye - at).normalized())
	res.take_yield(got, away.normalized() if away.length() > 0.05 else player.get_aim_direction())
	player.on_screen(EventBus.item_picked_up, res.item_id, got)
	player.on_screen(EventBus.harvested, res.item_id, got, on_weak)
	if res.remaining > 0:
		res.refresh_weak(eye, on_weak)
	else:
		_finish_harvest(player, res, def, at)
	EventBus.noise_emitted.emit(res.global_position, HARVEST_NOISE)
	return got


# --- 동물 ---

## 시체를 한 번 자른다. 얻은 것 {아이템: 개수}. 인벤토리에 다 안 들어가면 곁에 떨어뜨린다.
func request_butcher(player: Node, animal: Animal) -> Dictionary:
	if Net.body.asks(player, &"request_butcher", [animal]):
		return {}
	if not _alive(player) or not is_instance_valid(animal) or not animal.is_dead() or not animal.is_active() or not _in_reach(player, animal.hitbox()):
		return {}
	if not player.stats.spend_stamina(float(AnimalDB.cfg()["butcher"]["stamina"])):
		player.tell(L.t("스태미나가 부족합니다"))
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
			player.on_screen(EventBus.item_picked_up, id, got[id] - left)
			player.on_screen(EventBus.harvested, id, got[id] - left, false)
	if (AnimalDB.cfg()["butcher"]["tools"] as Dictionary).has(tool) and tool != "":
		GameCommands.items.wear_equipped(player)
	Net.world.sound("butcher", at)
	Net.world.burst("blood", at, Vector3.UP)
	EventBus.noise_emitted.emit(at, LOOT_NOISE)
	return got


## 다 캤을 때 덤(들어가는 만큼만)과 효과.
func _finish_harvest(player: Node, res: ResourceNode, def: Dictionary, at: Vector3) -> void:
	for id: String in def.get("finish", {}):
		var n := int(def["finish"][id])
		var got: int = n - player.inventory.add_item(id, n)
		if got > 0:
			player.on_screen(EventBus.item_picked_up, id, got)
			player.on_screen(EventBus.harvested, id, got, false)
	for id: String in def.get("chance", {}):  # 운이 좋으면 더 나오는 것(드럼통)
		if _harvest_rng.randf() < float(def["chance"][id]) and player.inventory.add_item(id, 1) == 0:
			player.on_screen(EventBus.item_picked_up, id, 1)
			player.on_screen(EventBus.harvested, id, 1, false)
	if int(def.get("stages", 0)) > 0:
		Net.world.sound("ore_break", at)
		Net.world.burst("debris", res.global_position + Vector3.UP * 0.4)


## 바라보는 곳의 겉면(효과를 낼 자리). 조준선이 비껴가면 자원의 가슴 높이.
func _harvest_point(player: Node, res: ResourceNode) -> Vector3:
	var from: Vector3 = player.get_eye_position()
	var q := PhysicsRayQueryParameters3D.create(from, from + player.get_aim_direction() * MAX_INTERACT_DISTANCE, LAYER_WORLD, [player.get_rid()])
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(q)
	return hit["position"] if not hit.is_empty() and hit["collider"] == res else res.global_position + Vector3.UP


## 파밍 상자 뒤지기: 처음이면 내용물을 정하고, 들어가는 만큼 가져온다. 가져온 총 개수를 돌려준다.
func request_loot(player: Node, container: Node) -> int:
	if Net.body.asks(player, &"request_loot", [container]):
		return 0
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
			player.on_screen(EventBus.item_picked_up, id, got)
		if leftover > 0:
			left.append({"item": id, "qty": leftover})
	container.set_items(left)
	player.on_screen(EventBus.container_looted)
	var cname: String = container.display_name()
	if total > 0:
		player.tell(L.t("%s: %s 획득") % [cname, ", ".join(got_parts)])
	elif left.is_empty():
		player.tell(L.t("%s: 비어 있음") % cname)
	if not left.is_empty():
		var names := left.map(func(e: Dictionary) -> String: return "%s x%d" % [ItemDB.get_display_name(e["item"]), int(e["qty"])])
		player.tell(L.t("인벤토리가 가득 차 남긴 것: %s") % ", ".join(names))
	EventBus.noise_emitted.emit(container.global_position, LOOT_NOISE)
	return total


# ---------------------------------------------------------------- 낚시

## 바라보는 물에 찌를 던진다. 던졌으면 true.
func request_cast(player: Player) -> bool:
	if Net.body.asks(player, &"request_cast", []):
		return false
	if not _alive(player) or not FishingDB.is_rod(player.equipped_id) or player.fishing.active() or player.water.swimming or player.attack_cooldown_left > 0.0:
		return false
	var spot := cast_spot(player)
	if spot.is_empty():
		player.tell(L.t("물에 던지세요. 너무 얕거나 막힌 곳에는 던질 수 없습니다"))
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
	if Net.body.asks(player, &"lose_bait", [bait]):
		return
	if not bait.is_empty():
		player.inventory.remove_item(bait, 1)


## 줄이 끊어짐: 미끼를 잃고 낚싯대가 더 닳는다.
func break_line(player: Player, bait: String) -> void:
	if Net.body.asks(player, &"break_line", [bait]):
		return
	lose_bait(player, bait)
	player.hear("line_snap")
	player.tell(L.t("줄이 끊어졌습니다. 줄이 붉어지면 잠깐 놓으세요"))
	GameCommands.items.wear_equipped(player, 4)


## 끌어온 것을 챙긴다. 가방이 가득 차면 발밑에 놓인다.
func request_land_fish(player: Player, got: Dictionary, bait: String) -> bool:
	if Net.body.asks(player, &"request_land_fish", [got, bait]):
		return false
	if not _alive(player) or got.is_empty() or not ItemDB.has_item(str(got.get("item", ""))):
		return false
	lose_bait(player, bait)
	var id: String = got["item"]
	player.tell((L.t("낚았습니다: %s") if float(got["power"]) > 0.0 else L.t("건져 올렸습니다: %s")) % "%s x%d" % [ItemDB.get_display_name(id), int(got["n"])])
	_give_or_drop(player, {id: int(got["n"])}, player.global_position + Vector3.UP * 0.6)
	player.hear("fish_land")
	EventBus.noise_emitted.emit(player.global_position, 6.0)
	GameCommands.items.wear_equipped(player)
	return true


## 강물을 그 자리에서 마신다. 끓이지 않은 물이라 배탈이 날 수 있다(효과 = data/survival.json river_water).
func request_drink_river(player: Node) -> bool:
	if Net.body.asks(player, &"request_drink_river", []):
		return false
	if not _alive(player) or player.stats.thirst >= player.stats.max_of("thirst") - 1.0:
		return false
	if not player.stats.apply_effects(player.stats.cfg.get("river_water", {})):
		return false
	player.hear("drink")
	if player.stats.last_upset:
		player.tell(L.t("배탈이 났습니다. 강물은 급할 때만 마시세요"))
	return true


## 마을 손 펌프의 물을 마신다. 땅속 물이라 배탈이 나지 않는다(효과 = data/survival.json pump_water).
func request_drink_pump(player: Node, pump: Node) -> bool:
	if Net.body.asks(player, &"request_drink_pump", [pump]):
		return false
	if not _alive(player) or not pump is WaterPump or not _in_reach(player, pump) or player.stats.thirst >= player.stats.max_of("thirst") - 1.0:
		return false
	if not player.stats.apply_effects(player.stats.cfg.get("pump_water", {})):
		return false
	(pump as WaterPump).pump()
	Net.world.sound("pour_water", pump.global_position)
	player.hear("drink")
	return true


## 쓰러진 자리에 남은 가방: 들어가는 만큼 돌려받는다. 돌려받은 칸 수.
func request_take_bag(player: Node, bag: Node) -> int:
	if Net.body.asks(player, &"request_take_bag", [bag]):
		return 0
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
	Net.world.note(NetWorld.BAGS, 0)
	Net.world.sound("bag_open", bag.global_position)
	if left.is_empty():
		player.tell(L.t("떨어뜨린 물건을 모두 되찾았습니다"))
		DeathBags.find(get_tree()).remove(bag)
	else:
		player.tell(L.t("가방이 가득 차 %d칸을 남겼습니다") % left.size())
	return got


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
