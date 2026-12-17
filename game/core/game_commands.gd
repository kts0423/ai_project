## 게임 상태를 바꾸는 요청의 단일 입구.
## 지금은 로컬에서 바로 실행하지만, 멀티플레이 때는 서버가 같은 검증을 거쳐 실행한다(서버 권한 구조).
extends Node

const MAX_INTERACT_DISTANCE := 3.5
const LAYER_WORLD := 1
const LAYER_ZOMBIE := 8
const HARVEST_STAMINA := 4.0
const HARVEST_NOISE := 9.0
const LOOT_NOISE := 4.0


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
	var leftover: int = player.inventory.add_item(id, qty)
	var picked := qty - leftover
	if picked <= 0:
		EventBus.notification.emit("인벤토리가 가득 찼습니다")
		return 0
	pickup.set_remaining(leftover)
	EventBus.item_picked_up.emit(id, picked)
	EventBus.notification.emit("%s x%d 획득" % [ItemDB.get_display_name(id), picked])
	EventBus.noise_emitted.emit(pickup.global_position, 2.0)
	return picked


## 채집 요청. 얻은 개수를 돌려준다.
func request_harvest(player: Node, node: Node) -> int:
	if not _alive(player) or not is_instance_valid(node):
		return 0
	if not node.can_interact() or not _in_reach(player, node):
		return 0
	if not player.stats.spend_stamina(HARVEST_STAMINA):
		EventBus.notification.emit("스태미나가 부족합니다")
		return 0
	var want: int = mini(node.yield_per_harvest * player.get_harvest_multiplier(), node.remaining)
	var leftover: int = player.inventory.add_item(node.item_id, want)
	var got := want - leftover
	if got <= 0:
		EventBus.notification.emit("인벤토리가 가득 찼습니다")
		return 0
	node.take_yield(got)
	EventBus.item_picked_up.emit(node.item_id, got)
	EventBus.notification.emit("%s x%d 획득" % [ItemDB.get_display_name(node.item_id), got])
	EventBus.noise_emitted.emit(node.global_position, HARVEST_NOISE)
	return got


## 파밍 상자 뒤지기: 처음이면 내용물을 정하고, 들어가는 만큼 가져온다. 가져온 총 개수를 돌려준다.
func request_loot(player: Node, container: Node) -> int:
	if not _alive(player) or not is_instance_valid(container):
		return 0
	if not container.can_interact() or not _in_reach(player, container):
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
	var cname: String = container.display_name()
	if total > 0:
		EventBus.notification.emit("%s: %s 획득" % [cname, ", ".join(got_parts)])
	elif left.is_empty():
		EventBus.notification.emit("%s: 비어 있음" % cname)
	if not left.is_empty():
		EventBus.notification.emit("인벤토리가 가득 차 %d종을 남겼습니다" % left.size())
	EventBus.noise_emitted.emit(container.global_position, LOOT_NOISE)
	return total


## 인벤토리 칸의 아이템 사용: 소비 아이템이면 먹고, 무기·도구면 장착/해제.
## 결과: "used", "equipped", "unequipped", "" (실패)
func request_use_slot(player: Node, slot: int) -> String:
	if not _alive(player):
		return ""
	var s: Variant = player.inventory.get_slot(slot)
	if s == null:
		return ""
	var id: String = s["id"]
	var effects := ItemDB.get_use_effects(id)
	if not effects.is_empty():
		if not player.stats.apply_effects(effects):
			return ""
		player.inventory.slots[slot]["count"] -= 1
		if player.inventory.slots[slot]["count"] <= 0:
			player.inventory.slots[slot] = null
		player.inventory.changed.emit()
		EventBus.notification.emit("%s 사용" % ItemDB.get_display_name(id))
		return "used"
	return request_equip(player, id)


func request_equip(player: Node, item_id: String) -> String:
	if not _alive(player):
		return ""
	if item_id.is_empty() or player.equipped_id == item_id:
		player.set_equipped("")
		EventBus.notification.emit("맨손")
		return "unequipped"
	if player.inventory.count_item(item_id) <= 0:
		return ""
	if ItemDB.get_weapon(item_id).is_empty() and ItemDB.get_tool(item_id).is_empty():
		return ""
	player.set_equipped(item_id)
	EventBus.notification.emit("%s 장착" % ItemDB.get_display_name(item_id))
	return "equipped"


func request_craft(player: Node, recipe_id: String) -> bool:
	if not _alive(player):
		return false
	if not CraftingDB.has_inputs(player.inventory, recipe_id):
		EventBus.notification.emit("재료가 부족합니다")
		return false
	if not CraftingDB.craft(player.inventory, recipe_id):
		EventBus.notification.emit("인벤토리 공간이 부족합니다")
		return false
	EventBus.notification.emit("%s 제작 완료" % CraftingDB.get_display_name(recipe_id))
	EventBus.noise_emitted.emit(player.global_position, 3.0)
	return true


## 근접 공격. 쿨다운·스태미나 검사 후 조준 방향으로 광선 판정.
func request_melee(player: Node) -> Dictionary:
	var result := {"attacked": false, "hit": false, "target": null, "damage": 0.0}
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return result
	var w: Dictionary = player.get_weapon_stats()
	if not player.stats.spend_stamina(float(w["stamina"])):
		return result
	player.attack_cooldown_left = float(w["cooldown"])
	result["attacked"] = true
	var from: Vector3 = player.get_eye_position()
	var to: Vector3 = from + player.get_aim_direction() * float(w["range"])
	var q := PhysicsRayQueryParameters3D.create(from, to, LAYER_WORLD | LAYER_ZOMBIE, [player.get_rid()])
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(q)
	EventBus.noise_emitted.emit(player.global_position, float(w["noise"]))
	if hit.is_empty():
		return result
	var target: Object = hit["collider"]
	if target != null and target.has_method("take_damage"):
		var dmg := float(w["damage"])
		target.take_damage(dmg, player)
		result["hit"] = true
		result["target"] = target
		result["damage"] = dmg
	return result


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
		var p: Node = root.spawn(str(entry["item"]), n, pos + offset)
		if p != null:
			out.append(p)
	return out


func _alive(player: Node) -> bool:
	return is_instance_valid(player) and not player.stats.dead


func _in_reach(player: Node, target: Node3D) -> bool:
	return player.get_eye_position().distance_to(target.global_position) <= MAX_INTERACT_DISTANCE
