## 가방 속 물건을 쓰고, 입고, 들고, 옮기고, 버리는 요청.
class_name ItemCommands
extends CommandGroup

## 숨긴 물건 쪽지
const FILTER_ITEM := "mask_filter"
const STASH_NOTE := "stash_note"
const BOTTLE_LETTER := "bottle_letter"
const DROP_SPEED := 3.2


## 인벤토리 칸의 아이템 사용: 소비 아이템이면 먹고, 입는 것이면 입고, 무기·도구면 장착/해제.
## 결과: "used", "worn", "equipped", "unequipped", "" (실패)
func request_use_slot(player: Node, slot: int) -> String:
	if Net.body.asks(player, &"request_use_slot", [slot]):
		return ""
	if not _alive(player):
		return ""
	var s: Variant = player.inventory.get_slot(slot)
	if s == null:
		return ""
	var id: String = s["id"]
	var effects := ItemDB.get_use_effects(id)
	var body := player.get_focused() as AnimalBody
	if body != null and body.animal.ride != null and not body.animal.is_dead() and not AnimalDB.feed(id).is_empty():  # 말을 바라보고 먹이를 쓰면 말이 먹는다
		return "fed" if GameCommands.rides.request_feed(player, body.animal, slot) else ""
	if not BlueprintDB.recipe_of(id).is_empty():
		return "learned" if _learn_blueprint(player, slot, id) else ""
	if id == DecorDB.PAINT_CAN:
		return "paint" if _open_paint(player, slot) else ""
	if id == STASH_NOTE:
		return "read" if _read_stash_note(player, slot) else ""
	if id == BOTTLE_LETTER:
		return "read" if _read_letter(player, slot) else ""
	if not VehicleDB.boat_of_item(id).is_empty():
		return "launched" if GameCommands.rides._launch_boat(player, slot, id) != null else ""
	if not VehicleDB.heli_of_item(id).is_empty():
		return "placed" if GameCommands.rides._place_heli(player, slot, id) != null else ""
	if effects.has("filter"):
		return "used" if request_change_filter(player) else ""
	if effects.has("repair"):
		return _use_repair_kit(player, slot, float(effects["repair"]))
	if not ItemDB.get_part(id).is_empty():
		return "fitted" if GameCommands.combat._fit_from_bag(player, id) else ""
	if not effects.is_empty():
		if not player.stats.apply_effects(effects):
			if effects.has("splint"):
				player.tell(L.t("부러진 곳이 없습니다"))
			return ""
		player.inventory.slots[slot]["count"] -= 1
		if player.inventory.slots[slot]["count"] <= 0:
			player.inventory.slots[slot] = null
		player.inventory.changed.emit()
		player.tell(L.t("%s 사용") % ItemDB.get_display_name(id))
		if player.stats.last_upset:
			player.tell(L.t("배탈이 났습니다. 날고기와 날생선은 모닥불에 구워 드세요") if id in ["raw_meat", "small_fish", "trout", "mackerel", "amberjack"] else L.t("배탈이 났습니다. 빗물은 모닥불에 끓여 마시세요"))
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
		player.tell(L.t("이미 모든 색을 압니다"))
		return false
	var id: String = left.pick_random()
	player.inventory.take_from_slot(slot, 1)
	player.tech.paints[id] = true
	player.tell(L.t("새 색을 배웠습니다: %s (페인트 붓으로 칠하기)") % DecorDB.color_name(id))
	player.hear("craft_done")
	return true


## 쪽지를 읽어 숨긴 물건의 자리를 지도에 표시한다.
func _read_stash_note(player: Node, slot: int) -> bool:
	var places := PlaceSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if places == null or cm == null or cm.gen.island == null:
		player.tell(L.t("이 월드에는 지도가 없습니다(새 게임의 섬에서 쓸 수 있음)"))
		return false
	if not places.can_read():
		player.tell(L.t("이미 찾고 있는 숨긴 물건이 %d곳입니다. 지도의 ×부터 찾아보세요") % places.stashes.size())
		return false
	var from := Vector2(player.global_position.x, player.global_position.z)
	var at := places.read_note(cm.gen, from)
	if at == Vector2.INF:
		player.tell(L.t("쪽지의 그림이 이 근처와 맞지 않습니다. 다른 곳에서 다시 보세요"))
		return false
	player.inventory.take_from_slot(slot, 1)
	var to := at - from
	player.tell(L.t("숨긴 물건: %s쪽 약 %dm, 지도에 × 표시") % [GuardSystem.compass(Vector3(to.x, 0, to.y)), roundi(to.length() / 10.0) * 10])
	player.hear("discover")
	return true


## 유리병 편지: 아직 모르는 앞바다 볼거리 하나를 지도에 드러낸다. 남은 곳이 없으면 숨긴 물건 쪽지와 같다.
func _read_letter(player: Node, slot: int) -> bool:
	var places := PlaceSystem.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if places == null or cm == null or cm.gen.island == null:
		player.tell(L.t("이 월드에는 지도가 없습니다(새 게임의 섬에서 쓸 수 있음)"))
		return false
	var from := Vector2(player.global_position.x, player.global_position.z)
	var f := places.reveal_sea(cm.gen, from)
	if f.is_empty():
		return _read_stash_note(player, slot)
	player.inventory.take_from_slot(slot, 1)
	var to: Vector2 = f["center"] - from
	player.tell(L.t("편지에 적힌 바다 위의 자리: %s쪽 약 %dm, 지도에 ? 표시") % [GuardSystem.compass(Vector3(to.x, 0, to.y)), roundi(to.length() / 10.0) * 10])
	player.hear("discover")
	return true


## 설계도를 읽어 제작법을 배운다. 이미 알면 쓰지 않는다.
func _learn_blueprint(player: Node, slot: int, id: String) -> bool:
	var recipe := BlueprintDB.recipe_of(id)
	if not player.tech.can_learn(recipe):
		player.tell(L.t("이미 아는 제작법입니다: %s") % CraftingDB.get_display_name(recipe))
		return false
	player.inventory.take_from_slot(slot, 1)
	GameCommands.craft.finish_learning(player, recipe)
	return true


## 인벤토리 칸의 옷·방어구를 입는다. 그 부위에 입고 있던 것은 그 칸으로 돌아온다.
func request_wear(player: Node, slot: int) -> bool:
	if Net.body.asks(player, &"request_wear", [slot]):
		return false
	var s: Variant = player.inventory.get_slot(slot) if _alive(player) else null
	if s == null or WornGear.slot_of(s["id"]).is_empty():
		return false
	var inv: Inventory = player.inventory
	if WornGear.slot_of(s["id"]) == "back":
		var keep := inv.used_slots() - (1 if player.gear.worn_id("back").is_empty() else 0)
		if keep > player.inventory_slots + int(ItemDB.get_wear(s["id"]).get("slots", 0)):
			player.tell(L.t("가방에 든 것이 많아 이 배낭으로 바꿀 수 없습니다"))
			return false
	inv.slots[slot] = null
	var before: Dictionary = player.gear.put_on(s)
	if not before.is_empty():
		if inv.is_slot_empty(slot) and slot < inv.slot_count:
			inv.slots[slot] = {"id": before["id"], "count": 1, "dur": before["dur"]}
		else:
			inv.add_item(before["id"], 1, [before["dur"]])
	inv.changed.emit()
	player.hear("gear_metal" if bool(ItemDB.get_wear(s["id"]).get("hard", false)) else "gear_cloth")
	player.tell(L.t("%s 입음") % ItemDB.get_display_name(s["id"]))
	return true


## 입은 것을 벗어 인벤토리에 넣는다. 자리가 없으면 벗지 못한다.
func request_take_off(player: Node, gear_slot: String) -> bool:
	if Net.body.asks(player, &"request_take_off", [gear_slot]):
		return false
	if not _alive(player) or player.gear.worn_id(gear_slot).is_empty():
		return false
	var id: String = player.gear.worn_id(gear_slot)
	if player.inventory.room_for(id) <= 0:
		player.tell(L.t("인벤토리에 자리가 없어 벗을 수 없습니다"))
		return false
	if player.inventory.used_slots() + 1 > player.inventory.slot_count - int(ItemDB.get_wear(id).get("slots", 0)):
		player.tell(L.t("가방에 든 것이 많아 배낭을 벗을 수 없습니다"))
		return false
	var item: Dictionary = player.gear.take_off(gear_slot)
	player.inventory.add_item(id, 1, [item["dur"]])
	player.hear("gear_metal" if bool(ItemDB.get_wear(id).get("hard", false)) else "gear_cloth")
	player.tell(L.t("%s 벗음") % ItemDB.get_display_name(id))
	return true


## 인벤토리 칸 옮기기(빠른 칸 정리). 같은 물건이면 합치고 다르면 맞바꾼다.
func request_move_slot(player: Node, from: int, to: int) -> bool:
	if Net.body.asks(player, &"request_move_slot", [from, to]):
		return false
	return _alive(player) and player.inventory.move_slot(from, to)


## 묶음에서 qty개를 떼어 다른 칸에 놓는다(to = -1이면 빈칸). 놓은 칸 번호, 못 했으면 -1.
func request_split_slot(player: Node, from: int, qty: int, to := -1) -> int:
	if Net.body.asks(player, &"request_split_slot", [from, qty, to]):
		return -1
	if not _alive(player):
		return -1
	var at: int = player.inventory.split_slot(from, qty, to)
	if at < 0 and to < 0:
		player.tell(L.t("나누어 놓을 빈칸이 없습니다"))
	return at


## 수리 도구: 손에 든 무기·도구의 내구도를 최대치의 ratio만큼 되살린다. 든 것이 멀쩡하면 입은 것 가운데 가장 닳은 것을 고친다.
## 쓰고 있는 방독면의 필터를 가방의 새것으로 간다. auto = 필터가 다 돼 저절로 가는 것(갈 것이 없어도 조용히 실패).
func request_change_filter(player: Node, auto := false) -> bool:
	if Net.body.asks(player, &"request_change_filter", [auto]):
		return false
	if not _alive(player):
		return false
	var worn: String = player.gear.worn_id("face")
	if not WornGear.is_filter(worn):
		if not auto:
			player.tell(L.t("방독면을 먼저 쓰세요"))
		return false
	if player.gear.condition("face") > 0.97:
		player.tell(L.t("필터가 아직 새것입니다"))
		return false
	if player.inventory.count_item(FILTER_ITEM) < 1:
		return false
	player.inventory.remove_item(FILTER_ITEM, 1)
	player.gear.refill_filter()
	player.hear("filter_swap")
	player.tell(L.t("새 필터로 갈았습니다 (남은 필터 %d개)") % player.inventory.count_item(FILTER_ITEM))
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
			player.hear("craft_done")
			player.tell(L.t("%s 수리 (내구도 %d%%)") % [ItemDB.get_display_name(player.gear.worn_id(worn)), roundi(100.0 * ratio_now)])
			return "used"
		if ws < 0:
			player.tell(L.t("고칠 무기나 도구를 손에 드세요"))
		else:
			player.tell(L.t("이미 멀쩡합니다: %s") % ItemDB.get_display_name(eq))
		return ""
	player.inventory.slots[slot]["count"] -= 1
	if player.inventory.slots[slot]["count"] <= 0:
		player.inventory.slots[slot] = null
	var now := mini(mx, cur + ceili(mx * ratio))
	player.inventory.set_durability(ws, now)  # changed 신호도 여기서
	player.hear("craft_done")
	player.tell(L.t("%s 수리 (내구도 %d%%)") % [ItemDB.get_display_name(eq), roundi(100.0 * now / mx)])
	return "used"


## 손에 든 무기·도구를 amount만큼 닳게 한다. 0이 되면 부서져 없어진다(같은 물건이 더 있으면 그것을 든다). 부서졌으면 true.
func wear_equipped(player: Node, amount := 1) -> bool:
	var id: String = player.equipped_id
	if player.mirror:  # 닳는 것은 방장이 센다
		return false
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
		player.hear("break", -4.0)
		player.tell(L.josa(L.t("%s이(가) 부서졌습니다") % ItemDB.get_display_name(id)))
		return true
	player.inventory.set_durability(slot, after)
	if before * 5 > mx and after * 5 <= mx:
		player.tell(L.t("%s 내구도가 얼마 남지 않았습니다 (%d%%). 수리 도구로 고치세요") % [ItemDB.get_display_name(id), roundi(100.0 * after / mx)])
	return false


## 손에 들 수 있는 물건인가(무기·총·도구·건축 도구).
func can_equip(item_id: String) -> bool:
	return not (ItemDB.get_weapon(item_id).is_empty() and ItemDB.get_tool(item_id).is_empty() and not ItemDB.is_gun(item_id) and ItemDB.get_throwable(item_id).is_empty() and ItemDB.get_bow(item_id).is_empty() and ItemDB.get_build_tool(item_id).is_empty() and not FishingDB.is_rod(item_id))


func request_equip(player: Node, item_id: String) -> String:
	if Net.body.asks(player, &"request_equip", [item_id]):
		return ""
	if not _alive(player):
		return ""
	if item_id.is_empty() or player.equipped_id == item_id:
		player.set_equipped("")
		player.tell(L.t("맨손"))
		return "unequipped"
	if player.inventory.count_item(item_id) <= 0:
		return ""
	if not can_equip(item_id):
		return ""
	player.set_equipped(item_id)
	player.tell(L.t("%s 장착") % ItemDB.get_display_name(item_id))
	return "equipped"


## slot 칸의 물건을 qty개(-1 = 전부) 앞으로 던져 버린다. 버린 물건.
func request_drop(player: Node, slot: int, qty := -1) -> Pickup:
	if Net.body.asks(player, &"request_drop", [slot, qty]):
		return null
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
	player.hear("swing", -6.0)
	return root.toss(id, n, from, (aim + Vector3.UP * 0.35).normalized() * DROP_SPEED + player.velocity * 0.7, dur)


## 가방 정리: 빠른 칸은 두고 나머지를 합쳐 갈래 순서로 늘어놓는다.
func request_sort_bag(player: Node) -> void:
	if Net.body.asks(player, &"request_sort_bag", []):
		return
	if _alive(player):
		player.inventory.sort_bag(Inventory.HOTBAR_SLOTS)
