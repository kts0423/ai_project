## v0.54: 안전 거점(자리·상인·자판기·경비·적대 상태), 고철로 사고팔기, 설계도로 배우는 제작법, 저장.
extends TestCase

const SLOT := "unit_test_outpost"
const ID := "f_outpost"

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var f: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	if is_instance_valid(world):
		world.free()
	world = null
	SaveSystem.delete_save(SLOT)


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


## 열린 월드를 띄우고 거점의 (x, z)로 간다.
func _go(x: float, z: float) -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	for other: Dictionary in cm.gen.atlas.facilities():
		if other["kind"] == "outpost":
			f = other
	var p := _at(x, z, 0.15)
	cm.load_around_now(p, 1)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(20)


func _machine(shop: String) -> VendingMachine:
	for m: VendingMachine in get_tree().get_nodes_in_group(VendingMachine.GROUP):
		if m.shop == shop:
			return m
	return null


func _vendor(role: String) -> Survivor:
	for s in world.find_children("*", "", true, false):
		if s is Survivor and s.outpost and s.role == role:
			return s
	return null


# ---------------------------------------------------------------- 데이터와 값

func test_data_is_valid() -> void:
	assert_eq(ShopDB.validate(), PackedStringArray())
	assert_eq(BlueprintDB.validate(), PackedStringArray())
	assert_eq(SurvivorDB.validate(), PackedStringArray())
	assert_eq(ScientistDB.validate(), PackedStringArray())


## 고철로 산 것만으로 만들거나 되팔아 고철이 늘어나는 길이 없다.
func test_no_trade_or_craft_loop_makes_scrap() -> void:
	var swaps: Array = []  # [내는 것, 받는 것]
	for o: Dictionary in ShopDB.every_offer():
		swaps.append([o["give"], o["get"]])
	for id: String in CraftingDB.get_recipe_ids():
		var r := CraftingDB.get_recipe(id)
		swaps.append([r["inputs"], r["outputs"]])
	for id: String in ItemDB.get_all_ids():
		var got := RecycleDB.yields(id, "plant")
		if not got.is_empty():
			swaps.append([{id: 1}, got])
	var cost := {BlueprintDB.CURRENCY: 1.0}  # 하나를 얻는 데 드는 가장 적은 고철
	for i in 12:
		for s: Array in swaps:
			var c := 0.0
			for item: String in s[0]:
				c += float(cost.get(item, INF)) * float(s[0][item])
			if is_inf(c):
				continue
			for item: String in s[1]:
				if item == BlueprintDB.CURRENCY:
					assert_gt(c + 0.001, float(s[1][item]), "고철이 늘어남: %s -> %s (드는 고철 %.1f)" % [s[0], s[1], c])
				elif not cost.has(item) or c / float(s[1][item]) < float(cost[item]):
					cost[item] = c / float(s[1][item])
	assert_true(cost.has("pistol_ammo") and cost.has("metal_plate"), "값을 셈함")


func test_every_blueprint_is_sold_somewhere() -> void:
	var sold := {}
	for o: Dictionary in ShopDB.get_shop("blueprints")["offers"]:
		sold.merge(o["get"])
	for id: String in BlueprintDB.all():
		assert_true(sold.has(BlueprintDB.item_of(id)), "자판기에 있음 " + id)


# ---------------------------------------------------------------- 자리

func test_new_islands_get_one_outpost_and_old_ones_do_not() -> void:
	for s: int in [20261217, 1, 2, 3, 77]:
		var old := TerrainGen.new(cfg, {}, 8, s).atlas.facilities()
		var g := TerrainGen.new(cfg, {}, 9, s)
		var now := g.atlas.facilities()
		var tag := "시드 %d: " % s
		assert_eq(now.size(), old.size() + 1, tag + "거점 하나가 늘어남")
		for i in mini(old.size(), now.size()):
			assert_eq([now[i]["kind"], now[i]["center"]], [old[i]["kind"], old[i]["center"]], tag + "다른 시설은 그 자리")
		if now.is_empty() or now[-1]["kind"] != "outpost":
			assert_true(false, tag + "거점 없음")
			continue
		var o: Dictionary = now[-1]
		assert_eq(o["id"], ID)
		var c := Vector3(o["center"].x, float(o["pad_h"]), o["center"].y)
		assert_true(SafeZone.covers(g, c), tag + "안전 구역")
		assert_false(SafeZone.covers(g, c + Vector3.DOWN * 10.0), tag + "지하는 아님")
		assert_false(SafeZone.covers(g, Vector3(now[0]["center"].x, float(now[0]["pad_h"]), now[0]["center"].y)), tag + "군사시설은 아님")


# ---------------------------------------------------------------- 설계도

func test_blueprint_opens_recipe_and_is_saved() -> void:
	var a := TestHelpers.make_arena(self)
	var p: Player = a["player"]
	p.tech.enabled = true
	assert_false(p.tech.is_unlocked("recipes", "pistol"))
	assert_true(p.tech.lock_text("recipes", "pistol").contains(ItemDB.get_display_name("bp_pistol")))
	p.inventory.add_item("bp_pistol", 2)
	var slot := -1
	for i in p.inventory.slots.size():
		if p.inventory.slots[i] != null and p.inventory.slots[i]["id"] == "bp_pistol":
			slot = i
	assert_eq(GameCommands.items.request_use_slot(p, slot), "learned")
	assert_true(p.tech.is_unlocked("recipes", "pistol"))
	assert_eq(p.inventory.count_item("bp_pistol"), 1)
	GameCommands.items.request_use_slot(p, slot)
	assert_eq(p.inventory.count_item("bp_pistol"), 1, "아는 설계도는 쓰지 않음")
	var other := TechState.new()
	other.from_dict(p.tech.to_dict())
	assert_true(other.is_unlocked("recipes", "pistol"), "저장에서 돌아옴")
	assert_false(other.is_unlocked("recipes", "rifle"))
	a["root"].free()


# ---------------------------------------------------------------- 실제 월드

func test_vending_machine_sells_through_the_window() -> void:
	await _go(-14.0, 2.0)
	var m := _machine("ammo")
	assert_true(m != null, "탄약 자판기")
	if m == null:
		return
	assert_eq(get_tree().get_nodes_in_group(VendingMachine.GROUP).size(), 5)
	player.global_position = m.global_position + m.global_transform.basis.z * 1.6 + Vector3.UP * 0.1
	await physics_frames(6)
	var d := m.global_position + Vector3.UP * 1.2 - player.get_eye_position()
	var cur := player.get_aim_direction()
	player.rotate_look(wrapf(atan2(-d.x, -d.z) - atan2(-cur.x, -cur.z), -PI, PI), 0.0)
	await physics_frames(3)
	player.inventory.add_item("scrap_metal", 40)
	assert_true(player.try_interact(), "바라보고 E")
	var hud = world.get_node("HUD")
	assert_true(hud.machine_open and hud.desk.shop_panel.visible, "거래 창 열림")
	assert_eq(hud.desk.shop_panel.rows.size(), m.offers().size())
	hud.desk.shop_panel.rows[0].pressed.emit()
	assert_eq([player.inventory.count_item("scrap_metal"), player.inventory.count_item("pistol_ammo"), m.stock_left(0)], [28, 12, 5])
	assert_true(GameCommands.people.request_trade(player, m, 0, 5), "되는 만큼만")
	assert_eq([player.inventory.count_item("scrap_metal"), m.stock_left(0)], [4, 3])
	assert_false(GameCommands.people.request_trade(player, m, 0), "고철이 모자람")
	assert_eq(SaveSystem.save_game(SLOT), OK)
	m.counter.state["stock"][0] = 6
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(10)
	assert_eq(_machine("ammo").stock_left(0), 3, "남은 수량이 저장됨")
	WorldTime.day += 1
	WorldTime.hour = 12.0
	_machine("ammo").on_talk()
	assert_eq(_machine("ammo").stock_left(0), 6, "다음 날 다시 채움")


func test_vendors_trade_and_refuse_a_hostile_player() -> void:
	await _go(-6.0, -11.0)
	var zone := SafeZone.find(get_tree())
	assert_true(zone.inside, "안전 구역 안")
	for role: String in SurvivorDB.outpost_roles():
		assert_true(_vendor(role) != null, "상인 " + role)
	var s := _vendor("scrap_buyer")
	if s == null:
		return
	assert_true(GameCommands.people.request_talk(player, s), "계산대 앞에서 손이 닿음")
	var hud = world.get_node("HUD")
	assert_true(hud.machine_open)
	var give: Dictionary = s.offers()[0]["give"]
	for item: String in give:
		player.inventory.add_item(item, int(give[item]))
	hud.desk.shop_panel.rows[0].pressed.emit()
	assert_eq(player.inventory.count_item("scrap_metal"), int(s.offers()[0]["get"]["scrap_metal"]), "팔고 고철을 받음")
	GameCommands.combat.provoke(player, s)
	assert_gt(zone.hostile_left, 299.0)
	assert_false(GameCommands.people.request_talk(player, s), "적대 상태면 거래 안 함")
	await process_frames(30)
	assert_false(hud.machine_open, "열려 있던 창도 닫힘")
	zone.hostile_left = 0.05
	await physics_frames(10)
	assert_true(GameCommands.people.request_talk(player, s), "풀리면 다시 거래")
	zone.offend()
	EventBus.person_died.emit(player)
	assert_eq(zone.hostile_left, 0.0, "쓰러지면 풀림")


func test_guards_leave_visitors_alone_until_attacked() -> void:
	ScientistSystem.allowed = true
	await _go(0.0, 12.0)
	await physics_frames(240)
	var guards: Array = []
	for n in world.find_children("*", "", true, false):
		if n is Scientist and n.is_ally():
			guards.append(n)
	assert_eq(guards.size(), 6, "경비 여섯")
	assert_eq(player.stats.health, 100.0, "손님은 쏘지 않음")
	for g: Scientist in guards:
		assert_eq(g.state, Scientist.State.POST, "제자리")
	if guards.is_empty():
		return
	(guards[0] as Scientist).take_damage(5.0, player)
	assert_gt(SafeZone.find(get_tree()).hostile_left, 0.0, "경비를 때리면 적대 상태")
	for i in 900:
		await get_tree().physics_frame
		if player.stats.health < 99.0:
			break
	assert_lt(player.stats.health, 99.0, "경비가 쏨")
	SafeZone.find(get_tree()).hostile_left = 0.0
	await physics_frames(60)
	player.stats.health = 100.0
	player.stats.bleeding = false
	await physics_frames(240)
	assert_gt(player.stats.health, 99.0, "풀리면 그만 쏨")


func test_zombies_do_not_appear_inside() -> void:
	await _go(0.0, 0.0)
	await physics_frames(60)
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	var tried := 0
	for i in 40:
		var z := sp.try_spawn_ring(_at(0, 0), 5.0, 70.0)
		if z != null:
			tried += 1
			assert_false(SafeZone.covers(cm.gen, z.global_position), "거점 안에 생김")
	print("    [거점] 둘레에 생긴 좀비 %d" % tried)
	assert_gt(tried, 0, "밖에는 생김")
