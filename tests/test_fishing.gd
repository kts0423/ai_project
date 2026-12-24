## v0.72: 낚시 — 자료, 던질 수 있는 물, 입질과 챔질, 감기와 줄 끊김, 미끼, 요리.
extends TestCase

var world: Node3D
var player: Player
var cm: ChunkManager
var notes: Array[String] = []


func before_each() -> void:
	notes.clear()
	EventBus.notification.connect(_note)


func after_each() -> void:
	EventBus.notification.disconnect(_note)
	if is_instance_valid(world):
		world.free()
	world = null


func _note(t: String) -> void:
	notes.append(t)


## 포구의 선착장 끝에서 바다를 보고 낚싯대를 든다.
func _at_pier() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	var f: Dictionary = cm.gen.atlas.places().filter(func(e: Dictionary) -> bool: return e["kind"] == "harbor")[0]
	var at: Vector3 = (f["xform"] as Transform3D) * Vector3(3.2, 0, 15.6)
	at.y = cm.gen.island.sea + 1.5
	cm.load_around_now(at, 1)
	for i in 400:
		player.global_position = at
		player.velocity = Vector3.ZERO
		await get_tree().physics_frame
		if i > 5 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break
	player.rotation.y = (f["xform"] as Transform3D).basis.get_euler().y + PI
	player.head.rotation.x = -0.15
	await physics_frames(20)
	player.inventory.add_item("fishing_rod", 1)
	assert_true(GameCommands.items.can_equip("fishing_rod"))
	player.set_equipped("fishing_rod")
	player.fishing.rng.seed = 5
	await physics_frames(2)


## 상태가 될 때까지 기다린다(최대 sec초).
func _until(state: int, sec: float) -> bool:
	for i in int(sec * 60.0):
		if player.fishing.state == state:
			return true
		await get_tree().physics_frame
	return player.fishing.state == state


func _hook(entry: Dictionary) -> void:
	player.try_attack()
	player.fishing.rng.seed = 5
	assert_true(await _until(Fishing.BITE, 40.0), "입질이 옴")
	player.fishing.hooked = entry
	player.try_attack()
	assert_eq(player.fishing.state, Fishing.REEL, "챔")


func test_data_is_valid_and_bait_matters() -> void:
	assert_eq(FishingDB.validate(), PackedStringArray())
	var rng := RandomNumberGenerator.new()
	rng.seed = 3
	var big := {"": 0, "small_fish": 0}
	for b: String in big:
		for i in 1500:
			big[b] += int(FishingDB.pick("deep", b, rng)["item"] == "amberjack")
	assert_gt(big["small_fish"], big[""] * 1.7, "작은 물고기를 달면 큰 고기가 더 뭄 %s" % big)
	assert_gt(FishingDB.activity(6.0, false), FishingDB.activity(12.0, false), "새벽에 더 잦음")
	for id: String in ["grill_small_fish", "grill_trout", "grill_mackerel", "grill_amberjack"]:
		assert_true(CraftingDB.get_recipe(id)["outputs"].has("cooked_fish"), id)


func test_cast_bite_and_landing_a_fish() -> void:
	await _at_pier()
	var before: int = player.arms.equipped_durability()[0]
	player.inventory.add_item("raw_meat", 2)
	player.fishing.next_bait(player.inventory)
	assert_eq(player.fishing.bait, "raw_meat", "가진 미끼로 바꿈")
	await _hook({"item": "mackerel", "n": 1, "power": 0.45})
	assert_eq(player.fishing.water, "coast" if cm.gen.water_depth(player.fishing.at.x, player.fishing.at.z) < 9.0 else "deep")
	for i in 60 * 40:  # 팽팽하면 놓고 느슨하면 감는다
		if not player.fishing.active():
			break
		player.attack_held = player.fishing.tension < 0.6
		await get_tree().physics_frame
	player.attack_held = false
	assert_eq(player.inventory.count_item("mackerel"), 1, "잡음 %s" % [notes])
	assert_eq(player.inventory.count_item("raw_meat"), 1, "미끼 하나를 씀")
	assert_eq(player.arms.equipped_durability()[0], before - 1, "낚싯대가 닳음")


func test_pulling_without_rest_snaps_the_line() -> void:
	await _at_pier()
	var before: int = player.arms.equipped_durability()[0]
	await _hook({"item": "amberjack", "n": 1, "power": 0.9})
	player.attack_held = true
	for i in 60 * 20:
		if not player.fishing.active():
			break
		await get_tree().physics_frame
	player.attack_held = false
	assert_eq(player.inventory.count_item("amberjack"), 0, "놓침")
	assert_true(notes.any(func(t: String) -> bool: return t.contains("끊어")), "%s" % [notes])
	assert_eq(player.arms.equipped_durability()[0], before - 4)


func test_missed_bite_and_changing_item_stop_fishing() -> void:
	await _at_pier()
	player.try_attack()
	assert_true(await _until(Fishing.BITE, 40.0))
	assert_true(await _until(Fishing.IDLE, 3.0), "챔질을 안 하면 놓침")
	player.attack_cooldown_left = 0.0
	player.try_attack()
	assert_true(player.fishing.active())
	player.set_equipped("")
	await physics_frames(2)
	assert_false(player.fishing.active(), "낚싯대를 넣으면 그만둠")


func test_cannot_cast_on_land() -> void:
	await _at_pier()
	player.rotation.y += PI
	await physics_frames(1)
	player.head.rotation.x = -0.6
	player.try_attack()
	assert_false(player.fishing.active(), "선착장 바닥에는 못 던짐")
	assert_true(notes.any(func(t: String) -> bool: return t.contains("물에 던지")))
