## v0.56: 동물 — 닭은 달아나고, 늑대는 무리로 물고, 곰은 경고한 뒤 덤비고, 말은 안장을 얹어 탄다. 사냥 보상, 좀비와의 관계, 저장.
extends TestCase

const SLOT := "unit_test_animals"

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var sys: AnimalSystem
var drops: Node3D


func after_each() -> void:
	if get_tree().physics_frame.is_connected(_heal):
		get_tree().physics_frame.disconnect(_heal)
	if is_instance_valid(arena):
		arena.free()
	arena = null
	SaveSystem.delete_save(SLOT)


func _arena(walls: Array = [], player_at := Vector3(0, 0.1, 20), size := 90.0) -> void:
	var bodies: Array = []
	for w: Array in walls:
		bodies.append(TestHelpers.make_box_body(w[0], w[1]))
	var a := TestHelpers.make_nav_arena(self, bodies, size)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	player.global_position = player_at
	drops = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(drops)
	sys = AnimalSystem.new()
	sys.enabled = false
	arena.add_child(sys)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
		var map := player.get_world_3d().navigation_map
		if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, Vector3(5, 0, 5)) == (a["region"] as NavigationRegion3D).get_rid():
			break


func _animal(type: String, at: Vector3, herd := 0) -> Animal:
	var a := sys.spawn(type, at, herd, 99 + int(at.x * 7.0 + at.z * 3.0) + 1000)
	a._sated = 1000.0
	return a


func _until(cond: Callable, sec: float) -> float:
	for i in int(sec * 60.0):
		if cond.call():
			return i / 60.0
		await get_tree().physics_frame
	return -1.0


func _heal() -> void:
	if is_instance_valid(player):
		player.stats.health = 100.0


func _face_player(a: Animal) -> void:
	var to := player.global_position - a.global_position
	a.rotation.y = atan2(-to.x, -to.z)
	a._yaw_to = a.rotation.y


func _horse(at := Vector3(0, 0.1, 0), saddled := true) -> Animal:
	var h := _animal("horse", at)
	h.ride.saddled = saddled
	h.figure.refresh_model()
	h.rotation.y = 0.0
	h._yaw_to = 0.0
	return h


func _mount(h: Animal) -> void:
	player.global_position = h.global_position + Vector3(-1.3, 0, 0)
	await physics_frames(2)
	assert_true(GameCommands.rides.request_horse(player, h), "안장 있는 말에 탐")


# ---------------------------------------------------------------- 데이터

func test_data_models_and_actions_are_valid() -> void:
	assert_true(AnimalDB.validate().is_empty(), ", ".join(AnimalDB.validate()))
	for id: String in AnimalDB.types():
		var t := AnimalDB.get_type(id)
		for m: String in t["models"]:
			for name: String in ([m, m + "_saddle"] if id == "horse" else [m]):
				var b := Beasts.make(name)
				assert_false(b.is_empty(), name)
				var need := ["idle", "walk", "run", "eat", "hit", "death"] + (["trot", "call"] if id != "chicken" else []) + (["attack"] if t.has("attack") else [])
				for action: String in need:
					assert_true((b["player"] as AnimationPlayer).has_animation(action), "%s 동작 %s" % [name, action])
				(b["root"] as Node).free()
	for id: String in ["cooked_meat", "saddle", "fur_coat", "feather_arrow"]:
		assert_false(CraftingDB.get_recipe(id).is_empty(), id + " 제작법")


# ---------------------------------------------------------------- 닭

func test_chicken_runs_from_people_and_gunfire() -> void:
	await _arena([], Vector3(0, 0.1, 5))
	var hen := _animal("chicken", Vector3(0, 0.1, 0))
	await physics_frames(150)
	assert_gt(hen.global_position.distance_to(player.global_position), 8.0, "사람 곁에서 달아남")
	var far := _animal("chicken", Vector3(30, 0.1, -20))
	await physics_frames(30)
	assert_true(far.state in [Animal.State.REST, Animal.State.WANDER], "먼 닭은 한가로움")
	EventBus.noise_emitted.emit(Vector3(20, 0, -20), 60.0)
	assert_eq(far.state, Animal.State.FLEE, "총소리에 놀람")


func test_corpse_gives_more_with_a_knife_then_is_gone() -> void:
	await _arena([], Vector3(0, 0.1, 1.2))
	var got := {}
	for tool: String in ["", "knife"]:
		player.inventory.from_dict(Inventory.new(24, ItemDB).to_dict())
		if tool != "":
			player.inventory.add_item(tool, 1)
		player.set_equipped(tool)
		var w := _animal("wolf", Vector3(0, 0.1, 0))
		w.take_damage(9999.0, player)
		assert_true(w.is_dead() and w.can_interact(), "쓰러진 늑대를 해체할 수 있음")
		await physics_frames(3)
		for i in 10:
			player.attack_cooldown_left = 0.0
			player.stats.stamina = 100.0
			player.butcher(w)
		got[tool] = [player.inventory.count_item("raw_meat"), player.inventory.count_item("leather")]
		await physics_frames(20)
		assert_false(w.is_active(), "다 자르면 사라짐")
	assert_eq(got["knife"], [4, 3], "칼이면 다 얻음")
	assert_lt(got[""][0] + got[""][1], 7, "맨손은 덜 얻음")
	assert_gt(got[""][0], 0, "맨손도 조금은 얻음")


func test_looking_at_corpse_and_clicking_butchers() -> void:
	await _arena([], Vector3(0, 0.1, 1.3))
	var h := _horse(Vector3(0, 0.1, 0))
	h.rotation.y = PI / 2.0
	h.take_damage(9999.0, player)
	await physics_frames(200)
	var to := h.hitbox().global_position - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
	await physics_frames(5)
	assert_true(player.get_focused() is AnimalBody, "시체가 상호작용 대상이 됨")
	assert_true(player.try_attack()["attacked"], "공격 버튼으로 해체")
	assert_eq(h.cuts_left, int(h.cfg["cuts"]) - 1)
	assert_gt(player.inventory.count_item("raw_meat") + float(h.taken["raw_meat"]), 0.3, "고기를 얻음(자투리는 다음에)")


func test_raw_meat_can_upset_and_cooks_on_campfire() -> void:
	var raw := ItemDB.get_use_effects("raw_meat")
	assert_true(raw.has("upset"), "날고기는 배탈이 날 수 있음")
	assert_false(ItemDB.get_use_effects("cooked_meat").has("upset"))
	assert_eq(CraftingDB.get_recipe("cooked_meat")["station"], "campfire")


# ---------------------------------------------------------------- 늑대

func test_wolf_pack_hunts_and_bites_together() -> void:
	await _arena([], Vector3(0, 0.1, 18))
	get_tree().physics_frame.connect(_heal)
	var a := _animal("wolf", Vector3(-2, 0.1, 0), 7)
	var b := _animal("wolf", Vector3(2, 0.1, 0), 7)
	_face_player(a)
	b.rotation.y = 0.0  # 등지고 있어도 무리가 알려 준다
	b._yaw_to = 0.0
	var hurt := [0]
	var count := func(_n: float) -> void: hurt[0] += 1
	EventBus.player_damaged.connect(count)
	assert_gt(await _until(func() -> bool: return a.state == Animal.State.HUNT and b.state == Animal.State.HUNT, 4.0), -0.5, "함께 쫓음")
	assert_gt(await _until(func() -> bool: return a.bites > 0 and b.bites > 0, 14.0), -0.5, "둘 다 묾")
	EventBus.player_damaged.disconnect(count)
	assert_gt(hurt[0], 1, "물려서 다침")


## 네 마리가 덤벼도 한 번에 붙는 것은 둘까지: 나머지는 둘레를 돌고, 다가온 차례에는 저마다 문다.
func test_big_wolf_pack_takes_turns() -> void:
	await _arena([], Vector3(0, 0.1, 18))
	get_tree().physics_frame.connect(_heal)
	var wolves: Array[Animal] = []
	for i in 4:
		wolves.append(_animal("wolf", Vector3(-3 + i * 2, 0.1, 0), 7))
		_face_player(wolves[i])
	var most := int(AnimalDB.get_type("wolf")["attack"]["together"])
	assert_gt(await _until(func() -> bool: return wolves.any(func(w: Animal) -> bool: return w.bites > 0), 14.0), -0.5, "덤빔")
	var crowd := 0
	for i in 900:
		await get_tree().physics_frame
		crowd = maxi(crowd, wolves.filter(func(w: Animal) -> bool: return w._bite_left >= 0.0).size())
	assert_true(crowd >= 1 and crowd <= most, "한꺼번에 무는 수 %d" % crowd)
	var bites := wolves.reduce(func(n: int, w: Animal) -> int: return n + w.bites, 0) as int
	assert_gt(bites, 8, "여전히 위험함: 15초에 %d번" % bites)
	assert_lt(bites, 26, "넷이 쉬지 않고 물 때보다 덜함: %d번" % bites)


func test_half_a_wolf_pack_down_scares_the_rest() -> void:
	await _arena([], Vector3(0, 0.1, 18))
	get_tree().physics_frame.connect(_heal)
	var wolves: Array[Animal] = []
	for i in 4:
		wolves.append(_animal("wolf", Vector3(-3 + i * 2, 0.1, 0), 7))
	for w in wolves:
		w.mind.hunt(player)
	await physics_frames(5)
	wolves[0].take_damage(1000.0, player)
	assert_eq(wolves[3].state, Animal.State.HUNT, "하나 쓰러진 것으로는 물러서지 않음")
	wolves[1].take_damage(wolves[1].max_health * 0.85, player)
	assert_eq(wolves[1].state, Animal.State.FLEE)
	for w: Animal in [wolves[2], wolves[3]]:
		assert_eq(w.state, Animal.State.FLEE, "절반을 잃으면 함께 달아남")
	player.global_position = Vector3(0, 0.1, 10)
	await physics_frames(600)
	assert_true(wolves[2].state != Animal.State.HUNT and wolves[3].state != Animal.State.HUNT, "한동안 다시 덤비지 않음")


func test_early_wolf_packs_are_small() -> void:
	await _arena([], Vector3(0, 0.1, 18))
	var early: Array = AnimalDB.get_type("wolf")["spawn"]["early"]
	var most := {}
	for day: int in [int(early[0]), int(early[0]) + 1]:
		WorldTime.day = day
		for i in 30:
			most[day] = maxi(int(most.get(day, 0)), sys.spawn_group("wolf", Vector3(0, 0.1, 0)))
			for a in sys.active("wolf"):
				a.deactivate()
	assert_eq(most[int(early[0])], int(early[1]), "첫 며칠은 작은 무리")
	assert_eq(most[int(early[0]) + 1], 4, "그 뒤에는 제 크기")


func test_lone_wolf_keeps_away_by_day_but_not_at_night() -> void:
	await _arena([], Vector3(0, 0.1, 18))
	var w := _animal("wolf", Vector3(0, 0.1, 0))
	_face_player(w)
	w._rest(100.0)
	await physics_frames(90)
	assert_true(w.state != Animal.State.HUNT, "낮에 혼자면 덤비지 않음")
	WorldTime.set_hour(1.0)
	assert_gt(await _until(func() -> bool: return w.state == Animal.State.HUNT, 3.0), -0.5, "밤에는 덤빔")


func test_wolves_leave_player_beside_campfire_alone() -> void:
	await _arena([], Vector3(0, 0.1, 14))
	var fs := FakeFire.new()
	sys.free()
	sys = fs
	sys.enabled = false
	arena.add_child(sys)
	fs.at = player.global_position
	for x: float in [-1.5, 1.5]:
		var w := _animal("wolf", Vector3(x, 0.1, 0), 3)
		_face_player(w)
	await physics_frames(120)
	for w in sys.active("wolf"):
		assert_true(w.state != Animal.State.HUNT, "불 곁에는 오지 않음")
	fs.at = Vector3.INF
	assert_gt(await _until(func() -> bool: return sys.active("wolf")[0].state == Animal.State.HUNT, 4.0), -0.5, "불이 없으면 덤빔")


class FakeFire extends AnimalSystem:
	var at := Vector3.INF
	func is_off_limits(p: Vector3) -> bool:
		return at != Vector3.INF and p.distance_to(at) < 4.0


func test_wounded_wolf_flees() -> void:
	await _arena([], Vector3(0, 0.1, 8))
	var w := _animal("wolf", Vector3(0, 0.1, 0))
	w.take_damage(w.max_health * 0.85, player)
	assert_eq(w.state, Animal.State.FLEE, "크게 다치면 달아남")
	await physics_frames(120)
	assert_gt(w.global_position.distance_to(player.global_position), 14.0)


# ---------------------------------------------------------------- 곰

func test_bear_warns_first_then_charges() -> void:
	await _arena([], Vector3(0, 0.1, 14))
	get_tree().physics_frame.connect(_heal)
	var b := _animal("bear", Vector3(0, 0.1, 0))
	_face_player(b)
	assert_gt(await _until(func() -> bool: return b.figure.current_action() == "call", 3.0), -0.5, "일어서서 경고")
	assert_eq(b.state, Animal.State.WARN)
	assert_gt(await _until(func() -> bool: return b.state == Animal.State.HUNT, 8.0), 1.0, "머뭇거리면 덤빔")
	assert_gt(await _until(func() -> bool: return b.bites > 0, 8.0), -0.5, "앞발로 침")


func test_bear_calms_down_when_player_backs_off() -> void:
	await _arena([], Vector3(0, 0.1, 15))
	var b := _animal("bear", Vector3(0, 0.1, 0))
	_face_player(b)
	assert_gt(await _until(func() -> bool: return b.state == Animal.State.WARN, 3.0), -0.5)
	player.global_position = Vector3(0, 0.1, 40)
	assert_gt(await _until(func() -> bool: return b.state == Animal.State.REST, 6.0), -0.5, "물러나면 그만둠")


# ---------------------------------------------------------------- 좀비

func test_zombies_and_beasts_fight() -> void:
	await _arena([], Vector3(0, 0.1, 40))
	var b := _animal("bear", Vector3(0, 0.1, 0))
	var z := spawner.spawn("walker", Vector3(0, 0.1, -6), 5)
	assert_gt(await _until(func() -> bool: return z.prey == b, 6.0), -0.5, "좀비가 곰을 노림")
	assert_gt(await _until(func() -> bool: return z.is_dead(), 12.0), -0.5, "곰이 좀비를 쓰러뜨림")
	assert_false(b.is_dead())
	var hen := _animal("chicken", Vector3(10, 0.1, 0))
	assert_false(hen.is_target(), "좀비는 닭을 쫓지 않음")


func test_turret_ignores_harmless_animals() -> void:
	await _arena()
	assert_false(_animal("chicken", Vector3(5, 0.1, 0)).is_threat())
	assert_false(_horse(Vector3(9, 0.1, 0)).is_threat())
	assert_true(_animal("wolf", Vector3(-9, 0.1, 0)).is_threat())


# ---------------------------------------------------------------- 맞는 자리

func test_shots_hit_long_body_and_head() -> void:
	await _arena([], Vector3(0, 0.1, 20))
	var h := _horse(Vector3(0, 0.1, 0))
	await physics_frames(3)
	var space := h.get_world_3d().direct_space_state
	for z: float in [-0.8, 0.8]:
		var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(-5, 1.1, z), Vector3(5, 1.1, z), Creature.LAYER_BODY | ZombieHitbox.LAYER))
		assert_eq(ZombieHitbox.owner_of(hit.get("collider")), h, "가슴과 엉덩이 모두 맞음 %s" % z)
		assert_false(h.is_head_hit(hit.get("position", Vector3.ZERO)), "몸통은 머리가 아님")
	var head := (h._skel.global_transform * h._skel.get_bone_global_pose(h._head_bone)).origin
	assert_true(h.is_head_hit(head))


# ---------------------------------------------------------------- 말

func test_saddle_then_ride_and_dismount() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0))
	var h := _horse(Vector3(0, 0.1, 0), false)
	await physics_frames(3)
	assert_false(GameCommands.rides.request_horse(player, h), "안장이 없으면 못 탐")
	player.inventory.add_item("saddle", 1)
	assert_true(GameCommands.rides.request_horse(player, h), "안장을 얹음")
	assert_eq(player.inventory.count_item("saddle"), 0)
	assert_true(h.figure.made_model.ends_with("_saddle"), "안장 있는 모습")
	assert_true(GameCommands.rides.request_horse(player, h), "탐")
	await physics_frames(5)
	assert_eq(player.seat.mount, h)
	assert_gt(player.get_eye_position().y, 2.0, "눈높이가 높아짐")
	player.move_input = Vector2(0, 1)
	await physics_frames(180)
	assert_between(h.ride.v, 4.0, 5.5, "속보")
	assert_lt(h.global_position.z, -6.0, "앞(-Z)으로 감")
	assert_lt(player.global_position.distance_to(h.ride.seat()), 0.3, "안장에 붙어 있음")
	player.move_input = Vector2.ZERO
	assert_true(player.try_interact(), "E로 내림")
	assert_eq(player.seat.mount, null)
	await physics_frames(60)
	assert_true(player.is_on_floor(), "땅에 섬")
	assert_lt(player.global_position.y, 0.3)
	assert_gt(Vector2(player.global_position.x - h.global_position.x, player.global_position.z - h.global_position.z).length(), 0.6, "말 옆에 섬")


func assert_between(v: float, lo: float, hi: float, msg := "") -> void:
	assert_gt(v, lo, msg)
	assert_lt(v, hi, msg)


func test_gallop_drains_stamina_turns_and_jumps() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0), 300.0)
	var h := _horse()
	await _mount(h)
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	await physics_frames(240)
	assert_gt(h.ride.v, 9.5, "전속력")
	assert_lt(h.ride.stamina, 90.0, "지구력을 씀")
	assert_eq(h.figure.current_action(), "run")
	h.ride.stamina = 0.5
	await physics_frames(180)
	assert_true(h.ride.tired, "지침")
	assert_lt(h.ride.v, 5.6, "지치면 속보로")
	var yaw := h.rotation.y
	var look := player.rotation.y
	player.sprint_input = false
	player.move_input = Vector2(1, 1)
	await physics_frames(30)
	assert_lt(angle_difference(yaw, h.rotation.y), -0.4, "오른쪽으로 돎")
	assert_near(angle_difference(look, player.rotation.y), angle_difference(yaw, h.rotation.y), 0.01, "시선도 함께 돎")
	h.ride.stamina = 50.0
	player.request_jump()
	var top := 0.0
	for i in 40:
		await get_tree().physics_frame
		top = maxf(top, h.global_position.y)
	assert_gt(top, 0.8, "뛰어오름")


func assert_near(a: float, b: float, eps: float, msg := "") -> void:
	assert_lt(absf(a - b), eps, "%s (%.3f, %.3f)" % [msg, a, b])


func test_wall_stops_horse_and_rider_fits_not_under_low_beam() -> void:
	await _arena([[Vector3(20, 4, 0.5), Vector3(0, 2, -12)], [Vector3(20, 0.4, 0.5), Vector3(0, 2.0, 14)]], Vector3(-1.3, 0.1, 0))
	var h := _horse()
	await _mount(h)
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	await physics_frames(240)
	assert_gt(h.global_position.z, -11.5, "벽을 뚫지 않음")
	assert_lt(h.ride.v, 2.0, "막히면 속도를 잃음")
	h.global_position = Vector3(0, 0.05, 6)
	h.rotation.y = PI
	await physics_frames(200)
	assert_lt(h.global_position.z, 14.0, "탄 사람 머리가 걸리는 들보 밑은 못 지남")


func test_horse_feeds_and_hunger_caps_stamina() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0))
	var h := _horse()
	h.ride.fed = 0.0
	h.ride.stamina = 10.0
	await physics_frames(600)
	assert_lt(h.ride.stamina, 45.0, "배고프면 다 차지 않음")
	h.global_position = Vector3(0, 0.1, 0)
	player.global_position = Vector3(-1.3, 0.1, 0)
	await physics_frames(2)
	player.inventory.add_item("potato", 1)
	assert_true(GameCommands.rides.request_feed(player, h, player.inventory.first_slot_of("potato")), "감자를 먹음")
	assert_eq(player.inventory.count_item("potato"), 0)
	assert_gt(h.ride.fed, 35.0)
	assert_gt(h.ride.stamina, 45.0)


func test_horse_death_throws_rider_and_rider_death_frees_horse() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0))
	var h := _horse()
	await _mount(h)
	h.take_damage(9999.0)
	assert_eq(player.seat.mount, null, "말이 쓰러지면 떨어짐")
	assert_lt(player.stats.health, 100.0, "떨어져 다침")
	var h2 := _horse(Vector3(10, 0.1, 0))
	await _mount(h2)
	player.apply_damage(9999.0)
	assert_eq(player.seat.mount, null, "죽으면 내려짐")
	assert_false(h2.is_ridden())


func test_gallop_knocks_down_zombie_and_wolves_bite_the_horse() -> void:
	await _arena([], Vector3(-1.3, 0.1, 10))
	get_tree().physics_frame.connect(_heal)
	var h := _horse(Vector3(0, 0.1, 25))
	await _mount(h)
	var z := spawner.spawn("walker", Vector3(0, 0.1, 5), 5)
	z.set_physics_process(false)
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	assert_gt(await _until(func() -> bool: return z.is_dead() or z.health < z.max_health, 6.0), -0.5, "치임")
	player.move_input = Vector2.ZERO
	var w := _animal("wolf", h.global_position + Vector3(4, 0, 4))
	w.mind.hunt(player)
	assert_eq(w.prey, h, "탄 사람 대신 말을 노림")
	assert_gt(await _until(func() -> bool: return h.health < h.max_health, 8.0), -0.5, "말을 묾")


func test_tilts_on_slopes() -> void:
	var ramp := TestHelpers.make_box_body(Vector3(12, 1, 30), Vector3(0, 0, -14))
	ramp.rotation.x = deg_to_rad(18)
	await _arena([], Vector3(20, 0.1, 20))
	arena.add_child(ramp)
	var h := _horse(Vector3(0, 5.5, -14))
	h._rest(100.0)
	h._eating = false
	await physics_frames(90)
	assert_gt(absf(h._pitch), 0.2, "비탈에 몸을 맞춤")
	assert_gt(h._pitch, 0.0, "오르막을 보면 앞이 들림")


# ---------------------------------------------------------------- 저장

func test_save_restores_animals_horse_and_rider() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0))
	var h := _horse(Vector3(0, 0.1, 0))
	h.ride.fed = 33.0
	var bear := _animal("bear", Vector3(20, 0.1, -20))
	bear.take_damage(9999.0)
	bear.cut(1.0)
	await _mount(h)
	var model := h.model_id
	var saved: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	var me: Dictionary = JSON.parse_string(JSON.stringify(player.save_state()))
	sys.stable.append(saved["animals"][0].duplicate())
	sys.reset_state()
	assert_eq(sys.active().size(), 0)
	assert_eq(sys.stable.size(), 0)
	assert_eq(player.seat.mount, null)
	player.load_state(me)
	sys.load_state(saved)
	await physics_frames(3)
	var horses := sys.active("horse")
	assert_eq(horses.size(), 1)
	assert_eq(horses[0].model_id, model)
	assert_true(horses[0].ride.saddled and horses[0].ride.owned)
	assert_near(horses[0].ride.fed, 33.0, 1.0)
	assert_eq(player.seat.mount, horses[0], "탄 채로 이어짐")
	var dead := sys._pool.filter(func(a: Animal) -> bool: return a.is_dead())
	assert_eq(dead.size(), 1, "시체도 남음")
	assert_eq(dead[0].cuts_left, int(AnimalDB.get_type("bear")["cuts"]) - 1)


func test_owned_horse_waits_where_it_was_left() -> void:
	await _arena([], Vector3(-1.3, 0.1, 0))
	var h := _horse()
	await _mount(h)
	h.ride.dismount()
	player.global_position = Vector3(400, 0.1, 0)
	player.set_physics_process(false)
	await physics_frames(40)
	assert_eq(sys.active("horse").size(), 0, "멀어지면 거둠")
	assert_eq(sys.owned_horses().size(), 1, "지도에는 남음")
	player.global_position = Vector3(5, 0.1, 0)
	await physics_frames(40)
	assert_eq(sys.active("horse").size(), 1, "돌아오면 그 자리에")
	assert_true(sys.active("horse")[0].ride.owned)


func test_wild_choice_follows_biome_and_first_day() -> void:
	await _arena()
	var seen := {}
	for i in 60:
		sys._wait.clear()
		seen[sys.pick_type("plains", player, Vector3(300, 0, 0))] = true
	assert_true(seen.has("horse") and seen.has("chicken"), "평원에 말과 닭")
	assert_false(seen.has("bear"), "평원에 곰 없음")
	seen.clear()
	for i in 60:
		sys._wait.clear()
		seen[sys.pick_type("forest", player, player.waking.spawn_position + Vector3(60, 0, 0))] = true
	assert_false(seen.has("bear") or seen.has("wolf"), "첫날 시작한 곳 둘레에는 맹수 없음")
	WorldTime.day = 4
	seen.clear()
	for i in 60:
		sys._wait.clear()
		seen[sys.pick_type("forest", player, player.waking.spawn_position + Vector3(60, 0, 0))] = true
	assert_true(seen.has("bear") and seen.has("wolf"), "숲에 곰과 늑대")


func test_waking_up_after_death_is_not_an_ambush() -> void:
	await _arena()
	var w := _animal("wolf", Vector3(4, 0.1, 0))
	w.mind.hunt(player)
	var near := spawner.spawn("walker", Vector3(6, 0.1, 0))
	var far := spawner.spawn("walker", Vector3(38, 0.1, 0))
	player.waking.spawn_position = Vector3(0, 0.2, 0)
	player.stats.take_damage(999.0)
	player.waking.respawn_after_death()
	assert_false(near.is_active(), "깨어난 자리 곁의 떠도는 좀비는 사라짐")
	assert_true(far.is_active(), "먼 좀비는 그대로")
	assert_eq(w.state, Animal.State.FLEE, "곁의 늑대는 물러남")
	assert_eq(await _until(func() -> bool: return w.state == Animal.State.HUNT and w.prey == player, 15.0), -1.0, "한동안 다시 덤비지 않음")
