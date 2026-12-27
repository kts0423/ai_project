## v0.93: 한 월드에 두 사람. 이 화면의 사람(player)과 다른 화면의 사람(guest, Players.add_body)에게
## 좀비·짐승·과학자·알림·소리·땅이 각자에게 맞게 돌아가는지. 통신은 없다.
extends TestCase

const SLOT := "unit_test_players"

var arena: Node3D
var world: Node3D
var player: Player
var guest: Player
var spawner: ZombieSpawner
var notes: Array[String] = []  # 이 화면에 뜬 글
var told: Array[String] = []  # 손님에게 간 글
var heard: Array[String] = []
var screened: Array[StringName] = []


func before_each() -> void:
	SaveSystem.delete_save(SLOT)
	for list: Array in [notes, told, heard, screened]:
		list.clear()
	EventBus.notification.connect(_note)


func after_each() -> void:
	EventBus.notification.disconnect(_note)
	for n: Node in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	SaveSystem.delete_save(SLOT)


func _note(t: String) -> void:
	notes.append(t)


## 평평한 시험장. 이 화면의 사람은 가운데, 손님은 at에.
func _two(at: Vector3, lang := "", size := 90.0) -> void:
	var a := TestHelpers.make_nav_arena(self, [], size)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	_guest(arena, at, lang)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
		var map := player.get_world_3d().navigation_map
		if NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point_owner(map, Vector3(5, 0, 5)) == (a["region"] as NavigationRegion3D).get_rid():
			break


func _guest(where: Node3D, at: Vector3, lang := "") -> void:
	guest = Players.add_body(where, "Guest", at, lang)
	guest.told.connect(func(t: String) -> void: told.append(t))
	guest.heard.connect(func(s: String, _db: float) -> void: heard.append(s))
	guest.screened.connect(func(s: StringName, _args: Array) -> void: screened.append(s))


func _until(cond: Callable, sec: float) -> bool:
	for i in int(sec * 60.0):
		if cond.call():
			return true
		await get_tree().physics_frame
	return false


# ---------------------------------------------------------------- 사람 찾기

func test_alone_every_question_has_the_same_answer() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	assert_eq(Players.me(), player)
	assert_eq(Players.all(), [player] as Array[Player])
	assert_eq(Players.leaders(), [player] as Array[Player])
	assert_eq(Players.nearest(Vector3(500, 0, 0)), player)
	assert_eq(Players.spots().size(), 1)
	assert_almost(Players.distance(player.global_position + Vector3(3, 0, 4)), 5.0, 0.01)
	assert_true(player.is_local)
	player.stats.dead = true
	assert_eq(Players.nearest(Vector3.ZERO), player, "모두 쓰러졌으면 쓰러진 사람")
	assert_eq(Players.living().size(), 0)


func test_nobody_yet() -> void:
	assert_eq(Players.me(), null)
	assert_eq(Players.nearest(Vector3.ZERO), null)
	assert_eq(Players.spots().size(), 0)
	assert_eq(Players.distance(Vector3.ZERO), INF)
	assert_eq(SafeZone.is_hostile(null), false)


func test_second_body_leaves_my_screen_and_save_alone() -> void:
	await _two(Vector3(6, 0.3, 0))
	await process_frames(3)
	assert_eq(Players.me(), player)
	assert_eq(Players.all().size(), 2)
	assert_eq(Players.spots()[0], player.global_position, "내 자리가 처음")
	assert_eq(get_viewport().get_camera_3d(), player.get_node("Head/Camera3D"), "카메라는 내 것 그대로")
	assert_false(guest.is_in_group("persist"), "저장 이름이 겹치지 않게")
	assert_true(player.is_in_group("persist"))
	assert_false((guest.get_node("Head/Camera3D/ViewModel") as Node3D).visible, "남의 손은 만들지 않음")
	assert_eq(Players.nearest(Vector3(5, 0, 0)), guest)
	assert_eq(Players.nearest(Vector3(1, 0, 0)), player)
	guest.stats.dead = true
	assert_eq(Players.nearest(Vector3(5, 0, 0)), player, "쓰러진 사람은 뒤로")


func test_parties_split_only_when_far_apart() -> void:
	await _two(Vector3(20, 0.3, 0))
	assert_eq(Players.leaders(), [player] as Array[Player], "가까우면 한 무리")
	guest.global_position = Vector3(Players.PARTY_RANGE + 30.0, 0.3, 0)
	assert_eq(Players.leaders().size(), 2)
	player.stats.dead = true
	assert_eq(Players.leaders()[0], guest, "살아 있는 사람이 앞")


# ---------------------------------------------------------------- 알림·소리·창

func test_news_goes_only_to_the_person_it_is_about() -> void:
	await _two(Vector3(6, 0.3, 0))
	guest.apply_damage(5.0, true)
	assert_true(told.any(func(t: String) -> bool: return t.contains("피가 납니다")), "손님에게 감 %s" % [told])
	assert_true(&"player_damaged" in screened)
	assert_eq(notes.size(), 0, "내 화면에는 안 뜸 %s" % [notes])
	assert_eq(player.stats.health, 100.0)
	told.clear()
	player.apply_damage(5.0, true)
	assert_true(notes.any(func(t: String) -> bool: return t.contains("피가 납니다")))
	assert_eq(told.size(), 0, "손님에게는 안 감")


func test_each_person_reads_their_own_language() -> void:
	var was := TranslationServer.get_locale()
	TranslationServer.set_locale("ko")
	await _two(Vector3(6, 0.3, 0), "en")
	guest.apply_damage(5.0, true)
	assert_true(told.any(func(t: String) -> bool: return t.begins_with("You are bleeding")), "영어로 %s" % [told])
	told.clear()
	Players.tell_all(func(_p: Player) -> String: return L.t("날이 밝아 습격이 끝났습니다"))
	assert_eq(notes, ["날이 밝아 습격이 끝났습니다"] as Array[String])
	assert_eq(told.size(), 1)
	assert_false(told[0].contains("습격"), told[0])
	assert_eq(L.t("날이 밝아 습격이 끝났습니다"), "날이 밝아 습격이 끝났습니다", "끝나면 원래 언어로")
	# 거꾸로: 방장이 영어, 손님이 한국어
	TranslationServer.set_locale("en")
	guest.lang = "ko"
	told.clear()
	notes.clear()
	Players.tell_all(func(_p: Player) -> String: return L.t("날이 밝아 습격이 끝났습니다"))
	assert_eq(told, ["날이 밝아 습격이 끝났습니다"] as Array[String])
	assert_false(notes[0].contains("습격"), notes[0])
	TranslationServer.set_locale(was)


func test_key_names_are_left_for_the_readers_own_computer() -> void:
	var here := InputSetup.fill_keys("[{interact}]")
	assert_false(here.contains("{"), here)
	assert_eq(L.read_as("en", func() -> String: return InputSetup.fill_keys("[{interact}]")), "[{interact}]")
	assert_eq(InputSetup.fill_keys("[{interact}]"), here)


func test_near_news_reaches_only_people_nearby() -> void:
	await _two(Vector3(200, 0.3, 0))
	Players.tell_near(Vector3(190, 0, 0), func(_p: Player) -> String: return "여기")
	assert_eq(told, ["여기"] as Array[String])
	assert_eq(notes.size(), 0)
	Players.hear_all("ui_click")
	assert_true("ui_click" in heard)


func test_commands_answer_the_one_who_asked() -> void:
	await _two(Vector3(6, 0.3, 0))
	var pk := TestHelpers.make_pickup(arena, "two_a", "cloth", 3, Vector3(6, 0.5, -1.2))
	await physics_frames(3)
	assert_eq(GameCommands.gather.request_pickup(guest, pk), 3)
	assert_eq(guest.inventory.count_item("cloth"), 3)
	assert_eq(player.inventory.count_item("cloth"), 0)
	assert_true(&"inventory_changed" in screened, "손님 가방이 바뀐 소식은 손님에게")
	assert_eq(notes.size(), 0, "%s" % [notes])


func test_focus_text_is_for_the_one_looking() -> void:
	await _two(Vector3(6, 0.3, 0))
	var seen: Array[String] = []
	var mine := func(t: String) -> void: seen.append(t)
	EventBus.interaction_focus_changed.connect(mine)
	TestHelpers.make_pickup(arena, "two_b", "cloth", 1, Vector3(6, 0.3, -1.5))
	guest.head.look_at(Vector3(6, 0.3, -1.5))
	await _until(func() -> bool: return &"interaction_focus_changed" in screened, 1.0)
	assert_true(&"interaction_focus_changed" in screened, "손님이 바라본 것은 손님에게")
	assert_eq(seen.filter(func(t: String) -> bool: return not t.is_empty()).size(), 0, "내 화면에는 안 뜸")
	EventBus.interaction_focus_changed.disconnect(mine)


# ---------------------------------------------------------------- 적

func test_zombies_go_for_the_person_they_notice() -> void:
	await _two(Vector3(24, 0.3, 0))
	var a := spawner.spawn("walker", Vector3(0, 0, -8), 777)
	a.face(player.global_position)
	var b := spawner.spawn("walker", Vector3(24, 0, -8), 778)
	b.face(guest.global_position)
	await physics_frames(20)
	assert_eq(a._get_player(), player)
	assert_eq(b._get_player(), guest)
	assert_eq([a.state, b.state], [Zombie.State.CHASE, Zombie.State.CHASE])
	assert_true(await _until(func() -> bool: return player.stats.health < 100.0 and guest.stats.health < 100.0, 15.0), "둘 다 자기 좀비에게 맞음 %s %s" % [player.stats.health, guest.stats.health])


func test_zombie_moves_on_when_its_person_falls_and_does_not_dither() -> void:
	await _two(Vector3(3, 0.3, 0))
	var z := spawner.spawn("walker", Vector3(1.0, 0, -9), 777)
	z.face(Vector3(1.5, 0, 0))
	await physics_frames(20)
	assert_eq(z._get_player(), player, "가까운 쪽")
	z.process_mode = Node.PROCESS_MODE_DISABLED
	z.global_position = Vector3(1.8, 0, -9)
	z.mind_people()
	assert_eq(z._get_player(), player, "조금 더 가까워졌다고 바꾸지 않음")
	player.stats.dead = true
	z.mind_people()
	assert_eq(z._get_player(), guest, "쓰러지면 남은 사람에게")


func test_blast_hurts_everyone_inside() -> void:
	await _two(Vector3(2, 0.3, 0))
	await physics_frames(10)
	Blast.explode(arena, Vector3(1, 0.5, 0), {"radius": 5.0, "player_damage": 40.0})
	assert_lt(player.stats.health, 100.0)
	assert_lt(guest.stats.health, 100.0)
	guest.apply_damage(200.0)
	assert_true(guest.stats.dead)
	assert_false(player.stats.dead)
	assert_true(&"player_died" in screened, "쓰러진 화면은 손님에게만")


func test_animals_flee_and_hunt_the_right_person() -> void:
	await _two(Vector3(30, 0.3, 0))
	var sys := AnimalSystem.new()
	sys.enabled = false
	arena.add_child(sys)
	var hen := sys.spawn("chicken", Vector3(30, 0.1, -4), 0, 5)
	assert_true(await _until(func() -> bool: return hen.global_position.distance_to(guest.global_position) > 7.0, 8.0), "닭은 손님에게서 달아남")
	hen.deactivate()
	sys.spawn("wolf", Vector3(33, 0.1, -12), 7, 8).face(guest.global_position)
	var wolf := sys.spawn("wolf", Vector3(30, 0.1, -12), 7, 6)  # 한 마리면 낮에는 덤비지 않는다
	wolf.face(guest.global_position)
	await physics_frames(60)
	assert_eq(wolf._get_player(), guest)
	assert_true(await _until(func() -> bool: return guest.stats.health < 100.0, 20.0), "늑대가 손님을 묾")
	assert_eq(player.stats.health, 100.0)


func test_scientist_shoots_the_person_he_sees() -> void:
	await _two(Vector3(30, 0.3, 0))
	var sys := ScientistSystem.new()
	arena.add_child(sys)
	var s := sys.spawn("guard", {"key": "t#0", "pos": Vector3(30, 0.1, -15), "yaw": PI, "patrol": [], "fixed": false}, sys.squad_of("t"), 77)
	assert_true(await _until(func() -> bool: return guest.stats.health < 100.0, 25.0), "손님을 쏨")
	assert_eq(s._get_player(), guest)
	assert_eq(player.stats.health, 100.0)


func test_hostile_state_is_personal() -> void:
	await _two(Vector3(6, 0.3, 0))
	var zone := SafeZone.new()
	arena.add_child(zone)
	zone.offend(guest)
	assert_true(SafeZone.is_hostile(guest))
	assert_false(SafeZone.is_hostile(player))
	assert_eq(zone.hostile_left, 0.0, "내 화면 표시는 그대로")
	assert_eq([told.size(), notes.size()], [1, 0])
	guest.apply_damage(500.0)
	assert_false(SafeZone.is_hostile(guest), "쓰러지면 풀림")


func test_wandering_zombies_fill_each_party_separately() -> void:
	await _two(Vector3(20, 0.3, 0))
	spawner.max_alive = 3
	guest.global_position = Vector3(400, 0.3, 0)
	guest.set_physics_process(false)
	for i in 4:
		spawner.spawn("walker", Vector3(-10.0 - i, 0, -30), 10 + i)
	var parties := Players.leaders()
	assert_eq(parties.size(), 2)
	assert_eq(spawner._count_near(player, parties), 4)
	assert_eq(spawner._count_near(guest, parties), 0, "멀리 간 손님 둘레는 비어 있음")
	assert_lt(0, spawner.current_max(guest))


func test_fallen_guest_leaves_a_bag_and_wakes_alone() -> void:
	await _two(Vector3(6, 0.3, 0))
	var bags := DeathBags.new()
	bags.drop_on_death = true
	arena.add_child(bags)
	player.inventory.add_item("cloth", 2)
	guest.inventory.add_item("wood", 5)
	guest.apply_damage(500.0)
	await physics_frames(2)
	assert_eq(bags.bags().size(), 1)
	assert_eq(guest.inventory.count_item("wood"), 0)
	assert_eq(player.inventory.count_item("cloth"), 2, "내 가방은 그대로")
	guest.waking.respawn_after_death()
	assert_false(guest.stats.dead)
	assert_false(player.stats.dead)


func test_raiders_take_turns() -> void:
	await _two(Vector3(6, 0.3, 0))
	var raid := RaidDirector.new()
	arena.add_child(raid)
	var got := {}
	for i in 4:
		got[raid._next_person()] = true
	assert_eq(got.size(), 2, "두 사람에게 돌아가며")
	guest.stats.dead = true
	assert_eq([raid._next_person(), raid._next_person()], [player, player])


# ---------------------------------------------------------------- 실제 월드: 땅과 저장

func test_ground_follows_each_person_in_the_open_world() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	(world.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	var cm: ChunkManager = world.get_node("ChunkManager")
	await physics_frames(20)
	var far := Vector3(900, 0, 0)
	for i in 40:  # 물이 아닌 마른 땅
		far = Vector3(700 + i * 20, 0, -120)
		if cm.gen.water_depth(far.x, far.z) <= 0.0 and absf(cm.gen.height(far.x, far.z) - cm.gen.height(far.x + 3, far.z)) < 0.6:
			break
	far.y = cm.gen.height(far.x, far.z) + 0.3
	cm.load_around_now(far, 1)
	_guest(world, far)
	await physics_frames(90)
	var there := cm.gen.chunk_of(far)
	assert_true(cm.chunks.has(there), "손님 발밑 땅")
	assert_true(cm.chunks.has(cm.gen.chunk_of(player.global_position)), "내 발밑 땅")
	assert_almost(guest.global_position.y, cm.gen.height(guest.global_position.x, guest.global_position.z), 0.6, "손님이 땅에 서 있음")
	assert_true(guest.is_on_floor())
	assert_false(cm.chunks[there].visible, "내 화면에서 먼 땅은 그리지 않음")
	assert_true(cm.chunks[cm.gen.chunk_of(player.global_position)].visible)
	assert_false(cm.seen_chunks().has(there))
	# 손님이 걸어가면 땅도 따라간다
	var t0 := Time.get_ticks_msec()
	guest.set_physics_process(false)
	guest.global_position += Vector3(cm.gen.chunk_size * 2.0, 0, 0)
	var next := cm.gen.chunk_of(guest.global_position)
	while not cm.chunks.has(next) and Time.get_ticks_msec() - t0 < 20000:
		await get_tree().physics_frame
	assert_true(cm.chunks.has(next), "손님이 간 곳의 땅을 불러옴")
	# 저장에는 이 화면의 사람만(손님 것은 연결 단계에서)
	player.inventory.add_item("cloth", 4)
	guest.inventory.add_item("cloth", 9)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	player.inventory.clear()
	assert_eq(SaveSystem.load_game(SLOT), OK)
	assert_eq(player.inventory.count_item("cloth"), 4)
	# 손님이 나가면 그 땅은 내려간다
	guest.free()
	await physics_frames(10)
	var t1 := Time.get_ticks_msec()
	while cm.chunks.has(next) and Time.get_ticks_msec() - t1 < 10000:
		await get_tree().physics_frame
	assert_false(cm.chunks.has(next), "떠난 손님의 땅은 내림")
