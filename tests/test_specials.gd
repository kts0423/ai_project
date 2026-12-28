## v0.31 특수 좀비: 산성꾼(원거리)·철갑꾼(방어형)·폭군(보스)의 기술과 습격 배치.
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var director: RaidDirector
var bs: BuildingSystem
var notes: PackedStringArray = []


func before_each() -> void:
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("clear")
	var a := TestHelpers.make_nav_arena(self, [], 140.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	director = RaidDirector.new()
	director.enabled = false
	arena.add_child(director)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	notes.clear()
	EventBus.notification.connect(_on_note)
	var map := player.get_world_3d().navigation_map
	var probe := Vector3(45, 0, 0)
	await physics_frames(5)
	await _wait_until(func() -> bool:
		return NavigationServer3D.map_get_iteration_id(map) > 0 and NavigationServer3D.map_get_closest_point(map, probe).distance_to(probe) < 1.0, 5000)


func after_each() -> void:
	EventBus.notification.disconnect(_on_note)


func _on_note(t: String) -> void:
	notes.append(t)


func _wait_until(cond: Callable, ms: int) -> bool:
	var t0 := Time.get_ticks_msec()
	while not cond.call() and Time.get_ticks_msec() - t0 < ms:
		await get_tree().physics_frame
	return cond.call()


## 조건이 될 때까지 물리 프레임을 최대 n번 돌린다(게임 시간 기준).
func _frames_until(cond: Callable, n: int) -> bool:
	for i in n:
		if cond.call():
			return true
		await get_tree().physics_frame
	return cond.call()


func _spawn(type: String, pos: Vector3, look_at_player := true) -> Zombie:
	var z := spawner.spawn(type, pos, 71)
	if look_at_player:
		z.face(player.global_position)
	return z


## 판단을 멈추고 세워 둔다.
func _freeze(z: Zombie) -> void:
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 1e9
	z.think_left = 1e9


## 플레이어와 좀비 사이(z)에 나무 토대와 벽을 세운다.
func _wall_at(z: float) -> StructurePiece:
	var ground: Object = arena.get_child(0).get_child(0)
	var ev := bs.placer.evaluate("foundation", {"collider": ground, "position": Vector3(0, 0, z), "normal": Vector3.UP}, Vector3(0, 0.3, z + 6), 0.0)
	assert_true(ev["ok"], str(ev.get("reason", "")))
	var f := bs.place("foundation", ev["xform"], ev["depth"])
	var aim := {"collider": f, "position": f.global_position + Vector3(0, 0.1, 1.3), "normal": Vector3.UP}
	var ew := bs.placer.evaluate("wall", aim, f.global_position + Vector3(0, 1.6, 8), 0.0)
	assert_true(ew["ok"], str(ew.get("reason", "")))
	return bs.place("wall", ew["xform"], ew["depth"])


# --- 데이터·모양 ---

func test_data_valid_and_ordinary_zombies_have_no_skills() -> void:
	assert_true(ZombieDB.validate().is_empty(), ", ".join(ZombieDB.validate()))
	assert_true(ModelLibrary.validate().is_empty(), ", ".join(ModelLibrary.validate()))
	for t: String in ["spitter", "armored", "tyrant"]:
		var z := _spawn(t, Vector3(0, 0.05, -20))
		assert_true(z.figure.has_model(), "%s 모델" % t)
		assert_eq(z.figure.attachments.size() > 0, t == "spitter", "%s 장식" % t)
		assert_eq(z.figure.armor_mesh != null, t == "armored", "%s 방어판" % t)
		assert_false(str(z.cfg.get("hint", "")).is_empty(), "%s 대처법" % t)
		z.deactivate()
	for t: String in ["walker", "runner", "brute", "screamer", "bloater"]:
		var z := _spawn(t, Vector3(0, 0.05, -20))
		assert_false(z.skills.enabled, "%s는 기술 처리를 건너뜀" % t)
		assert_eq(z.figure.attachments.size(), 0)
		z.deactivate()


func test_pooled_zombie_returns_to_ordinary_body() -> void:
	var z := _spawn("tyrant", Vector3(0, 0.05, -20))
	assert_almost((z._shape.shape as CapsuleShape3D).height, 2.15, 0.001, "보스 몸 크기")
	assert_true(z.is_in_group(Zombie.BOSS_GROUP))
	assert_eq(z.collision_mask & 8, 0, "보스는 다른 좀비에 막히지 않음")
	z.deactivate()
	assert_false(z.is_in_group(Zombie.BOSS_GROUP))
	var w := _spawn("walker", Vector3(0, 0.05, -20))
	assert_true(w == z, "같은 개체 재사용")
	assert_almost((w._shape.shape as CapsuleShape3D).height, 1.8, 0.001)
	assert_almost(w._shape.position.y, 0.9, 0.001)
	assert_eq(w.collision_mask & 8, 8)
	assert_true(w._head_hitbox == null and w.figure.attachments.is_empty() and not w.skills.enabled)
	assert_eq(w.max_health, 60.0)


# --- 산성꾼 ---

func test_arc_lands_on_target() -> void:
	var from := Vector3(0, 1.5, 0)
	var target := Vector3(9, 0.4, -12)
	var v := ZombieProjectiles.arc_velocity(from, target, 15.0, 9.8)
	var t := 15.0 / 15.0
	assert_lt((from + v * t + Vector3.DOWN * 0.5 * 9.8 * t * t).distance_to(target), 0.001)


func test_spitter_keeps_distance_and_hits_standing_player() -> void:
	var z := _spawn("spitter", Vector3(0, 0.05, -11))
	var hp := player.stats.health
	var threw: bool = await _frames_until(func() -> bool: return spawner.projectiles.shot_count() > 0, 200)
	assert_true(threw, "침을 뱉음")
	assert_gt(z.global_position.distance_to(player.global_position), 10.0, "다가오지 않고 거리를 둠")
	await _frames_until(func() -> bool: return spawner.projectiles.shot_count() == 0, 120)
	var direct := hp - player.stats.health
	assert_gt(direct, 13.0, "바로 맞음(%.1f)" % direct)
	assert_eq(spawner.projectiles.pool_count(), 1, "발밑에 산성 웅덩이")
	var after := player.stats.health
	await physics_frames(70)
	assert_gt(after - player.stats.health, 4.0, "웅덩이에 서 있으면 계속 다침")
	player.global_position = Vector3(8, 0.1, 0)
	z.deactivate()
	await physics_frames(35)
	var out := player.stats.health
	await physics_frames(60)
	assert_true(player.stats.health >= out, "벗어나면 멈춤")
	await physics_frames(150)
	assert_eq(spawner.projectiles.pool_count(), 0, "마르면 사라짐")
	assert_false(spawner.projectiles.is_physics_processing(), "날아가는 것이 없으면 처리도 멈춤")


func test_spit_can_be_dodged_sideways() -> void:
	var z := _spawn("spitter", Vector3(0, 0.05, -13))
	await _frames_until(func() -> bool: return spawner.projectiles.shot_count() > 0, 200)
	var hp := player.stats.health
	player.global_position += Vector3(4, 0, 0)
	z.deactivate()
	await physics_frames(100)
	assert_true(player.stats.health >= hp, "던진 뒤 옆으로 피하면 안 맞음")


func test_hunting_spitter_melts_wall_from_afar() -> void:
	var wall := _wall_at(-5.0)
	await physics_frames(3)
	var z := _spawn("spitter", Vector3(0, 0.05, -15))
	assert_false(z.can_see(player), "벽에 가려짐")
	var before := wall.hp
	await physics_frames(100)
	assert_eq(spawner.projectiles.shot_count(), 0, "습격 좀비가 아니면 벽을 노리지 않음")
	z.hunting = true
	z.go_investigate(player.global_position)
	await _frames_until(func() -> bool: return wall.hp < before, 300)
	assert_lt(wall.hp, before, "벽이 녹음")
	assert_gt(z.global_position.distance_to(wall.global_position), 6.0, "멀리서")
	assert_eq(z.bash_hits, 0)
	assert_almost(player.stats.health, 100.0, 1.0, "벽 뒤 플레이어는 안 다침")


func test_spitter_stops_holding_when_player_dies() -> void:
	var z := _spawn("spitter", Vector3(0, 0.05, -11))
	await _frames_until(func() -> bool: return z.skills.holding, 60)
	assert_true(z.skills.holding)
	player.stats.take_damage(1000.0)
	await physics_frames(60)
	assert_false(z.skills.holding, "죽은 플레이어를 겨누며 서 있지 않음")


# --- 철갑꾼 ---

func test_armor_blocks_front_but_not_back_head_or_spikes() -> void:
	var z := _spawn("armored", Vector3(0, 0.05, -6))
	_freeze(z)
	assert_almost(z.take_damage(50.0, player), 10.0, 0.01, "앞: 80% 막음")
	assert_true(z.skills.last_blocked)
	assert_almost(z.skills.armor, 140.0, 0.01)
	assert_almost(z.take_damage(20.0, player, 20.0), 20.0, 0.01, "머리는 그대로")
	assert_false(z.skills.last_blocked)
	assert_almost(z.take_damage(20.0), 20.0, 0.01, "가시·폭발(때린 쪽 없음)은 그대로")
	z.face(z.global_position + Vector3(0, 0, -5))
	assert_almost(z.take_damage(20.0, player), 20.0, 0.01, "뒤에서는 그대로")
	assert_almost(z.health, 40.0, 0.01)


func test_armor_breaks_and_plates_disappear() -> void:
	var z := _spawn("armored", Vector3(0, 0.05, -6))
	_freeze(z)
	z.health = 10000.0
	assert_true(z.figure.armor_mesh.visible)
	var through := z.take_damage(300.0, player)
	assert_almost(through, 120.0, 0.01, "판이 남은 만큼만 막음(180)")
	assert_eq(z.skills.armor, 0.0)
	assert_false(z.figure.armor_mesh.visible, "부서진 판은 사라짐")
	assert_almost(z.take_damage(50.0, player), 50.0, 0.01, "그 뒤로는 그대로")
	z.deactivate()
	var again := _spawn("armored", Vector3(0, 0.05, -6))
	assert_true(again == z and again.figure.armor_mesh.visible and again.skills.armor == 180.0, "다시 쓰면 새 판")


func test_shooting_armored_body_and_head() -> void:
	player.inventory.add_item("rifle", 1)
	player.set_equipped("rifle")
	var z := _spawn("armored", Vector3(0, 0.05, -5))
	_freeze(z)
	z.health = 10000.0
	await physics_frames(40)
	var results := []
	for y: float in [0.8, z.head_bottom_y() + 0.12]:
		player.arms.set_mag("rifle", 5)
		player.attack_cooldown_left = 0.0
		var to := Vector3(z.global_position.x, y, z.global_position.z + 0.3) - player.get_eye_position()
		player.rotation.y = atan2(-to.x, -to.z)
		player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
		results.append(GameCommands.combat.request_shoot(player))
		await physics_frames(2)  # 총알이 닿을 때까지
	assert_eq(results[0]["hits"], 1)
	assert_almost(results[0]["damage"], 15.0, 0.5, "몸통: 75 중 20%")
	assert_eq(results[1]["headshots"], 1, str(results[1]))
	assert_almost(results[1]["damage"], 187.5, 0.5, "머리: 75 × 2.5")


# --- 폭군 ---

func test_boss_slam_hits_player_and_walls_after_windup() -> void:
	var z := _spawn("tyrant", Vector3(0, 0.05, -2.4))
	await _frames_until(func() -> bool: return z.skills.cast == "slam", 60)
	assert_eq(z.skills.cast, "slam", "가까우면 내려칠 준비")
	assert_almost(player.stats.health, 100.0, 0.5, "준비하는 동안은 안 다침")
	await _frames_until(func() -> bool: return player.stats.health < 95.0, 80)
	assert_lt(player.stats.health, 80.0, "내려쳐서 크게 다침")
	assert_gt(player.velocity.length(), 2.0, "밀려남")


func test_boss_slam_dodged_by_leaving_and_blocked_by_wall() -> void:
	var z := _spawn("tyrant", Vector3(0, 0.05, -2.4))
	await _frames_until(func() -> bool: return z.skills.cast == "slam", 60)
	player.global_position = Vector3(0, 0.1, 5)
	await _frames_until(func() -> bool: return z.skills.cast == "", 80)
	assert_almost(player.stats.health, 100.0, 0.5, "준비 동작을 보고 물러나면 피함")
	z.deactivate()
	var wall := _wall_at(-1.5)
	player.global_position = Vector3(0, 0.1, 1.6)
	await physics_frames(3)
	var hp := wall.hp
	var b := _spawn("tyrant", wall.global_position + Vector3(0, 0.05, -1.6))
	_freeze(b)
	b.skills.start_slam(wall.global_position)
	await physics_frames(60)
	assert_lt(wall.hp, hp - 100.0, "벽이 크게 부서짐(%.0f → %.0f)" % [hp, wall.hp])
	assert_almost(player.stats.health, 100.0, 0.5, "벽 뒤는 안 다침")


func test_boss_breaks_through_wall_to_reach_player() -> void:
	var wall := _wall_at(-5.0)
	await physics_frames(3)
	var z := _spawn("tyrant", wall.global_position + Vector3(0, 0.05, -4))
	z.hunting = true
	z.skills.ranged_left = 1e9  # 바위 없이
	z.go_investigate(player.global_position)
	z.last_known_pos = player.global_position
	var id := wall.piece_id
	z.bash_target = wall
	await _frames_until(func() -> bool: return not bs.pieces.has(id), 500)
	assert_false(bs.pieces.has(id), "벽을 부숨")


func test_boss_throws_rock_from_distance() -> void:
	var z := _spawn("tyrant", Vector3(0, 0.05, -20))
	z.skills.ranged_left = 0.0
	var threw: bool = await _frames_until(func() -> bool: return spawner.projectiles.shot_count() > 0, 120)
	assert_true(threw, "바위를 던짐")
	await _frames_until(func() -> bool: return spawner.projectiles.shot_count() == 0, 120)
	assert_lt(player.stats.health, 75.0, "맞으면 다침")
	assert_eq(spawner.projectiles.pool_count(), 0, "바위는 웅덩이를 남기지 않음")
	assert_gt(z.skills.ranged_left, 5.0, "다음 바위까지 쉼")


func test_boss_enrages_once_and_calls_help() -> void:
	var z := _spawn("tyrant", Vector3(0, 0.05, -30))
	z.hunting = true
	var slow := z.chase_speed()
	z.take_damage(700.0, player)
	assert_false(z.skills.enraged, "절반 위")
	z.take_damage(150.0, player)
	assert_true(z.skills.enraged)
	assert_almost(z.chase_speed(), slow * 1.35, 0.01, "빨라짐")
	var helpers := spawner.get_active().size() - 1
	assert_gt(helpers, 1, "무리를 부름")
	z.take_damage(10.0, player)
	assert_eq(spawner.get_active().size() - 1, helpers, "한 번만")


func test_boss_head_above_body_capsule_can_be_shot() -> void:
	player.inventory.add_item("rifle", 1)
	player.set_equipped("rifle")
	player.arms.set_mag("rifle", 5)
	var z := _spawn("tyrant", Vector3(0, 0.05, -8))
	_freeze(z)
	await physics_frames(5)
	var to := z.global_position + Vector3(0, 2.4, 0) - player.get_eye_position()  # 몸 캡슐(2.15m) 위
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
	var r := GameCommands.combat.request_shoot(player)
	await physics_frames(3)  # 총알이 닿을 때까지
	assert_eq(r["hits"], 1, "머리 판정에 맞음")
	assert_eq(r["headshots"], 1)
	assert_almost(z.health, 1600.0 - 187.5, 0.5)
	z.take_damage(1e5, player)
	await physics_frames(2)
	player.attack_cooldown_left = 0.0
	r = GameCommands.combat.request_shoot(player)
	await physics_frames(3)
	assert_eq(r["hits"], 0, "죽은 뒤에는 안 맞음")


# --- 습격 배치 ---

func test_new_types_arrive_in_their_raid() -> void:
	var mix: Dictionary = director.raid_cfg()["mix"]
	var seen := {}
	for k in [1, 2, 3]:
		seen[k] = {}
		for i in 600:
			seen[k][director._pick(mix, true, k)] = true
	assert_false(seen[1].has("spitter") or seen[1].has("armored"), "첫 습격에는 없음")
	assert_true(seen[2].has("spitter") and not seen[2].has("armored"), "두 번째부터 산성꾼")
	assert_true(seen[3].has("spitter") and seen[3].has("armored"), "세 번째부터 철갑꾼")
	for k in seen:
		assert_false(seen[k].has("tyrant"), "보스는 섞이지 않고 따로 나옴")
	director._announce_new_types(1)
	assert_eq(notes.size(), 0)
	director._announce_new_types(2)
	assert_eq(notes.size(), 2, "처음 나오는 회차에 알려 줌(산성꾼·야행꾼): %s" % ", ".join(notes))


func test_boss_in_last_wave_from_third_raid() -> void:
	WorldTime.day = 10
	director.start_raid()
	assert_true(director.boss_waves.is_empty(), "두 번째 습격까지는 보스 없음")
	director.end_raid("dawn")
	WorldTime.day = 15
	director.start_raid()
	assert_eq(director.boss_waves, [director.waves_total] as Array[int], "세 번째 습격의 마지막 웨이브")
	for w in director.waves_total:
		assert_eq(get_tree().get_nodes_in_group(Zombie.BOSS_GROUP).size(), 0, "마지막 웨이브 전")
		director.spawn_wave()
	var bosses := get_tree().get_nodes_in_group(Zombie.BOSS_GROUP)
	assert_eq(bosses.size(), 1, "한 마리")
	assert_true((bosses[0] as Zombie).hunting, "습격 좀비")
	assert_almost((bosses[0] as Zombie).max_health, 1600.0, 0.1)
	assert_eq(director.boss_pending, 0)
	assert_almost(director.boss_health_multiplier(5), 1.5, 0.001, "회차마다 25%")
	assert_almost(director.boss_health_multiplier(50), 2.5, 0.001, "상한")


func test_boss_comes_even_when_field_is_full() -> void:
	director.cfg = director.cfg.duplicate(true)
	director.cfg["raid"]["max_alive"] = 1
	WorldTime.day = 15
	director.start_raid()
	director.waves_total = 1
	director.boss_waves.assign([1])
	_spawn("walker", Vector3(0, 0.05, -40)).hunting = true
	director.spawn_wave()
	assert_eq(get_tree().get_nodes_in_group(Zombie.BOSS_GROUP).size(), 1)


func test_final_raid_has_bosses_and_survives_save() -> void:
	var eg := DataFiles.load_dict(Endgame.PATH)
	assert_true(Endgame.validate(eg).is_empty(), ", ".join(Endgame.validate(eg)))
	WorldTime.day = 2
	assert_false((eg["final_raid"]["boss_waves"] as Array).is_empty(), "마지막 습격에는 보스가 있음")
	var with_boss := [3, 6]  # 나오는 웨이브 번호는 데이터에서 바뀔 수 있어 여기서 정한다
	director.start_final_raid(6, 4, with_boss)
	assert_eq(director.boss_waves, [3, 6] as Array[int])
	var types := {}
	for w in 3:
		director._plan_size = 30
		director.spawn_wave()
	for z in spawner.get_active():
		types[z.type_id] = true
	assert_true(types.has("tyrant") and types.has("spitter") and types.has("armored"), "이른 날이어도 모든 종류: %s" % str(types.keys()))
	var saved: Dictionary = JSON.parse_string(JSON.stringify(director.save_state()))
	director.end_raid("rescued")
	director.load_state(saved)
	assert_eq(director.boss_waves, [3, 6] as Array[int], "저장 뒤에도 남은 보스 웨이브 유지")
	assert_true(director.final_raid)
	# 습격 중에 구조를 요청하면 남은 웨이브 뒤에 더해진다
	director.end_raid("rescued")
	WorldTime.day = 15
	director.start_raid()
	var normal := director.waves_total
	director.start_final_raid(6, 10, with_boss)
	assert_eq(director.boss_waves, [normal, normal + 3, normal + 6] as Array[int])


func test_special_state_saved_and_loaded() -> void:
	var boss := _spawn("tyrant", Vector3(0, 0.05, -30))
	boss.scale_health(1.5)
	boss.take_damage(1300.0, player)
	assert_true(boss.skills.enraged)
	var arm := _spawn("armored", Vector3(5, 0.05, -30))
	_freeze(arm)
	arm.take_damage(300.0, player)  # 판이 부서지고 쓰러짐
	var arm2 := _spawn("armored", Vector3(-5, 0.05, -30))
	_freeze(arm2)
	arm2.take_damage(50.0, player)
	var d: Dictionary = JSON.parse_string(JSON.stringify(spawner.save_state()))
	spawner.load_state(d)
	var found := {}
	for z in spawner.get_active():
		if z.type_id != "walker":
			found[z.type_id] = z
	assert_almost(found["tyrant"].health, 1100.0, 0.1)
	assert_almost(found["tyrant"].max_health, 2400.0, 0.1, "늘어난 최대 체력 유지")
	assert_true(found["tyrant"].skills.enraged, "격분 유지")
	assert_almost(found["armored"].skills.armor, 140.0, 0.1, "남은 판 유지")


func test_hud_shows_boss_bar_only_when_near() -> void:
	var hud: CanvasLayer = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	await process_frames(2)
	assert_false(hud._boss_box.visible)
	var z := _spawn("tyrant", Vector3(0, 0.05, -30))
	z.take_damage(400.0, player)
	_freeze(z)
	await process_frames(2)
	assert_true(hud._boss_box.visible)
	assert_almost(hud._boss_bar.value, 0.75, 0.01)
	z.global_position = Vector3(0, 0.05, -65)
	await process_frames(2)
	assert_false(hud._boss_box.visible, "멀면 숨김")
	z.global_position = Vector3(0, 0.05, -30)
	z.take_damage(1e5, player)
	await process_frames(2)
	assert_false(hud._boss_box.visible, "쓰러지면 숨김")
