## Phase 7: 효과음·환경음(Sfx autoload, data/sfx.json, assets/sfx).
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var ground: StaticBody3D


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	ground = a["region"].get_child(0)
	Sfx.enabled = true
	await physics_frames(10)


func after_each() -> void:
	Sfx.set_volume("SFX", 1.0)
	WorldTime.force_weather("clear")


func _count(id: String) -> int:
	return int(Sfx.play_count.get(id, 0))


func test_sound_data_valid() -> void:
	assert_true(Sfx.validate().is_empty(), ", ".join(Sfx.validate()))
	var used := {}
	for id: String in Sfx.cfg["sounds"]:
		assert_true(Sfx.has_sound(id), "소리 있음: " + id)
		for f: Variant in Sfx.cfg["sounds"][id]["files"]:
			used[str(f)] = true
		if bool(Sfx.sound_cfg(id).get("loop", false)):
			var s: AudioStreamWAV = Sfx._pick(id)
			assert_eq(s.loop_mode, AudioStreamWAV.LOOP_FORWARD, "반복 소리: " + id)
	for f in DirAccess.get_files_at("res://assets/sfx/"):
		if f.ends_with(".wav"):
			assert_true(used.has(f.get_basename()), "쓰이지 않는 파일 없음: " + f)


func test_sfx_files_recorded_in_asset_ledger() -> void:
	var f := FileAccess.open("res://docs/licenses/asset_ledger.csv", FileAccess.READ)
	assert_true(f != null, "에셋 장부 있음")
	if f == null:
		return
	assert_true(f.get_as_text().contains("assets/sfx/"), "합성 효과음이 장부에 기록됨")


func test_play_respects_distance_and_pool() -> void:
	var skipped0 := int(Sfx.skipped_count.get("hit_wood", 0))
	var p := Sfx.play("hit_wood", player.global_position + Vector3(0, 1, -5))
	assert_true(p != null, "가까운 소리는 재생")
	if p != null:
		assert_true(p.playing)
		assert_lt(p.global_position.distance_to(player.global_position + Vector3(0, 1, -5)), 0.01)
	assert_true(Sfx.play("hit_wood", player.global_position + Vector3(0, 0, -500)) == null, "들리지 않을 만큼 먼 소리는 건너뜀")
	assert_eq(int(Sfx.skipped_count.get("hit_wood", 0)), skipped0 + 1)
	var players := {}
	for i in 60:
		var q := Sfx.play("hit_stone", player.global_position + Vector3(i % 5, 0, -3))
		if q != null:
			players[q.get_instance_id()] = true
	assert_true(players.size() <= int(Sfx.cfg["pool_size"]), "재사용 풀 크기 안에서 재생 (%d개)" % players.size())


func test_footsteps_follow_distance() -> void:
	var steps0 := _count("step")
	var start := player.global_position
	player.move_input = Vector2(0, 1)
	await physics_frames(150)
	player.move_input = Vector2.ZERO
	var walked := Vector2(player.global_position.x - start.x, player.global_position.z - start.z).length()
	var expected := walked / PlayerSight.STRIDE_WALK
	assert_gt(walked, 4.0, "걸어감 %.1fm" % walked)
	assert_almost(float(player.sight.footsteps), expected, 1.01, "보폭마다 발소리(%.1fm)" % walked)
	assert_eq(_count("step") - steps0, player.sight.footsteps, "발소리 재생 수")
	var before := player.sight.footsteps
	await physics_frames(30)
	assert_eq(player.sight.footsteps, before, "멈추면 발소리 없음")


func test_landing_sound() -> void:
	player.global_position = Vector3(0, 3.0, 0)
	player.velocity = Vector3.ZERO
	await physics_frames(5)
	var before := player.sight.footsteps
	var t0 := Time.get_ticks_msec()
	while not player.is_on_floor() and Time.get_ticks_msec() - t0 < 3000:
		await get_tree().physics_frame
	await physics_frames(2)
	assert_eq(player.sight.footsteps, before + 1, "높이서 떨어지면 착지 소리 1번")


func test_combat_and_zombie_sounds() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -1.2), 99)
	z.face(z.global_position + Vector3(0, 0, -1))
	await physics_frames(3)
	var swing0 := _count("swing")
	var flesh0 := _count("hit_flesh")
	var death0 := _count("zombie_death")
	var r := player.try_attack()
	assert_true(r["hit"])
	assert_eq(_count("swing"), swing0 + 1, "휘두르는 소리")
	assert_eq(_count("hit_flesh"), flesh0 + 1, "맞는 소리")
	z.take_damage(9999.0)
	assert_eq(_count("zombie_death"), death0 + 1, "쓰러지는 소리")
	var b := spawner.spawn("bloater", Vector3(0, 0, -15), 98)
	var fuse0 := _count("fuse")
	var boom0 := _count("explosion")
	b._light_fuse()
	assert_eq(_count("fuse"), fuse0 + 1, "심지 소리")
	b.explode()
	assert_eq(_count("explosion"), boom0 + 1, "폭발 소리")


func test_zombie_groans_periodically() -> void:
	var groan0 := _count("groan")
	var z := spawner.spawn("walker", Vector3(0, 0, -10), 97)
	z.set_physics_process(true)
	z.groan_left = 0.05
	await physics_frames(10)
	assert_eq(_count("groan"), groan0 + 1, "신음 소리")
	assert_true(z.groan_left >= Zombie.GROAN_MIN_SEC - 0.2, "다음 신음까지 기다림")
	await physics_frames(60)
	assert_eq(_count("groan"), groan0 + 1, "곧바로 또 내지 않음")


func test_raid_horn_and_player_sounds() -> void:
	var horn0 := _count("raid_horn")
	EventBus.raid_state_changed.emit("warning")
	EventBus.raid_state_changed.emit("wave")
	EventBus.raid_state_changed.emit("started")
	assert_eq(_count("raid_horn"), horn0 + 2, "예고·시작에만 나팔")
	var hurt0 := _count("player_hurt")
	player.apply_damage(5.0)
	player.apply_damage(5.0)
	assert_eq(_count("player_hurt"), hurt0 + 1, "연달아 맞아도 한 번(0.3초 간격)")


func test_build_and_craft_sounds() -> void:
	var bs := BuildingSystem.new()
	arena.add_child(bs)
	await physics_frames(3)
	player.inventory.add_item("wood", 60)
	var place0 := _count("build_place")
	var aim := {"collider": ground, "position": Vector3(0, 0, -4), "normal": Vector3.UP}
	var res := GameCommands.build.request_place(player, "foundation", aim)
	assert_true(res["ok"], str(res.get("reason", "")))
	assert_eq(_count("build_place"), place0 + 1, "놓는 소리")
	if not res["ok"]:
		return
	var break0 := _count("break")
	assert_true(GameCommands.build.request_demolish(player, res["piece"]))
	assert_eq(_count("break"), break0 + 1, "부서지는 소리")
	var craft0 := _count("craft_done")
	var rid := ""
	for r: String in CraftingDB.get_recipe_ids():
		if CraftingDB.has_inputs(player.inventory, r):
			rid = r
			break
	assert_false(rid.is_empty(), "나무로 만들 수 있는 제작법")
	assert_true(GameCommands.craft.request_craft(player, rid))
	assert_eq(_count("craft_done"), craft0 + 1, "제작 완료 소리")


func test_ambient_follows_weather_and_night() -> void:
	WorldTime.force_weather("clear")
	WorldTime.set_hour(12.0)
	Sfx.update_ambient(true)
	var st := Sfx.ambient_state()
	assert_false(st["rain_playing"], "맑으면 빗소리 없음")
	assert_true(st["wind_playing"], "바람 소리")
	var day_wind: float = st["wind_db"]
	WorldTime.set_hour(23.0)
	Sfx.update_ambient(true)
	assert_gt(Sfx.ambient_state()["wind_db"], day_wind, "밤에는 바람이 더 큼")
	WorldTime.force_weather("rain")
	Sfx.update_ambient(true)
	st = Sfx.ambient_state()
	assert_true(st["rain_playing"], "비 오면 빗소리")
	WorldTime.force_weather("storm")
	Sfx.update_ambient(true)
	assert_gt(Sfx.ambient_state()["rain_db"], float(st["rain_db"]), "폭풍은 더 큼")
	WorldTime.force_weather("clear")
	Sfx.update_ambient(true)
	assert_false(Sfx.ambient_state()["rain_playing"], "그치면 멈춤")


## 재생 중인 플레이어의 음량을 직접 바꾸면 엔진이 꺼질 수 있어, 서서히 바뀌는 소리는 저마다의 버스로 조절한다.
func test_fading_sounds_use_their_own_bus() -> void:
	var seen := {}
	for p: AudioStreamPlayer in Sfx.ambience.players.values() + Music._players:
		var i := AudioServer.get_bus_index(p.bus)
		assert_false(seen.has(p.bus), "버스를 함께 쓰지 않음 %s" % p.bus)
		seen[p.bus] = true
		var id: Variant = Sfx.ambience.players.find_key(p)
		var up: String = Ambience.BEDS[id] if id != null else "Music"
		assert_eq(str(AudioServer.get_bus_send(i)), up, "설정 음량이 그대로 먹힘")
		assert_gt(i, AudioServer.get_bus_index(up), "보내는 버스보다 뒤")
	for up: String in [Ambience.OUTSIDE, Ambience.INSIDE]:
		assert_eq(str(AudioServer.get_bus_send(AudioServer.get_bus_index(up))), "Ambient", "환경음 음량 설정을 따름")
	WorldTime.set_hour(12.0)
	for w: String in ["clear", "storm"]:
		WorldTime.force_weather(w)
		Sfx.update_ambient(true)
		assert_eq(Sfx.ambience.players["wind"].volume_db, 0.0, "플레이어 음량은 그대로")
		assert_almost(Sfx.level(Sfx.ambience.players["wind"]), float(Sfx.cfg["ambient"]["wind_db"][w]), 0.01, "버스 음량이 바뀜")
	WorldTime.force_weather("clear")
	Sfx.update_ambient(true)


func test_volume_settings() -> void:
	Sfx.set_volume("SFX", 0.5)
	assert_almost(Sfx.get_volume("SFX"), 0.5, 0.01)
	Sfx.set_volume("SFX", 0.0)
	assert_almost(Sfx.get_volume("SFX"), 0.0, 0.001, "0이면 음소거")
	assert_true(AudioServer.is_bus_mute(AudioServer.get_bus_index("SFX")))
	Sfx.set_volume("SFX", 1.0)
	assert_false(AudioServer.is_bus_mute(AudioServer.get_bus_index("SFX")))
	assert_almost(Sfx.get_volume("SFX"), 1.0, 0.01)


func test_shutdown_stops_every_sound() -> void:
	WorldTime.force_weather("rain")
	Sfx.update_ambient(true)
	var p := Sfx.play("hit_wood", player.global_position + Vector3(0, 1, -3))
	Sfx.play_ui("ui_click")
	assert_true(p != null and p.playing, "효과음 재생 중")
	assert_true(Sfx.ambient_state()["rain_playing"], "비 소리 재생 중")
	Sfx.shutdown()
	var still := 0
	for c in Sfx.get_children():
		if (c is AudioStreamPlayer or c is AudioStreamPlayer3D) and c.playing:
			still += 1
	assert_eq(still, 0, "종료 준비 후 재생 중인 소리 없음")
	assert_false(Sfx.is_processing(), "환경음 갱신 멈춤")
	Sfx.set_process(true)
