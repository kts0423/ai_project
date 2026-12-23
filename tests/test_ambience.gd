## 장소별 환경음과 발소리(v0.77): Ambience, Footing.
extends TestCase

var amb: Ambience


func before_each() -> void:
	amb = Sfx.ambience
	Sfx.enabled = true
	WorldTime.reset(1)
	WorldTime.force_weather("clear")
	amb.hush_left = 0.0


func after_each() -> void:
	WorldTime.force_weather("clear")
	amb.hush_left = 0.0
	Sfx.update_ambient(true)


## 바깥의 한 곳. 바꿀 것만 준다.
func _spot(over := {}) -> Dictionary:
	var c := {"where": "outside", "biome": "plains", "ruin": 0.0, "mine": false, "dark": 0.0, "weather": "clear", "wind": 0.3, "shore": 0.0, "stream": 0.0, "sea": 0.0, "roof": false}
	c.merge(over, true)
	return c


func _loud(d: Dictionary) -> Array:
	return d.keys().filter(func(k: String) -> bool: return float(d[k]) > 0.03)


func test_every_place_has_its_own_sounds() -> void:
	var day := _spot({"biome": "forest"})
	assert_gt(Ambience.beds(day)["leaves"], 0.3, "숲에는 나뭇잎 소리")
	assert_gt(Ambience.beds(_spot({"biome": "forest", "wind": 1.0}))["leaves"], Ambience.beds(day)["leaves"], "바람이 세면 더 크게")
	assert_gt(Ambience.calls(day)["bird"], 0.9)
	assert_eq(Ambience.beds(day)["crickets"], 0.0, "낮에는 귀뚜라미가 없음")
	var night := _spot({"biome": "forest", "dark": 1.0})
	assert_gt(Ambience.beds(night)["crickets"], 0.8)
	assert_eq(Ambience.calls(night)["bird"], 0.0, "밤에는 새가 안 욺")
	assert_gt(Ambience.calls(night)["owl"], 0.9)
	var rain := _spot({"biome": "forest", "dark": 1.0, "weather": "rain"})
	assert_eq(Ambience.beds(rain)["crickets"], 0.0, "비 오면 풀벌레가 그침")
	assert_gt(Ambience.beds(_spot({"biome": "snow"}))["high_wind"], 0.5, "산꼭대기 바람")
	assert_eq(Ambience.beds(_spot({"biome": "snow", "dark": 1.0}))["crickets"], 0.0)
	assert_gt(Ambience.calls(_spot({"biome": "beach", "shore": 1.0}))["gull"], 0.9, "바닷가 갈매기")
	assert_gt(Ambience.calls(_spot({"stream": 1.0, "dark": 1.0}))["frog"], 0.9, "밤 강가 개구리")
	var sea := Ambience.beds(_spot({"biome": "beach", "sea": 1.0, "shore": 1.0}))
	assert_eq(_loud(sea), ["lap"], "먼바다에는 뱃전 물소리만")
	var ruin := _spot({"ruin": 1.0})
	assert_gt(Ambience.beds(ruin)["ruin_air"], 0.3)
	assert_gt(Ambience.calls(ruin)["metal_creak"], 0.3)
	assert_eq(Ambience.calls(day)["thunder"], 0.0)
	assert_eq(Ambience.calls(_spot({"weather": "storm"}))["thunder"], 1.0, "폭풍에는 천둥")


func test_underground_hears_only_itself() -> void:
	for c: Dictionary in [_spot({"where": "cave", "weather": "storm", "shore": 1.0, "stream": 1.0}), _spot({"where": "tunnel"}), _spot({"where": "lab"})]:
		var t := amb.targets(c)
		for id: String in Ambience.BEDS:
			if Ambience.BEDS[id] == Ambience.OUTSIDE:
				assert_eq(t[id], Ambience.OFF_DB, "%s에서 바깥 소리 %s 없음" % [c["where"], id])
		assert_eq(Ambience.calls(c).get("thunder", 0.0), 0.0)
		assert_true(Sfx.cfg["ambient"]["rooms"].has(c["where"]), "울림 있음")
	assert_gt(amb.targets(_spot({"where": "cave"}))["cave_air"], -30.0)
	assert_eq(amb.targets(_spot())["cave_air"], Ambience.OFF_DB)
	assert_eq(Ambience.calls(_spot({"where": "cave", "mine": true}))["timber"], 1.0, "갱도에서만 갱목이 삐걱임")
	assert_eq(Ambience.calls(_spot({"where": "cave"}))["timber"], 0.0)


func test_ambient_data_is_complete() -> void:
	var a: Dictionary = Sfx.cfg["ambient"]
	for id: String in Ambience.BEDS:
		assert_true(Sfx.has_sound(id), id)
		assert_eq((Sfx.stream_of(id) as AudioStreamWAV).loop_mode, AudioStreamWAV.LOOP_FORWARD, "이어지는 소리 " + id)
	for id: String in Ambience.beds(_spot()):
		assert_true(a["beds"].has(id), "음량 있음 " + id)
	var known := {}
	for c: Dictionary in [_spot(), _spot({"where": "cave"}), _spot({"where": "tunnel"}), _spot({"where": "lab"})]:
		known.merge(Ambience.calls(c))
	for id: String in known:
		assert_true(a["calls"].has(id), "사이와 음량 있음 " + id)
	for id: String in a["calls"]:
		assert_true(known.has(id), "안 쓰는 것 없음 " + id)
		assert_true(Sfx.has_sound(str(a["calls"][id].get("sound", id))), "소리 있음 " + id)
		assert_lt(float(a["calls"][id]["every"][0]), float(a["calls"][id]["every"][1]))


func _bus_db(b: String) -> float:
	return AudioServer.get_bus_volume_db(AudioServer.get_bus_index(b))


func test_roof_muffles_the_outside() -> void:
	amb._set_indoors(0.0, 0.0, true)
	assert_almost(_bus_db(Ambience.OUTSIDE), 0.0, 0.01)
	amb._set_indoors(1.0, 0.1, false)
	assert_almost(amb.indoors, 0.2, 0.01, "서서히")
	amb._set_indoors(1.0, 9.0, false)
	assert_almost(_bus_db(Ambience.OUTSIDE), float(Sfx.cfg["ambient"]["indoors"]["db"]), 0.01)
	assert_almost(amb._muffle.cutoff_hz, float(Sfx.cfg["ambient"]["indoors"]["cutoff_hz"]), 1.0)
	amb._set_indoors(0.0, 0.0, true)
	assert_almost(amb._muffle.cutoff_hz, Ambience.OPEN_HZ, 1.0)


func test_reverb_only_underground() -> void:
	var sfx := AudioServer.get_bus_index("SFX")
	var on := func() -> bool: return AudioServer.is_bus_effect_enabled(sfx, 0)
	amb._set_room("outside", 0.0, true)
	assert_false(on.call(), "땅 위에서는 계산도 안 함")
	amb._set_room("cave", 0.1, false)
	assert_true(on.call())
	assert_almost(amb.wet, 0.05, 0.001, "서서히")
	for i in 20:
		amb._set_room("cave", 0.1, false)
	assert_almost(amb.wet, float(Sfx.cfg["ambient"]["rooms"]["cave"]["wet"]), 0.001)
	amb._set_room("lab", 0.1, false)
	assert_eq(amb.room, "cave", "잦아들기 전에는 울림의 크기를 안 바꿈")
	for i in 30:
		amb._set_room("lab", 0.1, false)
	assert_eq(amb.room, "lab")
	assert_almost(amb.wet, float(Sfx.cfg["ambient"]["rooms"]["lab"]["wet"]), 0.001)
	for i in 20:
		amb._set_room("outside", 0.1, false)
	assert_false(on.call())
	assert_eq(amb.room, "")


func test_loud_noise_hushes_birds_and_crickets() -> void:
	var a := TestHelpers.make_nav_arena(self)
	await physics_frames(3)
	var p: Player = a["player"]
	EventBus.noise_emitted.emit(p.global_position, 9.0)
	assert_eq(amb.hush_left, 0.0, "곡괭이 소리로는 안 그침")
	EventBus.noise_emitted.emit(p.global_position + Vector3(900, 0, 0), 60.0)
	assert_eq(amb.hush_left, 0.0, "먼 총소리로는 안 그침")
	EventBus.noise_emitted.emit(p.global_position, float(ItemDB.get_gun("pistol")["noise"]))
	assert_gt(amb.hush_left, 10.0)
	var night := _spot({"dark": 1.0})
	assert_eq(amb.targets(night)["crickets"], Ambience.OFF_DB)
	amb.hush_left = 0.0
	assert_gt(amb.targets(night)["crickets"], -40.0)


func test_calls_come_at_the_written_pace() -> void:
	TestHelpers.make_nav_arena(self)
	await physics_frames(3)
	var before := int(Sfx.play_count.get("drip", 0))
	amb.settle(_spot({"where": "cave"}))
	for i in 600:  # 60초
		amb._tick_calls(0.1)
	var n := int(Sfx.play_count.get("drip", 0)) - before
	assert_true(n >= 60 / 8 - 1 and n <= 60 / 2, "물방울 60초에 %d번" % n)
	var v := amb.call_out("drip")
	assert_eq(str(v.bus), Ambience.INSIDE, "굴속 소리는 울리는 버스로")
	amb.settle(_spot())
	v = amb.call_out("bird")
	assert_eq(str(v.bus), Ambience.OUTSIDE)
	assert_lt(v.volume_db, -20.0)


func test_footsteps_follow_the_ground() -> void:
	var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], {}, TerrainGen.LATEST_WORLD, 1)
	var want := {"snow": "step_snow", "beach": "step_sand", "forest": "step_grass", "hills": "step_stone"}
	var right := {}
	var seen := {}
	for x in range(-2000, 2001, 100):
		for z in range(-2000, 2001, 100):
			var b := g.biome(x, z)
			if want.has(b) and g.island.inland(x, z) > 0.0:
				seen[b] = int(seen.get(b, 0)) + 1
				right[b] = int(right.get(b, 0)) + (1 if Footing.on_ground(g, x, z) == want[b] else 0)
	for b: String in want:
		assert_gt(float(right.get(b, 0)) / maxf(seen.get(b, 0), 1.0), 0.6, "%s 발소리 %d/%d" % [b, right.get(b, 0), seen.get(b, 0)])
	for id: String in ["step_grass", "step_sand", "step_snow", "step_stone", "step_wood", "step_metal"]:
		assert_true(Sfx.has_sound(id), id)
		assert_eq(str(Sfx.sound_cfg(id)["bus"]), "SFX")
	assert_eq(str(Sfx.play_ui("step_wood").bus), "SFX", "발소리는 효과음 음량을 따름")
	assert_eq(str(Sfx.play_ui("ui_click").bus), "UI")


func test_floor_piece_decides_the_step() -> void:
	var a := TestHelpers.make_nav_arena(self)
	var bs := BuildingSystem.new()
	a["root"].add_child(bs)
	var p: Player = a["player"]
	await physics_frames(5)
	assert_eq(Footing.sound(p), "step", "맨바닥")
	for e: Array in [["wood", "step_wood"], ["metal", "step_metal"]]:
		var piece := bs.place("foundation", Transform3D(Basis(), Vector3(0, 0, 0)), 0.5, e[0])
		await physics_frames(3)
		assert_eq(Footing.of(piece, null, Vector3.ZERO), e[1])
		bs.clear_all()
		await physics_frames(2)
