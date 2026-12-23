## v0.19: 배경 음악(Music autoload, data/music.json, assets/music). 상태 시험은 따로 만든 Music 인스턴스를 직접 step으로 돌린다.
extends TestCase

const MusicScript := preload("res://game/audio/music.gd")

var m: MusicDirector
var raid: Node


func before_each() -> void:
	m = MusicScript.new()
	add_child(m)
	m.set_process(false)
	var gs := GDScript.new()
	gs.source_code = "extends Node\nvar active := false\n"
	gs.reload()
	raid = Node.new()
	raid.set_script(gs)
	raid.add_to_group("raid_director")
	add_child(raid)
	WorldTime.set_hour(12.0)


func after_each() -> void:
	if is_instance_valid(m):
		m.shutdown()
		m.free()
	if is_instance_valid(raid):
		raid.free()
	Settings.set_value("music_volume", 0.7)
	WorldTime.set_hour(12.0)


## dt초씩 seconds초 돌린다. 매 걸음마다 check(m)가 있으면 부른다.
func _run(seconds: float, dt := 0.1, check: Callable = Callable()) -> void:
	var t := 0.0
	while t < seconds - 1e-6:
		m.step(dt)
		if check.is_valid():
			check.call()
		t += dt


func _run_until(cond: Callable, limit: float, dt := 0.5) -> float:
	var t := 0.0
	while t < limit and not cond.call():
		m.step(dt)
		t += dt
	return t


func _range(key: String) -> Vector2:
	var r: Array = m.cfg[key]
	return Vector2(float(r[0]), float(r[1]))


func test_music_data_valid() -> void:
	assert_true(m.validate().is_empty(), ", ".join(m.validate()))
	assert_true(Music.validate().is_empty(), "autoload: " + ", ".join(Music.validate()))
	var tracks: Dictionary = m.cfg["tracks"]
	assert_eq(tracks.size(), 5)
	var bus := AudioServer.get_bus_index("Music")
	assert_gt(bus, 0, "음악 버스")
	assert_eq(AudioServer.get_bus_send(bus), &"Master")
	var used := {}
	for id: String in tracks:
		var s: AudioStream = m._streams.get(id)
		assert_true(s is AudioStreamOggVorbis, "OGG 곡: " + id)
		if not (s is AudioStreamOggVorbis):
			continue
		used[str(tracks[id]["file"])] = true
		assert_eq((s as AudioStreamOggVorbis).loop, bool(tracks[id]["loop"]), "반복 설정: " + id)
		var length := s.get_length()
		if bool(tracks[id]["loop"]):
			assert_eq(m.track_length(id), INF)
		else:
			assert_almost(m.track_length(id), length, 0.001)
		assert_gt(length, 30.0, "길이 " + id)
		assert_lt(length, 100.0, "길이 " + id)
	assert_almost((m._streams["menu_theme"] as AudioStream).get_length(), 16 * 4 * 60.0 / 66.0, 0.05, "메뉴 곡 16마디(66BPM)")
	assert_almost((m._streams["raid_pulse"] as AudioStream).get_length(), 16 * 4 * 60.0 / 112.0, 0.05, "습격 곡 16마디(112BPM)")
	for mood in ["menu", "day", "night", "raid"]:
		assert_gt((m.cfg["moods"][mood] as Array).size(), 0, "상황 곡: " + mood)
		for id: Variant in m.cfg["moods"][mood]:
			# 메뉴·습격은 그 상황이 끝날 때까지 이어져야 해서 반복 곡, 낮·밤은 한 번 틀고 쉬는 곡
			assert_eq(bool(tracks[str(id)]["loop"]), mood in ["menu", "raid"], "%s 곡 반복 여부: %s" % [mood, id])
	for f in DirAccess.get_files_at("res://assets/music/"):
		if f.ends_with(".ogg"):
			assert_true(used.has(f.get_basename()), "쓰이지 않는 파일 없음: " + f)
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/music/") and ledger.contains("tools/gen_music.py"), "직접 만든 음악이 에셋 장부에 기록됨")


func test_menu_plays_menu_theme_and_fades_in() -> void:
	m.enter_menu()
	m.step(0.05)
	assert_eq(m.current, "menu_theme")
	var k: int = m._active
	var p: AudioStreamPlayer = m._players[k]
	assert_true(p.playing, "메뉴 곡 재생")
	assert_eq(str(AudioServer.get_bus_send(AudioServer.get_bus_index(p.bus))), "Music")
	assert_lt(m._gain[k], 0.1, "처음엔 작게")
	_run(float(m.cfg["fade_in"]) + 0.5)
	assert_almost(m._gain[k], 1.0, 0.001, "서서히 커짐")
	assert_almost(Sfx.level(p), float(m.cfg["tracks"]["menu_theme"]["volume_db"]), 0.01)
	_run(120.0, 1.0)
	assert_eq(m.current, "menu_theme", "메뉴 곡은 계속 반복")
	assert_eq(int(m.start_count.get("menu_theme", 0)), 1, "다시 시작하지 않음(반복 재생)")


func test_world_waits_then_plays_day_track_and_rests_between() -> void:
	m.enter_menu()
	_run(4.0)
	m.enter_world()
	var first: Vector2 = _range("first_delay")
	assert_true(m.wait_left >= first.x and m.wait_left <= first.y, "첫 곡까지 %.1f초" % m.wait_left)
	assert_eq(m.current, "", "메뉴 곡을 줄이기 시작")
	var wait0: float = m.wait_left
	_run(wait0 - 1.0, 0.5)
	assert_eq(m.current, "", "기다리는 동안은 조용함")
	for k in MusicDirector.PLAYERS:
		assert_false((m._players[k] as AudioStreamPlayer).playing, "메뉴 곡 멈춤 %d" % k)
	_run(1.5, 0.5)
	var day: Array = m.cfg["moods"]["day"]
	assert_true(day.has(m.current), "낮 곡: " + m.current)
	assert_eq(m.current_mood, "day")
	var first_track: String = m.current
	_run(m.track_length(first_track) + 0.5, 0.5)
	assert_eq(m.current, "", "낮 곡은 한 번 끝나면 멈춤")
	var gap: Vector2 = _range("gap")
	assert_true(m.wait_left >= gap.x - 0.5 and m.wait_left <= gap.y, "쉬는 시간 %.1f초" % m.wait_left)
	for k in MusicDirector.PLAYERS:
		assert_false((m._players[k] as AudioStreamPlayer).playing, "곡 끝나면 재생기 멈춤 %d" % k)
	_run_until(func() -> bool: return m.current != "", gap.y + 2.0)
	assert_true(day.has(m.current), "다음 낮 곡")
	assert_true(m.current != first_track, "낮 곡이 둘이면 같은 곡을 연달아 틀지 않음")


func test_night_plays_night_track() -> void:
	WorldTime.set_hour(22.0)
	m.enter_world()
	_run_until(func() -> bool: return m.current != "", _range("first_delay").y + 1.0)
	assert_eq(m.current, "night_dark")
	assert_eq(m.current_mood, "night")


func test_day_to_night_switch_fades_out_then_night_track() -> void:
	m.enter_world()
	_run_until(func() -> bool: return m.current != "", _range("first_delay").y + 1.0)
	assert_eq(m.current_mood, "day")
	var k: int = m._active
	_run(5.0)
	WorldTime.set_hour(22.0)
	m.step(0.1)
	assert_eq(m.current, "", "밤이 되면 낮 곡을 줄임")
	assert_true((m._players[k] as AudioStreamPlayer).playing, "바로 끊지 않음")
	var sw: Vector2 = _range("switch_gap")
	assert_true(m.wait_left >= sw.x and m.wait_left <= sw.y, "전환 쉬는 시간 %.1f" % m.wait_left)
	_run(float(m.cfg["fade_out"]) + 0.2)
	assert_false((m._players[k] as AudioStreamPlayer).playing, "다 줄어들면 멈춤")
	_run_until(func() -> bool: return m.current != "", sw.y + 1.0)
	assert_eq(m.current, "night_dark")


func test_raid_music_during_raid_then_back_to_ambient() -> void:
	WorldTime.set_hour(21.0)
	m.enter_world()
	m.step(1.0)
	assert_eq(m.current, "", "아직 첫 곡 전")
	raid.set("active", true)
	m.step(0.05)
	assert_eq(m.current, "raid_pulse", "습격이 시작되면 기다리지 않고 습격 곡")
	assert_eq(m.current_mood, "raid")
	_run(float(m.cfg["raid_fade_in"]) + 0.2)
	assert_almost(m._gain[m._active], 1.0, 0.001)
	_run(300.0, 1.0)
	assert_eq(m.current, "raid_pulse", "습격 중에는 계속 반복(곡 길이를 넘어도)")
	assert_eq(int(m.start_count.get("raid_pulse", 0)), 1)
	raid.set("active", false)
	m.step(0.1)
	assert_eq(m.current, "", "습격이 끝나면 줄임")
	var after: Vector2 = _range("after_raid_gap")
	assert_true(m.wait_left >= after.x and m.wait_left <= after.y, "습격 뒤 쉬는 시간 %.1f" % m.wait_left)
	_run_until(func() -> bool: return m.current != "", after.y + 1.0)
	assert_eq(m.current, "night_dark", "습격 뒤 밤 곡")
	# 곡이 나오는 중에 습격 → 짧게 줄이고 바로 습격 곡
	var night_k: int = m._active
	raid.set("active", true)
	m.step(0.05)
	assert_eq(m.current, "raid_pulse")
	assert_true(m._active != night_k, "다른 재생기로 겹쳐 바꿈")
	_run(float(m.cfg["quick_fade_out"]) + 0.2)
	assert_false((m._players[night_k] as AudioStreamPlayer).playing, "밤 곡은 줄어든 뒤 멈춤")


func test_raid_ignored_in_menu() -> void:
	raid.set("active", true)
	m.enter_menu()
	_run(2.0)
	assert_eq(m.current, "menu_theme", "메뉴에서는 습격 곡을 틀지 않음")


func test_death_stops_music_and_respawn_resumes() -> void:
	m.enter_world()
	_run_until(func() -> bool: return m.current != "", _range("first_delay").y + 1.0)
	assert_true(m.current != "")
	EventBus.player_died.emit()
	_run(3.0)
	assert_eq(m.current, "", "죽으면 음악을 줄임")
	for k in MusicDirector.PLAYERS:
		assert_false((m._players[k] as AudioStreamPlayer).playing, "죽은 뒤 조용함 %d" % k)
	_run(400.0, 2.0)
	assert_eq(m.current, "", "부활 전까지 조용함")
	EventBus.player_respawned.emit()
	var after: Vector2 = _range("after_raid_gap")
	assert_true(m.wait_left >= after.x and m.wait_left <= after.y, "부활 뒤 쉬는 시간 %.1f" % m.wait_left)
	_run_until(func() -> bool: return m.current != "", after.y + 1.0)
	assert_eq(m.current_mood, "day", "부활 뒤 다시 음악")


func test_overlapping_switches_never_cut_audible_track() -> void:
	var cuts: Array = []
	var prev: Array = []
	var check := func() -> void:
		for k in MusicDirector.PLAYERS:
			var p: AudioStreamPlayer = m._players[k]
			if prev.size() == MusicDirector.PLAYERS and prev[k][0] and prev[k][1] > 0.05 and (not p.playing or p.stream != prev[k][2]):
				cuts.append("재생기 %d 소리 %.2f에서 끊김" % [k, prev[k][1]])
		prev.clear()
		for k in MusicDirector.PLAYERS:
			prev.append([(m._players[k] as AudioStreamPlayer).playing, m._gain[k], (m._players[k] as AudioStreamPlayer).stream])
	m.enter_menu()
	_run(4.0, 0.05, check)
	m.enter_world()
	_run(1.0, 0.05, check)
	raid.set("active", true)
	_run(0.6, 0.05, check)
	raid.set("active", false)
	_run(0.4, 0.05, check)
	m.enter_menu()
	_run(0.3, 0.05, check)
	raid.set("active", true)
	m.enter_world()
	_run(6.0, 0.05, check)
	assert_true(cuts.is_empty(), ", ".join(cuts))
	assert_eq(m.current, "raid_pulse")
	var playing := 0
	for k in MusicDirector.PLAYERS:
		if (m._players[k] as AudioStreamPlayer).playing:
			playing += 1
	assert_eq(playing, 1, "줄어든 곡은 모두 멈추고 습격 곡만 남음")


func test_volume_setting_and_disable() -> void:
	assert_almost(float(Settings.DEFAULTS["music_volume"]), 0.7, 0.001)
	Settings.set_value("music_volume", 0.3)
	assert_almost(Sfx.get_volume("Music"), 0.3, 0.01, "음악 버스 음량")
	Settings.set_value("music_volume", 5.0)
	assert_almost(float(Settings.get_value("music_volume")), 1.0, 0.001, "범위 밖 값은 1로")
	Settings.set_value("music_volume", 0.0)
	assert_true(AudioServer.is_bus_mute(AudioServer.get_bus_index("Music")), "0이면 음소거")
	Settings.set_value("music_volume", 0.7)
	assert_false(AudioServer.is_bus_mute(AudioServer.get_bus_index("Music")))
	m.enter_menu()
	_run(1.0)
	m.enabled = false
	_run(float(m.cfg["quick_fade_out"]) + 0.2)
	assert_eq(m.current, "", "끄면 줄이고 멈춤")
	for k in MusicDirector.PLAYERS:
		assert_false((m._players[k] as AudioStreamPlayer).playing)
	_run(10.0)
	assert_eq(m.current, "", "꺼진 동안 새 곡 없음")
	m.enabled = true
	m.step(0.1)
	assert_eq(m.current, "menu_theme", "다시 켜면 재생")
	m.shutdown()
	for k in MusicDirector.PLAYERS:
		assert_false((m._players[k] as AudioStreamPlayer).playing, "종료 시 모두 멈춤")


func test_main_menu_switches_autoload_to_menu_music() -> void:
	var menu: Control = load("res://game/ui/main_menu.tscn").instantiate()
	add_child(menu)
	await process_frames(2)
	assert_eq(Music.mode, "menu")
	menu.free()


func test_game_quit_stops_music() -> void:
	Music.enter_menu()
	Music.step(0.1)
	assert_true(Music.current != "", "autoload 메뉴 곡")
	Sfx.shutdown()
	var any := false
	for k in MusicDirector.PLAYERS:
		any = any or (Music._players[k] as AudioStreamPlayer).playing
	assert_false(any, "게임을 끌 때(Sfx.shutdown) 음악도 멈춤")
	Sfx.set_process(true)
	Music.set_process(true)


func test_same_track_not_repeated_back_to_back() -> void:
	var day: Array = m.cfg["moods"]["day"]
	assert_gt(day.size(), 1)
	var prev := ""
	for i in 12:
		m._start("day", 0.1, 0.1)
		assert_true(m.current != prev, "%d번째 곡이 바로 앞 곡과 다름 (%s)" % [i, m.current])
		prev = m.current
		m.step(0.5)
	assert_eq(m.pick("night"), "night_dark", "곡이 하나뿐이면 그 곡")
