## 장소 소리 확인(개발용): 실제 섬에 플레이어를 세우고 엔진이 섞은 환경음을 녹음해 WAV로 남긴다.
## 실행: godot --headless --audio-driver Dummy --path . res://tools/record_ambience.tscn -- --out=/경로 [--sec=8] [--only=이름,…] [--seed=]
## 1) 곳마다 하나씩(<이름>.wav, Ambient 버스). 2) 동굴을 걸어 들어가고 나오는 동안(walk_cave.wav)과 지붕 밑으로(roof.wav)
## 3) 울림(shot_out.wav·shot_cave.wav, SFX 버스): 같은 총소리를 땅 위와 동굴에서. 크기·대역은 dev-helpers/wavstat.py로 잰다.
extends Node

var out_dir := "user://ambience_rec"
var sec := 8.0
var only := PackedStringArray()
var cm: ChunkManager
var player: Player
var _recs := {}


func _ready() -> void:
	var sd := 1
	for a in OS.get_cmdline_user_args():
		var v := a.get_slice("=", 1)
		if a.begins_with("--out="):
			out_dir = v
		elif a.begins_with("--sec="):
			sec = float(v)
		elif a.begins_with("--seed="):
			sd = int(v)
		elif a.begins_with("--only="):
			only = v.split(",")
	DirAccess.make_dir_recursive_absolute(out_dir)
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = sd
	DevMode.forced = false
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	world.set("autosave_sec", 0.0)
	world.get_node("RaidDirector").enabled = false
	Music.shutdown()
	Music.enabled = false
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	for b: String in ["Ambient", "SFX"]:
		var r := AudioEffectRecord.new()
		AudioServer.add_bus_effect(AudioServer.get_bus_index(b), r)
		_recs[b] = r
	var g := cm.gen
	var town: Dictionary = g.atlas.facilities().filter(func(f: Dictionary) -> bool: return f["kind"] == "city")[0]
	var lab: Dictionary = g.atlas.facilities().filter(func(f: Dictionary) -> bool: return f["kind"] == "research_lab")[0]
	var cave: Dictionary = g.atlas.caves().filter(func(f: Dictionary) -> bool: return f["kind"] == "cave_deep")[0]
	var room: Vector3 = (cave["xform"] as Transform3D) * ((cave["cave"]["rooms"][-1] as Dictionary)["at"] as Vector3)
	var under: Dictionary = lab["def"]["underground"]["levels"][0]
	var hall := Underground.to_rect(under["rooms"][0]["rect"]).get_center()
	var city := (town["xform"] as Transform3D) * Vector3(0, 0.2, 6)
	# [이름, 자리, 시각, 날씨]
	var list := [
		["forest_day", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "forest"), 12.0, "clear"],
		["forest_night", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "forest"), 0.0, "clear"],
		["plains_day", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "plains"), 12.0, "clear"],
		["plains_night", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "plains"), 0.0, "clear"],
		["plains_storm", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "plains"), 12.0, "storm"],
		["snow_day", _find(func(x: float, z: float) -> bool: return g.biome(x, z) == "snow"), 12.0, "cloudy"],
		["beach_day", _find(func(x: float, z: float) -> bool: return absf(g.island.inland(x, z) - 4.0) < 4.0, 9.0), 12.0, "clear"],
		["sea_day", _find(func(x: float, z: float) -> bool: return g.island.inland(x, z) < -90.0, 60.0), 12.0, "clear"],
		["river_night", _find(func(x: float, z: float) -> bool: return g.island.inland(x, z) > 150.0 and g.island.rivers.near(x, z).any(func(e: Array) -> bool: return e[1] < 7.0), 5.0), 0.0, "clear"],
		["city_day", city, 12.0, "cloudy"],
		["cave", room + Vector3.UP * 0.2, 12.0, "storm"],
		["lab", (lab["xform"] as Transform3D) * Vector3(hall.x, float(under["y"]) + 0.2, hall.y), 12.0, "storm"],
	]
	for e: Array in list:
		if only.is_empty() or only.has(e[0]):
			await _record(e[0], e[1], e[2], e[3])
	if only.is_empty() or only.has("walk"):
		await _walk(cave)
	if only.is_empty() or only.has("shot"):
		await _shot("shot_out", list[2][1])
		await _shot("shot_cave", list[10][1])
	print("RECORD_DONE ", out_dir)
	Sfx.quit_game(0)


## 조건에 맞는 땅에서 시작점에 가까운 곳.
func _find(ok: Callable, step := 40.0) -> Vector3:
	for r in range(1, 400):
		for k in 24:
			var a := TAU * k / 24.0
			var x := cos(a) * r * step
			var z := sin(a) * r * step
			if absf(x) < 2600.0 and absf(z) < 2600.0 and cm.gen.atlas.facility_at(x, z, 60.0).is_empty() and not cm.gen.atlas.in_town(x, z) and ok.call(x, z):
				return Vector3(x, cm.gen.height(x, z) + 0.3, z)
	push_error("자리를 못 찾음")
	return Vector3.ZERO


func _stand(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	player.set_physics_process(false)
	player.global_position = at
	for i in 3:
		await get_tree().physics_frame
	player.water._listen_left = 0.0
	player.water.update(player, 0.0)


func _record(label: String, at: Vector3, hour: float, weather: String) -> void:
	WorldTime.set_hour(hour)
	WorldTime.force_weather(weather)
	WorldTime._wind = float(WorldTime.weather_cfg().get("wind", 0.3))
	await _stand(at)
	Sfx.update_ambient(true)
	await _wait(0.3)
	var rec: AudioEffectRecord = _recs["Ambient"]
	rec.set_recording_active(true)
	await _wait(sec)
	rec.set_recording_active(false)
	rec.get_recording().save_to_wav("%s/%s.wav" % [out_dir, label])
	var on := PackedStringArray()
	var st := Sfx.ambient_state()
	for id: String in Ambience.BEDS:
		if st[id + "_playing"]:
			on.append("%s %.0f" % [id, st[id + "_db"]])
	print("AMB %s | %s %s | %s | 울림 %s %.2f 지붕 %.1f" % [label, Sfx.ambience.here["where"], Sfx.ambience.here["biome"], ", ".join(on), Sfx.ambience.room, Sfx.ambience.wet, Sfx.ambience.indoors])


## 동굴 입구 밖 → 안쪽 방 → 밖. 0.5초마다 소리 크기를 적는다(서서히 바뀌는지).
func _walk(cave: Dictionary) -> void:
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("storm")
	var xf: Transform3D = cave["xform"]
	var way: Array[Vector3] = [xf * Vector3(0, 0.2, 14), xf * Vector3(0, 0.2, 1), xf * (CaveGen.RAMP[2] + Vector3.UP * 0.2), xf * ((cave["cave"]["rooms"][0]["at"] as Vector3) + Vector3.UP * 0.2)]
	await _stand(way[0])
	Sfx.update_ambient(true)
	var rec: AudioEffectRecord = _recs["Ambient"]
	rec.set_recording_active(true)
	var back := way.duplicate()
	back.reverse()
	var log := PackedStringArray()
	var next := 0.0
	var t := 0.0
	for leg: Array in [way, back]:
		for i in range(1, leg.size()):
			var a: Vector3 = leg[i - 1]
			var b: Vector3 = leg[i]
			var dur := a.distance_to(b) / 4.0
			var u := 0.0
			var last := Time.get_ticks_msec()
			while u < 1.0:
				await get_tree().process_frame
				var now := Time.get_ticks_msec()
				u += (now - last) / 1000.0 / dur
				t += (now - last) / 1000.0
				last = now
				player.global_position = a.lerp(b, minf(u, 1.0))
				if t >= next:
					next += 0.5
					log.append("%.1f: 비 %.0f 굴 %.0f 울림 %.2f 지붕 %.1f" % [t, Sfx.ambient_state()["rain_db"], Sfx.ambient_state()["cave_air_db"], Sfx.ambience.wet, Sfx.ambience.indoors])
		await _wait(4.0)
	rec.set_recording_active(false)
	rec.get_recording().save_to_wav(out_dir + "/walk_cave.wav")
	print("WALK\n  " + "\n  ".join(log))


func _shot(label: String, at: Vector3) -> void:
	await _stand(at)
	Sfx.update_ambient(true)
	await _wait(0.3)
	var rec: AudioEffectRecord = _recs["SFX"]
	rec.set_recording_active(true)
	Sfx.play("pistol_shot", player.get_eye_position() + Vector3(0, 0, -1))
	await _wait(2.5)
	rec.set_recording_active(false)
	rec.get_recording().save_to_wav("%s/%s.wav" % [out_dir, label])


func _wait(seconds: float) -> void:
	var until := Time.get_ticks_msec() + int(seconds * 1000.0)
	while Time.get_ticks_msec() < until:
		await get_tree().process_frame
