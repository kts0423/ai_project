## 큰 시설 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --resolution 1280x720 res://tools/capture_facility.tscn -- --out=/경로 [--only=이름,…] [--seed=N] [--hour=10] [--lang=en] [--garrison] [--kind=power_plant] [--on(발전기·발전소가 도는 모습)]
extends Node

## 이름: [눈 x, 눈 z, 눈 높이, 볼 x, 볼 z, 볼 높이] (시설 기준)
const VIEWS := {
	"road": [-16.0, 66.0, 3.0, 2.0, 30.0, 3.0],
	"gate": [1.5, 56.0, 1.7, 0.0, 20.0, 2.6],
	"air": [-50.0, 78.0, 34.0, 4.0, -4.0, 0.0],
	"air_back": [60.0, -62.0, 30.0, -4.0, 4.0, 0.0],
	"square": [-13.0, 9.0, 1.7, 6.0, -22.0, 3.6],
	"barracks": [-24.0, 13.0, 1.7, -38.0, 10.0, 1.8],
	"barracks_in": [-37.5, 30.0, 1.7, -37.5, 14.0, 1.1],
	"armory": [-33.0, -10.0, 1.7, -36.5, -22.0, 1.8],
	"armory_in": [-36.4, -22.6, 1.7, -36.0, -30.0, 1.0],
	"command": [6.5, -10.0, 1.7, -1.0, -21.0, 3.4],
	"command_in": [0.5, -19.6, 1.7, -4.0, -27.0, 1.4],
	"command_up": [5.4, -20.0, 5.15, -3.0, -26.0, 4.3],
	"tower": [39.0, 27.0, 1.7, 45.0, 34.5, 4.4],
	"tower_top": [45.0, 34.9, 7.05, 0.0, -10.0, 2.0],
	"motor": [20.0, 14.0, 1.7, 36.0, 5.0, 1.8],
	"tents": [14.0, 18.0, 1.7, 27.0, 28.0, 1.2],
	"generator": [14.5, -24.5, 1.7, 17.2, -31.0, 1.0],
	"helipad": [18.0, -12.0, 2.4, 32.0, -23.0, 0.0],
	"breach": [-42.0, -9.0, 1.7, -51.0, -13.5, 0.8],
}
const PLANT_VIEWS := {
	"road": [-22.0, 73.0, 3.0, -6.0, 20.0, 8.0],
	"gate": [1.5, 62.0, 1.7, -4.0, 20.0, 7.0],
	"air": [-62.0, 86.0, 46.0, 0.0, -6.0, 4.0],
	"air_back": [64.0, -78.0, 40.0, -6.0, 0.0, 4.0],
	"yard": [2.0, 24.0, 1.7, -14.0, -14.0, 7.0],
	"hall": [6.0, 6.0, 1.7, -6.0, -8.0, 4.0],
	"hall_in": [7.5, -9.0, 1.7, -14.0, -16.0, 2.2],
	"boiler": [-12.0, 4.0, 1.7, -27.0, -12.0, 8.0],
	"boiler_in": [-24.0, -9.0, 1.7, -22.0, -19.0, 2.8],
	"valve": [-22.0, -16.2, 5.1, -22.3, -20.0, 4.4],
	"coal": [-30.0, 17.0, 1.7, -41.0, -2.0, 4.0],
	"hopper": [-39.5, 9.6, 1.7, -40.6, 5.0, 1.2],
	"control": [20.0, 28.0, 1.7, 15.0, 14.0, 1.8],
	"control_in": [16.6, 16.2, 1.7, 15.4, 9.0, 1.1],
	"substation": [26.0, 14.0, 1.7, 37.0, 1.0, 3.0],
	"towers": [24.0, -2.0, 1.7, 30.0, -30.0, 11.0],
	"tanks": [-38.0, -14.0, 1.7, -48.0, -25.0, 2.4],
	"workshop": [24.0, 27.0, 1.7, 36.0, 33.0, 1.6],
	"workshop_in": [32.8, 35.6, 1.7, 40.0, 32.0, 1.0],
	"far": [150.0, 330.0, 14.0, 0.0, 0.0, 16.0],
}

var out := "user://"
var only: PackedStringArray = []
var world: Node3D
var player: Player
var cm: ChunkManager
var cam := Camera3D.new()
var f: Dictionary


func _ready() -> void:
	var hour := 10.0
	var garrison := false
	var kind := "military"
	var running := false
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--hour="):
			hour = float(a.substr(7))
		elif a.begins_with("--seed="):
			SaveSystem.pending_new_game = true
			SaveSystem.pending_seed = int(a.substr(7))
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
		elif a == "--garrison":
			garrison = true
		elif a.begins_with("--kind="):
			kind = a.substr(7)
		elif a == "--on":
			running = true
	DirAccess.make_dir_recursive_absolute(out)
	DevMode.forced = false
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = garrison
	world.get_node("ZombieSpawner").max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	cm = world.get_node("ChunkManager")
	(world.get_node("HUD") as CanvasLayer).visible = false
	cam.fov = 70.0
	cam.far = 3600.0
	add_child(cam)
	for e: Dictionary in cm.gen.facilities():
		if e["kind"] == kind:
			f = e
	if running:
		var st := FacilitySystem.find(get_tree()).state_of(f["id"])
		st["power"] = FacilitySystem.POWER_ON
		st["until"] = 999.0
	var views: Dictionary = PLANT_VIEWS if kind == "power_plant" else VIEWS
	for n: String in views:
		if only.is_empty() or only.has(n):
			await _view(n, views[n])
	Sfx.quit_game(0)


func _view(n: String, v: Array) -> void:
	var at := FacilityGen.to_world(f, Vector2(v[0], v[1]))
	var to := FacilityGen.to_world(f, Vector2(v[3], v[4]))
	player.global_position = Vector3(at.x, maxf(cm.gen.height(at.x, at.y), f["pad_h"]) + 0.1, at.y)
	player.visible = false
	cam.global_position = Vector3(at.x, f["pad_h"] + v[2], at.y)
	cam.look_at(Vector3(to.x, f["pad_h"] + v[5], to.y))
	cam.current = true
	cm.load_around_now(player.global_position, 1)
	for i in 260:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty() and cm._grass_queue.is_empty():
			break
	if (world.get_node("ZombieSpawner") as ZombieSpawner).enabled:
		for i in 400:
			await get_tree().physics_frame
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s_%s.png" % [out, "fac" if f["kind"] == "military" else "pp", n])
	print("shot ", n)
