## 큰 시설 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --resolution 1280x720 res://tools/capture_facility.tscn -- --out=/경로 [--only=이름,…] [--seed=N] [--hour=10] [--lang=en] [--garrison] [--kind=power_plant|research_lab] [--on(발전기·발전소·배양이 도는 모습)] [--breaker(연구시설 비상 전원만 켠 모습)] [--light(손전등)]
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

## 지하는 높이가 음수(지하 1층 바닥 -5.2, 2층 -10.8)
const LAB_VIEWS := {
	"road": [-20.0, 66.0, 3.0, 0.0, 10.0, 4.0],
	"gate": [1.5, 52.0, 1.7, 0.0, 10.0, 3.6],
	"air": [-52.0, 74.0, 36.0, 0.0, -6.0, 0.0],
	"air_back": [58.0, -62.0, 32.0, -4.0, 0.0, 0.0],
	"front": [-8.0, 16.0, 1.7, 3.0, -4.0, 3.6],
	"lobby": [-1.0, -2.0, 1.7, 1.0, -14.0, 1.4],
	"desk": [6.0, -5.0, 1.7, 11.0, -9.5, 1.2],
	"stairs": [2.6, -12.6, 1.7, -6.0, -13.8, -1.6],
	"upstairs": [0.5, -5.0, 6.1, -8.0, -12.0, 5.0],
	"greenhouse": [-24.0, 11.0, 1.7, -32.0, 6.0, 1.4],
	"kennel": [24.0, -8.0, 1.7, 31.0, -14.0, 1.4],
	"dish": [-24.0, -14.0, 1.7, -36.0, -26.0, 5.0],
	"b1_stair": [-10.6, -13.2, -3.5, -2.0, -13.6, -2.4],
	"check": [-12.8, -11.4, -3.5, -18.0, -15.5, -4.2],
	"card": [-14.6, -12.4, -3.5, -15.2, -10.0, -3.9],
	"hall": [-18.6, -8.6, -3.5, 10.0, -8.2, -4.0],
	"chem": [-13.4, -5.8, -3.5, -16.0, 2.0, -4.3],
	"bio": [-2.0, -5.9, -3.5, -2.6, 3.0, -4.2],
	"records": [8.5, -5.9, -3.5, 9.0, 3.0, -4.2],
	"rest": [15.6, -5.9, -3.5, 16.6, 3.0, -4.4],
	"server": [5.5, -10.6, -3.5, 5.0, -19.0, -4.2],
	"power": [14.0, -10.8, -3.5, 15.4, -19.6, -4.0],
	"down": [21.4, -9.2, -3.5, 21.5, 2.0, -9.0],
	"tunnel": [18.6, 5.4, -9.1, 6.0, 4.6, -9.6],
	"culture": [5.0, 6.0, -9.0, -7.0, -6.0, -9.2],
	"culture_back": [-11.0, -11.0, -9.0, 0.0, 3.0, -9.4],
	"console": [-1.6, 3.6, -9.1, -1.4, 0.0, -9.9],
	"cell": [-11.0, -7.6, -9.1, -16.0, -10.0, -9.8],
	"freezer": [-5.0, -12.8, -9.1, -10.0, -17.0, -9.9],
	"vault": [1.5, -10.6, -9.1, 1.5, -17.0, -9.9],
	"control": [13.0, -4.0, -9.1, 8.0, -11.0, -9.9],
	"pump": [7.0, 2.2, -9.1, 13.0, -2.0, -9.9],
}

var out := "user://"
var only: PackedStringArray = []
var world: Node3D
var player: Player
var cm: ChunkManager
var cam := Camera3D.new()
var f: Dictionary
var torch := false


func _ready() -> void:
	var hour := 10.0
	var garrison := false
	var kind := "military"
	var running := false
	var breaker := false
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
		elif a == "--breaker":
			breaker = true
		elif a == "--light":
			torch = true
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
	if running or breaker:
		for s: Dictionary in FacilitySystem.find(get_tree()).power_cfg(f).get("steps", []):
			if running or s["id"] != "samples":
				FacilitySystem.find(get_tree()).do_step(f["id"], s["id"])
	if running:
		var st := FacilitySystem.find(get_tree()).state_of(f["id"])
		st["power"] = FacilitySystem.POWER_ON
		st["until"] = 999.0
		st["ran"] = true
		st["yield"] = 3
		EventBus.facility_power_changed.emit(f["id"], FacilitySystem.POWER_ON)
	var views: Dictionary = {"power_plant": PLANT_VIEWS, "research_lab": LAB_VIEWS}.get(kind, VIEWS)
	for n: String in views:
		if only.is_empty() or only.has(n):
			await _view(n, views[n])
	Sfx.quit_game(0)


func _view(n: String, v: Array) -> void:
	var at := FacilityGen.to_world(f, Vector2(v[0], v[1]))
	var to := FacilityGen.to_world(f, Vector2(v[3], v[4]))
	player.global_position = Vector3(at.x, maxf(cm.gen.height(at.x, at.y), f["pad_h"]) + 0.1, at.y)
	if v[2] < 0.0:  # 지하: 카메라 자리에 선다
		player.global_position = Vector3(at.x, f["pad_h"] + v[2] - 1.6, at.y)
	player.visible = torch
	player.view_model.visible = false
	cam.global_position = Vector3(at.x, f["pad_h"] + v[2], at.y)
	cam.look_at(Vector3(to.x, f["pad_h"] + v[5], to.y))
	cam.current = true
	cm.load_around_now(player.global_position, 1)
	if torch:
		player.inventory.add_item(Flashlight.ITEM, 1)
		player.rotation.y = cam.global_rotation.y
		player.head.rotation.x = cam.global_rotation.x
		player.flashlight.switch(true)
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
	get_viewport().get_texture().get_image().save_png("%s/%s_%s.png" % [out, {"military": "fac", "power_plant": "pp"}.get(f["kind"], "lab"), n])
	print("shot ", n)
