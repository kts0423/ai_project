## 기후 지역 화면 확인용 캡처(개발용): 바이옴마다 그 바이옴이 넓게 펼쳐진 자리로 가서 찍는다.
## 실행: godot --path . res://tools/capture_zones.tscn -- --only=snowfield,desert:storm --out=/경로 [--seed=번호] [--hour=10] [--yaw=도] [--clean] [--lang=en]
## 이름 뒤에 :날씨 를 붙이면 그 날씨로 찍는다. "바이옴+road"는 길 위에서 찍는다. "map"은 지도.
extends Node

var out_dir := "user://captures"
var only: PackedStringArray = []
var yaw := 200.0
var clean := false
var lang := "ko"


func _ready() -> void:
	var hour := 10.0
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
		elif arg.begins_with("--seed="):
			SaveSystem.pending_seed = int(arg.substr(7))
		elif arg.begins_with("--hour="):
			hour = float(arg.substr(7))
		elif arg.begins_with("--lang="):
			lang = arg.substr(7)
		elif arg == "--clean":  # 화면 글자와 손을 빼고
			clean = true
		elif arg.begins_with("--yaw="):
			yaw = float(arg.substr(6))
	DirAccess.make_dir_recursive_absolute(out_dir)
	Settings.reset_to_defaults()
	Settings.apply_quality("high")
	Settings.set_value("language", lang)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	get_viewport().disable_3d = true
	add_child(world)
	var player: Player = world.get_node("Player")
	player.use_device_input = false
	var hud := world.get_node("HUD")
	hud.debug_visible = false
	hud._debug.visible = false
	hud._help_left = 0.0
	(hud as CanvasLayer).visible = not clean
	player.visible = not clean
	var g: TerrainGen = (world.get_node("ChunkManager") as ChunkManager).gen
	for e in only:
		if e == "map":
			MapView.paint(g).save_png("%s/zone_map.png" % out_dir)
			print("shot map ", g.zone_names())
			continue
		var bits := e.split(":")
		await _view(world, player, g, bits[0], bits[1] if bits.size() > 1 else "clear")
	get_tree().quit()


func _view(world: Node3D, player: Player, g: TerrainGen, place: String, sky: String) -> void:
	var road := place.ends_with("+road")
	var b := place.trim_suffix("+road")
	var at := _road_spot(g, b) if road else _spot(g, b)
	if at == Vector2.INF:
		print("자리 없음: ", b)
		return
	player.global_position = Vector3(at.x, g.height(at.x, at.y) + 0.3, at.y)
	player.velocity = Vector3.ZERO
	(world.get_node("ChunkManager") as ChunkManager).load_around_now(player.global_position, 2)
	player.rotation.y = deg_to_rad(yaw)
	WorldTime.force_weather(sky)
	get_viewport().disable_3d = true  # 기다리는 동안은 그리지 않는다(소프트웨어 렌더러에서 빠르게)
	for i in 60:
		await get_tree().physics_frame
	get_viewport().disable_3d = false
	world.get_node("EnvironmentController").apply_now()
	for i in 6 if sky == "clear" else 24:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/zone_%s_%s.png" % [out_dir, place, sky])
	print("shot %s %s %s 기온 %.1f 느낌 %.1f %s" % [place, sky, at.round(), player.senses.local_temperature(), player.senses.felt_temperature(), WorldTime.here_id()])


## 둘레까지 같은 바이옴이고 평평한 자리(시작점에서 가까운 곳부터).
static func _spot(g: TerrainGen, b: String) -> Vector2:
	var best := Vector2.INF
	var far := INF
	var n := int(g.island.radius / 48.0)
	for i in range(-n, n + 1):
		for j in range(-n, n + 1):
			var p := (g.island.center + Vector2(i, j) * 48.0).round()
			if p.length() >= far or g.biome(p.x, p.y) != b or g.slope(p.x, p.y) > 0.25 or g.island.coarse(p.x, p.y) < g.island.sea + 0.8:
				continue
			var ok := true
			for k in 8:
				var q := p + Vector2.from_angle(k * TAU / 8.0) * 26.0
				ok = ok and (g.biome(q.x, q.y) == b or b.ends_with("beach"))
			if ok:
				far = p.length()
				best = p
	return best


static func _road_spot(g: TerrainGen, b: String) -> Vector2:
	for l: PathLine in g.island.roads.lines:
		for t in range(0, int(l.length()), 40):
			var p := l.point(float(t))
			if g.biome(p.x, p.y) == b:
				return p
	return Vector2.INF
