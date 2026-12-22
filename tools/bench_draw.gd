## 장면마다 무엇을 그리는 데 얼마나 드는지 잰다(개발용, 게임에 포함 안 됨). 같은 자리·시각·날씨에서 요소를 하나씩 빼며 비교한다.
## 실행: godot --path . --resolution 960x540 res://tools/bench_draw.tscn -- [--spots=field,forest,town,city] [--q=low,medium,high]
##   [--cuts=grass,near_trees,far_cards,horizon_trees,far_land,ground,buildings,props,sun_shadow,effects] [--frames=1] [--seconds=30(장면·품질마다 되풀이해 재는 시간)] [--shot=/폴더]
## 출력: 화면에 보이는 물체·삼각형·그리기 호출(카메라 + 그림자), GPU 시간(중앙값). --frames=0이면 시간은 재지 않는다.
extends Node

const NAMES := {"grass": ["Grass_"], "near_trees": ["MM_tree", "MM_bush"], "horizon_trees": ["FarTrees_"], "far_land": ["FarLand", "FarOcean"],
	"ground": ["Ground"], "buildings": ["Building_"], "props": ["Props", "Prop_"]}

## 시설을 바라보고 서는 자리(시설 기준)
const STAND := {"city": Vector2(-15.0, 62.0)}

var args := {"spots": "field,forest,town,city", "q": "low,medium,high", "cuts": "", "frames": "1", "seconds": "30", "shot": "", "hour": "10", "weather": "clear"}
var world: Node3D
var player: Player
var cm: ChunkManager
var vp: RID


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		if kv.size() == 2:
			args[kv[0]] = kv[1]
	Settings.reset_to_defaults()
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(float(args["hour"]))
	WorldTime.force_weather(str(args["weather"]))
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	(world.get_node("HUD") as CanvasLayer).visible = false
	cm = world.get_node("ChunkManager")
	vp = get_viewport().get_viewport_rid()
	Engine.max_physics_steps_per_frame = 1
	RenderingServer.viewport_set_measure_render_time(vp, true)
	for spot: String in str(args["spots"]).split(",", false):
		var yaw := _go(spot)
		for q: String in str(args["q"]).split(",", false):
			Settings.set_value("quality", q)
			world.get_node("EnvironmentController").set_process(true)
			await _settle(yaw)
			var rows: PackedStringArray = ["all"]
			rows.append_array(str(args["cuts"]).split(",", false))
			var times := {}
			if int(args["frames"]) > 0:
				for i in 12:
					await get_tree().process_frame
			var stop := Time.get_ticks_msec() + int(float(args["seconds"]) * 1000.0)
			for r in 1000:
				if r > (0 if int(args["frames"]) == 0 else 2) and (int(args["frames"]) == 0 or Time.get_ticks_msec() > stop):
					break  # 번갈아 재서 컴퓨터가 느려졌다 빨라지는 영향을 줄인다
				for cut in rows:
					var undo := _cut(cut)
					var info := await _measure()
					undo.call()
					if not times.has(cut):
						times[cut] = [info, []]
					if r > 0 or int(args["frames"]) == 0:  # 첫 바퀴는 셰이더 준비가 섞여 버린다
						times[cut][1].append_array(info["ms"])
			for cut in rows:
				var info: Dictionary = times[cut][0]
				var ms: Array = times[cut][1]
				ms.sort()
				print("draw %-7s %-6s %-13s gpu_ms=%6.1f (n=%d)  view: obj=%d prims=%d calls=%d  shadow: obj=%d prims=%d calls=%d" % [spot, q, cut,
					ms[ms.size() / 2] if not ms.is_empty() else 0.0, ms.size(), info["v"][0], info["v"][1], info["v"][2], info["s"][0], info["s"][1], info["s"][2]])
			if not str(args["shot"]).is_empty():
				DirAccess.make_dir_recursive_absolute(args["shot"])
				await _stop_wind()  # 두 판의 그림을 점마다 견줄 수 있게
				await RenderingServer.frame_post_draw
				get_viewport().get_texture().get_image().save_png("%s/%s_%s.png" % [args["shot"], spot, q])
	get_tree().quit()


func _stop_wind() -> void:
	world.get_node("EnvironmentController").set_process(false)
	Grass.material().set_shader_parameter("wind", 0.0)
	for n: Node in cm.find_children("MM_*", "MultiMeshInstance3D", true, false):
		if (n as MultiMeshInstance3D).material_override is ShaderMaterial:
			((n as MultiMeshInstance3D).material_override as ShaderMaterial).set_shader_parameter("wind", 0.0)
	RenderingServer.global_shader_parameter_set("cloud_shift", Vector2.ZERO)
	for i in 3:
		await get_tree().process_frame


func _measure() -> Dictionary:
	var ms: Array = []
	for i in int(args["frames"]) + 2:
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		if i >= 2:
			ms.append(RenderingServer.viewport_get_measured_render_time_gpu(vp))
	var out := {"ms": ms}
	for t: Array in [["v", RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE], ["s", RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW]]:
		out[t[0]] = [RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_OBJECTS_IN_FRAME),
			RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME),
			RenderingServer.viewport_get_render_info(vp, t[1], RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME)]
	return out


## 요소 하나를 숨기고, 되돌리는 함수를 준다.
func _cut(what: String) -> Callable:
	if what == "sun_shadow":
		var s: Variant = Settings.get_value("shadows")
		Settings.values["shadows"] = false
		world.get_node("EnvironmentController").apply_now()
		return func() -> void:
			Settings.values["shadows"] = s
			world.get_node("EnvironmentController").apply_now()
	var env: Environment = world.get_node("EnvironmentController").env
	var sun: DirectionalLight3D = world.get_node("Sun")
	match what:  # 하나만 바꿔 보는 것들
		"ssao":
			var v := env.ssao_enabled
			env.ssao_enabled = false
			return func() -> void: env.ssao_enabled = v
		"glow":
			var v := env.glow_enabled
			env.glow_enabled = false
			return func() -> void: env.glow_enabled = v
		"screen_aa":
			var v := get_viewport().screen_space_aa
			get_viewport().screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
			return func() -> void: get_viewport().screen_space_aa = v
		"sky":
			env.background_mode = Environment.BG_COLOR
			return func() -> void: env.background_mode = Environment.BG_SKY
		"relief":
			var m := SurfaceMaterials.terrain_material()
			var v: Variant = m.get_shader_parameter("relief")
			m.set_shader_parameter("relief", 0.0)
			return func() -> void: m.set_shader_parameter("relief", v)
		"splits2":
			var v := sun.directional_shadow_mode
			sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
			return func() -> void: sun.directional_shadow_mode = v
		"atlas2048":
			RenderingServer.directional_shadow_atlas_set_size(2048, true)
			return func() -> void: RenderingServer.directional_shadow_atlas_set_size(4096, true)
		"soft1":
			RenderingServer.directional_soft_shadow_filter_set_quality(RenderingServer.SHADOW_QUALITY_SOFT_VERY_LOW)
			return func() -> void: RenderingServer.directional_soft_shadow_filter_set_quality(RenderingServer.SHADOW_QUALITY_SOFT_LOW)
		"plus_clock":  # 빼는 것이 아니라 더하는 것: 실제 게임처럼 해가 움직인다
			WorldTime.time_scale = 1.0
			return func() -> void: WorldTime.time_scale = 0.0
	if what == "effects":
		var old := [env.glow_enabled, env.ssao_enabled, get_viewport().screen_space_aa]
		env.glow_enabled = false
		env.ssao_enabled = false
		get_viewport().screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
		return func() -> void:
			env.glow_enabled = old[0]
			env.ssao_enabled = old[1]
			get_viewport().screen_space_aa = old[2]
	var hidden: Array = []
	for n: Node in cm.find_children("*", "Node3D", true, false):
		var hit := what == "far_cards" and str(n.name).begins_with("MM_") and str(n.name).contains("_far")
		if what == "near_trees" and str(n.name).contains("_far"):
			continue
		for prefix: String in NAMES.get(what, []):
			hit = hit or str(n.name).begins_with(prefix)
		if hit and (n as Node3D).visible:
			(n as Node3D).visible = false
			hidden.append(n)
	return func() -> void:
		for n: Node3D in hidden:
			n.visible = true


## 자리로 옮기고 바라볼 방향(라디안)을 준다.
func _go(spot: String) -> float:
	var at := Vector2(player.global_position.x, player.global_position.z)
	var look := deg_to_rad(150.0)
	if spot == "town":
		var town := cm.gen.first_town()
		var a := cm.gen.roads.point(town["road"], float(town["t0"]) - 14.0)
		var b := cm.gen.roads.point(town["road"], float(town["t0"]) + 30.0)
		at = a
		look = atan2(a.x - b.x, a.y - b.y)
	elif spot == "forest":
		var best := INF
		for i in 90:
			for j in 90:
				var p := at + Vector2(i - 45, j - 45) * 16.0
				if p.distance_to(at) < best and cm.gen.biome(p.x, p.y) == "forest" and cm.gen.biome(p.x + 14, p.y) == "forest" and cm.gen.biome(p.x - 14, p.y + 9) == "forest" and cm.gen.slope(p.x, p.y) < 0.3:
					best = p.distance_to(at)
					at = p
					break
		look = deg_to_rad(-32.0)
	elif spot != "field":  # 시설 종류 이름
		for s: Dictionary in cm.gen.facilities():
			if s["kind"] == spot:
				at = FacilityGen.to_world(s, STAND.get(spot, Vector2(0.0, 40.0)))
				var to := FacilityGen.to_world(s, Vector2.ZERO)
				look = atan2(at.x - to.x, at.y - to.y)
	player.global_position = Vector3(at.x, cm.gen.height(at.x, at.y) + 0.2, at.y)
	return look


func _settle(yaw: float) -> void:
	get_viewport().disable_3d = true
	player.velocity = Vector3.ZERO
	player.rotation.y = yaw
	player.head.rotation.x = -0.04
	cm.load_around_now(player.global_position, 1)
	var calm := 0
	while calm < 20:
		await get_tree().physics_frame
		var busy := not cm._pending.is_empty() or not cm._collision_queue.is_empty()
		for c: Vector2i in cm.chunks:
			busy = busy or cm.chunks[c].grass_state == TerrainChunk.GRASS_REQUESTED
		calm = 0 if busy else calm + 1
	world.get_node("EnvironmentController").apply_now()
	get_viewport().disable_3d = false
