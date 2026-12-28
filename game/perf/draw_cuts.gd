## 그리기 비용을 가르는 도구: 요소 하나를 잠깐 빼거나 바꾸고, 되돌리는 함수를 준다(PerfRun과 tools/bench_draw가 함께 쓴다).
## 게임 진행에는 쓰지 않는다.
class_name DrawCuts
extends RefCounted

## 요소 이름 → ChunkManager 아래 노드 이름의 앞부분
const NAMES := {"grass": ["Grass_"], "near_trees": ["MM_tree", "MM_bush"], "horizon_trees": ["FarTrees_"], "far_land": ["FarLand", "FarOcean"],
	"ground": ["Ground"], "buildings": ["Building_"], "props": ["Props", "Prop_"]}


static func apply(world: Node3D, what: String) -> Callable:
	var control: Node = world.get_node("EnvironmentController")
	var env: Environment = control.env
	var sun: DirectionalLight3D = world.get_node("Sun")
	var vp := world.get_viewport()
	match what:
		"sun_shadow":
			var s: Variant = Settings.get_value("shadows")
			Settings.values["shadows"] = false
			control.apply_now()
			return func() -> void:
				Settings.values["shadows"] = s
				control.apply_now()
		"shade":
			return _swap(control.shade, "enabled", false)
		"engine_ssao":  # v0.85까지: 엔진의 SSAO
			return _pair(_swap(control.shade, "enabled", false), _swap(env, "ssao_enabled", true))
		"glow":
			return _pair(_swap(env, "glow_enabled", false), _swap(control.glow, "enabled", false))
		"engine_glow":  # v0.100까지: 엔진의 빛 번짐
			return _pair(_swap(control.glow, "enabled", false), _swap(env, "glow_enabled", true))
		"fog":
			return _swap(env, "fog_enabled", false)
		"adjust":
			return _swap(env, "adjustment_enabled", false)
		"screen_aa":
			return _swap(vp, "screen_space_aa", Viewport.SCREEN_SPACE_AA_DISABLED)
		"sky":
			return _swap(env, "background_mode", Environment.BG_COLOR)
		"bilinear":  # FSR 대신 단순 확대
			return _swap(vp, "scaling_3d_mode", Viewport.SCALING_3D_MODE_BILINEAR)
		"half_scale":  # 화소 수만 줄여 화소 비용의 몫을 본다
			return _swap(vp, "scaling_3d_scale", vp.scaling_3d_scale * 0.5)
		"all_3d":
			return _swap(vp, "disable_3d", true)
		"hud":
			return _swap(world.get_node("HUD"), "visible", false)
		"relief":
			var m := SurfaceMaterials.terrain_material()
			var v: Variant = m.get_shader_parameter("relief")
			m.set_shader_parameter("relief", 0.0)
			return func() -> void: m.set_shader_parameter("relief", v)
		"fast_layers":  # 땅 재질을 보통 읽기로(실험)
			return _params(["fast_layers"], world, true)
		"old_far_land":  # v0.80까지: 가려진 먼 땅도 화소마다 버림
			return _params(["fold_hidden"], world, false)
		"splits2":
			return _swap(sun, "directional_shadow_mode", DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS)
		"atlas2048":
			RenderingServer.directional_shadow_atlas_set_size(2048, true)
			return func() -> void: RenderingServer.directional_shadow_atlas_set_size(4096, true)
		"soft1":
			RenderingServer.directional_soft_shadow_filter_set_quality(RenderingServer.SHADOW_QUALITY_SOFT_VERY_LOW)
			return func() -> void: RenderingServer.directional_soft_shadow_filter_set_quality(RenderingServer.SHADOW_QUALITY_SOFT_LOW)
		"tree_shadow":  # 잎·먼 나무 카드의 그림자만
			var off: Array[GeometryInstance3D] = []
			for n: Node in world.get_node("ChunkManager").find_children("*", "MultiMeshInstance3D", true, false):
				var g := n as MultiMeshInstance3D
				if g.material_override is ShaderMaterial and g.cast_shadow == GeometryInstance3D.SHADOW_CASTING_SETTING_ON:
					g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
					off.append(g)
			return func() -> void:
				for g in off:
					if is_instance_valid(g):
						g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
		"shadow_lean":  # 후보를 한꺼번에
			var undos: Array[Callable] = [apply(world, "splits2"), apply(world, "soft1")]
			return func() -> void: undos.map(func(u: Callable) -> void: u.call())
		"ssao_medium":  # v0.80까지
			_ssao(RenderingServer.ENV_SSAO_QUALITY_MEDIUM)
			return _ssao.bind(RenderingServer.ENV_SSAO_QUALITY_LOW)
		"glow_bicubic":  # v0.80까지
			RenderingServer.environment_glow_set_use_bicubic_upscale(true)
			return func() -> void: RenderingServer.environment_glow_set_use_bicubic_upscale(false)
		"fxaa":
			return _swap(vp, "screen_space_aa", Viewport.SCREEN_SPACE_AA_FXAA)
		"aniso2":
			return _swap(vp, "anisotropic_filtering_level", Viewport.ANISOTROPY_2X)
		"plus_clock":  # 빼는 것이 아니라 더하는 것: 실제 게임처럼 해가 움직인다
			return _swap(WorldTime, "time_scale", 1.0)
		"effects":
			var undo: Array[Callable] = [_swap(env, "glow_enabled", false), _swap(control.glow, "enabled", false), _swap(control.shade, "enabled", false),
				_swap(vp, "screen_space_aa", Viewport.SCREEN_SPACE_AA_DISABLED)]
			return func() -> void:
				for u in undo:
					u.call()
	return _hide(world.get_node("ChunkManager"), what)


static func _ssao(quality: RenderingServer.EnvironmentSSAOQuality) -> void:
	RenderingServer.environment_set_ssao_quality(quality, true, 0.5, 2, 50.0, 300.0)


static func _pair(a: Callable, b: Callable) -> Callable:
	return func() -> void:
		b.call()
		a.call()


static func _swap(o: Object, property: String, value: Variant) -> Callable:
	var old: Variant = o.get(property)
	o.set(property, value)
	return func() -> void: o.set(property, old)


## 가까운 땅과 먼 땅 재질의 값을 함께 바꾼다.
static func _params(keys: Array, world: Node3D, value: Variant) -> Callable:
	var mats: Array[ShaderMaterial] = [SurfaceMaterials.terrain_material()]
	var land := world.get_node("ChunkManager/Horizon").find_child("FarLand_0", false, false) as MeshInstance3D
	if land != null:
		mats.append(land.material_override)
	for m in mats:
		for k: String in keys:
			m.set_shader_parameter(k, value)
	return func() -> void:
		for m in mats:
			for k: String in keys:
				m.set_shader_parameter(k, null)  # 셰이더의 기본값으로


static func _hide(chunks: Node, what: String) -> Callable:
	var hidden: Array[Node3D] = []
	for n: Node in chunks.find_children("*", "Node3D", true, false):
		var id := str(n.name)
		var hit := what == "far_cards" and id.begins_with("MM_") and id.contains("_far")
		if not (what == "near_trees" and id.contains("_far")):
			for prefix: String in NAMES.get(what, []):
				hit = hit or id.begins_with(prefix)
		if hit and (n as Node3D).visible:
			(n as Node3D).visible = false
			hidden.append(n)
	return func() -> void:
		for n in hidden:
			if is_instance_valid(n):
				n.visible = true


## 재는 자리 [바닥 위치, 바라볼 방향(라디안)]. spot = field(시작한 곳), town, 바이옴 이름(forest·taiga·desert…), 또는 시설 종류 이름.
static func stand(gen: TerrainGen, from: Vector3, spot: String) -> Array:
	const STAND := {"city": Vector2(-15.0, 62.0), "strip_mine": Vector2(16.0, 23.0), "chem_plant": Vector2(-2.0, 30.0)}  # 시설을 바라보고 서는 자리(시설 기준)
	var at := Vector2(from.x, from.z)
	var look := deg_to_rad(150.0)
	if spot == "town":
		var town := gen.atlas.first_town()
		var a := gen.roads.point(town["road"], float(town["t0"]) - 14.0)
		var b := gen.roads.point(town["road"], float(town["t0"]) + 30.0)
		at = a
		look = atan2(a.x - b.x, a.y - b.y)
	elif gen.cfg["biomes"].has(spot):  # 그 바이옴이 넓게 이어진 가장 가까운 자리
		var best := INF
		var half := 45 if spot == "forest" else 125
		var step := 16.0 if spot == "forest" else 32.0
		for i in half * 2:
			for j in half * 2:
				var p := Vector2(from.x, from.z) + Vector2(i - half, j - half) * step
				var d := p.distance_to(Vector2(from.x, from.z))
				if d < best and gen.biome(p.x, p.y) == spot and gen.biome(p.x + 14, p.y) == spot and gen.biome(p.x - 14, p.y + 9) == spot and gen.slope(p.x, p.y) < 0.3:
					best = d
					at = p
		look = deg_to_rad(-32.0)
	elif spot != "field":
		for s: Dictionary in gen.atlas.facilities():
			if s["kind"] == spot:
				at = FacilityGen.to_world(s, STAND.get(spot, Vector2(0.0, 40.0)))
				var to := FacilityGen.to_world(s, Vector2.ZERO)
				look = atan2(at.x - to.x, at.y - to.y)
	return [Vector3(at.x, gen.height(at.x, at.y) + 0.2, at.y), look]
