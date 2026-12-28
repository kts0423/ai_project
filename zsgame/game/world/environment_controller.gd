## 낮/밤·날씨에 맞춰 해·하늘·안개·주변광과 비 효과를 바꾼다(표현만 담당, 게임 규칙 없음).
extends Node

@export var sun_path: NodePath
@export var environment_path: NodePath
## 비 입자 수(성능 설정으로 조절 가능)
@export var rain_amount := 1500
@export var update_interval := 0.1

var sun: DirectionalLight3D
var env: Environment
var shade: CornerShade  # 구석 그늘(품질 높음)
var glow: SoftGlow  # 빛 번짐(품질 보통부터)
var sky_mat: ShaderMaterial
var rain: GPUParticles3D
var snow: GPUParticles3D
var sand: GPUParticles3D
var motes: GPUParticles3D  # 오염 지대에 떠다니는 것
var _left := 0.0
var _roof_left := 0.0
## 날씨가 바뀌거나 지역의 경계를 넘을 때 값이 서서히 따라간다(light, fog, haze, tint)
var _sky_now := {}
var _clouds := Vector2.ZERO
var _sky_values := {}  # 셰이더에 마지막으로 넣은 값
var _bake_dir := Vector3.ZERO  # 하늘빛을 구울 때 쓴 해
var _bake_light := Vector3.ZERO
## 해가 이만큼(도) 움직이면 하늘빛을 다시 굽는다
const BAKE_SUN_STEP := 3.0
## 카메라가 있는 곳의 독한 공기 0~1(서서히 따라감)
var toxic := 0.0
## 지하로 들어간 정도(0 = 땅 위, 1 = 바깥 빛이 전혀 없음)
var under := 0.0

## 카메라가 그리는 거리(m): 섬은 반대편 산까지(섬 반지름의 두 배 + 이 값), 예전 월드는 안개 끝까지
const FAR_ISLAND := 1000.0
const FAR_NEAR := 400.0
const FAR_UNDER := 140.0
## 날씨 값이 새 날씨로 옮겨 가는 데 걸리는 시간(초, 지수적으로 다가감)
const EASE_SEC := 2.5
## 지붕 밑에서는 이 거리(m) 안에 비와 눈을 그리지 않는다(방 안에 내리지 않게)
const ROOF_CLEAR := 5.0
const FALL_COLORS := {"rain": Color(0.7, 0.75, 0.85, 0.35), "snow": Color(0.93, 0.95, 0.98, 0.95), "sand": Color(0.80, 0.62, 0.40, 0.8)}
## 오염 지대의 안개: 빛깔, 가장 짙을 때의 짙기, 하늘을 가리는 정도, 땅에 깔린 짙은 층
const TOXIC_FOG := Color(0.50, 0.52, 0.27)
const TOXIC_DENSITY := 0.021
const TOXIC_HAZE := 0.72
const UNDER_FOG := Color(0.012, 0.016, 0.02)
const UNDER_FOG_DENSITY := 0.02
## 지하의 바탕 빛: 하늘 대신 이 색을 써서 낮밤이 같다
## 주변광의 절반만 하늘빛에서 받는다(다 받으면 지붕 밑 바닥까지 파랗게 물듦). 나머지는 아래 색.
const SKY_AMBIENT := 0.5
const DAY_AMBIENT_COLOR := Color(0.7, 0.7, 0.68)
## 밤에도 손전등 없이 발밑과 물건의 윤곽은 보이게 한다(화면 톤 변환과 대비가 아주 어두운 값을 0으로 깎으므로 넉넉히 준다)
const NIGHT_AMBIENT_COLOR := Color(0.36, 0.45, 0.62)
const NIGHT_AMBIENT := 1.8
const MOON_LIGHT := 0.5
const MOTE := Color(0.72, 0.74, 0.38, 0.55)
const UNDER_AMBIENT := 0.09
const UNDER_AMBIENT_COLOR := Color(0.62, 0.72, 0.8)
## 구석 그늘에서 물건이 빛을 되비추는 정도로 어림한 값
const SHADE_ALBEDO := 0.32
const SKY_SHADER := preload("res://game/world/sky.gdshader")
const CLOUDS := preload("res://assets/textures/sky/clouds.png")
const DAY_SKY_TOP := Color(0.40, 0.47, 0.56)
const DAY_SKY_HORIZON := Color(0.66, 0.68, 0.69)
## 맑은 날(날씨 light 1.0)은 파란 하늘. 흐릴수록 위의 회색으로 간다.
const CLEAR_SKY_TOP := Color(0.36, 0.57, 0.83)
const CLEAR_SKY_HORIZON := Color(0.84, 0.92, 0.98)
const CLEAR_FOG := Color(0.70, 0.79, 0.90)
const CLEAR_SUN := 2.1
const CLOUDY_SUN := 1.35
## 날씨가 맑을수록 구름이 적다(하늘을 덮는 정도)
const COVER_CLEAR := 0.42
const COVER_DULL := 0.95
## 구름이 흐르는 빠르기(무늬 한 장을 1로 볼 때 초당, 바람 0~1에 비례)
const CLOUD_SPEED := Vector2(0.00035, 0.0011)
const LOW_SKY_HORIZON := Color(0.95, 0.74, 0.55)
const NIGHT_SKY_TOP := Color(0.02, 0.03, 0.06)
const NIGHT_SKY_HORIZON := Color(0.06, 0.07, 0.10)
const DAY_FOG := Color(0.55, 0.56, 0.56)
const DAY_FOG_ISLAND := Color(0.60, 0.65, 0.69)
const NIGHT_FOG := Color(0.05, 0.06, 0.08)
const SUN_COLOR := Color(1.0, 0.91, 0.76)
## 해가 낮을 때(아침·저녁)의 색
const LOW_SUN_COLOR := Color(1.0, 0.68, 0.42)
const MOON_COLOR := Color(0.55, 0.62, 0.85)


func _ready() -> void:
	sun = get_node(sun_path)
	var we: WorldEnvironment = get_node(environment_path)
	env = we.environment
	shade = CornerShade.new()
	we.compositor = Compositor.new()
	glow = SoftGlow.new()
	glow.follow(env)
	we.compositor.compositor_effects = [shade, glow]
	sky_mat = ShaderMaterial.new()
	sky_mat.shader = SKY_SHADER
	sky_mat.set_shader_parameter("clouds", CLOUDS)
	env.sky.sky_material = sky_mat
	# 해를 하늘 셰이더의 조명에서 빼고 직접 넣는다: 조명으로 두면 해가 조금만 움직여도 하늘빛을 다시 구워, 게임 내내 굽게 된다
	sun.sky_mode = DirectionalLight3D.SKY_MODE_LIGHT_ONLY
	Settings.changed.connect(_apply_effects)
	_apply_effects()
	_build_rain()
	apply_now()


func _process(delta: float) -> void:
	var speed := lerpf(CLOUD_SPEED.x, CLOUD_SPEED.y, WorldTime.wind_strength())
	_clouds = (_clouds + Vector2(0.86, 0.5) * speed * delta).posmod(1.0)
	RenderingServer.global_shader_parameter_set("cloud_shift", _clouds)
	_left -= delta
	if _left <= 0.0:
		_left = update_interval
		apply_now(update_interval)
	_move_falling(delta)


## passed = 지난번 뒤로 흐른 시간. 주지 않으면 날씨 값을 바로 끝까지 옮긴다.
func apply_now(passed := INF) -> void:
	var dark := WorldTime.darkness()
	var w := WorldTime.here_cfg()
	_ease_weather(w, passed)
	var light_mul := snappedf(float(_sky_now["light"]), 0.02)  # 하늘빛을 너무 자주 다시 굽지 않게 계단으로
	var haze := float(_sky_now["haze"])
	var tint: Color = _sky_now["tint"]
	var cam := get_viewport().get_camera_3d()
	var gen := _gen()
	under = Underground.depth(gen, cam.global_position) if cam != null and gen != null else 0.0
	SurfaceMaterials.cave_material().set_shader_parameter("under", under)
	var air := ToxicAir.zone_at(get_tree(), gen, cam.global_position) if cam != null and gen != null and under < 1.0 else 0.0
	toxic = air if passed == INF else move_toward(lerpf(toxic, air, 1.0 - exp(-passed / EASE_SEC)), air, 0.0005)
	var thick := toxic * (0.75 + 0.25 * light_mul)
	haze = lerpf(haze, maxf(haze, TOXIC_HAZE), toxic)
	tint = tint.lerp(TOXIC_FOG, toxic)
	# 해: 6시 동쪽 지평선 → 12시 남중 → 18시 서쪽. 밤에는 달빛(같은 조명을 반대편에서 약하게)
	var t := (WorldTime.hour - 6.0) / 12.0
	var is_day := dark < 0.5
	var elev: float
	if is_day:
		elev = sin(clampf(t, 0.0, 1.0) * PI) * deg_to_rad(65.0) + deg_to_rad(8.0)
	else:
		elev = deg_to_rad(40.0)
	sun.rotation = Vector3(-elev, deg_to_rad(-30.0) + t * PI * 0.6, 0.0)
	var low := 1.0 - smoothstep(0.15, 0.62, sin(clampf(t, 0.0, 1.0) * PI))
	sun.light_color = SUN_COLOR.lerp(LOW_SUN_COLOR, low).lerp(MOON_COLOR, dark)
	var clear := clampf((light_mul - 0.7) / 0.3, 0.0, 1.0)
	sun.light_energy = lerpf(lerpf(CLOUDY_SUN, CLEAR_SUN, clear), MOON_LIGHT, dark) * light_mul * (1.0 - under)
	sun.shadow_enabled = dark < 0.85 and under < 1.0 and bool(Settings.get_value("shadows"))
	sun.visible = under < 1.0
	_set_sky_sun()
	_update_ground_shadows(elev)
	env.ambient_light_energy = lerpf(lerpf(0.6, NIGHT_AMBIENT, dark) * lerpf(1.0, light_mul, 0.5), UNDER_AMBIENT, under)
	env.ambient_light_color = DAY_AMBIENT_COLOR.lerp(NIGHT_AMBIENT_COLOR, dark).lerp(UNDER_AMBIENT_COLOR, under)
	env.ambient_light_sky_contribution = SKY_AMBIENT * (1.0 - under)
	# 해나 달이 비출 때만 밝은 점의 그늘을 옅게(지하·실내 등은 늘 진하게)
	shade.ambient = env.ambient_light_color.srgb_to_linear().get_luminance() * env.ambient_light_energy * SHADE_ALBEDO if sun.visible else 1000.0
	env.background_energy_multiplier = 1.0 - under  # 하늘이 벽에 비치지 않게
	env.fog_density = lerpf(float(_sky_now["fog"]) * lerpf(1.0, 1.3, dark) + TOXIC_DENSITY * thick, UNDER_FOG_DENSITY, under)
	if cam != null:
		cam.far = FAR_UNDER if under >= 1.0 else (_gen().island.radius * 2.0 + FAR_ISLAND if _on_island() else FAR_NEAR)
	env.fog_sky_affect = lerpf(0.12 if _on_island() else 0.6, 0.92, haze)
	_set_sky("fog_glow", env.fog_sun_scatter * env.fog_sky_affect / (1.0 - env.fog_sky_affect))
	env.fog_light_color = (DAY_FOG_ISLAND.lerp(CLEAR_FOG, clear) if _on_island() else DAY_FOG).lerp(NIGHT_FOG, dark) * lerpf(1.0, light_mul, 0.6)
	var veil := tint.lerp(tint * NIGHT_FOG * 2.0, dark) * lerpf(1.0, light_mul, 0.4)  # 눈보라·모래바람의 빛깔
	env.fog_light_color = env.fog_light_color.lerp(veil, haze)
	sun.light_energy *= 1.0 - 0.5 * haze
	env.fog_light_color = env.fog_light_color.lerp(UNDER_FOG, under)
	var dim := lerpf(1.0, light_mul, 0.5)
	var horizon := DAY_SKY_HORIZON.lerp(CLEAR_SKY_HORIZON, clear).lerp(LOW_SKY_HORIZON, low * 0.6).lerp(tint, haze * 0.8).lerp(NIGHT_SKY_HORIZON, dark) * dim
	_set_sky("top_color", DAY_SKY_TOP.lerp(CLEAR_SKY_TOP, clear).lerp(tint, haze * 0.6).lerp(NIGHT_SKY_TOP, dark) * dim)
	_set_sky("horizon_color", horizon)
	_set_sky("cloud_light", Color(1.0, 0.98, 0.95).lerp(Color(1.0, 0.80, 0.62), low * 0.7))
	_set_sky("cloud_energy", lerpf(1.0, 0.05, dark) * dim)
	_set_sky("cover", lerpf(COVER_DULL, COVER_CLEAR, clear))
	_set_sky("night", dark)
	Grass.material().set_shader_parameter("wind", lerpf(0.08, 0.34, WorldTime.wind_strength()))
	_choose_falling(w)
	if motes != null:
		motes.emitting = toxic > 0.12 and under <= 0.3
		motes.amount_ratio = clampf(toxic, 0.05, 1.0)
		var lit := lerpf(1.0, 0.16, dark)
		((motes.draw_pass_1 as QuadMesh).material as StandardMaterial3D).albedo_color = Color(MOTE.r * lit, MOTE.g * lit, MOTE.b * lit, MOTE.a)


## 날씨 값을 지금 날씨 쪽으로 옮긴다.
func _ease_weather(w: Dictionary, passed: float) -> void:
	var goal := {"light": float(w.get("light", 1.0)), "fog": _fog_density(w), "haze": float(w.get("haze", 0.0)), "tint": Color(str(w.get("tint", "#a0a8b0")))}
	if _sky_now.is_empty() or passed == INF:
		_sky_now = goal
		return
	var k := 1.0 - exp(-passed / EASE_SEC)
	if goal["haze"] <= 0.0:
		goal["tint"] = _sky_now["tint"]  # 걷히는 동안에는 빛깔을 그대로 두고 옅어지기만
	elif float(_sky_now["haze"]) < 0.02:
		_sky_now["tint"] = goal["tint"]
	for key: String in goal:
		var next: Variant = lerp(_sky_now[key], goal[key], k)
		if next is float and absf(float(next) - float(goal[key])) < 0.0002:
			next = goal[key]
		_sky_now[key] = next


## 내리는 것(비·눈·모래) 가운데 지금 날씨의 것만 켠다.
func _choose_falling(w: Dictionary) -> void:
	if rain == null:
		return
	var kind := str(w.get("falling", "rain" if bool(w.get("wet", false)) else "")) if under <= 0.3 else ""
	var hard := WorldTime.weather == "storm"
	var list := {"rain": rain, "snow": snow, "sand": sand}
	for id: String in list:
		(list[id] as GPUParticles3D).emitting = id == kind
	if kind.is_empty():
		return
	(list[kind] as GPUParticles3D).amount_ratio = 1.0 if hard else 0.6
	var shown: Color = FALL_COLORS[kind]
	var bright := lerpf(1.0, 0.16, WorldTime.darkness())  # 빛을 받지 않는 재질이라 밤에는 직접 어둡게
	(((list[kind] as GPUParticles3D).draw_pass_1 as QuadMesh).material as StandardMaterial3D).albedo_color = Color(shown.r * bright, shown.g * bright, shown.b * bright, shown.a)
	if kind != "rain":  # 눈과 모래는 바람을 탄다
		var pm: ParticleProcessMaterial = (list[kind] as GPUParticles3D).process_material
		var blow := WorldTime.wind_direction() * (WorldTime.wind_strength() * (7.0 if hard else 1.6) if kind == "snow" else 15.0)
		pm.direction = (blow + Vector3.DOWN * (1.5 if kind == "snow" else 0.4)).normalized()
		var speed := blow.length() + (1.5 if kind == "snow" else 0.0)
		pm.initial_velocity_min = speed * 0.8
		pm.initial_velocity_max = speed * 1.25


## 내리는 것은 늘 카메라 둘레에 있고, 지붕 밑에서는 가까운 것을 그리지 않는다.
func _move_falling(delta: float) -> void:
	if rain == null:
		return
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	_roof_left -= delta
	var look_up := _roof_left <= 0.0
	if look_up:
		_roof_left = 0.4
	if motes.emitting:
		motes.global_position = cam.global_position
	for e: Array in [[rain, 8.0], [snow, 3.0], [sand, 0.5]]:
		var p: GPUParticles3D = e[0]
		if not p.emitting:
			continue
		p.global_position = cam.global_position + Vector3.UP * float(e[1])
		if p != rain:  # 바람을 타고 오므로 불어오는 쪽에서 띄운다
			var v: ParticleProcessMaterial = p.process_material
			p.global_position -= Vector3(v.direction.x, 0, v.direction.z) * v.initial_velocity_min * p.lifetime * 0.45
		if look_up:
			var pl := Players.me()
			var near := ROOF_CLEAR if pl != null and pl.is_inside_tree() and pl.senses.is_sheltered() else (1.6 if p == sand else 0.5)
			var m: StandardMaterial3D = (p.draw_pass_1 as QuadMesh).material
			m.distance_fade_min_distance = near
			m.distance_fade_max_distance = near + 0.6


## 화면의 해는 늘 따라가고, 하늘빛을 굽는 해는 BAKE_SUN_STEP도 넘게 움직였거나 밝기가 달라졌을 때만 바꾼다.
func _set_sky_sun() -> void:
	var dir := sun.global_basis.z.normalized()
	var c := sun.light_color.srgb_to_linear() * (sun.light_energy if sun.visible else 0.0)
	var light := Vector3(c.r, c.g, c.b)
	RenderingServer.global_shader_parameter_set("sky_sun_dir", dir)
	RenderingServer.global_shader_parameter_set("sky_sun_light", light)
	if dir.angle_to(_bake_dir) > deg_to_rad(BAKE_SUN_STEP) or (light - _bake_light).abs().dot(Vector3.ONE) > 0.06:
		_bake_dir = dir
		_bake_light = light
		sky_mat.set_shader_parameter("bake_sun_dir", dir)
		sky_mat.set_shader_parameter("bake_sun_light", light)


## 땅이 던지는 그림자: 청크에서 가장 가파른 곳보다 해가 높으면 그 땅은 그림자를 만들 수 없으므로 그림자 그리기에서 뺀다.
func _update_ground_shadows(elev: float) -> void:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		var limit := tan(elev) * 0.9
		var cam := get_viewport().get_camera_3d()
		for c: Vector2i in cm.chunks:
			var chunk := cm.chunks[c] as TerrainChunk
			chunk.set_ground_shadow(limit)
			if cam != null:
				chunk.set_tree_shadow(cam.global_position)


## 바뀐 값만 넣는다: 하늘 재질이 바뀔 때마다 하늘빛(주변광·반사)을 다시 굽기 때문.
func _set_sky(key: String, value: Variant) -> void:
	var old: Variant = _sky_values.get(key)
	if old is Color:
		var o: Color = old
		var c: Color = value
		if absf(o.r - c.r) + absf(o.g - c.g) + absf(o.b - c.b) < 0.004:
			return
	elif old is float and absf(float(old) - float(value)) < 0.004:
		return
	_sky_values[key] = value
	sky_mat.set_shader_parameter(key, value)


## 설정 "effects"(0 끔 / 1 기본 / 2 높음): 빛 번짐, 구석 그늘, 그림자 거리, 땅과 벽의 울퉁불퉁한 빛.
func _apply_effects() -> void:
	var level := int(Settings.get_value("effects"))
	env.adjustment_brightness = float(Settings.get_value("brightness"))
	var own := RenderingServer.get_current_rendering_method() == "forward_plus"  # 직접 그리는 효과는 여기서만 된다
	glow.enabled = level >= 1 and own
	env.glow_enabled = level >= 1 and not own
	shade.enabled = level >= 2 and own
	sun.directional_shadow_max_distance = 90.0 if level >= 2 else 60.0
	# 그림자 지도를 네 겹 대신 두 겹만: 같은 물체를 겹마다 다시 그리는 일이 절반 가까이 준다(가까운 15m는 촘촘하게)
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS if level >= 2 else DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.directional_shadow_split_1 = 0.1 if level >= 2 else 0.25
	SurfaceMaterials.terrain_material().set_shader_parameter("relief", 0.0 if level == 0 else 0.9)
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		cm.horizon.set_relief(level >= 1)
	SurfaceMaterials.set_relief(level >= 1)


## 섬 월드는 먼 산이 보이도록 안개가 옅다(판 1·2는 청크가 끝나는 곳을 안개로 가려야 해서 짙음).
func _fog_density(w: Dictionary) -> float:
	var near := float(w.get("fog_density", 0.02))
	# 섬이 클수록 옅게: 섬 어디서나 비슷한 비율로 먼 산이 보인다(반지름 1300m 섬 기준 값)
	return float(w.get("fog_density_island", near)) * 1300.0 / _gen().island.radius if _on_island() else near


func _on_island() -> bool:
	var g := _gen()
	return g != null and g.island != null


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _build_rain() -> void:
	if rain_amount <= 0:
		return
	rain = _falling("Rain", rain_amount, 1.2, Vector3(18, 1, 18), Vector2(0.02, 0.5), FALL_COLORS["rain"], BaseMaterial3D.BILLBOARD_FIXED_Y)
	var pm: ParticleProcessMaterial = rain.process_material
	pm.direction = Vector3(0.1, -1, 0)
	pm.spread = 3.0
	pm.initial_velocity_min = 16.0
	pm.initial_velocity_max = 20.0
	pm.gravity = Vector3(0, -9.8, 0)
	# 눈송이: 천천히 흔들리며 내린다
	snow = _falling("Snow", rain_amount * 2, 4.5, Vector3(17, 7, 17), Vector2(0.07, 0.07), FALL_COLORS["snow"], BaseMaterial3D.BILLBOARD_ENABLED, true)
	pm = snow.process_material
	pm.spread = 12.0
	pm.gravity = Vector3.ZERO
	pm.scale_min = 0.6
	pm.scale_max = 1.5
	pm.turbulence_enabled = true
	pm.turbulence_noise_strength = 0.6
	pm.turbulence_noise_scale = 3.0
	pm.turbulence_influence_min = 0.02
	pm.turbulence_influence_max = 0.06
	# 모래: 땅 가까이를 빠르게 훑고 지나간다
	sand = _falling("Sand", rain_amount * 2, 1.6, Vector3(20, 4.5, 20), Vector2(0.032, 0.032), FALL_COLORS["sand"], BaseMaterial3D.BILLBOARD_ENABLED, true)
	pm = sand.process_material
	pm.spread = 7.0
	pm.gravity = Vector3(0, -0.6, 0)
	pm.scale_min = 0.5
	pm.scale_max = 1.6
	# 오염 지대: 느리게 떠도는 잿빛 녹색 티끌
	motes = _falling("Motes", 420, 7.0, Vector3(11, 4, 11), Vector2(0.034, 0.034), MOTE, BaseMaterial3D.BILLBOARD_ENABLED, true)
	pm = motes.process_material
	pm.direction = Vector3(0.8, 0.15, 0.4)
	pm.spread = 60.0
	pm.initial_velocity_min = 0.1
	pm.initial_velocity_max = 0.45
	pm.gravity = Vector3.ZERO
	pm.scale_min = 0.5
	pm.scale_max = 1.5


## 카메라 둘레의 상자 안에서 떨어지는 입자 하나(꺼진 채로 만든다).
func _falling(id: String, count: int, life: float, box: Vector3, size: Vector2, color: Color, billboard: BaseMaterial3D.BillboardMode, soft := false) -> GPUParticles3D:
	var p := GPUParticles3D.new()
	p.name = id
	p.amount = count
	p.lifetime = life
	p.preprocess = life * 0.6 if soft else 0.0
	p.visibility_aabb = AABB(Vector3(-45, -25, -45), Vector3(90, 45, 90))
	p.emitting = false
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var pm := ParticleProcessMaterial.new()
	pm.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	pm.emission_box_extents = box
	p.process_material = pm
	var mesh := QuadMesh.new()
	mesh.size = size
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.albedo_color = color
	mat.billboard_mode = billboard
	mat.billboard_keep_scale = true
	mat.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_ALPHA
	mat.distance_fade_min_distance = 0.5
	mat.distance_fade_max_distance = 1.1
	if soft:
		mat.albedo_texture = _soft_dot()
	mesh.material = mat
	p.draw_pass_1 = mesh
	add_child(p)
	return p


## 가장자리가 흐린 동그란 점(눈송이·모래알).
static func _soft_dot() -> GradientTexture2D:
	var g := Gradient.new()
	g.set_color(0, Color.WHITE)
	g.set_color(1, Color(1, 1, 1, 0))
	g.set_offset(0, 0.35)
	var t := GradientTexture2D.new()
	t.gradient = g
	t.width = 16
	t.height = 16
	t.fill = GradientTexture2D.FILL_RADIAL
	t.fill_from = Vector2(0.5, 0.5)
	t.fill_to = Vector2(1.0, 0.5)
	return t
