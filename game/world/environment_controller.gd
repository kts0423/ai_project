## 낮/밤·날씨에 맞춰 해·하늘·안개·주변광과 비 효과를 바꾼다(표현만 담당, 게임 규칙 없음).
extends Node

@export var sun_path: NodePath
@export var environment_path: NodePath
## 비 입자 수(성능 설정으로 조절 가능)
@export var rain_amount := 1500
@export var update_interval := 0.1

var sun: DirectionalLight3D
var env: Environment
var sky_mat: ProceduralSkyMaterial
var rain: GPUParticles3D
var _left := 0.0
## 지하로 들어간 정도(0 = 땅 위, 1 = 바깥 빛이 전혀 없음)
var under := 0.0

## 카메라가 그리는 거리(m): 섬은 먼 산까지, 예전 월드는 안개 끝까지
const FAR_ISLAND := 3600.0
const FAR_NEAR := 400.0
const FAR_UNDER := 140.0
const UNDER_FOG := Color(0.012, 0.016, 0.02)
const UNDER_FOG_DENSITY := 0.02
## 지하의 바탕 빛: 하늘 대신 이 색을 써서 낮밤이 같다
const UNDER_AMBIENT := 0.09
const UNDER_AMBIENT_COLOR := Color(0.62, 0.72, 0.8)
const DAY_SKY_TOP := Color(0.32, 0.40, 0.52)
const DAY_SKY_HORIZON := Color(0.62, 0.62, 0.60)
## 맑은 날(날씨 light 1.0)은 파란 하늘. 흐릴수록 위의 회색으로 간다.
const CLEAR_SKY_TOP := Color(0.13, 0.31, 0.62)
const CLEAR_SKY_HORIZON := Color(0.62, 0.74, 0.84)
const CLEAR_FOG := Color(0.60, 0.70, 0.79)
const CLEAR_SUN := 1.3
const NIGHT_SKY_TOP := Color(0.02, 0.03, 0.06)
const NIGHT_SKY_HORIZON := Color(0.06, 0.07, 0.10)
const DAY_FOG := Color(0.55, 0.56, 0.56)
const DAY_FOG_ISLAND := Color(0.60, 0.65, 0.69)
const NIGHT_FOG := Color(0.05, 0.06, 0.08)
const SUN_COLOR := Color(1.0, 0.93, 0.83)
const MOON_COLOR := Color(0.55, 0.62, 0.85)


func _ready() -> void:
	sun = get_node(sun_path)
	var we: WorldEnvironment = get_node(environment_path)
	env = we.environment
	if env.sky != null and env.sky.sky_material is ProceduralSkyMaterial:
		sky_mat = env.sky.sky_material
	_build_rain()
	apply_now()


func _process(delta: float) -> void:
	_left -= delta
	if _left <= 0.0:
		_left = update_interval
		apply_now()
	if rain != null and rain.emitting:
		var cam := get_viewport().get_camera_3d()
		if cam != null:
			rain.global_position = cam.global_position + Vector3.UP * 8.0


func apply_now() -> void:
	var dark := WorldTime.darkness()
	var w := WorldTime.weather_cfg()
	var light_mul := float(w.get("light", 1.0))
	var cam := get_viewport().get_camera_3d()
	var gen := _gen()
	under = Underground.depth(gen, cam.global_position) if cam != null and gen != null else 0.0
	# 해: 6시 동쪽 지평선 → 12시 남중 → 18시 서쪽. 밤에는 달빛(같은 조명을 반대편에서 약하게)
	var t := (WorldTime.hour - 6.0) / 12.0
	var is_day := dark < 0.5
	var elev: float
	if is_day:
		elev = sin(clampf(t, 0.0, 1.0) * PI) * deg_to_rad(65.0) + deg_to_rad(8.0)
	else:
		elev = deg_to_rad(40.0)
	sun.rotation = Vector3(-elev, deg_to_rad(-30.0) + t * PI * 0.6, 0.0)
	sun.light_color = SUN_COLOR.lerp(MOON_COLOR, dark)
	var clear := clampf((light_mul - 0.7) / 0.3, 0.0, 1.0)
	sun.light_energy = lerpf(lerpf(1.0, CLEAR_SUN, clear), 0.2, dark) * light_mul * (1.0 - under)
	sun.shadow_enabled = dark < 0.85 and under < 1.0 and bool(Settings.get_value("shadows"))
	sun.visible = under < 1.0
	env.ambient_light_energy = lerpf(lerpf(0.6, 0.25, dark) * lerpf(1.0, light_mul, 0.5), UNDER_AMBIENT, under)
	env.ambient_light_color = UNDER_AMBIENT_COLOR
	env.ambient_light_sky_contribution = 1.0 - under
	env.background_energy_multiplier = 1.0 - under  # 하늘이 벽에 비치지 않게
	env.fog_density = lerpf(_fog_density(w) * lerpf(1.0, 1.3, dark), UNDER_FOG_DENSITY, under)
	if cam != null:
		cam.far = FAR_UNDER if under >= 1.0 else (FAR_ISLAND if _on_island() else FAR_NEAR)
	env.fog_sky_affect = 0.12 if _on_island() else 0.6
	env.fog_light_color = (DAY_FOG_ISLAND.lerp(CLEAR_FOG, clear) if _on_island() else DAY_FOG).lerp(NIGHT_FOG, dark) * lerpf(1.0, light_mul, 0.6)
	env.fog_light_color = env.fog_light_color.lerp(UNDER_FOG, under)
	if sky_mat != null:
		sky_mat.sky_top_color = DAY_SKY_TOP.lerp(CLEAR_SKY_TOP, clear).lerp(NIGHT_SKY_TOP, dark) * lerpf(1.0, light_mul, 0.5)
		sky_mat.sky_horizon_color = DAY_SKY_HORIZON.lerp(CLEAR_SKY_HORIZON, clear).lerp(NIGHT_SKY_HORIZON, dark) * lerpf(1.0, light_mul, 0.5)
		sky_mat.ground_horizon_color = sky_mat.sky_horizon_color
	Grass.material().set_shader_parameter("wind", lerpf(0.08, 0.34, WorldTime.wind_strength()))
	if rain != null:
		var wet := WorldTime.is_wet() and under <= 0.3
		rain.emitting = wet and rain_amount > 0
		if wet:
			rain.amount_ratio = 1.0 if WorldTime.weather == "storm" else 0.6


## 섬 월드는 먼 산이 보이도록 안개가 옅다(판 1·2는 청크가 끝나는 곳을 안개로 가려야 해서 짙음).
func _fog_density(w: Dictionary) -> float:
	var near := float(w.get("fog_density", 0.02))
	return float(w.get("fog_density_island", near)) if _on_island() else near


func _on_island() -> bool:
	var g := _gen()
	return g != null and g.island != null


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _build_rain() -> void:
	if rain_amount <= 0:
		return
	rain = GPUParticles3D.new()
	rain.name = "Rain"
	rain.amount = rain_amount
	rain.lifetime = 1.2
	rain.visibility_aabb = AABB(Vector3(-20, -20, -20), Vector3(40, 30, 40))
	rain.emitting = false
	var pm := ParticleProcessMaterial.new()
	pm.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	pm.emission_box_extents = Vector3(18, 1, 18)
	pm.direction = Vector3(0.1, -1, 0)
	pm.spread = 3.0
	pm.initial_velocity_min = 16.0
	pm.initial_velocity_max = 20.0
	pm.gravity = Vector3(0, -9.8, 0)
	rain.process_material = pm
	var mesh := QuadMesh.new()
	mesh.size = Vector2(0.02, 0.5)
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.albedo_color = Color(0.7, 0.75, 0.85, 0.35)
	mat.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y
	mesh.material = mat
	rain.draw_pass_1 = mesh
	add_child(rain)
