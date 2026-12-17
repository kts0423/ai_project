class_name Stage3D
extends Node3D
## 3D 사냥터: 기울어진 탑다운 카메라(대표 영웅·파티를 부드럽게 따라감), 그림자를 드리우는 태양광, 지역별 지면·소품·안개·환경 입자.
## 일반맵 = 넓은 들판 (가장자리를 숲·바위가 둘러쌈), 보스맵·레이드 = 둥근 투기장.
## 소품은 종류·구역별 MultiMesh로 묶어 그린다 (그리기 호출 수 절약).

const CAM_FOV := 30.0
const CAM_PITCH := 40.0
const CAM_DIST_FIELD := 21.0     # 일반맵: 좁은 사냥터 대부분이 한 화면에 보이도록 멀리서
const CAM_DIST_ARENA := 19.0
const CHUNK := 12.0            # 소품 묶음 구역 크기 (화면 밖 구역은 통째로 그리지 않음)

## 지역별 빛·안개·지면 색. sun_rot = (x, y) 도
const LOOK := {
	"meadow": {"sun": Color(1.0, 0.96, 0.86), "sun_e": 1.05, "sun_rot": Vector2(-52, -38), "amb": Color(0.72, 0.78, 0.98), "amb_e": 0.42,
		"fog": Color(0.70, 0.86, 0.96), "fog_d": 0.0072, "bg": Color(0.62, 0.82, 0.95),
		"side_a": Color(0.36, 0.64, 0.27), "side_b": Color(0.50, 0.76, 0.33), "side_c": Color(0.28, 0.52, 0.24),
		"path_a": Color(0.86, 0.74, 0.52), "path_b": Color(0.74, 0.60, 0.42), "shade": Color(0.52, 0.55, 0.78), "glow": Color(0, 0, 0), "glow_amt": 0.0, "fx": "petal"},
	"desert": {"sun": Color(1.0, 0.93, 0.8), "sun_e": 0.95, "sun_rot": Vector2(-56, -30), "amb": Color(0.9, 0.8, 0.75), "amb_e": 0.38,
		"fog": Color(0.95, 0.84, 0.68), "fog_d": 0.0075, "bg": Color(0.95, 0.84, 0.68),
		"side_a": Color(0.84, 0.64, 0.40), "side_b": Color(0.9, 0.72, 0.47), "side_c": Color(0.74, 0.54, 0.33),
		"path_a": Color(0.70, 0.50, 0.33), "path_b": Color(0.60, 0.42, 0.28), "shade": Color(0.66, 0.52, 0.62), "glow": Color(0, 0, 0), "glow_amt": 0.0, "fx": "sand"},
	"snow": {"sun": Color(0.92, 0.96, 1.0), "sun_e": 0.78, "sun_rot": Vector2(-48, -42), "amb": Color(0.66, 0.76, 1.0), "amb_e": 0.36,
		"fog": Color(0.84, 0.92, 1.0), "fog_d": 0.0099, "bg": Color(0.84, 0.92, 1.0),
		"side_a": Color(0.63, 0.70, 0.85), "side_b": Color(0.72, 0.78, 0.91), "side_c": Color(0.53, 0.61, 0.8),
		"path_a": Color(0.52, 0.58, 0.74), "path_b": Color(0.45, 0.5, 0.67), "shade": Color(0.56, 0.6, 0.86), "glow": Color(0, 0, 0), "glow_amt": 0.0, "fx": "snow"},
	"volcano": {"sun": Color(1.0, 0.8, 0.66), "sun_e": 1.05, "sun_rot": Vector2(-50, -32), "amb": Color(0.9, 0.62, 0.6), "amb_e": 0.55,
		"fog": Color(0.42, 0.16, 0.14), "fog_d": 0.0135, "bg": Color(0.3, 0.1, 0.1),
		"side_a": Color(0.26, 0.2, 0.22), "side_b": Color(0.34, 0.26, 0.27), "side_c": Color(0.18, 0.13, 0.15),
		"path_a": Color(0.44, 0.32, 0.30), "path_b": Color(0.34, 0.25, 0.24), "shade": Color(0.42, 0.3, 0.42), "glow": Color(1.0, 0.42, 0.08), "glow_amt": 3.0, "fx": "ember"},
	"void": {"sun": Color(0.9, 0.82, 1.0), "sun_e": 1.0, "sun_rot": Vector2(-55, -45), "amb": Color(0.7, 0.62, 0.95), "amb_e": 0.55,
		"fog": Color(0.22, 0.14, 0.36), "fog_d": 0.0135, "bg": Color(0.16, 0.1, 0.26),
		"side_a": Color(0.24, 0.2, 0.36), "side_b": Color(0.3, 0.25, 0.45), "side_c": Color(0.18, 0.15, 0.28),
		"path_a": Color(0.42, 0.36, 0.58), "path_b": Color(0.34, 0.28, 0.48), "shade": Color(0.4, 0.34, 0.62), "glow": Color(0.75, 0.4, 1.0), "glow_amt": 1.6, "fx": "mote"},
	"raid": {"sun": Color(0.95, 0.85, 1.0), "sun_e": 1.0, "sun_rot": Vector2(-60, -30), "amb": Color(0.68, 0.58, 0.9), "amb_e": 0.55,
		"fog": Color(0.16, 0.08, 0.24), "fog_d": 0.0158, "bg": Color(0.1, 0.05, 0.16),
		"side_a": Color(0.22, 0.2, 0.3), "side_b": Color(0.28, 0.25, 0.38), "side_c": Color(0.16, 0.14, 0.22),
		"path_a": Color(0.36, 0.33, 0.46), "path_b": Color(0.3, 0.27, 0.4), "shade": Color(0.38, 0.32, 0.56), "glow": Color(0.9, 0.35, 1.0), "glow_amt": 1.8, "fx": "mote"},
}

var cam: Camera3D
var sun: DirectionalLight3D
var env: Environment
var ground_mat: ShaderMaterial
var props_root: Node3D
var ambient: CPUParticles3D
var biome := ""
var map_sig := ""
var half := Vector2(16, 11)
var arena := false
var focus := Vector3.ZERO      # 카메라가 보는 지점 (부드럽게 따라감)
var focus_to := Vector3.ZERO
var dist := CAM_DIST_FIELD
var dist_to := CAM_DIST_FIELD
var shake := 0.0
var punch := 0.0
var punch_at := Vector3.ZERO
var _cam_basis: Basis
var _cam_dir: Vector3          # 보는 지점 → 카메라 방향 (단위 벡터)
var _prop_mat: ShaderMaterial
var _amb_off := Vector3(1.5, 2.8, -2.0)


func _ready() -> void:
	cam = Camera3D.new()
	cam.fov = CAM_FOV
	cam.near = 0.5
	cam.far = 70.0
	add_child(cam)
	var pr := deg_to_rad(CAM_PITCH)
	_cam_dir = Vector3(0, sin(pr), cos(pr))
	_cam_basis = Transform3D(Basis(), _cam_dir).looking_at(Vector3.ZERO, Vector3.UP).basis
	sun = DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.directional_shadow_max_distance = 45.0
	sun.shadow_bias = 0.04
	sun.shadow_normal_bias = 1.2
	sun.shadow_blur = 1.5
	add_child(sun)
	env = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.fog_enabled = true
	env.fog_sky_affect = 1.0
	env.glow_enabled = true
	env.glow_intensity = 0.55
	env.glow_strength = 1.0
	env.glow_bloom = 0.0
	env.glow_hdr_threshold = 1.3
	env.glow_blend_mode = Environment.GLOW_BLEND_MODE_ADDITIVE
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 3.0
	env.tonemap_exposure = 1.1
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.18
	env.adjustment_contrast = 1.04
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	# 지면: 가장 넓은 맵 + 카메라가 비추는 바깥까지 덮는다
	var ground := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(76, 60)
	pm.subdivide_width = 10
	pm.subdivide_depth = 8
	ground.mesh = pm
	ground.position = Vector3(0, 0, -3)
	ground_mat = ShaderMaterial.new()
	ground_mat.shader = load("res://assets/shaders/ground.gdshader")
	ground_mat.set_shader_parameter("noise", load("res://assets/art3d/noise.png"))
	ground.material_override = ground_mat
	ground.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(ground)
	props_root = Node3D.new()
	add_child(props_root)
	_prop_mat = CharModels.prop_material()
	_apply_camera()


## 지역 분위기 (빛·안개·지면 색·환경 입자)
func set_biome(key: String) -> void:
	if key == biome:
		return
	biome = key
	var L: Dictionary = LOOK.get(key, LOOK.meadow)
	sun.light_color = L.sun
	sun.light_energy = L.sun_e
	sun.rotation_degrees = Vector3(L.sun_rot.x, L.sun_rot.y, 0)
	env.background_color = L.bg
	env.ambient_light_color = L.amb
	env.ambient_light_energy = L.amb_e
	env.fog_light_color = L.fog
	env.fog_density = L.fog_d
	for p in ["side_a", "side_b", "side_c", "path_a", "path_b", "shade"]:
		ground_mat.set_shader_parameter(p, L[p])
	ground_mat.set_shader_parameter("glow_col", L.glow)
	ground_mat.set_shader_parameter("glow_amt", L.glow_amt)
	_build_ambient(L.fx)


## 맵 무대 구성: key = 지역(또는 raid), h = 이동 가능 범위 반폭, is_arena = 둥근 투기장 여부
func build_map(key: String, h: Vector2, is_arena: bool) -> void:
	set_biome(key)
	var sig := "%s|%s|%s" % [key, h, is_arena]
	if sig == map_sig:
		return
	map_sig = sig
	half = h
	arena = is_arena
	dist_to = CAM_DIST_ARENA if arena else CAM_DIST_FIELD
	dist = dist_to
	ground_mat.set_shader_parameter("mode", 2 if arena else 1)
	ground_mat.set_shader_parameter("bounds", half)
	ground_mat.set_shader_parameter("arena_r", half + Vector2(1.2, 1.2))
	_build_props(key)


## 소품 배치 (맵마다 같은 배치가 나오도록 고정 시드).
## 먼 쪽(화면 위)·양옆 = 키 큰 소품 여러 줄로 경계를 만들고, 카메라 쪽(화면 아래) = 영웅을 가리지 않게 낮은 소품만.
func _build_props(key: String) -> void:
	for c in props_root.get_children():
		c.queue_free()
	var pools := {"back": [], "front": [], "lane": []}
	for e in Props3D.SETS.get(key, Props3D.SETS.meadow):
		pools[e[4]].append(e)
	var rng := RandomNumberGenerator.new()
	rng.seed = hash(map_sig)
	var groups := {}
	var hx := half.x
	var hz := half.y
	if not arena:
		for row in 6:   # 먼 쪽 숲 (카메라가 먼 쪽 끝까지 따라가도 화면 위쪽이 비지 않게 여러 줄)
			var z0 := -hz - 1.4 - row * 2.2
			var span := 2.0 * hx + 14.0 + row * 2.0
			var n := int(span / (1.75 + mini(row, 3) * 0.25))
			for i in n:
				var x := -span / 2.0 + (i + rng.randf_range(0.1, 0.9)) / n * span
				_scatter(groups, rng, pools.back, Vector3(x, 0, z0 + rng.randf_range(-0.8, 0.8)), 1.0 + mini(row, 3) * 0.18, row < 3)
		for side in [-1.0, 1.0]:   # 양옆
			for row in 3:
				var x0: float = side * (hx + 1.4 + row * 2.1)
				var n := int((2.0 * hz + 4.0) / 1.8)
				for i in n:
					var z := -hz - 1.5 + (i + rng.randf_range(0.1, 0.9)) / n * (2.0 * hz + 4.5)
					var low := z > hz - 3.5
					_scatter(groups, rng, pools.front if low else pools.back, Vector3(x0 + rng.randf_range(-0.7, 0.7), 0, z),
						(1.5 if low else 1.0 + row * 0.15), not low)
		for row in 2:   # 카메라 쪽: 낮은 덤불·돌
			var z1 := hz + 1.0 + row * 1.7
			var span2 := 2.0 * hx + 8.0
			var n2 := int(span2 / 1.5)
			for i in n2:
				var x2 := -span2 / 2.0 + (i + rng.randf_range(0.1, 0.9)) / n2 * span2
				_scatter(groups, rng, pools.front, Vector3(x2, 0, z1 + rng.randf_range(-0.5, 0.5)), 1.4 + row * 0.3, false)
		var n_in := int(4.0 * hx * hz / 13.0)   # 안쪽: 밟고 지나가도 어색하지 않은 풀·꽃·잔돌
		for i in n_in:
			var p := Vector3(rng.randf_range(-hx + 0.3, hx - 0.3), 0, rng.randf_range(-hz + 0.3, hz - 0.3))
			_scatter(groups, rng, pools.lane if rng.randf() < 0.65 else pools.front, p, 0.9, false)
	else:
		var ra := half + Vector2(1.9, 1.7)
		for row in 3:   # 투기장 둘레
			var rr := ra + Vector2(row * 2.1, row * 1.8)
			var n3 := int(PI * (rr.x + rr.y) / (1.6 + row * 0.2))
			for i in n3:
				var a := (i + rng.randf_range(0.2, 0.8)) / n3 * TAU
				var p2 := Vector3(cos(a) * rr.x, 0, sin(a) * rr.y)
				var near := p2.z > 0.8
				_scatter(groups, rng, pools.front if near else pools.back, p2, (1.3 + row * 0.25) if near else (1.0 + row * 0.18), not near)
		var n4 := 26   # 바닥 가장자리 잔돌
		for i in n4:
			var a2 := rng.randf() * TAU
			var e := rng.randf_range(0.82, 1.08)
			_scatter(groups, rng, pools.lane, Vector3(cos(a2) * (half.x + 1.2) * e, 0, sin(a2) * (half.y + 1.2) * e), 0.9, false)
	for gk in groups:
		var g: Dictionary = groups[gk]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = Props3D.mesh(g.kind)
		mm.instance_count = g.xf.size()
		for i in g.xf.size():
			mm.set_instance_transform(i, g.xf[i])
		var mmi := MultiMeshInstance3D.new()
		mmi.multimesh = mm
		mmi.material_override = _prop_mat
		mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if g.shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		props_root.add_child(mmi)


## 구역 목록에서 가중치로 소품 하나를 골라 묶음에 추가
func _scatter(groups: Dictionary, rng: RandomNumberGenerator, pool: Array, pos: Vector3, mul: float, shadow: bool) -> void:
	if pool.is_empty():
		return
	var total := 0.0
	for e in pool:
		total += float(e[1])
	var r := rng.randf() * total
	var pick: Array = pool[0]
	for e in pool:
		r -= float(e[1])
		if r <= 0.0:
			pick = e
			break
	var s := rng.randf_range(pick[2], pick[3]) * mul
	var xf := Transform3D(Basis(Vector3.UP, rng.randf() * TAU).scaled(Vector3.ONE * s), pos)
	var gk := "%s|%d|%d|%d" % [pick[0], floori(pos.x / CHUNK), floori(pos.z / CHUNK), int(shadow)]
	if not groups.has(gk):
		groups[gk] = {"kind": pick[0], "shadow": shadow, "xf": []}
	groups[gk].xf.append(xf)


func _build_ambient(kind: String) -> void:
	if ambient != null:
		ambient.queue_free()
	var p := CPUParticles3D.new()
	p.amount = 40
	p.lifetime = 6.0
	p.preprocess = 6.0
	p.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
	p.emission_box_extents = Vector3(10, 2.5, 7)
	_amb_off = Vector3(1.5, 2.8, -2.0)
	var q := QuadMesh.new()
	q.size = Vector2(0.12, 0.12)
	p.mesh = q
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	m.vertex_color_use_as_albedo = true
	m.albedo_texture = FxKit.dot()
	m.no_depth_test = false
	m.disable_fog = true
	p.material_override = m
	p.direction = Vector3(-1, -0.3, 0)
	p.spread = 25.0
	p.gravity = Vector3.ZERO
	p.initial_velocity_min = 0.2
	p.initial_velocity_max = 0.6
	p.scale_amount_min = 0.6
	p.scale_amount_max = 1.4
	var grad := Gradient.new()
	match kind:
		"snow":
			p.amount = 60
			q.size = Vector2(0.07, 0.07)
			p.direction = Vector3(-0.4, -1, 0)
			p.initial_velocity_min = 0.5
			p.initial_velocity_max = 1.0
			m.blend_mode = BaseMaterial3D.BLEND_MODE_MIX
			grad.offsets = PackedFloat32Array([0.0, 0.15, 1.0])
			grad.colors = PackedColorArray([Color(1, 1, 1, 0), Color(1, 1, 1, 0.95), Color(1, 1, 1, 0)])
		"ember":
			p.amount = 64
			p.direction = Vector3(-0.3, 1, 0)
			p.initial_velocity_min = 0.4
			p.initial_velocity_max = 1.1
			_amb_off.y = 1.5
			grad.offsets = PackedFloat32Array([0.0, 0.2, 1.0])
			grad.colors = PackedColorArray([Color(1, 0.7, 0.2, 0), Color(1, 0.55, 0.15, 1), Color(1, 0.2, 0.05, 0)])
			p.scale_amount_max = 1.0
		"sand":
			p.amount = 44
			p.direction = Vector3(-1, 0.05, 0)
			p.initial_velocity_min = 1.2
			p.initial_velocity_max = 2.2
			_amb_off.y = 1.2
			m.blend_mode = BaseMaterial3D.BLEND_MODE_MIX
			grad.offsets = PackedFloat32Array([0.0, 0.3, 1.0])
			grad.colors = PackedColorArray([Color(1, 0.9, 0.7, 0), Color(1, 0.92, 0.75, 0.22), Color(1, 0.9, 0.7, 0)])
		"mote":
			p.amount = 48
			p.direction = Vector3(0, 1, 0)
			grad.offsets = PackedFloat32Array([0.0, 0.4, 1.0])
			grad.colors = PackedColorArray([Color(0.8, 0.5, 1, 0), Color(0.85, 0.6, 1, 0.9), Color(0.6, 0.4, 1, 0)])
		_:   # 꽃잎·반딧불
			p.amount = 34
			p.direction = Vector3(-1, -0.2, 0.2)
			grad.offsets = PackedFloat32Array([0.0, 0.3, 1.0])
			grad.colors = PackedColorArray([Color(1, 1, 0.8, 0), Color(1, 0.95, 0.75, 0.8), Color(1, 0.9, 0.7, 0)])
	p.color_ramp = grad
	p.position = focus + _amb_off
	add_child(p)
	ambient = p


## 카메라가 따라갈 지점. 맵 밖을 너무 많이 비추지 않게 범위를 제한한다. snap = 즉시 이동.
func set_follow(p: Vector3, snap := false) -> void:
	# 일반맵: 좌우는 가운데 가까이에서만 움직이고(사냥터 대부분이 화면 안), 앞뒤는 영웅을 끝까지 따라간다
	# (먼 쪽 끝에서도 영웅·머리 위 글자가 위쪽 UI에 가리지 않게)
	var mx := maxf(0.0, half.x - (4.5 if arena else 6.0))
	var z_far := half.y - 2.5 if arena else half.y + 0.6
	var z_near := half.y - (2.5 if arena else 4.0)
	focus_to = Vector3(clampf(p.x, -mx, mx), 0.0, clampf(p.z, -maxf(0.0, z_far), maxf(0.0, z_near)))
	if snap:
		focus = focus_to
		dist = dist_to


func _apply_camera() -> void:
	var xf := Transform3D(_cam_basis, focus + Vector3(0, 0.55, 0) + _cam_dir * dist)
	if punch > 0.0:
		var to := (punch_at - xf.origin).normalized()
		xf.origin += to * punch * 1.1
	if shake > 0.0:
		var a := shake * 0.55
		xf.origin += xf.basis.x * randf_range(-a, a) + xf.basis.y * randf_range(-a, a)
	cam.transform = xf


func update_camera(dt: float) -> void:
	shake = maxf(0.0, shake - dt)
	punch = maxf(0.0, punch - dt * 2.2)
	var k := 1.0 - exp(-dt * 5.0)
	focus = focus.lerp(focus_to, k)
	dist = lerpf(dist, dist_to, k)
	_apply_camera()
	if ambient != null:
		ambient.position = focus + _amb_off


## 화면 흔들기 / 순간 줌인
func kick(sh: float, pu := 0.0, at := Vector3.INF) -> void:
	shake = maxf(shake, sh)
	if pu > punch:
		punch = pu
		punch_at = at if at != Vector3.INF else focus + Vector3(0, 0.8, 0)
