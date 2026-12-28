## 입자 효과(autoload "Fx"): 피·파편·먼지·폭발. 모든 렌더러에서 돌도록 CPUParticles3D를 쓴다.
## 종류마다 몇 개씩 재사용하고(모두 쓰는 중이면 가장 오래된 것을 다시 씀), 카메라에서 멀면 만들지 않는다.
extends Node

const MAX_DISTANCE := 60.0
const POOL_PER_KIND := 6

## 튀는 조각의 그림(tools/art/make_bits.py): 줄마다 모양 네 가지. 입자마다 하나를 골라 돌리며 날린다.
const BITS := preload("res://assets/textures/fx/bits.png")
const SHAPES := {"splat": 0, "shard": 1, "splinter": 2, "leaf": 3}

## amount, lifetime, color, speed[min,max], spread(도), gravity, size, unshaded, shape(SHAPES. 없으면 작은 불티)
const KINDS := {
	"blood": {"amount": 16, "lifetime": 0.45, "color": Color(0.13, 0.008, 0.006), "speed": [1.5, 3.5], "spread": 55.0, "gravity": -9.8, "size": 0.2, "shape": "splat"},
	"chips_wood": {"amount": 10, "lifetime": 0.6, "color": Color(0.55, 0.38, 0.2), "speed": [2.0, 4.0], "spread": 60.0, "gravity": -9.8, "size": 0.13, "shape": "splinter"},
	"chips_stone": {"amount": 10, "lifetime": 0.5, "color": Color(0.55, 0.55, 0.52), "speed": [2.0, 4.5], "spread": 60.0, "gravity": -9.8, "size": 0.09, "shape": "shard"},
	"chips_iron": {"amount": 11, "lifetime": 0.5, "color": Color(0.6, 0.38, 0.26), "speed": [2.0, 4.5], "spread": 60.0, "gravity": -9.8, "size": 0.09, "shape": "shard"},
	"chips_copper": {"amount": 11, "lifetime": 0.5, "color": Color(0.36, 0.68, 0.56), "speed": [2.0, 4.5], "spread": 60.0, "gravity": -9.8, "size": 0.09, "shape": "shard"},
	"chips_sulfur": {"amount": 11, "lifetime": 0.5, "color": Color(0.88, 0.76, 0.28), "speed": [2.0, 4.5], "spread": 60.0, "gravity": -9.8, "size": 0.09, "shape": "shard"},
	"chips_metal": {"amount": 8, "lifetime": 0.4, "color": Color(1.0, 0.8, 0.4), "speed": [3.0, 6.0], "spread": 70.0, "gravity": -9.8, "size": 0.03, "unshaded": true},
	"spark": {"amount": 14, "lifetime": 0.28, "color": Color(0.62, 0.82, 1.0), "speed": [2.0, 6.0], "spread": 180.0, "gravity": -6.0, "size": 0.035, "unshaded": true},
	"leaves": {"amount": 10, "lifetime": 0.9, "color": Color(0.24, 0.38, 0.2), "speed": [0.8, 2.0], "spread": 80.0, "gravity": -2.0, "size": 0.12, "shape": "leaf"},
	"dust": {"amount": 16, "lifetime": 1.3, "color": Color(0.62, 0.57, 0.5, 0.34), "speed": [0.6, 2.2], "spread": 85.0, "gravity": 0.15, "size": 0.9, "soft": true, "damping": 1.6},
	"snow_puff": {"amount": 14, "lifetime": 1.1, "color": Color(0.93, 0.96, 1.0, 0.5), "speed": [0.8, 2.6], "spread": 70.0, "gravity": -1.6, "size": 0.55, "soft": true, "damping": 1.6},
	"debris": {"amount": 24, "lifetime": 1.0, "color": Color(0.45, 0.4, 0.35), "speed": [2.0, 5.0], "spread": 70.0, "gravity": -9.8, "size": 0.2, "shape": "shard"},
	"explosion": {"amount": 34, "lifetime": 0.55, "color": Color(1.0, 0.62, 0.2, 0.95), "speed": [2.0, 9.0], "spread": 180.0, "gravity": 3.0, "size": 1.7, "unshaded": true, "soft": true, "damping": 9.0, "fire": true},
	"embers": {"amount": 36, "lifetime": 1.1, "color": Color(1.0, 0.66, 0.25), "speed": [5.0, 15.0], "spread": 80.0, "gravity": -9.8, "size": 0.05, "unshaded": true},
	"muzzle": {"amount": 8, "lifetime": 0.07, "color": Color(1.0, 0.8, 0.4), "speed": [2.0, 5.0], "spread": 18.0, "gravity": 0.0, "size": 0.05, "unshaded": true},
	"impact": {"amount": 6, "lifetime": 0.35, "color": Color(0.55, 0.5, 0.45, 0.8), "speed": [0.8, 2.2], "spread": 40.0, "gravity": -3.0, "size": 0.07, "shape": "shard"},
	"acid": {"amount": 16, "lifetime": 0.55, "color": Color(0.5, 0.9, 0.12, 0.9), "speed": [1.5, 4.0], "spread": 65.0, "gravity": -9.8, "size": 0.2, "unshaded": true, "shape": "splat"},
	"splash": {"amount": 12, "lifetime": 0.55, "color": Color(0.86, 0.93, 0.96, 0.6), "speed": [1.0, 3.0], "spread": 35.0, "gravity": -9.8, "size": 0.2, "shape": "splat"},
	"rotor_dust": {"amount": 9, "lifetime": 1.2, "color": Color(0.62, 0.55, 0.45, 0.22), "speed": [5.0, 9.0], "spread": 28.0, "gravity": 0.5, "size": 1.3, "soft": true, "damping": 4.0},
	"rotor_snow": {"amount": 10, "lifetime": 1.1, "color": Color(0.94, 0.97, 1.0, 0.34), "speed": [5.0, 9.0], "spread": 28.0, "gravity": 0.2, "size": 1.2, "soft": true, "damping": 4.0},
	"rotor_spray": {"amount": 10, "lifetime": 0.9, "color": Color(0.88, 0.94, 0.97, 0.3), "speed": [5.0, 8.0], "spread": 26.0, "gravity": -1.0, "size": 0.9, "soft": true, "damping": 3.5},
	"smoulder": {"amount": 7, "lifetime": 1.0, "color": Color(0.3, 0.28, 0.27, 0.4), "speed": [0.4, 1.2], "spread": 40.0, "gravity": 0.8, "size": 0.5, "soft": true, "damping": 1.0},
	"smoke": {"amount": 22, "lifetime": 2.6, "color": Color(0.17, 0.16, 0.15, 0.55), "speed": [0.8, 3.4], "spread": 75.0, "gravity": 0.9, "size": 2.1, "soft": true, "damping": 1.8},
}

## 시험용: 종류별 실제로 만든 횟수, 거리 때문에 건너뛴 횟수
var burst_count: Dictionary = {}
var skipped_count: Dictionary = {}
var enabled := true

var _pools: Dictionary = {}
var _next: Dictionary = {}


func _ready() -> void:
	for kind: String in KINDS:
		var list: Array[CPUParticles3D] = []
		for i in POOL_PER_KIND:
			var p := _make(KINDS[kind])
			add_child(p)
			list.append(p)
		_pools[kind] = list
		_next[kind] = 0


func _make(k: Dictionary) -> CPUParticles3D:
	var p := CPUParticles3D.new()
	p.emitting = false
	p.one_shot = true
	p.explosiveness = 0.9
	p.amount = int(k["amount"])
	p.lifetime = float(k["lifetime"])
	p.direction = Vector3.UP
	p.spread = float(k["spread"])
	p.initial_velocity_min = float(k["speed"][0])
	p.initial_velocity_max = float(k["speed"][1])
	p.gravity = Vector3(0, float(k["gravity"]), 0)
	p.scale_amount_min = 0.6
	p.scale_amount_max = 1.2
	p.color = k["color"]
	var fade := Gradient.new()
	fade.set_color(0, Color(1, 1, 1, 1))
	fade.set_color(1, Color(1, 1, 1, 0))
	if bool(k.get("fire", false)):  # 흰 노랑 → 주황 → 어두운 붉은 연기
		fade.set_color(0, Color(1.0, 1.0, 0.8, 1))
		fade.add_point(0.35, Color(1.0, 0.75, 0.5, 0.9))
		fade.add_point(0.7, Color(0.45, 0.22, 0.14, 0.5))
		fade.set_color(fade.get_point_count() - 1, Color(0.2, 0.12, 0.1, 0))
	elif k.has("shape"):  # 조각은 떨어질 때까지 또렷하다가 사라진다
		fade.add_point(0.65, Color(1, 1, 1, 1))
	p.color_ramp = fade
	var s := float(k["size"])
	var soft := bool(k.get("soft", false))
	var mat := StandardMaterial3D.new()
	var mesh: PrimitiveMesh
	if soft:  # 연기·먼지·불길: 늘 카메라를 보는 부드러운 점
		mesh = QuadMesh.new()
		(mesh as QuadMesh).size = Vector2(s, s)
		mat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		mat.billboard_keep_scale = true
		mat.albedo_texture = soft_dot()
		p.damping_min = float(k.get("damping", 0.0)) * 0.7
		p.damping_max = float(k.get("damping", 0.0))
		p.angle_max = 360.0
		var grow := Curve.new()
		grow.max_value = 1.5
		grow.add_point(Vector2(0, 0.35))
		grow.add_point(Vector2(0.35, 1.0))
		grow.add_point(Vector2(1, 1.4))
		p.scale_amount_curve = grow
	else:
		mesh = QuadMesh.new()
		mat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		mat.billboard_keep_scale = true
		if k.has("shape"):
			mat.albedo_texture = BITS
			mat.particles_anim_h_frames = 4
			mat.particles_anim_v_frames = SHAPES.size()
			var row := float(SHAPES[k["shape"]]) / SHAPES.size()
			p.anim_offset_min = row + 0.001
			p.anim_offset_max = row + 1.0 / SHAPES.size() - 0.001
			p.angle_max = 360.0
			p.angular_velocity_min = -320.0
			p.angular_velocity_max = 320.0
		else:  # 불티: 둥근 빛점
			s *= 1.6
			mat.albedo_texture = soft_dot()
		(mesh as QuadMesh).size = Vector2(s, s)
	mat.vertex_color_use_as_albedo = true
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	if bool(k.get("unshaded", false)):
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.disable_fog = true  # 불꽃은 안개에 묻히지 않게
	mesh.material = mat
	p.mesh = mesh
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.local_coords = false
	return p


## 늘 카메라를 보는 부드러운 점(굴뚝 연기처럼 계속 나오는 입자용). 색은 입자 색을 쓴다.
static func puff_mesh(size: float) -> QuadMesh:
	var mesh := QuadMesh.new()
	mesh.size = Vector2(size, size)
	var mat := StandardMaterial3D.new()
	mat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	mat.billboard_keep_scale = true
	mat.albedo_texture = soft_dot()
	mat.vertex_color_use_as_albedo = true
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mesh.material = mat
	return mesh


static var _dot: GradientTexture2D

static func soft_dot() -> GradientTexture2D:
	if _dot == null:
		var g := Gradient.new()
		g.set_color(0, Color(1, 1, 1, 1))
		g.add_point(0.45, Color(1, 1, 1, 0.55))
		g.set_color(g.get_point_count() - 1, Color(1, 1, 1, 0))
		_dot = GradientTexture2D.new()
		_dot.gradient = g
		_dot.fill = GradientTexture2D.FILL_RADIAL
		_dot.fill_from = Vector2(0.5, 0.5)
		_dot.fill_to = Vector2(1.0, 0.5)
		_dot.width = 64
		_dot.height = 64
	return _dot


func _camera_pos() -> Variant:
	var vp := get_viewport()
	var cam := vp.get_camera_3d() if vp != null else null
	return cam.global_position if cam != null else null


## 한 번 터지는 효과. normal 방향으로 퍼진다. 만든 입자 노드(건너뛰면 null).
func burst(kind: String, pos: Vector3, normal := Vector3.UP) -> CPUParticles3D:
	if not enabled or not _pools.has(kind):
		if not _pools.has(kind):
			push_warning("Fx: 모르는 효과 %s" % kind)
		return null
	var cp: Variant = _camera_pos()
	if cp != null and (cp as Vector3).distance_to(pos) > MAX_DISTANCE:
		skipped_count[kind] = int(skipped_count.get(kind, 0)) + 1
		return null
	var list: Array = _pools[kind]
	var p: CPUParticles3D = null
	for i in list.size():
		var k: int = (int(_next[kind]) + i) % list.size()
		if not list[k].emitting:
			p = list[k]
			_next[kind] = (k + 1) % list.size()
			break
	if p == null:
		p = list[_next[kind]]
		_next[kind] = (int(_next[kind]) + 1) % list.size()
	p.global_position = pos
	p.direction = normal.normalized() if normal.length() > 0.01 else Vector3.UP
	p.restart()
	p.emitting = true
	burst_count[kind] = int(burst_count.get(kind, 0)) + 1
	return p


const TRACERS := 10
const TRACER_SEC := 0.06
const TRACER_LEN := 9.0
var tracer_count := 0
var _tracers: Array[MeshInstance3D] = []


## 총알이 지나간 짧은 빛줄기. 길을 따라 아무 곳에나 한 토막만 보인다.
func tracer(from: Vector3, to: Vector3) -> void:
	var len := from.distance_to(to)
	if not enabled or len < 2.0:
		return
	var i := tracer_count % TRACERS
	tracer_count += 1
	if _tracers.size() <= i:
		var made := MeshInstance3D.new()
		var box := BoxMesh.new()
		box.size = Vector3(0.018, 0.018, 1.0)
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.albedo_color = Color(1.0, 0.86, 0.5, 0.75)
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		box.material = m
		made.mesh = box
		made.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(made)
		_tracers.append(made)
	var t := _tracers[i]
	var dir := (to - from) / len
	var part := minf(TRACER_LEN, len)
	var mid := from + dir * (part * 0.5 + randf() * (len - part))
	t.global_transform = Transform3D(Basis.looking_at(dir, Vector3.UP if absf(dir.y) < 0.99 else Vector3.RIGHT).scaled_local(Vector3(1, 1, part)), mid)
	t.visible = true
	get_tree().create_timer(TRACER_SEC).timeout.connect(t.hide)


func pool_size(kind: String) -> int:
	return (_pools.get(kind, []) as Array).size()


## 구조 신호탄(최종 목표): 땅에 꽂힌 붉은 불꽃과 높이 오르는 붉은 연기 기둥, 붉은 빛. parent 아래에 만들어 돌려준다(지울 때 queue_free).
func signal_flare(parent: Node, pos: Vector3) -> Node3D:
	var root := Node3D.new()
	root.name = "SignalFlare"
	parent.add_child(root)
	root.global_position = pos
	var stick := MeshInstance3D.new()
	var cyl := CylinderMesh.new()
	cyl.top_radius = 0.04
	cyl.bottom_radius = 0.04
	cyl.height = 0.5
	cyl.radial_segments = 8
	cyl.rings = 1
	stick.mesh = cyl
	stick.position = Vector3(0, 0.25, 0)
	var sm := StandardMaterial3D.new()
	sm.albedo_color = Color(0.75, 0.12, 0.1)
	stick.material_override = sm
	root.add_child(stick)
	var glow := CPUParticles3D.new()
	glow.name = "Flame"
	glow.amount = 16
	glow.lifetime = 0.35
	glow.direction = Vector3.UP
	glow.spread = 25.0
	glow.initial_velocity_min = 0.6
	glow.initial_velocity_max = 1.4
	glow.gravity = Vector3.ZERO
	glow.color = Color(1.0, 0.25, 0.15)
	glow.mesh = puff_mesh(0.3)
	var fire: StandardMaterial3D = glow.mesh.material
	fire.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fire.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	fire.disable_fog = true
	glow.position = Vector3(0, 0.55, 0)
	glow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	root.add_child(glow)
	var smoke := CPUParticles3D.new()
	smoke.name = "Smoke"
	smoke.amount = 60
	smoke.lifetime = 7.0
	smoke.direction = Vector3.UP
	smoke.spread = 8.0
	smoke.initial_velocity_min = 2.5
	smoke.initial_velocity_max = 3.5
	smoke.gravity = Vector3(0.25, 0.4, 0)  # 살짝 바람에 기울어 오르는 기둥
	smoke.scale_amount_min = 1.0
	smoke.scale_amount_max = 2.2
	var grow := Curve.new()
	grow.add_point(Vector2(0.0, 0.4))
	grow.add_point(Vector2(1.0, 1.0))
	smoke.scale_amount_curve = grow
	var fade := Gradient.new()
	fade.set_color(0, Color(0.85, 0.2, 0.15, 0.85))
	fade.set_color(1, Color(0.6, 0.35, 0.32, 0.0))
	smoke.color_ramp = fade
	smoke.mesh = puff_mesh(1.3)
	smoke.position = Vector3(0, 0.7, 0)
	smoke.local_coords = false
	smoke.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	smoke.visibility_aabb = AABB(Vector3(-15, -2, -15), Vector3(30, 40, 30))
	root.add_child(smoke)
	var light := OmniLight3D.new()
	light.name = "Light"
	light.light_color = Color(1.0, 0.3, 0.2)
	light.light_energy = 2.0
	light.omni_range = 9.0
	light.position = Vector3(0, 1.0, 0)
	root.add_child(light)
	glow.emitting = true
	smoke.emitting = true
	return root
