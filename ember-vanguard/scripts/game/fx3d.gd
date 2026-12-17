class_name Fx3D
extends Node3D
## 3D 전투 이펙트 모음 (풀 재사용):
##  - 스프라이트: 카메라를 향하는 빛·타격 그림, 또는 바닥에 눕힌 마법진·충격파
##  - 검기: 3D 호 모양 무기 궤적
##  - 투사체: 3D 화살·마법 구체·운석 (꼬리 입자 포함)
##  - 입자 폭발, 3D 코인, 땅에서 솟는 가시, 빛 기둥, 보호막 구, 잔상(캐릭터 실루엣)

const MB = preload("res://scripts/game/mesh_builder.gd")
const MAX_SPR := 180
const ARC_T0 := 2.2     # 검기 호 시작 각 (뒤쪽 위)
const ARC_T1 := -1.25   # 검기 호 끝 각 (앞쪽 아래)

var cam: Camera3D
var spr_active: Array = []
var spr_pool: Array = []
var sw_active: Array = []
var sw_pool: Array = []
var proj: Array = []
var bursts: Array = []
var burst_i := 0
var coins: Array = []
var coin_pool: Array = []
var coin_magnet := false              # 켜면 튀어 오른 코인이 coin_target(대표 영웅)으로 빨려 들어간다
var coin_target := Vector3.ZERO
var mfx: Array = []
var ghosts: Array = []
var ghost_pool: Array = []

var _sh_add: Shader
var _sh_mix: Shader
var _sh_sw: Shader
var _sh_fr: Shader
var _sh_ghost: Shader
var _quad: QuadMesh
var _arc: ArrayMesh
var _toon: ShaderMaterial
var _noise: Texture2D
var _meshes := {}


func _ready() -> void:
	_sh_add = load("res://assets/shaders/fx_add.gdshader")
	_sh_mix = load("res://assets/shaders/fx_mix.gdshader")
	_sh_sw = load("res://assets/shaders/fx_swoosh.gdshader")
	_sh_fr = load("res://assets/shaders/fx_fresnel.gdshader")
	_sh_ghost = load("res://assets/shaders/fx_ghost.gdshader")
	_noise = load("res://assets/art3d/noise.png")
	_quad = QuadMesh.new()
	_quad.size = Vector2(1, 1)
	_arc = _build_arc()
	_toon = CharModels.toon_material(0.2)
	for i in 14:
		var p := CPUParticles3D.new()
		p.one_shot = true
		p.emitting = false
		p.explosiveness = 0.95
		p.lifetime = 0.6
		p.local_coords = false
		var q := QuadMesh.new()
		q.size = Vector2(0.14, 0.14)
		p.mesh = q
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
		m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		m.vertex_color_use_as_albedo = true
		m.albedo_texture = FxKit.dot()
		m.disable_fog = true
		p.material_override = m
		p.direction = Vector3(0, 1, 0)
		p.spread = 180.0
		p.gravity = Vector3(0, -9.0, 0)
		p.damping_min = 2.0
		p.damping_max = 4.0
		p.scale_amount_min = 0.5
		p.scale_amount_max = 1.3
		add_child(p)
		bursts.append(p)


# ═══════════════════ 메시 ═══════════════════
func _build_arc() -> ArrayMesh:
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idx := PackedInt32Array()
	var seg := 28
	var r_in := 0.45
	for i in seg + 1:
		var u := float(i) / seg
		var th := lerpf(ARC_T0, ARC_T1, u)
		for j in 2:
			var r := r_in if j == 0 else 1.0
			# 머리 쪽이 조금 더 굵고 바깥으로 (초승달 모양)
			var rr := r + (0.08 * sin(u * PI) if j == 1 else 0.0)
			verts.append(Vector3(cos(th) * rr, sin(th) * rr, 0))
			uvs.append(Vector2(u, float(j)))
	for i in seg:
		var a := i * 2
		idx.append_array([a, a + 1, a + 2, a + 1, a + 3, a + 2])
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_TEX_UV] = uvs
	arr[Mesh.ARRAY_INDEX] = idx
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return m


func _mesh(kind: String) -> ArrayMesh:
	if _meshes.has(kind):
		return _meshes[kind]
	var b := MeshBuilder.new()
	match kind:
		"arrow":
			b.tube(Vector3(0, 0, 0.4), Vector3(0, 0, -0.36), 0.022, 0.022, MB.c("#e8d0a0"), 6)
			b.tube(Vector3(0, 0, -0.34), Vector3(0, 0, -0.52), 0.06, 0.0, MB.c("#dfe8f5"), 8)
			for a in [0.0, PI / 2]:
				b.slab(PackedVector2Array([Vector2(0, 0.0), Vector2(0.07, 0.08), Vector2(0.07, 0.2), Vector2(0, 0.14)]), Vector3(0, 0, 0.26), 0.01,
					MB.c("#e8404a"), Basis(Vector3(0, 0, 1), a) * Basis(Vector3(1, 0, 0), PI / 2))
		"arrow_big":
			b.tube(Vector3(0, 0, 0.6), Vector3(0, 0, -0.5), 0.04, 0.04, MB.c("#fff6c0", MB.EMIT), 6)
			b.tube(Vector3(0, 0, -0.48), Vector3(0, 0, -0.82), 0.12, 0.0, MB.c("#ffffff", MB.EMIT_HI), 8)
		"orb_fire":
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.2, MB.c("#ff7a1a", MB.EMIT), 12, 8)
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.12, MB.c("#fff0a0", MB.EMIT_HI), 10, 6)
		"orb_curse":
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.18, MB.c("#a040ff", MB.EMIT), 12, 8)
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.1, MB.c("#f0c0ff", MB.EMIT_HI), 10, 6)
		"orb_light":
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.17, MB.c("#ffe27a", MB.EMIT), 12, 8)
			b.sphere(Vector3.ZERO, Vector3.ONE * 0.1, MB.c("#ffffff", MB.EMIT_HI), 10, 6)
		"meteor":
			b.sphere(Vector3.ZERO, Vector3(0.42, 0.38, 0.4), MB.c("#5a2a24"), 8, 6)
			b.sphere(Vector3(0.12, 0.1, 0.2), Vector3(0.2, 0.18, 0.2), MB.c("#ff6a12", MB.EMIT), 7, 5)
			b.sphere(Vector3(-0.2, -0.05, 0.15), Vector3(0.16, 0.14, 0.16), MB.c("#ffb020", MB.EMIT), 7, 5)
			b.sphere(Vector3(0.0, 0.0, 0.0), Vector3(0.46, 0.4, 0.44), MB.c("#ff8a2a", 0.5), 8, 6, Basis(), 0.0, 1.2)
		"coin":
			b.lathe([Vector2(0, 0.025), Vector2(0.12, 0.025), Vector2(0.15, 0.012), Vector2(0.15, -0.012), Vector2(0.12, -0.025), Vector2(0, -0.025)],
				Vector3.ZERO, MB.c("#ffc83a"), 14, Basis(Vector3(1, 0, 0), PI / 2))
			b.box(Vector3(0, 0, 0.03), Vector3(0.035, 0.06, 0.006), MB.c("#fff2a0", MB.NOLINE))
		"thorn", "thorn_dark":
			var c1 := MB.c("#5ab84a") if kind == "thorn" else MB.c("#8a3ad8")
			var c2 := MB.c("#a8e040") if kind == "thorn" else MB.c("#d080ff", 0.4)
			b.tube(Vector3(0, -0.05, 0), Vector3(0.08, 1.0, 0), 0.17, 0.0, c1, 7)
			b.tube(Vector3(0.18, -0.05, 0.1), Vector3(0.32, 0.6, 0.15), 0.1, 0.0, c1, 6)
			b.tube(Vector3(-0.16, -0.05, -0.08), Vector3(-0.3, 0.52, -0.12), 0.09, 0.0, c1, 6)
			b.tube(Vector3(0.03, 0.3, 0.1), Vector3(0.18, 0.42, 0.2), 0.04, 0.0, c2, 5)
			b.tube(Vector3(0.05, 0.6, -0.08), Vector3(-0.1, 0.7, -0.18), 0.035, 0.0, c2, 5)
	var m := b.commit()
	_meshes[kind] = m
	return m


# ═══════════════════ 스프라이트 ═══════════════════
## 카메라를 향하는(또는 바닥에 눕힌) 이펙트 그림. add=가산 혼합.
func sprite(tex: Texture2D, at: Vector3, dur: float, s0: float, s1: float, color := Color.WHITE, add := true, flat := false) -> Dictionary:
	var f: Dictionary
	if spr_active.size() >= MAX_SPR:
		f = spr_active.pop_front()
	elif spr_pool.size() > 0:
		f = spr_pool.pop_back()
	else:
		var mi := MeshInstance3D.new()
		mi.mesh = _quad
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var mat := ShaderMaterial.new()
		mi.material_override = mat
		add_child(mi)
		f = {"node": mi, "mat": mat}
	var n: MeshInstance3D = f.node
	var mat2: ShaderMaterial = f.mat
	mat2.shader = _sh_add if add else _sh_mix
	mat2.set_shader_parameter("tex", tex)
	mat2.set_shader_parameter("billboard", not flat)
	mat2.set_shader_parameter("spin", 0.0)
	n.visible = true
	n.position = at
	n.basis = Basis(Vector3(1, 0, 0), -PI / 2) if flat else Basis()
	n.scale = Vector3.ONE * s0
	f.merge({"from": at, "to": at, "vel": Vector3.ZERO, "gravity": 0.0, "t": 0.0, "dur": dur, "s0": s0, "s1": s1, "spin": 0.0,
		"spin_v": 0.0, "color": color, "fade": 1, "on_done": Callable(), "flat": flat, "sq": 1.0, "arc": 0.0, "rise": false,
		"ease": 0.5, "follow": null, "follow_off": Vector3.ZERO}, true)
	_apply_color(f, 1.0)
	spr_active.append(f)
	return f


func glow(at: Vector3, c: Color, dur: float, s0: float, s1: float) -> Dictionary:
	return sprite(FxKit.glow(128, 1.0), at, dur, s0, s1, c)


func ring(at: Vector3, c: Color, dur: float, s0: float, s1: float, flat := true) -> Dictionary:
	var f := sprite(FxKit.ring(128), at + Vector3(0, 0.04, 0), dur, s0, s1, c, true, flat)
	return f


func decal(key: String, at: Vector3, c: Color, dur: float, s0: float, s1: float, spin_v := 0.0) -> Dictionary:
	var f := sprite(Art.tex(key), at + Vector3(0, 0.05, 0), dur, s0, s1, c, true, true)
	f.spin_v = spin_v
	f.fade = 2
	return f


func _apply_color(f: Dictionary, a: float) -> void:
	var c: Color = f.color
	(f.mat as ShaderMaterial).set_shader_parameter("color", Color(c.r, c.g, c.b, c.a * a))


func _update_sprites(dt: float) -> void:
	for i in range(spr_active.size() - 1, -1, -1):
		var f: Dictionary = spr_active[i]
		f.t += dt
		var k := clampf(f.t / f.dur, 0.0, 1.0)
		var n: MeshInstance3D = f.node
		if f.follow != null and is_instance_valid(f.follow):
			n.position = (f.follow as Node3D).global_position + f.follow_off
		elif f.gravity != 0.0 or f.vel != Vector3.ZERO:
			f.vel.y -= f.gravity * dt
			n.position += f.vel * dt
		else:
			var p: Vector3 = f.from.lerp(f.to, k)
			p.y += f.arc * 4.0 * k * (1.0 - k)
			n.position = p
		var s := lerpf(f.s0, f.s1, ease(k, f.ease))
		if f.flat:
			n.scale = Vector3(s, s * f.sq, s)
			if f.spin_v != 0.0:
				n.basis = Basis(Vector3.UP, f.spin_v * f.t) * Basis(Vector3(1, 0, 0), -PI / 2)
				n.scale = Vector3(s, s, s * f.sq)
		else:
			n.scale = Vector3(s, s * f.sq, s)
			if f.rise:
				n.position.y = f.from.y + s * 0.5 * f.sq
			if f.spin_v != 0.0:
				f.spin += f.spin_v * dt
			(f.mat as ShaderMaterial).set_shader_parameter("spin", f.spin)
		var a := 1.0
		match int(f.fade):
			1:
				a = 1.0 - k * k
			2:
				a = clampf(k / 0.12, 0, 1) * (1.0 - clampf((k - 0.65) / 0.35, 0, 1))
			3:
				a = 1.0 - clampf((k - 0.6) / 0.4, 0, 1)
		_apply_color(f, a)
		if f.t >= f.dur:
			var done: Callable = f.on_done
			n.visible = false
			spr_active.remove_at(i)
			spr_pool.append(f)
			if done.is_valid():
				done.call()


# ═══════════════════ 검기 (3D 호) ═══════════════════
## center: 호 중심, bas: 호 평면 (XY 평면 기준, 호는 뒤쪽 위→앞쪽 아래), radius: 반지름
func swoosh(center: Vector3, bas: Basis, radius: float, color: Color, dur := 0.22, width := 0.6) -> void:
	var f: Dictionary
	if sw_pool.size() > 0:
		f = sw_pool.pop_back()
	else:
		var mi := MeshInstance3D.new()
		mi.mesh = _arc
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var mat := ShaderMaterial.new()
		mat.shader = _sh_sw
		mi.material_override = mat
		add_child(mi)
		f = {"node": mi, "mat": mat}
	var n: MeshInstance3D = f.node
	n.visible = true
	n.transform = Transform3D(bas.orthonormalized().scaled(Vector3.ONE * radius), center)
	var m: ShaderMaterial = f.mat
	m.set_shader_parameter("color", color)
	m.set_shader_parameter("width", width)
	f.t = 0.0
	f.dur = dur
	sw_active.append(f)


## 카메라를 향한 평면에서 임의 각도로 도는 검기 (적 위 교차 베기용)
func swoosh_screen(center: Vector3, radius: float, color: Color, angle: float, dur := 0.2) -> void:
	var b := cam.global_transform.basis if cam != null else Basis()
	swoosh(center, b * Basis(Vector3(0, 0, 1), angle), radius, color, dur)


func _update_swooshes(dt: float) -> void:
	for i in range(sw_active.size() - 1, -1, -1):
		var f: Dictionary = sw_active[i]
		f.t += dt
		var k: float = f.t / f.dur
		var m: ShaderMaterial = f.mat
		m.set_shader_parameter("head", ease(clampf(k / 0.55, 0, 1), 0.4) * 1.05)
		m.set_shader_parameter("tail", 0.85)
		m.set_shader_parameter("fade", 1.0 - clampf((k - 0.45) / 0.55, 0, 1))
		if k >= 1.0:
			(f.node as Node3D).visible = false
			sw_active.remove_at(i)
			sw_pool.append(f)


# ═══════════════════ 투사체 ═══════════════════
## kind: arrow, arrow_big, orb_fire, orb_curse, orb_light, meteor
func projectile(kind: String, from: Vector3, to: Vector3, dur: float, arc_h: float, on_done: Callable, glow_c := Color(0, 0, 0, 0), sc := 1.0) -> void:
	var root := Node3D.new()
	add_child(root)
	root.position = from
	var mi := MeshInstance3D.new()
	mi.mesh = _mesh(kind)
	mi.material_override = _toon
	mi.scale = Vector3.ONE * sc
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if kind == "meteor" else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	root.add_child(mi)
	var trail: CPUParticles3D = null
	if glow_c.a > 0.0:
		var g := MeshInstance3D.new()
		g.mesh = _quad
		var gm := ShaderMaterial.new()
		gm.shader = _sh_add
		gm.set_shader_parameter("tex", FxKit.glow(128, 1.0))
		gm.set_shader_parameter("color", glow_c)
		g.material_override = gm
		g.scale = Vector3.ONE * (1.1 if kind != "meteor" else 2.6) * sc
		g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		root.add_child(g)
		trail = _trail(glow_c, kind == "meteor")
		root.add_child(trail)
	proj.append({"root": root, "mesh": mi, "from": from, "to": to, "t": 0.0, "dur": dur, "arc": arc_h, "done": on_done,
		"trail": trail, "spin": kind.begins_with("orb") or kind == "meteor", "kind": kind})


func _trail(c: Color, big: bool) -> CPUParticles3D:
	var p := CPUParticles3D.new()
	p.amount = 40 if big else 24
	p.lifetime = 0.45 if big else 0.3
	p.local_coords = false
	p.emitting = true
	var q := QuadMesh.new()
	q.size = Vector2(0.3, 0.3) if big else Vector2(0.16, 0.16)
	p.mesh = q
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	m.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	m.vertex_color_use_as_albedo = true
	m.albedo_texture = FxKit.dot()
	m.disable_fog = true
	p.material_override = m
	p.spread = 180.0
	p.initial_velocity_min = 0.1
	p.initial_velocity_max = 0.5
	p.gravity = Vector3(0, 0.6, 0)
	p.scale_amount_min = 0.6
	p.scale_amount_max = 1.4 if big else 1.0
	var curve := Curve.new()
	curve.add_point(Vector2(0, 1))
	curve.add_point(Vector2(1, 0.1))
	p.scale_amount_curve = curve
	var grad := Gradient.new()
	grad.offsets = PackedFloat32Array([0.0, 1.0])
	grad.colors = PackedColorArray([Color(c.lightened(0.4), 0.9), Color(c, 0.0)])
	p.color_ramp = grad
	return p


func _update_projectiles(dt: float) -> void:
	for i in range(proj.size() - 1, -1, -1):
		var p: Dictionary = proj[i]
		var root: Node3D = p.root
		if p.t >= p.dur:
			# 꼬리 입자가 사라질 때까지 남긴 뒤 제거
			p.t += dt
			if p.t > p.dur + 0.5:
				root.queue_free()
				proj.remove_at(i)
			continue
		p.t += dt
		var k := clampf(p.t / p.dur, 0, 1)
		var pos: Vector3 = (p.from as Vector3).lerp(p.to, k)
		pos.y += p.arc * 4.0 * k * (1.0 - k)
		var prev := root.position
		root.position = pos
		var d := pos - prev
		var mi: MeshInstance3D = p.mesh
		if p.spin:
			mi.rotation += Vector3(7.0, 5.0, 3.0) * dt
		elif d.length() > 0.0001:
			mi.basis = Basis.looking_at(d.normalized(), Vector3.UP if absf(d.normalized().y) < 0.98 else Vector3.RIGHT).scaled(mi.scale)
		if k >= 1.0:
			mi.visible = false
			for c in root.get_children():
				if c is MeshInstance3D:
					c.visible = false
			if p.trail != null:
				(p.trail as CPUParticles3D).emitting = false
			var cb: Callable = p.done
			if cb.is_valid():
				cb.call()


# ═══════════════════ 입자 폭발 ═══════════════════
func burst(at: Vector3, c: Color, amount: int, speed: float, grav := 9.0, size := 1.0) -> void:
	var p: CPUParticles3D = bursts[burst_i]
	burst_i = (burst_i + 1) % bursts.size()
	p.position = at
	p.amount = clampi(amount, 2, 64)
	p.initial_velocity_min = speed * 0.4
	p.initial_velocity_max = speed
	p.gravity = Vector3(0, -grav, 0)
	p.scale_amount_min = 0.5 * size
	p.scale_amount_max = 1.3 * size
	var grad := Gradient.new()
	grad.offsets = PackedFloat32Array([0.0, 0.6, 1.0])
	grad.colors = PackedColorArray([Color(c.lightened(0.5), 1.0), Color(c, 0.9), Color(c.darkened(0.2), 0.0)])
	p.color_ramp = grad
	p.restart()
	p.emitting = true


# ═══════════════════ 3D 코인 ═══════════════════
func coin(at: Vector3, vel: Vector3) -> void:
	var f: Dictionary
	if coin_pool.size() > 0:
		f = coin_pool.pop_back()
	else:
		var mi := MeshInstance3D.new()
		mi.mesh = _mesh("coin")
		mi.material_override = _toon
		add_child(mi)
		f = {"node": mi}
	var n: MeshInstance3D = f.node
	n.visible = true
	n.position = at
	n.scale = Vector3.ONE * 0.95
	f.vel = vel
	f.t = 0.0
	f.spin = randf_range(8, 14)
	coins.append(f)


func _update_coins(dt: float) -> void:
	for i in range(coins.size() - 1, -1, -1):
		var f: Dictionary = coins[i]
		f.t += dt
		var n: MeshInstance3D = f.node
		var gone := false
		n.rotation.y += f.spin * dt
		if coin_magnet and f.t > 0.5:
			# 한 번 튄 뒤 대표 영웅에게 빨려 들어감 (갈수록 빨라짐)
			var to: Vector3 = coin_target + Vector3(0, 0.9, 0) - n.position
			var d := to.length()
			var sp := 7.0 + 34.0 * (float(f.t) - 0.5)
			f.vel = (f.vel as Vector3).lerp(to / maxf(d, 0.001) * sp, clampf(dt * 9.0, 0.0, 1.0))
			n.position += f.vel * dt
			n.scale = Vector3.ONE * 0.95 * clampf(d / 1.2, 0.35, 1.0)
			gone = d < 0.4 or float(f.t) > 1.8
		else:
			f.vel.y -= 16.0 * dt
			n.position += f.vel * dt
			if n.position.y < 0.18 and f.vel.y < 0:
				n.position.y = 0.18
				f.vel = Vector3(f.vel.x * 0.6, -f.vel.y * 0.42, f.vel.z * 0.6)
			if not coin_magnet and f.t > 0.85:
				var k := clampf((f.t - 0.85) / 0.3, 0, 1)
				n.scale = Vector3.ONE * 0.95 * (1.0 - k)
			gone = f.t > 1.15 and not coin_magnet
		if gone:
			n.visible = false
			coins.remove_at(i)
			coin_pool.append(f)


# ═══════════════════ 메시 이펙트: 가시·빛 기둥·보호막 ═══════════════════
func thorn(at: Vector3, s: float, dark := false, delay := 0.0) -> void:
	var mi := MeshInstance3D.new()
	mi.mesh = _mesh("thorn_dark" if dark else "thorn")
	mi.material_override = _toon
	mi.position = at
	mi.rotation.y = randf() * TAU
	mi.rotation.z = randf_range(-0.25, 0.25)
	mi.scale = Vector3(s, 0.001, s)
	add_child(mi)
	mfx.append({"node": mi, "kind": "thorn", "t": -delay, "dur": 0.75, "s": s})


func pillar(at: Vector3, c: Color, radius: float, height: float, dur: float) -> void:
	var mi := MeshInstance3D.new()
	var cm := CylinderMesh.new()
	cm.top_radius = radius
	cm.bottom_radius = radius
	cm.height = height
	cm.radial_segments = 20
	cm.rings = 1
	cm.cap_top = false
	cm.cap_bottom = false
	mi.mesh = cm
	var m := ShaderMaterial.new()
	m.shader = _sh_fr
	m.set_shader_parameter("noise", _noise)
	m.set_shader_parameter("color", c)
	m.set_shader_parameter("mode", 1)
	mi.material_override = m
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.position = at + Vector3(0, height / 2.0, 0)
	add_child(mi)
	mfx.append({"node": mi, "mat": m, "kind": "pillar", "t": 0.0, "dur": dur, "s": 1.0})


func dome(at: Vector3, c: Color, radius: float, dur: float, follow: Node3D = null) -> Dictionary:
	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = radius
	sm.height = radius * 2.0
	sm.radial_segments = 24
	sm.rings = 12
	mi.mesh = sm
	var m := ShaderMaterial.new()
	m.shader = _sh_fr
	m.set_shader_parameter("noise", _noise)
	m.set_shader_parameter("color", c)
	m.set_shader_parameter("mode", 0)
	mi.material_override = m
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.position = at
	add_child(mi)
	var f := {"node": mi, "mat": m, "kind": "dome", "t": 0.0, "dur": dur, "s": 1.0, "follow": follow, "off": at - (follow.global_position if follow else Vector3.ZERO)}
	mfx.append(f)
	return f


func _update_mfx(dt: float) -> void:
	for i in range(mfx.size() - 1, -1, -1):
		var f: Dictionary = mfx[i]
		f.t += dt
		var n: MeshInstance3D = f.node
		if f.t < 0.0:
			continue
		var k := clampf(f.t / f.dur, 0, 1)
		match f.kind:
			"thorn":
				var up := ease(clampf(k / 0.18, 0, 1), 0.3)
				var over := 1.0 + 0.25 * sin(clampf(k / 0.3, 0, 1) * PI)
				var down := 1.0 - ease(clampf((k - 0.75) / 0.25, 0, 1), 2.0)
				n.scale = Vector3(f.s, maxf(0.001, f.s * up * over * down), f.s)
			"pillar":
				var w := ease(clampf(k / 0.15, 0, 1), 0.4) * (1.0 - 0.6 * clampf((k - 0.7) / 0.3, 0, 1))
				n.scale = Vector3(w, 1.0, w)
				(f.mat as ShaderMaterial).set_shader_parameter("fade", 1.0 - clampf((k - 0.6) / 0.4, 0, 1))
			"dome":
				var pop := 0.6 + 0.4 * ease(clampf(k / 0.12, 0, 1), 0.4) + 0.06 * sin(clampf(k / 0.25, 0, 1) * PI)
				n.scale = Vector3.ONE * pop
				if f.follow != null and is_instance_valid(f.follow):
					n.position = (f.follow as Node3D).global_position + f.off
				(f.mat as ShaderMaterial).set_shader_parameter("fade", clampf(k / 0.08, 0, 1) * (1.0 - clampf((k - 0.75) / 0.25, 0, 1)))
		if f.t >= f.dur:
			n.queue_free()
			mfx.remove_at(i)


# ═══════════════════ 잔상 ═══════════════════
## 캐릭터의 현재 자세를 빛나는 실루엣으로 찍어 남긴다
func ghost(model: Node3D, c: Color, dur := 0.3) -> void:
	if ghosts.size() > 24:
		return
	var g: Dictionary
	if ghost_pool.size() > 0:
		g = ghost_pool.pop_back()
	else:
		var root := Node3D.new()
		add_child(root)
		var m := ShaderMaterial.new()
		m.shader = _sh_ghost
		g = {"root": root, "mat": m, "parts": []}
	var root2: Node3D = g.root
	root2.visible = true
	var parts: Array = g.parts
	var i := 0
	for mi in _mesh_instances(model):
		var gi: MeshInstance3D
		if i < parts.size():
			gi = parts[i]
		else:
			gi = MeshInstance3D.new()
			gi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			gi.material_override = g.mat
			root2.add_child(gi)
			parts.append(gi)
		gi.visible = true
		gi.mesh = mi.mesh
		gi.global_transform = mi.global_transform
		i += 1
	for j in range(i, parts.size()):
		(parts[j] as Node3D).visible = false
	(g.mat as ShaderMaterial).set_shader_parameter("color", c)
	g.t = 0.0
	g.dur = dur
	ghosts.append(g)


func _mesh_instances(n: Node) -> Array:
	var out := []
	for c in n.get_children():
		if c is MeshInstance3D and (c as MeshInstance3D).visible and (c as MeshInstance3D).mesh is ArrayMesh:
			out.append(c)
		if c is Node3D and (c as Node3D).visible:
			out.append_array(_mesh_instances(c))
	return out


func _update_ghosts(dt: float) -> void:
	for i in range(ghosts.size() - 1, -1, -1):
		var g: Dictionary = ghosts[i]
		g.t += dt
		var k: float = g.t / g.dur
		(g.mat as ShaderMaterial).set_shader_parameter("fade", (1.0 - k) * 0.9)
		if k >= 1.0:
			(g.root as Node3D).visible = false
			ghosts.remove_at(i)
			ghost_pool.append(g)


func _process(dt: float) -> void:
	_update_sprites(dt)
	_update_swooshes(dt)
	_update_projectiles(dt)
	_update_coins(dt)
	_update_mfx(dt)
	_update_ghosts(dt)


func busy() -> int:
	return spr_active.size() + proj.size() * 4
