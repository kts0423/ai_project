## 폭발 하나: 거리에 따라 줄어드는 피해와 충격. 흩어진 조각·시체·바닥 물건은 날아가고, 벽 뒤는 가려진다.
class_name Blast
extends RefCounted

const LAYER_RAGDOLL := 128  # 물리 레이어 8 "ragdoll"
const PUSH_MASK := LooseChunk.LAYER | LAYER_RAGDOLL
const MAX_PUSHED := 96


## spec: radius, player_damage, zombie_damage, structure_damage, push(가운데에서 미는 속도 m/s), noise.
## 맞은 좀비 수를 돌려준다. skip = 피해를 주지 않을 좀비(스스로 터진 것), by = 던진 사람(함께 하는 다른 사람은 방 규칙으로 켰을 때만 다친다).
static func explode(at_node: Node3D, center: Vector3, spec: Dictionary, skip: Creature = null, by: Player = null) -> int:
	var tree := at_node.get_tree()
	var space := at_node.get_world_3d().direct_space_state
	var r := float(spec.get("radius", 4.0))
	var push := float(spec.get("push", 7.0))
	# 가려졌는지는 건축물이 부서지기 전에 본다
	var victims: Array[Creature] = []
	for n in tree.get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or z == skip or not z.is_active() or z.is_dead():
			continue
		var mid := z.global_position + Vector3.UP * 0.9
		if center.distance_to(mid) <= r and not (bool(spec.get("cover", false)) and AreaHit.is_covered(space, center, mid)):
			victims.append(z)
	for p: Node3D in tree.get_nodes_in_group(Players.GROUP):
		if by == null or p == by or Net.friendly_fire():
			AreaHit.damage_player(p, center, r, float(spec.get("player_damage", 0.0)), "blast")
	AreaHit.damage_structures(space, center, r, float(spec.get("structure_damage", 0.0)))
	show(at_node, center, r, push)  # 이번 폭발로 쓰러질 좀비는 아래에서 따로 민다
	Net.fight.blast(center, r, push)
	for z in victims:
		var to := z.global_position + Vector3.UP * 0.9 - center
		var f := AreaHit.falloff(to.length(), r)
		z.note_hit(z.global_position + Vector3.UP * 0.9, throw_dir(to) * push * f * Ragdoll.MASS)
		z.take_damage(float(spec.get("zombie_damage", 0.0)) * f)
	EventBus.noise_emitted.emit(center, float(spec.get("noise", 22.0)))
	return victims.size()


## 폭발의 모습과 소리, 밀려나는 조각들. 다치거나 부서지는 것은 없다.
static func show(at_node: Node3D, center: Vector3, r: float, push: float) -> void:
	push_bodies(at_node.get_world_3d().direct_space_state, center, r * 1.3, push)
	var me := Players.me()
	if me != null:
		me.sight.feel_blast(center, r)
	Sfx.play("explosion", center)
	for kind: String in ["explosion", "smoke", "embers", "dust"]:
		Fx.burst(kind, center)
	flash(at_node.get_parent() if at_node.get_parent() != null else at_node, center, r)


static func throw_dir(to: Vector3) -> Vector3:
	return (to.normalized() + Vector3.UP * 0.55).normalized()


## 반경 안의 움직일 수 있는 몸체를 모두 밀어낸다. 민 수.
static func push_bodies(space: PhysicsDirectSpaceState3D, center: Vector3, r: float, speed: float) -> int:
	var q := PhysicsShapeQueryParameters3D.new()
	var ball := SphereShape3D.new()
	ball.radius = r
	q.shape = ball
	q.transform = Transform3D(Basis(), center)
	q.collision_mask = PUSH_MASK
	var seen := {}
	for h: Dictionary in space.intersect_shape(q, MAX_PUSHED):
		var b := h.get("collider") as RigidBody3D
		if b == null or seen.has(b) or b.freeze:
			continue
		seen[b] = true
		var to := b.global_position - center
		b.sleeping = false
		# 무거울수록 덜 날아간다(300kg이면 절반)
		var v := speed * AreaHit.falloff(to.length(), r) * (300.0 / (300.0 + b.mass))
		b.apply_impulse(throw_dir(to) * v * b.mass, Vector3(0.1, -0.05, 0.08))
	return seen.size()


## 번쩍이는 빛과 땅을 훑는 충격파 고리.
static func flash(parent: Node, center: Vector3, r: float) -> void:
	if parent == null:
		return
	var light := OmniLight3D.new()
	light.light_color = Color(1.0, 0.68, 0.35)
	light.light_energy = 7.0
	light.omni_range = r * 3.0
	light.shadow_enabled = false
	parent.add_child(light)
	light.global_position = center + Vector3.UP * 0.6
	var ring := MeshInstance3D.new()
	var torus := TorusMesh.new()
	torus.inner_radius = 0.9
	torus.outer_radius = 1.0
	torus.rings = 32
	torus.ring_segments = 4
	ring.mesh = torus
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(1.0, 0.9, 0.75, 0.35)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	ring.material_override = m
	ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(ring)
	ring.global_position = center
	ring.scale = Vector3(0.4, 0.2, 0.4)
	var tw := ring.create_tween()
	tw.set_parallel(true)
	tw.tween_property(ring, "scale", Vector3(r * 1.2, 0.5, r * 1.2), 0.28).set_ease(Tween.EASE_OUT).set_trans(Tween.TRANS_QUAD)
	tw.tween_property(m, "albedo_color:a", 0.0, 0.28)
	tw.tween_property(light, "light_energy", 0.0, 0.32).set_ease(Tween.EASE_IN)
	tw.chain().tween_callback(ring.queue_free)
	tw.tween_callback(light.queue_free)
