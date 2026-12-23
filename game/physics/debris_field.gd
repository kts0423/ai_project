## 부서지고 무너지는 건축물의 물리: 부서진 부품은 조각으로 흩어지고, 받침을 잃은 부품은 통째로 떨어지다
## 세게 부딪히면 쪼개진다. 떨어지는 덩어리는 밑에 있는 좀비와 플레이어를 다치게 한다.
## 규칙(안정도·내구도)은 BuildingSystem이 정하고 여기는 보이는 것과 충격만 맡는다. 저장하지 않는다.
class_name DebrisField
extends Node3D

const MAX_BODIES := 60
const MAX_BODIES_LOW := 28  # 그래픽 품질 낮음
const VIEW_RANGE := 70.0  # 이보다 멀면 조각을 만들지 않는다
const SHATTER_SPEED := 4.2  # 통째 부품이 이보다 빠르게 부딪히면 쪼개진다(약 0.9m 낙하)
const CRUSH_SPEED := 3.5  # 이보다 느리면 다치지 않는다
const CRUSH_MASK := 4 | 8
const CRUSH_ZOMBIE_MAX := 160.0
const CRUSH_PLAYER_MAX := 55.0
const KNOCK_SPEED := 2.0
const HURT_WINDOW := 90
const SINK_SEC := 1.2
const LIFE_WHOLE := 14.0
const LIFE_CHUNK := 9.0

static var _physics_mats: Dictionary = {}

var bodies: Array[LooseChunk] = []
var _rng := RandomNumberGenerator.new()
var _frame := 0
var _hurt: Dictionary = {}  # 몸 -> [마지막 시각(물리 프레임), 그동안 받은 피해]: 한 번 무너질 때 다치는 양의 상한


func _ready() -> void:
	set_physics_process(false)


static func body_limit() -> int:
	return MAX_BODIES_LOW if Settings.quality() == "low" else MAX_BODIES


func room() -> int:
	return maxi(0, body_limit() - bodies.size())


## 부서진 부품 하나가 쓸 조각 수: 자리가 줄수록 적게. 통째로 떨어질 부품의 자리(전체의 3할)는 남겨 둔다.
func chunk_room() -> int:
	return ceili(maxf(0.0, room() - body_limit() * 0.3) * 0.34)


## 부품이 부서졌다(내구도 0·철거): 조각이 from에서 멀어지는 쪽으로 흩어진다. power = 튀는 속도(m/s).
func shatter_piece(piece: StructurePiece, from: Variant = null, power := 2.2) -> int:
	if not _near_player(piece.global_position):
		return 0
	return _shatter(piece.type, piece.tier, piece.depth, piece.roof_sides, piece.global_transform, Vector3.ZERO, Vector3.ZERO, from, power)


func _shatter(type: String, tier: String, depth: float, sides: int, xf: Transform3D, vel: Vector3, spin: Vector3, from: Variant, power: float) -> int:
	var list := Breakup.chunks(type, tier, depth, sides)
	var total := Breakup.mass_of(StructureDB.solids(type, depth, sides), tier)
	var n := mini(list.size(), chunk_room())
	var mat: Material = _look(type, tier)
	for i in n:
		var c: Dictionary = list[i]
		var b := LooseChunk.new()
		b.tier = tier
		b.life = LIFE_CHUNK * _rng.randf_range(0.8, 1.2)
		b.mass = maxf(total * float(c["share"]), 2.0)
		var cs := CollisionShape3D.new()
		cs.shape = c["shape"]
		b.add_child(cs)
		_add_mesh(b, c["mesh"], [mat])
		_enter(b, xf * Transform3D(Basis(), c["center"]))
		var at := b.global_position
		var out := at - xf.origin if from == null else at - (from as Vector3)
		out.y = maxf(out.y, 0.0) + 0.25
		b.linear_velocity = vel + spin.cross(at - xf.origin) + out.normalized() * power * _rng.randf_range(0.5, 1.3)
		b.angular_velocity = spin + Vector3(_rng.randf_range(-1, 1), _rng.randf_range(-1, 1), _rng.randf_range(-1, 1)) * power
	return n


## 받침을 잃은 부품: 통째로 떨어뜨린다. push = 처음 미는 속도.
func drop_piece(piece: StructurePiece, push := Vector3.ZERO) -> LooseChunk:
	if room() <= 0 or not _near_player(piece.global_position):
		return null
	var b := LooseChunk.new()
	b.whole = true
	b.tier = piece.tier
	b.piece_type = piece.type
	b.depth = piece.depth
	b.sides = piece.roof_sides
	b.life = LIFE_WHOLE
	var solids := StructureDB.solids(piece.type, piece.depth, piece.roof_sides, piece.tier)
	b.mass = Breakup.mass_of(solids, piece.tier)
	var mid := Vector3.ZERO
	for s: Dictionary in solids:
		var cs := CollisionShape3D.new()
		cs.shape = Breakup.shape_of(s, Vector3.ZERO)
		b.add_child(cs)
		mid += Breakup.center_of(s) / solids.size()
	b.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	b.center_of_mass = mid
	if piece.is_outer():
		for p: Dictionary in OuterShapes.parts(piece.type, piece.tier, piece.roof_sides):
			var mesh: Mesh = p["mesh"]
			var mats: Array = range(mesh.get_surface_count()).map(func(i: int) -> Material: return OuterShapes.material(mesh.surface_get_material(i), 0.0, piece.mark, piece.color))
			_add_mesh(b, mesh, mats, p["xform"])
	elif piece.is_machine() or piece.is_door():
		_add_mesh(b, PieceShapes.mesh_of(solids), [_look(piece.type, piece.tier)])
	else:
		_add_mesh(b, PieceLook.mesh_for(piece.type, StructureDB.piece_class(piece.type), piece.tier, piece.depth, piece.roof_sides), PieceLook.materials(piece.tier, 0.0, 0.0, piece.finish, piece.color))
	_enter(b, piece.global_transform)
	b.linear_velocity = push
	b.angular_velocity = Vector3(_rng.randf_range(-0.7, 0.7), _rng.randf_range(-0.2, 0.2), _rng.randf_range(-0.7, 0.7))
	return b


func _look(type: String, tier: String) -> Material:
	if StructureDB.piece_class(type) == "machine":
		var m := StandardMaterial3D.new()
		m.albedo_color = MachineDB.color_of(type).darkened(0.25)
		m.roughness = 0.9
		return m
	return PieceLook.materials(tier, 0.25)[0]


func _add_mesh(b: LooseChunk, mesh: Mesh, mats: Array, xf := Transform3D.IDENTITY) -> void:
	var mi := MeshInstance3D.new()
	mi.name = "Mesh"
	mi.mesh = mesh
	mi.transform = xf
	for i in mini(mesh.get_surface_count(), mats.size()):
		mi.set_surface_override_material(i, mats[i])
	mi.visibility_range_end = VIEW_RANGE * 1.4
	b.add_child(mi)


func _enter(b: LooseChunk, xf: Transform3D) -> void:
	b.physics_material_override = _physics_material(b.tier)
	add_child(b)
	b.global_transform = xf.orthonormalized()
	b.body_entered.connect(_on_knock.bind(b))
	bodies.append(b)
	set_physics_process(true)


static func _physics_material(tier: String) -> PhysicsMaterial:
	if not _physics_mats.has(tier):
		var m := PhysicsMaterial.new()
		m.friction = 0.55 if tier in ["metal", "steel", "machine"] else 0.85
		m.bounce = 0.12 if tier in ["twig", "wood"] else 0.04
		_physics_mats[tier] = m
	return _physics_mats[tier]


func _near_player(at: Vector3) -> bool:
	var p := get_tree().get_first_node_in_group("player") as Node3D
	return p == null or p.global_position.distance_to(at) <= VIEW_RANGE


func _on_knock(_other: Node, b: LooseChunk) -> void:
	var v := b.speed_before.length()
	if b.sinking or v < KNOCK_SPEED:
		return
	b.knocks += 1
	if b.knocks <= 2:
		var t := Breakup.tier_of(b.tier)
		Sfx.play(str(t["sound"]), b.global_position, clampf(v * 1.2 - 8.0 + (3.0 if b.whole else -3.0), -12.0, 4.0))
	if b.whole and v >= SHATTER_SPEED:
		_burst_whole.call_deferred(b, b.speed_before, b.angular_velocity)


func _burst_whole(b: LooseChunk, vel: Vector3, spin: Vector3) -> void:
	if not is_instance_valid(b) or not bodies.has(b):
		return
	var at := b.global_transform * b.center_of_mass
	Sfx.play("break", at)
	Fx.burst("debris", at)
	Fx.burst("dust", at)
	var xf := b.global_transform
	_remove_body(b)
	_shatter(b.piece_type, b.tier, b.depth, b.sides, xf, vel * 0.35, spin * 0.5, null, 1.6)


func _remove_body(b: LooseChunk) -> void:
	bodies.erase(b)
	b.queue_free()


func _physics_process(delta: float) -> void:
	_frame += 1
	for i in range(bodies.size() - 1, -1, -1):
		var b := bodies[i]
		b.age += delta
		b.speed_before = b.linear_velocity
		if b.sinking:
			b.global_position.y -= delta * 0.5 / SINK_SEC
			if b.age >= b.life + SINK_SEC:
				_remove_body(b)
			continue
		if b.age >= b.life or b.global_position.y < -80.0:
			b.sinking = true
			b.age = maxf(b.age, b.life)
			b.freeze = true
			b.collision_layer = 0
			b.collision_mask = 0
			continue
		if (_frame + i) % 2 == 0 and b.linear_velocity.y < -CRUSH_SPEED * 0.6 and b.linear_velocity.length() > CRUSH_SPEED:
			_crush(b)
	if bodies.is_empty():
		_hurt.clear()
		set_physics_process(false)


## 떨어지는 덩어리에 깔린 좀비·플레이어. 무겁고 빠를수록 아프고, 몸마다 한 번만.
func _crush(b: LooseChunk) -> void:
	var space := get_world_3d().direct_space_state
	var dmg := crush_damage(b.mass, b.linear_velocity.length())
	for cs in b.get_children():
		if not cs is CollisionShape3D:
			continue
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = (cs as CollisionShape3D).shape
		q.transform = (cs as CollisionShape3D).global_transform
		q.collision_mask = CRUSH_MASK
		for h: Dictionary in space.intersect_shape(q, 6):
			var body: Object = h.get("collider")
			var id: int = h["collider_id"]
			if body == null or b.hit_ids.has(id):
				continue
			b.hit_ids[id] = true
			var n := body as Node3D
			var give := _limited(id, dmg, CRUSH_PLAYER_MAX if body is Player else CRUSH_ZOMBIE_MAX)
			if give < 1.0:
				continue
			if body is Player:
				(body as Player).apply_damage(give, false, false, "crush")
			elif body.has_method("take_damage"):
				if body is Creature:
					(body as Creature).note_hit(n.global_position + Vector3.UP, b.linear_velocity * b.mass * 0.05)
				body.take_damage(give, null)
				Fx.burst("blood", n.global_position + Vector3.UP * 1.2)


## 조각이 여럿 쏟아져도 WINDOW 프레임 안에서는 합쳐서 cap까지만 다친다.
func _limited(id: int, dmg: float, cap: float) -> float:
	var h: Array = _hurt.get(id, [0, 0.0])
	if _frame - int(h[0]) > HURT_WINDOW:
		h = [_frame, 0.0]
	var give := minf(dmg, cap - float(h[1]))
	_hurt[id] = [_frame, float(h[1]) + maxf(give, 0.0)]
	return give


static func crush_damage(mass_: float, speed: float) -> float:
	return sqrt(mass_) * speed * 0.6


## 모두 치운다(불러오기 등).
func clear() -> void:
	for b in bodies:
		b.queue_free()
	bodies.clear()


## 폭발 등: center에서 r 안의 조각을 밀어낸다.
func push_from(center: Vector3, r: float, speed: float) -> int:
	var n := 0
	for b in bodies:
		var to := b.global_position - center
		if b.sinking or to.length() > r:
			continue
		b.sleeping = false
		b.apply_central_impulse((to.normalized() + Vector3.UP * 0.4).normalized() * b.mass * speed * (1.0 - to.length() / r * 0.7))
		n += 1
	return n
