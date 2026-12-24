## 날아가는 화살. 강체 없이 물리 프레임마다 지나간 선분만 광선으로 확인하고, 무게로 떨어지며 가는 쪽을 본다.
## 석궁의 볼트와 던진 창도 같다(창은 부러지지 않고 닳는다).
## 맞으면 부러지거나, 나무·땅·벽에는 박혀서 다시 주울 수 있고, 좀비에게는 박힌 채 있다가 쓰러질 때 떨어진다.
class_name Arrow
extends Node3D

const MASK := 1 | 8 | 16 | ZombieHitbox.LAYER  # 지형·소품, 좀비, 건축물
const MAX_SEC := 6.0
const STICK_DEPTH := 0.1  # 촉이 파고드는 깊이(m). 물건마다 다르면 spec.depth
const IMPACT_NOISE := 7.0  # 맞는 소리에 좀비가 살피러 간다
const WATER_SLOW := 0.3
const HARD_BREAK := 1.6  # 돌·쇠에 맞으면 더 잘 부러진다

var item_id := ""
var spec: Dictionary = {}  # items.json "arrow" 또는 "hurl"
var last_throw := false  # 이번에 맞으면 부서지는 창
var durability := -1  # 던진 무기에 남은 내구도(-1 = 화살)
var velocity := Vector3.ZERO
var power := 1.0  # 당긴 정도에 따른 피해 비율
var headshot := 1.0
var shooter: Node3D
var rng: RandomNumberGenerator
var left := MAX_SEC
var in_water := false
## 끝난 결과(시험·알림용): "" = 나는 중, zombie, stuck, dropped, broken, lost
var outcome := ""
var _gen: TerrainGen
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)


## from = 촉이 있는 자리.
static func shoot(parent: Node, id: String, from: Vector3, p_velocity: Vector3, p_shooter: Node3D, p_rng: RandomNumberGenerator, p_power := 1.0, p_headshot := 1.0) -> Arrow:
	var a := Arrow.new()
	a.item_id = id
	a.spec = spec_of(id)
	a.velocity = p_velocity
	a.power = p_power
	a.headshot = p_headshot
	a.shooter = p_shooter
	a.rng = p_rng
	add_look(a, id)
	parent.add_child(a)
	a.global_transform = Transform3D(facing(p_velocity), from)
	if p_shooter is Player:
		a._gen = (p_shooter as Player).water.gen_of(p_shooter)
	return a


## 날아가 꽂히는 물건의 수치(화살·볼트·던지는 창). 아니면 빈 Dictionary.
static func spec_of(id: String) -> Dictionary:
	var s := ItemDB.get_arrow(id)
	return s if not s.is_empty() else ItemDB.get_hurl(id)


## 물건 모양을 parent에 붙인다. 원점 = 촉 끝.
static func add_look(parent: Node3D, id: String) -> void:
	var parts := ModelLibrary.held_parts(id)
	if parts.is_empty():
		return
	var box := ModelLibrary.parts_aabb(parts)
	var tip := Vector3(0, 0, -box.position.z)
	if not ItemDB.get_hurl(id).is_empty():  # 무기 모델은 원점이 자루 가운데가 아니다
		tip = Vector3(-box.get_center().x, -box.get_center().y, -box.position.z)
	for part: Dictionary in parts:
		var mi := MeshInstance3D.new()
		mi.mesh = part["mesh"]
		mi.material_override = part["material"]
		mi.transform = (part["xform"] as Transform3D).translated(tip)
		parent.add_child(mi)


## -Z가 dir을 보는 방향.
static func facing(dir: Vector3) -> Basis:
	if dir.length_squared() < 0.0001:
		return Basis.IDENTITY
	return Basis.looking_at(dir, Vector3.UP if absf(dir.normalized().y) < 0.99 else Vector3.RIGHT)


func _physics_process(delta: float) -> void:
	left -= delta
	velocity.y -= _gravity * delta
	var from := global_position
	var to := from + velocity * delta
	var skip: Array[RID] = []
	if shooter is Player and is_instance_valid(shooter):
		skip = (shooter as Player).own_rids()
	elif shooter is CollisionObject3D and is_instance_valid(shooter):
		skip.append((shooter as CollisionObject3D).get_rid())
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, MASK, skip))
	if hit.is_empty():
		global_transform = Transform3D(facing(velocity), to)
		_check_water(to)
		if left <= 0.0:
			_finish("lost")
		return
	global_transform = Transform3D(facing(velocity), hit["position"])
	var target := ZombieHitbox.owner_of(hit["collider"])
	if target is Creature:
		_hit_body(target, hit)
	else:
		_hit_solid(hit)


func _check_water(at: Vector3) -> void:
	if in_water or _gen == null or at.y >= _gen.water_level(at.x, at.z) or not _gen.atlas.basement_at(at).is_empty():
		return
	in_water = true
	velocity *= WATER_SLOW
	Sfx.play("splash", at, -8.0)


func _hit_body(z: Creature, hit: Dictionary) -> void:
	var pos: Vector3 = hit["position"]
	var dir := velocity.normalized()
	var dmg := float(spec["damage"]) * power * (WATER_SLOW if in_water else 1.0)
	var head := z.is_head_hit(pos)
	var pierce := float(spec.get("pierce", 0.0)) * power
	if head:
		dmg *= headshot
		pierce = dmg
	var broke := _roll_break(1.0)
	if not broke:
		z.lodge_arrow(item_id, Transform3D(global_basis, pos + dir * _depth()), durability)
	z.note_hit(pos, dir * dmg * Creature.HIT_PUSH)
	z.take_damage(dmg, shooter if is_instance_valid(shooter) else null, minf(pierce, dmg))
	z.hit_fx(pos, hit["normal"])
	Sfx.play("arrow_hit", pos, -4.0)
	_finish("zombie")


func _hit_solid(hit: Dictionary) -> void:
	var what: Object = hit["collider"]
	var pos: Vector3 = hit["position"]
	if shooter is Player and is_instance_valid(shooter):
		GameCommands.combat.provoke(shooter, what)
	Sfx.play("arrow_hit", pos)
	Fx.burst("impact", pos, hit["normal"])
	EventBus.noise_emitted.emit(pos, IMPACT_NOISE)
	var soft := can_stick_to(what)
	if _roll_break(1.0 if soft else HARD_BREAK):
		Fx.burst("chips_wood", pos, hit["normal"])
		_finish("broken")
		return
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root == null:
		_finish("lost")
		return
	if soft:
		root.stick(item_id, Transform3D(global_basis, pos + velocity.normalized() * _depth()), "", durability)
		_finish("stuck")
	else:
		root.toss(item_id, 1, pos + (hit["normal"] as Vector3) * 0.2, velocity.bounce(hit["normal"]) * 0.08, durability)
		_finish("dropped")


## 박힐 수 있는가: 땅·벽·나무는 박히고, 바위·광맥·차·움직이는 문·사람에게서는 떨어진다.
static func can_stick_to(what: Object) -> bool:
	if what is ResourceNode:
		return HarvestDB.is_tree((what as ResourceNode).kind)
	if what is StructurePiece:
		return not (what as StructurePiece).is_door()
	return what is StaticBody3D and not (what is LootContainer or what is Survivor or what is VendingMachine)


func _depth() -> float:
	return float(spec.get("depth", STICK_DEPTH))


func _roll_break(mult: float) -> bool:
	return last_throw or rng.randf() < float(spec.get("break", 0.0)) * mult


func _finish(how: String) -> void:
	outcome = how
	set_physics_process(false)
	visible = false
	queue_free()
