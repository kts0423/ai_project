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
## 함께 하기에서 맡은 일. ALL = 스스로 다 정함(방장·혼자), GUESS = 쏜 손님의 화면(맞힌 적을 방장에게 알림),
## WAIT = 방장의 월드에서 그 말을 기다림(적은 지나친다), SHOW = 다른 사람의 화면(보이기만 함)
enum Part {ALL, GUESS, WAIT, SHOW}
const WAIT_SEC := 0.5  # 벽에 닿은 뒤, 그 앞에서 적에게 맞았다는 말이 올 때까지 기다리는 시간
const PATH_SLACK := 1.6  # 맞았다는 곳이 날아온 길에서 이만큼까지 떨어져도 된다
const SHOWN_STUCK := 0.8  # 손님 화면에서, 방장의 것이 박힐 때까지 남겨 두는 시간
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
var part := Part.ALL
var number := 0  # GUESS: 쏠 때의 부탁 번호
var asker: NetPerson = null  # WAIT: 쏜 손님
var _wait := 0.0
var _met: Dictionary = {}  # WAIT: 닿은 벽
var _path: PackedVector3Array = []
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
	if not _met.is_empty():
		_wait -= delta
		if _wait <= 0.0:
			_hit_solid(_met)
		return
	if part == Part.WAIT:
		_path.append(global_position)
	velocity.y -= _gravity * delta
	var from := global_position
	var to := from + velocity * delta
	var skip: Array[RID] = []
	if is_instance_valid(shooter) and shooter is Player:
		skip = (shooter as Player).own_rids()
	elif is_instance_valid(shooter) and shooter is CollisionObject3D:
		skip.append((shooter as CollisionObject3D).get_rid())
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, MASK if part != Part.WAIT else 1 | 16, skip))
	if is_instance_valid(shooter) and shooter is Player and part != Part.WAIT:
		var friend := PersonTarget.on_way(shooter, from, to if hit.is_empty() else hit["position"])
		if not friend.is_empty():
			_meet_person(friend)
			return
	if hit.is_empty():
		global_transform = Transform3D(facing(velocity), to)
		_check_water(to)
		if left <= 0.0:
			_finish("lost")
		return
	global_transform = Transform3D(facing(velocity), hit["position"])
	var target := ZombieHitbox.owner_of(hit["collider"])
	if part == Part.WAIT:
		_met = hit
		_wait = WAIT_SEC
	elif part != Part.ALL:
		_show_hit(target as Creature, hit)
	elif target is Creature:
		_hit_body(target, hit["position"], hit["normal"], target.is_head_hit(hit["position"]))
	else:
		_hit_solid(hit)


## 서로의 공격을 켠 방에서 다른 사람에게 닿았다.
func _meet_person(hit: Dictionary) -> void:
	global_transform = Transform3D(facing(velocity), hit["position"])
	if part == Part.SHOW:
		_finish("zombie")
	elif part == Part.GUESS:
		_claim_hit(hit["target"], hit["position"], hit["normal"], hit["head"])
	else:
		_hit_person(hit["target"], hit["position"], hit["normal"], hit["head"])


## 손님의 화면: 소리와 모습만. 내가 쏜 것이면 맞힌 적을 방장에게 알린다.
func _show_hit(target: Creature, hit: Dictionary) -> void:
	if part == Part.SHOW:
		_finish("zombie" if target != null else "stuck")
		return
	if target == null:
		Sfx.play("arrow_hit", hit["position"])
		Fx.burst("impact", hit["position"], hit["normal"])
		if can_stick_to(hit["collider"]):
			_met = hit
			_wait = SHOWN_STUCK
			set_physics_process(false)
			get_tree().create_timer(SHOWN_STUCK, false).timeout.connect(_finish.bind("stuck"))
		else:
			_finish("dropped")
		return
	_claim_hit(target, hit["position"], hit["normal"], target.is_head_hit(hit["position"]))


## 손님: 맞혔다고 방장에게 알리고 맞은 것을 먼저 보인다. target = Creature나 PersonTarget.
func _claim_hit(target: Object, pos: Vector3, normal: Vector3, head: bool) -> void:
	var mine := NetClaim.here(shooter as Player)
	mine.add(pos, normal, target, head)
	Net.body.guess(shooter as Player, &"request_arrow_hit", [number, mine])
	target.take_damage(1.0, shooter)
	target.hit_fx(pos, normal)
	Sfx.play("arrow_hit", pos, -4.0)
	_finish("zombie")


## 방장: 쏜 손님이 적에게 맞았다고 한다. 날아온 길 위이고 그때 거기에 있던 적이면 맞은 것이다.
func told_hit(claim: NetClaim) -> void:
	if part != Part.WAIT or not outcome.is_empty():
		return
	var got := claim.body_hit(claim.hits[0], shooter as Player if is_instance_valid(shooter) else null)
	if got.is_empty() or _off_path(claim.hits[0][1]) > PATH_SLACK:
		return
	if got["target"] is PersonTarget:
		_hit_person(got["target"], got["position"], got["normal"], got["head"])
	else:
		_hit_body(got["target"], got["position"], got["normal"], got["head"])


## 이 자리가 지나온 길(과 곧 지날 길)에서 떨어진 거리.
func _off_path(at: Vector3) -> float:
	var way := _path.duplicate()
	way.append(global_position)
	if _met.is_empty():
		var p := global_position
		var v := velocity
		for i in 12:  # 손님의 화면에서는 조금 더 날아갔을 수 있다
			v.y -= _gravity / 30.0
			p += v / 30.0
			way.append(p)
	var best := INF
	for i in way.size() - 1:
		best = minf(best, Geometry3D.get_closest_point_to_segment(at, way[i], way[i + 1]).distance_to(at))
	return best


func _check_water(at: Vector3) -> void:
	if in_water or _gen == null or at.y >= _gen.water_level(at.x, at.z) or not _gen.atlas.basement_at(at).is_empty():
		return
	in_water = true
	velocity *= WATER_SLOW
	Sfx.play("splash", at, -8.0)


func _hit_body(z: Creature, pos: Vector3, normal: Vector3, head: bool) -> void:
	var dir := velocity.normalized()
	var dmg := float(spec["damage"]) * power * (WATER_SLOW if in_water else 1.0)
	var pierce := float(spec.get("pierce", 0.0)) * power
	if head:
		dmg *= headshot
		pierce = dmg
	var broke := _roll_break(1.0)
	if not broke:
		z.lodge_arrow(item_id, Transform3D(global_basis, pos + dir * _depth()), durability)
	z.note_hit(pos, dir * dmg * Creature.HIT_PUSH)
	z.take_damage(dmg, shooter if is_instance_valid(shooter) else null, minf(pierce, dmg))
	z.hit_fx(pos, normal)
	Net.world.sound("arrow_hit", pos, -4.0, asker)
	_finish("zombie")


## 사람에게 맞은 것은 부러지지 않았으면 발밑에 떨어진다.
func _hit_person(who: PersonTarget, pos: Vector3, normal: Vector3, head: bool) -> void:
	who.hurt_by(float(spec["damage"]) * power * (WATER_SLOW if in_water else 1.0) * (headshot if head else 1.0), shooter if is_instance_valid(shooter) else null, "arrow")
	who.hit_fx(pos, normal)
	Net.world.sound("arrow_hit", pos, -4.0, asker)
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if not _roll_break(1.0) and root != null:
		root.toss(item_id, 1, pos + normal * 0.45, Vector3.ZERO, durability)
	_finish("zombie")


func _hit_solid(hit: Dictionary) -> void:
	var what: Object = hit["collider"] if is_instance_valid(hit["collider"]) else null
	var pos: Vector3 = hit["position"]
	if is_instance_valid(shooter) and shooter is Player:
		GameCommands.combat.provoke(shooter, what)
	Net.world.sound("arrow_hit", pos, 0.0, asker)
	Net.world.burst("impact", pos, hit["normal"], asker)
	EventBus.noise_emitted.emit(pos, IMPACT_NOISE)
	var soft := can_stick_to(what)
	if _roll_break(1.0 if soft else HARD_BREAK):
		Net.world.burst("chips_wood", pos, hit["normal"])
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
