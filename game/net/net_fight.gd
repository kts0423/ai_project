## 싸움에서 오가는 것 가운데 몸이 아닌 것: 날아가는 화살·폭탄·침, 포탑의 불꽃, 폭발, 습격의 진행.
## 방장이 정한 일을 손님의 화면에 보일 뿐이고, 다치거나 부서지는 것은 방장의 월드에서만 셈한다.
class_name NetFight
extends NetPart

const SEE := 130.0
const RAID_EVERY := 1.0

var blasts := 0  ## 보인 폭발의 수(점검용)
var last_blast := Vector3.ZERO
var _raid_left := 0.0
var _raid_said: Array = []


func tick(delta: float) -> void:
	if net.role != NetSession.Role.HOST:
		return
	_raid_left -= delta
	var rd := _raid()
	if rd == null:
		return
	var now := rd.short_state()
	if now != _raid_said and (_raid_left <= 0.0 or _raid_said.is_empty() or now.slice(0, 5) != _raid_said.slice(0, 5)):
		_raid_left = RAID_EVERY
		_raid_said = now
		_to_all(_raid_is, [now])


## 새로 들어온 손님에게도 지금의 습격을 알린다.
func welcome(p: NetPerson) -> void:
	if _raid() != null:
		_to(p, _raid_is, [_raid().short_state()])


func clear() -> void:
	_raid_said = []


func _raid() -> RaidDirector:
	return get_tree().get_first_node_in_group("raid_director") as RaidDirector


func _near(at: Vector3, what: Callable, args: Array, besides: NetPerson = null) -> void:
	if net.role != NetSession.Role.HOST:
		return
	for p in net.guests():
		if p != besides and p.body.global_position.distance_to(at) < SEE:
			_to(p, what, args)


# ---------------------------------------------------------------- 방장: 알리기

## 특수 좀비가 침이나 돌을 던졌다.
func spit(zombie: Zombie, from: Vector3, velocity: Vector3) -> void:
	if velocity != Vector3.ZERO:
		_near(from, _spit, [zombie.type_id, from, velocity])


func turret(piece: StructurePiece, aim: Vector3) -> void:
	_near(aim, _turret, [piece.piece_id, aim])


## 화살이나 던진 창. besides = 제 화면에서 이미 날린 사람.
func arrow(item: String, from: Vector3, velocity: Vector3, besides: NetPerson = null) -> void:
	_near(from, _arrow, [item, from, velocity], besides)


func bomb(item: String, from: Vector3, velocity: Vector3, besides: NetPerson = null) -> void:
	_near(from, _bomb, [item, from, velocity], besides)


## 신호 연막탄이 연기를 뿜기 시작했다.
func smoke(at: Vector3) -> void:
	_to_all(_smoke, [at])


func blast(center: Vector3, radius: float, push: float) -> void:
	_near(center, _blast, [center, radius, push])


# ---------------------------------------------------------------- 손님: 보이기

@rpc("authority", "call_remote", "reliable", 4)
func _spit(type: String, from: Vector3, velocity: Vector3) -> void:
	var sp := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	var spec: Dictionary = (ZombieDB.get_type(type).get("special", {}) as Dictionary).get("ranged", {})
	if _mirror() != null and sp != null and not spec.is_empty() and from.is_finite() and velocity.is_finite():
		sp.projectiles.send(from, velocity, spec)


@rpc("authority", "call_remote", "reliable", 4)
func _turret(id: int, aim: Vector3) -> void:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var piece := fs.machine_piece(id) if _mirror() != null and fs != null else null
	if piece != null and aim.is_finite():
		fs.turrets.show_shot(piece, aim)


@rpc("authority", "call_remote", "reliable", 4)
func _arrow(item: String, from: Vector3, velocity: Vector3) -> void:
	if _mirror() != null and not Arrow.spec_of(item).is_empty() and from.is_finite() and velocity.is_finite():
		Arrow.shoot(_mirror().get_parent(), item, from, velocity, null, null).part = Arrow.Part.SHOW


@rpc("authority", "call_remote", "reliable", 4)
func _bomb(item: String, from: Vector3, velocity: Vector3) -> void:
	if _mirror() != null and not ItemDB.get_throwable(item).is_empty() and from.is_finite() and velocity.is_finite():
		ThrownBomb.throw(_mirror().get_parent(), item, from, velocity).only_shown = true


@rpc("authority", "call_remote", "reliable", 4)
func _blast(center: Vector3, radius: float, push: float) -> void:
	if _mirror() != null and center.is_finite() and radius > 0.0 and radius < 50.0:
		blasts += 1
		last_blast = center
		Blast.show(_mirror(), center, radius, clampf(push, 0.0, 40.0))


@rpc("authority", "call_remote", "reliable", 4)
func _smoke(at: Vector3) -> void:
	if _mirror() != null and at.is_finite():
		var spot := Node3D.new()
		_mirror().get_parent().add_child(spot)
		spot.global_position = at
		SmokeSignal.puff(spot)


@rpc("authority", "call_remote", "reliable", 4)
func _raid_is(state: Array) -> void:
	if _mirror() != null and _raid() != null and state.size() == 6 and state[0] is bool and state.slice(1).all(func(n: Variant) -> bool: return n is int):
		_raid().follow(state)
