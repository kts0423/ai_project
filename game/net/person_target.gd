## 방에 있는 다른 사람을 맞히는 일(방 규칙 friendly_fire를 켰을 때만). 사람은 서로의 물리 세계에 몸이 없으므로
## 화면에 보이는 자리로 셈하고, 다치는 것은 방장이 정한다. 적(Creature)처럼 take_damage·hit_fx·is_head_hit을 가진다.
class_name PersonTarget
extends RefCounted

const RADIUS := 0.34
const TALL := 1.8
const LOW := 1.25  # 앉았을 때
const HEAD := 0.3  # 위에서 이만큼은 머리
const SHARE := 0.5  # 같은 무기로 사람이 받는 피해는 좀비의 절반
const SLACK := 2.5  # 방장: 맞았다는 곳과 지금 아는 몸 사이. 달리는 동안의 통신 지연
const BLEED_FROM := 18.0
const BLEED_CHANCE := 0.35

## 사람이 과녁을 가지고 있으므로 약하게 가리킨다(서로 붙들면 둘 다 지워지지 않는다).
var person: NetPerson:
	get:
		return _ref.get_ref() as NetPerson
var _ref: WeakRef


func _init(p: NetPerson) -> void:
	_ref = weakref(p)


## 지금 다칠 수 있는가: 들어와 있고, 쓰러지지 않았고, 안전 지대가 아니다.
func is_open() -> bool:
	var it := _whose()
	if not person.here or it == null and person.shown == null or it != null and (it.stats.dead or it.unnoticed) or person.shown != null and person.shown.has(PersonPose.DEAD):
		return false
	var land := Net.chunks()
	return land == null or land.gen == null or not SafeZone.covers(land.gen, feet())


func feet() -> Vector3:
	if is_instance_valid(person.view):
		return person.view.global_position
	return _whose().global_position if _whose() != null else Vector3.INF


func height() -> float:
	var low: bool = person.shown.flags & (PersonPose.CROUCH | PersonPose.SEATED) != 0 if person.shown != null else _whose() != null and _whose().is_crouching
	return LOW if low else TALL


func is_head_hit(pos: Vector3) -> bool:
	return pos.y > feet().y + height() - HEAD


## from에서 to까지 가는 길에 있는 가장 가까운 사람 {position, normal, collider(null), target, head}. 없으면 {}.
static func on_way(shooter: Player, from: Vector3, to: Vector3) -> Dictionary:
	if not Net.friendly_fire():
		return {}
	var best := {}
	for p: NetPerson in Net.people.values():
		if p.body == shooter and shooter != null or p.seat == Net.my_seat and shooter == Players.me():
			continue
		var t := p.target()
		if not t.is_open() or is_instance_valid(p.view) and not p.view.visible:
			continue
		var h := t.height()
		var mid := t.feet() + Vector3.UP * h * 0.5
		var met := Geometry3D.segment_intersects_cylinder(_tip(from - mid), _tip(to - mid), h, RADIUS)
		if met.is_empty():
			continue
		var at: Vector3 = _tip(met[0]) + mid
		if best.is_empty() or from.distance_squared_to(at) < from.distance_squared_to(best["position"]):
			best = {"position": at, "normal": _tip(met[1]), "collider": null, "target": t, "head": t.is_head_hit(at)}
	return best


## 엔진의 셈은 원기둥이 z축으로 누워 있는 것으로 치므로 y와 z를 바꿔 넣고 꺼낸다.
static func _tip(v: Vector3) -> Vector3:
	return Vector3(v.x, v.z, v.y)


## 방장: 손님이 이 사람을 맞혔다는 말이 맞을 만한가.
func could_be_hit(by: Player, at: Vector3) -> bool:
	if not Net.friendly_fire() or not is_open() or _whose() == by:
		return false
	var off := at - _whose().global_position
	return Vector2(off.x, off.z).length() <= RADIUS + SLACK and off.y > -SLACK and off.y < TALL + SLACK


## 방장의 월드에 있는 이 사람의 몸. 손님의 화면에서 남이면 null.
func _whose() -> Player:
	if person.seat == Net.my_seat:
		return Players.me()
	return person.body if is_instance_valid(person.body) else null


## 준 피해. 손님의 화면에서는 어림이고 아무것도 바뀌지 않는다.
func take_damage(amount: float, by: Node3D, _pierce := 0.0) -> float:
	return hurt_by(amount, by, "bullet" if by is Player and ItemDB.is_gun((by as Player).equipped_id) else "swing")


## kind = 맞은 방식(survival.json armor.hits, PlayerWaking.DEATH_CAUSES).
func hurt_by(amount: float, by: Node3D, kind: String) -> float:
	var hurt := amount * SHARE
	if not Net.is_host() or _whose() == null:
		return hurt
	if is_instance_valid(by):
		_whose().on_screen(EventBus.player_shot_from, by.global_position)
	_whose().apply_damage(hurt, hurt >= BLEED_FROM and randf() < BLEED_CHANCE, false, kind)
	return hurt


func hit_fx(pos: Vector3, normal: Vector3, _sound := true) -> void:
	Net.world.sound("hit_flesh", pos, 0.0, Net.asking)
	Net.world.burst("blood", pos, normal, Net.asking)
