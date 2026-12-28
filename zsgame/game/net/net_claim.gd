## 손님이 "내 화면에서 이것을 맞혔다"고 알리는 말: 눈의 자리, 그때 화면에 보이던 때, 맞은 것들.
## 방장은 쏜 사람의 말을 되도록 믿되, 그때 거기에 있었는지, 닿는 거리인지, 벽에 가리지 않았는지는 스스로 본다.
class_name NetClaim
extends RefCounted

const EYE_SLACK := 2.5  # 눈의 자리가 방장이 아는 것과 이만큼까지 달라도 된다(달리는 동안의 통신 지연)
const BODY_SLACK := 0.9  # 맞은 곳과 그때의 몸 사이
const REACH_SLACK := 1.2
const HEAD_SLACK := 0.35
const COVER_SLACK := 0.4  # 맞은 곳 바로 앞의 얇은 것은 가린 것으로 치지 않는다
const MOST_HITS := 16
const OLDEST_MS := 1000

## 방장이 받아들인 말의 수와 받지 않은 까닭마다의 수(점검용)
static var believed := 0
static var doubted: Dictionary = {}
const WALLS := 1 | 16

var eye := Vector3.ZERO
var seen := 0  ## 맞힐 때 화면에 보이던 때(방장의 시각, ms)
var hits: Array = []  ## [NetFoes의 번호(0 = 적이 아닌 것, 음수 = 사람: -1 - 자리), 맞은 곳, 법선, 머리인가]
## 던지거나 쏘아 날려 보낸 것
var from := Vector3.ZERO
var velocity := Vector3.ZERO


## 손님: 지금 내 자리에서.
static func here(player: Player) -> NetClaim:
	var c := NetClaim.new()
	c.eye = player.get_eye_position()
	c.seen = maxi(0, roundi(Net.foes.shown_time() * 1000.0))
	return c


## 광선이 맞은 것을 적는다. target = 맞은 적(Creature)이나 사람(PersonTarget), 없으면 null.
func add(at: Vector3, normal: Vector3, target: Object = null, head := false) -> void:
	var id := 0
	if target is Creature:
		id = (target as Creature).net_id
	elif target is PersonTarget:
		id = -1 - (target as PersonTarget).person.seat
	hits.append([id, at, normal, head])


func words() -> Array:
	return [eye, seen, hits, from, velocity]


## 받은 말. 모양이 다르면 null.
static func read(v: Variant) -> NetClaim:
	if not v is Array or v.size() != 5 or not (v[0] is Vector3 and v[1] is int and v[2] is Array and v[3] is Vector3 and v[4] is Vector3) or v[2].size() > MOST_HITS:
		return null
	if not (v[0].is_finite() and v[3].is_finite() and v[4].is_finite()):
		return null
	for h: Variant in v[2]:
		if not h is Array or h.size() != 4 or not (h[0] is int and h[1] is Vector3 and h[2] is Vector3 and h[3] is bool) or not (h[1].is_finite() and h[2].is_finite()):
			return null
	var c := NetClaim.new()
	c.eye = v[0]
	c.seen = v[1]
	c.hits = v[2]
	c.from = v[3]
	c.velocity = v[4]
	return c


# ---------------------------------------------------------------- 방장: 확인

## 받아들인 것들 [{position, normal, collider, target, head}]. 적이면 position은 그 적의 지금 자리로 옮긴 것이다.
## shot_from = 날아온 것이면 쏜 자리(없으면 지금 눈의 자리).
func accepted(player: Player, reach: float, most: int, shot_from: Variant = null) -> Array:
	var out: Array = []
	var stood: Vector3 = shot_from if shot_from != null else eye_of(player)
	for h: Array in hits.slice(0, most):
		if stood.distance_to(h[1]) > reach + REACH_SLACK:
			_doubt("far")
			continue
		if h[0] == 0:
			out.append(_world_hit(player, stood, h))
			continue
		var got := body_hit(h, player)
		if got.is_empty():
			continue
		if _sees(player, stood, h[1]) or _sees(player, player.get_eye_position(), h[1]):
			out.append(got)
			believed += 1
		else:
			_doubt("cover")
	return out


static func _doubt(why: String) -> void:
	doubted[why] = int(doubted.get(why, 0)) + 1


## 말한 눈의 자리. 방장이 아는 자리에서 너무 멀거나 벽 너머면 방장이 아는 자리.
func eye_of(player: Player) -> Vector3:
	var known := player.get_eye_position()
	return eye if known.distance_to(eye) <= EYE_SLACK and _sees(player, known, eye) else known


func _sees(player: Player, a: Vector3, b: Vector3) -> bool:
	var far := a.distance_to(b)
	if far < COVER_SLACK * 2.0:
		return true
	var q := PhysicsRayQueryParameters3D.create(a, a.move_toward(b, far - COVER_SLACK), WALLS, player.own_rids())
	return player.get_world_3d().direct_space_state.intersect_ray(q).is_empty()


## 적이나 사람을 맞혔다는 말 하나: 그때 그 자리에 있던 살아 있는 적이면 {position, …}, 아니면 {}. by = 맞혔다는 사람.
func body_hit(h: Array, by: Player) -> Dictionary:
	if h[0] < 0:
		return _person_hit(h, by)
	var c := Net.foes.body_of(h[0])
	if c == null or c.is_dead() or not c.is_active():
		_doubt("dead")
		return {}
	var now := Time.get_ticks_msec()
	var was: Vector3 = (Net.foes.notes[h[0]] as NetFoes.Note).place_at(clampi(seen, now - OLDEST_MS, now))
	var off: Vector3 = h[1] - was
	if Vector2(off.x, off.z).length() > c.body_radius() + BODY_SLACK or off.y < -0.6 or off.y > c.aim_height() * 2.0 + 0.8:
		_doubt("moved")
		return {}
	var head: bool = h[3] and off.y >= c.head_bottom_y() - c.global_position.y - HEAD_SLACK
	return {"position": c.global_position + off, "normal": h[2].normalized(), "collider": c, "target": c, "head": head}


func _person_hit(h: Array, by: Player) -> Dictionary:
	var p: NetPerson = Net.people.get(-1 - int(h[0]))
	if p == null or not p.target().could_be_hit(by, h[1]):
		_doubt("moved")
		return {}
	return {"position": h[1], "normal": h[2].normalized(), "collider": null, "target": p.target(), "head": h[3]}


## 적이 아닌 것을 맞힌 말: 무엇에 맞았는지는 방장의 월드에서 다시 본다.
func _world_hit(player: Player, stood: Vector3, h: Array) -> Dictionary:
	var to: Vector3 = h[1]
	var hit := player.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(stood, to + (to - stood).normalized() * 0.5, WALLS, player.own_rids()))
	return {"position": to, "normal": h[2].normalized(), "collider": hit.get("collider"), "target": null, "head": false}


## 날려 보낸 처음 자리와 속도: 눈앞이 아니거나 너무 빠르면 null.
func flight(player: Player, fastest: float) -> Variant:
	var stood := eye_of(player)
	if velocity.length() > fastest * 1.05 + 0.1 or stood.distance_to(from) > 1.0 or not _sees(player, stood, from):
		return null
	return [from, velocity]
