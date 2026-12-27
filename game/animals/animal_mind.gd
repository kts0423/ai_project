## 짐승의 판단: 살피기·달아나기·사냥·으름장·물러서기.
class_name AnimalMind
extends RefCounted

var me: Animal

const PACK_SHARE := 40.0  # 무리가 사냥감을 함께 쫓는 거리
const ZOMBIE_NEAR := 9.0
const GIVE_UP_SEC := 14.0
var _threat := Vector3.ZERO
var _lost := 0.0
var _was_after_player := false


func _init(o: Animal) -> void:
	me = o


## from에서 멀어지는 쪽으로 sec초 달아난다.
func flee(from: Vector3, sec: float) -> void:
	if me.state in [Animal.State.DEAD, Animal.State.INACTIVE, Animal.State.RIDDEN]:
		return
	_threat = from
	me._flee_left = maxf(sec, me._flee_left if me.state == Animal.State.FLEE else 0.0)
	if me.state != Animal.State.FLEE:
		me._set_state(Animal.State.FLEE)
		me._voice("scared")
		me._oneshot = "" if me._oneshot != "death" else me._oneshot
		_pick_escape()


## 달아날 곳: 위험에서 가장 멀어지는, 걸을 수 있는 자리.
func _pick_escape() -> void:
	var away := me.global_position - _threat
	away.y = 0.0
	away = away.normalized() if away.length() > 0.1 else Vector3.FORWARD.rotated(Vector3.UP, me._rng.randf() * TAU)
	var reach := 9.0 if me.cfg["mood"] == "timid" else 24.0
	var best := -INF
	for a: float in [0.0, 0.6, -0.6, 1.3, -1.3]:
		var at := me._ground(me.global_position + away.rotated(Vector3.UP, a + me._rng.randf_range(-0.25, 0.25)) * reach)
		var score := at.distance_to(_threat) - absf(a) * 1.5
		if at.distance_to(me.global_position) > 2.0 and score > best:
			best = score
			me._goal = at
	if best == -INF:
		me._goal = me.global_position + away * reach
	me.nav.set_target(me._goal)


func think_interval() -> float:
	if me.state in [Animal.State.HUNT, Animal.State.FLEE, Animal.State.WARN]:
		return 0.15
	return 0.3 if me._dist < 45.0 else 0.8


func think(player: Player, dt: float) -> void:
	if me.state == Animal.State.FLEE:
		if me.nav.finished or me.global_position.distance_to(me._goal) < 1.5:
			if me._flee_left > 0.0 and me.global_position.distance_to(_threat) < 30.0:
				_pick_escape()
			else:
				_calm_down()
		return
	match str(me.cfg["mood"]):
		"timid":
			_watch_timid()
		"steady":
			_watch_steady()
		"hunter":
			_think_hunter(player, dt)
		"warner":
			_think_warner(player, dt)


func _calm_down() -> void:
	me._flee_left = 0.0
	if me.ride == null or not me.ride.owned:  # 타던 말은 있던 자리로 돌아온다
		me.home = me.global_position
	me._rest(me._rng.randf_range(2.0, 6.0))


func _watch_timid() -> void:
	for player in Players.living():
		var r := float(me.cfg["sight"]) * (0.45 if player.is_crouching else (1.4 if player.is_sprinting else 1.0))
		if player.global_position.distance_to(me.global_position) < r:
			flee(player.global_position, 2.5)
			return
	var z := _nearest_danger(6.0, 9.0)
	if z != null:
		flee(z.global_position, 3.0)


func _watch_steady() -> void:
	var z := _nearest_danger(7.0, 17.0)
	if z != null:
		flee(z.global_position, 6.0)


## 가까운 좀비나 맹수.
func _nearest_danger(zombie_r: float, beast_r: float) -> Creature:
	var best: Creature = null
	var best_d := INF
	for a in Animal.everyone:
		var d := a.global_position.distance_to(me.global_position)
		if a.is_predator() and d < beast_r and d < best_d:
			best = a
			best_d = d
	var z := nearest_zombie(minf(zombie_r, best_d))
	return z if z != null else best


func nearest_zombie(r: float) -> Zombie:
	var best: Zombie = null
	for n in me.get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or not z.is_active() or z.is_dead():
			continue
		var d := z.global_position.distance_to(me.global_position)
		if d < r:
			r = d
			best = z
	return best


## 플레이어가 보이는가(웅크리면 가까이까지 모른다).
func notices(p: Player, dist: float) -> bool:
	var r := sight_range()
	if p.is_crouching:
		r *= 0.5
	r *= p.flashlight.exposure()
	if dist > r:
		return false
	if dist > r * 0.45:
		var to := p.global_position - me.global_position
		to.y = 0.0
		if rad_to_deg((-me.global_transform.basis.z).angle_to(to)) > 105.0:
			return false
	return _clear_view(p.get_eye_position())


func sight_range() -> float:
	return float(me.cfg.get("night_sight", me.cfg["sight"])) if WorldTime.is_night() else float(me.cfg["sight"])


func _clear_view(at: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(me.global_position + Vector3.UP * float(me.cfg["eye"]), at, Creature.LAYER_WORLD | Creature.LAYER_STRUCTURE)
	return me.get_world_3d().direct_space_state.intersect_ray(q).is_empty()


## 다가가지 않는 곳: 안전 거점과 타오르는 모닥불 곁.
func _off_limits(at: Vector3) -> bool:
	var sys := me.get_parent() as AnimalSystem
	return sys != null and sys.is_off_limits(at)


func pack() -> Array[Animal]:
	var out: Array[Animal] = []
	for a in Animal.everyone:
		if a.herd == me.herd and a.type_id == me.type_id and a.global_position.distance_to(me.global_position) < PACK_SHARE:
			out.append(a)
	return out


func share_prey() -> void:
	if not is_instance_valid(me.prey):
		return
	for a in pack():
		if a != me and a.prey == null and a._shy <= 0.0 and a.state != Animal.State.FLEE:
			a._angry = maxf(a._angry, me._angry)
			a._howled = true
			a.mind.hunt(me._get_player() if _was_after_player else me.prey)


## 사냥감 정하기. 탄 사람은 말을 노린다.
func hunt(target: Node3D) -> void:
	if target == me or target == null:
		return
	_was_after_player = target is Player
	if _was_after_player and (target as Player).seat.mount != null:
		target = (target as Player).seat.mount
	if target != me.prey:
		_lost = 0.0
	me.prey = target
	if me.state != Animal.State.HUNT:
		me._set_state(Animal.State.HUNT)
		me._company = maxi(me._company, pack().size())
		me._goal = target.global_position
		me.nav.set_target(me._goal)
		me._voice("angry")


## n은 이미 지워진 것일 수 있다(쫓던 사람이 방을 나갔다). 지워진 것은 종류를 정한 자리에 넘기거나 is로 물을 수 없어 Variant로 받는다.
static func _alive(n: Variant) -> bool:
	if not is_instance_valid(n) or not (n as Node3D).is_inside_tree():
		return false
	if n is Player:
		return not (n as Player).stats.dead
	return n is Creature and (n as Creature).is_active() and not (n as Creature).is_dead()


func _think_hunter(player: Player, dt: float) -> void:
	if me.state == Animal.State.HUNT:
		_chase(dt)
		return
	if player != null and not player.stats.dead and me._shy <= 0.0 and not _off_limits(player.global_position):
		var d := player.global_position.distance_to(me.global_position)
		if (me._angry > 0.0 or WorldTime.is_night() or d < float(me.cfg["alone_range"]) or pack().size() >= 2) and notices(player, d):
			hunt(player)
			if not me._howled and d > 11.0:
				call_out()
			me._howled = true
			share_prey()
			return
	var z := nearest_zombie(ZOMBIE_NEAR)
	if z != null:
		hunt(z)
		share_prey()
		return
	if me._sated > 0.0:
		return
	for a in Animal.everyone:
		if (me.cfg["hunts"] as Array).has(a.type_id) and not a.is_ridden() and not (a.ride != null and a.ride.owned) and a.global_position.distance_to(me.global_position) < 22.0 and _clear_view(a.global_position + Vector3.UP * a.aim_height()):
			hunt(a)
			share_prey()
			return


func _think_warner(player: Player, dt: float) -> void:
	if me.state == Animal.State.HUNT:
		_chase(dt)
		return
	var z := nearest_zombie(ZOMBIE_NEAR)
	if z != null:
		hunt(z)
		return
	var d := player.global_position.distance_to(me.global_position) if player != null else INF
	if player == null or player.stats.dead or me._shy > 0.0 or _off_limits(player.global_position) or not notices(player, d):
		me._warned = maxf(0.0, me._warned - dt * 0.5)
		if me.state == Animal.State.WARN and me._oneshot != "call":
			me._rest(3.0)
		return
	if me.state != Animal.State.WARN:
		me._set_state(Animal.State.WARN)
		me._speed = 0.0
		me.nav.reset()
		me._voice("angry")
	me._face_to(player.global_position)
	if d < sight_range() * 0.75:
		if not me._howled:
			me._howled = true
			call_out()
		me._warned += dt
	if me._oneshot != "call" and (d < float(me.cfg["charge_range"]) or (me._warned > float(me.cfg["warn_sec"]) and d < float(me.cfg["charge_range"]) * 1.6)):
		hunt(player)


func _chase(dt: float) -> void:
	# 탔던 사람이 내리면 말 대신 그 사람을, 올라타면 말을 노린다
	var p := me._get_player()
	if _was_after_player and _alive(p):
		hunt(p)
	if not _alive(me.prey):
		if is_instance_valid(me.prey) and me.prey is Animal and (me.prey as Animal).is_dead():
			me._sated = Animal.SATED_SEC
		_stop_hunt(0.0)
		return
	var at := me.prey.global_position
	var d := at.distance_to(me.global_position)
	if (me.prey is Player or (me.prey is Animal and (me.prey as Animal).is_ridden())) and _off_limits(at):
		_stop_hunt(GIVE_UP_SEC, true)
		return
	var seen := _clear_view(at + Vector3.UP * (1.2 if me.prey is Player else 0.6))
	_lost = 0.0 if seen else _lost + dt
	if d > float(me.cfg["lose_range"]) or _lost > float(me.cfg["lose_sec"]):
		_stop_hunt(3.0)
		return
	if d > float(me.cfg["attack"]["range"]) + 0.7 and me.nav.finished:  # 바위나 지붕 위라 닿을 수 없다
		me._stuck += dt
		if me._stuck > 2.5:
			_stop_hunt(GIVE_UP_SEC, true)
			return
	elif me._speed == 0.0 or not me.nav.finished:
		me._stuck = 0.0
	if me._dodge_left <= 0.0 and _lost < 1.5:  # 놓치면 마지막으로 본 곳까지 간다
		me._goal = at
		me.nav.set_target(me._goal)


## 쫓기를 그만둔다. shy초 동안 플레이어를 다시 쫓지 않는다.
func _stop_hunt(shy: float, away := false) -> void:
	var from := me.prey.global_position if me.prey != null and is_instance_valid(me.prey) else me.global_position
	me.prey = null
	me._shy = maxf(me._shy, shy)
	me._warned = 0.0
	me._howled = false
	me._bite_left = -1.0
	me._dodge_left = 0.0
	if away:
		flee(from, 5.0)
	else:
		me.home = me.global_position
		me._rest(2.0)


## 플레이어가 침대에서 깨어날 때: 곁에 있던 사나운 짐승은 물러나 shy초 동안 다시 덤비지 않는다.
func back_off(from: Vector3, shy: float) -> void:
	if me.is_target() and me.state != Animal.State.RIDDEN:
		_stop_hunt(shy)
		flee(from, 6.0)


## 울기(늑대)·일어서서 포효(곰). 그동안은 제자리.
func call_out() -> void:
	if not me.cfg.has("call"):
		return
	me._oneshot = ""
	me.figure.start_oneshot("call")
	Net.world.sound(str(me.cfg["call"]["sound"]), me.global_position + Vector3.UP)
