## 과학자의 싸움: 숨을 곳 고르기·내다보기·돌아가기·좀비 상대.
class_name ScientistTactics
extends RefCounted

var me: Scientist

const MATE_NEARER := 0.8  # 동료가 플레이어보다 이 배율만큼 가까워야 먼저 쏜다
const AIM_SEC := 0.35  # 내다본 뒤 첫 발까지 적어도 이만큼
var _side_at := 0.0
var _mate_burst := 0


func _init(o: Scientist) -> void:
	me = o


## 곁의 좀비: 가까우면 등 뒤라도 알고, 멀면 보여야 한다. 망루에 있으면 상관하지 않는다.
func find_zombie() -> void:
	me.foe = null
	if me.is_fixed() and not me.is_ally():
		return
	var near := float(ScientistDB.senses("zombie_near"))
	var best := near if (me.state == Scientist.State.COMBAT and me.squad.unseen_for < 3.0) or not Scientist.is_watched(me.global_position) else float(me.cfg.get("zombie_sight", ScientistDB.senses("zombie_sight")))
	var eye := me.get_eye_position()
	for n in me.get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or not z.is_active() or z.is_dead():
			continue
		var d := z.global_position.distance_to(me.global_position)
		if d >= best or (d > near and me._off_axis(z.global_position) > float(me.cfg["fov_deg"]) * 0.5):
			continue
		if not AreaHit.is_covered(me.get_world_3d().direct_space_state, eye, z.global_position + Vector3.UP * Scientist.CHEST):
			best = d
			me.foe = z
	if me.foe == null and not me.is_ally():
		_find_mate(eye)


## 플레이어와 함께 온 동료: 싸우는 중에 플레이어보다 가깝거나 플레이어가 안 보이면 동료를 쏜다. 아직 싸움 전이면 수상히 여긴다.
func _find_mate(eye: Vector3) -> void:
	var p := me._get_player()
	var fighting := me.state == Scientist.State.COMBAT
	var best := float(me.cfg["sight_range"]) * (1.0 if fighting else 0.6)
	if fighting and me.sees_player and p != null:
		best = minf(best, p.global_position.distance_to(me.global_position) * MATE_NEARER)
	var pick: SettlerBody = null
	for b in SettlerBody.everyone:
		if not b.is_target() or not b.who.is_escorting():
			continue
		var d := b.global_position.distance_to(me.global_position)
		if d >= best or not fighting and me._off_axis(b.global_position) > float(me.cfg["fov_deg"]) * 0.5:
			continue
		if not AreaHit.is_covered(me.get_world_3d().direct_space_state, eye, b.global_position + Vector3.UP * Scientist.CHEST):
			best = d
			pick = b
	if pick == null:
		return
	if fighting:
		me.foe = pick
		me.squad.report(me, pick.global_position)
	elif me.state != Scientist.State.SUSPECT:
		me.suspect(pick.global_position)


# ---------------------------------------------------------------- 교전

func fight(p: Player, delta: float) -> void:
	me._face = me.squad.last_seen
	var dist := me.global_position.distance_to(me.squad.last_seen)
	match me.act:
		Scientist.Act.NONE:
			_sidestep()
			if me.act_time >= me._wait:
				_choose_spot(dist)
		Scientist.Act.MOVE:
			me.crouched = false
			me._face = Vector3.INF
			me._go(me.spot["pos"], float(me.cfg["run_speed"]))
			if me._arrived(me.spot["pos"]) and me.spot.get("open", false):
				me.spot = {}
				me._set_act(Scientist.Act.HOLD)
			elif me._arrived(me.spot["pos"]):
				me._set_act(Scientist.Act.HIDE, me._rng.randf_range(0.2, 0.7))
			elif not me._path_checked and me.nav.has_path() and not me.nav.in_flight and not me.nav.queued:
				me._path_checked = true
				if _path_length() > me.global_position.distance_to(me.spot["pos"]) * 2.2 + 8.0:  # 벽 너머라 한참 돌아야 한다
					me._avoid.append(me.spot["pos"])
					me.leave_spot()
			elif me.act_time > 9.0 or (me.sees_player and dist < 5.0):
				me.spot = {}
				me._set_act(Scientist.Act.HOLD)
		Scientist.Act.HIDE:
			_hide(p, delta)
		Scientist.Act.PEEK:
			_peek(delta)
		Scientist.Act.FIRE:
			me.rifle.fire_at_player(p, delta)
		Scientist.Act.HOLD:
			me.crouched = false
			_sidestep()
			if me.mag <= 0:
				me.rifle.start_reload()
				me._set_act(Scientist.Act.NONE, 0.2)
			elif me.sees_player and me.tracked_for >= AIM_SEC and me.squad.take_turn(me):
				me.rifle.start_burst(false)
			elif me.act_time > 2.0:
				me._set_act(Scientist.Act.NONE)
		Scientist.Act.ADVANCE:
			me.crouched = false
			if me.mag <= 0:
				me.rifle.start_reload()
			me._go(me.squad.last_seen, float(me.cfg["walk_speed"]) * 1.5)
			if me.sees_player:
				me._face = me.squad.last_seen
				if me.reload_left <= 0.0 and me.tracked_for >= AIM_SEC and me.squad.take_turn(me):
					me.rifle.start_burst(false)
			if me.act == Scientist.Act.ADVANCE and (dist < float(me.cfg["keep"][0]) or me.act_time > 5.0):
				me._set_act(Scientist.Act.HOLD)


func _choose_spot(dist: float) -> void:
	if me.is_fixed():
		me.spot = {"pos": me.post["pos"], "peek": me.post["pos"], "low": true}
		me._set_act(Scientist.Act.HIDE, me._rng.randf_range(0.2, 0.8))
		return
	var keep: Array = me.cfg["keep"]
	if me.cfg.has("push") and dist > float(keep[0]) and me.reload_left <= 0.0 and me.mag > 0 and me._rng.randf() < 0.45:
		me._set_act(Scientist.Act.ADVANCE)
		return
	var opts := {"radius": 15.0, "keep": keep, "avoid": me.squad.taken_spots(me) + me._avoid}
	if me.squad.flanker == me:
		if me.squad.flank_angle(me, me.global_position) < ScientistDB.squad("flank_deg") * 0.75 and _go_flanking(opts):
			return
		opts["from_dir"] = me.squad.front_dir(me)
		opts["min_deg"] = ScientistDB.squad("flank_deg")
	elif me.squad.unseen_for > 2.5:  # 안 보이면 거리를 좁힌다
		opts["keep"] = [float(keep[0]) * 0.7, maxf(float(keep[0]), dist * 0.7)]
	me.squad.cover.request(me.global_position, float(opts["radius"]))
	var found := me.squad.cover.find(me.get_world_3d().direct_space_state, me.global_position, me.squad.threat_eye(), opts, me._rng)
	if not found.is_empty():
		me.spot = found
		me._path_checked = false
		me._set_act(Scientist.Act.MOVE)
	elif me.squad.cover.pending() > 0 and not me.sees_player:
		me._set_act(Scientist.Act.NONE, 0.25)  # 아직 둘레를 재는 중
	elif dist > float(me.gun["far"]) or not me.sees_player:
		me._set_act(Scientist.Act.ADVANCE)
	else:
		me._set_act(Scientist.Act.HOLD)


## 숨을 곳이 없을 때 그냥 서 있지 않고 옆으로 조금씩 움직인다.
func _sidestep() -> void:
	if not me.sees_player or me.is_fixed():
		return
	if me._side_to == Vector3.INF or _at(me._side_to) or me.act_time - _side_at > 1.2 or me.act_time < _side_at:
		_side_at = me.act_time
		var to := me.squad.last_seen - me.global_position
		to.y = 0.0
		var side := to.normalized().cross(Vector3.UP) * (1.0 if me._rng.randf() < 0.5 else -1.0)
		var on_nav: Variant = me.squad.cover.snap(me.global_position + side * me._rng.randf_range(1.0, 1.8), 0.4)
		me._side_to = on_nav if on_nav != null else Vector3.INF
	if me._side_to != Vector3.INF:
		_step_to(me._side_to)


## 옆으로 돌 자리를 정하고 달린다. 갈 곳이 없으면 false.
func _go_flanking(opts: Dictionary) -> bool:
	var points := me.squad.flank_points(me)
	if points.is_empty():
		return false
	var near := opts.merged({"radius": ScientistSquad.FLANK_AREA}, true)
	for p in points:
		me.squad.cover.request(p, ScientistSquad.FLANK_AREA)
		var found := me.squad.cover.find(me.get_world_3d().direct_space_state, p, me.squad.threat_eye(), near, me._rng)
		if not found.is_empty() and me.squad.flank_angle(me, found["pos"]) > ScientistDB.squad("flank_deg") * 0.75:
			me.spot = found
			break
	if me.spot.is_empty():
		me.spot = {"pos": points[0], "open": true}
	me._path_checked = false
	me._set_act(Scientist.Act.MOVE)
	return true


func _path_length() -> float:
	var sum := 0.0
	for i in range(me.nav.index, me.nav.path.size() - 1):
		sum += me.nav.path[i].distance_to(me.nav.path[i + 1])
	return sum


func _hide(p: Player, delta: float) -> void:
	me.crouched = true
	if not _at(me.spot["pos"]):  # 내다보던 자리에서 돌아온다
		_step_to(me.spot["pos"])
	if me.reload_left <= 0.0 and me.mag < int(me.gun["burst"][1]):
		me.rifle.start_reload()
	# 옆으로 돌아온 플레이어에게 드러났으면 자리를 옮긴다
	if me.sees_player and p != null and not me.is_fixed() and _at(me.spot["pos"]) and not AreaHit.is_covered(me.get_world_3d().direct_space_state, p.get_eye_position(), me.global_position + Vector3.UP * CoverMap.LOW):
		me._exposed_for += delta
		if me._exposed_for > 0.45:
			me.leave_spot()
			return
	if me.reload_left <= 0.0 and me.act_time >= me._wait and me.squad.take_turn(me):
		me._set_act(Scientist.Act.PEEK)


func _peek(delta: float) -> void:
	me.crouched = false
	if not _at(me.spot["peek"]):
		_step_to(me.spot["peek"])
		if me.act_time < 1.5:
			return
	me._aim_time += delta
	var need := maxf(AIM_SEC, float(me.cfg.get("glint", 0.0)))
	me.figure.show_glint(me.sees_player and me.cfg.has("glint"))
	if me.sees_player and me._aim_time >= need:
		me.rifle.start_burst(false)
	elif not me.sees_player and me._aim_time > need + 0.9:
		if me.squad.unseen_for < 3.0 and not me.cfg.has("glint") and me._rng.randf() < 0.5:
			me.rifle.start_burst(true)  # 숨은 자리에 견제 사격
			return
		me._misses += 1
		me.squad.give_turn(me)
		if me._misses >= 2:
			me.leave_spot()
			if me.is_fixed():
				me._misses = 0
				me._set_act(Scientist.Act.HIDE, me._rng.randf_range(1.0, 2.0))
		else:
			me._set_act(Scientist.Act.HIDE, me._rng.randf_range(0.6, 1.4))


func _at(pos: Vector3) -> bool:
	return Vector2(pos.x - me.global_position.x, pos.z - me.global_position.z).length() < 0.25


func _step_to(pos: Vector3) -> void:
	me._goal = pos
	me._direct = true
	me._speed = 2.4


## 좀비나 플레이어의 동료(foe)가 있으면 먼저 상대한다(가까우면 물러서며 쏨). 했으면 true.
func fight_zombie(_delta: float) -> bool:
	if me.foe == null or not is_instance_valid(me.foe) or not me.foe.is_active() or me.foe.is_dead():
		me.foe = null
		return false
	me.crouched = false
	me._face = me.foe.global_position
	var away := me.global_position - me.foe.global_position
	away.y = 0.0
	if away.length() < 4.0 and not me.is_fixed():
		me._goal = me.global_position + away.normalized() * 2.0
		me._direct = true
		me._speed = 1.8
	if me.mag <= 0:
		me.rifle.start_reload()
	elif me.reload_left <= 0.0 and me._cool <= 0.0 and me._off_axis(me.foe.global_position) < 10.0:
		me.rifle.shoot(me.foe.global_position + Vector3.UP * Scientist.CHEST, float(me.gun["spread_deg"]) * 1.2, null, me.foe)
		me._cool = maxf(me._cool, 0.22)
		if me.foe is SettlerBody:  # 사람에게는 플레이어에게처럼 끊어 쏜다
			_mate_burst = (_mate_burst if _mate_burst > 0 else me._rng.randi_range(int(me.gun["burst"][0]), int(me.gun["burst"][1]))) - 1
			me._cool = float(me.gun["interval"]) if _mate_burst > 0 else me._rng.randf_range(float(me.gun["rest"][0]), float(me.gun["rest"][1]))
	return true
