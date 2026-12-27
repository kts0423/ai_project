## 잠과 일어날 침대.
class_name RestCommands
extends CommandGroup

## 잠: 시간 건너뛰기 한 단계(실제 초 기준), 못 자게 막는 좀비 거리(가까이 있음 / 쫓아오는 중)
const SLEEP_STEP := 1.0
const SLEEP_ZOMBIE_NEAR := 14.0
const SLEEP_ZOMBIE_CHASE := 35.0
const GET_UP := 0.8  # 함께 하는 중: 누운 자리에서 이만큼(m) 움직이면 일어난 것

var _in_bed: Dictionary = {}  # 함께 하는 중에 누워 기다리는 사람 -> {bed, at, health}


# --- 잠 ---

## 이 침대를 쓰러진 뒤 일어날 자리로 정한다(놓거나 누울 때).
func set_home_bed(player: Node, piece: StructurePiece) -> void:
	if player.waking.home_bed != piece.piece_id:
		player.waking.home_bed = piece.piece_id
		player.tell(L.t("이제 쓰러지면 이 천막에서 일어납니다") if piece.is_camp() else L.t("이제 쓰러지면 이 침대에서 일어납니다"))


## 침대에서 잔다: 피로가 다 풀리고 밤이 지날 때까지(최대 sleep_max_sec) 시간을 건너뛴다. 그동안 기계도 돌아가고,
## 허기·갈증은 천천히 줄고 감염은 그대로 진행한다. 습격 시각이 되거나 몸이 나빠지면 깬다.
## 함께 하는 중이면 살아 있는 사람이 모두 누워야 시간이 건너뛰어진다. 그때까지는 누워서 피로만 풀린다(reason = waiting).
## 결과: slept(잤는지), hours(잔 게임 시간), reason(rested·max·raid·hurt·died 또는 못 잔 이유).
func request_sleep(player: Node, piece: Node) -> Dictionary:
	if Net.body.asks(player, &"request_sleep", [piece]):
		return {"slept": false, "hours": 0.0, "reason": ""}
	var res := {"slept": false, "hours": 0.0, "reason": ""}
	if _machine_ok(player, piece) == null or not bool(MachineDB.get_def(piece.type).get("bed", false)):
		return res
	set_home_bed(player, piece)
	player.stats.comfort = _factory().comfort_at(piece.global_position, player.senses.is_sheltered())
	var why := sleep_blocker(player)
	if not why.is_empty():
		res["reason"] = why
		match why:
			"not_tired":
				player.tell(L.t("아직 졸리지 않습니다 (피로 %d%%)") % roundi(player.stats.fatigue))
			"raid":
				player.tell(L.t("습격 중에는 잘 수 없습니다"))
			"rescue":
				player.tell(L.t("구조를 기다리는 동안에는 잘 수 없습니다"))
			"zombies":
				player.tell(L.t("근처에 좀비가 있어 잘 수 없습니다"))
			"air":
				player.tell(L.t("공기가 독해 잘 수 없습니다"))
			"animals":
				player.tell(L.t("사나운 짐승이 가까이 있어 잘 수 없습니다"))
			"scientists":
				player.tell(L.t("무장 과학자들이 찾고 있어 잘 수 없습니다"))
		return res
	if Players.living().size() < 2:
		return _sleep({player: piece})
	if _in_bed.has(player):  # 한 번 더 누르면 일어난다
		_in_bed.erase(player)
		player.tell(L.t("일어났습니다"))
		return res
	_in_bed[player] = {"bed": piece, "at": player.global_position, "health": player.stats.health}
	res["reason"] = "waiting"
	if not _all_in_bed():
		Players.tell_all(func(p: Player) -> String:
			var count := [_in_bed.size(), Players.living().size()]
			return L.t("누웠습니다. 모두 누우면 아침이 됩니다 (%d/%d). 움직이면 일어납니다") % count if p == player else L.t("함께 하는 사람이 잠자리에 누웠습니다. 모두 누우면 아침이 됩니다 (%d/%d)") % count)
	return res


## 누워서 기다리는 침대(아니면 null).
func bed_of(player: Player) -> StructurePiece:
	var it: Variant = _in_bed.get(player)
	return it["bed"] if it != null and is_instance_valid(it["bed"]) else null


func _all_in_bed() -> bool:
	var people := Players.living()
	return not people.is_empty() and people.all(func(p: Player) -> bool: return _in_bed.has(p))


func _physics_process(delta: float) -> void:
	if _in_bed.is_empty():
		return
	for p: Variant in _in_bed.keys():
		if not is_instance_valid(p) or not (p as Player).is_inside_tree():
			_in_bed.erase(p)
			continue
		var it: Dictionary = _in_bed[p]
		var st: SurvivalStats = p.stats
		if st.dead or not is_instance_valid(it["bed"]) or p.seat.is_mounted() or p.global_position.distance_to(it["at"]) > GET_UP or st.health < float(it["health"]) - 3.0:
			_in_bed.erase(p)
			if not st.dead:
				p.tell_with(func(_p: Player) -> String: return L.t("일어났습니다"))
			continue
		it["health"] = maxf(float(it["health"]), st.health)
		st.fatigue = maxf(0.0, st.fatigue - float(st.cfg["fatigue"]["sleep_recover_per_sec"]) * delta)
	if not _all_in_bed() or _in_bed.keys().any(func(p: Player) -> bool: return sleep_blocker(p) not in ["", "not_tired"]):
		return
	var beds := {}
	for p: Player in _in_bed:
		beds[p] = _in_bed[p]["bed"]
	_in_bed.clear()
	_sleep(beds)


## beds(사람 -> 침대)의 사람들이 함께 잔다. 누구든 몸이 나빠지면 모두 깬다.
func _sleep(beds: Dictionary) -> Dictionary:
	var fs := _factory()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var settlers := SettlerSystem.find(get_tree())
	var warm := {}
	var start_hp := {}
	var max_sec := 0.0
	for p: Player in beds:
		var bed: StructurePiece = beds[p]
		p.stats.comfort = fs.comfort_at(bed.global_position, p.senses.is_sheltered())
		warm[p] = p.senses.warmth() + float(MachineDB.get_def(bed.type).get("camp", {}).get("warmth_c", 0.0))
		start_hp[p] = p.stats.health
		max_sec = float(p.stats.cfg["fatigue"]["sleep_max_sec"])
	var slept := 0.0
	var reason := "max"
	while slept < max_sec and reason == "max":
		if rd != null and rd.raid_due():
			reason = "raid"
			break
		WorldTime.advance(SLEEP_STEP)
		if fs != null and not fs.sim.machines.is_empty():
			fs.advance(SLEEP_STEP)
		if settlers != null:
			settlers.skip(SLEEP_STEP)
		slept += SLEEP_STEP
		var rested := true
		for p: Player in beds:
			var st: SurvivalStats = p.stats
			st.sleep_tick(SLEEP_STEP, p.senses.feel(p.senses.local_temperature(), warm[p]))
			rested = rested and st.fatigue <= 0.0
			if st.dead:
				reason = "died"
			elif reason == "max" and st.health < float(st.cfg["fatigue"]["wake_health_below"]) and st.health < start_hp[p]:
				reason = "hurt"
		if reason == "max" and rested and not WorldTime.is_night():  # 다 쉬었어도 한밤중에 깨우지 않는다
			reason = "rested"
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		cm.skip_time(slept)
	if settlers != null:
		settlers.end_skip()
	var hours := slept * 24.0 / float(WorldTime.cfg["time"]["day_length_sec"])
	for p: Player in beds:
		p.velocity = Vector3.ZERO
		if not p.stats.dead:
			p.tell_with(func(_p: Player) -> String: return _woke_text(reason, hours))
		p.on_screen(EventBus.player_slept, hours, reason)
	Net.body.clock_left = 0.0
	Net.sites.look_now()
	return {"slept": true, "hours": hours, "reason": reason}


func _woke_text(reason: String, hours: float) -> String:
	match reason:
		"rested":
			return L.t("%.1f시간 잤습니다. 개운합니다") % hours
		"raid":
			return L.t("습격이 다가와 잠에서 깼습니다 (%.1f시간)") % hours
		"hurt":
			return L.t("몸이 좋지 않아 잠에서 깼습니다 (%.1f시간)") % hours
		"max":
			return L.t("%.1f시간 잤습니다") % hours
	return ""


## 지금 잘 수 없는 이유(없으면 ""): not_tired, raid, rescue, zombies, scientists, animals.
func sleep_blocker(player: Node) -> String:
	var st: SurvivalStats = player.stats
	if st.fatigue < float(st.cfg["fatigue"]["sleep_need_min"]) and not WorldTime.is_night():
		return "not_tired"
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	if rd != null and rd.active:
		return "raid"
	var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
	if eg != null and eg.called and not eg.rescued:
		return "rescue"
	if player.breathing.air > Breathing.NOTICE_AIR:
		return "air"
	var sp := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	if sp != null:
		var pos: Vector3 = player.global_position
		for z: Zombie in sp.get_active():
			if z.is_dead():
				continue
			var d := z.global_position.distance_to(pos)
			if d < SLEEP_ZOMBIE_NEAR or (d < SLEEP_ZOMBIE_CHASE and z.state in [Zombie.State.CHASE, Zombie.State.ATTACK]):
				return "zombies"
	for s in Scientist.everyone:
		if s.state in [Scientist.State.COMBAT, Scientist.State.SEARCH] and s.global_position.distance_to(player.global_position) < SLEEP_ZOMBIE_CHASE:
			return "scientists"
	for a in Animal.everyone:
		if a.state == Animal.State.HUNT and a.global_position.distance_to(player.global_position) < SLEEP_ZOMBIE_CHASE:
			return "animals"
	return ""
