## 잠과 일어날 침대.
class_name RestCommands
extends CommandGroup

## 잠: 시간 건너뛰기 한 단계(실제 초 기준), 못 자게 막는 좀비 거리(가까이 있음 / 쫓아오는 중)
const SLEEP_STEP := 1.0
const SLEEP_ZOMBIE_NEAR := 14.0
const SLEEP_ZOMBIE_CHASE := 35.0


## 기계 창 열기(상태는 바꾸지 않음).
# --- 잠 ---

## 이 침대를 쓰러진 뒤 일어날 자리로 정한다(놓거나 누울 때).
func set_home_bed(player: Node, piece: StructurePiece) -> void:
	if player.waking.home_bed != piece.piece_id:
		player.waking.home_bed = piece.piece_id
		EventBus.notification.emit(L.t("이제 쓰러지면 이 천막에서 일어납니다") if piece.is_camp() else L.t("이제 쓰러지면 이 침대에서 일어납니다"))


## 침대에서 잔다: 피로가 다 풀리고 밤이 지날 때까지(최대 sleep_max_sec) 시간을 건너뛴다. 그동안 기계도 돌아가고,
## 허기·갈증은 천천히 줄고 감염은 그대로 진행한다. 습격 시각이 되거나 몸이 나빠지면 깬다.
## 결과: slept(잤는지), hours(잔 게임 시간), reason(rested·max·raid·hurt·died 또는 못 잔 이유).
func request_sleep(player: Node, piece: Node) -> Dictionary:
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
				EventBus.notification.emit(L.t("아직 졸리지 않습니다 (피로 %d%%)") % roundi(player.stats.fatigue))
			"raid":
				EventBus.notification.emit(L.t("습격 중에는 잘 수 없습니다"))
			"rescue":
				EventBus.notification.emit(L.t("구조를 기다리는 동안에는 잘 수 없습니다"))
			"zombies":
				EventBus.notification.emit(L.t("근처에 좀비가 있어 잘 수 없습니다"))
			"air":
				EventBus.notification.emit(L.t("공기가 독해 잘 수 없습니다"))
			"animals":
				EventBus.notification.emit(L.t("사나운 짐승이 가까이 있어 잘 수 없습니다"))
			"scientists":
				EventBus.notification.emit(L.t("무장 과학자들이 찾고 있어 잘 수 없습니다"))
		return res
	var st: SurvivalStats = player.stats
	var fcfg: Dictionary = st.cfg["fatigue"]
	var fs := _factory()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var fire: float = player.senses.warmth() + float(MachineDB.get_def(piece.type).get("camp", {}).get("warmth_c", 0.0))
	var max_sec := float(fcfg["sleep_max_sec"])
	var wake_hp := float(fcfg["wake_health_below"])
	var start_hp := st.health
	var slept := 0.0
	var reason := "max"
	var settlers := SettlerSystem.find(get_tree())
	while slept < max_sec:
		if rd != null and rd.raid_due():
			reason = "raid"
			break
		WorldTime.advance(SLEEP_STEP)
		if fs != null and not fs.sim.machines.is_empty():
			fs.advance(SLEEP_STEP)
		if settlers != null:
			settlers.skip(SLEEP_STEP)
		st.sleep_tick(SLEEP_STEP, player.senses.feel(player.senses.local_temperature(), fire))
		slept += SLEEP_STEP
		if st.dead:
			reason = "died"
			break
		if st.fatigue <= 0.0 and not WorldTime.is_night():  # 다 쉬었어도 한밤중에 깨우지 않는다
			reason = "rested"
			break
		if st.health < wake_hp and st.health < start_hp:
			reason = "hurt"
			break
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		cm.skip_time(slept)
	if settlers != null:
		settlers.end_skip()
	var hours := slept * 24.0 / float(WorldTime.cfg["time"]["day_length_sec"])
	player.velocity = Vector3.ZERO
	res = {"slept": true, "hours": hours, "reason": reason}
	match reason:
		"rested":
			EventBus.notification.emit(L.t("%.1f시간 잤습니다. 개운합니다") % hours)
		"max":
			EventBus.notification.emit(L.t("%.1f시간 잤습니다") % hours)
		"raid":
			EventBus.notification.emit(L.t("습격이 다가와 잠에서 깼습니다 (%.1f시간)") % hours)
		"hurt":
			EventBus.notification.emit(L.t("몸이 좋지 않아 잠에서 깼습니다 (%.1f시간)") % hours)
	EventBus.player_slept.emit(hours, reason)
	return res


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
