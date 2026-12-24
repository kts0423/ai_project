## 화물선 전투 측정(개발용): 봇이 장비 한 벌로 멈춰 선 화물선에 올라 경비와 싸우고, 봉인 상자를 풀어 지원 병력까지 버틴 뒤 꺼낸다.
## 싸움·엄폐·치료는 probe_fight와 같다(시설과 바로 견줄 수 있음). 배는 재는 동안 제자리에 세워 둔다(달릴 때도 배 기준으로는 같은 싸움).
## 쓰러지면 배 뒤 발판에서 다시 시작한다. 실제로는 뭍에서 깨어나 배를 다시 몰고 와야 하므로, 쓰러짐 1은 시설의 1보다 무겁다.
## 인자: probe_fight와 같음(--gear= --style= --seed= --stops= --minutes= --log)
extends "res://tools/probe_fight.gd"

const BOARD := Vector3(-3.6, 0.5, -37.0)

var ship: CargoShip


func _pick_places(_list: Array) -> Array:
	return [{"kind": "cargo_ship", "xform": Transform3D(), "lhalf": Vector2(9, 45), "def": {}}]


func _path_to(to: Vector3) -> PackedVector3Array:
	var out := NavigationServer3D.map_get_path(ship.nav_map, ship.to_local(player.global_position), ship.to_local(to), true)
	for i in out.size():
		out[i] = ship.to_global(out[i])
	return out


func _cover() -> CoverMap:
	return ship.cover


func _run(q: Dictionary) -> void:
	f = q
	_new_day()
	var sea := SeaSystem.find(get_tree())
	sea._seek(cm.gen, player.global_position)
	sea._wait_route()
	sea.launch(sea._found[0])
	var hold_t := sea.route.leg_sec(sea.route.stops[0]) + 10.0
	sea.voyage["t"] = hold_t
	get_tree().physics_frame.connect(func() -> void: sea.voyage["t"] = hold_t)
	var at := sea.ship_pose(cm.gen)
	f["xform"] = at
	player.stats.reset()
	player.global_position = at * Vector3(0, 40, -60)
	cm.load_around_now(player.global_position, 1)
	for i in 1200:
		player.global_position = at * (BOARD + Vector3.UP * 0.1)
		player.velocity = Vector3.ZERO
		player.stats.reset()
		await get_tree().physics_frame
		if i > 60 and sea.ship != null and sea.ship.is_nav_ready() and not sci.active().is_empty():
			break
	ship = sea.ship
	start = at * (BOARD + Vector3.UP * 0.1)
	player.waking.spawn_position = start
	_equip_kit()
	player.stats.reset()
	begun = Engine.get_physics_frames()
	await _tour()
	print("%s 시드 %d %s %s | %.1f분 | 쓰러짐 %d%s %s | 상자 %d 못 감 %s | 봉인 상자 %s | 다침 %d %s | 씀 %s | 처치 %s | 남은 경비 %d | 남은 약 %d 탄 %s" % [
		"화물선", cm.gen.seed_value, kit, "엄폐" if cover_style else "서서", _min(), falls.size(), " 포기" if falls.size() >= MAX_DEATHS else "", falls, looted, missed,
		"꺼냄" if sea.hold.box.get("searched", false) else ("풀림" if sea.hold.opened_at >= 0.0 else "못 엶"),
		hurt.values().reduce(func(a: float, b: float) -> float: return a + b, 0.0), hurt, used, killed, sci.active().filter(func(s: Scientist) -> bool: return not s.is_dead()).size(),
		player.inventory.count_item("bandage") + player.inventory.count_item("first_aid_kit"),
		["rifle_ammo", "shotgun_shell", "pistol_ammo"].map(func(i: String) -> int: return player.inventory.count_item(i))])


func _tour() -> void:
	where_now = "오르기"
	await _reach((f["xform"] as Transform3D) * Vector3(3.8, 4.4, -34.6), 1.2, "뒤 갑판")
	await _loot_until(stops)
	var hold: CrateHold = SeaSystem.find(get_tree()).hold
	for k in 8:
		if _over():
			return
		await _revive()
		where_now = "봉인 상자"
		if not await _reach(hold.crate.global_position, 2.0, "봉인 상자"):
			continue
		if hold.left < 0.0:
			_say("풀기 %s" % GameCommands.sites.request_unlock_crate(player, hold.crate))
			if hold.left < 0.0:
				continue
		where_now = "버티기"
		while hold.is_running() and not _over():
			if await _revive():
				if not await _reach(hold.crate.global_position, 2.0, "봉인 상자"):
					break
				where_now = "버티기"
			await _care()
			var foe := _threat(26.0)
			if foe != null:
				await _fight(foe)
			else:
				await _ticks(10)
		if hold.opened_at >= 0.0 and not player.stats.dead and await _reach(hold.crate.global_position, 2.0, "봉인 상자"):
			_say("꺼내기 %s" % GameCommands.gather.request_loot(player, hold.crate))
			return
