## 습격 난이도 측정(개발용): 실제 오픈월드의 평지에 6x6m 기지를 짓고 회차별 습격을 끝까지 돌린다.
## 봇은 지붕에 서서 가장 가까운 좀비를 쏜다(반응 0.3초, 조준 흔들림 aim_deg, 피하지 않음). 쓴 탄약·부서진 정도·다친 양을 적는다.
## 인자: --raid=회차 --tier=wood|stone|metal --gun=무기(none이면 안에 숨어 있기만) --turrets=수 --spikes=수 --aim= --seed= --ammo=(총알 수, 포탑에는 그 1/4) --final(최종 습격)
extends Node

const G := 9.8
var world: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var rd: RaidDirector
var sp: ZombieSpawner
var cm: ChunkManager
var opt := {"raid": "1", "tier": "wood", "gun": "bow", "turrets": "0", "spikes": "0", "aim": "2.5", "seed": "1", "final": "", "ammo": "400"}
var rng := RandomNumberGenerator.new()
var kills := {}
var shots := 0
var hits: int:
	get:
		return _arrow_hits + volleys.filter(func(r: Dictionary) -> bool: return int(r.get("hits", 0)) > 0).size()
var volleys: Array = []  # 쏜 것마다의 결과(총알이 닿은 뒤에 채워진다)
var _arrow_hits := 0
var hurt := {}
var center := Vector3(0, 0, 0)
var deaths := 0
var kits := 0


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		opt[kv[0]] = kv[1] if kv.size() > 1 else "1"
	rng.seed = int(opt["seed"])
	seed(int(opt["seed"]))
	WorldTime.reset(int(opt["seed"]))
	WorldTime.time_scale = 0.0
	WorldTime.day = int(opt["raid"]) * int(DataFiles.load_dict("res://data/raids.json")["raid"]["every_days"])
	WorldTime.set_hour(20.9)
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	world.set("autosave_sec", 0.0)
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	rd = world.get_node("RaidDirector")
	sp = world.get_node("ZombieSpawner")
	cm = world.get_node("ChunkManager")
	rd.enabled = false
	rd._rng.seed = int(opt["seed"])
	for n: String in ["HUD", "PauseMenu", "EndingScreen", "StreetLights"]:
		world.get_node(n).queue_free()
	Settings.set_value("grass", 0)
	EventBus.zombie_killed.connect(func(t: String, _p: Vector3) -> void: kills[t] = int(kills.get(t, 0)) + 1)
	EventBus.player_damaged.connect(func(n: float) -> void: hurt["합"] = float(hurt.get("합", 0.0)) + n)
	await _ticks(120)
	await _build()
	await _ticks(240)  # 길찾기를 다시 굽는 시간
	var gun: String = opt["gun"]
	if gun != "none":
		player.inventory.add_item(gun, 1)
		player.inventory.add_item("repair_kit", 5)
		player.inventory.add_item("iron_arrow" if gun == "bow" else str(ItemDB.get_gun(gun)["ammo"]), int(opt["ammo"]))
		GameCommands.items.request_equip(player, gun)
	var hp0 := _hp()
	var n0 := bs.pieces.size()
	WorldTime.set_hour(21.1)
	WorldTime.time_scale = 1.0
	rd.enabled = true
	if opt["final"] != "":
		var fc: Dictionary = DataFiles.load_dict("res://data/endgame.json")["final_raid"]
		rd.start_final_raid(int(fc["waves"]), mini(int(fc["size_base"]) + WorldTime.day * int(fc["size_per_day"]), int(fc["size_max"])), fc["boss_waves"])
	else:
		rd.start_raid()
	var t := 0.0
	var plan := "웨이브 %d×%d" % [rd.waves_total, rd.wave_size]
	var stop := float(opt.get("stop", "660"))
	while rd.active and t < stop:
		if player.stats.dead:
			deaths += 1
			hurt["죽은 시각"] = str(hurt.get("죽은 시각", "")) + "%d초 " % t
			player.stats.reset()
			player.global_position = _roof()
		for k: int in 4:
			await _fight(gun)
		t = rd.elapsed
	var made := {}
	for p: StructurePiece in bs.pieces.values():
		made[p.type] = int(made.get(p.type, 0)) + 1
	print("습격 %s회차%s | %s 기지 %s 포탑 %s 가시 %s | %s | 결과 %s %d초 | 생김 %d 처치 %d(폭군 %d) | 발사 %d 명중 %d 수리 %d | 포탑 발사 %d | 기지 체력 %d%% 부품 %d/%d | 다침 %d 죽음 %d %s" % [
		opt["raid"], " 최종" if opt["final"] != "" else "", opt["tier"], gun, opt["turrets"], opt["spikes"], plan, rd.last_result, t, rd.spawned_total, _sum(kills), int(kills.get("tyrant", 0)),
		shots, hits, kits, fs.turrets.shots_fired, 100.0 * _hp() / hp0, bs.pieces.size(), n0, hurt.get("합", 0.0), deaths, hurt.get("죽은 시각", "")])
	get_tree().quit()


func _ticks(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _sum(d: Dictionary) -> int:
	return d.values().reduce(func(a: int, b: int) -> int: return a + b, 0)


func _hp() -> float:
	var s := 0.0
	for p: StructurePiece in bs.pieces.values():
		s += p.hp
	return s


func _roof() -> Vector3:
	return center + Vector3.UP * 3.6


func _put(type: String, at: Vector3, on: Object, tier := "", viewer := Vector3(0, 1, 30)) -> StructurePiece:
	await _ticks(2)
	var ev := bs.placer.evaluate(type, {"collider": on, "position": at, "normal": Vector3.UP}, viewer, 0.0)
	if not ev["ok"]:
		print("  놓기 실패 %s %s: %s" % [type, at, ev["reason"]])
		return null
	var p := bs.place(type, ev["xform"], ev["depth"], "", 0, bool(ev.get("grounded", false)))
	if tier != "":
		p.set_tier(tier)
	return p


## 토대 2x2, 바깥벽 여덟(하나는 문), 천장 넷. 기지 밖에 가시, 지붕에 포탑과 전기.
func _build() -> void:
	var tier: String = opt["tier"]
	player.global_position = Vector3(12, 0.5, 12)
	var ground := cm.chunk_at(Vector3.ZERO)
	var base: Array = []
	for c: Vector2 in [Vector2(-1.5, -1.5), Vector2(1.5, -1.5), Vector2(-1.5, 1.5), Vector2(1.5, 1.5)]:
		base.append(await _put("foundation", Vector3(c.x, cm.gen.height(c.x, c.y), c.y), ground, tier))
	center = Vector3.ZERO
	for p: StructurePiece in base:
		if p != null:
			center += p.global_position / 4.0
	var i := 0
	for p: StructurePiece in base:
		var o := p.global_position - center
		for side: Vector3 in [Vector3(signf(o.x) * 1.5, 0, 0), Vector3(0, 0, signf(o.z) * 1.5)]:
			i += 1
			var at := p.global_position + side + Vector3.UP * 1.5
			var w := await _put("doorway" if i == 8 else "wall", at, p, tier, center + o * 6.0)
			if i == 8 and w != null:
				await _put("door", at, w, "metal" if tier in ["metal", "steel"] else "wood", center + o * 6.0)
	var roof: Array = []
	for p: StructurePiece in base:
		roof.append(await _put("floor", p.global_position + Vector3.UP * 3.1, p, tier))
	player.global_position = _roof()
	for k in int(opt["spikes"]):
		var a := TAU * k / float(opt["spikes"])
		var at := center + Vector3(cos(a), 0, sin(a)) * 5.6
		at.y = cm.gen.height(at.x, at.z)
		await _put("spikes", at, cm.chunk_at(at), "metal" if tier in ["metal", "steel"] else "wood")
	var n := int(opt["turrets"])
	if n > 0:
		var gen := await _put("generator", base[0].global_position + Vector3(0.75, 0.02, 0.75), base[0])
		if gen != null:
			fs.sim.insert(fs.sim.get_machine(gen.piece_id), "wood", 50)
			await _put("power_pole", roof[1].global_position + Vector3.UP * 0.02, roof[1])  # 지붕 가운데에서 포탑 넷으로 잇는다
		for k in n:
			var deck: StructurePiece = roof[[0, 3, 1, 2][k % 4]]
			var t := await _put("turret", deck.global_position + (deck.global_position - center) * Vector3(0.35, 0, 0.35) + Vector3.UP * 0.02, deck)
			if t != null:
				fs.sim.insert(fs.sim.get_machine(t.piece_id), "ammo", maxi(100, int(opt["ammo"]) / 4))
		await _ticks(30)
		print("전기 ", fs.sim.machines.values().map(func(m: FactorySim.Machine) -> String: return "%s %s %s" % [m.type, m.inputs, fs.sim.network_of(m).satisfaction if fs.sim.network_of(m) != null else -1.0]))
	if opt["gun"] == "none":
		player.global_position = center + Vector3(0, 0.6, 0)


func _target() -> Zombie:
	var best: Zombie = null
	var bd := 90.0
	for z in sp.get_active():
		var d := z.global_position.distance_to(player.global_position)
		if not _seen(z):  # 가려진 것은 다른 것이 없을 때만
			d += 50.0
		if d < bd:
			bd = d
			best = z
	return best


func _seen(z: Zombie) -> bool:
	return _clear(player.get_eye_position(), z)


func _clear(from: Vector3, z: Zombie) -> bool:
	return get_viewport().world_3d.direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, z.global_position + Vector3.UP * 1.1, 1 | 16)).is_empty()


func _inside(z: Zombie) -> bool:
	var o := z.global_position - center
	return absf(o.x) < 3.05 and absf(o.z) < 3.05 and o.y < 2.5


## 지붕에서 그쪽 가장자리로 옮겨 한 발(활이면 한 번 당겨서) 쏜다.
func _fight(gun: String) -> void:
	var z := _target() if gun != "none" else null
	if z == null:
		await _ticks(15)
		return
	var half := 2.95
	if not _seen(z) and z.global_position.distance_to(center) < 9.0:  # 벽에 붙었거나 안에 들어온 것: 보이는 자리로 옮긴다
		var spots: Array = [_roof()] if bs.pieces.size() > 12 else []
		for k in 12:
			var a := TAU * k / 12.0
			for r: float in [2.9, 8.0]:
				var q := center + Vector3(cos(a) * r, 0, sin(a) * r)
				q.y = center.y + 3.2 if r < 4.0 else cm.gen.height(q.x, q.z) + 0.2
				if r > 4.0 or bs.pieces.size() > 12:
					spots.append(q)
		for q: Vector3 in spots:
			if _clear(q + Vector3.UP * 1.5, z):
				player.global_position = q
				break
		await _ticks(45)
	elif player.global_position.y < center.y + 2.0 and bs.pieces.size() > 12:
		player.global_position = _roof()
		await _ticks(60)
	if player.global_position.y < center.y + 2.0:  # 무너져 떨어졌으면 그 자리에서 싸운다
		half = 100.0
	var want := Vector3(clampf(z.global_position.x, center.x - half, center.x + half), player.global_position.y, clampf(z.global_position.z, center.z - half, center.z + half))
	if half < 50.0 and player.global_position.distance_to(want) > 0.6:
		player.global_position = player.global_position.move_toward(want, player.walk_speed * 0.2)
		await _ticks(12)
	var at := z.global_position + Vector3.UP * 1.1 * float(z.cfg.get("scale", 1.0))
	var d := at.distance_to(player.get_eye_position())
	if gun == "bow":
		player.attack_held = true
		await _ticks(56)
		if not is_instance_valid(z) or z.is_dead():
			await _ticks(6)
		else:
			at = z.global_position + Vector3.UP * 1.1
			d = at.distance_to(player.get_eye_position())
			at.y += 0.5 * G * pow(d / 46.0, 2.0)
	else:
		await _ticks(6)
	var dir := at - player.get_eye_position()
	var err := deg_to_rad(float(opt["aim"]))
	player.rotation.y = atan2(-dir.x, -dir.z) + rng.randfn(0.0, err)
	player.head.rotation.x = clampf(atan2(dir.y, Vector2(dir.x, dir.z).length()) + rng.randfn(0.0, err), -1.5, 1.5)
	if gun == "bow":
		shots += 1
		player.attack_held = false
		var hp := z.health
		await _ticks(36)
		_arrow_hits += 1 if z.is_dead() or z.health < hp else 0
		return
	var slot := player.inventory.first_slot_of(gun)
	if slot >= 0 and player.inventory.get_durability(slot) < 12 and player.inventory.count_item("repair_kit") > 0:  # 부서지기 전에 고친다
		GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("repair_kit"))
		kits += 1
		await _ticks(90)
	var r := player.try_attack()
	if r.get("fired", false):
		shots += 1
		volleys.append(r)
	await _ticks(maxi(1, int(player.attack_cooldown_left * 60.0) - 5))
