## 며칠 자동 진행(개발용): 봇이 실제 오픈월드에서 새 게임을 시작해 채집·뒤지기·싸움·먹기·제작·연구·잠을 되풀이하고,
## 하루마다 얻은 것·쓴 것·다친 원인·죽은 원인과 기술을 연구한 시각을 적는다. 화면 없이 돈다.
## 봇의 솜씨: 반응 0.3초, 조준 흔들림 aim_deg, 피하기·은신은 하지 않는다 → 사람보다 서툰 쪽의 기준선.
## 습격과 큰 시설은 넣지 않는다(습격은 probe_raid). 가방이 차면 기지 상자로 옮긴 것으로 친다(기지에 있을 때만).
## 인자: --seed= --days= --aim= --verbose(한 시간마다 한 줄)
extends Node

const REACT_SEC := 0.3
const SEARCH_SEC := 1.2
const FOODS := ["canned_food", "energy_bar", "berry_jam", "hot_canned_food", "cooked_meat", "baked_potato", "berries", "potato"]
const DRINKS := ["water_bottle", "boiled_water"]
const GUNS := ["shotgun", "smg", "rifle", "pistol"]
const MELEE := ["saw_bat", "fire_axe", "barbed_bat", "spear", "pipe", "stone_axe", "wood_club", "knife"]
const HOME := Vector3(6, 0, 2)
## 진행 순서: [방법, 이름]. build는 기계를 기지에 놓는다.
const PLAN := [["craft", "stone_axe"], ["craft", "stone_pickaxe"], ["craft", "building_plan"], ["build", "workbench"], ["research", "fire"], ["build", "campfire"],
	["craft", "wood_club"], ["build", "bed"], ["research", "weapon_craft"], ["craft", "spear"], ["research", "farming"], ["research", "mining"], ["build", "furnace"],
	["research", "tailoring"], ["craft", "padded_jacket"], ["research", "fortify"], ["research", "metalwork"], ["smelt", "metal_plate"], ["craft", "iron_pickaxe"], ["research", "gunpowder"],
	["research", "electric"], ["research", "plate_armor"], ["research", "automation"], ["research", "radio"], ["research", "auto_defense"]]

var world: Node3D
var player: Player
var cm: ChunkManager
var sp: ZombieSpawner
var rng := RandomNumberGenerator.new()
var days := 3
var aim_deg := 1.5
var home: Vector3
var stash: Dictionary = {}
var tries: Dictionary = {}  # 못 간 곳
var step := 0
var log_day: Dictionary = {}
var last_hit := ""
var deaths: Array = []
var milestones: PackedStringArray = []
var _ignore: Dictionary = {}
var _path := PackedVector3Array()
var _path_i := 0
var _path_goal := Vector3.INF
var _repath := 0.0
var _day := 1
var _hour := -1
var verbose := false


func _ready() -> void:
	var sd := 20261217
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seed="):
			sd = int(a.substr(7))
		elif a.begins_with("--days="):
			days = int(a.substr(7))
		elif a == "--verbose":
			verbose = true
		elif a.begins_with("--aim="):
			aim_deg = float(a.substr(6))
	rng.seed = sd
	seed(sd)
	WorldTime.reset(sd)
	world = load("res://game/world/open_world.tscn").instantiate()
	add_child(world)
	world.set("autosave_sec", 0.0)
	cm = world.get_node("ChunkManager")
	sp = world.get_node("ZombieSpawner")
	player = world.get_node("Player")
	player.use_device_input = false
	if sd != 20261217:
		cm.rebuild_world(TerrainGen.LATEST_WORLD, sd)
		cm.load_around_now(Vector3.ZERO, 1)
	world.start_new_game()
	world.get_node("RaidDirector").enabled = false
	home = Vector3(HOME.x, cm.gen.height(HOME.x, HOME.z), HOME.z)
	player.waking.spawn_position = home + Vector3.UP * 0.2
	_new_day()
	EventBus.item_picked_up.connect(func(id: String, n: int) -> void: _add("얻음", id, n))
	EventBus.zombie_killed.connect(func(t: String, _p: Vector3) -> void: _add("처치", t, 1))
	EventBus.player_damaged.connect(func(n: float) -> void: _add("다침", _who(), n))
	EventBus.player_died.connect(func() -> void:
		_add("횟수", "죽음", 1)
		deaths.append("%d일 %.1f시 (%s)" % [WorldTime.day, WorldTime.hour, _why_dead()]))
	for n: String in ["HUD", "PauseMenu", "EndingScreen", "StreetLights"]:  # 계산에 필요 없는 화면 쪽은 빼서 빨리 돈다
		world.get_node(n).queue_free()
	Settings.set_value("grass", 0)
	await _ticks(180)
	while WorldTime.day <= days:
		if player.stats.dead:
			await _ticks(120)
			player.waking.respawn_after_death()
			_path_goal = Vector3.INF
			await _ticks(10)
		if WorldTime.day != _day:
			_report()
		if int(WorldTime.hour) != _hour:
			_hour = int(WorldTime.hour)
			if verbose:
				print("  %d일 %d시 | 실제 %.0f초 | 단계 %d | 체력 %d 허기 %d 갈증 %d | %s" % [WorldTime.day, _hour, Time.get_ticks_msec() / 1000.0, step, player.stats.health, player.stats.hunger, player.stats.thirst, player.global_position.round()])
		await _act()
	print("끝 | 시드 %d | 죽음 %d회 %s\n  진행: %s\n  남은 물자 %s" % [sd, deaths.size(), deaths, ", ".join(milestones), _all_items()])
	get_tree().quit()


# --- 하루 기록 ---

func _new_day() -> void:
	_day = WorldTime.day
	log_day = {"얻음": {}, "처치": {}, "다침": {}, "씀": {}, "초": {}, "횟수": {}}


func _add(sec: String, id: String, n: float) -> void:
	log_day[sec][id] = snappedf(float(log_day[sec].get(id, 0.0)) + n, 0.1)


func _report() -> void:
	var s := player.stats
	print("%d일차 | 체력 %d 허기 %d 갈증 %d 피로 %d 감염 %d | %s" % [_day, s.health, s.hunger, s.thirst, s.fatigue, s.infection, JSON.stringify(log_day)])
	_new_day()


func _all_items() -> Dictionary:
	var out := stash.duplicate()
	for s: Variant in player.inventory.slots:
		if s != null:
			out[s["id"]] = int(out.get(s["id"], 0)) + int(s["count"])
	return out


## 방금 때린 것: 가장 가까운 공격 중인 적.
func _who() -> String:
	var best := "기타"
	var bd := 6.0
	for z in sp.get_active():
		var d := z.global_position.distance_to(player.global_position)
		if d < bd and z.state in [Zombie.State.ATTACK, Zombie.State.CHASE]:
			bd = d
			best = z.type_id
	for a in Animal.everyone:
		var d := a.global_position.distance_to(player.global_position)
		if d < bd and a.state == Animal.State.HUNT:
			bd = d
			best = a.type_id
	last_hit = best
	return best


func _why_dead() -> String:
	var s := player.stats
	return "%s, 허기 %d 갈증 %d 감염 %d 출혈 %s" % [last_hit, s.hunger, s.thirst, s.infection, s.bleeding]


func _ticks(n: int, what := "") -> void:
	for i in n:
		await get_tree().physics_frame
	if what != "":
		_add("초", what, n / 60.0)


# --- 고르기 ---

func _act() -> void:
	await _ticks(2)  # 아무 일도 못 하는 때에도 시간은 흐르게
	await _care()
	var foe := _threat(14.0)
	if foe != null:
		await _fight(foe)
		return
	var near_home := player.global_position.distance_to(home) < 4.0
	if near_home:
		_unload()
	if (WorldTime.is_night() and player.stats.fatigue > 30.0 or player.stats.fatigue > 80.0) and _bed() != null:
		await _sleep()
		return
	if step < PLAN.size():
		var need := _missing(PLAN[step])
		if need.is_empty():
			if near_home:
				await _do_step(PLAN[step])
			else:
				await _go(home, 2.0, "이동")
			return
		if _full():
			await _go(home, 2.0, "이동")
			return
		for item: String in need:
			if await _fetch(item):
				return
	elif _full():
		await _go(home, 2.0, "이동")
		return
	if not await _loot():
		await _ticks(30, "쉼")


func _have(item: String) -> int:
	return player.inventory.count_item(item) + int(stash.get(item, 0))


func _cost(p: Array) -> Dictionary:
	match p[0]:
		"craft":
			return CraftingDB.get_recipe(p[1])["inputs"]
		"build":
			return StructureDB.cost(p[1], StructureDB.first_tier(p[1]))
		"smelt":
			return {"iron_ore": 40, "wood": 40}
	return TechDB.get_tech(p[1])["cost"]


func _missing(p: Array) -> Array:
	var out: Array = []
	var c := _cost(p)
	for item: String in c:
		if _have(item) < int(c[item]):
			out.append(item)
	return out


func _full() -> bool:
	var free := 0
	for s: Variant in player.inventory.slots:
		free += 1 if s == null else 0
	return free <= 1


## 기지 상자에 옮긴다. 몸에는 먹을 것·약·무기·탄약만 남긴다.
func _unload() -> void:
	for i in player.inventory.slots.size():
		var s: Variant = player.inventory.get_slot(i)
		if s == null:
			continue
		var id: String = s["id"]
		var cat := str(ItemDB.get_item(id).get("category", ""))
		if (cat in ["wear", "medical", "food", "drink"] or ItemDB.is_gun(id) and _weapon() != id) or cat in ["resource", "ammo", "blueprint"] and not (cat == "ammo" and player.inventory.count_item(id) < 80) or (cat in ["weapon", "tool", "wear"] and player.inventory.count_item(id) > 1):
			var n := int(s["count"])
			if player.inventory.take_from_slot(i, n) > 0:
				stash[id] = int(stash.get(id, 0)) + n
	_pull("cloth", 6 - player.inventory.count_item("cloth"))
	for id: String in FOODS + DRINKS + ["bandage", "antibiotics", "first_aid_kit"]:
		var want := 5 - player.inventory.count_item(id)
		_pull(id, want)
	for id: String in GUNS:  # 탄약이 있는 총 하나를 들고 나간다
		var ammo := str(ItemDB.get_gun(id)["ammo"])
		if _have(id) > 0 and _have(ammo) >= 6:
			_pull(id, 1 - player.inventory.count_item(id))
			_pull(ammo, 60 - player.inventory.count_item(ammo))
			break
	_pull("repair_kit", 1 - player.inventory.count_item("repair_kit"))


func _pull(id: String, n: int) -> void:
	n = mini(n, int(stash.get(id, 0)))
	if n > 0:
		stash[id] -= n - player.inventory.add_item(id, n)


func _do_step(p: Array) -> void:
	var c := _cost(p)
	for item: String in c:
		_pull(item, int(c[item]) - player.inventory.count_item(item))
	var ok := false
	match p[0]:
		"craft":
			ok = GameCommands.craft.request_craft(player, p[1])
		"research":
			ok = GameCommands.craft.request_research(player, p[1])
		"smelt":  # 화로가 스스로 하는 일(철광석 2 → 철판 1). 기다리는 동안 다른 일을 하므로 시간은 세지 않는다
			player.inventory.remove_item("iron_ore", 40)
			player.inventory.remove_item("wood", 40)
			stash["metal_plate"] = int(stash.get("metal_plate", 0)) + 20
			ok = true
		"build":
			var bs: BuildingSystem = world.get_node("BuildingSystem")
			for k in 8:
				var a := TAU * k / 8.0
				var at := home + Vector3(cos(a), 0, sin(a)) * 2.6
				at.y = cm.gen.height(at.x, at.z)
				var ev := bs.placer.evaluate(p[1], {"collider": cm.chunk_at(at), "position": at, "normal": Vector3.UP}, player.global_position, 0.0)
				if ev["ok"]:
					for item: String in c:
						player.inventory.remove_item(item, int(c[item]))
					bs.place(p[1], ev["xform"], ev["depth"], StructureDB.first_tier(p[1]))
					ok = true
					break
	await _ticks(60, "제작")
	if ok or int(tries.get(p[1], 0)) > 3:
		milestones.append("%s%s %d일 %.1f시" % [p[1], "" if ok else "(실패)", WorldTime.day, WorldTime.hour])
		step += 1
	else:
		tries[p[1]] = int(tries.get(p[1], 0)) + 1
		if near_dead_end(p):
			step += 1


func near_dead_end(p: Array) -> bool:
	return int(tries.get(p[1], 0)) > 6


# --- 얻기 ---

func _fetch(item: String) -> bool:
	for kind: String in HarvestDB.kinds():
		if str(HarvestDB.def(kind)["item"]) == item:
			return await _harvest(kind)
	if item == "metal_plate":
		if await _harvest("iron"):
			while _have("iron_ore") >= 2 and _have("wood") >= 2 and player.global_position.distance_to(home) < 4.0:
				_pull("iron_ore", 2)
				_pull("wood", 2)
				player.inventory.remove_item("iron_ore", 2)
				player.inventory.remove_item("wood", 1)
				stash["metal_plate"] = int(stash.get("metal_plate", 0)) + 1
			return true
		return false
	if item == "sulfur":
		if _have("sulfur_ore") >= 16:
			stash["sulfur"] = int(stash.get("sulfur", 0)) + 8
			stash["sulfur_ore"] = int(stash.get("sulfur_ore", 0)) - 16
			return true
		return await _harvest("sulfur")
	if item == "charcoal":
		if _have("wood") >= 15 and player.global_position.distance_to(home) < 4.0:
			_pull("wood", 15)
			player.inventory.remove_item("wood", 15)
			stash["charcoal"] = int(stash.get("charcoal", 0)) + 10
			return true
		return await _harvest("tree")
	return await _loot()


func _harvest(kind: String) -> bool:
	var tool := ""
	for id: String in ["iron_axe", "stone_axe"] if HarvestDB.def(kind)["skill"] == "wood" else ["iron_pickaxe", "stone_pickaxe"]:
		if player.inventory.count_item(id) > 0:
			tool = id
			break
	if not HarvestDB.can_harvest(kind, tool):
		if HarvestDB.can_harvest(kind, "stone_pickaxe") and _have("wood") >= 5 and _have("stone") >= 5:  # 닳아 없어진 곡괭이를 다시 만든다
			_pull("wood", 5)
			_pull("stone", 5)
			GameCommands.craft.request_craft(player, "stone_pickaxe")
		return false
	var best: ResourceNode = null
	var bd := INF
	for c: TerrainChunk in cm.chunks.values():
		for n in c.find_children("*", "ResourceNode", true, false):
			var r := n as ResourceNode
			if r == null or r.kind != kind or not r.can_interact() or int(tries.get(r.get_instance_id(), 0)) > 1:
				continue
			var d := r.global_position.distance_to(player.global_position)
			if d < bd:
				bd = d
				best = r
	if best == null:
		return false
	var id := best.get_instance_id()
	if not await _go(best.global_position, 1.9, "이동"):
		tries[id] = int(tries.get(id, 0)) + 1
		return true
	_equip(tool)
	var got := 0
	for i in 80:
		if not is_instance_valid(best) or not best.can_interact() or _threat(9.0) != null or player.stats.dead or _full():
			break
		_look(best.to_global(best.weak_pos) if best.weak_active and rng.randf() < 0.6 else best.global_position + Vector3.UP * 0.9, 0.0)
		var g := GameCommands.gather.request_harvest(player, best)
		got += g
		await _ticks(int(60.0 * float(player.arms.get_weapon_stats()["cooldown"])) + 3, "채집")
		if g == 0 and player.stats.stamina > 10.0:
			tries[id] = 9
			break
	_add("횟수", "채집 " + kind, 1)
	return true


func _loot() -> bool:
	var best: LootContainer = null
	var bd := INF
	for n in get_tree().get_nodes_in_group("loot_containers"):
		var c := n as LootContainer
		if not c.can_interact() or c.searched or int(tries.get(c.node_id, 0)) > 1:
			continue
		var d := c.global_position.distance_to(player.global_position)
		if d < bd:
			bd = d
			best = c
	if best == null:
		return false
	if not await _go(best.global_position, 2.0, "이동"):
		tries[best.node_id] = int(tries.get(best.node_id, 0)) + 1
		return true
	await _ticks(int(SEARCH_SEC * 60), "뒤지기")
	if is_instance_valid(best):
		GameCommands.gather.request_loot(player, best)
		tries[best.node_id] = 9
		_add("횟수", "상자", 1)
	return true


# --- 돌보기 ---

func _use(ids: Array) -> bool:
	for id: String in ids:
		var i := player.inventory.first_slot_of(id)
		if i >= 0 and GameCommands.items.request_use_slot(player, i) == "used":
			_add("씀", id, 1)
			return true
	return false


func _care() -> void:
	var s := player.stats
	if s.dead:
		return
	if player.inventory.count_item("bandage") < 3 and _have("cloth") >= 2 and (s.bleeding or player.inventory.count_item("cloth") >= 2):
		if player.inventory.count_item("cloth") >= 2 and GameCommands.craft.request_craft(player, "bandage"):
			_add("횟수", "붕대 제작", 1)
	if s.bleeding and not _use(["bandage", "first_aid_kit"]):
		_add("횟수", "붕대 없이 출혈", 1)
	if s.health < 45.0:
		_use(["first_aid_kit", "bandage", "painkillers"])
	if s.infection > 20.0:
		_use(["antibiotics", "first_aid_kit"])
	if s.hunger < 55.0 and not _use(FOODS) and s.hunger < 25.0:
		_add("횟수", "먹을 것 없음", 1)
		if player.global_position.distance_to(home) >= 4.0 and _any_in_stash(FOODS):
			await _go(home, 2.0, "이동")
		else:
			await _harvest("bush")
	if s.thirst < 55.0 and not _use(DRINKS) and s.thirst < 30.0:
		_add("횟수", "마실 것 없음", 1)
		if player.global_position.distance_to(home) >= 4.0 and _any_in_stash(DRINKS):
			await _go(home, 2.0, "이동")
		else:
			await _river()
	for slot: String in ["body"]:
		if player.inventory.count_item("padded_jacket") > 0 and player.gear.is_empty():
			GameCommands.items.request_wear(player, player.inventory.first_slot_of("padded_jacket"))


func _any_in_stash(ids: Array) -> bool:
	return ids.any(func(id: String) -> bool: return int(stash.get(id, 0)) > 0)


## 가장 가까운 강가로 가서 마신다.
func _river() -> void:
	var g := cm.gen
	for r in range(10, 900, 14):
		for k in 24:
			var a := TAU * k / 24.0
			var p := player.global_position + Vector3(cos(a), 0, sin(a)) * r
			if g.water_depth(p.x, p.z) > 0.15 and g.water_depth(p.x, p.z) < 1.0 and g.island.inland(p.x, p.z) > 60.0:
				p.y = g.height(p.x, p.z)
				if await _go(p, 4.0, "물 찾기"):
					_add("횟수", "강물 %dm" % r, 1)
					for i in 8:
						if player.stats.thirst < 85.0:
							GameCommands.gather.request_drink_river(player)
						await _ticks(40, "물 찾기")
				return


func _bed() -> StructurePiece:
	for p in get_tree().get_nodes_in_group("structures"):
		if (p as StructurePiece).type == "bed":
			return p
	return null


func _sleep() -> void:
	var bed := _bed()
	if not await _go(bed.global_position, 2.4, "이동"):
		return
	var r := GameCommands.rest.request_sleep(player, bed)
	if r["slept"]:
		_add("횟수", "잠 시간", r["hours"])
	else:
		_add("횟수", "못 잠 " + str(r["reason"]), 1)
		var foe := _threat(36.0)
		if foe != null:
			await _fight(foe)
		else:
			await _ticks(120, "쉼")


# --- 움직이기 ---

func _look(at: Vector3, err_deg: float) -> void:
	var eye := player.get_eye_position()
	var d := at - eye
	player.rotation.y = atan2(-d.x, -d.z) + deg_to_rad(rng.randfn(0.0, err_deg)) if err_deg > 0.0 else atan2(-d.x, -d.z)
	player.head.rotation.x = clampf(atan2(d.y, Vector2(d.x, d.z).length()) + (deg_to_rad(rng.randfn(0.0, err_deg)) if err_deg > 0.0 else 0.0), -1.4, 1.4)


## 길찾기로 걸어간다. 닿으면 true. 적이 오면 멈추고 싸운 뒤 이어 간다.
func _go(to: Vector3, reach: float, what: String) -> bool:
	var stuck := 0.0
	var best := INF
	var limit := 60.0 + player.global_position.distance_to(to) * 0.8
	var spent := 0.0
	while spent < limit:
		if player.stats.dead:
			break
		var flat := Vector2(to.x - player.global_position.x, to.z - player.global_position.z).length()
		if flat <= reach:
			player.move_input = Vector2.ZERO
			return true
		var foe := _threat(9.0)
		if foe != null:
			player.move_input = Vector2.ZERO
			await _fight(foe)
			_path_goal = Vector3.INF
			spent += 1.0
			continue
		_repath -= 1.0 / 6.0
		if _path_goal.distance_to(to) > 0.5 or _repath <= 0.0:
			_repath = 3.0
			_path_goal = to
			_path = NavigationServer3D.map_get_path(player.get_world_3d().navigation_map, player.global_position, to, true)
			_path_i = 1
		while _path_i < _path.size() - 1 and Vector2(_path[_path_i].x - player.global_position.x, _path[_path_i].z - player.global_position.z).length() < 0.6:
			_path_i += 1
		var wp := _path[_path_i] if _path_i < _path.size() else to
		_look(wp + Vector3.UP * 1.5, 0.0)
		player.move_input = Vector2(0, 1)
		player.sprint_input = player.stats.stamina > (15.0 if player.is_sprinting else 70.0) and flat > 12.0
		await _ticks(10, what)
		spent += 1.0 / 6.0
		if flat < best - 0.3:
			best = flat
			stuck = 0.0
		else:
			stuck += 1.0 / 6.0
			if stuck > 3.0 and fmod(stuck, 2.0) < 0.17:
				player.request_jump()
			if stuck > 14.0:
				break
	player.move_input = Vector2.ZERO
	return false


# --- 싸움 ---

func _threat(r: float) -> Creature:
	var best: Creature = null
	var bd := r
	for z in sp.get_active():
		var d := z.global_position.distance_to(player.global_position)
		if int(_ignore.get(z.get_instance_id(), 0)) > Time.get_ticks_msec():
			continue
		if d < bd and (z.state in [Zombie.State.CHASE, Zombie.State.ATTACK] or d < 4.0):
			bd = d
			best = z
	for a in Animal.everyone:
		var d := a.global_position.distance_to(player.global_position)
		if d < bd and a.state == Animal.State.HUNT:
			bd = d
			best = a
	return best


func _equip(id: String) -> void:
	if player.equipped_id != id and id != "":
		GameCommands.items.request_equip(player, id)


func _weapon() -> String:
	for id: String in GUNS:
		var g := ItemDB.get_gun(id)
		if player.inventory.count_item(id) > 0 and (player.arms.get_mag(id) > 0 or player.inventory.count_item(str(g["ammo"])) > 0):
			return id
	for id: String in MELEE:
		if player.inventory.count_item(id) > 0:
			return id
	return ""


func _fight(foe: Creature) -> void:
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	_path_goal = Vector3.INF
	await _ticks(int(REACT_SEC * 60), "싸움")
	var t := 0.0
	var hp0 := foe.health
	while t < 60.0 and is_instance_valid(foe) and foe.is_active() and not foe.is_dead() and not player.stats.dead:
		var w := _weapon()
		if w == "":
			if player.equipped_id != "":
				GameCommands.items.request_equip(player, player.equipped_id)
		else:
			_equip(w)
		var other := _threat(3.0)
		if other != null:
			foe = other
		var to := foe.global_position - player.global_position
		var d := Vector2(to.x, to.z).length()
		if d > 30.0:
			break
		var gun := ItemDB.is_gun(w)
		_look(foe.global_position + Vector3.UP * (1.1 if foe is Zombie else 0.6), aim_deg if gun else 0.0)
		player.move_input = Vector2.ZERO
		var tired: bool = not gun and player.stats.stamina < float(player.arms.get_weapon_stats()["stamina"])
		if gun:
			if d < 3.5:
				player.move_input = Vector2(0, -1)
			var had := player.arms.get_mag(w)
			if d < 18.0:
				player.try_attack()
			if player.arms.get_mag(w) < had:
				_add("씀", str(ItemDB.get_gun(w)["ammo"]), 1)
		else:
			var reach := float(player.arms.get_weapon_stats()["range"])
			if tired:
				player.move_input = Vector2(0, -1)
			elif d < reach + 0.2:
				player.try_attack()
			elif d < 7.0:
				player.move_input = Vector2(0, 0.6)
		await _ticks(6, "싸움")
		t += 0.1
		if t > 12.0 and is_instance_valid(foe) and foe.health >= hp0:  # 벽 너머라 못 때리는 적은 잠시 잊는다
			_ignore[foe.get_instance_id()] = Time.get_ticks_msec() + 5000
			break
		if player.stats.health < 35.0 or (player.stats.bleeding and d > 4.0):
			_use(["first_aid_kit", "bandage"])
	player.move_input = Vector2.ZERO
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root != null and not player.stats.dead:
		for n in root.get_children():
			if n is Pickup and (n as Pickup).can_interact() and n.global_position.distance_to(player.get_eye_position()) < 3.4:
				GameCommands.gather.request_pickup(player, n)
				await _ticks(12, "줍기")
