## 적이 있는 탐험 측정(개발용): 봇이 그 시점에 갖출 만한 장비로 큰 시설·지하철·볼거리를 들어가 뒤지고 장치까지 돌린다.
## 좀비·짐승·과학자는 모두 켜 두고(습격만 끔) 쓰러진 횟수·누구에게 다쳤는지·쓴 약과 탄약·뒤진 상자를 적는다.
## 봇의 솜씨: 보고 0.35초 뒤에 쏘고 조준이 aim_deg만큼 흔들린다. cover = 엄폐해서 내다보고 쏘고 숨어서 치료(사람에 가까움), plain = 서서 쏘기만(아래쪽 기준선).
## 인자: --kind=시설|metro|places|places:종류 --gear=early|mid|iron|mil --style=cover|plain --seed= --aim= --hour= --stops=뒤질 상자 수 --minutes= --log --mates=함께 가는 전투 동료 수(0~2)
extends "res://tools/probe_days.gd"

const KITS := {
	"early": {"spear": 1, "stone_axe": 1, "stone_pickaxe": 1, "bandage": 3, "wear": ["padded_jacket"]},
	"mid": {"pistol": 1, "pistol_ammo": 60, "spear": 1, "bandage": 6, "first_aid_kit": 1,
		"wear": ["hard_hat", "padded_jacket", "work_gloves", "padded_pants", "work_boots"]},
	"iron": {"rifle": 1, "rifle_ammo": 40, "shotgun": 1, "shotgun_shell": 30, "spear": 1, "bandage": 6, "first_aid_kit": 3,
		"wear": ["metal_helmet", "metal_vest", "metal_bracers", "metal_leg_guards", "work_boots"]},
	"mil": {"rifle": 1, "rifle_ammo": 40, "smg": 1, "pistol_ammo": 180, "spear": 1, "bandage": 6, "first_aid_kit": 5, "pipe_bomb": 2,
		"wear": ["combat_helmet", "ballistic_vest", "metal_bracers", "metal_leg_guards", "combat_boots"]},
}
const NEEDS := {"repair_kit": 1, "charcoal": 35, "cloth": 5, "lab_keycard": 1, "tissue_sample": 4, "metal_plate": 4, "copper_wire": 3, "iron_ore": 40}
const FROM_Z := {"military": 58.0, "power_plant": 64.0, "research_lab": 56.0, "city": 96.0, "industrial": 76.0, "strip_mine": 70.0, "chem_plant": 68.0}
const MAX_DEATHS := 4

var kind := "military"
var kit := "iron"
var cover_style := true
var stops := 10
var minutes := 14.0
var mates := 0
var mate_falls := 0
var mate_shots := 0
var mate_dealt := 0.0
var masked := true  # 오염 지대에 방독면과 필터를 갖추고 간다(--mask=0이면 맨얼굴)
var most_toxin := 0.0
var f: Dictionary
var start: Vector3
var sci: ScientistSystem
var sys: FacilitySystem
var hurt := {}
var used := {}
var killed := {}
var falls: PackedStringArray = []
var looted := 0
var missed: PackedStringArray = []
var begun := 0
var where_now := ""
var _hits_seen := {}
var _stuck_foe := 0
var _good := Vector3.INF  # 마지막으로 길이 이어진 자리


func _ready() -> void:
	var sd := 7
	var hour := 9.0
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		var v := kv[1] if kv.size() > 1 else ""
		match kv[0]:
			"seed": sd = int(v)
			"kind": kind = v
			"gear": kit = v
			"style": cover_style = v != "plain"
			"aim": aim_deg = float(v)
			"hour": hour = float(v)
			"stops": stops = int(v)
			"minutes": minutes = float(v)
			"mask": masked = v != "0"
			"mates": mates = int(v)
			"log": verbose = true
	rng.seed = sd
	seed(sd)
	WorldTime.reset(sd)
	WorldTime.day = 12
	WorldTime.set_hour(hour)
	world = load("res://game/world/open_world.tscn").instantiate()
	add_child(world)
	world.set("autosave_sec", 0.0)
	cm = world.get_node("ChunkManager")
	sp = world.get_node("ZombieSpawner")
	player = world.get_node("Player")
	player.use_device_input = false
	cm.rebuild_world(TerrainGen.LATEST_WORLD, sd)
	world.get_node("RaidDirector").enabled = false
	sci = get_tree().get_first_node_in_group(ScientistSystem.GROUP)
	sys = FacilitySystem.find(get_tree())
	for n: String in ["HUD", "PauseMenu", "EndingScreen", "StreetLights"]:
		world.get_node(n).queue_free()
	Settings.set_value("grass", 0)
	EventBus.player_damaged.connect(func(n: float) -> void:
		var who := _who()
		hurt[who] = snappedf(float(hurt.get(who, 0.0)) + n, 0.1))
	EventBus.zombie_killed.connect(func(t: String, _p: Vector3) -> void: killed[t] = int(killed.get(t, 0)) + 1)
	EventBus.scientist_killed.connect(func(t: String, _p: Vector3) -> void: killed["과학자 " + t] = int(killed.get("과학자 " + t, 0)) + 1)
	var list: Array = []
	if kind.begins_with("places"):
		list = cm.gen.atlas.places().filter(func(q: Dictionary) -> bool: return kind == "places" or q["kind"] == kind.substr(7))
	elif kind == "metro":
		list = [cm.gen.atlas.metro_stations()[posmod(sd, cm.gen.atlas.metro_stations().size())]]
	else:
		list = cm.gen.atlas.facilities().filter(func(q: Dictionary) -> bool: return q["kind"] == kind)
	var seen := {}
	list = _pick_places(list)
	for q: Dictionary in list:
		if kind.begins_with("places"):  # 종류마다 하나씩
			if seen.has(q["kind"]):
				continue
			seen[q["kind"]] = true
		await _run(q)
		log_day = {}
	get_tree().quit()


func _pick_places(list: Array) -> Array:
	return list


func _equip_kit() -> void:
	# 곡괭이는 어느 장비든 하나 든다(동굴에서 캠)
	player.inventory.clear()
	player.gear.from_dict({})
	for id: String in KITS[kit]["wear"]:
		player.inventory.add_item(id, 1)
		GameCommands.items.request_wear(player, player.inventory.first_slot_of(id))
	for id: String in KITS[kit]:
		if id != "wear":
			player.inventory.add_item(id, int(KITS[kit][id]))
	for id: String in player.inventory.slots.filter(func(s: Variant) -> bool: return s != null and ItemDB.is_gun(s["id"])).map(func(s: Dictionary) -> String: return s["id"]):
		player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]))
	if not KITS[kit].has("stone_pickaxe"):
		player.inventory.add_item("stone_pickaxe", 1)
	if kind == "chem_plant" and masked:
		player.inventory.add_item("gas_mask", 1)
		GameCommands.items.request_wear(player, player.inventory.first_slot_of("gas_mask"))
		player.inventory.add_item("mask_filter", 3)
		player.inventory.add_item("antitoxin", 2)
	for i in 2:
		player.inventory.add_item("energy_bar", 1)
		player.inventory.add_item("water_bottle", 1)


func _run(q: Dictionary) -> void:
	f = q
	hurt = {}
	used = {}
	killed = {}
	falls = []
	missed = []
	looted = 0
	tries = {}
	_new_day()
	var name_of: String = q.get("kind", "metro")
	var z := float(FROM_Z.get(name_of, 6.0 if kind == "metro" else (q["lhalf"] as Vector2).y + 22.0))
	start = (q["xform"] as Transform3D) * Vector3(0, 0, z)
	start.y = cm.gen.height(start.x, start.z) + 0.2
	if name_of == "sea_platform":  # 배를 대고 올라온 계단 위
		start = (q["xform"] as Transform3D) * Vector3(-8.0, 14.1, 16.2)
	player.stats.reset()
	_equip_kit()
	player.waking.spawn_position = start
	player.global_position = start
	player.velocity = Vector3.ZERO
	cm.load_around_now(start, 2)
	for i in 3000:
		await get_tree().physics_frame
		if i > 120 and cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			break
	player.global_position = start
	player.stats.reset()
	_bring_mates()
	begun = Engine.get_physics_frames()
	await _tour()
	var gone: bool = falls.size() >= MAX_DEATHS
	var ran := ""
	if q.has("def") and not (q["def"].get("power", {}) as Dictionary).is_empty():
		ran = " | 장치 " + ("성공" if sys.has_run(q["id"]) or sys.power(q["id"]) == FacilitySystem.POWER_ON else "못 돌림(%s)" % ", ".join(sys.missing_steps(q["id"]).map(func(s: Dictionary) -> String: return s["id"])))
	if kind == "chem_plant":
		ran += " | 중독 최고 %d, 남은 필터 %d개+%d초" % [most_toxin, player.inventory.count_item("mask_filter"), player.gear.filter_left()]
	print("%s 시드 %d %s %s | %.1f분 | 쓰러짐 %d%s %s | 상자 %d 못 감 %s%s | 다침 %d %s | 씀 %s | 처치 %s | 남은 약 %d 탄 %s" % [
		name_of, cm.gen.seed_value, kit, "엄폐" if cover_style else "서서", _min(), falls.size(), " 포기" if gone else "", falls, looted, missed, ran,
		hurt.values().reduce(func(a: float, b: float) -> float: return a + b, 0.0), hurt, used, killed,
		player.inventory.count_item("bandage") + player.inventory.count_item("first_aid_kit"),
		["rifle_ammo", "shotgun_shell", "pistol_ammo"].map(func(i: String) -> int: return player.inventory.count_item(i))])
	if mates > 0:
		_count_mates()
		print("  동료 시드 %d %d명 | 쓰러짐 %d | 쏨 %d | 준 피해 %d | 남은 짐 %s" % [cm.gen.seed_value, mates, mate_falls, mate_shots, mate_dealt, _crew().people.map(func(s: Settler) -> Dictionary: return s.bag.inputs)])


# --- 동료 ---

func _crew() -> SettlerSystem:
	return world.get_node("Settlers")


func _bring_mates() -> void:
	var home := _crew()
	for i in mates:
		var bed: StructurePiece = home.buildings().place("bed", Transform3D(Basis(), start + Vector3(4.0 + i * 2.0, 0.1, 4.0)), 1.0, "", 0, true)
		var s := Settler.new()
		s.key = "mate_%d" % i
		s.character = "lis"
		s.role = "trader"
		s.job = "escort"
		s.health = SettlerDB.num("health", "max")
		s.fed = 400.0
		home._give_bed(s, bed)
		s.pos = start + Vector3(1.5 + i, 0, 1.0)
		home.people.append(s)
		for it: Array in [["rifle", 1], ["rifle_ammo", 60], ["spear", 1], ["bandage", 6], ["canned_food", 3]]:
			home.sim().insert(s.pack(), it[0], it[1])
		SettlerCrew.give_order(home, s, player, "follow")


var _mate_was := {}
var _minding := false


## 몸이 새로 생기면 셈이 0부터라, 늘어난 만큼만 더한다.
func _count_mates() -> void:
	for s in _crew().people:
		if s.body == null:
			continue
		var w: Dictionary = _mate_was.get_or_add(s.key, {"body": s.body, "shots": 0, "dealt": 0.0, "down": false})
		if w["body"] != s.body:
			w.merge({"body": s.body, "shots": 0, "dealt": 0.0}, true)
		mate_shots += s.body.shots - int(w["shots"])
		mate_dealt += s.body.dealt - float(w["dealt"])
		if s.is_fallen() and not w["down"]:
			mate_falls += 1
			_say("동료 쓰러짐")
		w.merge({"shots": s.body.shots, "dealt": s.body.dealt, "down": s.is_fallen()}, true)


## 곁에 적이 없으면 쓰러진 동료에게 가서 붕대로 일으킨다.
func _mind_mates() -> void:
	_count_mates()
	if _minding:
		return
	_minding = true
	for s in _crew().people:
		if s.is_fallen() and s.body != null and not player.stats.dead and _threat(20.0) == null and s.pos.distance_to(player.global_position) < 40.0:
			if await _go(s.pos, 1.6, "이동"):
				await _ticks(120, "일으키기")
				if is_instance_valid(s.body):
					_say("동료 일으킴 %s" % GameCommands.people.request_revive(player, s.body))
	_minding = false


func _min() -> float:
	return (Engine.get_physics_frames() - begun) / 3600.0


func _over() -> bool:
	return falls.size() >= MAX_DEATHS or _min() > minutes


func _say(t: String) -> void:
	if verbose:
		print("  %.1f분 체력 %d %s | %s" % [_min(), player.stats.health, Vector3i((f["xform"] as Transform3D).affine_inverse() * player.global_position), t])


## 쓰러졌으면 적고, 시설 밖에서 다시 시작한다(가진 것은 그대로).
func _revive() -> bool:
	if not player.stats.dead:
		return false
	falls.append("%.1f분 %s@%s(%s)" % [_min(), last_hit, Vector3i((f["xform"] as Transform3D).affine_inverse() * player.global_position), where_now])
	_say("쓰러짐 " + last_hit)
	await _ticks(300)
	player.waking.respawn_after_death()
	player.crouch_input = false
	player.global_position = start
	_path_goal = Vector3.INF
	await _ticks(120)
	return true


# --- 돌아보기 ---

func _tour() -> void:
	where_now = "들어가기"
	if kind == "metro":
		for p: Vector3 in [Vector3(-6.0, 0, 0), Vector3(11, -6, 0), Vector3(3.4, -12, 10.4)]:
			await _reach((f["xform"] as Transform3D) * p, 1.2, "역 %s" % p)
			_say("역 %s" % p)
	await _loot_until(stops)
	if f.has("def") and not (f["def"].get("power", {}) as Dictionary).is_empty():
		await _power()
		if kind == "chem_plant" and sys.has_step(f["id"], "breaker"):  # 셔터가 열린 약품 보관실
			await _loot_until(looted + 6)


func _loot_until(goal: int) -> void:
	while looted < goal and not _over():
		await _revive()
		var c := _next_box()
		if c == null:
			break
		where_now = c.kind
		tries[c.node_id] = 9
		var stand := c.global_position + c.global_basis.z * (c.size.z * 0.5 + 0.6)
		if await _go(stand, 1.5, "이동") or await _reach(c.global_position, 1.4 + maxf(c.size.x, c.size.z) * 0.4, c.kind):
			await _ticks(int(SEARCH_SEC * 60), "뒤지기")
			if is_instance_valid(c) and not player.stats.dead:
				GameCommands.gather.request_loot(player, c)
				looted += 1
				_trim()


## 줍다가 찬 가방: 싸움에 쓰는 것만 남긴다(재기 위한 것이라 나머지는 버린다). 상자에서 나온 약과 탄약은 쓴다.
func _trim() -> void:
	for i in player.inventory.slots.size():
		var s: Variant = player.inventory.get_slot(i)
		if s != null and str(ItemDB.get_item(s["id"]).get("category", "")) not in ["medical", "ammo", "food", "drink"] and not KITS[kit].has(s["id"]) and s["id"] != "stone_pickaxe":
			player.inventory.take_from_slot(i, int(s["count"]))


func _reach(to: Vector3, r: float, what: String) -> bool:
	for k in 5:
		if _over():
			return false
		if await _go(to, r, "이동"):
			return true
		if not await _revive():
			if k >= 1:
				break
	var at := (f["xform"] as Transform3D).affine_inverse() * to
	missed.append("%s%s" % [what, Vector3i(at)])
	return false


func _next_box() -> LootContainer:
	var best: LootContainer = null
	var bd := INF
	var half: Vector2 = f["lhalf"]
	for n in get_tree().get_nodes_in_group("loot_containers"):
		var c := n as LootContainer
		if c.searched or tries.has(c.node_id) or not c.can_interact():
			continue
		var l := (f["xform"] as Transform3D).affine_inverse() * c.global_position
		if kind == "metro":
			if l.y > -4.0 or l.length() > 260.0:
				continue
		elif absf(l.x) > half.x + 6.0 or absf(l.z) > half.y + 6.0:
			continue
		if l.y < -4.0 and kind != "metro" and not sys.has_step(f["id"], "breaker"):
			continue
		if kind == "chem_plant" and Rect2(-22.2, -5.8, 9.2, 6.8).has_point(Vector2(l.x, l.z)) and l.y < 3.0 and not sys.has_step(f["id"], "breaker"):  # 잠긴 약품 보관실
			continue
		var d := c.global_position.distance_to(player.global_position) + absf(c.global_position.y - player.global_position.y) * 4.0
		if d < bd:
			bd = d
			best = c
	return best


## 준비를 차례로 마치고 장치를 돌린 뒤 끝날 때까지 버틴다.
func _power() -> void:
	where_now = "장치"
	if DigWork.is_dig(f):
		await _dig()
		return
	for id: String in NEEDS:
		player.inventory.add_item(id, NEEDS[id])
	for k in 14:
		if _over() or sys.has_run(f["id"]) or sys.power(f["id"]) == FacilitySystem.POWER_ON:
			return
		await _revive()
		for id: String in NEEDS:  # 다시 시작할 때 드는 재료도 가지고 있다고 친다
			player.inventory.add_item(id, maxi(0, int(NEEDS[id]) - player.inventory.count_item(id)))
		var left := sys.missing_steps(f["id"])
		var dev: Node3D = null
		for n: Node in world.find_children("*", "", true, false):
			if n is FacilityDevice and n.facility == f["id"] and (n.step == left[0]["id"] if not left.is_empty() else n.kind == "lever"):
				dev = n
			elif n is FacilityGenerator and n.facility == f["id"] and n.can_interact():
				dev = n
		if dev == null:
			_say("장치 없음 %s" % [left])
			await _go(sys.generator_position(f), 6.0, "이동")
			await _ticks(120)
			continue
		where_now = "장치 " + (str(left[0]["id"]) if not left.is_empty() else "시동")
		if not await _go(dev.global_position + dev.global_basis.z * 1.2, 1.3, "이동") and not await _reach(dev.global_position, 1.9, where_now):
			continue
		var ok: bool = GameCommands.sites.request_start_generator(player, dev) if dev is FacilityGenerator else GameCommands.sites.request_use_device(player, dev)
		_say("%s %s" % [where_now, ok])
		if not ok:
			await _ticks(30)
		if sys.power(f["id"]) == FacilitySystem.POWER_STARTING:
			where_now = "버티기"
			while sys.power(f["id"]) == FacilitySystem.POWER_STARTING and not player.stats.dead:
				await _care()
				var foe := _threat(26.0)
				if foe != null:
					await _fight(foe)
				else:
					await _ticks(10)
			_say("버티기 끝 %s" % sys.power(f["id"]))


## 거대 굴착기: 기관실에 연료 15개를 넣고 운전실에서 돌린 뒤, 연료가 떨어질 때까지 버티고 저장통에서 꺼낸다.
func _dig() -> void:
	for kind_of: String in ["fueler", "fueler", "lever", "bunker"]:
		var done := false
		for k in 6:
			if _over() or done:
				break
			await _revive()
			var dev: Node3D = null
			for n: Node in world.find_children("*", "", true, false):
				if n is FacilityDevice and n.facility == f["id"] and n.kind == kind_of:
					dev = n
			if dev == null:
				await _go(sys.generator_position(f), 20.0, "이동")
				continue
			where_now = "장치 " + kind_of
			if kind_of == "fueler" and player.inventory.count_item("fuel") < 10:  # 싸우는 동안 봇이 가방을 비우므로 그때그때 든다
				player.inventory.take_from_slot(player.inventory.slots.size() - 1, 999)
				player.inventory.add_item("fuel", 10)
			if await _go(dev.global_position + dev.global_basis.z * 1.1, 1.0, "이동") or await _reach(dev.global_position, 1.9, where_now):
				done = GameCommands.sites.request_use_device(player, dev)
				_say("%s %s 연료 %d" % [where_now, done, player.inventory.count_item("fuel")])
		if kind_of == "lever" and done:
			where_now = "굴착"
			var most := 0
			while DigWork.running(sys, f) and not player.stats.dead:
				most = maxi(most, sp.active_count())
				await _care()
				var foe := _threat(26.0)
				if foe != null:
					await _fight(foe)
				else:
					await _ticks(10)
			_say("굴착 끝: 저장통 %s 남은 연료 %.1f 물결 %d 좀비 최대 %d" % [DigWork.bin(sys, f), DigWork.fuel(sys, f), sys.state_of(f["id"])["wave"], most])


# --- 걷기(층을 가린다) ---

func _path_to(to: Vector3) -> PackedVector3Array:
	return NavigationServer3D.map_get_path(player.get_world_3d().navigation_map, player.global_position, to, true)


func _cover() -> CoverMap:
	return sci.cover


func _go(to: Vector3, reach: float, what: String) -> bool:
	var stuck := 0.0
	var best := INF
	var limit := 60.0 + player.global_position.distance_to(to) * 0.9
	var spent := 0.0
	player.crouch_input = false
	player.aiming.held = false
	_path_goal = Vector3.INF
	while spent < limit and not player.stats.dead:
		var off := to - player.global_position
		var flat := Vector2(off.x, off.z).length()
		if flat <= reach and absf(off.y) < 1.7:
			player.move_input = Vector2.ZERO
			return true
		await _care()
		var foe := _threat(12.0)
		if foe != null:
			player.move_input = Vector2.ZERO
			await _fight(foe)
			_path_goal = Vector3.INF
			best = INF
			stuck = 0.0
			spent += 1.0
			continue
		_repath -= 1.0 / 6.0
		if _path_goal.distance_to(to) > 0.5 or _repath <= 0.0:
			_repath = 3.0
			_path_goal = to
			_path = _path_to(to)
			_path_i = 1
			if not _path.is_empty() and _path[_path.size() - 1].distance_to(to) < 2.5:
				_good = player.global_position
			elif _good != Vector3.INF and _good.distance_to(player.global_position) < 12.0 and stuck > 3.0:  # 싸우다 길 밖 틈으로 들어갔으면 왔던 곳으로 나온다
				_path = PackedVector3Array([player.global_position, _good])
		while _path_i < _path.size() - 1 and Vector2(_path[_path_i].x - player.global_position.x, _path[_path_i].z - player.global_position.z).length() < 0.5:
			_path_i += 1
		var wp := _path[_path_i] if _path_i < _path.size() else to
		_look(wp + Vector3.UP * 1.5, 0.0)
		player.move_input = Vector2(0, 1)
		player.sprint_input = player.stats.stamina > (30.0 if player.is_sprinting else 80.0) and flat > 12.0
		await _ticks(6, what)
		spent += 0.1
		var left := 0.0
		for i in range(_path_i, _path.size() - 1):
			left += _path[i].distance_to(_path[i + 1])
		left += player.global_position.distance_to(wp)
		if left < best - 0.3:
			best = left
			stuck = 0.0
		else:
			stuck += 0.1
			if stuck > 3.0 and fmod(stuck, 2.0) < 0.11:
				player.request_jump()
			if stuck > 12.0:
				break
	player.move_input = Vector2.ZERO
	if not player.stats.dead:
		_say("못 감 %s 남은 %.1f 길 끝 %s" % [Vector3i((f["xform"] as Transform3D).affine_inverse() * to), best, Vector3i((f["xform"] as Transform3D).affine_inverse() * _path[_path.size() - 1]) if not _path.is_empty() else "없음"])
	return false


# --- 싸움 ---

func _who() -> String:
	var best := ""
	for s in sci.active():
		if s.hits_on_player > int(_hits_seen.get(s.get_instance_id(), 0)):
			_hits_seen[s.get_instance_id()] = s.hits_on_player
			best = "과학자 " + s.type_id
	last_hit = best if best != "" else super()
	if last_hit == "기타" and player.stats.bleeding:
		last_hit = "출혈"
	return last_hit


func _sees(c: Creature) -> bool:
	return not AreaHit.is_covered(player.get_world_3d().direct_space_state, player.global_position + Vector3.UP * 1.5, c.global_position + Vector3.UP * (1.4 if c is Scientist else 1.0))


## 겨눌 곳을 본다: 서 있는 표적을 잠시 겨누면 흔들림이 줄어든다.
func _aim_at(foe: Creature, held: float) -> void:
	var still := Vector2(foe.velocity.x, foe.velocity.z).length() < 0.4 and held > 0.7 and player.aiming.held
	var mark := foe.global_position + Vector3.UP * (0.6 if foe is Animal else (1.35 if foe is Scientist and not foe.crouched else 1.1))
	if ItemDB.is_gun(player.equipped_id):  # 사람처럼 앞과 위를 겨눈다
		mark = BulletFlight.lead(player.get_eye_position(), mark, BulletFlight.pace_of(foe) - BulletFlight.carried(player), float(player.arms.held_gun()["speed"]))
	_look(mark, aim_deg * (0.4 if still else 1.0))


## 눈앞의 적: 쫓아오는 좀비·짐승, 그리고 보이는 과학자(멀리서 먼저 본 것도 쏜다).
func _threat(r: float) -> Creature:
	var best := super(r)
	var bd := best.global_position.distance_to(player.global_position) if best != null else INF
	if best != null and bd > 2.5 and not _sees(best):  # 벽이나 바닥 너머
		best = null
		bd = INF
	if best != null and bd < 5.0:
		return best
	for s in sci.active():
		if s.is_dead() or s.is_ally():
			continue
		var d := s.global_position.distance_to(player.global_position)
		if d < minf(bd, 90.0 if s.is_fixed() else 55.0) and int(_ignore.get(s.get_instance_id(), 0)) < Engine.get_physics_frames() and _sees(s):
			bd = d
			best = s
	return best


func _gun_for(d: float) -> String:
	var order: Array = ["rifle", "smg", "pistol", "shotgun"] if d > 11.0 else ["shotgun", "smg", "pistol", "rifle"]
	for id: String in order:
		if player.inventory.count_item(id) > 0 and (player.arms.get_mag(id) > 0 or player.inventory.count_item(str(ItemDB.get_gun(id)["ammo"])) > 0):
			if id == "shotgun" and d > 16.0:
				continue
			return id
	return ""


## 좀비에게는 탄약을 아낀다: 한 마리뿐인 흔한 좀비는 창으로, 몰리거나 위험한 것은 가까운 거리의 총으로. 소총은 특수 좀비에게만.
func _gun_for_zombie(foe: Creature, d: float) -> String:
	var near := 0
	for z in sp.get_active():
		near += 1 if not z.is_dead() and z.global_position.distance_to(player.global_position) < 9.0 else 0
	var risky := foe.type_id not in ["walker", "worker", "soldier", "researcher", "runner"]
	if near < 2 and not risky and player.stats.health > 45.0 or d > 20.0:
		return ""
	var g := _gun_for(minf(d, 10.0))
	return "" if g == "rifle" and not risky and near < 4 else g


func _heal(below: float) -> void:
	var s := player.stats
	if s.health < below - 25.0 and s.health < 60.0 and _use(["first_aid_kit"]):
		used["first_aid_kit"] = int(used.get("first_aid_kit", 0)) + 1
	elif (s.health < below or s.bleeding) and _use(["bandage", "painkillers", "first_aid_kit"]):
		used["붕대·진통제"] = int(used.get("붕대·진통제", 0)) + 1


func _care() -> void:
	var s := player.stats
	if s.dead:
		return
	if mates > 0:
		await _mind_mates()
	most_toxin = maxf(most_toxin, s.toxin)
	if s.toxin > 40.0:
		_use(["antitoxin"])
	if s.bleeding or s.health < 60.0:
		_heal(70.0)
	if s.hunger < 40.0:
		_use(FOODS)
	if s.thirst < 40.0:
		_use(DRINKS)


## 엄폐 자리에 숨는다: 약을 쓰고 재장전하고 숨을 고른 뒤 돌아온다. 숨을 곳이 없으면 false.
func _hide_from(foe: Creature) -> bool:
	var eye := foe.global_position + Vector3.UP * 1.5
	_cover().request(player.global_position, 12.0)
	for i in 40:
		if _cover().pending() == 0:
			break
		await _ticks(1)
	var spot := _cover().find(player.get_world_3d().direct_space_state, player.global_position, eye, {"radius": 12.0, "keep": [5.0, 45.0]}, rng)
	if spot.is_empty():
		return false
	var to: Vector3 = spot["pos"]
	var t := 0.0
	while t < 4.0 and not player.stats.dead and Vector2(to.x - player.global_position.x, to.z - player.global_position.z).length() > 0.45:
		var path := _path_to(to)
		_look((path[1] if path.size() > 1 else to) + Vector3.UP * 1.5, 0.0)
		player.move_input = Vector2(0, 1)
		player.sprint_input = true
		await _ticks(6, "숨기")
		t += 0.1
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	player.crouch_input = true
	t = 0.0
	while t < 12.0 and not player.stats.dead:
		var g := player.equipped_id
		if ItemDB.is_gun(g) and player.arms.get_mag(g) < int(ItemDB.get_gun(g)["magazine"]) and not player.arms.is_reloading():
			GameCommands.combat.request_reload(player)
		_heal(80.0)
		var near := super_threat(7.0)
		if near != null:
			break
		if player.stats.health > 75.0 and not player.arms.is_reloading() and t > 1.5:
			break
		if t > 4.0 and not player.arms.is_reloading() and player.inventory.count_item("bandage") + player.inventory.count_item("first_aid_kit") == 0:
			break
		await _ticks(30, "숨기")
		t += 0.5
	if not player.stats.dead and _sees(foe) == false and is_instance_valid(foe) and not foe.is_dead():  # 내다보는 자리로
		var peek: Vector3 = spot["peek"]
		_look(peek + Vector3.UP * 1.5, 0.0)
		player.crouch_input = false
		for i in 12:
			if Vector2(peek.x - player.global_position.x, peek.z - player.global_position.z).length() < 0.3:
				break
			player.move_input = Vector2(0, 1)
			await _ticks(3)
	player.move_input = Vector2.ZERO
	player.crouch_input = false
	return true


## 바로 곁까지 온 것(누구든).
func super_threat(r: float) -> Creature:
	var t := _threat(r)
	return t if t != null and t.global_position.distance_to(player.global_position) < r else null


func _fight(foe: Creature) -> void:
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	_path_goal = Vector3.INF
	await _ticks(20, "싸움")
	var t := 0.0
	if verbose and foe is Zombie and _stuck_foe == foe.get_instance_id():
		_say("또 %s %.1fm 높이 %.1f 상태 %d 자리 %s 보임 %s" % [foe.type_id, foe.global_position.distance_to(player.global_position), foe.global_position.y - player.global_position.y, foe.state, ((f["xform"] as Transform3D).affine_inverse() * foe.global_position).snappedf(0.1), _sees(foe)])
	_stuck_foe = foe.get_instance_id()
	if foe is Scientist:
		_say("맞섬 %s %.0fm" % [foe.type_id, foe.global_position.distance_to(player.global_position)])
	var seen_at := 0.0
	var hp_in := player.stats.health
	var no_cover := 0.0
	var steady := 0.0
	while t < 60.0 and is_instance_valid(foe) and foe.is_active() and not foe.is_dead() and not player.stats.dead:
		var other := _threat(5.0)
		if other != null and other != foe and (other.global_position.distance_to(player.global_position) < 5.0 or not _sees(foe)):
			foe = other
			await _ticks(10, "싸움")
		var d := foe.global_position.distance_to(player.global_position)
		var sees := _sees(foe)
		var shooter := foe is Scientist
		if not sees:
			seen_at += 0.1
			player.move_input = Vector2.ZERO
			if seen_at > (2.5 if shooter else 1.5):
				_ignore[foe.get_instance_id()] = (Engine.get_physics_frames() + 90) if shooter else (Time.get_ticks_msec() + 300)
				break
			await _ticks(6, "싸움")
			t += 0.1
			continue
		seen_at = 0.0
		var w := _gun_for(d)
		if foe is Zombie:
			w = _gun_for_zombie(foe, d)
		if shooter and w == "" and d > 15.0:  # 멀리 쏠 탄이 없으면 덤비지 않고 갈 길을 간다
			_ignore[foe.get_instance_id()] = Engine.get_physics_frames() + 480
			break
		if w == "":
			w = "spear" if player.inventory.count_item("spear") > 0 else ""
		if w != player.equipped_id and w != "":
			_equip(w)
			await _ticks(12, "싸움")
		var gun := ItemDB.is_gun(w)
		if shooter and d > 35.0 and t > 8.0:  # 멀어서 맞히지 못하면 멈춰 있지 않고 갈 길을 간다
			_ignore[foe.get_instance_id()] = Engine.get_physics_frames() + 480
			break
		if cover_style and shooter and d > 5.0 and t > no_cover and (player.stats.health < 50.0 or hp_in - player.stats.health > 28.0 or player.arms.is_reloading() or (gun and player.arms.get_mag(w) == 0)):
			player.aiming.held = false
			if await _hide_from(foe):
				hp_in = player.stats.health
				steady = 0.0
			else:
				no_cover = t + 2.0
			t += 1.0
			if is_instance_valid(foe) and not _sees(foe) and _threat(55.0) != null:
				foe = _threat(55.0)
			await _ticks(12, "싸움")
			continue
		if player.stats.health < 45.0 or player.stats.bleeding and d > 6.0:
			_heal(50.0)
		player.aiming.held = gun and d > 6.0
		if gun:
			_aim_at(foe, steady)
			steady += 0.1
			# 총 쏘는 적 앞에서는 다음 발까지 옆으로 움직이고 쏘기 직전에 멈춘다
			var idle := maxf(player.attack_cooldown_left, player.arms.reload_left)
			player.move_input = Vector2(0, -1) if d < 4.0 and not shooter else (Vector2(1.0 if fmod(t, 2.4) < 1.2 else -1.0, 0) if shooter and idle > 0.25 else Vector2.ZERO)
			if player.attack_cooldown_left <= 0.0 and not player.arms.is_reloading():
				await _ticks(5, "싸움")
				if is_instance_valid(foe) and not foe.is_dead():
					_aim_at(foe, steady)
				if player.try_attack().get("fired", false):
					var ammo := str(ItemDB.get_gun(w)["ammo"])
					used[ammo] = int(used.get(ammo, 0)) + 1
		else:
			_look(foe.global_position + Vector3.UP * 1.0, 0.0)
			var stat := player.arms.get_weapon_stats()
			if player.stats.stamina < float(stat["stamina"]):
				player.move_input = Vector2(0, -1)
			elif d < float(stat["range"]) + 0.2:
				player.move_input = Vector2.ZERO
				player.try_attack()
			else:
				var spits: bool = foe is Zombie and not foe.skills.ranged.is_empty()  # 멀리서 뱉는 것은 기다리지 않고 달려가 친다
				player.move_input = Vector2(0, 1.0 if shooter or spits else (0.6 if d < 7.0 else 0.0))
				player.sprint_input = spits and d > 4.0 and player.stats.stamina > 30.0
		await _ticks(6, "싸움")
		t += 0.1
	if is_instance_valid(foe) and foe is Scientist:
		_say("싸움 끝 %s %.0f초 적 체력 %d" % [foe.type_id, t, foe.health])
	player.aiming.held = false
	player.move_input = Vector2.ZERO
	player.crouch_input = false
	for k in 5:  # 떨어진 탄약·약을 줍는다
		if player.stats.dead or _threat(8.0) != null:
			break
		var got := false
		for n in get_tree().get_first_node_in_group("dynamic_pickups_root").get_children():
			if n is Pickup and (n as Pickup).can_interact() and n.global_position.distance_to(player.get_eye_position()) < 3.4:
				GameCommands.gather.request_pickup(player, n)
				got = true
		if not got:
			break
		await _ticks(12, "줍기")
	_trim()
	if not player.stats.dead and player.stats.health < 65.0:
		_heal(75.0)
