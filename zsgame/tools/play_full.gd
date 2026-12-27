## 적을 켠 채 새 게임부터 엔딩까지 이어서 하는 플레이 점검(실제 입력만, 체력 고정·물건 지급 없음).
## 앞쪽 도구에 더한 것: 창·옷·붕대·총을 스스로 갖추기, 과학자와 싸우기, 밤에는 집에서 자기, 곁가지 목표(전진 기지·차고·대문·동굴)는 한 번씩 해 보고 안 되면 본 목표로 가기.
## --skip=car,sea 곁가지를 건너뛴다. 걸린 게임 시간과 쓰러진 횟수는 "== 집계", "== 걸린 날" 줄에 남는다.
extends "res://tools/play_base.gd"

const WEAR := ["pack_small", "pack_hiker", "pack_army", "beanie", "hard_hat", "metal_helmet", "combat_helmet", "padded_jacket", "wood_vest", "fur_coat", "metal_vest", "ballistic_vest",
	"work_gloves", "metal_bracers", "padded_pants", "metal_leg_guards", "work_boots", "combat_boots"]  # 뒤로 갈수록 좋은 것(칸마다)
const GUNS := ["pistol", "smg", "shotgun", "rifle"]
const SLOW := ["brute", "bloater", "armored"]
const HEALS := ["first_aid_kit", "bandage", "painkillers"]
const MELEE := ["saw_bat", "spear", "barbed_bat", "pipe", "fire_axe", "wood_club", "iron_axe", "stone_axe", "knife", "iron_pickaxe", "stone_pickaxe"]
const PARTS_AT := ["power_plant", "military", "research_lab", "city", "industrial"]

var deaths := 0
var _on_guard := false
var _trip := false
var goal_from := 0.0
var _side := {}
var _busy := false  # 갖추기·잠자러 가기가 서로를 부르지 않게
var _tried := {}  # 시설마다 들어간 횟수


func _ready() -> void:
	max_tries = 30
	drink_below = 58.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--skip="):
			for s in a.substr(7).split(",", false):
				_side[s] = 1
	EventBus.player_died.connect(func() -> void: deaths += 1)
	EventBus.rescue_arrived.connect(func(stats: Dictionary) -> void:  # 싸우던 손이 화면을 닫기 전에 남긴다
		say("== 구조됨: %s, 무전기까지 %.0fm" % [stats, flat((machines("radio")[0] as Node3D).global_position) if not machines("radio").is_empty() else -1.0])
		await get_tree().process_frame
		await shot("rescued"))
	super()


## 엔딩까지 본 뒤 --after=날수 만큼 같은 월드에서 더 산다: 저장하고 불러오고, 다음 습격을 맞고, 하던 일을 이어 한다.
func finale() -> void:
	await super()
	var days := 0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--after="):
			days = int(a.substr(8))
	if days == 0 or eg().stage() != "done":
		return
	EventBus.rescue_arrived.connect(func(_s: Dictionary) -> void: say("!! 엔딩이 또 나옴"))
	var wood := 0
	say("== 엔딩 뒤 %d일째: 멈춤 %s, 화면 %s, 안내 %s" % [WorldTime.day, get_tree().paused, hud.visible, hud.get_objective_text().replace("\n", " | ")])
	await _reload("엔딩 바로 뒤")
	var from := WorldTime.day
	while WorldTime.day < from + days:
		await _care()
		await stash()
		await sleep_night()
		wood = has("wood")
		if wood < 150:
			await gather("wood", wood + 30)
		else:
			await go(base + Vector3(0, 0, 5), 2.0)
			await wait(600)
		say("== 엔딩 뒤 %d일째 %.1f시: 나무 %d → %d, 쓰러짐 합 %d, 습격 %s, 안내 %s" % [WorldTime.day, WorldTime.hour, wood, has("wood"), deaths, _raid().last_result if not _raid().active else "중", hud.get_objective_text().replace("\n", " | ")])
	await place_near("foundation")
	await _reload("엔딩 %d일 뒤" % days)
	await shot("after_days")


func _raid() -> RaidDirector:
	return get_tree().get_first_node_in_group("raid_director") as RaidDirector


## 빠른 저장(F5) → 빠른 불러오기(F9) → 시작 메뉴에서 이어하기까지, 엔딩을 본 상태와 가진 것이 그대로인가.
func _reload(what: String) -> void:
	var want := _digest()
	var day := eg().rescued_day
	await act("quick_save")
	await act("quick_load")
	await wait(30)
	_compare(what + " 불러오기", want)
	want = _digest()
	await act("quick_save")
	await act("release_mouse")
	await wait(5)
	await click_button("시작 메뉴로")
	await wait(5)
	await click_button("저장하지 않고 나가기")
	await wait(30)
	await click_button("이어하기")
	await world_up()
	_bind()
	await wait(60)
	_compare(what + " 이어하기", want)
	var screen := get_tree().get_first_node_in_group("ending_screen") as EndingScreen
	say("== %s 불러온 뒤: 구조됨 %s(%d일째, 저장 전 %d), 엔딩 화면 %s, 멈춤 %s" % [what, eg().rescued, eg().rescued_day, day, screen.is_open, get_tree().paused])


func before_goals() -> void:
	var stop := until
	await super()
	until = stop
	goal_from = now()


func keep_save(id: String) -> void:
	say("== 걸린 날 %s: 게임 %.1f시간, 모두 %.2f일, 쓰러짐 합 %d, 상자 %d" % [id, now() - goal_from, (now() - 32.0) / 24.0, deaths, boxes])
	goal_from = now()
	if id == "before_call":
		await _brace()
	await super(id)


## 구조를 요청하기 전에 처음 하는 사람처럼 갖춘다: 포탑 셋에 탄을 채우고, 무기와 약을 들고, 아침에 부른다.
func _brace() -> void:
	var spot := (machines("radio")[0] as Node3D).global_position
	for k in 6:
		if machines("turret").size() >= (4 if OS.get_cmdline_user_args().has("--supply") else 1) or p.stats.dead:
			break
		await put("turret", spot + Vector3([3.4, -3.4, 3.4, -3.4, 4.5, -4.5][k], 0, [3.0, -3.0, -3.0, 3.0, 0.0, 0.0][k]))
	var spare := cost_of("generator")
	if machines("generator").size() < 2 and (OS.get_cmdline_user_args().has("--supply") or spare.keys().all(func(i: String) -> bool: return has(i) >= int(spare[i]))):  # 무전기 40W + 포탑 15W씩
		await put("generator", (machines("generator")[0] as Node3D).global_position + Vector3(-3.0, 0, 0))
	await sleep_night()
	await feed()
	_trip = true
	await _supply()
	_trip = false
	for q: StructurePiece in machines("turret"):
		if has("ammo") == 0 and not machines("assembler").is_empty():
			var a := machines("assembler")[0] as StructurePiece
			if await open_at(a):
				await panel_do("take", "ammo")
				await close()
		if await open_at(q):
			await panel_do("insert", "ammo")
			await close()
	await _care_wounds()
	say("요청 앞: 포탑 %d대, 남은 포탑 탄 %d, 총 %s" % [machines("turret").size(), has("ammo"), GUNS.filter(func(g: String) -> bool: return has(g) > 0)])


# ---------------------------------------------------------------- 갖추기

func has(id: String) -> int:
	return p.inventory.count_item(id)


func sleep_night() -> void:
	if eg().stage() == "wait" or get_tree().paused:  # 구조를 기다리는 동안에는 잘 수 없고, 엔딩 화면이 떠 있으면 finale이 맡는다
		return
	var mine := p.waking.home_bed_piece()
	if WorldTime.is_night() and mine != null and not p.stats.dead and flat(mine.global_position) < 60.0:
		for off: Vector3 in [Vector3.ZERO, Vector3(1.3, 0, 0), Vector3(-1.3, 0, 0), Vector3(0, 0, 1.3), Vector3(0, 0, -1.3)]:  # 벽이나 가구에 가려 침대가 안 잡히면 다른 쪽에 선다
			if off != Vector3.ZERO:
				await go(mine.global_position + mine.global_basis * off, 0.4, 12.0)
			else:
				await go(mine.global_position, 1.4, 60.0)
			if not is_instance_valid(mine) or p.stats.dead or await interact_with(mine):
				break
	await super()
	for k in 40:  # 습격이나 가까운 좀비 때문에 못 잤으면 집을 지키다 다시 눕는다
		if not WorldTime.is_night() or p.stats.dead or machines("bed").is_empty() or p.waking.home_bed_piece() == null or flat(p.waking.home_bed_piece().global_position) > 60.0:
			break
		if _threat(12.0) != null:
			await fight()
		await wait(200)
		if k % 3 == 2:
			await super()
	if not _busy and not p.stats.dead and not eg().stage() in ["call", "power"]:  # 무전기를 지은 뒤에는 멀리 나가 다치지 않고 바로 전기와 요청으로
		_busy = true
		await gear_up()
		_busy = false


## 짓는 동안에도 좀비가 붙으면 도면을 내리고 싸운 뒤 이어서 짓는다.
func wait(frames: int) -> void:
	await super(frames)
	if _on_guard or p == null or not is_instance_valid(p) or p.stats == null or p.stats.dead or p.build == null or not p.build.active or _threat(3.0) == null:
		return
	_on_guard = true
	await act("toggle_build")
	await fight()
	if not p.stats.dead and not p.build.active:
		await act("toggle_build")
	_on_guard = false


## 가진 것으로 만들 수 있는 것부터: 창, 붕대, 옷, 약, 탄약. 재료는 넉넉할 때만 쓴다.
func gear_up() -> void:
	await _wear_best()
	if machines("workbench").is_empty() and machines("workbench_2").is_empty() and machines("workbench_3").is_empty() or base == Vector3.INF or flat(base) > 120.0:
		return
	var no_bed := _no_bed() and p.objectives.step > Objectives.index_of("bed")
	if WorldTime.is_night() and p.objectives.step > Objectives.index_of("bed"):  # 재료를 구하러 나가는 것은 아침에
		if no_bed:
			say("침대가 부서져 집에서 아침을 기다림")
			for k in 320:
				if not WorldTime.is_night() or p.stats.dead:
					break
				if _threat(10.0) != null:
					await fight()
				await wait(200)
		if WorldTime.is_night():
			return
	if no_bed:  # 습격에 부서졌으면 다시 놓는다(전진 기지의 침대에서 일어나면 집까지 너무 멀다)
		await do_bed()
	if machines("furnace").is_empty() and p.objectives.step > Objectives.index_of("furnace") and not p.stats.dead:
		say("화로가 부서져 다시 놓음")
		await need(cost_of("furnace"))
		if not p.stats.dead:
			await place_near("furnace")
	if not MELEE.slice(0, 5).any(func(id: String) -> bool: return has(id) > 0) and p.objectives.step > 9:
		if has("scrap_metal") < 9:
			await gather("scrap_metal", 9)
		if await research("weapon_craft") and has("spear") == 0:
			await need({"wood": 5, "scrap_metal": 3})
			await craft("spear")
	if p.tech.unlocked.has("weapon_craft") and has("spear") == 1 and has("wood") >= 15 and has("scrap_metal") >= 9:
		await craft("spear")  # 부서질 때를 위한 하나 더
	if has("cloth") >= 10 and not p.tech.unlocked.has("tailoring") and p.objectives.step > 12:
		await research("tailoring")
	if p.tech.unlocked.has("tailoring"):
		for e: Array in [["body", "padded_jacket", 16], ["legs", "padded_pants", 12], ["hands", "work_gloves", 6], ["feet", "work_boots", 6]]:
			if _worn(e[0]) == "" and has("cloth") >= int(e[2]) + 4 and (e[1] != "work_boots" or has("scrap_metal") >= 2):
				if await craft(e[1]):
					await use_item(e[1])
					await wait(10)
	while has("bandage") < 5 and has("cloth") >= 8 and not p.stats.dead:
		if not await craft("bandage"):
			break
	if p.tech.unlocked.has("metalwork") and p.tech.unlocked.has("tailoring") and p.objectives.step > Objectives.index_of("power"):
		if not machines("workbench").is_empty():
			return
		if not p.tech.unlocked.has("plate_armor"):
			await need({"cloth": 6})
			await research("plate_armor")
		if p.tech.unlocked.has("plate_armor"):
			for e: Array in [["body", "metal_vest", 7, 5], ["head", "metal_helmet", 3, 2], ["legs", "metal_leg_guards", 4, 3], ["hands", "metal_bracers", 2, 2]]:
				if not _worn(e[0]) in [e[1], "ballistic_vest", "combat_helmet"] and has("cloth") >= int(e[3]):
					await need({"metal_plate": e[2]})
					if has("metal_plate") >= int(e[2]) and await craft(e[1]):
						await use_item(e[1])
						await wait(10)


func _worn(slot: String) -> String:
	var it: Variant = p.gear.to_dict().get(slot, p.gear.to_dict().get("slots", {}).get(slot, null))
	return "" if it == null else (str(it) if it is String else str((it as Dictionary).get("id", "")))


func _wear_best() -> void:
	for id: String in WEAR:
		if has(id) == 0:
			continue
		var slot := str(ItemDB.get_item(id)["wear"]["slot"])
		if WEAR.find(_worn(slot)) < WEAR.find(id):
			await use_item(id)
			await wait(10)
			say("입음: %s → %s" % [id, _worn(slot)])


## 휘두를 것이 모두 부서졌으면 그 자리에서 창이나 돌도끼를 만든다.
func _rearm() -> void:
	if MELEE.slice(0, 8).any(func(id: String) -> bool: return has(id) > 0) or _threat(10.0) != null or int(_tried.get("rearm", 0)) > Engine.get_physics_frames():
		return
	_tried["rearm"] = Engine.get_physics_frames() + 3600
	_busy = true
	await gather("wood", 5)
	if p.tech.unlocked.has("weapon_craft") and has("scrap_metal") >= 3:
		if not p.stats.dead:
			await craft("spear")
	else:
		await gather("stone", 3)
		if has("wood") >= 4 and has("stone") >= 3 and not p.stats.dead:
			await craft("stone_axe")
	_busy = false


## 밤이 오면 집에서 자고 아침에 다시 나선다(가까울 때만). 집을 떠날 때 배고프면 먹을 것을 딴다.
func _care() -> void:
	await super()
	if eg().stage() in ["call", "power"] and p.stats.hunger > 10.0 and p.stats.thirst > 15.0 and not WorldTime.is_night():  # 부르기만 하면 되는데 먹을 것을 찾아 멀리 나가지 않는다
		return
	var bed := p.waking.home_bed_piece() if WorldTime.is_night() and not _resting else null
	if bed != null and flat(bed.global_position) < 40.0 and not p.stats.dead and _threat(14.0) == null:  # 밤에 침대에서 일어났으면 다시 나서지 않고 마저 잔다
		_resting = true
		await sleep_night()
		_resting = false
	if not _busy and not p.stats.dead and p.objectives.step > Objectives.index_of("axe") and p.seat.driving == null and not _in_facility():
		await _rearm()
	if _busy or p.stats.dead or p.seat.driving != null:
		return
	if p.stats.hunger < 40.0 and not FOODS.any(func(id: String) -> bool: return has(id) > 0) and _near_node("berries") != null:
		_busy = true
		await gather("berries", 8)
		for k in 3:
			await use_item("berries")
			await wait(20)
		count("씀 berries", 3)
		_busy = false
	if p.stats.infection > 45.0 and has("antibiotics") == 0 and not WorldTime.is_night() and WorldTime.hour < 17.0 and int(_tried.get("cure%d" % WorldTime.day, 0)) == 0 and not _in_facility():
		_tried["cure%d" % WorldTime.day] = 1
		say("감염 %.0f: 항생제를 찾으러" % p.stats.infection)
		_busy = true
		await loot_until(func() -> bool: return has("antibiotics") > 0, 7, "antibiotics")
		_busy = false
		if has("antibiotics") > 0:
			await use_item("antibiotics")
			count("씀 antibiotics", 1)
	if p.stats.health < 45.0 and not WorldTime.is_night():
		for k in 25:  # 크게 다쳤으면 나을 때까지 쉰다
			if p.stats.health > 65.0 or p.stats.dead or not p.stats.can_regen_health() or _threat(14.0) != null:
				break
			await wait(120)
	if WorldTime.is_night() and WorldTime.hour > 12.0 and (base == Vector3.INF or flat(base) >= 450.0) and not p.senses.is_underground() and not _in_facility() and int(_tried.get("camp%d" % WorldTime.day, 0)) == 0:
		_tried["camp%d" % WorldTime.day] = 1
		_busy = true
		await _camp()
		_busy = false
	if (WorldTime.is_night() or WorldTime.hour > 19.3) and not machines("bed").is_empty() and base != Vector3.INF and flat(base) < 450.0 and not p.senses.is_underground() and not _in_facility():
		_busy = true
		if await go_far(base, 3.0):
			for k in 20:
				if WorldTime.is_night():
					break
				await wait(300)
			await sleep_night()
		_busy = false


## 집에 내 침대가 없다(부서졌거나 멀리 전진 기지에만 있음).
func _no_bed() -> bool:
	var q := p.waking.home_bed_piece()
	return q == null or q.global_position.distance_to(base) > 40.0


func _in_facility() -> bool:
	return not cm.gen.atlas.facility_at(p.global_position.x, p.global_position.z, 30.0).is_empty()


func _drop_junk() -> void:
	if p.inventory.slots.filter(func(x: Variant) -> bool: return x != null).size() < p.inventory.slot_count - 3 or _threat(12.0) != null:
		return
	await super()


func panel_do(kind: String, item: String) -> bool:
	var ok := await super(kind, item)
	if kind == "insert_all" and ok:
		for id: String in GUNS + ["shotgun_shell", "rifle_ammo", "smg_ammo", "stone_pickaxe", "stone_axe", "hammer", "building_plan", "flashlight", "painkillers", "antibiotics", "copper_ore", "gear", "circuit", "copper_wire", "radio_parts"]:
			await super("take", id)
	return ok


## 물은 가까운 마을 펌프나 강에서, 바닥나기 전에 미리 마신다.
func drink() -> void:
	var here := Vector2(p.global_position.x, p.global_position.z)
	var town := {}
	for t: Dictionary in cm.gen.atlas.all_towns():
		var w: Dictionary = t.get("pump", {})
		if not w.is_empty() and (town.is_empty() or here.distance_to(w["pos"]) < here.distance_to(town["pos"])):
			town = w
	var s := _shore(p.global_position, 0.4, ["river"], 260.0)
	if town.is_empty() or not s.is_empty() and flat(s["stand"]) < here.distance_to(town["pos"]):
		await super()
		return
	var at: Vector2 = town["pos"]
	if not await go_far(Vector3(at.x, cm.gen.height(at.x, at.y), at.y), 1.7):
		return
	for n in get_tree().get_nodes_in_group(WaterPump.GROUP):
		if flat(n.global_position) < 4.0:
			for j in 4:
				if p.stats.thirst < 92.0:
					await interact_with(n, n.global_position + Vector3.UP * 1.0)
					await wait(25)
			count("펌프", 1)
			return
	say("!! 펌프를 못 씀, 안내 '%s'" % hud.get_prompt_text())


# ---------------------------------------------------------------- 싸움

func _sees(c: Creature) -> bool:
	return not AreaHit.is_covered(p.get_world_3d().direct_space_state, p.get_eye_position(), c.global_position + Vector3.UP * (1.3 if c is Scientist else 1.0))


func _threat(r: float) -> Creature:
	var best := super(r)
	if best is Zombie and best.type_id in SLOW and _gun(5.0) == "" and flat(best.global_position) > 3.0:
		return null  # 느리고 센 것은 총이 없으면 걸어서 지나친다
	if best == null and not pacifist and p.seat.driving == null and _gun(5.0) == "":
		for a in Animal.everyone:  # 으르렁대는 곰은 비켜 간다
			if a.is_active() and not a.is_dead() and a.state == Animal.State.WARN and flat(a.global_position) < minf(r, 20.0) + 8.0 and int(_forget.get(a.get_instance_id(), 0)) < Engine.get_physics_frames():
				return a
	if pacifist or p.seat.driving != null or best != null and flat(best.global_position) < 5.0:
		return best
	var bd := 45.0
	for s in Scientist.everyone:
		if s.is_dead() or s.is_ally() or not s.is_active():
			continue
		var d := s.global_position.distance_to(p.global_position)
		if d < bd and int(_forget.get(s.get_instance_id(), 0)) < Engine.get_physics_frames() and _sees(s):
			bd = d
			best = s
	return best


func _gun(d: float) -> String:
	for id: String in (["rifle", "smg", "pistol", "shotgun"] if d > 11.0 else ["shotgun", "smg", "pistol", "rifle"]):
		if has(id) > 0 and p.arms.get_mag(id) + has(str(ItemDB.get_gun(id)["ammo"])) > 0 and not (id == "shotgun" and d > 16.0):
			return id
	return ""


func _best_weapon(foe: Creature) -> String:
	var d := flat(foe.global_position)
	if foe is Scientist or foe is Animal or not foe.type_id in COMMON or _near_count(9.0) > 1 or p.stats.health < 50.0:
		var g := _gun(d)
		if g != "":
			return g
	for id: String in MELEE:
		if has(id) > 0:
			return id
	return ""


## 싸우지도 못하고 그 자리에서 맴돌게 하는 적은 잠시 잊고 갈 길을 간다.
func fight() -> void:
	var foe := _threat(12.0)
	var at := p.global_position
	var from := Engine.get_physics_frames()
	await _fight_on()
	if foe != null and is_instance_valid(foe) and not foe.is_dead() and (Engine.get_physics_frames() - from < 40 or p.global_position.distance_to(at) < 1.0 and foe == _threat(12.0)):
		_forget[foe.get_instance_id()] = Engine.get_physics_frames() + 400


func _fight_on() -> void:
	var foe := _threat(12.0)
	if foe is Zombie and (foe.type_id in SLOW and _gun(5.0) == "" or p.stats.health < 35.0 and not HEALS.any(func(id: String) -> bool: return has(id) > 0)):
		await _run_away()
		return
	if foe is Zombie and _best_weapon(foe) == "":  # 탄약도 휘두를 것도 없다
		await _run_away()
		return
	if foe is Animal and foe.state == Animal.State.WARN:
		_forget[foe.get_instance_id()] = Engine.get_physics_frames() + 240
		await _run_away(foe)
		return
	if not foe is Scientist:
		await super.fight()
		return
	count("과학자와 싸움", 1)
	var t := 0
	while t < 3000 and not p.stats.dead:
		foe = _threat(12.0)
		if foe == null:
			break
		var w := _best_weapon(foe)
		var d := flat(foe.global_position)
		if not ItemDB.is_gun(w) and d > 10.0:  # 쏠 것이 없으면 피해 간다
			_forget[foe.get_instance_id()] = Engine.get_physics_frames() + 600
			break
		if p.equipped_id != w and w != "":
			release_all()
			await equip(w)
		if ItemDB.is_gun(w):
			var idle := maxf(p.attack_cooldown_left, p.arms.reload_left)
			hold("move_left", idle > 0.2 and t % 240 < 120)
			hold("move_right", idle > 0.2 and t % 240 >= 120)
			if p.arms.get_mag(w) == 0 and not p.arms.is_reloading():
				await act("reload")
			elif idle <= 0.0:
				release_all()
				look(foe.global_position + Vector3.UP * 1.3 + Vector3(randfn(0, 1), randfn(0, 1), randfn(0, 1)) * d * deg_to_rad(AIM_DEG * 0.6))
				await click()
				count("총알", 1)
		else:
			look(foe.global_position + Vector3.UP * 1.2)
			hold("move_forward", d > float(p.arms.get_weapon_stats()["range"]) - 0.2)
			if d < float(p.arms.get_weapon_stats()["range"]):
				await click()
		await wait(4)
		t += 8
		if p.stats.health < 45.0:
			release_all()
			await _heal()
	release_all()
	await _pick_up()
	await _care_wounds()


## 좀비 대부분은 뛰는 사람보다 느리다: 둘레의 적에게서 먼 쪽으로 뛰어 벗어난다.
func _run_away(beast: Creature = null) -> void:
	count("달아남", 1)
	var was := moving
	moving = false
	for k in 50:
		var push := Vector3.ZERO
		if beast != null and flat(beast.global_position) < 30.0:
			push = (p.global_position - beast.global_position).rotated(Vector3.UP, 0.9) * 0.01
			push.y = 0.0
		for z: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
			var away := p.global_position - z.global_position
			away.y = 0.0
			if z.state in [Zombie.State.CHASE, Zombie.State.ATTACK] and away.length() < 14.0:
				push += away.normalized() / maxf(0.5, away.length())
		if push == Vector3.ZERO or p.stats.dead:
			break
		if not p.is_on_floor() or p.get_real_velocity().length() < 0.6 and k > 3:  # 막히면 옆으로
			push = push.rotated(Vector3.UP, 1.2 if k % 16 < 8 else -1.2)
		look(p.get_eye_position() + push.normalized() * 5.0)
		hold("move_forward", true)
		hold("sprint", true)
		await wait(10)
	release_all()
	moving = was
	await _care_wounds()


## 싸운 자리의 떨어진 탄약·약을 줍는다.
func _pick_up() -> void:
	for k in 4:
		if p.stats.dead or _threat(8.0) != null:
			return
		var best: Pickup = null
		for n in get_tree().get_first_node_in_group("dynamic_pickups_root").get_children():
			if n is Pickup and (n as Pickup).can_interact() and flat(n.global_position) < 14.0 and not skip.has(n.get_instance_id()):
				best = n
		if best == null:
			return
		skip[best.get_instance_id()] = true
		if await go(best.global_position, 1.4, 12.0):
			await interact_with(best, best.global_position)


# ---------------------------------------------------------------- 재료

## 거점을 찾은 뒤에는 모자란 부품을 뒤지러 다니기 전에 자판기부터 간다(하루 한 번).
func need(c: Dictionary) -> void:
	if p.objectives.step > Objectives.index_of("outpost") and not _trip:
		var want := {}
		for item: String in c:
			if PRICES.has(item) and has(item) < int(c[item]):
				want[item] = int(c[item])
		if not want.is_empty():
			await _shop(want)
	for item: String in c:
		if item in ["circuit", "copper_wire"] and has(item) < int(c[item]):
			await _find_part(item, int(c[item]))
		else:
			await super({item: c[item]})


## 회로·전선: 가까운 큰 시설부터(한 곳에 두 번까지), 그래도 모자라면 거점 자판기에서 산다.
func _find_part(item: String, n: int) -> void:
	if item == "copper_wire" and has("copper_ore") >= 4 and not machines("furnace").is_empty():
		await _smelt_copper()
	for k in 5:
		if has(item) >= n:
			return
		if p.stats.dead:
			await _care()
		var list: Array = cm.gen.atlas.facilities().filter(func(f: Dictionary) -> bool: return f["kind"] in PARTS_AT and int(_tried.get(f["id"], 0)) < 2)
		list.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return flat(Vector3(a["center"].x, 0, a["center"].y)) < flat(Vector3(b["center"].x, 0, b["center"].y)))
		if list.is_empty() or k > 2 or _gun(5.0) == "" or has("bandage") == 0:  # 쏠 것이나 붕대가 없으면 시설에 가지 않고 산다
			if not await _shop({item: n}):  # 오늘은 이미 다녀왔다: 고철을 모으고 집에서 다음 날을 기다린다
				await gather("scrap_metal", 90)
				await _stay_home()
			return
		var f: Dictionary = list[0]
		_tried[f["id"]] = int(_tried.get(f["id"], 0)) + 1
		say("== 시설로 %s: 총 %s, 붕대 %d, 입은 것 %s" % [f["name"], GUNS.filter(func(g: String) -> bool: return has(g) > 0).map(func(g: String) -> String: return "%s(%d발)" % [g, p.arms.get_mag(g) + has(str(ItemDB.get_gun(g)["ammo"]))]), has("bandage"), p.gear.to_dict()])
		var d0 := deaths
		await _ready_to_go()
		if await travel(f):
			await loot_at(f, item, n)
		report("시설 " + str(f["kind"]))
		say("== 시설 %s 끝: %s %d/%d, 쓰러짐 %d" % [f["name"], item, has(item), n, deaths - d0])


const PRICES := {"circuit": [30, 1, 2], "copper_wire": [18, 2, 4], "gear": [12, 1, 4], "radio_parts": [50, 1, 2], "metal_plate": [16, 5, 6], "cloth": [14, 10, 4]}  # 고철 값, 한 번에 받는 수, 하루에 파는 횟수


## 하루에 한 번, 고철을 모아 거점의 자원 자판기에서 모자란 것을 한꺼번에 산다. want = {물건: 있어야 할 수}. 오늘 다녀왔거나 늦었으면 false.
func _shop(want: Dictionary) -> bool:
	var day := "buy%d" % WorldTime.day
	if int(_tried.get(day, 0)) > 2 or p.stats.dead or WorldTime.is_night() or WorldTime.hour > 14.5:
		return false
	_tried[day] = int(_tried.get(day, 0)) + 1
	if not _no_bed():
		await gear_up()
	if _no_bed():
		want["cloth"] = maxi(int(want.get("cloth", 0)), 8)
	var cost := 0
	for item: String in want:
		var o: Array = PRICES[item]
		cost += int(o[0]) * mini(int(o[2]), ceili(maxi(0, int(want[item]) - has(item)) / float(o[1])))
	await gather("scrap_metal", mini(cost + 40, 160))
	if p.stats.dead or WorldTime.is_night() or WorldTime.hour > 15.5:  # 고철을 모으다 늦었으면 내일 간다
		return true
	if not await travel(facility("outpost")):
		return true
	_tried[day] = 9  # 가다가 쓰러졌으면 같은 날 다시 나선다
	await go((facility("outpost")["xform"] as Transform3D) * Vector3.ZERO, 12.0, 60.0)
	for item: String in want:
		var n := mini(int(PRICES[item][2]), ceili(maxi(0, int(want[item]) - has(item)) / float(PRICES[item][1])))
		if n > 0 and has("scrap_metal") >= int(PRICES[item][0]):
			await buy("resources", item, n)
	if p.stats.infection > 15.0 and has("antibiotics") == 0 and has("scrap_metal") >= 30:
		await buy("medicine", "antibiotics", 1)
		if p.stats.infection > 25.0 and has("antibiotics") > 0:
			await use_item("antibiotics")
	if has("cloth") < 6 and has("bandage") < 3 and has("scrap_metal") >= 14:
		await buy("resources", "cloth", 1)
	if has("scrap_metal") >= 12 and has("pistol") > 0:
		await buy("ammo", "pistol_ammo", 2)
	while has("bandage") < 5 and has("cloth") >= (8 if _no_bed() else 2) and not p.stats.dead:
		if not await craft("bandage"):
			break
	return true


func _stay_home() -> void:
	if p.stats.dead or not await go_far(base, 3.0):
		return
	for k in 160:
		if WorldTime.is_night() or p.stats.dead or machines("bed").is_empty():
			break
		if _threat(10.0) != null:
			await fight()
		await wait(150)
	await sleep_night()


var _resting := false


## 최종 단계에서도 앞쪽 목표처럼 짐을 풀고, 밤에는 자고, 장비를 갖춘 뒤 다음 일을 한다.
func before_step(st: String) -> void:
	if st in ["wait", "done"] or p.stats.dead:
		return
	await stash()
	await sleep_night()  # 자고 나면 장비도 갖춘다


## 안내 글대로: 큰 시설을 뒤지고, 모자라면 고철을 모아 거점 자판기에서 산다.
func collect_radio_parts() -> void:
	await _find_part("radio_parts", 3)


func _smelt_copper() -> void:
	await gather("wood", 20)
	if not await open_panel("furnace"):
		return
	await panel_do("recipe", "smelt_copper")
	await panel_do("insert", "wood")
	await panel_do("insert", "copper_ore")
	await close()
	for k in 14:
		await wait(300)
		if _threat(7.0) != null:
			await fight()
		if p.stats.dead or not await open_panel("furnace"):
			return
		await panel_do("take", "copper_wire")
		await close()


## 가까이 불러온 땅에 철광맥이 없으면 헤매지 말고, 광석을 캐러 가는 길로 광맥 곁에 간다.
func do_ore_drill() -> void:
	if _near_node("iron_ore") == null:
		if base != Vector3.INF and flat(base) > 200.0:
			await go_far(base, 10.0)
		await gather("iron_ore", has("iron_ore") + 3)
	await super()


## 차·낚시 목표가 지난 뒤에는 그 부품이 가방을 막지 않게 버린다. 탄이 없는 총도 하나만 남긴다.
func _keeps(id: String) -> bool:
	if p.objectives.step > Objectives.index_of("garage") - 2 and id in ["leather", "engine_parts", "car_battery", "car_tire", "fishing_rod", "raft", "charcoal"]:
		return false
	if id in ["shotgun", "rifle"] and has(str(ItemDB.get_gun(id)["ammo"])) == 0 and has("pistol") > 0 or id == "shotgun_shell" and has("shotgun") == 0:
		return false
	return super(id)


## 강화할 철판은 한 장씩이 아니라 한꺼번에 마련한다.
func do_metal_base() -> void:
	if p.tech.unlocked.has("metalwork"):
		await need({"metal_plate": 20})
	await super()


func do_steel_base() -> void:
	await need({"metal_plate": 40, "scrap_metal": 10})
	await super()


## 철판이 모자라면 가진 광석부터 녹인다.
func do_bench3() -> void:
	if has("metal_plate") < 20 and has("iron_ore") >= 8 and not machines("furnace").is_empty():
		await smelt(mini(20, has("metal_plate") + int(has("iron_ore") / float(CraftingDB.get_recipe("smelt_iron")["inputs"]["iron_ore"]))))
	await super()


func do_circuits() -> void:
	await _find_part("circuit", 4)


# ---------------------------------------------------------------- 앞쪽 목표 고침

func do_comfort() -> void:
	await finish_walls()
	await ceiling()
	if not await research("furnishing"):
		return
	var b := _room_basis()
	for t: String in ["rug", "chair", "planter", "lantern", "table", "shelf"]:
		if p.stats.dead or p.objectives.current().get("id", "") != "comfort":
			return
		if machines(t).is_empty() and int(_tried.get("no_" + t, 0)) < 3:
			_tried["no_" + t] = int(_tried.get("no_" + t, 0)) + 1
			await need(cost_of(t))
			for at: Vector3 in {"rug": [Vector3(0.1, 0, 0)], "table": [Vector3(0.1, 0, 0.95), Vector3(0.1, 0, -0.95)]}.get(t, [Vector3(0.95, 0, 0.95), Vector3(0.95, 0, -0.95), Vector3(-0.95, 0, 0.95), Vector3(-0.95, 0, -0.95), Vector3(0.1, 0, 0.95), Vector3(0.1, 0, -0.95)]):  # 문(+X)에서 가운데까지는 비워 둔다
				if await _set_in(t, b, at) != null:
					break
	if p.build.active:
		await act("toggle_build")


## 방 안의 자리 at(방 기준)에 놓는다. 몸이 자리를 막지 않게 맞은편에 선다.
func _set_in(t: String, b: Basis, at: Vector3) -> StructurePiece:
	var stands: Array = []
	for k: float in [-0.45, -0.75, -0.1]:
		stands.append(base + b * Vector3(at.x * k / maxf(0.5, absf(at.x)), 0, at.z * k / maxf(0.5, absf(at.z))))
	return await fit(t, base + b * at, stands, 0.55)


func _room_basis() -> Basis:
	for q: StructurePiece in bs.pieces.values():
		if q.type == "foundation" and q.global_position.distance_to(base) < 0.5:
			return q.global_basis
	return Basis.IDENTITY


func do_bed() -> void:
	for q: StructurePiece in machines("bed"):  # 집에 놓아 둔 침대가 있으면 그것을 내 자리로 삼는다
		if _no_bed() and q.global_position.distance_to(base) < 40.0 and not p.stats.dead:
			await go(q.global_position, 1.4, 60.0)
			say("집의 다른 침대: %s" % ("내 자리로 삼음" if await interact_with(q) and not _no_bed() else "!! 못 씀"))
			await wait(20)
	if p.objectives.step > Objectives.index_of("bed") and not _no_bed():
		return
	await need(cost_of("bed"))
	if p.stats.dead or not cost_of("bed").keys().all(func(i: String) -> bool: return has(i) >= int(cost_of("bed")[i])):
		return
	if flat(base) > 4.0 and not await go_far(base, 2.5):
		return
	for z: float in [0.0, 0.3, -0.3]:
		if await _set_in("bed", _room_basis(), Vector3(-0.85, 0, z)) != null:
			await act("toggle_build")
			return
	await place_near("bed")


## 상자는 집 밖 문에서 먼 쪽에 둔다(안에 두면 작은 집에서 걷지 못함).
func do_storage() -> void:
	await need(cost_of("storage"))
	await place_near("storage")


## 첫 집의 빠진 변을 채운다(지을 때 재료가 모자랐거나 싸우느라 놓친 것).
func finish_walls() -> void:
	if base == Vector3.INF:
		return
	var b := _room_basis()
	var gaps: Array = []
	for k in 4:
		var at := base + b * Vector3(0, 0, -1.5).rotated(Vector3.UP, k * PI * 0.5)
		if not bs.pieces.values().any(func(q: StructurePiece) -> bool: return StructureDB.piece_class(q.type) == "wall" and Vector2(q.global_position.x - at.x, q.global_position.z - at.z).length() < 0.7):
			gaps.append(k)
	if gaps.is_empty():
		return
	var open := machines("doorway").is_empty()
	say("집의 빈 변 %s" % [gaps])
	for k: int in gaps:
		await wall_side("doorway" if open and k == gaps[-1] else "wall", k)
		if open and k == gaps[-1]:
			await wall_side("door", k)


func do_stone_base() -> void:
	if not await research("fortify"):
		return
	await finish_walls()
	await ceiling()
	var n := bs.pieces.values().filter(func(q: StructurePiece) -> bool: return not q.is_machine() and q.type != "door" and StructureDB.higher_tiers(q.type, "wood").has("stone")).size()
	if n < 6:
		await annex()
	await upgrade("stone", 8)


## 가까운 볼거리로: 물과 벼랑을 돌아가는 길로 걷는다. 멀리 가기 전에 물부터 마신다.
func do_places() -> void:
	await _ready_to_go()
	var ps := PlaceSystem.find(get_tree())
	var here := Vector2(p.global_position.x, p.global_position.z)
	var best := {}
	for f: Dictionary in cm.gen.atlas.places():
		if skip.has(f["id"]) or ps.known.get(f["id"], 0) == PlaceSystem.FOUND or PlaceSystem.is_at_sea(f) or f["def"]["where"] == "islet":
			continue
		if best.is_empty() or here.distance_to(f["center"]) < here.distance_to(best["center"]):
			best = f
	var n := ps.found_count()
	say("볼거리로: %s %.0fm" % [best["kind"], here.distance_to(best["center"])])
	await go_far(Vector3(best["center"].x, cm.gen.height(best["center"].x, best["center"].y), best["center"].y), 8.0)
	if not p.stats.dead:
		skip[best["id"]] = true
	say("볼거리 %s: %s" % [best["kind"], "발견" if ps.found_count() > n else "못 찾음"])


## 먼 길 앞: 상처·목마름·배고픔을 먼저 돌본다.
func _ready_to_go() -> void:
	await _care()
	if p.stats.thirst < 80.0 and has("water_bottle") == 0 and not skip.has("drinking"):
		skip["drinking"] = true
		await drink()
		skip.erase("drinking")


## 먼 길은 아침에 나선다: 늦었으면 집에서 자고, 배를 채우고, 천막 재료를 챙긴다.
func go_far(to: Vector3, reach: float) -> bool:
	if _trip or p.seat.driving != null or flat(to) < 250.0 or pacifist:
		return await super(to, reach)
	_trip = true
	await _depart(14.5 if flat(to) < 600.0 else 11.0)
	await _supply()
	var ok := not p.stats.dead and await super(to, reach)
	_trip = false
	return ok


func _depart(late: float) -> void:
	if base != Vector3.INF and flat(base) < 200.0 and not _busy and (WorldTime.hour > late or WorldTime.is_night()) and not machines("bed").is_empty():
		_busy = true
		if await go(base, 3.0, 90.0):
			for k in 160:
				if WorldTime.is_night() or p.stats.dead:
					break
				if _threat(10.0) != null:
					await fight()
				await wait(150)
			await sleep_night()
		_busy = false
	for k in 5:
		if p.stats.hunger > 65.0 or p.stats.dead:
			break
		var food := ""
		for id: String in FOODS:
			if food == "" and has(id) > 0:
				food = id
		if food == "":
			if k > 0:
				break
			await gather("berries", 10)
			continue
		await use_item(food)
		await wait(10)
	await _ready_to_go()
	if p.tech.unlocked.has("camping") and has("cloth") >= 5:
		await gather("wood", 12)


## 광석은 곡괭이가 있어야 한다: 부서졌으면 다시 만든다.
func gather(item: String, n: int) -> void:
	if item.ends_with("_ore") and has("stone_pickaxe") == 0 and has(item) < n:
		await super.gather("wood", 5)
		await super.gather("stone", 8)
		await craft("stone_pickaxe")
	await super(item, n)


## --supply: 뒤쪽 목표의 흐름만 볼 때. 길을 나설 때마다 그 시점의 무기·방어구·약을 채운다(걸음마다 지급한 수를 적는다).
const SUPPLY := {"rifle": 1, "rifle_ammo": 40, "smg": 1, "pistol_ammo": 180, "spear": 1, "bandage": 6, "first_aid_kit": 5, "antibiotics": 2, "canned_food": 4, "water_bottle": 2}
const SUPPLY_WEAR := {"head": "combat_helmet", "body": "ballistic_vest", "hands": "metal_bracers", "legs": "metal_leg_guards", "feet": "combat_boots"}

func _supply() -> void:
	if not OS.get_cmdline_user_args().has("--supply"):
		return
	var given := {}
	for id: String in SUPPLY:
		var n: int = int(SUPPLY[id]) - has(id)
		if n > 0:
			p.inventory.add_item(id, n)
			given[id] = n
	for slot: String in SUPPLY_WEAR:
		if _worn(slot) != SUPPLY_WEAR[slot] and has(SUPPLY_WEAR[slot]) == 0:
			p.inventory.add_item(SUPPLY_WEAR[slot], 1)
			given[SUPPLY_WEAR[slot]] = 1
	await _wear_best()
	say("지급: %s" % [given])


## 집에서 먼 곳에서 밤을 맞으면 천막을 치고 잔다.
func _camp() -> void:
	if not p.tech.unlocked.has("camping") or has("wood") < 10 or has("cloth") < 5 or _threat(14.0) != null:
		return
	var before := machines("tent").size()
	if not await choose_piece("tent"):
		return
	for k in 16:
		look(p.global_position + Vector3(cos(TAU * k / 16.0), 0, sin(TAU * k / 16.0)) * 2.8)
		await wait(4)
		if p.build.last_eval.get("ok", false):
			await click()
			await wait(5)
			if machines("tent").size() > before:
				break
	if p.build.active:
		await act("toggle_build")
	if machines("tent").size() == before:
		return
	var tent: StructurePiece = machines("tent").back()
	for k in 5:
		if not WorldTime.is_night() or p.stats.dead or not is_instance_valid(tent):
			break
		if _threat(12.0) != null:
			await fight()
		await go(tent.global_position, 2.0, 20.0)
		await interact_with(tent)
		await wait(120)
	say("천막에서 잠: %s" % WorldTime.format_clock())


# ---------------------------------------------------------------- 곁가지 목표

## 처음이면 true. 두 번째부터는 본 목표를 대신 한다.
func _first(id: String) -> bool:
	if _side.has(id):
		var main: String = p.objectives.way_on
		say("곁가지 %s 지나감 → %s" % [id, main])
		if main != "" and has_method("do_" + main):
			await call("do_" + main)
		return false
	_side[id] = 1
	await _ready_to_go()
	return true


func do_fish() -> void:
	if await _first("fish"):
		await super()


func do_car() -> void:
	if await _first("car"):
		await super()


func do_sea() -> void:
	if await _first("sea"):
		await super()


func do_garage() -> void:
	if await _first("garage"):
		await try_garage()


func do_outpost() -> void:
	if not await _first("outpost") or not await research("camping"):
		return
	await need({"wood": 18, "cloth": 7})
	var goal := {}
	for f: Dictionary in cm.gen.atlas.places():
		var d := Vector2(base.x, base.z).distance_to(f["center"])
		if d > 300.0 and not PlaceSystem.is_at_sea(f) and (goal.is_empty() or d < Vector2(base.x, base.z).distance_to(goal["center"])):
			goal = f
	await go_far(Vector3(goal["center"].x, cm.gen.height(goal["center"].x, goal["center"].y), goal["center"].y), 25.0)
	var at := open_ground(5.0, p.global_position, 0.0, 60.0)
	await go(at, 2.0)
	await clear_ground(at, 5.0)
	for e: Array in [["tent", Vector3(-1.7, 0, -1.5)], ["outpost_flag", Vector3(2.0, 0, -1.5)]]:
		var spot: Vector3 = at + e[1]
		spot.y = cm.gen.height(spot.x, spot.z)
		await fit(e[0], spot, [at, at + Vector3(0, 0, 0.8), at + Vector3(1.0, 0, 0)], 1.2)
	if p.build.active:
		await act("toggle_build")


func do_outer_gate() -> void:
	if not await _first("outer_gate") or not await research("fortify"):
		return
	await need({"wood": 170, "scrap_metal": 4})
	var at := open_ground(5.0, base, 16.0, 40.0)
	await go(at, 2.0)
	await clear_ground(at, 6.0)
	var g := await fit("outer_gate", at, [at + Vector3(0, 0, 6.0), at + Vector3(0, 0, -6.0), at + Vector3(6.0, 0, 0)], 2.5)
	if g != null:
		for s: float in [1.0, -1.0]:
			var w := g.global_transform * Vector3(6.0 * s, 0, 0)
			say("담 %s: %s" % [s, await fit("outer_wall", w, [g.global_transform * Vector3(4.5 * s, 0, 4.5), g.global_transform * Vector3(4.5 * s, 0, -4.5)], 1.5)])
	if p.build.active:
		await act("toggle_build")


func do_cave() -> void:
	if not await _first("cave"):
		return
	if has("flashlight") == 0 and await research("weapon_craft"):
		await need({"scrap_metal": 6, "cloth": 1, "metal_plate": 1})
		await craft("flashlight")
	if has("stone_pickaxe") == 0:
		await need({"wood": 5, "stone": 5})
		await craft("stone_pickaxe")
	var list: Array = cm.gen.atlas.caves().duplicate()
	list.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return flat(Vector3(a["center"].x, 0, a["center"].y)) < flat(Vector3(b["center"].x, 0, b["center"].y)))
	for f: Dictionary in list.slice(0, 3):
		var xf: Transform3D = f["xform"]
		say("동굴로: %s %.0fm" % [f["kind"], flat(xf.origin)])
		if not await go_far(xf * Vector3(0, 0.1, 8.0), 2.5):
			if p.stats.dead:
				return
			continue
		if not p.flashlight.on:
			await act("toggle_light")
		for k in 14:
			var ores := get_tree().get_nodes_in_group("resource_nodes").filter(func(n: Node) -> bool: return n is ResourceNode and n.item_id == "copper_ore" and n.can_interact() and not skip.has(n.node_id) and flat(n.global_position) < 130.0 and n.global_position.y < float(f["pad_h"]) - 1.5)
			if ores.is_empty() or p.stats.dead or p.objectives.current().get("id", "") != "cave":
				break
			ores.sort_custom(func(a: Node3D, b: Node3D) -> bool: return a.global_position.distance_to(p.global_position) < b.global_position.distance_to(p.global_position))
			var r: ResourceNode = ores[0]
			skip[r.node_id] = true
			if not await go_level(r.global_position, 1.9, 60.0):
				continue
			for j in 40:
				if p.stats.dead or not is_instance_valid(r) or not r.can_interact():
					break
				if _threat(8.0) != null:
					await fight()
					await go_level(r.global_position, 1.9, 20.0)
				await equip("stone_pickaxe")
				if not await interact_with(r, r.to_global(r.weak_pos) if r.weak_active else r.global_position + Vector3.UP * 0.9):
					await interact_with(r)
				await wait(int(float(p.arms.get_weapon_stats()["cooldown"]) * 60.0) + 2)
		say("동굴 %s: 구리 광석 %d, 체력 %d" % [f["kind"], has("copper_ore"), p.stats.health])
		if not p.stats.dead:
			await go_level(xf * Vector3(0, 0.1, 8.0), 2.0, 90.0)
			if p.flashlight.on:
				await act("toggle_light")
		if p.stats.dead or p.objectives.current().get("id", "") != "cave":
			return
