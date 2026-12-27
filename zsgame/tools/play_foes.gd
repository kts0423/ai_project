## 이어서 하는 플레이 점검에 적을 켠 것: 체력을 고정하지 않고 좀비·짐승·주둔 적이 있는 채로 낚시·차·배·생존자 부르기를 한다(실제 입력만).
## 봇의 솜씨: 보고 0.35초 뒤에 반응하고, 총은 조준이 AIM_DEG만큼 흔들린다. 기운이 모자라면 물러나고, 위험하면 약을 쓴다.
## --kit=light|mid 그때쯤 갖출 만한 장비를 쥐여 준다(낚시·차·배 부품은 주지 않는다). --try=boat 모터보트를 처음부터 고쳐 타기, --try=ride 고쳐 둔 차 몰기.
extends "res://tools/play_late.gd"

const REACT := 21  # 0.35초
const AIM_DEG := 1.2
const KITS := {
	"light": "spear:1,bandage:4,water_bottle:4,canned_food:4,padded_jacket:1",
	"mid": "pistol:1,pistol_ammo:48,spear:1,bandage:6,first_aid_kit:1,water_bottle:4,canned_food:4,padded_jacket:1,padded_pants:1,hard_hat:1",
}
const FOODS := ["cooked_meat", "cooked_small_fish", "cooked_fish", "canned_food", "energy_bar", "baked_potato", "berries"]
const COMMON := ["walker", "worker", "runner", "researcher", "soldier"]

var tally := {}  # 지금 목표에서: 다침(누구)·쓰러짐·싸움·쓴 것
var _forget := {}  # 못 닿는 적을 잠깐 잊는다
var moving := false
var trail: Array[Vector3] = []
var walked := 0.0
var drink_below := 45.0
var _fall_at := Vector3.INF


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--kit="):
			give = KITS[a.substr(6)] if give.is_empty() else give
			skip["wear_kit"] = true
	EventBus.player_damaged.connect(func(n: float) -> void:
		var who := _attackers().get_slice(" ", 0)
		count("다침 " + (who if who != "" else ("출혈" if p.stats.bleeding else "기타")), n)
		if who == "" and p.stats.thirst > 0.0 and p.stats.hunger > 0.0:
			say("까닭 모를 다침 %.0f @%s 지나온 자리 %s" % [n, p.global_position.snappedf(0.1), trail]))
	EventBus.player_died.connect(func() -> void: count("쓰러짐", 1))
	EventBus.zombie_killed.connect(func(t: String, at: Vector3) -> void:
		if p != null and is_instance_valid(p) and at.distance_to(p.global_position) < 20.0:
			count("처치 " + t, 1))
	super()


## 보관함에 모두 넣은 뒤에도 싸움·끼니에 쓰는 것은 들고 다닌다.
func panel_do(kind: String, item: String) -> bool:
	var ok := await super(kind, item)
	if kind == "insert_all" and ok:
		for id: String in ["spear", "pistol", "pistol_ammo", "bandage", "first_aid_kit", "water_bottle", "fishing_rod"] + FOODS:
			await super("take", id)
	return ok


func keep_save(id: String) -> void:
	report(id)
	await super(id)


func _process(delta: float) -> void:
	super(delta)
	if p != null and is_instance_valid(p) and Engine.get_process_frames() % 8 == 0:
		trail.append(p.global_position.snappedf(0.1))
		if trail.size() > 7:
			trail.remove_at(0)


func count(what: String, n: float) -> void:
	tally[what] = snappedf(float(tally.get(what, 0.0)) + n, 0.1)


func report(what: String) -> void:
	say("== 집계 %s: 걸은 거리 %.0fm %s" % [what, walked, tally])
	tally = {}
	walked = 0.0


func before_goals() -> void:
	if skip.has("wear_kit"):
		for id: String in ["padded_jacket", "padded_pants", "hard_hat"]:
			if p.inventory.count_item(id) > 0:
				await use_item(id)
				await wait(10)
		say("입은 것: %s" % p.gear.to_dict())
	await super()


## 먼 길을 갈 때는 사람처럼 느린 적은 싸우지 않고 지나친다(앞을 막은 것만 상대).
func go(to: Vector3, reach := 1.8, limit := 240.0) -> bool:
	if limit == 240.0 and flat(to) > 90.0:
		return await go_far(to, reach)
	var was := moving
	moving = flat(to) > 14.0
	var from := p.global_position
	var ok := await super(to, reach, limit)
	walked += p.global_position.distance_to(from) if not p.stats.dead else 0.0
	moving = was
	return ok


func _passable(c: Creature, d: float) -> bool:
	if not moving or not c is Zombie or (c as Zombie).chase_speed() > 2.6 or d < 1.8:
		return false
	var to := c.global_position - p.global_position
	return d > 4.5 or Vector2(to.x, to.z).normalized().dot(Vector2(p.get_aim_direction().x, p.get_aim_direction().z).normalized()) < 0.75


## 눈앞의 적. 벽 너머와 닿지 못한 적은 뺀다.
func _threat(r: float) -> Creature:
	var best: Creature = null
	for z: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
		var d := z.global_position.distance_to(p.global_position)
		if d < r and (z.state in [Zombie.State.CHASE, Zombie.State.ATTACK] or d < 4.0) and not _passable(z, d) and _open(z, d):
			r = d
			best = z
	for a in Animal.everyone:
		var d := a.global_position.distance_to(p.global_position)
		if d < r and a.is_active() and not a.is_dead() and a.state == Animal.State.HUNT and _open(a, d):
			r = d
			best = a
	return best


func _open(c: Creature, d: float) -> bool:
	if d > 2.6 and int(_forget.get(c.get_instance_id(), 0)) > Engine.get_physics_frames():
		return false
	return d < 2.0 or not _hidden(c, 1.0) or c is Zombie and not _hidden(c, 1.6)  # 창 너머로 머리만 보이기도 한다


func _hidden(c: Creature, up: float) -> bool:
	return AreaHit.is_covered(p.get_world_3d().direct_space_state, p.get_eye_position(), c.global_position + Vector3.UP * up)


func _ignore_near(r: float, frames: int) -> void:
	for n in get_tree().get_nodes_in_group(Creature.GROUP):
		var c := n as Creature
		if c != null and c.global_position.distance_to(p.global_position) < r:
			_forget[c.get_instance_id()] = Engine.get_physics_frames() + frames


func _near_count(r: float) -> int:
	var n := 0
	for z: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
		n += 1 if z.state in [Zombie.State.CHASE, Zombie.State.ATTACK] and z.global_position.distance_to(p.global_position) < r else 0
	return n


func _best_weapon(foe: Creature) -> String:
	var ammo := p.inventory.count_item("pistol") > 0 and p.arms.get_mag("pistol") + p.inventory.count_item("pistol_ammo") > 0
	if ammo and (foe is Animal or not foe.type_id in COMMON or _near_count(9.0) > 1 or p.stats.health < 50.0):
		return "pistol"
	for id: String in ["fire_axe", "spear", "pipe", "wood_club", "stone_axe", "knife"]:
		if p.inventory.count_item(id) > 0:
			return id
	return ""


func fight() -> void:
	var foe := _threat(12.0)
	if foe == null or p.seat.driving != null:
		return
	if p.water.swimming:  # 헤엄칠 때는 싸우지 못하니 갈 길을 간다
		_ignore_near(16.0, 300)
		return
	fights += 1
	count("싸움", 1)
	var was := moving
	moving = false
	await wait(REACT)
	var frames := 0
	var hp0 := foe.health
	var hit_at := 0
	while frames < 2700 and not p.stats.dead:
		foe = _threat(14.0)
		if foe == null:
			break
		var w := _best_weapon(foe)
		if p.equipped_id != w and w != "":
			release_all()
			await equip(w)
		var d := flat(foe.global_position)
		var gun := ItemDB.is_gun(w)
		var aim := foe.global_position + Vector3.UP * (0.55 if not foe is Zombie else 1.6 if _hidden(foe, 1.0) else 1.1)
		if gun:
			aim += Vector3(randfn(0, 1), randfn(0, 1), randfn(0, 1)) * d * deg_to_rad(AIM_DEG)
		look(aim)
		var stat := p.arms.get_weapon_stats()
		var tired := not gun and p.stats.stamina < float(stat["stamina"]) + 2.0
		var reach := float(stat["range"])
		hold("move_forward", not gun and not tired and d > reach - 0.1 and d < 7.0)
		# 창처럼 긴 무기는 찌르고 다음 찌르기까지 한 걸음 물러난다
		var bite := float(foe.cfg.get("attack_range", 1.6)) + 0.9 if foe is Zombie else 1.6
		hold("move_back", tired or d < 1.1 or gun and d < 4.0 or not gun and p.attack_cooldown_left > 0.15 and d < bite)
		if gun:
			if p.arms.get_mag(w) == 0 and not p.arms.is_reloading():
				await act("reload")
			elif p.attack_cooldown_left <= 0.0 and not p.arms.is_reloading() and d < 16.0:
				await click()
				count("총알", 1)
		elif d < reach + 0.15 and not tired and p.attack_cooldown_left <= 0.0:
			await click()
		await wait(4)
		frames += 8
		if foe.health < hp0 or foe.health > hp0:
			hp0 = foe.health
			hit_at = frames
		if frames - hit_at > 700:  # 닿지 못하는 적
			_ignore_near(16.0, 900)
			say("못 닿는 적: %s %.1fm 상태 %d 자리 %s 속도 %s %s" % [foe.type_id, d, foe.state, foe.global_position.snappedf(0.1), foe.velocity.snappedf(0.1), "길 끝 %s 다음 %s 부수기 %s" % [foe.nav.finished, foe.nav.next_position(foe.global_position, 0.0).snappedf(0.1), foe.bash_target] if foe is Zombie else ""])
			hit_at = frames
		if p.stats.health < 40.0 or p.stats.bleeding and d > 5.0:
			release_all()
			await _heal()
	release_all()
	await _care_wounds()
	moving = was


func _care_wounds() -> void:
	for k in 3:
		if p.stats.dead or not (p.stats.bleeding or p.stats.health < 65.0) or _threat(7.0) != null:
			return
		var had := p.stats.health
		await _heal()
		await wait(30)
		if p.stats.health <= had:
			return


func _heal() -> void:
	var ids := ["first_aid_kit", "bandage", "painkillers"] if p.stats.health < 45.0 else ["bandage", "painkillers", "first_aid_kit"]
	for id: String in ids:
		if p.inventory.count_item(id) > 0:
			await use_item(id)
			count("씀 " + id, 1)
			return
	if p.inventory.count_item("cloth") >= 2 and _threat(9.0) == null:
		if await craft("bandage"):
			await use_item("bandage")
			count("씀 bandage", 1)


func _care() -> void:
	if hud.inventory_open or hud.crafting_open or hud.machine_open:
		await act("release_mouse")
	if p.stats.dead:
		await shot("dead")
		say("쓰러진 화면 글: %s" % [_all_labels()])
		await wait(240)
		await act("respawn")
		await wait(120)
		say("다시 일어남, 가진 것 %d칸" % p.inventory.slots.filter(func(x: Variant) -> bool: return x != null).size())
		return
	if p.seat.driving != null:
		return
	await _care_wounds()
	await _drop_junk()
	if p.stats.infection > 15.0 and p.inventory.count_item("antibiotics") > 0:
		await use_item("antibiotics")
		count("씀 antibiotics", 1)
	if p.stats.hunger < 45.0:
		for id: String in FOODS:
			if p.inventory.count_item(id) > 0:
				await use_item(id)
				count("씀 " + id, 1)
				break
	if p.stats.thirst < drink_below:
		if p.inventory.count_item("water_bottle") > 0:
			await use_item("water_bottle")
			count("씀 water_bottle", 1)
		elif not skip.has("drinking"):
			skip["drinking"] = true
			await drink()
			skip.erase("drinking")


const KEEP := ["iron_ore", "stone", "leather", "circuit", "copper_wire", "radio_parts", "ammo", "charcoal", "engine_parts", "car_battery", "car_tire", "fuel", "gear", "stone_axe", "stone_pickaxe", "hammer", "building_plan", "fishing_rod", "raft", "spear", "pistol", "pistol_ammo", "rifle", "rifle_ammo", "smg", "shotgun", "shotgun_shell", "antibiotics", "bandage", "first_aid_kit", "painkillers", "water_bottle", "canned_food", "cloth", "scrap_metal", "wood", "metal_plate"]

## 버리지 않는 물건인가.
func _keeps(id: String) -> bool:
	return id in KEEP


## 가방이 거의 차면 쓸 데 없는 것부터 버린다(인벤토리 창에서 골라 [Q]).
func _drop_junk() -> void:
	if p.inventory.slots.filter(func(x: Variant) -> bool: return x != null).size() < p.inventory.slot_count - 4 or _threat(12.0) != null:
		return
	var hungry := p.stats.hunger < 75.0
	var junk := func(i: int) -> bool:
		var x: Variant = p.inventory.get_slot(i)
		if x == null or hungry and x["id"] in FOODS:
			return false
		if x["id"] in ["stone", "wood"]:  # 너무 많이 든 돌과 나무
			return range(i).reduce(func(n: int, j: int) -> int: return n + (p.inventory.get_slot(j)["count"] if p.inventory.get_slot(j) != null and p.inventory.get_slot(j)["id"] == x["id"] else 0), 0) >= 200
		return not _keeps(x["id"])
	if not range(p.inventory.slot_count).any(junk):
		return
	await act("toggle_inventory")
	var out: PackedStringArray = []
	for i in range(p.inventory.slot_count - 1, -1, -1):
		var s: Variant = p.inventory.get_slot(i)
		if out.size() >= 8 or not junk.call(i):
			continue
		for row in hud.bag.inv_list.item_count:
			if row == i:
				hud.bag.inv_list.ensure_current_is_visible()
				var r: Rect2 = hud.bag.inv_list.get_item_rect(row)
				await click_at(hud.bag.inv_list.global_position + r.get_center() - Vector2(0, hud.bag.inv_list.get_v_scroll_bar().value))
				await wait(2)
				if hud.bag.inv_list.get_selected_items() != PackedInt32Array([i]):  # 가려진 칸을 눌렀으면 다른 것을 버리지 않는다
					break
				await act("drop_item")
				out.append(s["id"])
				break
	await act("toggle_inventory")
	say("버림: %s, 남은 칸 %d" % [out, p.inventory.slots.filter(func(x: Variant) -> bool: return x == null).size()])


func _all_labels() -> PackedStringArray:
	var list: Array = []
	_labels(get_tree().root, list)
	return PackedStringArray(list.map(func(a: Array) -> String: return a[0]))


## 과학자의 총에 맞았는지도 적는다.
func _attackers() -> String:
	var out := super()
	for s in Scientist.everyone:
		if s.state == Scientist.State.COMBAT and s.global_position.distance_to(p.global_position) < 90.0:
			out = "과학자 %s %.0fm, %s" % [s.type_id, s.global_position.distance_to(p.global_position), out]
	return out


## 벽 너머에 선 채 닿은 줄 알았으면 문으로 돌아 들어가 다시 본다.
func interact_with(n: Node3D, at := Vector3.INF) -> bool:
	if await super(n, at):
		return true
	if n is LootContainer and is_instance_valid(n) and not p.stats.dead:
		var c := n as LootContainer
		for front: Vector3 in [c.global_position + c.global_basis.z * (c.size.z * 0.5 + 0.7), c.global_position]:
			if await go(front, 0.8, 40.0) or flat(c.global_position) < 2.2:
				if await super(n, at):
					return true
	return false


## 혼자 부품을 찾는 사람은 무장한 큰 시설로 들어가지 않는다.
func loot_until(done: Callable, tries_left := 10, want := "") -> void:
	for n in get_tree().get_nodes_in_group("loot_containers"):
		var c := n as LootContainer
		if not skip.has(c.node_id) and _armed_place(c.global_position):
			skip[c.node_id] = true
	for k in tries_left:
		if done.call() or p.stats.dead:
			return
		await super(done, 1, want)
		for n in get_tree().get_nodes_in_group("loot_containers"):
			var c := n as LootContainer
			if not skip.has(c.node_id) and _armed_place(c.global_position):
				skip[c.node_id] = true


func _armed_place(at: Vector3) -> bool:
	var f := cm.gen.atlas.facility_at(at.x, at.z, 12.0)
	return not f.is_empty() or cm.gen.water_depth(at.x, at.z) > 0.3  # 물 위의 화물도 걸어서는 가지 않는다


## 늑대 무리와 싸워 얼마나 다치는지: 낮, 창만 / 권총까지, 두세네 마리씩 되풀이한다. 매번 체력을 채우고 시작한다.
func try_wolves() -> void:
	await sleep_night()
	var sys := AnimalSystem.find(get_tree())
	(cm.get_parent().get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	cm.get_parent().get_node("ZombieSpawner").despawn_all()
	sys.enabled = false
	var spot := base + Vector3(0, 0, 45.0)
	for gun: bool in [false, true]:
		if not gun:
			p.inventory.remove_item("pistol", 1)
		else:
			p.inventory.add_item("pistol", 1)
		for size: int in [2, 3, 4]:
			var lost: Array = []
			var fell := 0
			var took: Array = []
			for turn in 5:
				WorldTime.set_hour(10.0)
				for a: Animal in Animal.everyone.duplicate():
					a.deactivate()
				if p.stats.dead:
					await wait(300)
					await act("respawn")
					await wait(60)
				await go(spot, 3.0, 60.0)
				p.stats.reset()
				if gun:
					p.inventory.add_item("pistol_ammo", 24)
				if p.inventory.count_item("spear") == 0:
					p.inventory.add_item("spear", 1)
				p.inventory.remove_item("bandage", p.inventory.count_item("bandage"))
				p.inventory.remove_item("first_aid_kit", p.inventory.count_item("first_aid_kit"))
				for i in size:
					sys.spawn("wolf", sys.ground_at(p.global_position + Vector3(-3 + i * 2, 0, 22)), 900 + turn).mind.hunt(p)
				var worst := 0.0
				var n := 0
				while n < 3600 and not p.stats.dead and Animal.everyone.any(func(a: Animal) -> bool: return a.type_id == "wolf" and a.is_active() and not a.is_dead() and a.state == Animal.State.HUNT):
					await wait(5)
					n += 5
					var f0 := Engine.get_physics_frames()
					if _threat(12.0) != null:
						await fight()
					n += Engine.get_physics_frames() - f0
					worst = maxf(worst, 100.0 - p.stats.health)
				lost.append(roundi(worst))
				took.append(n / 60)
				fell += 1 if p.stats.dead else 0
			say("늑대 %d마리 %s: 잃은 체력 %s, 걸린 초 %s, 쓰러짐 %d/5" % [size, "권총+창" if gun else "창", lost, took, fell])


## 집 앞에서 할 일을 하는 셈: 10분 동안 서 있으며 몇 번 싸우는지 잰다.
func try_idle() -> void:
	await sleep_night()
	await go(base + Vector3(0, 0, 6.0), 1.5)
	report("시작")
	var seen := 0.0
	for i in 2400:
		await wait(15)
		seen += _near_count(30.0)
		if _threat(8.0) != null:
			await fight()
		if i % 80 == 0:
			await _care()
		if p.stats.dead:
			break
	say("서 있는 10분: 30m 안 쫓아오는 좀비 평균 %.1f" % (seen / 2400.0))
	report("서 있기")


## 물이 없으면 가까운 강에서 [E]로 마신다.
func drink() -> void:
	var s := _shore(p.global_position, 0.4, ["river"], 260.0 if p.stats.thirst > 28.0 else 900.0)
	if s.is_empty():
		return
	if not await go_far(s["stand"], 1.0):
		return
	for k in 5:
		look(s["water"])
		await wait(6)
		if hud.get_prompt_text().contains(L.t("[E] 강물 마시기")):
			for j in 5:
				await act("interact")
				await wait(20)
			count("강물", 1)
			return
		hold("move_forward", true)
		await wait(25)
		release_all()
	say("!! 강물을 못 마심, 안내 '%s'" % hud.get_prompt_text())


## 고쳐 둔 차를 찾아 걸어가 몰아 본다.
func try_ride() -> void:
	for v in VehicleSystem.find(get_tree()).all():
		if not v is Boat and v.is_complete():
			await go_far(v.global_position, 4.0)
			await drive(v)
			report("차 몰기")
			return
	say("!! 고친 차가 없음")


## 모터보트를 처음부터: 포구를 찾아가 모자란 부품을 보고, 둘레와 마을에서 모아 고치고, 물에 띄워 앞바다 볼거리까지 몰고 간다.
func try_boat() -> void:
	await sleep_night()
	var t := now()
	for v in VehicleSystem.find(get_tree()).all():  # 고친 뒤 저장에서 이어 하면 바로 띄운다
		if v is Boat and v.kind == "boat_motor" and v.is_complete():
			await sail(v, ["smuggler", "castaway"])
			report("바다로")
			return
	var port := _nearest_place(["harbor"])
	if port.is_empty():
		say("!! 포구가 없음")
		return
	var at := Vector3(port["center"].x, 0, port["center"].y)
	say("포구까지 %.0fm" % flat(at))
	var w: LootContainer = null
	for k in 5:
		await _care()
		await go_far((port["xform"] as Transform3D) * Vector3(4.0, 0, -13.0), 4.0)
		w = _boat_wreck()
		if w != null and not p.stats.dead and await _open_wreck(w):
			break
		say("포구 %d번째: 배 %s, 쓰러짐 %s" % [k + 1, w, p.stats.dead])
	report("포구까지")
	if w == null or not w.is_fixable():
		say("!! 모터보트에 못 닿음")
		await shot("no_boat")
		return
	look(w.global_position + Vector3.UP * 0.6)
	await wait(6)
	say("배 안내: '%s'" % hud.get_prompt_text())
	await shot("boat_wreck")
	await interact_with(w, w.global_transform * Vector3(0, w.size.y * 0.5, 0))
	var lack: Dictionary = VehicleDB.get_def(w.kind)["parts"].duplicate()
	for item: String in lack:
		lack[item] = int(lack[item]) - int(VehicleDB.found_parts(w.kind, w.loot_seed)[item])
	lack["fuel"] = 4
	say("모자란 것: %s" % lack)
	var home := w.global_position
	var before := boxes
	for item: String in lack:
		for k in 6:
			if p.inventory.count_item(item) >= int(lack[item]):
				break
			await _care()
			await loot_until(func() -> bool: return p.inventory.count_item(item) >= int(lack[item]), 12, item)
		say("%s %d/%d (상자 %d개째, 게임 %.1f시간, 포구에서 %.0fm)" % [item, p.inventory.count_item(item), lack[item], boxes - before, now() - t, flat(home)])
	report("부품 모으기")
	for k in 4:
		await _care()
		if await go_far(home, 4.0):
			break
	for x in get_tree().get_nodes_in_group("vehicles"):
		if x is LootContainer and (x as LootContainer).kind == "boat_motor" and flat((x as LootContainer).global_position) < 12.0:
			w = x
	await interact_with(w, w.global_transform * Vector3(0, w.size.y * 0.5, 0))
	await wait(20)
	var boats := VehicleSystem.find(get_tree()).all().filter(func(v: Vehicle) -> bool: return v.kind == "boat_motor")
	if boats.is_empty():
		say("!! 배가 되지 않음, 안내 '%s'" % hud.get_prompt_text())
		await shot("boat_not_fixed")
		return
	var boat: Boat = boats.back()
	say("고친 배: 부품 %s 연료 %.1f 선체 %d%% 좌초 %s" % [boat.parts, boat.fuel, boat.hp_percent(), boat.is_stranded()])
	await shot("boat_fixed")
	await keep_save("boat")
	await sail(boat, ["smuggler", "castaway"])
	report("바다로")


func now() -> float:
	return WorldTime.hour + WorldTime.day * 24.0


func _nearest_place(kinds: Array) -> Dictionary:
	var best := {}
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] in kinds and (best.is_empty() or flat(Vector3(f["center"].x, 0, f["center"].y)) < flat(Vector3(best["center"].x, 0, best["center"].y))):
			best = f
	return best


func _boat_wreck() -> LootContainer:
	var best: LootContainer = null
	for n in get_tree().get_nodes_in_group("vehicles"):
		var c := n as LootContainer
		if c != null and not c.gone and c.kind == "boat_motor" and (best == null or flat(c.global_position) < flat(best.global_position)):
			best = c
	return best


## 배를 바라보고 안내대로 한다: 연료를 넣고, 뭍이면 띄우고, 탄다. 그다음 섬까지 몬다.
func sail(boat: Boat, kinds: Array) -> void:
	for k in 14:
		if p.seat.driving != null or p.stats.dead:
			break
		if _threat(9.0) != null:
			await fight()
		var side_z := -2.3 if boat.fuel < 1.0 or not boat.is_complete() else -0.4
		var spot := boat.global_transform * Vector3(1.6 if k % 2 == 0 else -1.6, 0, side_z)
		var stand := boat._footing(p.get_rid()) if not boat.is_stranded() and side_z > -1.0 else Vector3.INF
		if stand != Vector3.INF:  # 띄운 뒤에는 발이 닿는 자리(선착장 위나 얕은 물)로 걸어간다
			var port := _nearest_place(["harbor"])
			var top := (port["xform"] as Transform3D) * Vector3(3.2, 0, -4.5)
			if stand.y > cm.gen.water_level(stand.x, stand.z) + 0.5 and p.global_position.y < stand.y - 0.6:
				await go(top, 1.0, 30.0)
			spot = stand
		await go(spot, 0.9, 30.0)
		look(boat.global_transform * Vector3(0, 0.5, side_z))
		await wait(8)
		say("배 안내 %d: '%s' (연료 %.1f)" % [k, hud.get_prompt_text(), boat.fuel])
		if p.get_focused() == boat:
			await act("interact")
			await wait(50)
	if p.seat.driving == null:
		say("!! 배에 못 탐")
		await shot("boat_no_board")
		return
	await shot("boating")
	var isle := _nearest_place(kinds)
	var goal := Vector3(isle["center"].x, 0, isle["center"].y)
	say("%s로 %.0fm" % [isle["name"], flat(goal)])
	var way := _sea_route(Vector2(boat.global_position.x, boat.global_position.z), isle["center"])
	var i := 1
	var sec := 0.0
	var slow := 0.0
	while sec < 420.0 and p.seat.driving != null and i < way.size():
		var to := Vector3(way[i].x, 0, way[i].y)
		if flat(to) < 14.0:
			i += 1
			continue
		var f := boat.global_transform.basis.z
		var err := wrapf(atan2(to.x - boat.global_position.x, to.z - boat.global_position.z) - atan2(f.x, f.z), -PI, PI)
		hold("move_left", err > 0.12)
		hold("move_right", err < -0.12)
		hold("move_forward", slow < 3.0 and (absf(err) < 0.8 or absf(boat.drive.v) < 2.0))
		hold("move_back", slow >= 3.0)
		await wait(6)
		sec += 0.1
		slow = slow + 0.1 if absf(boat.drive.v) < 0.5 else (0.0 if slow < 3.0 else slow + 0.1)
		if slow > 5.0:
			slow = 0.0
		if fmod(sec, 20.0) < 0.1:
			say("바다 %.0f초: 속도 %.1f 연료 %.1f 섬까지 %.0fm, 선체 %d%%" % [sec, boat.drive.v, boat.fuel, flat(goal), boat.hp_percent()])
	release_all()
	say("몬 시간 %.0f초, 섬까지 %.0fm 남음, 연료 %.1f" % [sec, flat(goal), boat.fuel])
	for k in 60:
		if boat.linear_velocity.length() < 1.0:
			break
		hold("move_back", boat.drive.v > 0.0)
		hold("move_forward", boat.drive.v < 0.0)
		await wait(5)
	release_all()
	if p.seat.driving != null:
		await act("interact")
		await wait(60)
	var n := PlaceSystem.find(get_tree()).sea_found(cm.gen)
	await go(Vector3(goal.x, cm.gen.height(goal.x, goal.z), goal.z), 5.0, 90.0)
	await shot("islet")
	say("바다 볼거리 %d → %d곳" % [n, PlaceSystem.find(get_tree()).sea_found(cm.gen)])
	await loot_until(func() -> bool: return flat(goal) > 40.0, 4)
	say("섬 둘러봄: 상자 %d개" % boxes)


## 물 위만 지나는 길(12m 칸, 깊이 1m). 마지막은 섬에 가장 가까운 물.
func _sea_route(from: Vector2, to: Vector2) -> PackedVector2Array:
	const S := 12.0
	var a := AStarGrid2D.new()
	var lo := Vector2(minf(from.x, to.x), minf(from.y, to.y)) - Vector2(400, 400)
	var hi := Vector2(maxf(from.x, to.x), maxf(from.y, to.y)) + Vector2(400, 400)
	a.region = Rect2i(0, 0, int((hi.x - lo.x) / S), int((hi.y - lo.y) / S))
	a.cell_size = Vector2(S, S)
	a.offset = lo
	a.update()
	for y in a.region.size.y:
		for x in a.region.size.x:
			var q := lo + Vector2(x, y) * S
			if cm.gen.water_depth(q.x, q.y) < 1.0:
				a.set_point_solid(Vector2i(x, y))
	var s := Vector2i(((from - lo) / S).round())
	var e := Vector2i(((to - lo) / S).round())
	a.set_point_solid(s, false)
	return a.get_point_path(s, e, true)
