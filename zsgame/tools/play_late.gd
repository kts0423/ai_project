## 이어서 하는 플레이 점검의 뒤쪽: 전기 단계부터 3단계 작업대·포탑·강철, 구조 요청과 엔딩까지. 거점 거래·말·지하철·발전소는 --try=로 따로 시킨다.
## 앞쪽 도구처럼 키·마우스 사건만 보낸다.
extends "res://tools/play_through.gd"

var tries: PackedStringArray = []
var shown := {}
var boxes := 0  # 뒤진 상자 수


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--try="):  # 목표와 상관없이 먼저 해 볼 것: trade,horse,metro,plant,map
			tries = a.substr(6).split(",", false)
	EventBus.container_looted.connect(func() -> void: boxes += 1)
	super()


## 뒤쪽을 이어 하기 전에 한 번(play_through가 부른다).
func before_goals() -> void:
	for t in tries:
		say("== 해 보기: " + t)
		await _care()
		await call("try_" + t)


# ---------------------------------------------------------------- 도우미

## 기지가 멀면 먼저 돌아간다(앞쪽 도구의 짓기·연구가 모두 여기로 돌아온다).
func go(to: Vector3, reach := 1.8, limit := 240.0) -> bool:
	if limit == 240.0 and base != Vector3.INF and to.distance_to(base) < 40.0 and flat(to) > 200.0:
		return await go_far(to, reach)
	return await super(to, reach, limit)


## 땅 가운데 at 둘레에 놓는다. 자리가 안 되면 조금씩 옮겨 본다. 놓인 부품을 돌려준다.
func put(type: String, at: Vector3) -> StructurePiece:
	await need(cost_of(type) if type != "conveyor" else {"scrap_metal": 6})
	if p.build.active:
		await act("toggle_build")
	for k in 14:
		var off := Vector3.ZERO if k == 0 else Vector3(cos(k * 2.4), 0, sin(k * 2.4)) * (0.6 + 0.25 * k)
		var spot := at + off
		spot.y = cm.gen.height(spot.x, spot.z)
		var away := spot - base
		away.y = 0.0
		var stand := spot + (away.normalized() if away.length() > 0.5 else Vector3.BACK) * 3.0
		if not await go(stand, 0.8, 25.0):
			continue
		if not await choose_piece(type):
			return null
		look(spot)
		await wait(6)
		if not p.build.last_eval.get("ok", false):
			if k in [0, 13]:
				say("자리 안 됨 %s: %s" % [type, p.build.last_eval.get("reason", "")])
			continue
		var before := bs.pieces.size()
		await click()
		await wait(6)
		if bs.pieces.size() > before:
			await act("toggle_build")
			var q := bs.pieces.values().back() as StructurePiece
			say("놓음: %s @%s" % [type, q.global_position.snappedf(0.1)])
			return q
	say("!! 놓지 못함: %s (%s)" % [type, p.build.last_eval.get("reason", "")])
	await shot("no_room_" + type)
	if p.build.active:
		await act("toggle_build")
	return null


func sim_of(q: StructurePiece) -> FactorySim.Machine:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs.sim.get_machine(q.piece_id)


func net_text(q: StructurePiece) -> String:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var m := sim_of(q)
	var n := fs.sim.network_of(m)
	return "%s %s 전력 %s" % [q.type, m.status, "%d/%dW" % [n.supply, n.demand] if n != null else "망 없음"]


## 모든 발전기에 나무를 넣는다.
func feed() -> void:
	for q: StructurePiece in machines("generator"):
		if float(sim_of(q).inputs.get("wood", 0)) >= 15:
			continue
		await need({"wood": 30})
		if await open_at(q):
			await panel_do("insert", "wood")
			await close()


func open_at(q: Node3D) -> bool:
	if p.build.active:
		await act("toggle_build")
	await go(q.global_position, 2.2, 60.0)
	if await interact_with(q):
		await wait(8)
	if not hud.machine_open:
		say("!! 창을 못 엶: %s, 안내 '%s'" % [q, hud.get_prompt_text()])
		await shot("no_panel")
		return false
	var k: String = q.type if q is StructurePiece else str(q.name)
	if not shown.has(k):
		shown[k] = true
		await shot("panel_" + k)
		say("창: " + hud.desk._mach_title.text + " | " + hud.desk._mach_info.text.replace("\n", " | ") + " || " + " / ".join(hud.desk.get_machine_lines()))
	return true


func close() -> void:
	await press(KEY_ESCAPE)
	await wait(4)


## 한 물건의 제작법이 나올 때까지 바꾼다. 몇 번 눌렀는지 적는다.
func set_recipe(q: StructurePiece, id: String) -> void:
	if not await open_at(q):
		return
	var n := 0
	while sim_of(q).recipe != id and n < 80:
		if await panel_do("recipe", id):
			break
		var i: int = hud.desk._mach_actions.find_custom(func(a: Dictionary) -> bool: return a["kind"] == "recipe" or a.get("sub", "") == "recipes")
		if i < 0:
			break
		await pick_row(hud.desk._mach_list, func(j: int) -> bool: return j == i)
		await wait(3)
		n += 1
	say("제작법 %s: %d번 누름%s" % [id, n, "" if sim_of(q).recipe == id else " !! 못 고름(지금 %s)" % sim_of(q).recipe])
	await shot("recipe_" + id)
	await close()


## 층까지 맞춰 가기(지하철처럼 위아래로 겹친 곳).
func go_level(to: Vector3, reach := 1.6, limit := 120.0) -> bool:
	var spent := 0.0
	var still := 0.0
	var last := p.global_position
	while spent < limit and not p.stats.dead:
		if flat(to) <= reach and absf(to.y - p.global_position.y) < 2.2:
			release_all()
			await wait(8)
			return true
		if _threat(6.0) != null:
			release_all()
			await fight()
		var path := NavigationServer3D.map_get_path(p.get_world_3d().navigation_map, p.global_position, to, true)
		var i := 1
		while i < path.size() - 1 and flat(path[i]) < 0.5:
			i += 1
		var wp := path[i] if i < path.size() else to
		look(Vector3(wp.x, p.get_eye_position().y - 0.2, wp.z))
		hold("move_forward", true)
		await wait(6)
		spent += 0.1
		still = still + 0.1 if last.distance_to(p.global_position) < 0.12 else 0.0
		last = p.global_position
		if still > 1.5:
			await act("jump")
			still = 0.5
	release_all()
	say("!! 층 이동 실패: %s까지 %.1fm, 높이 차 %.1f" % [Vector3i(to), flat(to), to.y - p.global_position.y])
	await shot("level_stuck")
	return false


## 길찾기 없이 곧장 걷기(열차 안처럼 길찾기 바닥이 없는 곳).
func walk_to(to: Vector3, reach: float) -> bool:
	for k in 60:
		if flat(to) < reach:
			break
		look(Vector3(to.x, p.get_eye_position().y - 0.2, to.z))
		hold("move_forward", true)
		await wait(4)
	release_all()
	await wait(6)
	return flat(to) < reach + 0.3


func facility(kind: String) -> Dictionary:
	for f: Dictionary in cm.gen.atlas.facilities():
		if f["kind"] == kind:
			return f
	return {}


const STEP := 20.0


## 이 점을 걸어서 지날 수 있나(물은 다리로만).
func _dry(at: Vector2) -> bool:
	return cm.gen.water_depth(at.x, at.y) <= 0.4


## 섬의 거친 길(물과 벼랑을 피하고 강은 다리로). 사람이 지도를 보고 돌아가는 것과 같다.
func route(to: Vector3) -> PackedVector2Array:
	var from := Vector2(p.global_position.x, p.global_position.z)
	var goal := Vector2(to.x, to.z)
	var area := Rect2(from, Vector2.ZERO).expand(goal).grow(260.0)
	var a := AStar2D.new()
	var x0 := floori(area.position.x / STEP)
	var z0 := floori(area.position.y / STEP)
	var w := ceili(area.size.x / STEP) + 1
	var n := ceili(area.size.y / STEP) + 1
	for z in n:
		for x in w:
			var at := Vector2(x0 + x, z0 + z) * STEP
			if _dry(at):
				a.add_point(z * w + x, at)
	for id in a.get_point_ids():
		for d: Vector2i in [Vector2i(1, 0), Vector2i(0, 1), Vector2i(1, 1), Vector2i(-1, 1)]:
			var x := id % w + d.x
			var o := (id / w + d.y) * w + x
			if x < 0 or x >= w or not a.has_point(o):
				continue
			var u := a.get_point_position(id)
			var v := a.get_point_position(o)
			if absf(cm.gen.height(u.x, u.y) - cm.gen.height(v.x, v.y)) < u.distance_to(v) * 0.6 and _dry(u.lerp(v, 0.25)) and _dry(u.lerp(v, 0.5)) and _dry(u.lerp(v, 0.75)):
				a.connect_points(id, o)
	# 도로를 따라가는 점: 다리는 여기로만 건넌다
	var rn := cm.gen.roads
	var next := w * n
	for road in rn.roads_near(area.position.x, area.position.y, area.end.x, area.end.y, 0.0):
		var last := -1
		var last_t := -999
		for t in rn.steps_in(road, area, 12.0):
			var id := next
			next += 1
			a.add_point(id, rn.point(road, t * 12.0), 0.7)
			if last >= 0 and t == last_t + 1:
				a.connect_points(last, id)
			last = id
			last_t = t
			var q := a.get_point_position(id)
			if _dry(q):
				var o := (roundi(q.y / STEP) - z0) * w + roundi(q.x / STEP) - x0
				if a.has_point(o) and o < w * n:
					a.connect_points(id, o)
	return a.get_point_path(a.get_closest_point(from), a.get_closest_point(goal), true)


func go_far(to: Vector3, reach: float) -> bool:
	if flat(to) > 120.0:
		var way := route(to)
		say("길 %d점 (직선 %.0fm)" % [way.size(), flat(to)])
		for i in range(2, way.size() - 2):
			await go(Vector3(way[i].x, maxf(cm.gen.height(way[i].x, way[i].y), cm.gen.road_height(way[i].x, way[i].y)), way[i].y), 5.0, 40.0)
			if p.stats.dead:
				return false
			if i % 12 == 0:
				await _care()
	return await go(to, reach, 300.0)


func travel(f: Dictionary, reach := 45.0) -> bool:
	var c: Vector2 = f["center"]
	var gate: Vector3 = (f["xform"] as Transform3D) * Vector3(0, 0, float((f["lhalf"] as Vector2).y) + 4.0)
	say("가는 곳: %s %.0fm" % [f["name"], Vector2(p.global_position.x, p.global_position.z).distance_to(c)])
	var from := p.global_position
	var t := WorldTime.hour + WorldTime.day * 24.0
	var ok := await go_far(gate, 5.0)
	ok = ok or not p.stats.dead and flat(gate) < 70.0  # 문 앞에서 싸우다 옆으로 밀려난 것은 온 것으로 친다
	say("%s: %s (게임 %.1f시간, 직선 %.0fm)" % ["도착" if ok else "!! 못 감", f["name"], WorldTime.hour + WorldTime.day * 24.0 - t, from.distance_to(gate)])
	await shot("at_" + str(f["kind"]))
	return ok


# ---------------------------------------------------------------- 목표

func side(x: float, z: float) -> Vector3:
	return base + Vector3(x, 0, z)


## 생존자를 만나 세 번 바꾸고 기지로 부른다. 처음 하는 사람처럼: 만나서 목록을 보고 → 재료를 모아 와 바꾸고 → 집에 자리와 음식을 마련하고 → 부른다.
## 상인 창의 '맡길 일' 단추 가운데 첫째(농사). 전투 동료가 아니라 기지에 함께 사는 사람으로 부른다.
func _invite_button() -> Button:
	return hud.desk.shop_panel.invites.values()[0]


func do_settler() -> void:
	var sys := SettlerSystem.find(get_tree())
	var at := _nearest_survivor()
	if at == Vector3.INF:
		say("!! 생존자가 있는 마을이 없음")
		return
	say("생존자까지 기지에서 %.0fm, 여기서 %.0fm" % [at.distance_to(base), flat(at)])
	var who := await _meet(at)
	if who == null:
		return
	await shot("survivor_first")
	say("상인 창: %s | %s" % [hud.desk.shop_panel._title.text, hud.desk.shop_panel._invite_note.text])
	await close()
	var need_trades := int(SettlerDB.num("invite", "trades"))
	for k in 6:
		if who == null or int(who.state.get("trades", 0)) >= need_trades or p.stats.dead:
			break
		var pick := _easy_offer(who)
		var o: Dictionary = who.offers()[pick]
		var n := mini(need_trades - int(who.state.get("trades", 0)), int(who.panel_info(p.inventory)["actions"][pick]["left"]))
		var want := {}
		for item: String in o["give"]:
			want[item] = int(o["give"][item]) * n
		say("바꿀 것: %s ×%d → %s" % [o["give"], n, o["get"]])
		await need(want)
		who = await _meet(at)
		if who == null:
			return
		for j in n:
			await _reveal(hud.desk.shop_panel, pick)
			await click_at(hud.desk.shop_panel.rows[pick])
			await wait(6)
		say("교환 %d번 | %s" % [int(who.state.get("trades", 0)), hud.desk.shop_panel._invite_note.text])
		await shot("survivor_traded")
		await close()
	if _invite_button().disabled:
		say("집 준비: 빈 침대 %d, 준비된 침대 %s" % [sys.free_beds().size(), sys.ready_bed()])
		if sys.free_beds().is_empty():
			await place_near("bed")
		for q: StructurePiece in machines("storage"):
			if sys.ready_bed() == null:
				await _stock_food(q)
		await shot("home_ready")
	if sys.people.is_empty():
		who = await _meet(at)
		if who == null:
			return
		say("부르기 전: " + hud.desk.shop_panel._invite_note.text)
		await shot("survivor_invite")
		if not _invite_button().disabled:
			await click_at(_invite_button())
			await wait(10)
		if hud.machine_open:
			await close()
	if sys.people.is_empty():
		say("!! 부르지 못함")
		return
	say("부름: %.0f초 뒤 도착" % sys.people[0].arrive_left)
	await go(base + Vector3(0, 0, 5.0), 1.5)
	for i in 600:
		if sys.people[0].is_here() and sys.people[0].body != null:
			break
		await _care()
		if _threat(8.0) != null:
			await fight()
		await wait(60)
	var s := sys.people[0]
	if s.body == null:
		say("!! 도착하지 않음, 남은 %.0f초" % s.arrive_left)
		return
	await wait(120)
	for k in 8:
		await go(s.body.global_position, 1.8, 30.0)
		await interact_with(s.body._touch, s.body._touch.global_position)
		await wait(8)
		if hud.desk.settler_panel.visible:
			break
	if not hud.desk.settler_panel.visible:
		say("!! 식구에게 말을 못 검: %s @%s 안내 '%s'" % [sys.status_text(s), s.pos, hud.get_prompt_text()])
		await shot("settler_no_talk")
		return
	await shot("settler_panel")
	for job: String in ["gather", "haul", "gather"]:
		await click_at(hud.desk.settler_panel.jobs[job])
		await wait(8)
	say("맡긴 일: %s | %s" % [s.job, hud.desk.settler_panel._state.text])
	await press(KEY_ESCAPE)
	await wait(4)
	for i in 6:
		await wait(1200)
		say("식구: %s 한 일 %s 건너뜀 %d %s" % [sys.status_text(s), s.tally, s.body.warps if s.body != null else -1, s.body.last_warp if s.body != null else ""])
	await shot("settler_at_work")


## 가장 가까운, 생존자가 있는 마을(지도와 표지로 찾는 셈).
func _nearest_survivor() -> Vector3:
	var out := Vector3.INF
	for t: Dictionary in cm.gen.atlas.all_towns():
		var s: Dictionary = t.get("survivor", {})
		if s.is_empty():
			continue
		var at := Vector3(s["pos"].x, cm.gen.height(s["pos"].x, s["pos"].y), s["pos"].y)
		if out == Vector3.INF or base.distance_to(at) < base.distance_to(out):
			out = at
	return out


## 생존자에게 가서 거래 창을 연다.
func _meet(at: Vector3) -> Survivor:
	if not await go_far(at, 2.2):
		say("!! 생존자에게 못 감: %.0fm 남음" % flat(at))
		await shot("survivor_far")
		return null
	for n in get_tree().get_nodes_in_group(Survivor.GROUP):
		var sv := n as Survivor
		if flat(sv.global_position) > 6.0:
			continue
		await interact_with(sv, sv.global_position + Vector3.UP * 1.2)
		await wait(8)
		if hud.machine_open:
			return sv
	say("!! 거래 창이 안 열림, 안내 '%s'" % hud.get_prompt_text())
	await shot("survivor_no_talk")
	return null


## 줍거나 캐서 채우기 쉬운 교환.
func _easy_offer(who: Survivor) -> int:
	var ease := {"berries": 1.0, "wood": 1.0, "scrap_metal": 2.0, "cloth": 2.5, "canned_food": 8.0, "metal_plate": 6.0, "water_bottle": 8.0}
	var best := 0
	var low := INF
	for i in who.offers().size():
		if int(who.panel_info(p.inventory)["actions"][i]["left"]) <= 0:
			continue
		var cost := 0.0
		for item: String in who.offers()[i]["give"]:
			cost += float(ease.get(item, 50.0)) * maxi(0, int(who.offers()[i]["give"][item]) * 3 - p.inventory.count_item(item))
		if cost < low:
			low = cost
			best = i
	return best


func _stock_food(q: StructurePiece) -> void:
	await need({"berries": 14})
	if await open_at(q):
		for item: String in SettlerDB.cfg()["meal"]["eats"]:
			if p.inventory.count_item(item) > 0:
				await panel_do("insert", item)
		await close()


# ---------------------------------------------------------------- 낚시·차·배(v0.73)

## 가까운 물가: 서 있을 마른 자리와 그 앞의 던질 만한 물. {stand, water} 없으면 {}.
func _shore(from: Vector3, deep: float, kinds: Array, reach := 1500.0) -> Dictionary:
	var g := cm.gen
	var r := 10.0
	while r < reach:
		var n := maxi(12, int(TAU * r / 14.0))
		for k in n:
			var d := Vector2.from_angle(TAU * k / n)
			var at := Vector2(from.x, from.z) + d * r
			if g.water_depth(at.x, at.y) < deep or not FishingDB.water_at(g, Vector3(at.x, 0, at.y)) in kinds:
				continue
			for back in range(2, 16):
				var s := at - d * back
				var h := g.height(s.x, s.y)
				if g.water_depth(s.x, s.y) <= 0.05 and h - g.water_level(at.x, at.y) < 2.5 and at.distance_to(s) < 7.0 + deep:
					return {"stand": Vector3(s.x, h, s.y), "water": Vector3(at.x, g.water_level(at.x, at.y), at.y)}
		r += 10.0
	return {}


func do_fish() -> void:
	var t := WorldTime.hour + WorldTime.day * 24.0
	if p.inventory.count_item("fishing_rod") == 0:
		if not await research("seafaring"):
			return
		await need(CraftingDB.get_recipe("fishing_rod")["inputs"])
		if not await craft("fishing_rod"):
			return
	say("낚싯대까지 게임 %.1f시간" % (WorldTime.hour + WorldTime.day * 24.0 - t))
	var spot := _shore(p.global_position, 1.0, ["river", "coast"])
	if spot.is_empty():
		say("!! 가까운 물이 없음")
		return
	say("물가까지 %.0fm" % flat(spot["stand"]))
	if not await go_far(spot["stand"], 1.2):
		say("!! 물가에 못 감")
		await shot("no_shore")
		return
	await equip("fishing_rod")
	await fish(spot["water"], 6)


## 찌를 던지고, 잠기면 누르고, 줄이 붉어지면 놓는다(화면의 안내 글대로).
func fish(water: Vector3, casts: int) -> void:
	var f := p.fishing
	var got := 0
	var sec := 0.0
	var from := p.global_position
	for c in casts:
		if _threat(9.0) != null:  # 적이 오면 낚싯대를 놓고 싸운 뒤 다시 던진다
			await fight()
			await _care()
			if p.stats.dead or not await go(from, 1.2, 40.0):
				return
			await equip("fishing_rod")
		look(water)
		await wait(6)
		await click()
		await wait(6)
		if not f.active():
			say("!! 던져지지 않음, 안내 '%s'" % f.hint(p))
			await shot("no_cast")
			return
		var had := p.inventory.slots.duplicate(true)
		var down := false
		var easing := false
		for i in 3600:
			await wait(2)
			sec += 1.0 / 30.0
			if not f.active() or _threat(7.0) != null:
				break
			if f.state == Fishing.BITE and not down:
				await wait(18)  # 사람이 알아채는 0.3초
				if not shown.has("bite"):
					shown["bite"] = true
					await shot("fish_bite")
				await click()
			elif f.state == Fishing.REEL:
				easing = f.tension > 0.72 or easing and f.tension > 0.35
				if down == easing:
					down = not easing
					mouse(MOUSE_BUTTON_LEFT, down)
		if down:
			mouse(MOUSE_BUTTON_LEFT, false)
		await wait(20)
		if str(had) != str(p.inventory.slots):
			got += 1
	say("낚시 %d번 던져 %d번 얻음, 한 번에 %.0f초. 낚싯대 %s" % [casts, got, sec / casts, p.inventory.peek_wear("fishing_rod", 1)])
	await shot("fished")


## 길가의 고칠 수 있는 차 가운데 가까운 것(잔해 노드). 불러온 땅에 없으면 도로를 따라 걷는다.
func _wreck() -> LootContainer:
	for k in 14:
		var best: LootContainer = null
		for n in get_tree().get_nodes_in_group("vehicles"):
			var c := n as LootContainer
			if c != null and not c.gone and VehicleDB.has(c.kind) and not VehicleDB.is_boat(c.kind) and not skip.has(c.node_id + "x") and (best == null or flat(c.global_position) < flat(best.global_position)):
				best = c
		if best != null:
			return best
		var near := Vector3.INF
		for t: Dictionary in cm.gen.atlas.all_towns():
			var mid := (t["bbox"] as Rect2).get_center()
			var at := Vector3(mid.x, 0, mid.y)
			if not skip.has("town%s" % mid) and (near == Vector3.INF or flat(at) < flat(near)):
				near = at
		if near == Vector3.INF:
			return null
		skip["town%s" % Vector2(near.x, near.z)] = true
		say("차를 찾아 마을로 %.0fm" % flat(near))
		near.y = cm.gen.height(near.x, near.z)
		await go_far(near, 20.0)
	return null


func _open_wreck(w: LootContainer) -> bool:
	if not await go_far(w.global_position, 1.6 + maxf(w.size.x, w.size.z) * 0.4):
		skip[w.node_id + "x"] = true
		return false
	for k in 3:
		if w.is_fixable():
			break
		if not await interact_with(w, w.global_transform * Vector3(0, w.size.y * 0.5, 0)):
			skip[w.node_id + "x"] = true
			return false
		await wait(20)
	return true


## 버려진 차 하나를 정해 부품을 모아 고치고 잠깐 몰아 본다.
func do_car() -> void:
	if not shown.has("light_bag") and not machines("storage").is_empty() and await open_panel("storage"):  # 무거운 부품을 찾으러 가기 전에 가방을 비운다
		shown["light_bag"] = true
		await panel_do("insert_all", "")
		await press(KEY_ESCAPE)
	var t := WorldTime.hour + WorldTime.day * 24.0
	var w := await _wreck()
	if w == null or not await _open_wreck(w):
		say("!! 차에 못 닿음: %s" % str(null if w == null else [w.kind, w.global_position.round(), flat(w.global_position)]))
		await shot("no_wreck")
		return
	look(w.global_position + Vector3.UP)
	await wait(6)
	say("차 안내: '%s'" % hud.get_prompt_text())
	await shot("wreck_prompt")
	await interact_with(w, w.global_transform * Vector3(0, w.size.y * 0.5, 0))
	var lack: Dictionary = VehicleDB.get_def(w.kind)["parts"].duplicate()
	for item: String in lack:
		lack[item] = int(lack[item]) - int(VehicleDB.found_parts(w.kind, w.loot_seed)[item])
	lack["fuel"] = 4
	say("모자란 것: %s" % lack)
	var home := w.global_position
	var before := boxes
	for item: String in lack:
		if p.inventory.count_item(item) < int(lack[item]):
			await loot_until(func() -> bool: return p.inventory.count_item(item) >= int(lack[item]), 30, item)
		say("%s %d/%d (상자 %d개째, 게임 %.1f시간)" % [item, p.inventory.count_item(item), lack[item], boxes - before, WorldTime.hour + WorldTime.day * 24.0 - t])
	for item: String in ["car_tire", "engine_parts", "car_battery"]:
		if p.inventory.count_item(item) < int(lack[item]):
			say("!! 탐험으로 모자람: %s" % item)
			return
	await go_far(home, 4.0)
	if not is_instance_valid(w):
		w = await _wreck()
	await interact_with(w, w.global_transform * Vector3(0, w.size.y * 0.5, 0))
	await wait(10)
	var cars := VehicleSystem.find(get_tree()).all().filter(func(v: Vehicle) -> bool: return not v is Boat and v.is_complete())
	if cars.is_empty():
		say("!! 차가 되지 않음, 안내 '%s'" % hud.get_prompt_text())
		return
	await drive(cars[0])


## 문에서 타고 앞으로 몰아 본 뒤 내린다.
func drive(car: Vehicle) -> void:
	say("고친 차: %s, 안내 '%s'" % [car.display_name(), hud.get_prompt_text()])
	var door := car.global_transform * Vector3(float(car.def["door"][0]) + 0.4, 0, float(car.def["door"][1]))
	await go(door, 0.7, 20.0)
	await interact_with(car, car.global_transform * Vector3(0, 0.9, float(car.def["door"][1])))
	await wait(20)
	if p.seat.driving == null:
		say("!! 못 탐, 안내 '%s'" % hud.get_prompt_text())
		await shot("no_board")
		return
	await shot("driving")
	var from := car.global_position
	hold("move_forward", true)
	await wait(300)
	release_all()
	await wait(60)
	if car.global_position.distance_to(from) < 5.0:
		hold("move_back", true)
		await wait(240)
		release_all()
	say("몰아 봄: %.0fm, 연료 %.1f" % [car.global_position.distance_to(from), car.fuel])
	for i in 60:  # 세우고 내린다
		if car.linear_velocity.length() < 1.0:
			break
		hold("move_back", car.drive.v > 0.0)
		hold("move_forward", car.drive.v < 0.0)
		await wait(5)
	release_all()
	await act("interact")
	await wait(20)


## 뗏목을 만들어 물가에서 띄우고 가장 가까운 작은 섬까지 간다.
func do_sea() -> void:
	var t := WorldTime.hour + WorldTime.day * 24.0
	if not await research("seafaring"):
		return
	if p.inventory.count_item("raft") == 0:
		await need(CraftingDB.get_recipe("raft")["inputs"])
		if not await craft("raft"):
			return
	say("뗏목까지 게임 %.1f시간" % (WorldTime.hour + WorldTime.day * 24.0 - t))
	var isle := {}
	for f: Dictionary in cm.gen.atlas.places():
		if f["def"]["where"] == "islet" and (isle.is_empty() or flat(Vector3(f["center"].x, 0, f["center"].y)) < flat(Vector3(isle["center"].x, 0, isle["center"].y))):
			isle = f
	var goal := Vector3(isle["center"].x, 0, isle["center"].y)
	await act("toggle_map")
	await wait(20)
	await shot("map_sea")
	await act("toggle_map")
	# 섬에서 본섬 쪽으로 훑어 가장 가까운 물가
	var best := {}
	for k in 24:
		var d := Vector2.from_angle(TAU * k / 24.0)
		for r in range(100, 900, 10):
			var a := isle["center"] as Vector2 + d * r
			var b := a + d * 9.0
			if cm.gen.water_depth(a.x, a.y) > 1.0 and cm.gen.water_depth(b.x, b.y) <= 0.05 and cm.gen.height(b.x, b.y) < cm.gen.water_level(a.x, a.y) + 2.5:
				var far := Vector2(p.global_position.x, p.global_position.z).distance_to(b) + r * 1.5
				if best.is_empty() or far < best["far"]:
					best = {"far": far, "stand": Vector3(b.x, cm.gen.height(b.x, b.y), b.y), "water": Vector3(a.x, 0, a.y), "r": r}
				break
	if best.is_empty():
		say("!! 띄울 물가를 못 찾음")
		return
	say("%s: 물가까지 %.0fm, 바다 %dm" % [isle["name"], flat(best["stand"]), best["r"]])
	if not await go_far(best["stand"], 1.5):
		say("!! 물가에 못 감")
		await shot("no_shore")
		return
	for k in 8:
		look(Vector3(best["water"].x, p.global_position.y, best["water"].z))
		await wait(4)
		await use_item("raft")
		await wait(20)
		if p.inventory.count_item("raft") == 0:
			break
		hold("move_forward", true)
		await wait(40)
		release_all()
	var boats := VehicleSystem.find(get_tree()).all().filter(func(v: Vehicle) -> bool: return v is Boat)
	if boats.is_empty():
		say("!! 뗏목이 안 뜸")
		await shot("no_launch")
		return
	var raft: Boat = boats.back()
	await wait(60)
	for k in 6:
		look(raft.global_position + Vector3.UP * 0.3)
		await wait(6)
		if p.get_focused() == raft and not hud.get_prompt_text().is_empty():
			say("뗏목 안내: '%s'" % hud.get_prompt_text())
			await act("interact")
			await wait(20)
		if p.seat.driving != null:
			break
		hold("move_forward", true)
		await wait(20)
		release_all()
	if p.seat.driving == null:
		say("!! 뗏목에 못 탐, 안내 '%s'" % hud.get_prompt_text())
		await shot("no_board")
		return
	await shot("rafting")
	var sec := 0.0
	for i in 2600:
		if p.objectives.current().get("id", "") != "sea" or p.seat.driving == null:
			break
		var f := raft.global_transform.basis.z
		var err := wrapf(atan2(goal.x - raft.global_position.x, goal.z - raft.global_position.z) - atan2(f.x, f.z), -PI, PI)
		hold("move_left", err > 0.12)
		hold("move_right", err < -0.12)
		hold("move_forward", absf(err) < 1.4)
		await wait(10)
		sec += 1.0 / 6.0
		if raft.drive.v < 0.3 and i > 60 and flat(goal) < 110.0:  # 물가에 닿았으면 내려서 걷는다
			break
	release_all()
	say("노 저어 %.0f초, 섬까지 %.0fm 남음" % [sec, flat(goal)])
	if p.seat.driving != null:
		await act("interact")
		await wait(30)
	if p.objectives.current().get("id", "") == "sea":
		await go(Vector3(goal.x, cm.gen.height(goal.x, goal.z), goal.z), 12.0, 90.0)
	await shot("islet")
	say("발견 %d곳, 게임 %.1f시간" % [PlaceSystem.find(get_tree()).sea_found(cm.gen), WorldTime.hour + WorldTime.day * 24.0 - t])


func do_power() -> void:
	if not await research("metalwork"):
		return
	if machines("generator").is_empty():
		await put("generator", side(8.0, 0.0))
	await feed()


func do_drill() -> void:
	if not await research("electric"):
		return
	var g := machines("generator")
	var q := await put("drill", (g[0] as Node3D).global_position + Vector3(3.2, 0, 0) if not g.is_empty() else side(9, 0))
	if q != null:
		await wait(120)
		say(net_text(q))
		await open_at(q)
		await close()


func link(a: StructurePiece, b: StructurePiece) -> bool:
	await need({"scrap_metal": 12})
	var mid := (a.global_position + b.global_position) * 0.5
	var across := (b.global_position - a.global_position).cross(Vector3.UP).normalized()
	for s: float in [1.0, -1.0]:
		await go(mid + across * 2.6 * s, 0.7, 25.0)
		if not await choose_piece("conveyor"):
			return false
		look(a.global_position + Vector3.UP * 0.7)
		await wait(6)
		await click()
		look(b.global_position + Vector3.UP * 0.5)
		await wait(6)
		if not shown.has("link"):
			shown["link"] = true
			await shot("link_ghost")
		say("잇기 판정: %s | %s" % [p.build.last_eval.get("reason", ""), " / ".join(p.build.status_lines())])
		var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
		var n := fs.sim.links.size()
		await click()
		await wait(6)
		if fs.sim.links.size() > n:
			await act("toggle_build")
			return true
		await act("rotate_piece")
		await act("toggle_build")
	say("!! 컨베이어를 못 이음")
	return false


func do_conveyor() -> void:
	var d := machines("drill")
	if d.is_empty():
		await do_drill()
		return
	var a := d[0] as StructurePiece
	var box := await put("storage", a.global_position + Vector3(0, 0, 5.0))
	if box != null and await link(a, box):
		await feed()
		await wait(1500)
		say("채굴 뒤 보관함: %s, %s" % [sim_of(box).inputs, net_text(a)])


func do_assembler() -> void:
	if not await research("automation"):
		return
	var g := machines("generator")
	var q := await put("assembler", (g[0] as Node3D).global_position + Vector3(0, 0, -3.4))
	if q == null:
		return
	say(net_text(q))
	await set_recipe(q, "ammo")


## 기지 옆 빈터에 작은 별채(토대 1, 벽 3)를 지어 부품 수를 늘린다.
func annex(at := Vector3(-14.0, 0, 4.0)) -> void:
	await need({"wood": 60})
	var q := await put("foundation", base + at)
	if q == null:
		return
	for k in 4:
		await go(q.global_position, 0.5, 20.0)
		await choose_piece("wall" if k < 3 else "doorway")
		look(q.global_position + q.global_basis * Vector3(0, 0, -1).rotated(Vector3.UP, k * PI * 0.5) * 1.45 + Vector3.UP * 0.1)
		await wait(6)
		await click()
		await wait(6)
	await act("toggle_build")


## 덧지은 칸은 그 칸의 토대 위에 서서 강화한다.
func upgrade_spot(q: StructurePiece) -> Vector3:
	var best := base
	for f: StructurePiece in bs.pieces.values():
		if f.type == "foundation" and f.global_position.distance_to(q.global_position) < best.distance_to(q.global_position):
			best = f.global_position
	return best


func strengthen(tier: String) -> void:
	var o: Objectives = p.objectives
	var n := bs.pieces.values().filter(func(q: StructurePiece) -> bool: return StructureDB.tiers_for(q.type).size() > 1).size()
	say("강화 %s: %d/%d, 강화할 수 있는 부품 %d" % [tier, o._tier_count(tier), int(o.current().get("count", 0)), n])
	if n < 12:
		await annex()
	elif n < 14:
		await annex(Vector3(-14.0, 0, -7.0))
	await upgrade(tier, 12)


func do_metal_base() -> void:
	if await research("metalwork"):
		await strengthen("metal")


func do_steel_base() -> void:
	await strengthen("steel")


## 사는 곳: 자판기 shop의 item 줄을 n번.
func buy(shop: String, item: String, n: int) -> void:
	var v: VendingMachine = null
	for x in get_tree().get_nodes_in_group(VendingMachine.GROUP):
		if (x as VendingMachine).shop == shop:
			v = x
	if v == null:
		say("!! 자판기 없음: " + shop)
		return
	await go(v.global_position + v.global_basis.z * 1.5, 0.7, 60.0)
	if not await interact_with(v):
		say("!! 자판기를 못 씀, 안내 '%s'" % hud.get_prompt_text())
		await shot("no_vending")
		return
	await wait(8)
	if not shown.has(shop):
		shown[shop] = true
		await shot("shop_" + shop)
	var sp: ShopPanel = hud.desk.shop_panel
	for i in sp.actions.size():
		if (sp.actions[i]["get"] as Dictionary).has(item):
			var had := p.inventory.count_item(item)
			for k in n:
				await _reveal(sp, i)
				await click_at(sp.rows[i])
				await wait(4)
			say("산 것: %s %d → %d (고철 %d)" % [item, had, p.inventory.count_item(item), p.inventory.count_item("scrap_metal")])
	await close()


## 거래 창의 줄이 보일 때까지 휠을 굴린다.
func _reveal(sp: ShopPanel, i: int) -> void:
	for w in 20:
		var r: Rect2 = sp.rows[i].get_global_rect()
		var area: Rect2 = sp._scroll.get_global_rect()
		if area.encloses(r.grow(-6)):
			return
		var wh := MOUSE_BUTTON_WHEEL_DOWN if r.position.y > area.position.y else MOUSE_BUTTON_WHEEL_UP
		mouse(wh, true, area.get_center())
		mouse(wh, false, area.get_center())
		await wait(2)


func try_trade() -> void:
	await need({"scrap_metal": 120})
	if not await travel(facility("outpost")):
		return
	await go((facility("outpost")["xform"] as Transform3D) * Vector3.ZERO, 12.0, 60.0)
	await buy("resources", "gear", 2)
	await buy("resources", "circuit", 2)
	await buy("ammo", "pistol_ammo", 1)
	for s in get_tree().get_nodes_in_group("survivors"):
		var sv := s as Survivor
		if not sv.outpost:
			continue
		await go(sv.global_position, 2.0, 40.0)
		if await interact_with(sv, sv.global_position + Vector3.UP * 1.2):
			await wait(8)
			await shot("trader_" + str(sv.name))
			say("상인 창: %s, 줄 %d" % [hud.desk.shop_panel._title.text, hud.desk.shop_panel.rows.size()])
			await close()
		else:
			say("!! 상인에게 말을 못 검: %s, 안내 '%s'" % [sv.name, hud.get_prompt_text()])


func do_circuits() -> void:
	var here := Vector2(p.global_position.x, p.global_position.z)
	var list: Array = cm.gen.atlas.facilities().filter(func(f: Dictionary) -> bool: return f["kind"] != "outpost" and not skip.has(f["id"]))
	list.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return here.distance_to(a["center"]) < here.distance_to(b["center"]))
	if list.is_empty():
		say("!! 남은 시설 없음")
		return
	var f: Dictionary = list[0]
	skip[f["id"]] = true
	if await travel(f):
		await loot_at(f, "circuit", 4)


## 시설 안의 상자를 가까운 것부터 뒤진다.
func loot_at(f: Dictionary, item: String, count: int) -> void:
	var half: Vector2 = f["lhalf"]
	for k in 24:
		if p.stats.dead or p.inventory.count_item(item) >= count:
			break
		await _care()
		var best: LootContainer = null
		var bd := INF
		for n in get_tree().get_nodes_in_group("loot_containers"):
			var c := n as LootContainer
			var l := (f["xform"] as Transform3D).affine_inverse() * c.global_position
			if c.searched or skip.has(c.node_id) or not c.can_interact() or absf(l.x) > half.x + 5 or absf(l.z) > half.y + 5 or l.y < -2.0:
				continue
			if _may_hold(c.kind, item) and flat(c.global_position) < bd:
				bd = flat(c.global_position)
				best = c
		if best == null:
			break
		skip[best.node_id] = true
		if await go(best.global_position, 1.9 + maxf(best.size.x, best.size.z) * 0.3, 60.0) and await interact_with(best, best.global_transform * Vector3(0, best.size.y * 0.5, 0)):
			await wait(20)
		else:
			say("!! 상자에 못 닿음: %s @%s, 안내 '%s'" % [best.kind, Vector3i(best.global_position), hud.get_prompt_text()])
			await shot("loot_fail")
	say("%s: %s %d/%d" % [f["name"], item, p.inventory.count_item(item), count])


func do_bench3() -> void:
	await need({"circuit": 4, "gear": 4, "copper_wire": 4, "metal_plate": 20})
	await go_bench()
	for q: StructurePiece in machines("workbench_2"):
		await interact_with(q)
	await wait(6)
	await shot("bench3_row")
	await pick_tech(CraftPanel.GROW_BENCH)
	await wait(6)
	await act("toggle_crafting")


func do_ore_drill() -> void:
	if not await research("deep_mining"):
		return
	await need(cost_of("ore_drill"))
	var v := _near_node("iron_ore")
	if v == null:
		await _roam()
		return
	await go(v.global_position, 5.0)
	var q := await put("ore_drill", p.global_position)
	if q != null:
		await open_at(q)
		await close()


func do_turret() -> void:
	if not await research("auto_defense"):
		return
	var g := (machines("generator")[0] as Node3D).global_position
	var q := await put("turret", g + Vector3(-1.0, 0, 3.4))
	if q == null:
		return
	if machines("assembler").size() > 0:
		var a := machines("assembler")[0] as StructurePiece
		await need({"metal_plate": 10, "stone": 10})
		await set_recipe(a, "ammo")
		if await open_at(a):
			await panel_do("insert", "metal_plate")
			await panel_do("insert", "stone")
			await close()
		await feed()
		await wait(1500)
		if await open_at(a):
			await panel_do("take", "ammo")
			await close()
	say("포탑 탄 %d" % p.inventory.count_item("ammo"))
	if await open_at(q):
		await panel_do("insert", "ammo")
		await close()
	await wait(60)
	say(net_text(q))


# ---------------------------------------------------------------- 구조 요청

func eg() -> Endgame:
	return get_tree().get_first_node_in_group("endgame") as Endgame


func before_step(_st: String) -> void:
	pass


func collect_radio_parts() -> void:
	await loot_until(func() -> bool: return p.inventory.count_item("radio_parts") >= 3, 20, "radio_parts")


func finale() -> void:
	for step in 160:
		var st := eg().stage()
		say("최종 단계 %s | %s" % [st, hud.get_objective_text().replace("\n", " | ")])
		if not shown.has("st_" + st):
			shown["st_" + st] = true
			await shot("final_" + st)
		if st != "done":
			await _care()
			await before_step(st)
		match st:
			"parts":
				await collect_radio_parts()
			"research":
				await research("radio")  # 쓰러져 못 했으면 다음 바퀴에 다시
			"build":
				await go_far(base + Vector3(0, 0, 5), 2.0)
				await put("radio", (machines("generator")[0] as Node3D).global_position + Vector3(-1.5, 0, -3.2) if not machines("generator").is_empty() else side(5, 5))
			"power":
				await feed()
				await wait(120)
				say(net_text(machines("radio")[0]))
				for t: String in ["drill", "assembler", "turret", "ore_drill"]:
					for q in machines(t):
						say(net_text(q))
				await open_at(machines("radio")[0])
				await close()
				if eg().stage() == "power":
					await put("generator", (machines("generator")[0] as Node3D).global_position + Vector3(-3.0, 0, 0))
					await feed()
					await wait(60)
			"call":
				await keep_save("before_call")
				if await open_at(machines("radio")[0]):
					var i: int = hud.desk._mach_actions.find_custom(func(a: Dictionary) -> bool: return a["kind"] == "call_rescue")
					await pick_row(hud.desk._mach_list, func(j: int) -> bool: return j == i)
					await wait(6)
					await close()
			"wait":
				if _threat(9.0) != null:
					await fight()
				if step % 3 == 0:
					await feed()
				for k in 30:
					if p.stats.dead or eg().stage() != "wait":
						break
					if _threat(16.0) != null:
						await fight()
					elif not machines("radio").is_empty() and flat((machines("radio")[0] as Node3D).global_position) > 5.0:
						await go((machines("radio")[0] as Node3D).global_position, 3.5, 8.0)
					await wait(20)
				if eg()._flare != null and not shown.has("flare"):
					shown["flare"] = true
					var f := eg()._flare.global_position
					await go(f + Vector3(5, 0, 7), 1.5, 20.0)
					look(f + Vector3.UP * 1.5)
					await wait(240)
					await shot("final_flare")
			"done":
				await wait(100)
				await shot("ending")
				for l in _find_all(get_tree().root, "Label"):
					if (l as Label).is_visible_in_tree():
						say("엔딩 글: " + (l as Label).text.replace("\n", " / "))
				await click_button("계속 살아남기")
				await wait(30)
				await shot("after_ending")
				return


# ---------------------------------------------------------------- 따로 해 보기

func try_map() -> void:
	await act("toggle_map")
	await wait(200)
	await shot("map")
	await act("toggle_map")


## 길 위의 다리마다 길찾기가 끊김 없이 이어지는지(위치를 옮겨서 보는 점검). --bridges=볼 다리 수
func try_bridge() -> void:
	var rn := cm.gen.roads
	var left := 12
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--bridges="):
			left = int(a.substr(10))
	for road in rn.roads_near(-2300, -2300, 2300, 2300, 0.0):
		var run: Array = []
		for t in rn.steps_in(road, Rect2(-2300, -2300, 4600, 4600), 2.0) + PackedInt32Array([1 << 30]):
			if t < 1 << 30 and rn.is_bridge(road, t * 2.0):
				run.append(t * 2.0)
				continue
			if run.size() > 3 and left > 0:
				left -= 1
				await _check_bridge(road, run)
			run = []


func _check_bridge(road: Vector2i, run: Array) -> void:
	var rn := cm.gen.roads
	var map := p.get_world_3d().navigation_map
	var mid: Vector2 = rn.point(road, run[run.size() / 2])
	p.global_position = Vector3(mid.x, cm.gen.road_height(mid.x, mid.y) + 1.5, mid.y)
	var until_ms := Time.get_ticks_msec() + 4000
	while Time.get_ticks_msec() < until_ms:
		await wait(5)
	var gaps: PackedStringArray = []
	var last := Vector3.INF
	for t: float in range(int(run[0]) - 6, int(run[-1]) + 8, 2):
		var at := rn.point(road, t)
		var v := Vector3(at.x, cm.gen.road_height(at.x, at.y) + 0.4, at.y)
		if last != Vector3.INF:
			var path := NavigationServer3D.map_get_path(map, last, v, true)
			var length := 0.0
			for i in range(1, path.size()):
				length += path[i].distance_to(path[i - 1])
			if path.is_empty() or path[-1].distance_to(v) > 1.5 or length > 6.0:
				gaps.append("%s(땅 %.1f)" % [v.snappedf(0.1), cm.gen.height(v.x, v.z)])
		last = v
	print("다리: 도로%d %s 길이 %dm 끊긴 곳 %d %s" % [road.y, mid.round(), run.size() * 2, gaps.size(), ", ".join(gaps.slice(0, 4))])


func try_horse() -> void:
	var best: Animal = null
	for a in Animal.everyone:
		if a.type_id == "horse" and (best == null or flat(a.global_position) < flat(best.global_position)):
			best = a
	if best == null:
		say("말이 가까이에 없음, 걸어서 찾기")
		for k in 14:
			await _roam()
			for a in Animal.everyone:
				if a.type_id == "horse":
					best = a
			if best != null:
				break
	if best == null:
		say("!! 말을 못 찾음")
		return
	say("말까지 %.0fm, 안장 %s" % [flat(best.global_position), best.ride.saddled])
	for k in 12:
		if await go(best.global_position, 2.0, 40.0) and await interact_with(best.hitbox(), best.global_position + Vector3.UP * 1.1):
			await wait(20)
			if p.seat.mount != null:
				break
		say("말 안내 '%s', 거리 %.1f" % [hud.get_prompt_text(), flat(best.global_position)])
	if p.seat.mount == null:
		await shot("horse_fail")
		return
	await shot("riding")
	var from := p.global_position
	var f := facility("outpost")
	hold("sprint", true)
	hold("move_forward", true)
	for k in 200:
		look(Vector3(f["center"].x, p.get_eye_position().y, f["center"].y))
		await wait(15)
		if p.seat.mount == null:
			say("!! 말에서 내려짐")
			break
	release_all()
	say("승마 50초: %.0fm" % from.distance_to(p.global_position))
	await shot("rode")
	await act("interact")
	await wait(30)
	say("내림: %s, 안내 '%s'" % [p.seat.mount == null, hud.get_prompt_text()])


func nodes_of(type: Variant) -> Array:
	return get_tree().get_nodes_in_group("no_build").filter(func(n: Node) -> bool: return is_instance_of(n, type))


func try_metro() -> void:
	await need({"wood": 30})
	var here := Vector2(p.global_position.x, p.global_position.z)
	var st: Array = cm.gen.atlas.metro_stations()
	st.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return here.distance_to(a["center"]) < here.distance_to(b["center"]))
	var s: Dictionary = st[0]
	var xf: Transform3D = s["xform"]
	say("역: %s %.0fm" % [MetroMap.station_name(s), here.distance_to(s["center"])])
	if not await go_far(xf * Vector3(0, 0, 6), 3.0):
		return
	await shot("metro_entrance")
	await go(xf * Vector3(-6.5, 0, 0), 1.0, 40.0)
	if not await go_level(xf * Vector3(10, -6, 0)):
		return
	await shot("metro_ticket")
	if not await go_level(xf * Vector3(3.4, -12, 10.4)):
		return
	await shot("metro_platform")
	var calls := nodes_of(MetroCall)
	calls.sort_custom(func(a: Node3D, b: Node3D) -> bool: return a.global_position.distance_to(p.global_position) < b.global_position.distance_to(p.global_position))
	if not await interact_with(calls[0], (calls[0] as Node3D).global_position + Vector3.UP * 1.3):
		say("!! 호출기를 못 씀, 안내 '%s'" % hud.get_prompt_text())
	say("호출기 안내 '%s'" % hud.get_prompt_text())
	var sys := MetroSystem.find(get_tree())
	for k in 120:
		await wait(30)
		if sys.call_state(s["id"]) == "here":
			break
	say("열차 상태 '%s', 연료 %.1f" % [sys.call_state(s["id"]), sys.fuel])
	await shot("metro_train")
	var parts: Array = nodes_of(MetroTrainPart) if not nodes_of(MetroTrainPart).is_empty() else _find_parts(sys.train)
	say("열차 부품 " + ", ".join(parts.map(func(n: Node) -> String: return "%s@%.0f" % [n.kind, flat(n.global_position)])))
	parts = parts.filter(func(n: Node) -> bool: return n.kind not in ["step", "firebox"])
	parts.sort_custom(func(a: Node3D, b: Node3D) -> bool: return flat(a.global_position) < flat(b.global_position))
	var con := parts[0] as Node3D
	var way := signf(sys.train.to_local(con.global_position).z)
	var mid: Vector3 = sys.train.to_global(Vector3(0, MetroTrain.FLOOR_Y, 0))
	say("열차 한가운데 %s, 나 %s" % [mid, p.global_position])
	var gate := mid + (xf * Vector3(3.4, 0, 8.0) - xf * Vector3(3.4, 0, 16.0)).normalized() * 3.6  # 승강장 쪽에서 옆으로 탄다
	await go_level(gate, 0.7, 20.0)
	await walk_to(mid, 1.0)
	await walk_to(sys.train.to_global(Vector3(0, MetroTrain.FLOOR_Y, way * absf(sys.train.to_local(con.global_position).z) - way * 1.2)), 0.8)
	if not await interact_with(con):
		say("!! 조작대를 못 잡음, 안내 '%s'" % hud.get_prompt_text())
		await shot("metro_no_drive")
		return
	await wait(10)
	hold("move_forward", true)
	await wait(300)
	await shot("metro_drive")
	for k in 2000:
		var info := sys.ride_info()
		if k % 200 == 0:
			say("운행: %.0fkm/h 다음 %s %.0fm 연료 %.1f" % [info[0], info[1], info[2], sys.fuel])
		var stop: float = sys.stopping_distance() + 3.0
		if float(info[2]) < stop and absf(sys.v) > 0.5:
			hold("move_forward", false)
			hold("move_back", true)
			if not shown.has("brake"):
				shown["brake"] = true
				await shot("metro_brake")
		if absf(sys.v) < 0.4 and held.get("move_back", false):
			break
		await wait(3)
	release_all()
	await wait(60)
	say("멈춤: 역까지 %.1fm" % sys.ride_info()[2])
	await shot("metro_arrived")
	await act("interact")
	await wait(20)
	say("내림 %s @%s" % [p.seat.riding == null, p.global_position])
	var s2 := sys.map.nearest_station(sys.t)
	var x2: Transform3D = s2["xform"]
	mid = sys.train.to_global(Vector3(0, MetroTrain.FLOOR_Y, 0))  # 문이 있는 가운데로 가서 승강장 쪽으로 내린다
	await walk_to(mid, 0.8)
	await walk_to(mid + (x2 * Vector3(3.4, 0, 8.0) - x2 * Vector3(3.4, 0, 16.0)).normalized() * 3.6, 0.8)
	if await go_level(x2 * Vector3(3.4, -12, 10.4), 2.0, 60.0) and await go_level(x2 * Vector3(10, -6, 0)) and await go_level(x2 * Vector3(-6.5, 0, 0)):
		say("지하철로 도착: " + MetroMap.station_name(s2))
		await shot("metro_out")


func _find_parts(n: Node) -> Array:
	return n.find_children("*", "", true, false).filter(func(c: Node) -> bool: return c is MetroTrainPart)


func try_walk() -> void:
	p.global_position = Vector3(391, 3, -234)
	await wait(300)
	skip["trace"] = true
	for t: Vector2 in [Vector2(401, -249), Vector2(410, -264), Vector2(423, -284)]:
		await go(Vector3(t.x, cm.gen.road_height(t.x, t.y), t.y), 5.0, 12.0)


## 자동 제작기의 제작법 고르기 창.
func try_recipes() -> void:
	if await open_at(machines("assembler")[0]):
		await shot("recipes_before")
		var i: int = hud.desk._mach_actions.find_custom(func(a: Dictionary) -> bool: return a.get("sub", "") == "recipes")
		await pick_row(hud.desk._mach_list, func(j: int) -> bool: return j == i)
		await wait(6)
		await shot("recipes_open")
		await close()


## 덧지은 칸의 문틀을 길찾기가 지나는지.
func try_doorway() -> void:
	var map := p.get_world_3d().navigation_map
	for q: StructurePiece in bs.pieces.values():
		if q.type != "doorway":
			continue
		var n := q.global_basis.z.normalized()
		for d: float in [-2.0, -1.4, -0.8, -0.4, 0.0, 0.4, 0.8, 1.4, 2.0]:
			var at := q.global_position + n * d
			print("문틀 %d %.1f: %s → %s" % [q.piece_id, d, at.snappedf(0.01), NavigationServer3D.map_get_closest_point(map, at).snappedf(0.01)])
		var path := NavigationServer3D.map_get_path(map, q.global_position - n * 1.4, q.global_position + n * 1.4, true)
		print("문틀 길 %s" % [Array(path).map(func(v: Vector3) -> Vector3: return v.snappedf(0.1))])


## 발전소 시동: 숯을 넣고 밸브를 열고 조작대.
func try_plant() -> void:
	var f := facility("power_plant")
	if not await travel(f):
		return
	var sys := FacilitySystem.find(get_tree())
	for step in 6:
		var left := sys.missing_steps(f["id"])
		say("남은 준비: %s" % [left])
		var want: String = left[0]["id"] if not left.is_empty() else "start"
		if left.is_empty() and sys.power(f["id"]) in ["starting", "on"]:
			break
		var dev: FacilityDevice = null
		for n in nodes_of(FacilityDevice):
			if n.step == want and flat(n.global_position) < 200.0:
				dev = n
		if dev == null:
			say("!! 장치 없음 " + want)
			return
		if not await go_level(dev.global_position + dev.global_basis.z * 1.2, 1.1, 150.0) or not await interact_with(dev):
			say("!! 장치에 못 닿음 %s, 안내 '%s'" % [want, hud.get_prompt_text()])
		await wait(20)
		await shot("plant_" + want)
	for k in 12:
		if sys.grid_on():
			break
		if _threat(9.0) != null:
			await fight()
		await wait(600)
	say("발전소 가동 %s, 남은 날 %.1f" % [sys.grid_on(), sys.grid_days_left()])
	await shot("plant_on")
