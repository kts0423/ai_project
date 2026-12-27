## v0.58: 산업단지 — 자리(월드 판 11), 배치 자료, 재활용기(되찾는 양·창·소음·거점), 고로 사건(차단기·원료·송풍·버티기·철판·저장).
extends TestCase

const ID := "f_industrial"

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var sys: FacilitySystem
var sp: ZombieSpawner
var f: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	if is_instance_valid(world):
		world.free()
	world = null


static func _find(g: TerrainGen, kind := "industrial") -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == kind:
			return e
	return {}


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


func _go(x: float, z: float, ring := 1, kind := "industrial") -> void:
	if not is_instance_valid(world):
		world = load("res://game/world/open_world.tscn").instantiate()
		sp = world.get_node("ZombieSpawner")
		sp.enabled = false
		sp.max_alive = 0
		add_child(world)
		player = world.get_node("Player")
		player.use_device_input = false
		cm = world.get_node("ChunkManager")
		sys = FacilitySystem.find(get_tree())
		f = _find(cm.gen, kind)
	var p := _at(x, z, 0.1)
	cm.load_around_now(p, ring)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _device(kind: String) -> FacilityDevice:
	for n: Node in world.find_children("*", "Node3D", true, false):
		if n is FacilityDevice and n.facility == ID and n.kind == kind:
			return n
	return null


func _use(kind: String) -> bool:
	var d := _device(kind)
	assert_true(d != null, "장치 " + kind)
	if d == null:
		return false
	player.global_position = d.global_transform * Vector3(0, 0.05, 1.1)
	player.velocity = Vector3.ZERO
	return GameCommands.sites.request_use_device(player, d)


# ---------------------------------------------------------------- 자리와 자료

func test_new_islands_get_an_industrial_park_and_nothing_else_moves() -> void:
	for s: int in [20261217, 1, 5, 77]:
		var tag := "시드 %d: " % s
		var old := TerrainGen.new(cfg, {}, 10, s)
		var g := TerrainGen.new(cfg, {}, 11, s)
		var c := _find(g)
		assert_true(_find(old).is_empty(), tag + "판 10 저장에는 없음")
		assert_false(c.is_empty(), tag + "산업단지가 있음")
		if c.is_empty():
			continue
		assert_eq(g.atlas.facilities().size(), old.atlas.facilities().size() + 1)
		for i in old.atlas.facilities().size():
			assert_eq(g.atlas.facilities()[i]["center"], old.atlas.facilities()[i]["center"], tag + "다른 시설은 그 자리")
			assert_false((c["reach_rect"] as Rect2).intersects(old.atlas.facilities()[i]["reach_rect"]), tag + "안 겹침")
		for t: Dictionary in g.atlas.all_towns():
			assert_false((t["bbox"] as Rect2).intersects(FacilityGen.bounds(c, c["lhalf"])), tag + "마을과 안 겹침")
		assert_true(g.atlas.metro_stations().any(func(m: Dictionary) -> bool: return str(m["id"]).contains("industrial")), tag + "지하철역도 생김")


func test_layout_data_is_valid() -> void:
	f = _find(TerrainGen.new(cfg))
	var def: Dictionary = f["def"]
	var half: Vector2 = f["lhalf"]
	var kinds := {}
	var steps := {}
	var rects: Array = []
	for e: Dictionary in def["buildings"]:
		var at := Vector2(e["pos"][0], e["pos"][1])
		var own: Vector2 = FacilityGen.SIZES[e["type"]]
		var size := own
		if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0:
			size = Vector2(size.y, size.x)
		assert_true(absf(at.x) + size.x <= half.x and absf(at.y) + size.y <= half.y, "%s 담장 안" % e["type"])
		var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
			assert_true(absf(c["pos"].x) < own.x and absf(c["pos"].z) < own.y, "%s의 상자는 건물 안 %s" % [e["type"], c["pos"]])
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device":
				steps[n["step"]] = true
		var body := AABB()
		for b: Dictionary in data["boxes"]:
			if b["collide"]:
				body = body.merge((b["xform"] as Transform3D) * AABB(-b["size"] * 0.5, b["size"]))
		if e["type"] != "chimney":  # 굴뚝은 바닥 연도가 앞으로 길게 나온다
			assert_true(maxf(absf(body.position.x), body.end.x) <= own.x + 0.05 and maxf(absf(body.position.z), body.end.z) <= own.y + 0.05, "%s의 몸통은 자리 크기 안 %s" % [e["type"], body])
		var r := Rect2(at - size, size * 2.0)
		for o: Array in rects:
			assert_false(r.grow(-0.3).intersects(o[1]), "%s와 %s가 겹치지 않음" % [e["type"], o[0]])
		rects.append([e["type"], r])
	for v: Array in def["vehicles"]:
		kinds[v[0]] = true
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
		assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
	assert_true(kinds.has("ore_bin"), "원료 통")
	for st: Dictionary in def["power"]["steps"]:
		assert_true(steps.has(st["id"]), "준비 장치 %s" % st["id"])
	for p: Array in def["props"] + def["vehicles"]:
		if not str(p[0]).contains("car_") and not str(p[0]).contains("army_"):
			assert_false(ModelLibrary.prop_parts(p[0]).is_empty(), "소품 %s" % p[0])
		for o: Array in rects:
			assert_false((o[1] as Rect2).grow(-0.9).has_point(Vector2(p[1], p[2])), "%s가 %s에 박히지 않음" % [p, o[0]])
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 %s" % r[0])


# ---------------------------------------------------------------- 재활용기

func test_recycle_values() -> void:
	assert_eq(RecycleDB.validate(), PackedStringArray())
	assert_eq(RecycleDB.yields("radio_parts", "plant"), {"scrap_metal": 5, "copper_wire": 2, "metal_plate": 1})
	assert_eq(RecycleDB.yields("knife", "outpost"), {"metal_plate": 1})
	for id: String in ["bandage", "canned_food", "pistol_ammo", "stone_arrow", "scrap_metal", "metal_plate", "building_plan"]:
		assert_eq(RecycleDB.parts(id), {}, "뜯지 않는 것 " + id)
	assert_false(RecycleDB.parts("rifle").is_empty(), "총은 제작법에서 읽음")
	# 만든 것을 뜯어도 든 재료보다 많이 나오지 않는다
	for id: String in CraftingDB.get_recipe_ids():
		var r := CraftingDB.get_recipe(id)
		var cost: Dictionary = {}
		for m: String in r["inputs"]:
			var deep: Dictionary = {m: 1} if (RecycleDB.cfg()["materials"] as Array).has(m) else RecycleDB._find(m)
			for k: String in deep:
				cost[k] = int(cost.get(k, 0)) + int(deep[k]) * int(r["inputs"][m])
		for item: String in r["outputs"]:
			for place: String in ["plant", "outpost"]:
				var got := RecycleDB.yields(item, place)
				for m: String in got:
					assert_true(int(got[m]) * int(r["outputs"][item]) <= int(cost.get(m, 0)), "%s에서 %s" % [item, m])


func test_recycler_takes_items_apart_and_is_loud() -> void:
	await _go(24.0, 8.0)
	var list := get_tree().get_nodes_in_group("no_build").filter(func(n: Node) -> bool: return n is Recycler)
	assert_eq(list.size(), 1, "재활용장에 한 대")
	var rc: Recycler = list[0]
	assert_false(rc.outpost)
	player.global_position = rc.global_transform * Vector3(0, 0.05, 1.5)
	await physics_frames(2)
	var inv := player.inventory
	inv.from_dict({"slots": []})
	inv.add_item("knife", 2)
	inv.add_item("canned_food", 1)
	inv.add_item("radio_parts", 1)
	for id: String in ItemDB.get_all_ids():  # 가장 여러 재료가 나오는 것도 창에 들어가야 함
		if RecycleDB.yields(id, "plant").size() > 3:
			inv.add_item(id, 1)
			break
	assert_true(GameCommands.people.request_talk(player, rc), "창이 열림")
	assert_true(rc.offers().size() in [2, 3], "뜯을 수 있는 것만 줄로")
	assert_true(world.get_node("HUD").desk.shop_panel.visible, "거래 창에 나옴")
	await physics_frames(3)
	for b: Button in world.get_node("HUD").desk.shop_panel.rows:
		assert_true((b.get_meta("row") as Control).get_combined_minimum_size().x <= b.size.x, "줄이 창 안에 들어감 %s" % b.size)
	var heard: Array = []
	var cb := func(at: Vector3, r: float) -> void: heard.append([at, r])
	EventBus.noise_emitted.connect(cb)
	assert_true(GameCommands.people.request_trade(player, rc, 0))
	EventBus.noise_emitted.disconnect(cb)
	assert_true(heard.any(func(h: Array) -> bool: return is_equal_approx(h[1], float(RecycleDB.cfg()["noise"]))), "소리가 남")
	assert_eq(inv.count_item("knife"), 1)
	assert_eq(inv.count_item("metal_plate"), 1)
	assert_true(GameCommands.people.request_trade(player, rc, 0))
	assert_false(GameCommands.people.request_trade(player, rc, 0), "다 뜯으면 거절")
	assert_eq(rc.panel_info(inv)["actions"].size(), rc.offers().size(), "열려 있는 동안 줄은 그대로")
	assert_true(GameCommands.people.request_trade(player, rc, 1))
	assert_eq(inv.count_item("scrap_metal"), 5)
	# 가방이 차 있으면 물건을 잃지 않는다
	inv.add_item("knife", 1)
	rc.open_for(inv)
	inv.remove_item("metal_plate", inv.count_item("metal_plate"))
	for i in 200:
		if inv.add_item("canned_food", 50) > 0:
			break
	inv.remove_item("scrap_metal", 5)
	inv.add_item("canned_food", 50)
	inv.add_item("knife", 1)
	var before := inv.to_dict()
	var why := rc.trade(inv, 0)
	if not why.is_empty():
		assert_eq(inv.to_dict(), before, "실패하면 그대로")


func test_outpost_has_a_weaker_quiet_recycler() -> void:
	await _go(-11.6, 14.0, 1, "outpost")
	var list := get_tree().get_nodes_in_group("no_build").filter(func(n: Node) -> bool: return n is Recycler)
	assert_eq(list.size(), 1)
	var rc: Recycler = list[0]
	assert_true(rc.outpost)
	assert_eq(rc.place, "outpost")
	assert_lt(RecycleDB.rate("outpost"), RecycleDB.rate("plant"))


# ---------------------------------------------------------------- 고로

func test_blast_furnace_pours_metal() -> void:
	await _go(0.0, -8.0, 2)
	assert_false(_use("lever"), "준비 전에는 못 돌림")
	assert_false(_use("hopper"), "원료가 있어야 함")
	assert_true(_use("breaker"), "관리동 차단기")
	player.inventory.from_dict({"slots": []})
	player.inventory.add_item("iron_ore", 40)
	player.inventory.add_item("charcoal", 20)
	assert_true(_use("hopper"))
	assert_eq(player.inventory.count_item("iron_ore"), 0, "원료를 씀")
	assert_true(_use("valve"), "송풍 밸브")
	sp.enabled = true
	assert_true(_use("lever"), "점화")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	for i in 90:
		player.stats.health = 100.0
		await physics_frames(1)
	assert_gt(sp.active_count(), 2, "소리에 좀비가 몰려옴")
	sp.enabled = false
	for z in sp.get_active():
		z.deactivate()
	sys.state_of(ID)["left"] = 0.1
	await physics_frames(12)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	assert_eq(sys.yield_left(ID), 60)
	var saved: Dictionary = JSON.parse_string(JSON.stringify(sys.save_state()))
	sys.reset_state()
	assert_eq(sys.yield_left(ID), 0)
	sys.load_state(saved)
	assert_eq(sys.yield_left(ID), 60, "불러와도 남아 있음")
	assert_true(_device("tray").get_interaction_prompt().contains("60"), "통의 글")
	assert_true(_use("tray"))
	assert_eq(player.inventory.count_item("metal_plate"), 60)
	assert_eq(sys.yield_left(ID), 0)
	# 식으면 원료와 밸브는 다시, 차단기는 그대로
	sys.state_of(ID)["until"] = 0.0
	await physics_frames(130)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	assert_true(sys.has_step(ID, "breaker"))
	assert_false(sys.has_step(ID, "charge"))
