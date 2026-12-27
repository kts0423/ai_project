## v0.82 다시 찾아갈 까닭: 상자 다시 채움, 보안 창고와 카드, 시설 사건, 보급품 투하와 신호 연막탄, 배낭, 쓰러진 자리의 가방.
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var notes: Array[String] = []


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	notes.clear()
	EventBus.notification.connect(_on_note)
	await physics_frames(3)


func after_each() -> void:
	EventBus.notification.disconnect(_on_note)


func _on_note(t: String) -> void:
	notes.append(t)


func _noted(part: String) -> bool:
	return notes.any(func(n: String) -> bool: return n.contains(part))


func _box(id: String, kind := "crate", at := Vector3(2, 0, 0)) -> LootContainer:
	var lc := LootContainer.new()
	lc.node_id = id
	lc.kind = kind
	lc.loot_seed = 5
	lc.position = at
	arena.add_child(lc)
	return lc


func _node(n: Node) -> Node:
	arena.add_child(n)
	return n


# ---------------------------------------------------------------- 다시 채움

func test_site_names() -> void:
	for e: Array in [["f_military_b3_2", "f_military"], ["f_research_lab_u1_4", "f_research_lab"], ["p_gas_station2_b0_1", "p_gas_station2"], ["p_cave_big1_box3", "p_cave_big1"],
			["m_city_u0_2", "m_city"], ["m_r12_3", "m_r12"], ["f_military_v2", ""], ["t0_l3_b1", ""], ["flotsam_1,2,0", ""], ["drop_1", ""]]:
		assert_eq(Restock.site_of(e[0]), e[1], e[0])


func test_every_site_box_is_known() -> void:
	var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], {}, TerrainGen.LATEST_WORLD, 7)
	for f: Dictionary in g.atlas.facilities() + g.atlas.places():
		var i := 0
		for b: Dictionary in f["def"]["buildings"]:
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "%s_b%d_" % [f["id"], i], Transform3D())["containers"]:
				assert_eq(Restock.site_of(c["id"]), f["id"], c["id"])
			i += 1


func test_refill_after_days() -> void:
	var rs := _node(Restock.new()) as Restock
	WorldTime.day = 1
	var b := _box("f_military_b1_1", "security_desk")  # 늘 카드가 들어 있어 꼭 다시 찬다
	b.ensure_rolled()
	b.set_items([])
	assert_true(b.is_empty_looted())
	WorldTime.day = 5
	rs._left = 0.0
	await physics_frames(2)
	assert_eq(rs.round_of("f_military"), 0, "아직 날이 안 됨")
	WorldTime.day = 7
	rs._left = 0.0
	await physics_frames(2)
	assert_eq(rs.round_of("f_military"), 0, "곁에 있으면 차지 않음")
	player.global_position = Vector3(300, 0, 0)
	rs._left = 0.0
	await physics_frames(2)
	assert_eq(rs.round_of("f_military"), 1)
	assert_false(b.searched, "다시 참")
	assert_true(rs.is_fresh("f_military"))
	b.ensure_rolled()
	assert_eq(b.round_no, 1)
	assert_true(b.items.any(func(e: Dictionary) -> bool: return e["item"] == "lab_keycard"))
	assert_false(rs.is_fresh("f_military"), "다시 뒤지면 날을 센다")


func test_unloaded_box_refills_from_save() -> void:
	var rs := _node(Restock.new()) as Restock
	rs.sites["f_military"] = {"round": 2, "since": -1.0, "open": {}}
	var full := 0
	for i in 200:
		var st := {"searched": true, "items": [], "round": 1}
		var b := _box("f_military_b1_%d" % i)
		b.load_state(st)
		full += 0 if b.searched else 1
		b.free()
	assert_true(full > 115 and full < 165, "시설 상자의 약 70%%가 다시 참: %d/200" % full)
	var same := _box("f_military_b1_1")
	same.load_state({"searched": true, "items": [], "round": 2})
	assert_true(same.searched, "이번에 뒤진 상자는 그대로")


func test_old_save_starts_counting() -> void:
	var rs := _node(Restock.new()) as Restock
	WorldTime.day = 20
	_box("p_farm1_b0_1").load_state({"searched": true, "items": []})
	assert_almost(float(rs.sites["p_farm1"]["since"]), FacilitySystem.now_days(), 0.01)
	_box("t1_l2_b3").load_state({"searched": true, "items": []})
	assert_eq(rs.sites.size(), 1, "마을 집은 세지 않음")


func test_restock_save() -> void:
	var rs := _node(Restock.new()) as Restock
	rs.open_vault("f_city", "control")
	rs.refill("p_farm1")
	var data: Dictionary = JSON.parse_string(JSON.stringify(rs.save_state()))
	rs.reset_state()
	assert_true(rs.sites.is_empty())
	rs.load_state(data)
	assert_true(rs.is_vault_open("f_city", "control"))
	assert_eq(rs.round_of("p_farm1"), 1)
	rs.refill("f_city")
	assert_false(rs.is_vault_open("f_city", "control"), "다시 차면 잠김")


# ---------------------------------------------------------------- 보안 창고

func _door(tier: String) -> SecureDoor:
	var d := SecureDoor.new()
	d.facility = "f_military"
	d.tier = tier
	d.position = Vector3(0, 0, -2)
	arena.add_child(d)
	return d


func test_door_takes_right_card() -> void:
	_node(Restock.new())
	var d := _door("admin")
	player.global_position = Vector3(0, 0, -0.6)
	await physics_frames(2)
	player.inventory.add_item("keycard_guard", 1)
	assert_false(GameCommands.sites.request_open_vault(player, d))
	assert_true(_noted("관리 출입 카드"))
	player.inventory.add_item("keycard_admin", 1)
	assert_true(GameCommands.sites.request_open_vault(player, d))
	assert_eq(player.inventory.count_item("keycard_admin"), 0, "한 장 씀")
	assert_eq(player.inventory.count_item("keycard_guard"), 1)
	await physics_frames(120)
	assert_true(d.is_open())
	assert_true(d._shape.disabled, "지나갈 수 있음")
	Restock.find(arena.get_tree()).refill("f_military")
	await physics_frames(120)
	assert_true(d.is_open(), "앞에 서 있으면 닫지 않음")
	player.global_position = Vector3(0, 0, 40)
	await physics_frames(120)
	assert_false(d._shape.disabled, "떠나면 잠김")


func test_door_opens_from_inside() -> void:
	_node(Restock.new())
	var d := _door("control")
	player.global_position = Vector3(0, 0, -3.4)
	await physics_frames(2)
	assert_true(GameCommands.sites.request_open_vault(player, d))
	await physics_frames(120)
	assert_true(d.is_open())


func test_vault_rooms() -> void:
	var found := {}
	var defs := DataFiles.load_dict(FacilityGen.DATA_PATH)
	for id: String in defs:
		for b: Dictionary in defs[id]["buildings"] if not id.begins_with("_") else []:
			if SecureShapes.TIERS.has(b["type"]):
				found[id] = SecureShapes.TIERS[b["type"]]
	assert_eq(found, {"military": "admin", "power_plant": "guard", "research_lab": "admin", "city": "control", "industrial": "guard", "strip_mine": "admin", "chem_plant": "control"})
	# 카드 사슬: 경비 방에는 관리 카드, 관리 방에는 통제 카드가 늘 있다
	for e: Array in [["secure_guard", "keycard_admin"], ["secure_admin", "keycard_control"]]:
		var got := {}
		for c: Dictionary in FacilityShapes.build(e[0], 3, "x_", Transform3D())["containers"]:
			for i: Dictionary in LootDB.roll_for_container(c["kind"], c["seed"]):
				got[i["item"]] = true
		assert_true(got.has(e[1]), "%s 안의 %s" % e)


# ---------------------------------------------------------------- 시설 사건

func _event(kind: String) -> SiteEvents:
	var ev := _node(SiteEvents.new()) as SiteEvents
	ev.count = 1
	ev.now = {"kind": kind, "facility": "f_military", "at": [0.0, 0.0, -2.0], "until": 99.0, "left": -1.0, "state": {}}
	return ev


func test_locked_crate() -> void:
	var ev := _event("cargo")
	ev.set_physics_process(false)
	ev._place_box()
	var b := ev._box as LockedCrate
	player.global_position = Vector3(0, 0, 0)
	await physics_frames(2)
	assert_true(b.is_locked())
	b.interact(player)
	assert_eq(float(ev.now["left"]), 70.0)
	assert_eq(GameCommands.gather.request_loot(player, b), 0, "잠긴 동안은 못 꺼냄")
	for i in 70:
		ev._run_lock(1.0)
	assert_false(b.is_locked())
	assert_true(_noted("잠금이 풀렸습니다"))
	assert_gt(float(GameCommands.gather.request_loot(player, b)), 0.0)
	var data: Dictionary = JSON.parse_string(JSON.stringify(ev.save_state()))
	ev.load_state(data)
	assert_eq(ev.now["kind"], "cargo")
	assert_true(bool(ev.now["state"]["searched"]))


func test_blackout_opens_vault() -> void:
	_node(Restock.new())
	var d := _door("control")
	assert_false(d.is_unlocked())
	var ev := _event("blackout")
	ev.set_physics_process(false)
	EventBus.vault_changed.emit("f_military")
	assert_true(d.is_unlocked())
	ev.end()
	assert_false(d.is_unlocked())
	assert_almost(ev.next_at, FacilitySystem.now_days() + 2.0, 0.01)


func test_event_picks_far_facility() -> void:
	var ev := _node(SiteEvents.new()) as SiteEvents
	ev.set_physics_process(false)
	var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], {}, TerrainGen.LATEST_WORLD, 7)
	var kinds := {}
	for i in 30:
		assert_true(ev.begin(g, Vector3.ZERO))
		kinds[ev.now["kind"]] = true
		assert_gt(Vector2(ev.at().x, ev.at().z).length(), 100.0)
		var f := g.atlas.facility_at(ev.at().x, ev.at().z)
		assert_eq(f.get("id", ""), ev.now["facility"])
		var s: Dictionary = ev.extra_sites()[0]
		assert_eq(ScientistSystem.make_post(s, 0)["pos"].y if not (s["def"]["guards"] as Array).is_empty() else float(f["pad_h"]), float(f["pad_h"]))
		ev.end()
	assert_eq(kinds.size(), 3)


# ---------------------------------------------------------------- 보급품

func test_drop_timeline() -> void:
	var ad := _node(AirDrops.new()) as AirDrops
	ad.next_at = 999.0
	var d := ad.call_plane(Vector3(5, 0, 5))
	assert_eq(AirDrops.height_of(d), INF)
	assert_true(ad.extra_sites().is_empty(), "떨어지기 전에는 지키는 이가 없음")
	d["t"] = 15.0
	assert_almost(AirDrops.height_of(d), 140.0, 0.01)
	assert_almost(Vector2(AirDrops.plane_position(d).x, AirDrops.plane_position(d).z).distance_to(Vector2(5, 5)), 0.0, 0.01, "바로 위에서 떨어뜨림")
	assert_eq(ad.extra_sites().size(), 1)
	d["t"] = 38.0
	await physics_frames(60)
	assert_true(AirDrops.is_landed(d))
	assert_true(_noted("땅에 닿았습니다"))
	var box: LootContainer = ad._looks[1]["box"]
	assert_true(box != null)
	assert_eq(ad.map_markers().size(), 1)
	player.global_position = Vector3(5, 0, 7)
	await physics_frames(2)
	assert_gt(float(GameCommands.gather.request_loot(player, box)), 0.0)
	var data: Dictionary = JSON.parse_string(JSON.stringify(ad.save_state()))
	ad.load_state(data)
	assert_eq(ad.drops.size(), 1)
	assert_true(bool(ad.drops[0]["state"]["searched"]))
	ad.drops[0]["until"] = 0.0
	player.global_position = Vector3(200, 0, 0)
	ad._left = 0.0
	await physics_frames(2)
	assert_true(ad.drops.is_empty(), "멀어지면 치움")


func test_smoke_calls_plane() -> void:
	var ad := _node(AirDrops.new()) as AirDrops
	ad.next_at = 999.0
	player.inventory.add_item("signal_smoke", 1)
	player.set_equipped("signal_smoke")
	var s := GameCommands.combat.request_throw(player) as SmokeSignal
	assert_true(s != null)
	assert_eq(player.inventory.count_item("signal_smoke"), 0)
	s.fuse_left = 0.05
	await physics_frames(10)
	assert_eq(ad.drops.size(), 1)
	assert_true(bool(ad.drops[0]["called"]))
	assert_true(ad.extra_sites().is_empty(), "부른 상자는 지키는 이 대신 좀비가 몰려옴")
	assert_true(is_instance_valid(s), "연기가 한동안 남음")


func test_smoke_needs_open_sky() -> void:
	var ad := _node(AirDrops.new()) as AirDrops
	ad.next_at = 999.0
	var roof := FacilityNodes.solid(Vector3(20, 0.3, 20), Vector3(0, 4, 0), 1)
	arena.add_child(roof)
	await physics_frames(2)
	var s := ThrownBomb.throw(arena, "signal_smoke", Vector3(0, 0.5, 0), Vector3.ZERO, player)
	s.fuse_left = 0.05
	await physics_frames(10)
	assert_true(ad.drops.is_empty())
	assert_true(_noted("하늘이 막힌"))


# ---------------------------------------------------------------- 배낭

func test_packs_add_slots() -> void:
	var inv := player.inventory
	assert_eq(inv.slot_count, 24)
	inv.add_item("pack_hiker", 1)
	assert_true(GameCommands.items.request_wear(player, inv.first_slot_of("pack_hiker")))
	assert_eq(inv.slot_count, 36)
	assert_eq(inv.count_item("pack_hiker"), 0)
	for i in 35:
		inv.slots[i] = {"id": "wood", "count": 1}
	inv.slots[35] = {"id": "pack_army", "count": 1, "dur": 100}
	assert_true(GameCommands.items.request_wear(player, 35), "가득 차도 더 큰 것으로 바꿔 멤")
	assert_eq(inv.slot_count, 42)
	assert_eq(inv.count_item("pack_hiker"), 1)
	assert_false(GameCommands.items.request_take_off(player, "back"), "넘치면 못 벗음")
	inv.slots[36] = {"id": "stone", "count": 1}
	inv.slots[37] = {"id": "stone", "count": 1}
	assert_false(GameCommands.items.request_wear(player, inv.first_slot_of("pack_hiker")), "더 작은 것으로도 못 바꿈")
	inv.slots[36] = null
	inv.slots[37] = null
	for i in range(10, 35):
		inv.slots[i] = null
	inv.slots[40] = {"id": "stone", "count": 7}
	assert_true(GameCommands.items.request_take_off(player, "back"))
	assert_eq(inv.slot_count, 24)
	assert_eq(inv.count_item("stone"), 7, "뒤 칸의 물건은 앞으로 옮겨 감")
	assert_eq(inv.count_item("wood"), 10)
	assert_eq(inv.count_item("pack_army"), 1)


func test_pack_survives_save() -> void:
	player.gear.put_on({"id": "pack_army"})
	player.inventory.slots[41] = {"id": "stone", "count": 3}
	var data: Dictionary = JSON.parse_string(JSON.stringify(player.save_state()))
	player.gear.take_off("back")
	player.load_state(data)
	assert_eq(player.inventory.slot_count, 42)
	assert_eq(player.inventory.get_slot(41)["count"], 3)
	data.erase("gear")
	data["inventory"] = {"slot_count": 24, "slots": [{"id": "wood", "count": 5}]}
	player.load_state(data)
	assert_eq(player.inventory.slot_count, 24)
	assert_eq(player.inventory.count_item("wood"), 5)


# ---------------------------------------------------------------- 쓰러진 자리의 가방

func test_keep_items_by_default() -> void:
	var db := _node(DeathBags.new()) as DeathBags
	player.inventory.add_item("wood", 5)
	player.stats.take_damage(9999.0)
	await physics_frames(2)
	assert_eq(player.inventory.count_item("wood"), 5)
	assert_true(db.bags().is_empty())


func test_drop_and_take_back() -> void:
	var db := _node(DeathBags.new()) as DeathBags
	db.drop_on_death = true
	player.gear.put_on({"id": "pack_small"})
	player.inventory.add_item("wood", 5)
	player.inventory.add_item("knife", 1, [7])
	player.set_equipped("knife")
	player.global_position = Vector3(3, 0.5, 3)
	player.stats.take_damage(9999.0)
	await physics_frames(2)
	assert_true(player.inventory.is_empty())
	assert_eq(player.equipped_id, "")
	assert_eq(player.gear.worn_id("back"), "pack_small", "입은 것은 그대로")
	assert_eq(db.bags().size(), 1)
	var data: Dictionary = JSON.parse_string(JSON.stringify(db.save_state()))
	db.load_state(data)
	assert_true(db.drop_on_death)
	var bag := db.bags()[0]
	assert_lt(absf(bag.position.y), 0.2, "땅 위에")
	assert_eq(db.map_markers().size(), 1)
	player.waking.respawn_after_death()
	player.global_position = bag.position + Vector3(0, 0, 1)
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_take_bag(player, bag), 2)
	assert_eq(player.inventory.count_item("wood"), 5)
	assert_eq(player.inventory.get_durability(player.inventory.first_slot_of("knife")), 7)
	assert_true(db.bags().is_empty())


func test_bag_keeps_what_does_not_fit() -> void:
	var db := _node(DeathBags.new()) as DeathBags
	for i in 24:
		player.inventory.slots[i] = {"id": "knife", "count": 1, "dur": 9}
	var bag := db.drop(player.inventory, player.global_position + Vector3(0, 0, -1))
	for i in 20:
		player.inventory.slots[i] = {"id": "wood", "count": 1}
	await physics_frames(2)
	assert_eq(GameCommands.gather.request_take_bag(player, bag), 4)
	assert_eq(bag.items.size(), 20)
	assert_eq(db.bags().size(), 1)


func test_new_game_rule() -> void:
	var p := NewGamePanel.new()
	arena.add_child(p)
	assert_false(p.drop_on_death(), "기본은 지니고 일어남")
	p.death_rule.select(1)
	assert_true(p.drop_on_death())
