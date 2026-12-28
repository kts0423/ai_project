## v0.20: 마을 생존자(물물교환·방어 사격).
extends TestCase

const SLOT := "unit_test_survivors"
const X0 := Vector2i(0, 0)

var cfg: Dictionary
var g: TerrainGen
var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var made: Array = []


func test_every_town_has_a_clean_water_pump() -> void:
	var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], DataFiles.load_dict("res://data/buildings.json"), TerrainGen.LATEST_WORLD, 42)
	var n := 0
	for t: Dictionary in g.atlas.all_towns():
		if not t["lots"].any(func(l: Dictionary) -> bool: return l["type"] != "yard"):
			continue
		var w: Dictionary = t["pump"]
		assert_false(w.is_empty(), "%s 펌프" % t["id"])
		if not (t["survivor"] as Dictionary).is_empty():
			assert_gt((w["pos"] as Vector2).distance_to(t["survivor"]["pos"]), 1.4, "생존자와 떨어짐")
		var cs := g.chunk_size
		var cx := floori(w["pos"].x / cs)
		var cz := floori(w["pos"].y / cs)
		assert_eq(TownGen.chunk_extras(g, cx, cz)["pumps"].size() > 0, true, "청크에 세움")
		n += 1
	assert_gt(n, 5)
	var s := SurvivalStats.new()
	s.thirst = 20.0
	for i in 50:
		s.thirst = 20.0
		s.apply_effects(s.cfg["pump_water"])
		assert_false(s.last_upset, "배탈 없음")
	assert_almost(s.thirst, 50.0, 0.01)


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	g = TerrainGen.new(cfg, {}, 2)
	WorldTime.day = 1
	WorldTime.set_hour(12.0)


func after_each() -> void:
	for n: Node in made:
		if is_instance_valid(n):
			n.free()
	made.clear()
	if is_instance_valid(arena):
		arena.free()
	SaveSystem.delete_save(SLOT)
	WorldTime.day = 1
	WorldTime.set_hour(12.0)


func _arena(extra: Array = [], size := 60.0) -> void:
	var a := TestHelpers.make_nav_arena(self, extra, size)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	await physics_frames(10)


## 역할을 정해 세운 생존자(-Z 앞이 face 쪽).
func _survivor(role: String, pos: Vector3, face := Vector2(0, 1), character := "matt", parent: Node = null) -> Survivor:
	var s := Survivor.new()
	s.setup("test_%d" % made.size(), 12345 + made.size(), face)
	s.role = role
	s.character = character
	s.position = pos
	(parent if parent != null else (arena if is_instance_valid(arena) else self)).add_child(s)
	made.append(s)
	return s


func _inv(items: Dictionary) -> Inventory:
	var inv := Inventory.new(24, ItemDB)
	for id: String in items:
		inv.add_item(id, int(items[id]))
	return inv


func test_data_valid_and_pick_covers_roles() -> void:
	assert_true(SurvivorDB.validate().is_empty(), ", ".join(SurvivorDB.validate()))
	assert_eq(SurvivorDB.characters(), ["lis", "matt", "sam", "shaun"])
	assert_eq(SurvivorDB.roles(), ["mechanic", "medic", "trader"])
	var seen_roles := {}
	var seen_chars := {}
	for i in 60:
		var p := SurvivorDB.pick(i * 7919 + 3)
		seen_roles[p["role"]] = true
		seen_chars[p["character"]] = true
		assert_eq(SurvivorDB.pick(i * 7919 + 3), p, "같은 씨앗 = 같은 사람")
	assert_eq(seen_roles.size(), 3, "역할 셋 모두 나옴")
	for sd in [1, 22, 333, 4444, 55555, 666666]:
		var sv := Survivor.new()
		sv.setup("pick_%d" % sd, sd, Vector2(0, 1))
		assert_eq({"character": sv.character, "role": sv.role}, SurvivorDB.pick(sd), "세울 때 씨앗으로 고름 %d" % sd)
		sv.free()
	assert_eq(seen_chars.size(), 4, "모델 넷 모두 나옴")
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(ledger.contains("assets/models/people/"), "사람 모델이 에셋 장부에 기록됨")
	assert_true(FileAccess.file_exists("res://assets/models/people/License.txt"), "원본 라이선스 파일 함께 둠")
	# 잘못된 데이터는 잡아낸다
	var good := SurvivorDB.cfg()
	var bad := good.duplicate(true)
	bad["roles"]["trader"]["offers"][0]["get"] = {"no_such_item": 1}
	bad["roles"]["medic"]["offers"][0]["stock"] = 0
	SurvivorDB._cfg = bad
	var errs := SurvivorDB.validate()
	SurvivorDB._cfg = good
	assert_eq(errs.size(), 2, "모르는 아이템·횟수 0: %s" % [errs])


func test_models_keep_one_pistol_and_have_actions() -> void:
	for id: String in SurvivorDB.characters():
		var m := ModelLibrary.make_survivor_model(id)
		assert_false(m.is_empty(), "모델 " + id)
		if m.is_empty():
			continue
		var root: Node3D = m["root"]
		var visible_meshes: Array = []
		for n in root.find_children("*", "MeshInstance3D", true, false):
			if (n as MeshInstance3D).visible and n != m["hair"]:
				visible_meshes.append(n.name)
		assert_eq(visible_meshes.size(), 1 + ModelLibrary.held_parts("pistol").size(), "%s: 몸 + 권총만 보임 %s" % [id, visible_meshes])
		assert_true(m["weapon"] != null and (m["weapon"] as Node).name == "pistol", id + " 권총")
		var anims: Dictionary = m["anims"]
		for action in ["idle", "wave", "yes", "no"]:
			assert_true((m["player"] as AnimationPlayer).has_animation(str(anims.get(action))), "%s 동작 %s" % [id, action])
		var ap: AnimationPlayer = m["player"]
		assert_eq(ap.get_animation(anims["idle"]).loop_mode, Animation.LOOP_LINEAR, "서기 반복")
		assert_eq(ap.get_animation(anims["wave"]).loop_mode, Animation.LOOP_NONE, "손 흔들기는 한 번")
		var body: MeshInstance3D = m["mesh"]
		var h: float = body.get_aabb().size.y * root.scale.y
		assert_almost(h, float(SurvivorDB.character(id)["height"]), 0.02, id + " 키")
		root.free()


func test_first_town_always_has_survivor_on_front_yard() -> void:
	var town := g.atlas.town(X0, 0)
	assert_false(town.is_empty(), "첫 마을")
	var s: Dictionary = town.get("survivor", {})
	assert_false(s.is_empty(), "첫 마을에는 언제나 생존자")
	assert_eq(s["key"], "t0_0_0_s")
	var lot: Dictionary = {}
	for l: Dictionary in town["lots"]:
		if l["key"] == s["lot"]:
			lot = l
	assert_false(lot.is_empty(), "서 있는 필지")
	assert_true(lot["type"] in ["house", "store", "garage"], "건물 필지: " + str(lot["type"]))
	# 필지 기준: 앞벽에서 1m 앞(평평한 바닥 위), 문(가운데 1.6m) 옆
	var c: Vector2 = lot["center"]
	var cs: Vector2 = lot["cs"]
	var rel: Vector2 = s["pos"] - c
	var lx := rel.dot(Vector2(cs.x, -cs.y))
	var lz := rel.dot(Vector2(cs.y, cs.x))
	var lh: Vector2 = lot["lhalf"]
	assert_almost(lz, lh.y + 1.0, 0.01, "앞마당")
	assert_gt(absf(lx), 1.2, "문을 막지 않음")
	var sp: Vector2 = s["pos"]
	assert_almost(g.height(sp.x, sp.y), float(lot["pad_h"]), 0.05, "평평한 바닥 높이")
	var rn := g.roads
	assert_gt(rn.distance(X0, sp.x, sp.y), rn.half_width + rn.shoulder, "도로·길가 밖")
	var face: Vector2 = s["face"]
	assert_gt(face.normalized().dot((rn.point(X0, float(lot["t"])) - sp).normalized()), 0.95, "도로 쪽을 봄")
	var again := TerrainGen.new(cfg, {}, 2).atlas.town(X0, 0)
	assert_eq(again["survivor"], s, "같은 월드 = 같은 자리")


func test_survivor_chance_and_town_layout_unchanged() -> void:
	var cfg_off := cfg.duplicate(true)
	cfg_off["roads"]["town"].erase("survivor")
	var g_off := TerrainGen.new(cfg_off, {}, 2)
	var towns := 0
	var with := 0
	for axis in 2:
		for k in range(-8, 9):
			for cell in range(-8, 9):
				var t := g.atlas.town(Vector2i(axis, k), cell)
				if t.is_empty():
					continue
				towns += 1
				var t_off := g_off.atlas.town(Vector2i(axis, k), cell)
				assert_eq(t["lots"], t_off["lots"], "생존자 때문에 필지가 바뀌지 않음 " + str(t["id"]))
				assert_eq(t["props"], t_off["props"], "소품 그대로 " + str(t["id"]))
				assert_eq(t["vehicles"], t_off["vehicles"], "차량 그대로 " + str(t["id"]))
				assert_true(t_off.get("survivor", {}).is_empty(), "설정이 없으면 생존자 없음")
				if not t["survivor"].is_empty():
					with += 1
					for l: Dictionary in t["lots"]:
						if l["key"] == t["survivor"]["lot"]:
							assert_true(l["type"] in ["house", "store", "garage"], "건물 필지에만 " + str(l["type"]))
	print("    [생존자] 마을 %d곳 중 %d곳 (설정 확률 0.8)" % [towns, with])
	assert_gt(towns, 80, "시험할 마을 수(작은 표본은 우연히 전부 나올 수 있음)")
	assert_gt(float(with) / towns, 0.6)
	assert_lt(float(with) / towns, 0.97)
	# 확률 0이어도 첫 마을에는 있다
	var cfg_zero := cfg.duplicate(true)
	cfg_zero["roads"]["town"]["survivor"]["chance"] = 0.0
	var g_zero := TerrainGen.new(cfg_zero, {}, 2)
	assert_false(g_zero.atlas.town(X0, 0)["survivor"].is_empty(), "첫 마을은 언제나")
	var others := 0
	for k in range(-3, 4):
		for cell in range(-3, 4):
			var t := g_zero.atlas.town(Vector2i(1, k), cell)
			if not t.is_empty() and not t["survivor"].is_empty():
				others += 1
	assert_eq(others, 0, "확률 0이면 다른 마을엔 없음")


func test_chunk_data_carries_survivor_in_owning_chunk() -> void:
	var s: Dictionary = g.atlas.town(X0, 0)["survivor"]
	var sp: Vector2 = s["pos"]
	var c := g.chunk_of(Vector3(sp.x, 0, sp.y))
	var data := ChunkBuilder.build_chunk(g, c.x, c.y)
	var list: Array = data["survivors"]
	assert_eq(list.size(), 1, "생존자가 선 청크")
	var o := g.chunk_origin(c.x, c.y)
	var d: Dictionary = list[0]
	assert_eq(d["key"], s["key"])
	var p: Vector3 = d["pos"]
	assert_almost(p.x + o.x, sp.x, 0.001)
	assert_almost(p.z + o.z, sp.y, 0.001)
	assert_almost(p.y, g.height(sp.x, sp.y), 0.001)
	# 좀비 길찾기가 생존자 자리를 돌아가게
	var src := TerrainChunk.nav_source(data, NavigationMesh.new(), g.chunk_size)
	var covered := false
	for ob: Dictionary in src.get_projected_obstructions():
		var pts := PackedVector2Array()
		var vs: PackedFloat32Array = ob["vertices"]  # x, y, z 차례
		for i in range(0, vs.size(), 3):
			pts.append(Vector2(vs[i], vs[i + 2]))
		if Geometry2D.is_point_in_polygon(Vector2(p.x, p.z), pts) and float(ob["elevation"]) <= p.y and float(ob["elevation"]) + float(ob["height"]) >= p.y + 1.5:
			covered = true
	assert_true(covered, "길찾기 장애물")
	var next := ChunkBuilder.build_chunk(g, c.x + 1, c.y)
	assert_true((next["survivors"] as Array).is_empty(), "옆 청크에는 없음(한 번만 세움)")
	var old := ChunkBuilder.build_chunk(TerrainGen.new(cfg, {}, 1), c.x, c.y)
	assert_true((old["survivors"] as Array).is_empty(), "도로 없는 예전 월드(판 1)에는 없음")


func test_trade_rules_stock_and_restock() -> void:
	var s := _survivor("trader", Vector3.ZERO)
	await process_frames(2)
	assert_eq(s.offers().size(), 8, "상인 교환 8가지(감자·비옷 포함)")
	var inv := _inv({"scrap_metal": 9})
	assert_eq(s.trade(inv, 0), "재료 부족", "산딸기 없음")
	assert_eq(inv.count_item("scrap_metal"), 9, "실패하면 그대로")
	assert_eq(s.trade(inv, 1), "", "고철 4 → 물병 1")
	assert_eq(inv.count_item("scrap_metal"), 5)
	assert_eq(inv.count_item("water_bottle"), 1)
	assert_eq(s.stock_left(1), 4, "오늘 남은 횟수")
	for i in 4:
		inv.add_item("scrap_metal", 4)
		assert_eq(s.trade(inv, 1), "")
	assert_eq(s.stock_left(1), 0)
	inv.add_item("scrap_metal", 4)
	assert_eq(s.trade(inv, 1), "오늘은 다 바꿈")
	WorldTime.day = 2
	WorldTime.set_hour(5.0)
	assert_eq(s.trade(inv, 1), "오늘은 다 바꿈", "다음 날 아침 6시 전에는 아직")
	WorldTime.set_hour(6.5)
	assert_eq(s.trade(inv, 1), "", "다음 날 6시가 지나면 다시 채움")
	assert_eq(s.stock_left(1), 4)
	assert_eq(int(s.state["day"]), 2)
	assert_eq(s.trade(inv, 9), "없는 교환")


func test_trade_with_two_inputs_and_full_inventory_rolls_back() -> void:
	var s := _survivor("medic", Vector3.ZERO)
	await process_frames(2)
	var inv := _inv({"water_bottle": 2, "canned_food": 2})
	assert_eq(s.trade(inv, 2), "", "물병 2 + 통조림 2 → 구급상자")
	assert_eq(inv.count_item("first_aid_kit"), 1)
	assert_eq(inv.count_item("water_bottle") + inv.count_item("canned_food"), 0)
	# 가방이 꽉 차서 받을 자리가 없으면 아무것도 바뀌지 않는다
	var full := Inventory.new(2, ItemDB)
	full.add_item("cloth", 4)
	full.add_item("stone", 50)
	var before := full.to_dict()
	assert_eq(s.trade(full, 0), "", "천을 다 내면 그 칸이 비어 붕대를 받음")
	full = Inventory.new(2, ItemDB)
	full.add_item("cloth", 30)
	full.add_item("stone", 50)
	before = full.to_dict()
	assert_eq(s.trade(full, 0), "가방이 가득 참")
	assert_eq(full.to_dict(), before, "되돌림")
	assert_eq(s.stock_left(0), 4, "실패한 교환은 횟수를 쓰지 않음")


func test_registry_keeps_state_and_fixes_old_saves() -> void:
	var reg := SurvivorRegistry.new()
	add_child(reg)
	made.append(reg)
	reg.load_state({"states": {"old_key": {"stock": [1], "day": 1, "met": true}, "junk": 5}})
	assert_false(reg.states.has("junk"), "깨진 항목은 버림")
	var s := Survivor.new()
	s.setup("old_key", 5, Vector2(0, 1))
	s.role = "trader"
	add_child(s)
	made.append(s)
	assert_eq((s.state["stock"] as Array).size(), s.offers().size(), "교환 수가 다른 예전 저장은 다시 채움")
	assert_true(bool(s.state["met"]), "만난 기록은 유지")
	assert_true(is_same(reg.state_of("old_key"), s.state), "저장소와 같은 상태")
	var fresh := Survivor.new()
	fresh.setup("new_key", 6, Vector2(0, 1))
	add_child(fresh)
	made.append(fresh)
	assert_true(is_same(reg.state_of("new_key"), fresh.state), "새 생존자는 저장소에 등록")
	assert_eq(reg.save_state()["states"]["new_key"]["stock"], fresh.state["stock"])


func test_talk_and_trade_commands_need_reach() -> void:
	await _arena()
	var s := _survivor("mechanic", Vector3(0, 0, -2.0))
	await physics_frames(5)
	var opened: Array = []
	var on_open := func(n: Node) -> void: opened.append(n)
	EventBus.survivor_opened.connect(on_open)
	var notes: Array = []
	var on_note := func(t: String) -> void: notes.append(t)
	EventBus.notification.connect(on_note)
	assert_true(GameCommands.people.request_talk(player, s), "손이 닿으면 말 걸기")
	assert_eq(opened, [s])
	assert_true(bool(s.state["met"]), "만남 기록")
	assert_true(notes.size() == 1 and str(notes[0]).contains(s.display_name()), "처음 만나면 알림")
	assert_true(GameCommands.people.request_talk(player, s))
	assert_eq(notes.size(), 1, "두 번째부터는 알림 없음")
	assert_false(GameCommands.people.request_trade(player, s, 0), "고철 없음")
	player.inventory.add_item("scrap_metal", 6)
	assert_true(GameCommands.people.request_trade(player, s, 0), "고철 6 → 철판 2")
	assert_eq(player.inventory.count_item("metal_plate"), 2)
	s.global_position = Vector3(0, 0, -9.0)
	assert_false(GameCommands.people.request_talk(player, s), "멀면 안 됨")
	player.inventory.add_item("scrap_metal", 6)
	assert_false(GameCommands.people.request_trade(player, s, 0), "멀면 교환 안 됨")
	EventBus.survivor_opened.disconnect(on_open)
	EventBus.notification.disconnect(on_note)
	assert_true(s.get_interaction_prompt().contains(s.display_name()))
	assert_true(s.collision_layer & 2 != 0, "상호작용 광선에 잡힘")
	assert_true(s.collision_layer & 1 != 0, "몸에 부딪힘")


func test_faces_player_and_waves_when_near() -> void:
	await _arena()
	player.global_position = Vector3(0, 0.3, 20.0)
	var s := _survivor("trader", Vector3(0, 0, 0), Vector2(1, 0))
	assert_almost(s.rotation.y, Survivor._yaw_of(Vector2(1, 0)), 0.001, "처음부터 도로 쪽")
	await physics_frames(20)
	assert_almost(s.rotation.y, Survivor._yaw_of(Vector2(1, 0)), 0.05, "멀면 처음 방향(도로 쪽)")
	assert_eq(s.current_action(), "idle")
	player.global_position = Vector3(0, 0.3, 4.0)
	await physics_frames(3)
	assert_eq(s.current_action(), "wave", "다가오면 손 흔들기")
	await physics_frames(60)
	assert_almost(s.rotation.y, Survivor._yaw_of(Vector2(0, 4)), 0.08, "가까우면 플레이어를 봄")
	await physics_frames(240)
	assert_eq(s.current_action(), "idle", "손 흔들기가 끝나면 서기로")
	player.global_position = Vector3(0, 0.3, 30.0)
	await physics_frames(60)
	assert_almost(s.rotation.y, Survivor._yaw_of(Vector2(1, 0)), 0.05, "멀어지면 다시 도로 쪽")


func test_defends_against_nearby_zombie_and_is_not_attacked() -> void:
	await _arena([], 80.0)
	player.global_position = Vector3(30, 0.3, 30)
	var s := _survivor("trader", Vector3(0, 0, 0))
	var z := spawner.spawn("walker", Vector3(0, 0.1, -10.0), 7)
	assert_true(z != null)
	z.go_investigate(s.global_position)
	var noises: Array = []
	var on_noise := func(pos: Vector3, r: float) -> void: noises.append(r)
	EventBus.noise_emitted.connect(on_noise)
	var t := 0
	var face_err := -1.0
	while t < 600 and not z.is_dead():
		await physics_frames(1)
		t += 1
		if s.shots == 1 and face_err < 0.0:
			face_err = s._facing_error(z.global_position)
	EventBus.noise_emitted.disconnect(on_noise)
	assert_gt(s.shots, 0, "가까운 좀비를 쏨")
	assert_true(face_err >= 0.0 and face_err < 0.4, "돌아선 뒤에 쏨 (오차 %.2f)" % face_err)
	assert_true(noises.size() >= s.shots and noises.max() >= 20.0, "총소리가 좀비를 부름")
	assert_true(z.is_dead(), "좀비가 쓰러짐 (%d프레임, %d발)" % [t, s.shots])
	assert_lt(s.shots, 6, "걸어오는 좀비 하나에 몇 발")
	assert_eq(player.stats.health, 100.0, "플레이어는 다치지 않음")


func test_no_shot_out_of_range_or_behind_wall() -> void:
	var wall := TestHelpers.make_box_body(Vector3(6, 4, 0.5), Vector3(0, 2, -4.0))
	await _arena([wall], 80.0)
	player.global_position = Vector3(30, 0.3, 30)
	var s := _survivor("trader", Vector3(0, 0, 0))
	var far := spawner.spawn("walker", Vector3(0, 0.1, 25.0), 8)
	var hidden := spawner.spawn("walker", Vector3(0, 0.1, -9.0), 9)
	far.set_physics_process(false)
	hidden.set_physics_process(false)
	await physics_frames(90)
	assert_eq(s.shots, 0, "사거리 밖·벽 뒤 좀비는 쏘지 않음")
	assert_true(s.find_target(14.0) == null)
	hidden.global_position = Vector3(6, 0.1, -6.0)
	hidden.health = 1000.0
	await physics_frames(60)
	assert_eq(s.shots, 1, "벽 옆으로 나오면 쏨, 다음 발까지 쉼")
	await physics_frames(40)
	assert_eq(s.shots, 2, "약 1.1초마다 한 발")


func test_holds_fire_when_player_in_line() -> void:
	await _arena([], 80.0)
	var s := _survivor("trader", Vector3(0, 0, 0))
	player.global_position = Vector3(0, 0.3, -4.0)
	var z := spawner.spawn("walker", Vector3(0, 0.1, -9.0), 10)
	z.set_physics_process(false)
	await physics_frames(90)
	assert_eq(s.shots, 0, "플레이어가 사선에 있으면 쏘지 않음")
	player.global_position = Vector3(4.0, 0.3, -2.0)
	await physics_frames(60)
	assert_gt(s.shots, 0, "비켜서면 쏨")
	assert_eq(player.stats.health, 100.0)


func test_open_world_survivor_state_survives_reload_and_save() -> void:
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	made.append(world)
	await physics_frames(20)
	var cm: ChunkManager = world.get_node("ChunkManager")
	var wp: Player = world.get_node("Player")
	wp.use_device_input = false
	var info: Dictionary = cm.gen.atlas.first_town()["survivor"]
	var sp: Vector2 = info["pos"]
	var at := Vector3(sp.x, cm.gen.height(sp.x, sp.y), sp.y)
	cm.load_around_now(at, 1)
	wp.global_position = at + Vector3(info["face"].x, 0, info["face"].y).normalized() * 2.0 + Vector3.UP * 0.2
	await physics_frames(10)
	var s := _find(info["key"])
	assert_true(s != null, "첫 마을 생존자가 서 있음")
	if s == null:
		return
	assert_lt(s.global_position.distance_to(at), 0.01)
	assert_eq({"character": s.character, "role": s.role}, SurvivorDB.pick(int(info["seed"])), "마을 씨앗으로 정한 사람")
	var need: Dictionary = s.offers()[0]["give"]
	for item: String in need:
		wp.inventory.add_item(item, int(need[item]))
	assert_true(GameCommands.people.request_talk(wp, s))
	var hud = world.get_node("HUD")
	assert_true(hud.machine_open, "교환 창 열림")
	assert_eq(hud.desk.shop_panel.rows.size(), s.offers().size(), "교환 줄 수")
	var greys := 0
	for i in s.offers().size():
		var can: bool = hud.desk.shop_panel.row_ok(i)
		assert_eq(can, s.trade_block(wp.inventory, i) == "", "할 수 없는 교환은 흐리게 %d" % i)
		if not can:
			greys += 1
	assert_gt(greys, 0, "재료가 모자란 줄이 있음")
	var idx := -1
	for i in s.offers().size():
		if s.trade_block(wp.inventory, i) == "":
			idx = i
			break
	assert_gt(idx, -1, "가진 재료로 할 수 있는 교환이 있음(역할 %s)" % s.role)
	if idx < 0:
		return
	var before := s.stock_left(idx)
	hud.desk.shop_panel.rows[idx].pressed.emit()
	assert_eq(s.stock_left(idx), before - 1, "창에서 고른 교환이 됨")
	wp.global_position = at + Vector3(10, 0.5, 0)
	await process_frames(30)
	assert_false(hud.machine_open, "멀어지면 교환 창 닫힘")
	assert_eq(SaveSystem.save_game(SLOT), OK)
	# 청크를 내렸다 올려도 상태 유지
	var c := cm.gen.chunk_of(at)
	cm.unload(c)
	assert_true(_find(info["key"]) == null)
	cm.load_around_now(at, 1)
	await physics_frames(2)
	s = _find(info["key"])
	assert_true(s != null and s.stock_left(idx) == before - 1, "다시 올라온 생존자도 남은 횟수 기억")
	# 더 바꾼 뒤 불러오면 저장 때로
	s.state["stock"][idx] = 0
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(2)
	s = _find(info["key"])
	assert_true(s != null and s.stock_left(idx) == before - 1, "불러오면 저장한 횟수")
	assert_true(s != null and bool(s.state["met"]), "만난 기록도 저장")
	# 생존자 기록이 없는 예전 저장(v0.19 이전)을 불러오면 지금 기록을 지운다
	var data := SaveSystem.build_save_data()
	(data["nodes"] as Dictionary).erase(SurvivorRegistry.PERSIST_KEY)
	assert_eq(SaveSystem.apply_save_data(data), OK)
	await physics_frames(2)
	s = _find(info["key"])
	assert_true(s != null and s.stock_left(idx) == int(s.offers()[idx]["stock"]), "예전 저장: 교환 횟수 처음대로")
	assert_true(s != null and not bool(s.state["met"]), "예전 저장: 아직 안 만남")


func _find(key: String) -> Survivor:
	for n in get_tree().get_nodes_in_group(Survivor.GROUP):
		if (n as Survivor).key == key and not n.is_queued_for_deletion():
			return n
	return null
