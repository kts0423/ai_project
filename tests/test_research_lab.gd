## v0.46: 연구시설과 지하 — 자리, 땅의 구멍, 걸어서 내려가기, 지하 길찾기·온도·물, 출입 카드부터 백신까지, 저장, 백신·손전등·실험체.
extends TestCase

const ID := "f_research_lab"
const SLOT := "unit_test_lab"
const B1 := -5.2
const B2 := -10.8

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
	SaveSystem.delete_save(SLOT)


static func _lab(g: TerrainGen) -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == "research_lab":
			return e
	return {}


func _go(x: float, z: float, y := 0.1, ring := 1) -> void:
	if world == null or not is_instance_valid(world):
		world = load("res://game/world/open_world.tscn").instantiate()
		sp = world.get_node("ZombieSpawner")
		sp.enabled = false
		sp.max_alive = 0
		add_child(world)
		player = world.get_node("Player")
		player.use_device_input = false
		cm = world.get_node("ChunkManager")
		sys = FacilitySystem.find(get_tree())
		f = _lab(cm.gen)
	var p := _at(x, z, y)
	cm.load_around_now(p, ring)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _at(x: float, z: float, y := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + y, w.y)


func _wait_nav() -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 25000:
		await get_tree().physics_frame
		if cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			return


func _device(kind: String) -> FacilityDevice:
	for n in world.find_children("*", "Node3D", true, false):
		if n is FacilityDevice and n.kind == kind:
			return n
	return null


func _use(kind: String) -> bool:
	var d := _device(kind)
	assert_true(d != null, "장치 " + kind)
	if d == null:
		return false
	var p := d.global_transform * Vector3(0, 0, 1.0)
	var low := float(f["pad_h"]) + (B1 if p.y > float(f["pad_h"]) - 8.0 else B2)
	player.global_position = Vector3(p.x, low + 0.05, p.z)
	player.velocity = Vector3.ZERO
	return GameCommands.sites.request_use_device(player, d)


## 시설 기준 점들을 차례로 걸어서 지난다. 못 가면 어디서 막혔는지 알린다.
func _walk(points: Array, tag: String) -> bool:
	for q: Array in points:
		var goal := _at(q[0], q[1])
		var reached := false
		for i in 1400:
			var to := goal - player.global_position
			to.y = 0.0
			if to.length() < 0.35:
				reached = true
				break
			player.rotation.y = atan2(-to.x, -to.z)
			player.move_input = Vector2(0, 1)
			await get_tree().physics_frame
		player.move_input = Vector2.ZERO
		if not reached:
			var w := player.global_position
			_fail("%s: %s로 가다 막힘 %s (높이 %.2f)" % [tag, q, FacilityGen.to_local(f, Vector2(w.x, w.z)), w.y - float(f["pad_h"])])
			return false
	return true


# ---------------------------------------------------------------- 자리와 데이터

func test_every_seed_gets_a_lab_and_keeps_older_worlds() -> void:
	assert_gt(TerrainGen.LATEST_WORLD, 5)
	for s: int in [20261217, 2, 9, 77, 5555, 31337]:
		var tag := "시드 %d: " % s
		var g6 := TerrainGen.new(cfg, {}, 6, s)
		var g5 := TerrainGen.new(cfg, {}, 5, s)
		var lab := _lab(g6)
		assert_false(lab.is_empty(), tag + "연구시설이 있음")
		if lab.is_empty():
			continue
		assert_eq(g5.atlas.facilities().size(), 2, tag + "판 5에는 군사시설과 발전소만")
		assert_eq(g6.atlas.facilities().size(), 3, tag + "판 6은 셋")
		for i in 2:
			assert_eq(g6.atlas.facilities()[i]["center"], g5.atlas.facilities()[i]["center"], tag + "먼저 있던 시설은 그대로")
			assert_false((lab["reach_rect"] as Rect2).intersects(g5.atlas.facilities()[i]["reach_rect"]), tag + "안 겹침")
		assert_gt(lab["pad_h"], g6.island.sea + 1.0, tag + "물 위")
		for i in 24:
			var w: Vector2 = g5.atlas.facilities()[0]["center"] + Vector2.from_angle(i) * (20.0 + i * 60.0)
			if not (lab["reach_rect"] as Rect2).has_point(w):
				assert_almost(g6.height(w.x, w.y), g5.height(w.x, w.y), 0.0001, tag + "다른 땅은 그대로")


func test_layout_data_is_valid() -> void:
	var g := TerrainGen.new(cfg)
	var lab := _lab(g)
	var def: Dictionary = lab["def"]
	var half: Vector2 = lab["lhalf"]
	assert_eq(g.area_name(lab["center"].x, lab["center"].y), "연구시설")
	var kinds := {}
	var devices := {}
	var shapes: Array = []
	for e: Dictionary in def["buildings"]:
		assert_true(FacilityGen.SIZES.has(e["type"]), "크기 정의 %s" % e["type"])
		var at := Vector2(e["pos"][0], e["pos"][1])
		var size: Vector2 = FacilityGen.SIZES[e["type"]]
		if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0:
			size = Vector2(size.y, size.x)
		assert_true(absf(at.x) + size.x <= half.x and absf(at.y) + size.y <= half.y, "%s 담장 안" % e["type"])
		shapes.append(FacilityShapes.build(e["type"], 7, "t_", Transform3D()))
	var levels: Array = def["underground"]["levels"]
	for i in levels.size():
		shapes.append(Underground.build_level(def, i, 7, "t_", Transform3D()))
	for data: Dictionary in shapes:
		assert_false((data["mesh"] as Dictionary).is_empty(), "모양이 있음")
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = int(kinds.get(c["kind"], 0)) + 1
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device":
				devices[n["device"]] = true
	for v: Array in def["vehicles"]:
		kinds[v[0]] = 1
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 %s" % k)
		if LootDB.has_container(k):
			assert_false(ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty(), "모델 %s" % k)
	for k: String in ["security_locker", "security_desk", "lab_cabinet", "specimen_freezer", "lab_crate", "lab_vault"]:
		assert_true(kinds.has(k), "%s가 놓임" % k)
	for d: String in ["card", "breaker", "sampler", "lever", "tray"]:
		assert_true(devices.has(d), "장치 " + d)
	for e: Array in def["props"]:
		assert_false(ModelLibrary.prop_parts(e[0]).is_empty(), "소품 %s" % e[0])
	# 주둔 자리: 땅 위는 담장 안, 지하는 어느 방 안
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 %s" % r[0])
		if r.size() < 4:
			assert_true(absf(r[1]) < half.x - 2.0 and absf(r[2]) < half.y - 2.0, "담장 안 %s" % [r])
			continue
		var inside := false
		for lv: Dictionary in levels:
			for room: Dictionary in lv["rooms"]:
				inside = inside or (is_equal_approx(lv["y"], r[3]) and Underground.to_rect(room["rect"]).grow(-0.8).has_point(Vector2(r[1], r[2])))
		assert_true(inside, "지하 자리는 방 안 %s" % [r])
	for w: Array in def["power"]["waves"]:
		for t: String in w[1]:
			assert_true(ZombieDB.types().has(t))
	for s: Dictionary in def["power"]["steps"]:
		for id: String in s.get("needs", {}):
			assert_true(ItemDB.has_item(id), "준비물 %s" % id)
	assert_true(ItemDB.has_item(def["power"]["yield"]["item"]))
	# 문은 모두 두 방(또는 한 방의 끝) 사이의 변에 걸친다
	for lv: Dictionary in levels:
		for d: Array in lv["doors"]:
			var n := 0
			for room: Dictionary in lv["rooms"]:
				n += int(Underground.to_rect(room["rect"]).grow(0.01).has_point(Vector2(d[0], d[1])))
			assert_eq(n, 2, "문 %s은 방 둘을 잇는다" % [d])
	for t: String in ["researcher", "subject"]:
		assert_eq(float(ZombieDB.get_type(t)["spawn_weight"]), 0.0, "%s는 시설에만" % t)


## 처음 온 사람도 시설 안에서 카드와 시료를 다 구할 수 있다(운과 상관없이).
func test_first_run_needs_are_always_there() -> void:
	var def: Dictionary = _lab(TerrainGen.new(cfg))["def"]
	var freezers := 0
	for i in 2:
		for c: Dictionary in Underground.build_level(def, i, 7, "t_", Transform3D())["containers"]:
			freezers += int(c["kind"] == "specimen_freezer" and float(c.get("chance", 1.0)) >= 1.0)
	assert_true(freezers >= 4, "언제나 있는 냉동고 %d대" % freezers)
	for s in 30:
		var desk := LootDB.roll_for_container("security_desk", s + 1)
		assert_true(desk.any(func(e: Dictionary) -> bool: return e["item"] == "lab_keycard"), "책상에 카드")
		var ice := LootDB.roll_for_container("specimen_freezer", s + 1)
		assert_true(ice.any(func(e: Dictionary) -> bool: return e["item"] == "tissue_sample"), "냉동고에 시료")
	var again := LootDB.roll_for_container("lab_vault", 5)
	assert_eq(again, LootDB.roll_for_container("lab_vault", 5), "같은 시드면 같은 내용")


# ---------------------------------------------------------------- 땅의 구멍과 지하

func test_ground_is_cut_only_at_the_hole() -> void:
	await _go(-4.0, -10.5, 0.1, 1)
	var space := cm.get_world_3d().direct_space_state
	var ray := func(x: float, z: float, from_y: float, to_y: float) -> float:
		var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(_at(x, z, from_y), _at(x, z, to_y), 1))
		return (hit["position"] as Vector3).y - float(f["pad_h"]) if not hit.is_empty() else -INF
	assert_lt(ray.call(-3.0, -13.5, 1.0, -9.0), -0.6, "구멍에서는 계단이 맞음")
	assert_almost(ray.call(5.0, 20.0, 1.0, -9.0), 0.0, 0.15, "마당은 땅")
	assert_almost(ray.call(-16.0, -14.0, -3.0, -9.0), B1, 0.08, "지하 1층 바닥")
	assert_almost(ray.call(-3.0, 0.0, -7.5, -14.0), B2, 0.08, "지하 2층 바닥")
	assert_almost(cm.gen.height(_at(-3.0, -13.5).x, _at(-3.0, -13.5).z), f["pad_h"], 0.05, "높이맵은 그대로")
	assert_true(cm.gen.atlas.basement_at(_at(-3.0, -13.5, 0.0)).is_empty(), "땅 위는 지하가 아님")
	assert_false(cm.gen.atlas.basement_at(_at(-3.0, -2.0, B2 + 1.0)).is_empty())
	assert_true(cm.gen.atlas.basement_at(_at(35.0, 26.0, B2 + 1.0)).is_empty(), "방이 없는 땅속은 지하가 아님")


## 정문 쪽 현관에서 지하 1층, 지하 2층 배양실까지 실제로 걸어 내려가고 다시 올라온다.
func test_walk_all_the_way_down_and_up() -> void:
	await _go(2.6, -13.5, 0.3, 1)
	sys.do_step(ID, "card")
	sys.do_step(ID, "breaker")
	for i in 400:
		await get_tree().physics_frame
	assert_lt(absf(player.global_position.y - float(f["pad_h"])), 0.5, "본관 1층에 서 있음")
	var down := [[1.0, -13.5], [-8.6, -13.5], [-13.5, -13.5], [-16.0, -12.0], [-16.0, -8.2], [19.0, -8.25], [21.5, -8.25], [21.5, 3.6], [21.5, 5.0], [5.0, 5.0], [-1.0, 3.6]]
	if not await _walk(down.slice(0, 3), "지하 1층으로"):
		return
	assert_almost(player.global_position.y - float(f["pad_h"]), B1, 0.15, "지하 1층")
	assert_true(player.senses.is_underground())
	if not await _walk(down.slice(3), "지하 2층으로"):
		return
	assert_almost(player.global_position.y - float(f["pad_h"]), B2, 0.15, "지하 2층")
	assert_eq(world.rescued_count, 0, "땅 위로 끌려가지 않음")
	assert_true(player.stats.health >= 99.0, "계단에서 다치지 않음")
	var up := down.duplicate()
	up.reverse()
	up.append([2.6, -13.5])
	if await _walk(up, "올라오기"):
		assert_lt(absf(player.global_position.y - float(f["pad_h"])), 0.5, "다시 땅 위")


func test_zombies_can_walk_between_floors() -> void:
	await _go(0.0, -6.0, 0.1, 2)
	await _wait_nav()
	var map := cm.get_world_3d().navigation_map
	var from := _at(0.0, 50.0)
	from.y = cm.gen.height(from.x, from.z)
	var spots: Array = [["로비", 0.0, -3.0, 0.0], ["보안실", 9.0, -4.5, 0.0], ["시료 접수실", -9.0, -4.5, 0.0], ["초소", 7.2, 35.6, 0.0], ["검문실", -15.0, -14.0, B1], ["격리실 앞", -10.0, -2.0, B2]]
	for lv: Dictionary in f["def"]["underground"]["levels"]:
		for d: Array in lv["doors"]:
			spots.append(["문 %s" % [d], d[0], d[1], float(lv["y"])])
	for r: Array in f["def"]["residents"]:
		if r.size() > 3:
			spots.append(["주둔 자리 %s" % [r], r[1], r[2], r[3]])
	for g: Array in f["def"]["power"]["gates"]:
		spots.append(["격리실 %s" % [g], g[0], g[2], g[1]])
	for e: Array in spots:
		var to := _at(e[1], e[2], e[3])
		var path := TestHelpers.floor_path(map, from, to)
		var off: float = path[path.size() - 1].distance_to(to) if path.size() > 0 else -1.0
		assert_true(path.size() > 1 and off < 1.3, "%s까지 닿음 (%.2f)" % [e[0], off])


func test_underground_ignores_weather_and_water() -> void:
	await _go(0.0, -8.2, B1 + 0.1, 1)
	WorldTime.set_hour(2.0)
	assert_almost(player.senses.local_temperature(), 14.0, 0.01, "한밤에도 같은 온도")
	await physics_frames(10)
	assert_almost(player.water.depth, 0.0, 0.001, "물에 잠기지 않음")
	assert_true(player.senses.is_sheltered())
	assert_almost(Underground.depth(cm.gen, player.global_position), 1.0, 0.01)
	assert_almost(Underground.depth(cm.gen, _at(0.0, 0.0, 0.0)), 0.0, 0.01)
	# 등은 전원을 켜야 들어온다
	var main := func(at: Vector3) -> bool: return FacilityLamp.is_lit(get_tree(), at + Vector3.UP)
	var room := _at(-3.6, -1.0, B1)
	assert_false(main.call(room), "비상 전원 전에는 어두움")
	sys.do_step(ID, "card")
	sys.do_step(ID, "breaker")
	await physics_frames(3)
	assert_true(main.call(room), "비상 전원을 켜면 밝음")


# ---------------------------------------------------------------- 백신

func test_card_power_samples_and_vaccine() -> void:
	await _go(-14.0, -11.6, B1 + 0.05, 1)
	var inv := player.inventory
	for id: String in ["lab_keycard", "tissue_sample", "vaccine"]:
		inv.remove_item(id, inv.count_item(id))
	var shutters: Array = world.find_children("*", "Node3D", true, false).filter(func(n: Node) -> bool: return n is FacilityShutter and n.facility == ID)
	assert_eq(shutters.size(), 3, "문 셋")
	var is_open := func(step: String) -> bool: return shutters.any(func(s: FacilityShutter) -> bool: return s.step == step and s.is_open())
	assert_false(_use("card"), "카드가 없으면 안 열림")
	inv.add_item("lab_keycard", 1)
	assert_true(_use("card"))
	assert_eq(inv.count_item("lab_keycard"), 0)
	assert_false(_use("lever"), "준비 전에는 시작 못 함")
	await physics_frames(340)
	assert_true(is_open.call("card"), "연구동 문이 열림")
	assert_false(is_open.call("breaker"))
	assert_true(_use("breaker"))
	inv.add_item("tissue_sample", 3)
	assert_false(_use("sampler"), "시료 3개로는 모자람")
	inv.add_item("tissue_sample", 2)
	assert_true(_use("sampler"))
	assert_eq(inv.count_item("tissue_sample"), 1)
	assert_false(_use("tray"), "아직 백신이 없음")
	assert_true(_use("lever"), "배양 시작")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	assert_false(sys.grid_on(), "섬 전력망과는 상관없음")
	sys.state_of(ID)["left"] = 0.05
	await physics_frames(10)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON)
	assert_false(sys.grid_on())
	assert_eq(sys.yield_left(ID), 3)
	# 저장하고 읽어도 남은 백신과 열린 문이 그대로
	assert_eq(SaveSystem.save_game(SLOT), OK)
	sys.reset_state()
	assert_eq(sys.yield_left(ID), 0)
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(5)
	assert_eq(sys.yield_left(ID), 3)
	assert_lt(player.global_position.y, float(f["pad_h"]) + B2 + 1.0, "지하에서 저장하면 지하에서 시작")
	assert_true(_use("tray"))
	assert_eq(inv.count_item("vaccine"), 3)
	assert_false(_use("tray"), "다 꺼냄")
	await physics_frames(340)
	shutters = world.find_children("*", "Node3D", true, false).filter(func(n: Node) -> bool: return n is FacilityShutter and n.facility == ID)
	assert_true(shutters.all(func(s: FacilityShutter) -> bool: return s.is_open()), "금고까지 모두 열림")
	# 사흘 뒤 식으면 시료부터 다시, 문과 금고는 그대로
	sys.state_of(ID)["until"] = 0.0
	await physics_frames(20)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF)
	assert_eq(sys.missing_steps(ID).size(), 1, "시료만 다시")
	assert_true(shutters.all(func(s: FacilityShutter) -> bool: return s._unlocked()), "문은 닫히지 않음")


func test_wave_comes_from_the_cells() -> void:
	await _go(-2.0, 3.0, B2 + 0.05, 1)
	await _wait_nav()
	sp.enabled = true
	sp.max_alive = 40
	for s: String in ["card", "breaker", "samples"]:
		sys.do_step(ID, s)
	var gates := sys.wave_gates(f, player.global_position)
	assert_gt(gates.size(), 1, "나올 격리실")
	for z: Zombie in sp.get_zombies() if sp.has_method("get_zombies") else []:
		z.queue_free()
	assert_true(sys.start_generator(ID))
	await physics_frames(130)
	var low := 0
	for z in get_tree().get_nodes_in_group("zombies"):
		if z is Zombie and (z as Zombie).global_position.y < float(f["pad_h"]) + B2 + 1.5:
			low += 1
	assert_true(low >= 5, "지하 2층에 나온 좀비 %d" % low)


# ---------------------------------------------------------------- 백신·손전등·실험체

func test_vaccine_cures_and_protects() -> void:
	var st := SurvivalStats.new()
	st.infect()
	st.infection = 60.0
	assert_true(st.apply_effects(ItemDB.get_use_effects("vaccine")))
	assert_eq(st.infection, 0.0, "바로 나음")
	assert_true(st.is_immune())
	assert_false(st.infect(), "물려도 감염되지 않음")
	assert_eq(st.infection, 0.0)
	var d: Dictionary = JSON.parse_string(JSON.stringify(st.to_dict()))
	var other := SurvivalStats.new()
	other.from_dict(d)
	assert_true(other.is_immune(), "저장해도 남음")
	other.from_dict({})
	assert_false(other.is_immune(), "예전 저장은 없음")
	st.immune_left = 0.5
	st.tick(1.0, false)
	assert_false(st.is_immune())
	assert_true(st.infect(), "효과가 끝나면 다시 걸림")


func test_flashlight_toggles_and_is_seen() -> void:
	await _go(0.0, 20.0, 0.1, 1)
	var fl := player.flashlight
	player.inventory.remove_item("flashlight", player.inventory.count_item("flashlight"))
	assert_false(fl.toggle(), "없으면 못 켬")
	player.inventory.add_item("flashlight", 1)
	assert_true(fl.toggle())
	assert_true(fl.visible and fl.on)
	for held: String in ["iron_pickaxe", "bow", "pistol", ""]:
		player.view_model.show_item(held)
		for n: Node in player.view_model.find_children("*", "VisualInstance3D", true, false):
			assert_eq((n as VisualInstance3D).layers & fl.light_cull_mask, 0, "손과 든 물건은 센 빛에 안 탐: %s %s" % [held, n.name])
	WorldTime.set_hour(12.0)
	assert_eq(fl.exposure(), 1.0, "낮에는 눈에 안 띔")
	WorldTime.set_hour(1.0)
	assert_gt(fl.exposure(), 1.0, "밤에는 눈에 띔")
	assert_true(player.save_state()["light"])
	player.inventory.remove_item("flashlight", 1)
	await get_tree().process_frame
	await get_tree().process_frame
	assert_false(fl.on, "버리면 꺼짐")
	assert_eq(InputSetup.key_text("toggle_light"), "F")


func test_subject_heals_unless_pressed() -> void:
	await _go(0.0, 24.0, 0.1, 1)
	sp.enabled = true
	sp.max_alive = 5
	var z := sp.spawn("subject", _at(3.0, 28.0, 0.1))
	assert_true(z != null)
	if z == null:
		return
	z.health = 100.0
	z.skills.on_hurt()
	for i in 20:
		z.skills.tick(0.1, null)
	assert_almost(z.health, 100.0, 0.01, "맞은 지 2초 동안은 그대로")
	for i in 40:
		z.skills.tick(0.1, null)
	assert_gt(z.health, 150.0, "3초 뒤부터 아문다")
	for i in 400:
		z.skills.tick(0.1, null)
	assert_eq(z.health, z.max_health, "가득 차면 멈춤")
