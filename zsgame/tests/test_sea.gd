## v0.90: 바다 — 화물선의 뱃길과 일정, 움직이는 배 위에서 서 있기·걷기·싸우기, 잠긴 상자와 지원 병력, 저장, 대형 시추대.
extends TestCase

const SLOT := "unit_test_sea"
const SEEDS := [20261217, 1, 7]

var world: Node3D
var player: Player
var cm: ChunkManager
var sea: SeaSystem
var ship: CargoShip


func before_each() -> void:
	ScientistSystem.allowed = true


func after_each() -> void:
	if is_instance_valid(world):
		world.free()
	world = null
	SaveSystem.delete_save(SLOT)


func _open() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	(world.get_node("Animals") as AnimalSystem).enabled = false
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	sea = SeaSystem.find(get_tree())


## 화물선을 부르고, 첫 멈춤에 닿기 before초 전의 배 갑판(spot, 배 기준)에 플레이어를 세운다.
func _aboard(before: float, spot := Vector3(0, ShipShapes.DECK, 23.0)) -> void:
	sea._seek(cm.gen, player.global_position)
	sea._wait_route()
	assert_true(sea._found[0] != null, "뱃길을 찾음")
	sea.launch(sea._found[0])
	sea.voyage["t"] = sea.route.leg_sec(sea.route.stops[0]) - before
	sea._raise(sea.ship_pose(cm.gen))
	ship = sea.ship
	player.global_position = ship.to_global(spot + Vector3.UP * 0.05)
	player.velocity = Vector3.ZERO
	cm.load_around_now(player.global_position, 1)
	await physics_frames(4)


func _local() -> Vector3:
	return ship.to_local(player.global_position)


func _guards() -> Array[Scientist]:
	var out: Array[Scientist] = []
	for s in ScientistSystem.find(get_tree()).active():
		if str(s.post["key"]).begins_with(sea.site_id()):
			out.append(s)
	return out


# ---------------------------------------------------------------- 자료와 뱃길

func test_data_is_valid() -> void:
	for part: String in ["ship", "platform"]:
		var c: Dictionary = SeaSystem.cfg()[part]["crate"]
		assert_true(LootDB.has_container(c["box"]), part + " 상자")
		var waves := {}
		var guards: Array = SeaSystem.cfg()["ship"]["guards"] if part == "ship" else PlaceGen.kinds()["sea_platform"]["guards"]
		for g: Dictionary in guards:
			assert_false(ScientistDB.get_type(g["type"]).is_empty(), str(g["type"]))
			assert_eq(int(g.get("wave", 0)) > 0, g.has("gate"), "지원 병력은 나오는 자리가 있음")
			waves[int(g.get("wave", 0))] = true
		assert_eq(waves.size(), (c["calls"] as Array).size() + 1, part + " 부르는 차례마다 병력이 있음")
		for sec: float in c["calls"]:
			assert_lt(sec, float(c["unlock_sec"]), "잠금이 풀리기 전에 부름")


func test_routes_stay_in_deep_water() -> void:
	var cfg: Dictionary = SeaSystem.cfg()["ship"]
	for s: int in SEEDS:
		var tag := "시드 %d: " % s
		var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], {}, TerrainGen.LATEST_WORLD, s)
		var avoid: Array = []
		for p: Dictionary in g.atlas.places():
			if str(p["def"].get("where", "")) in ["sea", "islet"]:
				avoid.append([p["center"], (p["lhalf"] as Vector2).length()])
		for k in 3:
			var here := g.island.center + Vector2.from_angle(TAU * k / 3.0) * 900.0
			var t0 := Time.get_ticks_msec()
			var r := ShipRoute.compute(g.island, cfg, here, avoid, k)
			assert_true(r != null, tag + "길이 있음")
			if r == null:
				continue
			assert_eq(r.stops.size(), int(cfg["stops"]), tag + "멈추는 곳 수")
			assert_true(r.total_sec() > 480.0 and r.total_sec() < 1500.0, tag + "걸리는 시간 %.0f초" % r.total_sec())
			var shallow := INF
			var near := INF
			var turn := 0.0
			for i in range(0, int(r.length()), 10):
				var xf := r.pose(i, g.island.sea)
				for q: Vector3 in [Vector3(7, 0, 0), Vector3(-7, 0, 0), Vector3(0, 0, 38), Vector3(0, 0, -41)]:
					var w := xf * q
					shallow = minf(shallow, g.water_depth(w.x, w.z))
				for e: Array in avoid:
					near = minf(near, Vector2(xf.origin.x, xf.origin.z).distance_to(e[0]) - float(e[1]))
				turn = maxf(turn, absf(wrapf(r.pose(i + 10, 0).basis.get_euler().y - xf.basis.get_euler().y, -PI, PI)))
			assert_gt(r.point(0.0).distance_to(here), 550.0, tag + "멀리서 나타남")
			assert_gt(shallow, 4.0, tag + "늘 배보다 깊은 물")
			assert_gt(near, 45.0, tag + "섬과 시추대를 비켜 감")
			assert_lt(rad_to_deg(turn), 9.0, tag + "10m에 도는 각")
			var again := ShipRoute.restore(cfg, JSON.parse_string(JSON.stringify(r.save())))
			for t: float in [40.0, 300.0, 700.0]:
				assert_lt(again.pose(again.when(t)["s"], 0.0).origin.distance_to(r.pose(r.when(t)["s"], 0.0).origin), 1.0, tag + "저장해도 같은 자리")


func test_timetable_is_smooth() -> void:
	var r := ShipRoute.new(SeaSystem.cfg()["ship"])
	r.points = PackedVector2Array([Vector2(0, 0), Vector2(500, 0), Vector2(1200, 0)])
	r.stops = [400.0, 430.0]
	var s := 0.0
	var halted := 0
	for i in int(r.total_sec() * 10.0):
		var w := r.when(i * 0.1)
		assert_true(float(w["s"]) >= s - 0.001 and float(w["s"]) - s <= r.speed * 0.1 + 0.01, "%.1f초에 튀지 않음" % (i * 0.1))
		s = w["s"]
		halted += int(int(w["stop"]) >= 0)
	assert_almost(halted * 0.1, r.stop_sec * 2.0, 0.3, "두 번 멈춤")
	assert_almost(s, 1200.0, 1.0)


## 판 18: 대형 시추대가 하나 더해지고, 판 17의 자리는 그대로다.
func test_world_18_adds_the_big_rig() -> void:
	for s: int in SEEDS:
		var tag := "시드 %d: " % s
		var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
		var g := TerrainGen.new(cfg, {}, 18, s)
		var old := {}
		for f: Dictionary in TerrainGen.new(cfg, {}, 17, s).atlas.places():
			old[f["id"]] = f["center"]
		var rigs := g.atlas.places().filter(func(f: Dictionary) -> bool: return f["kind"] == "sea_platform")
		assert_eq(rigs.size(), 1, tag + "하나")
		assert_false(old.keys().any(func(id: String) -> bool: return id.contains("sea_platform")), tag + "판 17에는 없음")
		for f: Dictionary in g.atlas.places():
			if f["kind"] != "sea_platform":
				assert_eq(f["center"], old.get(f["id"]), tag + f["id"] + " 그대로")
		if not rigs.is_empty():
			assert_almost(float(rigs[0]["pad_h"]) + SeaShapes.RIG_SEA, g.island.sea, 0.05, tag + "수면 높이")


# ---------------------------------------------------------------- 배 위에서

func test_player_and_guards_ride_the_deck() -> void:
	await _open()
	await _aboard(60.0)
	var at := _local()
	var from := ship.global_position
	await physics_frames(300)
	assert_gt(ship.global_position.distance_to(from), 20.0, "배가 감")
	assert_lt(_local().distance_to(at), 0.12, "가만히 선 사람은 갑판 그 자리에 있음")
	assert_true(player.is_on_floor(), "바닥을 딛고 있음")
	player.rotation.y = ship.rotation.y  # 배 뒤쪽을 보고 걷기
	at = _local()
	player.move_input = Vector2(1, 0)
	await physics_frames(60)
	player.move_input = Vector2.ZERO
	assert_almost(_local().distance_to(at), player.walk_speed, 0.6, "땅에서와 같은 빠르기로 걸음")
	player.stats.health = 100.0
	var list := _guards()
	assert_gt(list.size(), 2, "가까운 경비가 서 있음")
	for i in 240:
		player.stats.health = 100.0
		await get_tree().physics_frame
	for s in _guards():
		assert_true(ship.holds(s.global_position), "경비가 배 위에 있음 %s" % ship.to_local(s.global_position))
		assert_true(ship.holds(s.post["pos"]), "맡은 자리도 배와 함께 옮겨짐")
	var pickups := get_tree().get_first_node_in_group("dynamic_pickups_root")
	var p: Pickup = pickups.spawn("wood", 1, ship.to_global(Vector3(5.0, ShipShapes.DECK + 0.2, 22.0)))
	at = ship.to_local(p.global_position)
	await physics_frames(60)
	assert_lt(ship.to_local(p.global_position).distance_to(at), 0.05, "바닥 물건도 함께 감")


func test_every_post_is_on_the_deck_and_reachable() -> void:
	await _open()
	await _aboard(-5.0)
	for i in 300:
		if ship.is_nav_ready():
			break
		await get_tree().physics_frame
	assert_true(ship.is_nav_ready(), "배의 길찾기 준비")
	var start := NavigationServer3D.map_get_closest_point(ship.nav_map, Vector3(0, ShipShapes.RAMP, -38.0))
	var goals := {"상자 앞": ShipShapes.CRATE + Vector3(0, 0, -1.6), "조타실": Vector3(0, ShipShapes.BRIDGE, -27.0), "뱃머리": Vector3(0, ShipShapes.DECK, 27.4)}
	for g: Dictionary in SeaSystem.cfg()["ship"]["guards"]:
		if g.get("fixed", false):
			continue
		for q: Array in [g["at"], g.get("gate", g["at"])] + g.get("patrol", []).map(func(e: Array) -> Array: return [e[0], e[1], g["at"][2]]):
			goals["%s %s" % [g["type"], q]] = Vector3(q[0], q[2], q[1])
	for n: String in goals:
		var on := NavigationServer3D.map_get_closest_point(ship.nav_map, goals[n])
		assert_lt(on.distance_to(goals[n]), 1.0, n + " 걸을 수 있는 자리")
		var path := NavigationServer3D.map_get_path(ship.nav_map, start, on, true)
		assert_true(not path.is_empty() and path[-1].distance_to(on) < 0.6, n + " 승선 발판에서 이어짐")


func test_crate_calls_reinforcements_and_opens() -> void:
	await _open()
	await _aboard(-5.0, ShipShapes.CRATE + Vector3(0, 0, -1.6))
	var crate := sea.hold.crate
	assert_true(crate.is_locked(), "잠겨 있음")
	assert_true(GameCommands.sites.request_unlock_crate(player, crate), "잠금 풀기 시작")
	assert_false(GameCommands.sites.request_unlock_crate(player, crate), "두 번은 안 됨")
	var shutter: CrewShutter = ship.find_children("*", "CrewShutter", true, false)[0] if not ship.find_children("*", "CrewShutter", true, false).is_empty() else null
	assert_true(shutter != null and not shutter.is_open(), "대기실은 닫혀 있음")
	var came := {}
	var out := false
	for i in 60 * 90:
		player.stats.health = 100.0
		await get_tree().physics_frame
		for s in _guards():
			var g: Dictionary = SeaSystem.cfg()["ship"]["guards"][int(str(s.post["key"]).get_slice("#", 1))]
			if g.has("wave"):
				came[s.post["key"]] = int(g["wave"])
				out = out or ship.to_local(s.global_position).z > -27.0 or ship.to_local(s.global_position).z < -34.0
		if not crate.is_locked():
			break
	assert_true(shutter.is_open(), "대기실 셔터가 열림")
	assert_eq(came.size(), 4, "지원 병력 넷이 나옴")
	assert_true(out, "대기실 밖으로 나옴")
	assert_false(crate.is_locked(), "시간이 지나면 열림")
	GameCommands.gather.request_loot(player, crate)
	assert_true(crate.searched, "상자를 뒤짐")


## 달리는 배 위에서 쏜 총알은 배의 빠르기를 물려받아, 같은 갑판의 겨눈 곳에 맞는다.
func test_bullets_ride_along_with_the_ship() -> void:
	await _open()
	await _aboard(60.0)
	assert_gt(ship.speed.length(), 3.0)
	assert_lt(BulletFlight.carried(player).distance_to(ship.speed), 0.01)
	var from := ship.to_global(Vector3(-20, 40, 0))
	var mark := Node3D.new()
	ship.add_child(mark)
	mark.position = Vector3(20, 40, 0)
	var way := (mark.global_position - from).normalized()
	var none := func(_a: Vector3, _b: Vector3) -> Dictionary: return {}
	var f := BulletFlight.fire(player, from, [way], 240.0, 200.0, from, none, func(_h: Array) -> void: pass)
	await physics_frames(9)  # 처음 한 프레임을 더해 열 프레임에 40m
	assert_almost(ship.to_local(f.at[0]).x, 20.0, 0.3)
	assert_lt(absf(ship.to_local(f.at[0]).z), 0.12, "뒤로 처지지 않음 %s" % ship.to_local(f.at[0]))


func test_ship_waits_for_player_then_leaves() -> void:
	await _open()
	ScientistSystem.find(get_tree()).enabled = false
	await _aboard(-5.0)
	var bags := DeathBags.find(get_tree())
	var inv := Inventory.new(4, ItemDB)
	inv.add_item("wood", 5)
	var bag := bags.drop(inv, ship.to_global(Vector3(2, ShipShapes.DECK, 23.0)))
	var t := 0.0
	for i in sea.route.stops.size():
		t = 0.0
		for d in sea.route._legs().slice(0, i + 1):
			t += sea.route.leg_sec(d)
	t += sea.route.stop_sec * sea.route.stops.size() - 0.3
	sea.voyage["t"] = t
	await physics_frames(2)
	player.global_position = ship.to_global(Vector3(0, ShipShapes.DECK + 0.05, 23.0))
	player.velocity = Vector3.ZERO
	await physics_frames(60)
	assert_eq(int(sea.route.when(float(sea.voyage["t"]))["stop"]), sea.route.stops.size() - 1, "타고 있으면 떠나지 않음")
	bag.global_position = ship.to_global(Vector3(2, ShipShapes.DECK, 23.0))
	player.global_position = ship.to_global(Vector3(60, 0, 0))
	await physics_frames(60)
	assert_eq(int(sea.route.when(float(sea.voyage["t"]))["stop"]), -1, "내리면 떠남")
	assert_false(ship.holds(bag.global_position), "가방은 물 위에 남음")
	assert_almost(bag.global_position.y, cm.gen.island.sea, 0.3)
	sea.voyage["t"] = sea.route.total_sec() - 0.05
	await physics_frames(10)
	assert_true(sea.voyage.is_empty() and sea.ship == null, "먼바다로 사라짐")
	assert_true(sea.next_at > FacilitySystem.now_days() + 2.0, "다음 배는 며칠 뒤")


func test_moored_boat_follows_the_ship() -> void:
	await _open()
	ScientistSystem.find(get_tree()).enabled = false
	await _aboard(60.0)
	var at := ship.to_global(Vector3(-10.0, -0.1, -10.0))
	var boat := VehicleSystem.find(get_tree()).add_vehicle("raft", Transform3D(ship.global_basis, at)) as Boat
	boat.park()
	ship.towed.clear()
	var local := ship.to_local(boat.global_position)
	await physics_frames(180)
	assert_lt(ship.to_local(boat.global_position).distance_to(local), 0.2, "대어 놓은 배가 따라옴")


func test_save_and_load_on_the_moving_ship() -> void:
	await _open()
	await _aboard(60.0)
	var box := ship.containers[0]
	box.ensure_rolled()
	box.set_items([])
	sea.hold.start_unlock()
	for i in 60 * 10:
		player.stats.health = 100.0
		await get_tree().physics_frame
	var at := _local()
	var where := ship.global_position
	var left := sea.hold.left
	var guards := _guards().size()
	assert_eq(SaveSystem.save_game(SLOT), OK, "저장")
	await physics_frames(120)
	assert_eq(SaveSystem.load_game(SLOT), OK, "불러오기")
	ship = sea.ship
	assert_lt(ship.global_position.distance_to(where), 0.2, "배가 저장한 자리")
	assert_lt(_local().distance_to(at), 0.2, "사람도 갑판 그 자리")
	assert_almost(sea.hold.left, left, 0.2, "남은 잠금 시간")
	assert_eq(CrateHold.waves_called(sea.site_id()), 1, "부른 지원 병력도 이어짐")
	assert_eq(_guards().size(), guards, "경비 수")
	assert_true(ship.containers[0].searched and ship.containers[0].items.is_empty(), "뒤진 상자는 빈 채")
	await physics_frames(60)
	assert_true(ship.holds(player.global_position) and player.is_on_floor(), "빠지지 않고 서 있음")
	SaveSystem.load_game(SLOT)
	ship = sea.ship
	await physics_frames(5)
	assert_true(ship.holds(player.global_position), "두 번 불러와도 같음")


# ---------------------------------------------------------------- 대형 시추대

func test_big_rig_crate_resets() -> void:
	await _open()
	var f: Dictionary = cm.gen.atlas.places().filter(func(p: Dictionary) -> bool: return p["kind"] == SeaSystem.RIG)[0]
	var spot := sea._rig_spot(cm.gen, f["id"])
	sea._watch_rigs(cm.gen, [spot])
	var h: CrateHold = sea.rigs[f["id"]]
	assert_true(is_instance_valid(h.crate) and h.crate.is_locked(), "헬기장에 잠긴 상자")
	h.start_unlock()
	for i in 101:
		h.run(get_tree(), spot, 1.0)
	assert_eq(h.left, 0.0, "열림")
	assert_eq(CrateHold.waves_called(f["id"]), 2, "두 번 부름")
	WorldTime.day += 5
	sea._watch_rigs(cm.gen, [spot])
	assert_eq(h.left, 0.0, "곁에 있으면 그대로")
	sea._watch_rigs(cm.gen, [spot + Vector3(200, 0, 0)])
	assert_eq(h.left, -1.0, "떠나 있으면 다시 잠긴 새 상자")
	assert_eq(CrateHold.waves_called(f["id"]), 0)
