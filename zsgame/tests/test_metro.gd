## v0.47: 지하철 — 시설마다 역, 순환선, 땅 위에서 승강장과 터널까지 걷기, 터널의 벽·바닥, 열차 부르기·몰기·들이받기, 좀비 자리, 저장.
extends TestCase

const SLOT := "unit_test_metro"

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var sys: MetroSystem
var sp: ZombieSpawner
var m: MetroMap
var s: Dictionary  # 시험하는 역


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	SaveSystem.delete_save(SLOT)


func _start(index := 0) -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	sp = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	sys = world.get_node("Metro")
	m = cm.gen.atlas.metro()
	s = m.stations[index]
	sys.ensure_ready()


func _go(p: Vector3, ring := 1) -> void:
	cm.load_around_now(p, ring)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _at(x: float, z: float, y := 0.0) -> Vector3:
	var w := FacilityGen.to_world(s, Vector2(x, z))
	return Vector3(w.x, float(s["pad_h"]) + y, w.y)


func _wait_nav() -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 60000:
		await get_tree().physics_frame
		if cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			return


## 길찾기 맵이 합쳐질 때까지 되풀이해 물어 goal 가까이 닿는 길(20초 안에 없으면 마지막 결과).
func _path_to(from: Vector3, goal: Vector3, near: float) -> PackedVector3Array:
	var path := PackedVector3Array()
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 20000:
		path = NavigationServer3D.map_get_path(world.get_world_3d().navigation_map, from, goal, true)
		if path.size() > 1 and path[-1].distance_to(goal) < near:
			break
		await get_tree().physics_frame
	return path


func _walk(points: Array, tag: String) -> bool:
	for q: Array in points:
		var goal := _at(q[0], q[1])
		var reached := false
		for i in 700:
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
			_fail("%s: %s로 가다 막힘 %s (높이 %.2f)" % [tag, q, FacilityGen.to_local(s, Vector2(w.x, w.z)), w.y - float(s["pad_h"])])
			return false
	return true


func _find(type: Variant) -> Array:
	return world.find_children("*", "Node3D", true, false).filter(func(n: Node) -> bool: return is_instance_of(n, type))


func _call_box() -> MetroCall:
	for c: MetroCall in _find(MetroCall):
		if c.station == s["id"]:
			return c
	return null


func _part(kind: String, way := 0.0) -> MetroTrainPart:
	for p: MetroTrainPart in _find(MetroTrainPart):
		if p.kind == kind and (way == 0.0 or p.way == way):
			return p
	return null


## 열차를 이 역에 세우고 조작대 앞에 선다.
func _stand_in_train() -> void:
	sys.t = float(s["t"])
	sys.v = 0.0
	sys.called = ""
	sys._put()
	await _go(sys.train.global_transform * Vector3(0, MetroTrain.FLOOR_Y + 0.05, 0))


# ---------------------------------------------------------------- 노선(계산)

func test_every_facility_has_a_station_on_one_ring() -> void:
	assert_gt(TerrainGen.LATEST_WORLD, 6)
	for seed_v: int in [20261217, 2, 9, 77]:
		var g := TerrainGen.new(cfg, {}, 7, seed_v)
		var map := g.atlas.metro()
		assert_true(map != null, "시드 %d 노선" % seed_v)
		if map == null:
			continue
		var ids := map.stations.map(func(e: Dictionary) -> String: return e["facility"])
		for f: Dictionary in g.atlas.facilities():
			assert_true(ids.has(f["id"]), "시드 %d %s의 역" % [seed_v, f["id"]])
		assert_eq(map.stations.size(), g.atlas.facilities().size())
		assert_true(map.line.closed, "한 바퀴 도는 노선")
		for e: Dictionary in map.stations:
			var want := MetroMap.track_point(e, 0.0)
			assert_true(map.line.point(e["t"]).distance_to(want) < 0.1, "역 가운데를 지남 %.2f" % map.line.point(e["t"]).distance_to(want))
			assert_true(absf(map.line.height_at(e["t"]) - MetroMap.track_h(e)) < 0.05, "역의 선로 높이")
			assert_true(g.atlas.facility_at(e["center"].x, e["center"].y).is_empty(), "역은 담장 밖")
		for i in range(0, map.line.pts.size(), 3):
			var p := map.line.pts[i]
			if map.in_run(i * PathLine.STEP, 1.0):
				assert_true(g.height(p.x, p.y) - map.line.h[i] > map.height + 1.5, "시드 %d 터널 위의 땅 두께 (%s)" % [seed_v, p])


func test_new_facility_gets_a_station_by_itself() -> void:
	var g := TerrainGen.new(cfg)
	var before := g.atlas.metro().stations.size()
	var more: Dictionary = (g.atlas.facilities()[0] as Dictionary).duplicate(true)
	# 시설 목록에 하나를 더하기만 하면(자리는 다른 두 역 사이의 뭍) 역과 노선이 늘어난다
	var spot := Vector2.INF
	for t in range(0, int(g.atlas.metro().line.length()), 40):
		var p := g.atlas.metro().line.point(t)
		if g.atlas.facilities().all(func(f: Dictionary) -> bool: return (f["center"] as Vector2).distance_to(p) > 230.0):
			spot = p
			break
	assert_true(spot != Vector2.INF, "새 시설 자리")
	more["id"] = "f_extra"
	more["kind"] = "extra"
	more["center"] = spot
	more["pad_h"] = g.height(spot.x, spot.y)
	more["station"] = MetroMap.make_station(g, more, MetroMap.stand_for(g, more))
	var list := g.atlas.facilities() + [more]
	var map := MetroMap.compute(g, list)
	assert_eq(map.stations.size(), before + 1)
	assert_false(map.station("m_extra").is_empty(), "더한 시설의 역")


func test_older_worlds_have_no_metro() -> void:
	var g := TerrainGen.new(cfg, {}, 6)
	assert_true(g.atlas.metro() == null)
	assert_eq(g.atlas.metro_stations().size(), 0)


func test_data_is_valid() -> void:
	var c := MetroMap.cfg()
	for id: String in c["line"]["posts"]:
		assert_true(not ZombieDB.get_type(id).is_empty(), id)
	for r: String in c["rooms"]:
		if r.begins_with("_"):
			continue
		for e: Array in c["rooms"][r]["loot"]:
			assert_true(LootDB.has_container(e[0]), e[0])
		for e: Array in c["rooms"][r]["posts"]:
			assert_true(not ZombieDB.get_type(e[0]).is_empty(), e[0])
	for e: Array in c["station"]["residents"]:
		assert_true(not ZombieDB.get_type(e[0]).is_empty(), e[0])
	assert_true(ItemDB.has_item(c["train"]["fuel_item"]))
	for i in 2:
		for box: Dictionary in Underground.build_level(MetroMap.station_def("#ffffff"), i, 3, "x_", Transform3D())["containers"]:
			assert_true(LootDB.has_container(box["kind"]), box["kind"])


# ---------------------------------------------------------------- 걷기

func test_walk_from_street_to_platform_and_tunnel() -> void:
	_start()
	await _go(_at(-6.5, 6.0, 0.3))
	if not await _walk([[-6.2, 0.0], [-4.6, 0.0], [5.6, 0.0]], "표 사는 곳으로"):
		return
	assert_true(absf(player.global_position.y - float(s["pad_h"]) + 6.0) < 0.15, "표 사는 곳 높이")
	if not await _walk([[10.0, 0.2], [15.2, 0.2], [19.3, 3.0], [19.3, 6.5], [7.4, 6.5], [7.5, 10.4]], "승강장으로"):
		return
	assert_true(absf(player.global_position.y - float(s["pad_h"]) + 12.0) < 0.15, "승강장 높이")
	var space := cm.gen.atlas.basement_at(player.global_position)
	assert_eq(space["facility"]["id"], s["id"])
	assert_true(cm.gen.atlas.in_metro(player.global_position))
	assert_almost(player.senses.local_temperature(), 14.0, 0.01)
	assert_true(await _walk([[20.5, 12.0], [24.4, 12.0], [24.8, 17.6], [38.0, 17.6]], "터널로"), "터널로 걸어 들어감")
	assert_true(cm.gen.atlas.basement_at(player.global_position).has("metro"), "터널 안")
	assert_almost(player.senses.local_temperature(), 13.0, 0.01)
	assert_true(player.senses.is_underground())
	assert_eq(sp.town_multiplier(), 0.0)
	# 터널에서 승강장으로 되돌아오기
	assert_true(await _walk([[24.8, 17.0], [24.4, 12.0], [20.0, 12.0]], "승강장으로 되돌아"), "되돌아옴")
	assert_true(absf(player.global_position.y - float(s["pad_h"]) + 12.0) < 0.15, "다시 승강장 높이")


func test_zombies_can_path_from_street_to_tunnel() -> void:
	_start()
	await _go(_at(4.0, 8.0, 0.3))
	await _wait_nav()
	for goal: Vector3 in [_at(19.0, 0.0, -6.0), _at(21.4, -3.0, -6.0), _at(0.0, 10.8, -12.0), _at(40.0, 16.0, -13.0), _at(-34.0, 16.0, -13.0)]:
		var path := await _path_to(_at(-6.4, 6.0), goal, 2.2)
		assert_true(path.size() > 1 and path[-1].distance_to(goal) < 2.2, "%s까지 길 (끝 %s)" % [goal, path[-1] if path.size() > 0 else null])
	for r: Dictionary in m.rooms:  # 옆방 하나까지
		var from := m.line.point(r["t"])
		var at: Vector3 = (r["xform"] as Transform3D).origin
		cm.load_around_now(at, 1)
		var path := await _path_to(Vector3(from.x, m.line.height_at(r["t"]), from.y), at, 1.2)
		assert_true(path.size() > 1 and path[-1].distance_to(at) < 1.2, "옆방까지 길")
		break


## 노선을 따라 바닥·천장·양쪽 벽이 끊긴 데 없이 있는지(역 입구, 청크 경계, 옆방 앞 포함).
func test_tunnel_is_closed_all_around() -> void:
	_start(1)
	var ray := world.get_world_3d().direct_space_state
	var t := float(s["t"]) - 39.7  # 역 벽과 터널이 만나는 선(역 가운데 ±22m, 폭 1mm 안쪽)을 정확히 겨누지 않게
	var bad: PackedStringArray = []
	var room_seen := false
	for block in 8:
		var c := m.line.point(t + 32.0)
		await _go(Vector3(c.x, m.line.height_at(t + 32.0) + 0.1, c.y))
		for i in 32:
			t += 2.0
			var pose := m.pose(t, 1.0)
			var mid := pose.origin + Vector3.UP * 1.5
			var side := pose.basis.x
			for e: Array in [[Vector3.DOWN, 1.9], [Vector3.UP, 4.4], [side, 14.0], [-side, 14.0]]:
				var hit := ray.intersect_ray(PhysicsRayQueryParameters3D.create(mid, mid + e[0] * e[1], 1))
				if hit.is_empty():
					bad.append("t %.0f %s" % [t, e[0]])
			if not m.room_at(pose.origin + side * 5.0, 0.0).is_empty() or not m.room_at(pose.origin - side * 5.0, 0.0).is_empty():
				room_seen = true
	assert_eq(bad.size(), 0, ", ".join(bad.slice(0, 6)))
	assert_true(room_seen, "옆방 앞도 지남")


# ---------------------------------------------------------------- 열차

func test_call_board_and_drive() -> void:
	_start()
	await _go(_at(3.4, 10.0, -11.9))
	sys.t = m.line.length() * 0.5 + float(s["t"])
	sys.fuel = 0.0
	sys._put()
	var box := _call_box()
	assert_true(box != null, "호출기")
	assert_eq(sys.call_state(s["id"]), "")
	var need := sys.call_cost(s["id"])
	assert_eq(need, ceili(sys.distance_to(s["id"]) / float(MetroSystem.cfg()["meters_per_fuel"])))
	player.global_position = box.global_transform * Vector3(0, 0, 1.0)
	assert_false(GameCommands.sites.request_call_train(player, box), "숯이 없으면 못 부름")
	player.inventory.add_item("charcoal", need + 3)
	assert_true(GameCommands.sites.request_call_train(player, box))
	assert_eq(player.inventory.count_item("charcoal"), 3)
	assert_eq(sys.call_state(s["id"]), "coming")
	for i in 60 * 200:  # 섬 반 바퀴(시설이 늘 때마다 길어진다)
		await get_tree().physics_frame
		if sys.call_state(s["id"]) == "here":
			break
	assert_eq(sys.call_state(s["id"]), "here", "열차가 역에 섬")
	assert_true(sys.fuel >= 0.0 and sys.fuel < 1.01, "연료를 다 씀 %.2f" % sys.fuel)
	# 승강장에서 걸어 탄다
	await _go(_at(4.0, 13.6, -11.95))
	assert_true(await _walk([[4.0, 16.0]], "열차에 타기"))
	assert_true(sys.train.is_inside(player.global_position), "열차 안 %s" % player.global_position)
	sys.fuel = 0.0
	var controls := _part("controls", 1.0)
	player.global_position = sys.train.seat(1.0)
	assert_false(GameCommands.sites.request_use_train(player, controls), "연료 없이는 못 몬다")
	var fire := _part("firebox")
	player.global_position = sys.train.global_transform * Vector3(0.1, MetroTrain.FLOOR_Y + 0.02, -1.4)
	assert_true(GameCommands.sites.request_use_train(player, fire))
	assert_eq(sys.fuel, 3.0)
	player.global_position = sys.train.seat(1.0)
	assert_true(GameCommands.sites.request_use_train(player, controls))
	assert_eq(player.seat.riding, sys)
	var t0 := sys.t
	player.move_input = Vector2(0, 1)
	await physics_frames(60 * 8)
	var gone := m.along(t0, sys.t)
	assert_true(gone > 40.0 and gone < 60.0, "8초에 간 거리 %.1f" % gone)
	assert_almost(sys.v, 1.6 * 8.0, 0.4)
	assert_almost(sys.fuel, 3.0 - gone / float(MetroSystem.cfg()["meters_per_fuel"]), 0.02)
	assert_true(player.global_position.distance_to(sys.train.seat(1.0)) < 0.05, "조작대에 붙어 있음")
	assert_true(sys.train._beams[0].visible and not sys.train._beams[1].visible, "앞 전조등")
	await get_tree().process_frame
	var hud: Node = world.get_node("HUD")
	assert_true(hud.ride.ride_label.visible and hud.ride.ride_label.text.contains("km/h"), hud.ride.ride_label.text)
	player.move_input = Vector2(0, -1)
	await physics_frames(60 * 5)
	assert_true(sys.v < 0.0 and sys.v >= -5.0, "제동한 뒤 후진 %.1f" % sys.v)
	player.move_input = Vector2.ZERO
	assert_true(player.try_interact())
	assert_true(player.seat.riding == null)
	await physics_frames(150)
	assert_eq(sys.v, 0.0, "놓으면 멈춤")
	assert_true(sys.train.is_inside(player.global_position), "멈춘 뒤에도 열차 안")


func test_other_end_drives_the_other_way() -> void:
	_start()
	await _stand_in_train()
	player.global_position = sys.train.seat(-1.0)
	assert_true(GameCommands.sites.request_use_train(player, _part("controls", -1.0)))
	var t0 := sys.t
	player.move_input = Vector2(0, 1)
	await physics_frames(180)
	assert_true(m.along(t0, sys.t) < -5.0, "반대쪽으로 감")
	assert_true(player.get_aim_direction().dot(sys.train.global_transform.basis.z) > 0.9, "가는 쪽을 봄")
	assert_true(sys.train._beams[1].visible)


func test_climb_aboard_from_track() -> void:
	_start()
	await _stand_in_train()
	sys.t += 60.0
	sys._put()
	await _go(sys.train.global_transform * Vector3(2.1, 0.1, 0.0))
	await physics_frames(20)
	assert_false(sys.train.is_inside(player.global_position))
	var step := _part("step", 1.0)
	assert_true(step.can_interact())
	assert_true(GameCommands.sites.request_use_train(player, step))
	await physics_frames(20)
	assert_true(sys.train.is_inside(player.global_position), "올라탐")
	assert_false(step.can_interact(), "안에서는 발판이 안 뜸")


func test_train_rams_zombies_and_hurts_player_on_track() -> void:
	_start()
	await _stand_in_train()
	sys.t += 50.0
	sys._put()
	await _go(sys.train.global_transform * Vector3(0, MetroTrain.FLOOR_Y + 0.05, 0))
	var ahead := m.pose(sys.t + 9.0)
	var z := sp.spawn("walker", ahead.origin + Vector3.UP * 0.1)
	assert_true(sys.board(player, 1.0))
	sys.v = 9.0
	player.move_input = Vector2(0, 1)
	for i in 60 * 3:
		await get_tree().physics_frame
		if z.is_dead():
			break
	assert_true(z.is_dead(), "들이받아 쓰러짐")
	sys.leave()
	player.move_input = Vector2.ZERO
	sys.v = 0.0
	# 부른 열차가 선로에 선 사람을 친다
	var to := m.next_station(sys.t + 20.0, 1.0)
	player.global_position = m.pose(sys.t + 12.0 * signf(m.along(sys.t, to["t"]))).origin + Vector3.UP * 0.05  # 가까운 쪽으로 돌아온다
	var hp := player.stats.health
	sys.fuel = 20.0
	assert_true(sys.call_to(to["id"]), "열차를 부름")
	for i in 60 * 8:
		await get_tree().physics_frame
		if player.stats.health < hp - 5.0:
			break
	assert_true(player.stats.health < hp - 5.0, "치임 %.0f → %.0f" % [hp, player.stats.health])


func test_grid_power_runs_train_and_lights() -> void:
	_start()
	await _stand_in_train()
	var fs := FacilitySystem.find(get_tree())
	var lit := func() -> int: return _find(FacilityLamp).filter(func(l: FacilityLamp) -> bool: return l.mode == "grid" and l.on).size()
	assert_eq(lit.call(), 0)
	sys.fuel = 0.0
	assert_false(sys.has_power())
	for f: Dictionary in cm.gen.atlas.facilities():
		if bool(f["def"]["power"].get("grid", false)):
			fs.state_of(f["id"])["power"] = FacilitySystem.POWER_ON
			fs.state_of(f["id"])["until"] = FacilitySystem.now_days() + 3.0
			EventBus.facility_power_changed.emit(f["id"], FacilitySystem.POWER_ON)
	assert_true(lit.call() > 4, "전력망이 켜지면 역과 터널의 등이 켜짐")
	assert_eq(sys.call_cost(s["id"]), 0)
	assert_true(sys.board(player, 1.0))
	player.move_input = Vector2(0, 1)
	await physics_frames(120)
	assert_true(sys.v > 2.5)
	assert_eq(sys.fuel, 0.0)


# ---------------------------------------------------------------- 좀비 자리·짓기·저장

func test_station_and_tunnel_posts() -> void:
	_start()
	await _go(_at(-10.0, 12.0, -11.9), 2)
	await _wait_nav()
	sp.enabled = true
	var fs := FacilitySystem.find(get_tree())
	player.stats.health = 100.0
	for i in 400:
		await get_tree().physics_frame
	assert_true(fs.garrison_count(s["id"]) >= 2, "역의 좀비 %d" % fs.garrison_count(s["id"]))
	assert_true(fs.garrison_count(FacilitySystem.TUNNEL_ID) >= 1, "터널의 좀비 %d" % fs.garrison_count(FacilitySystem.TUNNEL_ID))
	for z: Zombie in sp.get_active():
		if z.post.begins_with(FacilitySystem.TUNNEL_ID):
			assert_true(z.global_position.y < float(s["pad_h"]) - 5.0, "땅속에 섬")
			z.take_damage(9999.0, null, 1.0)
			break
	await physics_frames(20)
	assert_true((fs.state_of(FacilitySystem.TUNNEL_ID)["killed"] as Dictionary).size() >= 1, "죽은 자리를 기억")


func test_no_building_at_station() -> void:
	_start()
	await _go(_at(0.0, 6.0, 0.3))
	var bs: BuildingSystem = world.get_node("BuildingSystem")
	assert_true(bs.placer.in_facility(_at(0.0, 0.0)))
	assert_false(bs.placer.in_facility(_at(0.0, 9.0)))
	assert_eq(cm.gen.area_name(_at(0, 0).x, _at(0, 0).z), MetroMap.station_name(s))


func test_save_and_load_in_train() -> void:
	_start()
	await _stand_in_train()
	sys.t += 70.0
	sys.fuel = 12.5
	sys._put()
	player.global_position = sys.train.global_transform * Vector3(0.3, MetroTrain.FLOOR_Y + 0.05, 0.5)
	var t0 := sys.t
	assert_eq(SaveSystem.save_game(SLOT), OK)
	sys.t = 10.0
	sys.fuel = 1.0
	sys._put()
	player.global_position = _at(0, 6, 0.3)
	assert_eq(SaveSystem.load_game(SLOT), OK)
	await physics_frames(30)
	assert_almost(sys.t, t0, 0.01)
	assert_almost(sys.fuel, 12.5, 0.01)
	assert_true(sys.train.is_inside(player.global_position), "불러오면 열차 안에 그대로")


## 역에 서면 다음 역이 아니라 선 역을 알려 준다(조금 지나쳐 서도).
func test_stopped_at_names_the_station() -> void:
	_start()
	var id: String = sys.map.nearest_station(sys.t)["id"]
	sys.v = 0.0
	sys.t += 5.0
	assert_eq(sys.stopped_at().get("id", ""), id, "5m 지나쳐도 그 역")
	sys.v = 6.0
	assert_true(sys.stopped_at().is_empty(), "달리는 중에는 없음")
	sys.v = 0.0
	sys.t += 30.0
	assert_true(sys.stopped_at().is_empty(), "승강장에서 멀면 없음")
