## v0.83: 기지 외곽(높은 담·대문·철조망)과 간판·액자, 담을 기어오르는 야행꾼.
extends TestCase

const SLOT := "unit_test_outer"

var arena: Node3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var sys: VehicleSystem
var sp: ZombieSpawner


func after_each() -> void:
	if is_instance_valid(arena):
		arena.free()
	arena = null


func _arena() -> void:
	var a := TestHelpers.make_nav_arena(self, [], 120.0)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	sys = VehicleSystem.new()
	arena.add_child(sys)
	sp = ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	player.global_position = Vector3(0, 0.2, 12)
	await physics_frames(4)


func _ground() -> Node:
	var q := PhysicsRayQueryParameters3D.create(Vector3(20, 5, 20), Vector3(20, -5, 20), 1)
	return player.get_world_3d().direct_space_state.intersect_ray(q)["collider"]


func _aim(at: Vector3) -> Dictionary:
	return {"collider": _ground(), "position": at, "normal": Vector3.UP}


func _wall(at: Vector3, yaw := 0.0, type := "outer_wall", tier := "wood") -> StructurePiece:
	return bs.place(type, Transform3D(Basis(Vector3.UP, yaw), at), OuterShapes.DEEP, tier)


## 한 변 12m 네모 둘레. 앞(+Z) 오른쪽 칸은 대문.
func _yard(tier := "wood") -> StructurePiece:
	var gate: StructurePiece = null
	for k in 4:
		var b := Basis(Vector3.UP, k * PI * 0.5)
		for x: float in [-3.0, 3.0]:
			var is_gate := k == 0 and x > 0.0
			var p := bs.place("outer_gate" if is_gate else "outer_wall", Transform3D(b, b * Vector3(x, 0, 6)), OuterShapes.DEEP, tier)
			if is_gate:
				gate = p
	return gate


# ---------------------------------------------------------------- 모양과 자료

func test_shapes_hinges_and_models_agree() -> void:
	for t: String in StructureDB.outer_menu:
		for tier: String in StructureDB.tiers_for(t):
			assert_gt(OuterShapes.solids(t, tier, 1.5).size(), 0, t)
			assert_gt(OuterShapes.query_solids(t).size() if t != "wire_top" else 1, 0, t)
			for p: Dictionary in OuterShapes.parts(t, tier):
				assert_true(p["mesh"] is ArrayMesh, "%s %s 모델" % [t, tier])
	for tier: String in ["wood", "stone"]:
		assert_eq(OuterShapes.hinges(tier, 1).size(), OuterShapes.solids("outer_gate", tier, 1.5).size(), "경첩과 덩어리 수")
		var model := AABB()
		for p: Dictionary in OuterShapes.parts("outer_wall", tier):
			model = (p["mesh"] as Mesh).get_aabb()
		assert_almost(model.size.x, OuterShapes.W, 0.35, "폭 6m")
	assert_eq(OuterShapes.MARKS.size(), 24)
	assert_eq(OuterShapes.PICTURES.size(), 8)


func test_ray_hits_convex_block() -> void:
	var s := PieceShapes.box(Vector3(2, 2, 0.4), Vector3(0, 1, 0))
	assert_almost(OuterShapes.ray_hit(s, Vector3(0, 1, 1), Vector3.FORWARD), 0.8, 0.001)
	assert_eq(OuterShapes.ray_hit(s, Vector3(1.5, 1, 1), Vector3.FORWARD), INF, "옆으로 빗나감")
	assert_eq(OuterShapes.ray_hit(s, Vector3(0, 1, 1), Vector3.BACK), INF, "뒤쪽은 안 봄")


# ---------------------------------------------------------------- 놓기

func test_walls_join_end_to_end_and_close_the_ring() -> void:
	await _arena()
	var ev := bs.placer.evaluate("outer_wall", _aim(Vector3(0, 0, 0)), Vector3(0, 0, 6), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	var a := bs.place("outer_wall", ev["xform"], ev["depth"], "wood")
	await physics_frames(2)
	ev = bs.placer.evaluate("outer_wall", _aim(Vector3(6, 0, 0.2)), Vector3(4, 0, 6), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	var b := bs.place("outer_wall", ev["xform"], ev["depth"], "wood")
	assert_lt(b.global_position.distance_to(Vector3(6, 0, 0)), 0.02, "끝과 끝이 이어짐: %s" % b.global_position)
	assert_gt(b.global_basis.z.dot(a.global_basis.z), 0.99, "바깥이 같은 쪽")
	await physics_frames(2)
	# 겨눈 쪽으로 90도 꺾어 세 칸 더 → 네모
	ev = bs.placer.evaluate("outer_wall", _aim(Vector3(9.1, 0, 3)), Vector3(6, 0, 6), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	assert_lt((ev["xform"] as Transform3D).origin.distance_to(Vector3(9, 0, 3)), 0.05, "직각으로 꺾임: %s" % ev["xform"].origin)
	bs.place("outer_wall", ev["xform"], ev["depth"], "wood")
	bs.place("outer_wall", Transform3D(Basis(Vector3.UP, 0), Vector3(6, 0, 6)), 1.5, "wood")
	bs.place("outer_wall", Transform3D(Basis(Vector3.UP, 0), Vector3(0, 0, 6.5)), 1.5, "wood")
	await physics_frames(2)
	ev = bs.placer.evaluate("outer_wall", _aim(Vector3(-3.3, 0, 2.2)), Vector3(0, 0, 3), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	var far: Array = OuterShapes.ends(ev["xform"])
	far.sort_custom(func(p: Vector3, q: Vector3) -> bool: return p.z < q.z)
	assert_lt(absf(far[1].x + 3.0), 0.05, "먼 끝이 다른 담의 끝을 향함: %s" % far[1])
	assert_true(bs.walled_in(Vector3(3, 0, 3)) == false, "아직 열려 있음")
	bs.place("outer_wall", ev["xform"], ev["depth"], "wood")
	assert_true(bs.walled_in(Vector3(3, 0, 3)), "둘레가 닫힘")
	assert_false(bs.walled_in(Vector3(20, 0, 3)), "밖은 아님")


func test_where_walls_cannot_stand() -> void:
	await _arena()
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	await physics_frames(2)
	var ev := bs.placer.evaluate("outer_wall", _aim(Vector3(2.5, 0, 0)), Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"], "토대와 겹침")
	ev = bs.placer.evaluate("wire_top", _aim(Vector3(20, 0, 0)), Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"], "철조망은 담 위에만")
	ev = bs.placer.evaluate("sign_wall", _aim(Vector3(20, 0, 0)), Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"], "벽 간판은 벽에만")


func test_player_builds_upgrades_and_refits_what_hangs() -> void:
	await _arena()
	for t: String in ["fortify", "furnishing"]:
		player.tech.unlocked[t] = true
	player.inventory.add_item("wood", 200)
	player.inventory.add_item("stone", 200)
	player.inventory.add_item("metal_plate", 5)
	player.inventory.add_item("scrap_metal", 10)
	player.global_position = Vector3(0, 0.1, 4)
	await physics_frames(2)
	var wall: StructurePiece = GameCommands.build.request_place(player, "outer_wall", _aim(Vector3.ZERO))["piece"]
	assert_true(wall != null)
	assert_eq(player.inventory.count_item("wood"), 150)
	await physics_frames(2)
	var face := {"collider": wall, "position": wall.to_global(Vector3(1.0, 1.6, 0.24)), "normal": wall.global_basis.z}
	var wire: StructurePiece = GameCommands.build.request_place(player, "wire_top", face)["piece"]
	assert_true(wire != null and bs.wire_on(wall) == wire)
	assert_false(GameCommands.build.request_place(player, "wire_top", face)["ok"], "한 줄만")
	var board: StructurePiece = GameCommands.build.request_place(player, "sign_wall", face)["piece"]
	assert_true(board != null)
	assert_eq(board.supporters, [wall.piece_id])
	var before := wall.to_local(board.global_position).z
	assert_true(GameCommands.build.request_upgrade(player, wall, "stone"))
	assert_eq(wire.roof_sides, 1, "돌담 높이에 맞춤")
	assert_gt(wall.to_local(board.global_position).z, before + 0.1, "두꺼워진 겉면으로 옮김")
	assert_eq(bs.find_supporters("sign_wall", board.global_transform), [wall.piece_id], "여전히 걸려 있음")
	assert_true(GameCommands.build.request_set_mark(player, board, 5))
	assert_false(GameCommands.build.request_set_mark(player, board, 24), "없는 그림")
	assert_eq(GameCommands.build.request_paint(player, board, "white"), 1, "간판은 칠함")
	assert_eq(GameCommands.build.request_paint(player, wall, "white"), 0, "담은 못 칠함")
	# 저장하고 되살리기
	var d := bs.save_state()
	bs.load_state(d)
	await physics_frames(2)
	assert_eq(bs.pieces.size(), 3, "불러온 뒤에도 셋 모두 서 있음")
	assert_eq(bs.get_piece(board.piece_id if is_instance_valid(board) else 3).mark, 5)
	var w2: StructurePiece = bs.pieces.values().filter(func(p: StructurePiece) -> bool: return p.type == "wire_top")[0]
	assert_eq(w2.roof_sides, 1)
	var host: StructurePiece = bs.pieces.values().filter(func(p: StructurePiece) -> bool: return p.type == "outer_wall")[0]
	bs.destroy(host)
	assert_eq(bs.pieces.size(), 0, "담이 무너지면 걸린 것도 함께")


func test_sign_menu_picks_a_mark() -> void:
	await _arena()
	player.global_position = Vector3(0, 0.1, 2.0)
	var s := bs.place("sign_post", Transform3D(), 1.0, "wood", 0, true)
	await physics_frames(2)
	assert_true(s.get_interaction_prompt().contains(s.display_name()))
	s.interact(player)
	assert_true(player.build.menu_open())
	assert_eq(player.build.menu.items.size(), 24)
	player.build.menu.point_at(player.build.menu.find("mark:13"))
	assert_true(player.build.menu.choose())
	assert_eq(s.mark, 13)


# ---------------------------------------------------------------- 대문

func test_gate_opens_away_and_trucks_pass() -> void:
	await _arena()
	for tier: String in ["wood", "stone"]:
		var g := _wall(Vector3.ZERO, 0.0, "outer_gate", tier)
		for kind: String in ["car_truck", "army_truck"]:
			var v := sys.add_vehicle(kind, Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0.1, 9)))
			v.parts = (v.def["parts"] as Dictionary).duplicate()
			v.fuel = 10.0
			v.refresh_look()
			player.global_position = v.global_transform * Vector3(1.9, 0, 0)
			await physics_frames(2)
			assert_true(GameCommands.rides.request_drive(player, v), kind)
			assert_true(GameCommands.build.garage_ahead(player) == g)
			player.try_attack()
			assert_true(g.is_open and g.swing == 1, "차에서 먼 쪽으로 열림")
			for i in 900:
				player.move_input = Vector2(0, 0.5)
				await get_tree().physics_frame
				if v.global_position.z < -7.0:
					break
			player.move_input = Vector2.ZERO
			assert_lt(v.global_position.z, -6.9, "%s: %s 대문을 지남 %s" % [kind, tier, v.global_position])
			assert_eq(v.crashes, 0, "부딪히지 않음")
			for i in 240:
				player.jump_requested = true
				await get_tree().physics_frame
				if v.linear_velocity.length() < 0.2:
					break
			player.try_attack()
			assert_false(g.is_open, "안에서 닫음")
			player.seat.get_off()
			v.free()
			await physics_frames(2)
		bs.destroy(g)
		await physics_frames(2)


func test_gate_does_not_hit_a_parked_car() -> void:
	await _arena()
	var g := _wall(Vector3.ZERO, 0.0, "outer_gate")
	var v := sys.add_vehicle("car_pickup", Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0.1, -3.4)))
	player.global_position = Vector3(0, 0.1, 2)
	await physics_frames(4)
	assert_false(GameCommands.build.request_toggle_door(player, g), "문짝이 돌 자리에 차가 있음")
	assert_false(g.is_open)
	v.free()
	await physics_frames(2)
	assert_true(GameCommands.build.request_toggle_door(player, g))
	assert_true(g.is_open)


# ---------------------------------------------------------------- 좀비

## 플레이어를 담 안에 세워 두고 살려 둔다.
func _stay_inside() -> void:
	player.global_position = Vector3(0, 0.2, 0)
	arena.get_tree().physics_frame.connect(func() -> void:
		if is_instance_valid(player):
			player.stats.health = 100.0
			player.global_position = Vector3(0, 0.2, 0))


func _raider(type: String, at: Vector3) -> Zombie:
	var z := sp.spawn(type, at, 7)
	z.hunting = true
	z.go_investigate(Vector3(0, 0, 0))
	return z


func test_walker_bashes_but_stalker_climbs() -> void:
	await _arena()
	WorldTime.set_hour(23.0)
	_yard()
	_stay_inside()
	await physics_frames(4)
	var w := _raider("walker", Vector3(-3, 0.1, 10))
	var s := _raider("stalker", Vector3(-3, 0.1, -10))
	var hurt := 0
	for i in 60 * 22:
		await get_tree().physics_frame
		if s.global_position.z > -5.0 and s.is_on_floor():
			break
	assert_gt(s.global_position.z, -5.6, "야행꾼은 담을 넘음: %s" % s.global_position)
	assert_lt(s.global_position.y, 0.6, "안쪽 땅에 내려섬")
	assert_almost(s.health, s.max_health, 0.1, "뛰어내려도 안 다침")
	for i in 60 * 12:
		if w.bash_hits > 0:
			break
		await get_tree().physics_frame
	assert_gt(w.bash_hits, 0, "워커는 담을 두드림")
	assert_gt(w.global_position.z, 6.0, "워커는 밖에 있음")


func test_wire_throws_the_climber_back() -> void:
	await _arena()
	WorldTime.set_hour(23.0)
	_yard("stone")
	for p: StructurePiece in bs.pieces.values():
		bs.place("wire_top", p.global_transform * Transform3D(Basis(), Vector3(0, OuterShapes.WIRE_AT, 0)))
	_stay_inside()
	await physics_frames(4)
	var s := _raider("stalker", Vector3(-3, 0.1, -10))
	s.max_health = 500.0
	s.health = 500.0
	for i in 60 * 50:
		await get_tree().physics_frame
		if s.climb_falls >= 2 and s.bash_hits > 0:
			break
	assert_eq(s.climb_falls, 2, "두 번 떨어짐")
	assert_lt(s.global_position.z, -6.0, "안에 못 들어감: %s" % s.global_position)
	assert_lt(s.health, 446.0, "철조망에 다침")
	assert_gt(s.bash_hits, 0, "그 뒤에는 담을 부숨")


func test_no_wanderers_appear_inside_the_yard() -> void:
	await _arena()
	_yard()
	await physics_frames(4)
	assert_true(sp.try_spawn_ring(Vector3.ZERO, 1.0, 3.0, "walker") == null, "담 안에는 안 생김")
	bs.clear_all()
	await physics_frames(2)
	assert_true(sp.try_spawn_ring(Vector3.ZERO, 1.0, 3.0, "walker") != null, "담이 없으면 생김")
