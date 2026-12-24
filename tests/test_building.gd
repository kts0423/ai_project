extends TestCase

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	player.global_position = Vector3(0, 0.3, 8)
	await physics_frames(20)


func _aim(collider: Object, pos: Vector3, normal := Vector3.UP) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": normal}


func _place(type: String, aim: Dictionary, rot := 0) -> StructurePiece:
	var ev := bs.placer.evaluate(type, aim, player.global_position, player.rotation.y, rot)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"])


## 원점에 토대 하나(나무). 반환: 토대
func _foundation(pos := Vector3.ZERO) -> StructurePiece:
	return _place("foundation", _aim(ground, pos))


func test_data_valid() -> void:
	assert_eq(StructureDB.load_errors.size(), 0, "structures.json 오류: %s" % [StructureDB.load_errors])
	assert_eq(StructureDB.menu.size(), 27)
	for t: String in StructureDB.menu + StructureDB.machine_menu:
		assert_false(StructureDB.piece_desc(t).is_empty(), "%s 설명" % t)
		if t == StructureDB.CONVEYOR:
			continue
		assert_false(StructureDB.first_tier(t).is_empty(), "%s 첫 등급" % t)
		assert_gt(StructureDB.solids(t, 1.0).size(), 0, "%s 모양" % t)
		assert_gt(StructureDB.query_solids(t).size(), 0, "%s 겹침 검사 모양" % t)
	assert_eq(StructureDB.tiers_for("wall"), ["twig", "wood", "stone", "metal", "steel"])
	assert_eq(StructureDB.next_tier("wall", "wood"), "stone")
	assert_eq(StructureDB.next_tier("wall", "steel"), "")
	assert_eq(StructureDB.higher_tiers("wall", "stone"), ["metal", "steel"])
	assert_eq(StructureDB.next_tier("door", "wood"), "metal", "문은 나무→철")
	assert_eq(StructureDB.default_tier("spikes"), "wood")


func test_foundation_on_flat_ground() -> void:
	var f := _foundation(Vector3(0, 0, 0))
	await physics_frames(2)
	assert_almost(f.global_position.y, 0.1, 0.001, "윗면은 지면 + 0.1")
	assert_almost(f.depth, 0.6, 0.001, "깊이 = 윗면 - 최저 지면 + 0.5")
	# 윗면에 서 있을 수 있음(충돌이 실제로 있음)
	var q := PhysicsRayQueryParameters3D.create(Vector3(0.5, 3, 0.5), Vector3(0.5, -1, 0.5), 16)
	var hit := bs.get_world_3d().direct_space_state.intersect_ray(q)
	assert_false(hit.is_empty())
	assert_almost(hit["position"].y, 0.1, 0.01)


func test_command_charges_materials() -> void:
	player.global_position = Vector3(0, 0.3, 4)
	var aim := _aim(ground, Vector3(0, 0, 0))
	var r := GameCommands.build.request_place(player, "foundation", aim)
	assert_false(r["ok"], "재료 없으면 거부")
	assert_true(str(r["reason"]).contains("재료 부족"))
	player.inventory.add_item("wood", 25)
	r = GameCommands.build.request_place(player, "foundation", aim)
	assert_true(r["ok"], "재료 있으면 배치")
	assert_eq(player.inventory.count_item("wood"), 20, "잔가지 토대 나무 5 소모")
	assert_eq(r["piece"].tier, "twig")
	var far := GameCommands.build.request_place(player, "foundation", _aim(ground, Vector3(0, 0, -20)))
	assert_false(far["ok"], "멀면 거부")


func test_neighbor_foundation_snaps_to_grid() -> void:
	var a := _foundation()
	await physics_frames(2)
	var b := _place("foundation", _aim(a, a.global_position + Vector3(1.3, 0, 0.2)))
	assert_true(b != null)
	if b != null:
		assert_lt(b.global_position.distance_to(a.global_position + Vector3(3, 0, 0)), 0.001, "옆 칸에 딱 맞춤")


func test_wall_on_edge_faces_viewer_and_no_duplicates() -> void:
	var f := _foundation()
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0.3, 0.1, 1.3)))
	assert_true(w != null)
	if w == null:
		return
	assert_lt(w.global_position.distance_to(Vector3(0, 0.1, 1.5)), 0.001, "가장자리 가운데")
	assert_gt(w.global_basis.z.dot(player.global_position - w.global_position), 0.0, "앞면이 보는 사람 쪽")
	assert_true(w.supporters.has(f.piece_id), "토대가 받침")
	await physics_frames(2)
	var again := bs.placer.evaluate("wall", _aim(f, Vector3(0.0, 0.1, 1.2)), player.global_position, 0.0)
	assert_false(again["ok"], "같은 자리 두 번 불가")
	assert_eq(again["reason"], "다른 물체와 겹칩니다")
	# 네 변 모두 벽을 세울 수 있음(모서리끼리 겹침 판정 없음)
	assert_true(_place("wall", _aim(f, Vector3(1.3, 0.1, 0))) != null, "오른쪽 벽")
	await physics_frames(2)
	assert_true(_place("wall", _aim(f, Vector3(-1.3, 0.1, 0))) != null, "왼쪽 벽")
	await physics_frames(2)
	assert_true(_place("wall", _aim(f, Vector3(0, 0.1, -1.3))) != null, "뒷벽")


func test_floor_needs_wall_and_reach_limit() -> void:
	var f := _foundation()
	await physics_frames(2)
	var free := bs.placer.evaluate("floor", _aim(ground, Vector3(5, 0, 5)), player.global_position, 0.0)
	assert_false(free["ok"], "바닥은 땅에 못 놓음")
	var w := _place("wall", _aim(f, Vector3(0, 0.1, 1.3)))
	await physics_frames(2)
	assert_almost(w.stability, 0.95, 0.001, "토대 위 벽")
	var last := _place("floor", _aim(w, w.global_position + Vector3(0, 3.0, -0.8)))
	assert_true(last != null, "벽 위 바닥")
	if last == null:
		return
	assert_lt(last.global_position.distance_to(Vector3(0, 3.1, 0)), 0.001, "토대 위 칸에 정확히")
	assert_almost(last.stability, 0.475, 0.001, "벽 하나에 걸친 바닥은 절반")
	# 받침 없이 옆으로 뻗을수록 약해지고, 한계를 넘으면 놓을 수 없다
	var reached := 1
	for i in 6:
		await physics_frames(2)
		var ev := bs.placer.evaluate("floor", _aim(last, last.global_position + Vector3(1.4, 0, 0)), player.global_position, 0.0)
		if not ev["ok"]:
			assert_eq(ev["reason"], "안정도가 너무 낮습니다")
			break
		assert_lt(ev["stability"], last.stability, "뻗을수록 약함")
		last = bs.place("floor", ev["xform"], ev["depth"])
		reached += 1
	assert_eq(reached, 2, "벽 하나로는 한 칸만 더")


func test_collapse_when_support_removed() -> void:
	var f := _foundation()
	await physics_frames(2)
	var w1 := _place("wall", _aim(f, Vector3(0, 0.1, 1.3)))
	await physics_frames(2)
	var w2 := _place("wall", _aim(f, Vector3(0, 0.1, -1.3)))
	await physics_frames(2)
	var fl := _place("floor", _aim(w1, w1.global_position + Vector3(0, 3.0, -0.8)))
	await physics_frames(2)
	assert_true(fl.supporters.has(w1.piece_id) and fl.supporters.has(w2.piece_id), "바닥은 두 벽에 걸침")
	assert_eq(bs.destroy(w1), 0, "벽 하나 빠져도 바닥 유지")
	assert_true(bs.pieces.has(fl.piece_id))
	var fell := bs.destroy(f)
	assert_eq(fell, 2, "토대가 사라지면 남은 벽과 바닥이 무너짐")
	assert_eq(bs.pieces.size(), 0)


func test_damage_to_zero_destroys_and_collapses() -> void:
	var f := _foundation()
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0, 0.1, 1.3)))
	await physics_frames(2)
	w.apply_damage(w.max_hp() * 0.6)
	assert_true(bs.pieces.has(w.piece_id), "아직 버팀")
	f.apply_damage(99999.0)
	assert_false(bs.pieces.has(f.piece_id), "토대 파괴")
	assert_false(bs.pieces.has(w.piece_id), "받침 잃은 벽 붕괴")


func test_upgrade_repair_demolish() -> void:
	player.global_position = Vector3(0, 0.3, 4)
	var f := _foundation()
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0, 0.1, 1.3)))
	player.inventory.add_item("stone", 30)
	player.inventory.add_item("metal_plate", 15)
	player.inventory.add_item("scrap_metal", 3)
	var hp0 := w.max_hp()
	assert_true(GameCommands.build.request_upgrade(player, w), "돌로 강화")
	assert_eq(w.tier, "stone")
	assert_eq(player.inventory.count_item("stone"), 5)
	assert_almost(w.max_hp(), hp0 * 2.4, 0.01)
	assert_almost(w.hp, w.max_hp(), 0.01, "가득 찬 채로 강화")
	assert_true(GameCommands.build.request_upgrade(player, w), "철로 강화")
	assert_eq(w.tier, "metal")
	# 수리: 철 벽 철판 4 × 0.5 × 50% = 1
	w.apply_damage(w.max_hp() * 0.5)
	assert_eq(bs.repair_cost(w), {"metal_plate": 1})
	var plates_before := player.inventory.count_item("metal_plate")
	assert_true(GameCommands.build.request_repair(player, w))
	assert_eq(player.inventory.count_item("metal_plate"), plates_before - 1)
	assert_almost(w.hp, w.max_hp(), 0.01)
	assert_false(GameCommands.build.request_repair(player, w), "멀쩡하면 수리 안 함")
	# 철거 환급: 철 벽 철판 4 × 0.5 = 2
	var before := player.inventory.count_item("metal_plate")
	assert_true(GameCommands.build.request_demolish(player, w))
	assert_eq(player.inventory.count_item("metal_plate"), before + 2)
	assert_false(bs.pieces.has(w.piece_id))
	# 망치 메뉴처럼 중간 등급을 건너뛰어 바로 강철로. 더 올릴 수 없고, 낮출 수도 없다
	assert_true(GameCommands.build.request_upgrade(player, f, "steel") == false, "철판이 모자람")
	player.inventory.add_item("metal_plate", 1)
	assert_true(GameCommands.build.request_upgrade(player, f, "steel"), "나무 → 강철")
	assert_eq(f.tier, "steel")
	assert_eq(player.inventory.count_item("metal_plate"), 0)
	assert_false(GameCommands.build.request_upgrade(player, f), "최고 등급")
	assert_false(GameCommands.build.request_upgrade(player, f, "stone"), "낮은 등급으로는 못 바꿈")


func test_door_blocks_and_toggles() -> void:
	player.global_position = Vector3(0, 0.3, 3.5)
	var f := _foundation()
	await physics_frames(2)
	var dw := _place("doorway", _aim(f, Vector3(0, 0.1, 1.3)))
	await physics_frames(2)
	var space := bs.get_world_3d().direct_space_state
	var through := PhysicsRayQueryParameters3D.create(Vector3(0, 1.2, 4), Vector3(0, 1.2, -1), 16)
	assert_true(space.intersect_ray(through).is_empty(), "문틀 가운데는 뚫림")
	var door := _place("door", _aim(dw, dw.global_position + Vector3(0.1, 1.0, 0)))
	assert_true(door != null, "문틀에 문")
	if door == null:
		return
	assert_true(door.supporters.has(dw.piece_id))
	await physics_frames(2)
	assert_false(space.intersect_ray(through).is_empty(), "닫힌 문은 막음")
	assert_true(door.can_interact())
	assert_true(door.get_interaction_prompt().contains("열기"))
	assert_true(GameCommands.build.request_toggle_door(player, door))
	await physics_frames(2)
	assert_true(door.is_open)
	assert_true(space.intersect_ray(through).is_empty(), "열린 문은 통과")
	var fell := bs.destroy(dw)
	assert_eq(fell, 1, "문틀이 없어지면 문도 떨어짐")


func test_foundation_on_uneven_ground() -> void:
	var step := TestHelpers.make_box_body(Vector3(3, 1.5, 6), Vector3(3.0, 0.75, 0))
	arena.add_child(step)
	await physics_frames(2)
	# 절반은 1.5m 단 위, 절반은 바닥
	var ev := bs.placer.evaluate("foundation", _aim(ground, Vector3(1.5, 0, 0)), player.global_position, 0.0)
	assert_true(ev["ok"], ev["reason"])
	assert_almost((ev["xform"] as Transform3D).origin.y, 1.6, 0.01, "높은 쪽 + 0.1")
	assert_almost(ev["depth"], 2.1, 0.01, "낮은 쪽까지 내려감")
	var tall := TestHelpers.make_box_body(Vector3(3, 5, 6), Vector3(-7.5, 2.5, 0))
	arena.add_child(tall)
	await physics_frames(2)
	var ev2 := bs.placer.evaluate("foundation", _aim(ground, Vector3(-9.0, 0, 0)), player.global_position, 0.0)
	assert_false(ev2["ok"], "4m 넘게 매달리면 불가")


func test_cannot_build_on_player() -> void:
	var ev := bs.placer.evaluate("foundation", _aim(ground, player.global_position - Vector3(0, 0.3, 0)), player.global_position + Vector3(0, 0, 3), 0.0)
	assert_false(ev["ok"])
	assert_eq(ev["reason"], "다른 물체와 겹칩니다")


func test_save_and_load_roundtrip() -> void:
	var f := _foundation()
	await physics_frames(2)
	var dw := _place("doorway", _aim(f, Vector3(0, 0.1, 1.3)))
	await physics_frames(2)
	var door := _place("door", _aim(dw, dw.global_position + Vector3(0.1, 1.0, 0)))
	var w := _place("wall", _aim(f, Vector3(1.3, 0.1, 0)))
	await physics_frames(2)
	w.set_tier("stone")
	w.apply_damage(100.0)
	door.set_open(true)
	var saved: Dictionary = JSON.parse_string(JSON.stringify(bs.save_state()))
	var hp := w.hp
	var wpos := w.global_position
	var ids := {"f": f.piece_id, "dw": dw.piece_id, "door": door.piece_id, "w": w.piece_id}
	bs.load_state(saved)
	await physics_frames(2)
	assert_eq(bs.pieces.size(), 4)
	var w2: StructurePiece = bs.pieces[ids["w"]]
	assert_eq(w2.tier, "stone")
	assert_almost(w2.hp, hp, 0.01)
	assert_lt(w2.global_position.distance_to(wpos), 0.001)
	assert_true(bs.pieces[ids["door"]].is_open, "문 열림 상태 유지")
	assert_true(bs.pieces[ids["door"]].supporters.has(ids["dw"]), "지지 관계 복원")
	assert_eq(bs.destroy(bs.pieces[ids["f"]]), 3, "불러온 뒤에도 붕괴 규칙 동작")
	assert_gt(bs.next_id, ids["door"], "다음 번호 이어짐")
