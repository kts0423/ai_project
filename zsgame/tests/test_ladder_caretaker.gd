## v0.40 사다리 해치(끼우기·여닫기·오르내리기)와 기지 관리함(자동 수리).
extends TestCase

const IN_ROOM := Vector3(0.0, 0.05, 0.6)

var arena: Node3D
var ground: Node
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	player.global_position = Vector3(12, 0.1, 12)
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	await physics_frames(5)


## 토대 하나, 벽 셋, 위에 바닥 틀. 틀을 돌려준다.
func _room() -> StructurePiece:
	var ev := bs.placer.evaluate("foundation", {"collider": ground, "position": Vector3.ZERO, "normal": Vector3.UP}, Vector3(0, 0.3, 4), 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	var f := bs.place("foundation", ev["xform"], ev["depth"], "wood")
	for i in 3:
		bs.place("wall", f.global_transform * PieceShapes.deck_edges(false)[i], 1.0, "wood")
	return bs.place("floor_frame", f.global_transform * Transform3D(Basis(), Vector3(0, 3, 0)), 1.0, "wood")


func _hatch(frame: StructurePiece) -> StructurePiece:
	return bs.place("ladder_hatch", frame.global_transform, 1.0, "wood")


func _aim_up(at: Vector3, from: Vector3) -> Dictionary:
	return {"collider": null, "from": from, "dir": (at - from).normalized()}


func test_data_and_shape() -> void:
	assert_eq(MachineDB.load_errors, PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	assert_eq(TechDB.unlocked_by("pieces", "ladder_hatch"), "fortify")
	assert_eq(TechDB.unlocked_by("machines", "caretaker"), "fortify")
	assert_eq(PieceShapes.hinges("ladder_hatch").size(), PieceShapes.solids("ladder_hatch").size())
	# 판들이 구멍을 뺀 틀 안쪽을 꽉 채우고, 사다리는 아래층 바닥 바로 위까지
	var low := INF
	for s: Dictionary in PieceShapes.solids("ladder_hatch"):
		for v: Vector3 in s["verts"]:
			low = minf(low, v.y)
			assert_true(absf(v.x) <= 1.21 and absf(v.z) <= 1.21, str(v))
			assert_lt(v.y, 0.0, "바닥 위로 튀어나오지 않음")
	assert_almost(low, -2.96, 0.03)


func test_snaps_into_floor_frame_only() -> void:
	var frame := _room()
	await physics_frames(2)
	var eye := Vector3(0, 1.6, 1.0)
	var ev := bs.placer.evaluate("ladder_hatch", _aim_up(frame.global_position, eye), eye, 0.0)
	assert_true(ev["ok"], str(ev["reason"]))
	assert_true((ev["xform"] as Transform3D).origin.distance_to(frame.global_position) < 0.01)
	assert_gt((-(ev["xform"] as Transform3D).basis.z).dot(Vector3.FORWARD), 0.99, "사다리가 보는 쪽에")
	var turned := bs.placer.evaluate("ladder_hatch", _aim_up(frame.global_position, eye), eye, 0.0, 1)
	assert_true(turned["ok"] and absf((turned["xform"] as Transform3D).basis.z.x) > 0.99, "R로 90도")
	var h := bs.place("ladder_hatch", ev["xform"], 1.0, "wood")
	assert_true(h.supporters.has(frame.piece_id))
	assert_gt(h.stability, 0.1)
	await physics_frames(2)
	assert_false(bs.placer.evaluate("ladder_hatch", _aim_up(frame.global_position, eye), eye, 0.0)["ok"], "한 틀에 하나")
	assert_true(bs.rotate_piece(h), "놓은 뒤에도 돌릴 수 있음")
	assert_true(bs.pieces.has(h.piece_id))
	var id := h.piece_id
	bs.destroy(frame)
	await physics_frames(2)
	assert_false(bs.pieces.has(id), "틀이 없어지면 함께 무너짐")
	assert_true(PieceShapes.sockets("floor", "floor", "ladder_hatch", "door").is_empty())
	assert_true(PieceShapes.sockets("doorway", "wall", "ladder_hatch", "door").is_empty())


func test_climb_up_and_down() -> void:
	var frame := _room()
	var h := _hatch(frame)
	var top := frame.global_position.y
	player.global_position = Vector3(0, top - 2.95, 0.6)
	player.rotation.y = 0.0  # -Z(사다리)를 봄
	await physics_frames(10)
	assert_false(player.ladder.on, "가만히 서 있으면 그냥 서 있음")
	# 닫힌 뚜껑 아래에서 멈춘다
	player.move_input = Vector2(0, 1)
	await physics_frames(90)
	assert_true(player.ladder.on)
	assert_lt(player.global_position.y, top - 1.7, "닫힌 뚜껑에 막힘")
	assert_gt(player.global_position.y, top - 2.6)
	h.set_open(true)
	var highest := 0.0
	for i in 90:
		await physics_frames(1)
		highest = maxf(highest, player.global_position.y - top)
		if player.global_position.z < -0.7:
			break
	assert_lt(highest, 0.15, "꼭대기에서 튀어 오르지 않음")
	player.move_input = Vector2.ZERO
	await physics_frames(20)
	assert_almost(player.global_position.y, top, 0.08, "위층에 올라섬")
	assert_lt(player.global_position.z, -0.4, "사다리 너머로 걸어 나감")
	# 뒷걸음으로 구멍에 들어가 내려간다
	player.move_input = Vector2(0, -1)
	await physics_frames(30)
	assert_true(player.ladder.on, "떨어지지 않고 사다리를 잡음")
	assert_true(h.is_hole_blocked())
	assert_false(GameCommands.build.request_toggle_door(player, h), "사람이 있으면 닫히지 않음")
	var fastest := 0.0
	for i in 80:
		await physics_frames(1)
		fastest = minf(fastest, player.velocity.y)
	assert_gt(fastest, -LadderClimb.DOWN_SPEED - 0.5)
	player.move_input = Vector2.ZERO
	await physics_frames(10)
	assert_true(player.is_on_floor())
	assert_almost(player.global_position.y, top - 3.0, 0.1, "아래층 바닥")
	assert_almost(player.stats.health, player.stats.max_of("health"), 0.01, "다치지 않음")
	assert_true(GameCommands.build.request_toggle_door(player, h), "비면 닫힘")
	assert_false(h.is_open)


func test_hang_look_down_and_jump_off() -> void:
	var h := _hatch(_room())
	var top := h.global_position.y
	h.set_open(true)
	player.rotation.y = 0.0
	player.global_position = Vector3(0, top - 1.8, 0.0)
	await physics_frames(20)
	assert_true(player.ladder.on)
	assert_almost(player.global_position.y, top - 1.8, 0.1, "안 누르면 매달려 있음")
	player.head.rotation.x = -1.2
	player.move_input = Vector2(0, 1)
	await physics_frames(10)
	assert_lt(player.velocity.y, -2.0, "내려다보고 앞으로 = 내려가기")
	player.head.rotation.x = 0.0
	player.move_input = Vector2.ZERO
	await physics_frames(2)
	player.request_jump()
	await physics_frames(3)
	assert_false(player.ladder.on, "점프로 손을 놓음")
	await physics_frames(60)
	assert_true(player.is_on_floor())


func test_open_lid_geometry_and_save() -> void:
	var h := _hatch(_room())
	h.set_open(true)
	await physics_frames(3)
	var space := arena.get_world_3d().direct_space_state
	var top := h.global_position
	var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(top + Vector3(0, 1.5, 0.1), top + Vector3(0, -2.5, 0.1), 16))
	assert_true(hit.is_empty(), "구멍이 뚫려 있음")
	hit = space.intersect_ray(PhysicsRayQueryParameters3D.create(top + Vector3(0, 0.5, -0.4), top + Vector3(0, 0.5, 1.4), 16))
	assert_true(hit.get("collider") == h, "열린 뚜껑은 뒤쪽에 서 있음")
	var data: Dictionary = JSON.parse_string(JSON.stringify(bs.save_state()))
	bs.load_state(data)
	var again: StructurePiece = null
	for id: int in bs.pieces:
		if bs.pieces[id].has_ladder():
			again = bs.pieces[id]
	assert_true(again != null and again.is_open and again.is_in_group("ladders"))


func test_zombie_cannot_climb() -> void:
	var h := _hatch(_room())
	h.set_open(true)
	var top := h.global_position.y
	player.global_position = Vector3(0, top + 0.05, -1.2)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	var z := sp.spawn("walker", Vector3(0, top - 2.95, 0.7), 99)
	z.face(z.global_position + Vector3(0, 0, -1))
	z.hear_noise(player.global_position, 40.0)
	var highest := -INF
	for i in 300:
		await physics_frames(1)
		highest = maxf(highest, z.global_position.y)
	assert_gt(highest, top - 3.2, "좀비가 방 안에 있음")
	assert_lt(highest, top - 2.0, "사다리로 올라오지 못함")
	assert_almost(player.stats.health, player.stats.max_of("health"), 0.01)


# --- 기지 관리함 ---

func _cabinet(pos := Vector3(5, 0, 0)) -> StructurePiece:
	var ev := bs.placer.evaluate("caretaker", {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	return bs.place("caretaker", ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _walls() -> Array:
	_room()
	return bs.pieces.values().filter(func(p: StructurePiece) -> bool: return p.type == "wall")


func test_repairs_with_materials_like_hammer() -> void:
	var walls := _walls()
	var cab := _cabinet()
	var m := fs.sim.get_machine(cab.piece_id)
	await physics_frames(70)
	assert_eq(m.status, "watching")
	var w: StructurePiece = walls[0]
	w.apply_damage(w.max_hp() * 0.8)
	(walls[1] as StructurePiece).apply_damage(w.max_hp() * 0.3)
	await physics_frames(70)
	assert_eq(m.status, "waiting_calm", "맞은 직후에는 기다림")
	fs.advance(25.0)
	assert_eq(m.status, "no_material")
	assert_almost(w.hp / w.max_hp(), 0.2, 0.01)
	var lack := Caretaker.missing(m, bs)
	var wood := int(StructureDB.cost("wall", "wood")["wood"])
	assert_eq(lack, {"wood": ceili(wood * StructureDB.repair_cost_ratio * 1.1)}, "망치와 같은 비용")
	assert_eq(fs.sim.insert(m, "pistol", 1), 0, "재료만 받음")
	assert_eq(fs.sim.insert(m, "wood", 50), 50)
	for i in 5:
		fs.advance(1.0)
	assert_eq(m.status, "repairing")
	assert_almost(w.hp / w.max_hp(), 0.4, 0.05, "많이 부서진 것부터 1초에 4%")
	for i in 40:
		fs.advance(1.0)
	assert_almost(w.hp, w.max_hp(), 0.1)
	assert_almost((walls[1] as StructurePiece).hp, w.max_hp(), 0.1)
	var used := 50 - int(m.inputs["wood"])
	assert_true(absi(used - int(lack["wood"])) <= 1, "쓴 나무 %d, 계산 %d" % [used, lack["wood"]])
	fs.advance(1.0)
	assert_eq(m.status, "watching")


func test_repair_range_off_switch_and_big_step() -> void:
	var walls := _walls()
	var far := _cabinet(Vector3(27, 0, 0))
	var near := _cabinet(Vector3(5, 0, 0))
	fs.sim.insert(fs.sim.get_machine(far.piece_id), "wood", 100)
	fs.sim.insert(fs.sim.get_machine(near.piece_id), "wood", 100)
	fs.sim.get_machine(near.piece_id).enabled = false
	var w: StructurePiece = walls[0]
	w.apply_damage(w.max_hp() * 0.5)
	for i in 30:
		fs.advance(1.0)
	assert_almost(w.hp / w.max_hp(), 0.5, 0.01, "멀거나 꺼져 있으면 안 고침")
	fs.sim.get_machine(near.piece_id).enabled = true
	fs.advance(60.0)  # 잠자는 동안의 큰 걸음
	assert_almost(w.hp, w.max_hp(), 0.1)


func test_cabinet_panel_and_save() -> void:
	var walls := _walls()
	var cab := _cabinet()
	var m := fs.sim.get_machine(cab.piece_id)
	(walls[0] as StructurePiece).apply_damage(50.0)
	fs.advance(1.0)
	player.inventory.add_item("wood", 10)
	player.inventory.add_item("pistol", 1)
	var info := fs.panel.panel_info(cab.piece_id, player.inventory)
	var text := "\n".join(info["lines"])
	assert_true(text.contains("고칠 곳: 1") and text.contains("더 필요한 재료: 나무"), text)
	var labels := "\n".join((info["actions"] as Array).map(func(a: Dictionary) -> String: return a["label"]))
	assert_true(labels.contains("나무") and not labels.contains("권총"), labels)
	fs.sim.insert(m, "wood", 9)
	fs.advance(30.0)
	var debt: float = m.debt["wood"]
	var data: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	fs.load_state(data)
	assert_almost(float(fs.sim.get_machine(cab.piece_id).debt["wood"]), debt, 0.001)
