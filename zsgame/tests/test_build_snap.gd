extends TestCase
## 건축 부품 맞물림(v0.33): 세모·네모 소켓, 띄운 토대, 경사로, 지붕, 계단, 양문, 안정도와 붕괴, 돌리기, 옛 저장.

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
	player.global_position = Vector3(0, 0.3, 14)
	await physics_frames(10)


## at을 from에서 바라볼 때의 겨냥. hit = 맞은 물체(없으면 허공).
func _look(from: Vector3, at: Vector3, hit: Object = null, normal := Vector3.UP) -> Dictionary:
	var out := {"from": from, "dir": (at - from).normalized()}
	if hit != null:
		out.merge({"collider": hit, "position": at, "normal": normal})
	return out


func _ev(type: String, aim: Dictionary, viewer := Vector3(0, 0.3, 8), rot := 0) -> Dictionary:
	return bs.placer.evaluate(type, aim, viewer, 0.0, rot)


func _put(type: String, aim: Dictionary, viewer := Vector3(0, 0.3, 8), rot := 0) -> StructurePiece:
	await physics_frames(2)
	var ev := _ev(type, aim, viewer, rot)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _on(piece: StructurePiece, local: Vector3) -> Dictionary:
	return {"collider": piece, "position": piece.global_transform * local, "normal": Vector3.UP}


func test_furniture_slides_off_the_wall() -> void:
	# 벽에 조금 걸치게 겨눈 침대는 방 안쪽으로 밀려 놓이고, 벽 너머로는 나가지 않는다
	var f := await _put("foundation", _look(Vector3(0, 1.6, 8), Vector3(0, 0, 0), ground))
	for k in 4:
		await physics_frames(2)
		var xf := f.global_transform * Transform3D(Basis(Vector3.UP, k * PI * 0.5), Vector3(0, 0, -1.5).rotated(Vector3.UP, k * PI * 0.5))
		bs.place("wall", xf, 1.0, "", 0, false)
	await physics_frames(3)
	var ev := _ev("bed", _on(f, Vector3(-1.25, 0, 0)))
	assert_true(ev["ok"], str(ev["reason"]))
	var at := f.to_local((ev["xform"] as Transform3D).origin)
	assert_gt(at.x, -1.0, "방 안쪽")
	assert_lt(at.x, -0.5, "벽 가까이")
	# 빈 곳에서는 겨눈 자리 그대로
	assert_almost((_ev("bed", _on(f, Vector3(0.1, 0, 0)))["xform"] as Transform3D).origin.distance_to(f.to_global(Vector3(0.1, 0, 0))), 0.0, 0.001)


func test_rug_goes_under_the_player() -> void:
	var f := await _put("foundation", _look(Vector3(0, 1.6, 8), Vector3(0, 0, 0), ground))
	player.global_position = f.global_position + Vector3(0, 0.15, 0)
	await physics_frames(5)
	assert_true(_ev("rug", _on(f, Vector3(0.2, 0, 0)))["ok"], "선 자리에 양탄자")
	for k in 4:
		bs.place("wall", f.global_transform * Transform3D(Basis(Vector3.UP, k * PI * 0.5), Vector3(0, 0, -1.5).rotated(Vector3.UP, k * PI * 0.5)), 1.0, "", 0, false)
	await physics_frames(3)
	assert_true(_ev("rug", _on(f, Vector3(0.5, 0, 0.5)))["ok"], "사람이 서 있어도 벽에서 밀려남")
	assert_false(_ev("chair", _on(f, Vector3.ZERO))["ok"] and _ev("chair", _on(f, Vector3.ZERO))["xform"].origin.distance_to(f.global_position) < 0.1, "의자는 선 자리에 못 놓음")


func test_shapes_are_closed_and_outward() -> void:
	# 모든 부품의 덩어리: 볼록하고 면이 바깥을 보며, 메시 삼각형 수가 면과 맞는다
	for t: String in StructureDB.menu:
		for s: Dictionary in StructureDB.solids(t, 1.0, 3):
			var v: PackedVector3Array = s["verts"]
			var center := Vector3.ZERO
			for p in v:
				center += p / v.size()
			for f: Array in PieceShapes.faces(s):
				var n := PieceShapes.face_normal(v, f)
				assert_gt(n.length(), 0.9, "%s 면 넓이 0" % t)
				assert_gt(n.dot(v[f[0]] - center), 0.0, "%s 면 방향" % t)
				for p in v:
					assert_lt(n.dot(p - v[f[0]]), 0.002, "%s 볼록" % t)
	for t: String in ["foundation", "wall", "roof_tri", "stairs_spiral"]:
		for tier: String in StructureDB.tiers_for(t):
			var mesh := PieceLook.mesh_for(t, StructureDB.piece_class(t), tier)
			assert_gt(mesh.get_surface_count(), 0, "%s %s 메시" % [tier, t])
			assert_true(mesh == PieceLook.mesh_for(t, StructureDB.piece_class(t), tier), "같은 모양은 메시 공유")


func test_triangles_close_a_hexagon() -> void:
	# 세모 토대 여섯 장이 한 점을 둘러싸고 빈틈·겹침 없이 닫힌다
	var first := await _put("foundation_tri", {"collider": ground, "position": Vector3.ZERO, "normal": Vector3.UP})
	assert_true(first != null)
	if first == null:
		return
	var apex := first.global_transform * Vector3(0, 0, -PieceShapes.CIRCUM)
	var prev := first
	for i in 5:
		await physics_frames(2)
		# 꼭짓점을 끼고 돈 다음 자리
		var want := apex + Basis(Vector3.UP, (i + 1) * PI / 3.0) * (first.global_position - apex)
		var ev := _ev("foundation_tri", {"collider": ground, "position": Vector3(want.x, 0, want.z), "normal": Vector3.UP})
		assert_true(ev["ok"], "%d번째 세모: %s" % [i + 2, ev["reason"]])
		assert_lt((ev["xform"] as Transform3D).origin.distance_to(want), 0.005, "%d번째 자리" % (i + 2))
		prev = bs.place("foundation_tri", ev["xform"], ev["depth"])
	assert_eq(bs.pieces.size(), 6)
	# 바깥 변에 네모 토대가 딱 붙는다
	var edge := apex
	for e in PieceShapes.deck_edges(true):
		var mid := prev.global_transform * e.origin
		if mid.distance_to(apex) > edge.distance_to(apex):
			edge = mid
	var out := (edge - apex) * Vector3(1, 0, 1)
	var sq := await _put("foundation", {"collider": prev, "position": edge - Vector3.UP * 0.3, "normal": out.normalized()})
	assert_true(sq != null)
	if sq != null:
		assert_almost(sq.global_position.distance_to(edge), PieceShapes.G * 0.5, 0.005, "변에서 1.5m")


func test_foundation_follows_view_and_lifts() -> void:
	var eye := Vector3(0, 1.7, 0)
	# 땅을 보면 땅 높이로
	var low := _ev("foundation", _look(eye, Vector3(0, 0, -4), ground), Vector3.ZERO)
	assert_true(low["ok"], low["reason"])
	assert_almost(low["xform"].origin.y, 0.1, 0.001)
	# 수평에 가깝게 보면 띄워서(맞은 것이 없어도) 놓는다. 다리는 땅속까지
	var mid := _ev("foundation", _look(eye, Vector3(0, 0.9, -4.5)), Vector3.ZERO)
	assert_true(mid["ok"], mid["reason"])
	assert_almost(mid["xform"].origin.y, 0.91, 0.05, "바라본 높이")
	assert_almost(mid["depth"], mid["xform"].origin.y + 0.5, 0.01, "깊이 = 높이 + 0.5")
	# 하늘을 봐도 MAX_LIFT까지만
	var high := _ev("foundation", _look(eye, Vector3(0, 6, -4.5)), Vector3.ZERO)
	assert_true(high["ok"], high["reason"])
	assert_almost(high["xform"].origin.y, PiecePlacer.MAX_LIFT, 0.001)
	assert_eq(_ev("wall", _look(eye, Vector3(0, 0, -4), ground))["reason"], "토대·벽·바닥에 붙여야 합니다")


func test_ramp_and_steps_need_raised_foundation() -> void:
	var f := bs.place("foundation", Transform3D(Basis(), Vector3(0, 1.2, 0)), 1.7)
	await physics_frames(2)
	for t: String in ["ramp", "foundation_steps"]:
		var ev := _ev(t, _on(f, Vector3(0, 0, 1.4)))
		assert_true(ev["ok"], "%s: %s" % [t, ev["reason"]])
		assert_lt(ev["xform"].origin.distance_to(Vector3(0, 1.2, 1.5)), 0.001, "%s는 모서리에" % t)
	# 경사로를 걸어서 토대 위로
	bs.place("ramp", Transform3D(Basis(), Vector3(0, 1.2, 1.5)))
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(5)
	player.move_input = Vector2(0, 1)
	await physics_frames(110)
	player.move_input = Vector2.ZERO
	assert_almost(player.global_position.y, 1.2, 0.08, "경사로로 토대에 오름")
	var flat := bs.place("foundation", Transform3D(Basis(), Vector3(9, 0.1, 0)), 0.6)
	await physics_frames(2)
	assert_eq(_ev("ramp", _on(flat, Vector3(0, 0, 1.4)))["reason"], "땅과 높이가 같아 필요 없습니다")


func test_every_block_goes_somewhere() -> void:
	# 메뉴의 모든 부품을 실제 배치 판정만으로 한 집에 놓는다
	var f := await _put("foundation", {"collider": ground, "position": Vector3.ZERO, "normal": Vector3.UP})
	var g := await _put("foundation", _on(f, Vector3(1.4, 0, 0)))
	var t := await _put("foundation_tri", _on(f, Vector3(-1.4, 0, 0)))
	assert_true(f != null and g != null and t != null)
	if f == null or g == null or t == null:
		return
	assert_true(PieceShapes.is_tri(t.type) and t.global_position.x < -1.5, "세모는 왼쪽 변에")
	var dw := await _put("doorway", _on(f, Vector3(0, 0, 1.3)))
	var frame := await _put("wall_frame", _on(g, Vector3(0, 0, 1.3)))
	var back := await _put("wall", _on(f, Vector3(0, 0, -1.3)))
	var win := await _put("window", _on(g, Vector3(0, 0, -1.3)))
	var half := await _put("wall_half", _on(g, Vector3(1.3, 0, 0)))
	await physics_frames(2)
	assert_true(await _put("wall_half", {"collider": half, "position": half.global_position + Vector3(0, 1.45, 0), "normal": Vector3.UP}) != null, "반벽 위 반벽")
	assert_true(await _put("door", _on(dw, Vector3(0.1, 1.0, 0))) != null, "문")
	var dd := await _put("double_door", _on(frame, Vector3(0.0, 1.0, 0)))
	assert_true(dd != null and dd.is_door(), "양문")
	assert_true(await _put("stairs_u", _on(g, Vector3.ZERO)) != null, "ㄷ자 계단")
	var hatch := await _put("floor_frame", _on(win, Vector3(0, 2.95, 0.6)))
	assert_true(hatch != null, "계단 위 바닥 틀")
	var fl := await _put("floor", _on(back, Vector3(0, 2.95, 0.6)))
	assert_true(fl != null, "바닥")
	if fl == null or hatch == null:
		return
	assert_lt(hatch.global_position.distance_to(Vector3(3, 3.1, 0)), 0.01)
	assert_true(await _put("wall_low", _on(fl, Vector3(0, 0, 1.3))) != null, "난간")
	var roof := await _put("roof", _on(fl, Vector3(0, 0, 0)))
	assert_true(roof != null, "바닥 위 지붕")
	# 세모 쪽: 벽 → 세모 바닥 → 세모 지붕
	var edges := PieceShapes.deck_edges(true)
	var tw: StructurePiece = null
	for e in edges:
		var at := t.global_transform * e
		if at.origin.distance_to(f.global_position) > 1.6:
			tw = await _put("wall", {"collider": t, "position": at.origin.lerp(t.global_position, 0.15), "normal": Vector3.UP}, at.origin * 2.0)
	assert_true(tw != null)
	var tf := await _put("floor_tri", {"collider": tw, "position": tw.global_position + Vector3(0, 2.9, 0) + (t.global_position - tw.global_position).normalized() * 0.5, "normal": Vector3.UP})
	assert_true(tf != null and tf.global_position.distance_to(t.global_position + Vector3(0, 3, 0)) < 0.01, "세모 토대 위 세모 바닥")
	assert_true(await _put("roof_tri", _on(tf, Vector3.ZERO)) != null, "세모 지붕")
	# 나머지 계단 모양과 세모 바닥 틀은 따로
	for s: String in ["stairs", "stairs_l", "stairs_spiral"]:
		var b := bs.place("foundation", Transform3D(Basis(), Vector3(20 + randi() % 1, 0.1, bs.pieces.size() * 4.0 - 60)), 0.6)
		assert_true(await _put(s, _on(b, Vector3.ZERO)) != null, s)
	assert_true(_ev("floor_tri_frame", _on(tf, Vector3(0, 0, 0.8)))["reason"] != "여기에는 붙일 수 없습니다", "세모 바닥 틀도 바닥에 붙음")


func test_stairs_reach_next_floor() -> void:
	# 꺾이는 계단 셋을 실제로 걸어 올라 다음 층 높이(3m)에 닿는다
	var routes := {
		"stairs_l": [Vector2(-0.85, 2.2), Vector2(-0.85, -0.85), Vector2(1.6, -0.85)],
		"stairs_u": [Vector2(-0.85, 2.2), Vector2(-0.85, -0.85), Vector2(0.85, -0.85), Vector2(0.85, 1.6)],
		"stairs_spiral": [Vector2(0.15, 2.0), Vector2(0.75, 0.6), Vector2(0.9, -0.35), Vector2(0.0, -0.95), Vector2(-0.9, -0.35), Vector2(-0.75, 0.6), Vector2(-0.05, 0.95)],
	}
	var k := 0
	for t: String in routes:
		var o := Vector3(k * 12.0 - 12.0, 0.1, -4)
		k += 1
		bs.place("foundation", Transform3D(Basis(), o), 0.6)
		bs.place(t, Transform3D(Basis(), o))
		await physics_frames(2)
		var pts: Array = routes[t]
		player.velocity = Vector3.ZERO
		player.global_position = o + Vector3(pts[0].x, 0.05, pts[0].y)
		await physics_frames(5)
		var best := 0.0
		for i in range(1, pts.size()):
			var goal := o + Vector3(pts[i].x, 0, pts[i].y)
			for f in 150:
				var d := goal - player.global_position
				if Vector2(d.x, d.z).length() < 0.12:
					break
				player.rotation.y = atan2(-d.x, -d.z)
				player.move_input = Vector2(0, 0.6)
				await get_tree().physics_frame
				best = maxf(best, player.global_position.y - o.y)
		player.move_input = Vector2.ZERO
		assert_gt(best, 2.85, "%s로 오른 높이 %.2f" % [t, best])


## 비스듬히 다가가도(웅크림·걷기·달리기) 계단 첫 칸 옆면을 타고 미끄러지지 않고 올라선다.
func test_oblique_first_step_never_slides_off() -> void:
	var o := Vector3(0, 0.1, -4)
	bs.place("foundation", Transform3D(Basis(), o), 0.6)
	bs.place("stairs_spiral", Transform3D(Basis(), o))
	await physics_frames(2)
	for speed: float in [1.7, 2.8, 5.5]:
		for k in 8:
			player.walk_speed = speed
			player.velocity = Vector3.ZERO
			player.global_position = o + Vector3(-0.2 + k * 0.09, 0.05, 2.0)
			await physics_frames(4)
			for f in 110:
				var d := o + Vector3(0.75, 0, 0.6) - player.global_position
				if Vector2(d.x, d.z).length() < 0.15:
					break
				player.rotation.y = atan2(-d.x, -d.z)
				player.move_input = Vector2(0, 1)
				await get_tree().physics_frame
			assert_gt(player.global_position.y - o.y, 0.5, "속도 %.1f, 시작 %d" % [speed, k])
	player.move_input = Vector2.ZERO


func test_double_door_opens_both_leaves() -> void:
	var f := bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	bs.place("wall_frame", Transform3D(Basis(), Vector3(0, 0.1, 1.5)))
	var d := bs.place("double_door", Transform3D(Basis(), Vector3(0, 0.1, 1.5)))
	assert_true(f != null and d.stability > 0.9)
	player.global_position = Vector3(0, 0.1, 3.5)
	await physics_frames(3)
	var space := bs.get_world_3d().direct_space_state
	for x: float in [-0.7, 0.7]:
		assert_false(space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(x, 1.2, 4), Vector3(x, 1.2, 0), 16)).is_empty(), "닫힘")
	assert_true(GameCommands.build.request_toggle_door(player, d))
	await physics_frames(2)
	for x: float in [-0.7, 0.7]:
		assert_true(space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(x, 1.2, 4), Vector3(x, 1.2, 0), 16)).is_empty(), "열림")
	assert_eq(d.nav_solids().size(), 2)


func test_roof_sides_close_only_open_ends() -> void:
	var roofs: Array[StructurePiece] = []
	for i in 3:
		bs.place("foundation", Transform3D(Basis(), Vector3(i * 3.0, 0.1, 0)), 0.6)
		roofs.append(bs.place("roof", Transform3D(Basis(), Vector3(i * 3.0, 0.1, 0))))
	assert_eq(roofs.map(func(r: StructurePiece) -> int: return r.roof_sides), [1, 0, 2], "양 끝만 막음")
	bs.destroy(roofs[2])
	assert_eq(roofs[1].roof_sides, 2, "옆 지붕이 없어지면 다시 막음")
	# 맞배: 높은 변끼리 맞댄 자리가 소켓에 있다
	var b := bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, -3.0)), 0.6)
	await physics_frames(2)
	var ev := bs.placer.evaluate("roof", _on(b, Vector3(0, 0, 0)), Vector3(0, 0.3, -9), PI)
	assert_true(ev["ok"], ev["reason"])
	assert_gt(ev["xform"].basis.z.dot(Vector3(0, 0, -1)), 0.99, "보는 쪽으로 오르는 방향")


func test_stability_and_collapse() -> void:
	# 기둥처럼 벽만 쌓으면 위로 갈수록 약해지고, 언젠가 더는 못 쌓는다
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	var y := 0.1
	var last := 1.0
	var count := 0
	for i in 40:
		await physics_frames(1)
		var ev := _ev("wall", {"collider": ground if i == 0 else bs.pieces[bs.next_id - 1], "position": Vector3(0, y + 1.0, 1.5), "normal": Vector3.UP, "from": Vector3(0, y + 1.0, 6), "dir": Vector3.FORWARD}, Vector3(0, y, 8))
		if not ev["ok"]:
			assert_eq(ev["reason"], "안정도가 너무 낮습니다", "쌓기 한계")
			break
		assert_lt(ev["stability"], last)
		last = ev["stability"]
		bs.place("wall", ev["xform"], 1.0)
		y += 3.0
		count += 1
	assert_true(count >= 12 and count <= 22, "벽 %d장까지" % count)
	# 가운데가 부서지면 위는 모두 무너진다
	var ids := bs.pieces.keys()
	ids.sort()
	var fell := bs.destroy(bs.pieces[ids[3]])
	assert_eq(fell, count - 3, "그 위 벽이 모두 무너짐")
	assert_eq(bs.pieces.size(), 3)
	# 넓은 방: 네 벽에 걸친 바닥은 튼튼하고, 벽을 하나씩 잃을수록 약해지다 무너진다
	bs.clear_all()
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	var walls: Array[StructurePiece] = []
	for e in PieceShapes.deck_edges(false):
		walls.append(bs.place("wall", Transform3D(Basis(), Vector3(0, 0.1, 0)) * e))
	var fl := bs.place("floor", Transform3D(Basis(), Vector3(0, 3.1, 0)))
	assert_gt(fl.stability, 0.9, "네 벽에 걸친 바닥")
	bs.destroy(walls[0])
	bs.destroy(walls[1])
	bs.destroy(walls[2])
	assert_almost(fl.stability, 0.475, 0.001, "벽 하나만 남음")
	assert_true(bs.pieces.has(fl.piece_id))
	assert_eq(bs.destroy(walls[3]), 1, "마지막 벽이 없으면 무너짐")


func test_rotate_piece() -> void:
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	var w := bs.place("wall", Transform3D(Basis(), Vector3(0, 0.1, 1.5)))
	var st := bs.place("stairs_l", Transform3D(Basis(), Vector3(0, 0.1, 0)))
	player.global_position = Vector3(0, 0.1, 5)
	await physics_frames(2)
	assert_true(GameCommands.build.request_rotate(player, w))
	assert_gt(w.global_basis.z.dot(Vector3(0, 0, -1)), 0.99, "벽 앞뒤 바뀜")
	assert_gt(w.stability, 0.9, "받침 그대로")
	assert_true(GameCommands.build.request_rotate(player, st))
	assert_almost(absf(PiecePlacer._yaw_of(st.global_basis)), PI * 0.5, 0.01, "계단은 90도")
	var f: StructurePiece = bs.pieces[1]
	assert_false(GameCommands.build.request_rotate(player, f), "토대는 못 돌림")


func test_nav_sees_triangles_as_triangles() -> void:
	var t := bs.place("foundation_tri", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	var solids := t.nav_solids()
	assert_eq(solids.size(), 1)
	assert_eq(int(solids[0]["n"]), 3, "세모는 점 3개")
	var o := TerrainChunk.ground_outline(solids[0]["verts"], 0.0)
	assert_eq(o.size(), 3)
	assert_false(Geometry2D.is_point_in_polygon(Vector2(1.3, -1.2), o), "모서리 밖(네모였다면 안)")
	assert_true(Geometry2D.is_point_in_polygon(Vector2(0, 0.5), o))
	assert_true(t.is_nav_walkable())


func test_old_save_keeps_tall_building() -> void:
	# v0.32까지의 저장: 부품 여덟 종·나무~철 등급. 안정도 규칙이 없던 때 지은 높은 집도 불러올 때 무너지지 않는다
	var list: Array = []
	var id := 1
	list.append({"id": id, "type": "foundation", "tier": "wood", "hp": 300.0, "origin": [0, 0.1, 0], "depth": 0.6})
	for i in 26:
		id += 1
		list.append({"id": id, "type": "wall", "tier": "stone" if i % 2 == 0 else "metal", "hp": 500.0, "origin": [0, 0.1 + i * 3.0, 1.5]})
	bs.load_state({"next_id": id + 1, "pieces": JSON.parse_string(JSON.stringify(list))})
	await physics_frames(2)
	assert_eq(bs.pieces.size(), 27, "모두 남음")
	assert_lt(bs.pieces[27].stability, BuildingSystem.COLLAPSE_STABILITY, "시험 의미: 지금 규칙으로는 무너질 높이")


func test_squares_and_triangles_never_overlap() -> void:
	var f := bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.1, 0)), 0.6)
	await physics_frames(2)
	# 네모 옆 자리에 살짝 걸치게 띄워 놓으려 해도 막힌다
	var res := {"xform": Transform3D(Basis(Vector3.UP, 0.4), Vector3(2.4, 0.1, 0))}
	assert_true(PiecePlacer._is_taken("foundation_tri", "foundation", res["xform"], [f] as Array[StructurePiece]), "겹친 자리")
	assert_false(PiecePlacer._is_taken("foundation", "foundation", Transform3D(Basis(), Vector3(3, 0.1, 0)), [f] as Array[StructurePiece]), "맞닿은 옆 칸은 빈 자리")


func test_aiming_cost_in_big_base() -> void:
	# 큰 기지(부품 약 450개) 한가운데에서 미리보기 판정 한 번의 시간
	for x in 8:
		for z in 8:
			var at := Vector3(x * 3.0 - 10.5, 0.1, z * 3.0 - 10.5)
			for t: String in ["foundation", "wall", "floor", "wall"]:
				var p := StructurePiece.new()
				p.setup(bs.next_id, t, "stone", 0.6)
				p.transform = Transform3D(Basis(), at + {"foundation": Vector3.ZERO, "wall": Vector3(0, 0, 1.5), "floor": Vector3(0, 3, 0)}[t])
				bs.add_child(p)
				bs.pieces[bs.next_id] = p
				bs.next_id += 1
	for id: int in bs.pieces:
		bs.pieces[id].supporters = bs.find_supporters(bs.pieces[id].type, bs.pieces[id].global_transform)
	bs.recompute_stability(false)
	await physics_frames(2)
	var worst := {}
	for t: String in ["foundation", "foundation_tri", "wall", "floor", "roof", "stairs"]:
		var t0 := Time.get_ticks_usec()
		for i in 20:
			_ev(t, _look(Vector3(0, 1.7, 4), Vector3(0.3, 0.1, 1.0), bs.pieces[1]))
		worst[t] = (Time.get_ticks_usec() - t0) / 20000.0
	print("    [정보] 미리보기 판정(ms, 부품 %d개): %s" % [bs.pieces.size(), worst])
	for t: String in worst:
		assert_lt(worst[t], 12.0, t)
	var t1 := Time.get_ticks_usec()
	bs.recompute_stability(false)
	print("    [정보] 안정도 다시 계산 %.1fms" % ((Time.get_ticks_usec() - t1) / 1000.0))
