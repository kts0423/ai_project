## 높은 담·대문·철조망·간판을 진짜 섬에 게임과 같은 배치 판정으로 세우고 찍는다(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_outer.tscn -- --out=/경로 [--only=yard,ui,wall,cost] [--side=4(한 변의 칸 수)] [--slope(비탈에)] [--lang=en]
extends "res://tools/capture_garage.gd"

var side := 4


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--side="):
			side = int(arg.substr(7))
		elif arg.begins_with("--lang="):
			TranslationServer.set_locale(arg.substr(7))
	var pick: PackedStringArray = ["yard"]
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--only="):
			pick = arg.substr(7).split(",")
	set_meta("pick", pick)
	await super()


## 부모의 장면 이름 대신 이 도구의 장면을 돌린다(부모 _ready가 only에 있는 것만 부르므로 여기서 가로챈다).
func _frames(n: int) -> void:
	await super(n)
	if has_meta("pick") and n == 10:
		var pick: PackedStringArray = get_meta("pick")
		remove_meta("pick")
		only = []
		for s in pick:
			await call("_do_" + s)


## 한 변 side칸 네모를 담 끝을 겨눠 가며 이어 세운다. 앞쪽 가운데는 대문. 세운 부품들.
func _ring(at: Vector3, tier: String) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	var half := side * 3.0
	var start := at + Vector3(-half + 3.0, 0, half)
	var viewer := at
	var h := _hit(start)
	h["from"] = viewer
	h["dir"] = Vector3.FORWARD
	var first := await _put("outer_wall", h, viewer, PI)
	if first == null:
		return out
	first.set_tier(tier)
	out.append(first)
	for i in range(1, side * 4):
		var last := out[-1]
		var ends := OuterShapes.ends(last.global_transform)
		var tip := ends[0]
		if out.size() == 1:
			tip = ends[0] if ends[0].x > ends[1].x else ends[1]
		elif OuterShapes.ends(out[-2].global_transform).any(func(e: Vector3) -> bool: return Vector2(e.x - tip.x, e.z - tip.z).length() < 0.6):
			tip = ends[1]
		var dir: Vector3 = [Vector3.RIGHT, Vector3.FORWARD, Vector3.LEFT, Vector3.BACK][i / side]
		var g := _hit(tip + dir * 1.8)
		var type := "outer_gate" if i == side / 2 else "outer_wall"
		var p := await _put(type, g, viewer, 0.0)
		if p == null and type == "outer_gate":
			p = await _put("outer_wall", g, viewer, 0.0)
		if p == null:
			return out
		p.set_tier(tier)
		out.append(p)
	return out


## 가운데가 at인 네모의 높이 차이가 want에 가장 가까운 자리.
func _site(want: float) -> Vector3:
	if want <= 0.0:
		return _flat(side * 6.0)
	var g := cm.gen
	var here := Vector2(player.global_position.x, player.global_position.z)
	var best := Vector3.ZERO
	var best_s := INF
	for ring in range(4, 30):
		for k in 24:
			var p := here + Vector2.from_angle(k * TAU / 24.0) * ring * 12.0
			var hs: Array[float] = []
			var wet := false
			for i in 9:
				var q := p + Vector2(i % 3 - 1, i / 3 - 1) * side * 3.0
				hs.append(g.height(q.x, q.y))
				wet = wet or g.water_depth(q.x, q.y) > 0.0
			var s := absf(hs.max() - hs.min() - want)
			if s < best_s and not wet and g.atlas.facility_at(p.x, p.y, 40.0).is_empty() and not g.atlas.in_town(p.x, p.y):
				best_s = s
				best = Vector3(p.x, g.height(p.x, p.y), p.y)
	print("[자리] %s 높이차 %.1fm에서 %.1f 벗어남" % [best.round(), want, best_s])
	return best


func _prepare(want := 0.0) -> Vector3:
	var at := _site(want)
	await _go(at + Vector3(0, 0.8, 0))
	_clear(at, side * 4.6 + 4.0)
	await _frames(4)
	return at


func _do_yard() -> void:
	var slope := "--slope" in OS.get_cmdline_user_args()
	var at := await _prepare(5.0 if slope else 0.0)
	var walls := await _ring(at, "wood")
	var half := side * 3.0
	print("[담] %d칸, 닫힘 %s, 높이 %s" % [walls.size(), bs.walled_in(at + Vector3.UP), walls.map(func(p: StructurePiece) -> float: return snappedf(p.global_position.y - at.y, 0.1))])
	for i in walls.size():
		if i % side >= side / 2 and i / side == 1 or walls[i].is_outer_gate():
			walls[i].set_tier("stone") if not walls[i].is_outer_gate() else null
		if i / side != 2:
			await _put("wire_top", {"collider": walls[i], "position": walls[i].global_position + Vector3.UP * 2, "normal": Vector3.BACK}, at, 0.0)
	for p in walls:
		if p.is_outer_gate():
			p.set_open(true, p.to_global(Vector3(0, 0, 4)))
	var gate := walls.filter(func(p: StructurePiece) -> bool: return p.is_outer_gate())
	if not gate.is_empty():
		var g: StructurePiece = gate[0]
		var by := g.to_global(Vector3(-5.2, 1.7, 0.24))
		await _frames(2)
		var hit := get_viewport().world_3d.direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(by + g.global_basis.z * 2.0, by - g.global_basis.z, 16))
		var s := await _put("sign_wall", hit, by, 0.0)
		if s != null:
			s.set_mark(0)
		var post := await _put("sign_post", _hit(g.to_global(Vector3(4.2, 0, 2.6))), g.to_global(Vector3(4.2, 0, 8)), 0.0)
		if post != null:
			post.set_mark(13)
			post.set_decor("", "red")
		var big := await _put("sign_large", _hit(g.to_global(Vector3(-6.5, 0, 3.2))), g.to_global(Vector3(-6.5, 0, 8)), 0.0)
		if big != null:
			big.set_mark(8)
	await _frames(30)
	var tag := "slope" if slope else "yard"
	await _shot("outer_%s_front" % tag, at + Vector3(5, 3.2, half + 13), at + Vector3(-1, 2.2, half))
	await _shot("outer_%s_above" % tag, at + Vector3(half + 14, 17, half + 14), at)
	await _shot("outer_%s_inside" % tag, at + Vector3(half * 0.4, 1.8, -half * 0.6), at + Vector3(-1, 2.0, half))


func _do_wall() -> void:
	var at := await _prepare()
	var o := at + Vector3.UP * 0.1
	bs.place("foundation", Transform3D(Basis(), o), 0.8)
	bs.place("foundation", Transform3D(Basis(), o + Vector3(3, 0, 0)), 0.8)
	var a := bs.place("wall", Transform3D(Basis(), o + Vector3(0, 0, -1.5)))
	bs.place("wall", Transform3D(Basis(), o + Vector3(3, 0, -1.5)))
	await _frames(3)
	var n := Vector3.BACK
	for e: Array in [["frame_large", 0.2, 1.6, 0], ["frame_small", 1.75, 1.8, 3], ["sign_wall", 3.2, 1.9, 6], ["sign_hanging", 4.2, 2.2, 5]]:
		var p := await _put(e[0], {"collider": a, "position": o + Vector3(e[1], e[2], -1.4), "normal": n}, o + Vector3(0, 1, 3), 0.0)
		if p != null:
			p.set_mark(e[3])
	await _shot("outer_signs", o + Vector3(1.2, 1.8, 2.6), o + Vector3(1.9, 1.6, -1.4))


func _do_ui() -> void:
	var at := await _prepare()
	for t: String in ["fortify", "furnishing"]:
		player.tech.unlocked[t] = true
	for e: Array in [["building_plan", 1], ["wood", 150], ["stone", 60], ["metal_plate", 3], ["scrap_metal", 8]]:
		player.inventory.add_item(e[0], e[1])
	GameCommands.items.request_equip(player, "building_plan")
	var bm := player.build
	bm.select_type("outer_wall")
	var w := await _put("outer_wall", _hit(at + Vector3(-3, 0, -5)), at, 0.0)
	_look(at + Vector3(0.5, 1.6, 0.5), at + Vector3(1.6, 0.0, -4.2))
	await _frames(8)
	print("[화면] ", bm.last_eval["ok"], " ", bm.last_eval["reason"], " 이어짐 ", (bm.last_eval["xform"] as Transform3D).origin.distance_to(w.global_position))
	await _shot("outer_ghost")
	bm.open_menu()
	bm.menu.point_at(1)
	await _shot("outer_menu")
	bm.menu.close()
	var s := await _put("sign_post", _hit(at + Vector3(0.6, 0, -1.4)), at + Vector3(0.6, 0, 2), 0.0)
	s.interact(player)
	bm.menu.point_at(13)
	await _shot("outer_marks")
	bm.menu.close()


## 큰 외곽의 비용: 세우는 동안과 세운 뒤의 프레임, 대문 여닫기, 그리기 호출.
func _do_cost() -> void:
	var at := await _prepare()
	var eye := at + Vector3(side * 3.0 + 14, 14, side * 3.0 + 14)
	var before := await _drawn(eye, at)
	var walls := await _ring(at, "wood")
	for i in walls.size():
		if i % 2 == 0:
			walls[i].set_tier("stone")
		await _put("wire_top", {"collider": walls[i], "position": walls[i].global_position, "normal": Vector3.BACK}, at, 0.0)
	await _frames(60)
	print("[담] %d칸, 닫힘 %s" % [walls.size(), bs.walled_in(at + Vector3.UP)])
	var after := await _drawn(eye, at)
	print("[그리기] 담 앞 %s → 뒤 %s (물체, 삼각형, 호출)" % [before, after])
	var t := Time.get_ticks_usec()
	for i in 200:
		bs.walled_in(at + Vector3(i % 9, 0, i % 7))
	print("[비용] walled_in %.3fms" % ((Time.get_ticks_usec() - t) / 200000.0))
	t = Time.get_ticks_usec()
	for i in 50:
		bs.placer.evaluate("outer_wall", _hit(at + Vector3(i * 0.1, 0, 0)), at, 0.0)
	print("[비용] 놓을 자리 판정 %.3fms" % ((Time.get_ticks_usec() - t) / 50000.0))
	var gate: StructurePiece = walls.filter(func(p: StructurePiece) -> bool: return p.is_outer_gate())[0]
	var fc: RefCounted = load("res://tools/frame_cost.gd").new()
	fc.start()
	for i in 600:
		if i % 60 == 0:
			gate.set_open(not gate.is_open, at)
		var t0 := Time.get_ticks_usec()
		await get_tree().process_frame
		fc.add(Time.get_ticks_usec() - t0)
	fc.report("대문 10번 여닫기")


func _drawn(from: Vector3, to: Vector3) -> Array:
	if DisplayServer.get_name() == "headless":
		return []
	var cam := Camera3D.new()
	cam.fov = 70.0
	add_child(cam)
	cam.look_at_from_position(from, to)
	cam.current = true
	get_viewport().disable_3d = false
	for i in 4:
		await get_tree().process_frame
	var vp := get_viewport().get_viewport_rid()
	var out: Array = []
	for info: int in [RenderingServer.VIEWPORT_RENDER_INFO_OBJECTS_IN_FRAME, RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME, RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME]:
		out.append([RenderingServer.viewport_get_render_info(vp, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE, info), RenderingServer.viewport_get_render_info(vp, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW, info)])
	get_viewport().disable_3d = true
	cam.free()
	player.camera.current = true
	return out
