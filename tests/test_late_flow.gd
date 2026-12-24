## 중반 이후 흐름에서 고친 것: 다리 길찾기, 말을 탄 동안 건축 끄기, 긴 글 줄바꿈, 부족한 재료 글, 열차 제동 거리, 제작법 고르기 창.
extends TestCase


## 다리 한가운데를 지나는 청크 경계에서도 길이 이어진다(좀비가 다리를 건널 수 있음).
func test_bridges_connect_across_chunks() -> void:
	var g := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"])
	var rn := g.roads
	var seam := Vector3.INF
	var along := Vector2.ZERO
	for road in rn.roads_near(-2300, -2300, 2300, 2300, 0.0):
		var last := Vector2i.MAX
		for i in rn.steps_in(road, Rect2(-2300, -2300, 4600, 4600), 2.0):
			var at := rn.point(road, i * 2.0)
			var c := g.chunk_of(Vector3(at.x, 0, at.y))
			var deep := g.road_height(at.x, at.y) - g.height(at.x, at.y) > 2.0
			if rn.is_bridge(road, i * 2.0) and deep and last != Vector2i.MAX and c != last:
				seam = Vector3(at.x, g.road_height(at.x, at.y), at.y)
				along = (at - rn.point(road, i * 2.0 - 2.0)).normalized()
			last = c
	assert_true(seam != Vector3.INF, "청크 경계에 걸친 다리가 있음")
	var cm := ChunkManager.new()
	add_child(cm)
	cm.load_around_now(seam, 1)
	var map := cm.get_world_3d().navigation_map
	var a := seam - Vector3(along.x, 0, along.y) * 5.0
	var b := seam + Vector3(along.x, 0, along.y) * 5.0
	var length := INF
	for k in 40:
		await physics_frames(10)
		var path := NavigationServer3D.map_get_path(map, a, b, true)
		length = 0.0
		for i in range(1, path.size()):
			length += path[i].distance_to(path[i - 1])
		if path.size() > 1 and path[-1].distance_to(b) < 1.5 and length < 14.0:
			break
		length = INF
		OS.delay_msec(50)
	assert_true(length < 14.0, "다리 위 경계 %s를 곧장 건넘" % seam.round())


## 비스듬히 놓은 집의 문틀로도 길이 이어진다.
func test_slanted_doorway_stays_open() -> void:
	var blocked: PackedStringArray = []
	for deg in range(0, 90, 10):
		for k in 3:
			var nm := NavigationMesh.new()
			nm.agent_radius = 0.5
			nm.agent_max_slope = 40.0
			nm.agent_max_climb = 0.5
			nm.border_size = 1.0
			nm.edge_max_error = 1.0
			TerrainChunk.set_bake_bounds(nm, 16.0)
			var src := NavigationMeshSourceGeometryData3D.new()
			src.add_faces(PackedVector3Array([Vector3(-4, 0, -4), Vector3(20, 0, -4), Vector3(20, 0, 20), Vector3(-4, 0, -4), Vector3(20, 0, 20), Vector3(-4, 0, 20)]), Transform3D.IDENTITY)
			var home := Transform3D(Basis(Vector3.UP, deg_to_rad(deg)), Vector3(8.0 + k * 0.09, 0.3, 8.0 + k * 0.13))
			TerrainChunk.add_structures_to_source(src, _solids("foundation", home, true))
			for side in 4:
				var at := home * Transform3D(Basis(Vector3.UP, side * PI * 0.5), Vector3.ZERO) * Transform3D(Basis(), Vector3(0, 0, 1.5))
				TerrainChunk.add_structures_to_source(src, _solids("doorway" if side == 0 else "wall", at, false))
			NavigationServer3D.bake_from_source_geometry_data(nm, src)
			var map := NavigationServer3D.map_create()
			NavigationServer3D.map_set_active(map, true)
			NavigationServer3D.map_set_use_async_iterations(map, false)
			var region := NavigationServer3D.region_create()
			NavigationServer3D.region_set_use_async_iterations(region, false)
			NavigationServer3D.region_set_map(region, map)
			NavigationServer3D.region_set_navigation_mesh(region, nm)
			NavigationServer3D.map_force_update(map)
			var out := home * Vector3(0, 0, 3.2)
			var path := NavigationServer3D.map_get_path(map, home.origin, out, true)
			if path.is_empty() or path[-1].distance_to(out) > 0.8:
				blocked.append("%d도 %d" % [deg, k])
			NavigationServer3D.free_rid(region)
			NavigationServer3D.free_rid(map)
	assert_eq(blocked.size(), 0, "막힌 문틀: " + ", ".join(blocked))


func _solids(type: String, xf: Transform3D, walkable: bool) -> Array:
	return PieceShapes.solids(type).map(func(s: Dictionary) -> Dictionary: return {"verts": xf * (s["verts"] as PackedVector3Array), "n": s["n"], "walkable": walkable})


func _player_arena() -> Player:
	return TestHelpers.make_arena(self)["player"]


func test_no_building_while_riding() -> void:
	var p := _player_arena()
	await physics_frames(3)
	p.inventory.add_item("building_plan", 1)
	GameCommands.items.request_equip(p, "building_plan")
	assert_true(p.build.active, "설계도를 들면 건축")
	var sys := AnimalSystem.new()
	sys.enabled = false
	p.get_parent().add_child(sys)
	var h := sys.spawn("horse", p.global_position + Vector3(1.3, 0, 0), 0, 1000)
	h.ride.saddled = true
	assert_true(GameCommands.rides.request_horse(p, h), "말에 탐")
	assert_false(p.build.active, "타면 건축이 꺼짐")
	h.ride.dismount()
	assert_true(p.build.active, "내리면 다시 켜짐")


func test_words_wrap_only_at_spaces() -> void:
	var l := Label.new()
	add_child(l)
	var text := "작업대 곁에서 연구 목록 맨 위의 작업대 키우기를 누르세요\n둘째 줄"
	var out := L.wrap_words(l, text, 160.0)
	assert_gt(out.count("\n"), 1, "폭을 넘으면 줄을 바꿈")
	assert_eq(out.replace("\n", " "), text.replace("\n", " "), "낱말은 그대로")
	for line in out.split("\n"):
		assert_true(l.get_theme_font("font").get_string_size(line, HORIZONTAL_ALIGNMENT_LEFT, -1, l.get_theme_font_size("font_size")).x <= 160.0 or not line.contains(" "), line)
	assert_eq(L.josa("리스 (요리사)이(가) 쓰러짐"), "리스 (요리사)가 쓰러짐")


func test_lack_text_lists_only_what_is_missing() -> void:
	var p := _player_arena()
	p.inventory.add_item("wood", 30)
	p.inventory.add_item("gear", 1)
	assert_eq(GameCommands.craft.lack_text(p, {"wood": 20, "gear": 4}), "%s 1/4" % ItemDB.get_display_name("gear"))


func test_train_stopping_distance() -> void:
	var m := MetroSystem.new()
	m.v = 20.0
	assert_almost(m.stopping_distance(), 400.0 / (2.0 * float(MetroSystem.cfg()["brake"])), 0.01)
	m.free()


func test_hud_hides_behind_the_ending() -> void:
	var hud := load("res://game/ui/hud.gd").new() as CanvasLayer
	add_child(hud)
	EventBus.rescue_arrived.emit({})
	assert_false(hud.visible, "엔딩 뒤에서는 안내 글을 숨김")
	EventBus.ui_blocking_changed.emit(false)
	assert_true(hud.visible, "계속하면 다시 보임")
