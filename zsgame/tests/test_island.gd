## v0.35: 섬 월드(판 3) — 해안·산맥·강·일주 도로·다리, 물(헤엄·마시기), 지도, 시드.
extends TestCase

const SLOT := "unit_test_island"
## v0.52의 판 7 땅 높이 [x, z, 높이]: 군사시설·발전소 땅, 산, 바다 밑, 들판
const OLD_HEIGHTS := [
	[448.0, -728.0, 5.62856], [-906.0, -734.0, 4.73947], [200.0, -1300.0, 70.48922], [-700.0, -2100.0, -17.27190], [600.0, -1700.0, 6.59904],
]

var cfg: Dictionary
var g: TerrainGen
var isl: IslandMap


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	g = TerrainGen.new(cfg)
	isl = g.island


func after_each() -> void:
	SaveSystem.delete_save(SLOT)
	SaveSystem.pending_new_game = false
	SaveSystem.pending_seed = -1
	SaveSystem.pending_load_slot = ""


## 다리(물 위)인 첫 점 [길 번호, 점 번호].
func _bridge() -> Array:
	for li in isl.roads.lines.size():
		var l := isl.roads.lines[li]
		for i in l.pts.size():
			if l.ground[i] == 0.0:
				return [li, i]
	return []


## 강의 하류 쪽 한 점(깊은 곳).
func _river_point() -> Vector2:
	var l := isl.rivers.lines[0]
	for k in range(l.pts.size() - 30, 0, -1):
		if l.h[k] > isl.sea + 0.3 and l.depth[k] > 1.0:
			return l.pts[k]
	return l.pts[int(l.pts.size() * 0.6)]


# ---------------------------------------------------------------- 설계도

func test_every_seed_makes_a_usable_island() -> void:
	for s: int in [20261217, 1, 3, 77, 4242]:
		var gs := TerrainGen.new(cfg, {}, 3, s)
		var m := gs.island
		var tag := "시드 %d: " % s
		assert_almost(gs.height(0, 0), 0.0, 0.001, tag + "시작점은 평지")
		assert_lt(gs.height(0, 260), m.sea, tag + "남쪽은 바다")
		assert_eq(gs.biome(0, 0) in ["plains", "forest"], true, tag + "시작점은 풀밭")
		var top := 0.0
		var land := 0
		for h in m.land:
			top = maxf(top, h)
			land += 1 if h > m.sea else 0
		assert_gt(top, 85.0, tag + "산이 있음")
		assert_gt(land * m.cell * m.cell / 1e6, 4.0, tag + "섬 넓이(km²)")
		assert_true(m.rivers.lines.size() >= 2, tag + "강 %d개" % m.rivers.lines.size())
		assert_true(m.roads.lines.size() >= 3, tag + "도로 %d개" % m.roads.lines.size())
		assert_true(m.roads.lines[0].closed and m.roads.lines[0].length() > 5000.0, tag + "해안 일주 도로")
		for l in m.rivers.lines:
			for i in range(1, l.h.size()):
				if l.h[i] > l.h[i - 1] + 0.001:
					_fail(tag + "강이 거꾸로 흐름 %d" % i)
					break
			assert_true(absf(l.h[l.h.size() - 1] - m.sea) < 0.01 or l.h[l.h.size() - 1] > m.sea, tag + "바다나 다른 강으로 흘러듦")
		for l in m.roads.lines:
			var worst := 0.0
			for i in range(1, l.h.size()):
				worst = maxf(worst, absf(l.h[i] - l.h[i - 1]) / PathLine.STEP)
			assert_lt(worst, 0.16, tag + "도로 기울기")
		assert_true(gs.atlas.in_town(170.0, -62.0), tag + "첫 마을은 시작 집 뒤 동쪽")
		assert_gt((gs.atlas.first_town()["lots"] as Array).size(), 7, tag + "첫 마을 필지")
		assert_gt(gs.atlas.all_towns().size(), 4, tag + "마을 수")


## 판 8: 한 변 4.5km 지도의 큰 섬. 시작 구역은 그대로이고 도로·마을·시설이 넓게 퍼진다.
func test_large_island_fills_the_new_map() -> void:
	for s: int in [20261217, 1, 77]:
		var gs := TerrainGen.new(cfg, {}, 8, s)
		var m := gs.island
		var tag := "시드 %d: " % s
		assert_almost(m.n * m.cell, 4500.0, 20.0, tag + "지도 한 변")
		var land := 0
		var edge := 0
		for k in m.land.size():
			if m.land[k] > m.sea:
				land += 1
				edge += 1 if k < m.n or k >= m.n * (m.n - 1) or k % m.n in [0, m.n - 1] else 0
		assert_gt(land * m.cell * m.cell / 1e6, 10.0, tag + "섬 넓이(km²)")
		assert_eq(edge, 0, tag + "지도 끝은 모두 바다")
		assert_almost(gs.height(0, 0), 0.0, 0.001, tag + "시작점은 평지")
		assert_lt(gs.height(0, 260), m.sea, tag + "남쪽은 바다")
		assert_true(gs.atlas.in_town(170.0, -62.0), tag + "첫 마을 자리는 그대로")
		assert_gt(m.roads.lines[0].length(), 9000.0, tag + "해안 일주 도로")
		assert_gt(gs.atlas.all_towns().size(), 11, tag + "마을 수")
		var list := gs.atlas.facilities()
		assert_eq(list.size(), 3, tag + "시설")
		for i in list.size():
			for j in i:
				assert_gt((list[i]["center"] as Vector2).distance_to(list[j]["center"]), 600.0, tag + "시설끼리 떨어짐")
		assert_true(gs.atlas.metro() != null, tag + "지하철")


## 예전 판의 저장은 예전 섬 그대로: 기지 밑의 땅이 바뀌면 안 된다(v0.52에서 잰 높이).
func test_older_worlds_keep_the_old_island() -> void:
	for v: int in [3, 7]:
		var old := TerrainGen.new(cfg, {}, v)
		assert_eq([old.island.n, old.island.radius], [209, 1300.0], "판 %d 섬 크기" % v)
	var g7 := TerrainGen.new(cfg, {}, 7)
	for e: Array in OLD_HEIGHTS:
		assert_almost(g7.height(e[0], e[1]), e[2], 0.0005, "판 7 (%s, %s)" % [e[0], e[1]])


func test_same_seed_same_island_other_seed_differs() -> void:
	var a := IslandMap.new(cfg["island"], 5)
	var b := IslandMap.new(cfg["island"], 5)
	var c := IslandMap.new(cfg["island"], 6)
	assert_eq(a.grid, b.grid)
	assert_eq(a.roads.lines[0].pts, b.roads.lines[0].pts)
	assert_true(a.grid != c.grid, "다른 시드 = 다른 섬")
	assert_true(IslandMap.shared(cfg["island"], 5) == IslandMap.shared(cfg["island"], 5), "같은 섬은 한 번만 계산")


## 강·도로·다리·마을이 있는 청크에서 메시 높이(격자 계산)와 height()(점 계산)가 같고, 이웃 청크와 이어진다.
func test_chunk_grid_matches_point_height_and_neighbours() -> void:
	var br := _bridge()
	assert_false(br.is_empty(), "다리가 있음")
	var bp := isl.roads.lines[br[0]].pts[br[1]]
	var list := [g.chunk_of(Vector3(bp.x, 0, bp.y)), Vector2i(2, -1), Vector2i(3, 2)]
	for li in range(1, isl.roads.lines.size()):  # 갈림길
		var p := isl.roads.lines[li].pts[0]
		list.append(g.chunk_of(Vector3(p.x, 0, p.y)))
	for c: Vector2i in list:
		var d := ChunkBuilder.build_chunk(g, c.x, c.y)
		var o := g.chunk_origin(c.x, c.y)
		var hs: PackedFloat32Array = d["grass_src"]["hs"]
		var worst := 0.0
		for j in range(0, 33, 2):
			for i in range(0, 33, 2):
				worst = maxf(worst, absf(hs[j * 33 + i] - g.height(o.x + i * 2.0, o.z + j * 2.0)))
		assert_lt(worst, 0.002, "%s 격자 = 점" % c)
		var right: PackedFloat32Array = ChunkBuilder.build_chunk(g, c.x + 1, c.y)["grass_src"]["hs"]
		var gap := 0.0
		for j in 33:
			gap = maxf(gap, absf(hs[j * 33 + 32] - right[j * 33]))
		assert_lt(gap, 0.002, "%s 옆 청크와 이어짐" % c)


func test_road_surface_lies_on_ground_except_bridges() -> void:
	var checked := 0
	for l in isl.roads.lines:
		for i in range(5, l.pts.size() - 5, 23):
			if l.ground[i] < 1.0:
				continue
			checked += 1
			var p := l.pts[i]
			assert_almost(g.height(p.x, p.y), g.road_height(p.x, p.y), 0.02, "길 가운데 땅 = 길 높이")
			var q := p + l.tan[i].orthogonal() * 3.0
			assert_almost(g.height(q.x, q.y), g.road_height(q.x, q.y), 0.12, "길 가장자리")
	assert_gt(checked, 100)


func test_bridge_clears_water_and_carries_the_player() -> void:
	var br := _bridge()
	var l := isl.roads.lines[br[0]]
	# 다리 한가운데(물이 가장 깊은 점)
	var k: int = br[1]
	var best := 0.0
	for i in range(br[1], mini(br[1] + 14, l.pts.size())):
		var dep := g.water_depth(l.pts[i].x, l.pts[i].y)
		if dep > best:
			best = dep
			k = i
	var p := l.pts[k]
	assert_gt(best, 0.3, "다리 밑에 물이 있음")
	assert_gt(l.h[k] - g.water_level(p.x, p.y), 1.9, "수면에서 다리까지")
	var cm := ChunkManager.new()
	add_child(cm)
	cm.load_around_now(Vector3(p.x, 0, p.y), 1)
	var c := cm.gen.chunk_of(Vector3(p.x, 0, p.y))
	var data := ChunkBuilder.build_chunk(g, c.x, c.y)
	assert_gt((data["road"]["rails"] as Array).size(), 0, "난간")
	var pl: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	pl.use_device_input = false
	add_child(pl)
	pl.global_position = Vector3(p.x, l.h[k] + 0.6, p.y)
	await physics_frames(40)
	assert_true(pl.is_on_floor(), "다리 위에 섬")
	assert_almost(pl.global_position.y, l.h[k], 0.25, "다리 높이")
	assert_false(pl.water.swimming)
	assert_eq(pl.water.depth, 0.0, "다리 위에서는 젖지 않음")
	# 난간 밖으로 걸어 나가지 못함
	var side := l.tan[k].orthogonal()
	pl.rotation.y = atan2(-side.x, -side.y)
	pl.move_input = Vector2(0, 1)
	await physics_frames(150)
	assert_lt(absf((Vector2(pl.global_position.x, pl.global_position.z) - p).dot(side)), 3.7, "난간에 막힘")
	assert_gt(pl.global_position.y, l.h[k] - 0.6)


func test_more_ore_in_mountains() -> void:
	var ore := {"low": 0, "high": 0}
	var chunks := {"low": 0, "high": 0}
	for cz in range(-34, -3, 2):
		for cx in range(-14, 15, 2):
			var b := g.biome(cx * 64.0 + 32.0, cz * 64.0 + 32.0)
			var k := "high" if b in ["hills", "snow"] else ("low" if b in ["plains", "forest"] else "")
			if k == "":
				continue
			chunks[k] += 1
			for o: Dictionary in ChunkBuilder.place_objects(g, cx, cz, g.chunk_ctx(cx, cz)):
				ore[k] += 1 if o["kind"] in ["iron", "sulfur"] else 0
	assert_gt(chunks["high"], 15, "산 청크 수")
	assert_gt(float(ore["high"]) / chunks["high"], 3.0 * ore["low"] / chunks["low"], "청크당 광맥: 산 %.1f / 평지 %.1f" % [float(ore["high"]) / chunks["high"], float(ore["low"]) / chunks["low"]])


# ---------------------------------------------------------------- 물

func test_water_levels_and_objects_stay_dry() -> void:
	assert_eq(g.water_depth(0, 0), 0.0, "시작점은 마른 땅")
	assert_gt(g.water_depth(0, 300), 1.0, "바다")
	var rp := _river_point()
	assert_gt(g.water_depth(rp.x, rp.y), 0.8, "강 한가운데")
	assert_gt(g.water_level(rp.x, rp.y), isl.sea, "강 수면은 바다보다 높음")
	assert_eq(TerrainGen.new(cfg, {}, 2).water_depth(0, 300), 0.0, "예전 월드에는 물이 없음")
	var c := g.chunk_of(Vector3(rp.x, 0, rp.y))
	var seen := 0
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			var d := ChunkBuilder.build_chunk(g, c.x + dx, c.y + dz)
			var o := g.chunk_origin(c.x + dx, c.y + dz)
			for ob: Dictionary in d["objects"]:
				seen += 1
				assert_eq(g.water_depth(o.x + ob["pos"].x, o.z + ob["pos"].z), 0.0, "나무·바위는 물 밖에 " + str(ob["id"]))
	assert_gt(seen, 20)


func test_deep_water_is_not_walkable_for_zombies() -> void:
	var c := Vector2i(0, 4)  # 남쪽 바다
	var d := ChunkBuilder.build_chunk(g, c.x, c.y)
	assert_gt((d["water"]["verts"] as PackedVector3Array).size(), 0, "바다 면")
	for v: Vector3 in d["nav_faces"]:
		assert_gt(v.y, isl.sea - ChunkBuilder.WADE_DEPTH - 0.01, "깊은 물속은 길찾기에서 빠짐")
	assert_eq((ChunkBuilder.build_chunk(g, 0, 12)["nav_faces"] as PackedVector3Array).size(), 0, "먼바다에는 걸을 곳이 없음")


func _player_at(at: Vector3) -> Player:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.load_around_now(at, 1)
	var pl: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	pl.use_device_input = false
	add_child(pl)
	pl.global_position = at
	return pl


func test_player_floats_swims_and_walks_out() -> void:
	var z := 100.0
	while g.height(0, z) > isl.sea - 2.6:
		z += 1.0
	var pl := _player_at(Vector3(0, isl.sea + 1.0, z))
	await physics_frames(150)
	assert_true(pl.water.swimming, "헤엄")
	assert_almost(pl.water.depth, WaterSense.FLOAT_DEPTH, 0.12, "수면에 떠 있음")
	assert_gt(pl.get_eye_position().y, isl.sea, "눈은 물 밖")
	assert_false(pl.try_attack()["attacked"], "헤엄치며 휘두를 수 없음")
	assert_lt(pl.senses.local_temperature(), WorldTime.ambient_temperature() - 5.0, "찬물")
	# 북쪽(육지)으로 헤엄쳐 걸어 나온다
	pl.rotation.y = 0.0
	pl.move_input = Vector2(0, 1)
	var start := pl.global_position.z
	await physics_frames(60)
	var v := (start - pl.global_position.z)
	assert_true(v > 0.8 and v < pl.walk_speed * 0.8, "걷기보다 느리게 헤엄 %.2fm/s" % v)
	for i in 70:
		await physics_frames(30)
		if pl.water.depth <= 0.0:
			break
	assert_eq(pl.water.depth, 0.0, "뭍으로 나옴")
	assert_true(pl.is_on_floor())
	assert_gt(pl.water.wet_left, 0.0, "한동안 젖어 있음")


func test_drink_river_but_not_sea() -> void:
	var l := isl.rivers.lines[0]
	var rp := _river_point()
	var k := l.pts.find(rp)
	var bank := rp + l.tan[k].orthogonal() * (l.half_w[k] + 1.0)
	var pl := _player_at(Vector3(bank.x, g.height(bank.x, bank.y) + 0.1, bank.y))
	await physics_frames(20)
	var to := rp - bank
	pl.rotation.y = atan2(-to.x, -to.y)
	pl.head.rotation.x = deg_to_rad(-55)
	await physics_frames(5)
	assert_true(pl.get_focused() == pl.water, "강물을 바라봄")
	assert_true(pl.water.get_interaction_prompt().contains("강물"), pl.water.get_interaction_prompt())
	pl.stats.thirst = 30.0
	pl.stats.rng.seed = 7
	assert_true(pl.try_interact())
	assert_true(pl.stats.thirst > 30.0, "갈증이 풀림(배탈이 나도 조금은)")
	pl.stats.thirst = 100.0
	assert_false(GameCommands.gather.request_drink_river(pl), "목마르지 않으면 안 마심")
	# 바다
	var z := 100.0
	while g.height(0, z) > isl.sea + 0.1:
		z += 0.5
	assert_true(pl.water.look(pl, Vector3(0, isl.sea + 1.6, z), Vector3(0, -0.8, 0.6).normalized()))
	assert_true(pl.water.get_interaction_prompt().contains("바닷물"))
	pl.stats.thirst = 30.0
	pl.water.interact(pl)
	assert_eq(pl.stats.thirst, 30.0, "바닷물은 못 마심")


func test_cannot_build_in_deep_water() -> void:
	var z := 100.0
	while g.height(0, z) > isl.sea - 2.0:
		z += 1.0
	_player_at(Vector3(0, isl.sea, z))
	var bs := BuildingSystem.new()
	add_child(bs)
	assert_true(bs.placer.too_deep(Vector3(0, isl.sea - 1.8, z)), "깊은 바다")
	assert_false(bs.placer.too_deep(Vector3(0, 0, 0)), "마른 땅")
	var br := _bridge()
	var l := isl.roads.lines[br[0]]
	assert_false(bs.placer.too_deep(Vector3(l.pts[br[1]].x, l.h[br[1]] + 3.0, l.pts[br[1]].y)), "수면보다 높은 곳은 괜찮음")


# ---------------------------------------------------------------- 저장·시드·지도

func test_seed_saved_and_old_worlds_still_open() -> void:
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = 77
	var cm := ChunkManager.new()
	add_child(cm)
	assert_eq(cm.gen.seed_value, 77, "새 게임에서 고른 시드")
	assert_eq(SaveSystem.pending_seed, -1, "한 번만 쓰임")
	var st := cm.save_state()
	assert_eq([int(st["world"]), int(st["seed"])], [TerrainGen.LATEST_WORLD, 77])
	var h := cm.gen.height(300, -500)
	SaveSystem.pending_new_game = false
	var other := ChunkManager.new()
	add_child(other)
	assert_eq(other.gen.seed_value, int(cfg["seed"]), "기본 섬")
	other.load_state(st)
	assert_eq(other.gen.seed_value, 77, "저장에 적힌 섬으로 바뀜")
	assert_almost(other.gen.height(300, -500), h, 0.0001)
	for v: int in [2, 1]:
		other.load_state({"seed": int(cfg["seed"]), "states": {}, "world": v})
		assert_eq(other.gen.world_version, v, "예전 저장은 그 판 그대로")
		assert_true(other.gen.island == null)
		assert_eq(other.horizon.get_children().filter(func(n: Node) -> bool: return not n.is_queued_for_deletion()).size(), 0, "예전 월드에는 먼 풍경 없음")


## 이어하기는 기본 섬을 거치지 않고 저장에 적힌 월드로 바로 시작한다.
func test_continue_starts_in_the_saved_world() -> void:
	SaveSystem.pending_load_slot = SLOT
	assert_eq(SaveSystem.take_start_world(), [0, -1] as Array[int], "저장이 없으면 기본 월드")
	assert_eq(SaveSystem.save_game(SLOT), OK)
	assert_eq(SaveSystem.take_start_world(), [0, -1] as Array[int], "월드가 없는 저장")
	var cm := ChunkManager.new()
	SaveSystem.pending_load_slot = ""
	add_child(cm)
	cm.rebuild_world(5, 4242)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	SaveSystem.pending_load_slot = SLOT
	assert_eq(SaveSystem.take_start_world(), [5, 4242] as Array[int])
	var other := ChunkManager.new()
	add_child(other)
	SaveSystem.pending_load_slot = ""
	assert_eq([other.gen.world_version, other.gen.seed_value], [5, 4242])


func test_horizon_hides_loaded_chunks() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.load_around_now(Vector3(0, 0, -200), 1)
	cm.horizon.update_mask(cm.chunks)
	var c := cm.gen.chunk_of(Vector3(0, 0, -200))
	assert_true(cm.horizon.is_hidden_at(c), "둘레까지 올라온 청크 자리는 먼 땅을 가림")
	assert_false(cm.horizon.is_hidden_at(c + Vector2i(1, 0)), "가장자리는 겹쳐 그림")
	assert_false(cm.horizon.is_hidden_at(c + Vector2i(5, 0)))


func test_map_picture_grid_names_and_toggle() -> void:
	var view := MapView.new()
	view.size = Vector2(520, 520)
	add_child(view)
	view.set_gen(g)
	view.finish_now()
	assert_true(view.is_drawn())
	var img := MapView.paint(g)
	var at := func(p: Vector2) -> Color:
		return img.get_pixelv(Vector2i((p - view.world_rect().position) / view.world_rect().size * img.get_width()))
	var sea: Color = at.call(Vector2(0, 230))
	var land: Color = at.call(Vector2(0, -40))
	assert_gt(sea.b, sea.r + 0.05, "바다는 파랗게")
	assert_gt(land.g, land.b + 0.05, "땅은 풀색")
	assert_eq(view.cell_name(view.world_rect().position + Vector2(1, 1)), "A1")
	assert_eq(view.cell_name(view.world_rect().position + Vector2(MapView.GRID_M * 2.5, MapView.GRID_M * 4.5)), "C5")
	assert_eq(view.cell_name(Vector2(99999, 0)), "-")
	assert_eq([MapView.column_name(25), MapView.column_name(26), MapView.column_name(30)], ["Z", "AA", "AE"])
	# 확대: 가리킨 땅은 제자리에 있고, 끌어도 섬 지도 밖은 보이지 않는다
	assert_eq(view.visible_rect(), view.world_rect())
	var under := view.to_world(Vector2(300, 200))
	view.zoom_at(Vector2(300, 200), 3.0)
	assert_almost(view.visible_rect().size.x, view.world_rect().size.x / 3.0, 0.01)
	assert_lt(view.to_map(under).distance_to(Vector2(300, 200)), 0.1)
	view.pan(Vector2(99999, 0))
	assert_almost(view.visible_rect().position.x, view.world_rect().position.x, 0.01)
	view.zoom_at(Vector2(10, 10), 0.01)
	assert_eq(view.visible_rect(), view.world_rect(), "끝까지 줄이면 섬 전체")
	# HUD에서 열고 닫기
	var cm := ChunkManager.new()
	add_child(cm)
	var hud: Node = load("res://game/ui/hud.gd").new()
	add_child(hud)
	await process_frames(1)
	hud.set_map_open(true)
	assert_true(hud.map_open and hud.map_screen.visible)
	hud.set_inventory_open(true)
	assert_true(not hud.map_open and not hud.map_screen.visible, "인벤토리를 열면 지도가 닫힘")
	hud.set_inventory_open(false)
	cm.rebuild_world(2)
	hud.set_map_open(true)
	assert_false(hud.map_open, "예전 월드에는 지도 없음")


func test_new_game_panel_picks_seed() -> void:
	var p := NewGamePanel.new()
	add_child(p)
	assert_eq(p.get_seed(), int(cfg["seed"]), "기본 섬에서 시작")
	p.seed_edit.text = "12a3"
	p._on_text("12a3")
	assert_eq(p.seed_edit.text, "123", "숫자만")
	assert_eq(p.get_seed(), 123)
	p._on_text("")
	assert_eq(p.get_seed(), int(cfg["seed"]), "비우면 기본 섬")
	p._on_random()
	assert_true(p.get_seed() >= 1 and p.get_seed() <= NewGamePanel.MAX_SEED)
	p.view.finish_now()
	assert_eq(p.view.gen.seed_value, p.get_seed(), "미리보기도 그 섬")
	assert_true(p.view.is_drawn())
	var got: Array = []
	p.started.connect(func(s: int) -> void: got.append(s))
	p._on_start()
	assert_eq(got, [p.get_seed()])
	p.view.finish_now()
