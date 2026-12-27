## v0.62: 작은 볼거리(월드 판 12) — 자리와 자료, 발견과 지도 기록, 쌍안경, 숨긴 물건 쪽지, 드럼통, 저장.
extends TestCase

const SLOT := "test_places"
const SEEDS := [20261217, 1, 5]

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var places: PlaceSystem
var notes: Array[String] = []


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	notes.clear()
	EventBus.notification.connect(_note)


func after_each() -> void:
	EventBus.notification.disconnect(_note)
	SaveSystem.delete_save(SLOT)
	if is_instance_valid(world):
		world.free()
	world = null


func _note(t: String) -> void:
	notes.append(t)


func _open() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	var sp: ZombieSpawner = world.get_node("ZombieSpawner")
	sp.enabled = false
	sp.max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	places = PlaceSystem.find(get_tree())


func _kind(kind: String) -> Dictionary:
	for f: Dictionary in cm.gen.atlas.places():
		if f["kind"] == kind:
			return f
	return {}


func _go(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	player.global_position = at
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _at(f: Dictionary, local: Vector3) -> Vector3:
	return (f["xform"] as Transform3D) * local


# ---------------------------------------------------------------- 자리와 자료

func test_places_fill_the_empty_land_without_touching_anything() -> void:
	for s: int in SEEDS:
		var tag := "시드 %d: " % s
		var g := TerrainGen.new(cfg, {}, 12, s)
		var old := TerrainGen.new(cfg, {}, 11, s)
		assert_true(old.atlas.places().is_empty(), tag + "판 11 저장에는 없음")
		assert_eq(g.atlas.facilities().size(), old.atlas.facilities().size(), tag + "큰 시설은 그대로")
		assert_eq(g.atlas.all_towns().size(), old.atlas.all_towns().size(), tag + "마을은 그대로")
		var list := g.atlas.places()
		var kinds := {}
		var ids := {}
		for f: Dictionary in list:
			kinds[f["kind"]] = true
			ids[f["id"]] = true
		assert_gt(list.size(), 30, tag + "볼거리 수")
		assert_eq(kinds.size(), PlaceGen.kinds_in(12).size(), tag + "모든 종류가 있음")
		assert_eq(ids.size(), list.size(), tag + "번호가 겹치지 않음")
		for i in list.size():
			var f: Dictionary = list[i]
			var own := FacilityGen.bounds(f, f["lhalf"])
			for j in range(i + 1, list.size()):
				assert_gt((f["center"] as Vector2).distance_to(list[j]["center"]), 209.0, tag + "볼거리끼리 떨어짐")
			for o: Dictionary in g.atlas.facilities():
				assert_false(own.intersects(o["reach_rect"]), tag + "%s와 %s가 안 겹침" % [f["id"], o["kind"]])
			for t: Dictionary in g.atlas.all_towns():
				assert_false(own.intersects(t["bbox"]), tag + "%s가 마을과 안 겹침" % f["id"])
			for lx: float in [-1.0, 0.0, 1.0]:
				for lz: float in [-1.0, 0.0, 1.0]:
					var w := FacilityGen.to_world(f, Vector2(lx, lz) * (f["lhalf"] as Vector2))
					assert_almost(g.height(w.x, w.y), f["pad_h"], 0.12, tag + f["id"] + " 땅이 평평함")
					assert_lt(g.water_depth(w.x, w.y), 0.01, tag + f["id"] + " 물이 없음")
		var again := TerrainGen.new(cfg, {}, 12, s)
		assert_eq(again.atlas.places().map(func(f: Dictionary) -> Vector2: return f["center"]), list.map(func(f: Dictionary) -> Vector2: return f["center"]), tag + "같은 시드면 같은 자리")


## 판 13: 포구·앞바다의 작은 섬·해상 시추대가 더해지고, 판 12의 자리는 그대로다.
func test_world_13_adds_places_at_sea() -> void:
	for s: int in SEEDS:
		var tag := "시드 %d: " % s
		var g := TerrainGen.new(cfg, {}, 13, s)
		var m := g.island
		assert_eq(m.islets.size(), int(cfg["island_sea"]["islets"]["count"]), tag + "작은 섬 수")
		assert_true(TerrainGen.new(cfg, {}, 12, s).island.islets.is_empty(), tag + "판 12에는 없음")
		var seen := {}
		for f: Dictionary in g.atlas.places():
			seen[f["kind"]] = seen.get(f["kind"], 0) + 1
			var c: Vector2 = f["center"]
			var out := Rect2(m.origin, Vector2.ONE * m.n * m.cell).grow(-150.0)
			assert_true(out.has_point(c), tag + f["id"] + " 지도 안")
			match str(f["def"]["where"]):
				"islet":
					assert_false(m.islet_at(c.x, c.y).is_empty(), tag + f["id"] + " 작은 섬 위")
					assert_gt(g.height(c.x, c.y), m.sea + 0.5, tag + f["id"] + " 물 위의 땅")
				"sea":
					assert_gt(g.water_depth(c.x, c.y), 11.0, tag + f["id"] + " 깊은 바다")
					assert_almost(f["pad_h"] + SeaShapes.RIG_SEA, m.sea, 0.05, tag + "수면 높이가 맞음")
				_:
					assert_true(m.islet_at(c.x, c.y).is_empty(), tag + f["id"] + "는 본섬")
			if f["kind"] == "harbor":  # 선착장 끝은 배가 뜰 만큼 깊음
				var e := FacilityGen.to_world(f, Vector2(3.2, 17.5))
				assert_gt(g.water_depth(e.x, e.y), 0.7, tag + f["id"] + " 선착장 끝")
				var shore := FacilityGen.to_world(f, Vector2(0, -9))
				assert_lt(g.water_depth(shore.x, shore.y), 0.01, tag + f["id"] + " 마른 마당")
		for kind: String in PlaceGen.kinds_in(13):
			assert_eq(seen.get(kind, 0), int(PlaceGen.kinds()[kind]["count"]), tag + kind)


func test_layout_data_is_valid() -> void:
	assert_eq(PlaceGen.validate(), PackedStringArray())
	assert_eq(HarvestDB.validate(), PackedStringArray())
	for kind: String in PlaceGen.kinds():
		var def: Dictionary = PlaceGen.kinds()[kind]
		var half := Vector2(def["half"][0], def["half"][1])
		var boxes := 0
		var lookouts := 0
		var rects: Array = []
		for e: Dictionary in def["buildings"]:
			var at := Vector2(e["pos"][0], e["pos"][1])
			var own: Vector2 = FacilityGen.SIZES[e["type"]]
			var size := Vector2(own.y, own.x) if absf(fposmod(float(e["yaw_deg"]), 180.0) - 90.0) < 1.0 else own
			assert_true(absf(at.x) + size.x <= half.x + 0.01 and absf(at.y) + size.y <= half.y + 0.01, "%s: %s는 고른 땅 안" % [kind, e["type"]])
			var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
			for c: Dictionary in data["containers"]:
				boxes += 1
				assert_true(absf(c["pos"].x) < own.x and absf(c["pos"].z) < own.y, "%s의 상자는 자리 안 %s" % [e["type"], c["pos"]])
				assert_false(ModelLibrary.container_parts(c["kind"], LootDB.container_def(c["kind"])["size"]).is_empty(), "모델 %s" % c["kind"])
			for n: Dictionary in data["nodes"]:
				lookouts += 1 if n["kind"] == "lookout" else 0
			var body := AABB()
			for b: Dictionary in data["boxes"]:
				if b["collide"]:
					body = body.merge((b["xform"] as Transform3D) * AABB(-b["size"] * 0.5, b["size"]))
			assert_true(maxf(absf(body.position.x), body.end.x) <= own.x + 0.05 and maxf(absf(body.position.z), body.end.z) <= own.y + 0.05, "%s의 몸통은 자리 크기 안 %s" % [e["type"], body])
			var r := Rect2(at - size, size * 2.0)
			for o: Array in rects:
				assert_false(r.grow(-0.2).intersects(o[1]), "%s: %s와 %s가 겹치지 않음" % [kind, e["type"], o[0]])
			rects.append([e["type"], r])
		for e: Array in def.get("cave", {}).get("fill", []):
			boxes += int(e[2][0]) if e[0] == "box" else 0
		assert_gt(boxes, 0, kind + ": 뒤질 상자가 있음")
		assert_eq(lookouts, 1 if def.has("lookout") else 0, kind + ": 쌍안경")
		for p: Array in def["props"]:
			assert_false(ModelLibrary.prop_parts(p[0]).is_empty(), "%s: 소품 %s" % [kind, p[0]])
		# 놓인 것과 서 있는 자리가 벽·기둥에 박히지 않음
		for p: Array in def["props"] + def["vehicles"] + def["residents"] + def["nodes"]:
			var r := 1.0 if str(p[0]).begins_with("car_") else 0.3
			assert_eq(_inside(def, Vector2(p[1], p[2]), r), "", "%s: %s" % [kind, p])
		for e: Dictionary in def["guards"]:
			for q: Array in [e["at"]] + e.get("patrol", []):
				assert_eq(_inside(def, Vector2(q[0], q[1]), 0.3), "", "%s: 경비 %s" % [kind, q])


## 이 점(볼거리 기준)에서 사람 높이의 벽에 박히는 건물 이름(없으면 "").
func _inside(def: Dictionary, at: Vector2, r: float) -> String:
	for e: Dictionary in def["buildings"]:
		var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(float(e["yaw_deg"]))), Vector3(e["pos"][0], 0, e["pos"][1]))
		for b: Dictionary in FacilityShapes.build(e["type"], 7, "t_", Transform3D())["boxes"]:
			if not b["collide"]:
				continue
			for y: float in [0.5, 1.1, 1.6]:
				var q := (xf * (b["xform"] as Transform3D)).affine_inverse() * Vector3(at.x, y, at.y)
				var h: Vector3 = b["size"] * 0.5 + Vector3.ONE * r
				if absf(q.x) < h.x and absf(q.y) < h.y - r and absf(q.z) < h.z:
					return e["type"]
	return ""


func test_barrels_stand_beside_roads_and_not_on_them() -> void:
	var g := TerrainGen.new(cfg, {}, 12, 1)
	var n := 0
	for cz in range(-40, 10):
		for cx in range(-20, 20):
			for e: Dictionary in PlaceGen.chunk_objects(g, cx, cz, PackedVector2Array()):
				if e["kind"] == "barrel" and str(e["id"]).begins_with("c"):
					n += 1
					var w: Vector3 = e["pos"] + g.chunk_origin(cx, cz)
					var d := INF
					for r: Array in g.island.roads.near(w.x, w.z):
						d = minf(d, r[1])
					assert_true(d > g.roads.half_width + 0.6 and d < g.roads.half_width + 4.0, "드럼통은 길가에 %.1f" % d)
					assert_true(g.atlas.facility_at(w.x, w.z).is_empty(), "시설 밖")
	assert_gt(n, 60, "드럼통 수")


# ---------------------------------------------------------------- 발견과 쌍안경

func test_visiting_a_place_records_it_on_the_map() -> void:
	_open()
	var f := _kind("camp")
	var got: Array = []
	var on := func(id: String) -> void: got.append(id)
	EventBus.place_found.connect(on)
	await _go(_at(f, Vector3(60, 0, 0)) + Vector3.UP * 30.0)
	places.update(cm.gen, player)
	assert_eq(places.found_count(), 0, "멀리서는 발견하지 않음")
	await _go(_at(f, Vector3(0, 0.1, f["lhalf"].y - 0.5)))
	places.update(cm.gen, player)
	places.update(cm.gen, player)
	EventBus.place_found.disconnect(on)
	assert_eq(got, [f["id"]], "한 번만 알림")
	assert_eq(places.known.get(f["id"], 0), PlaceSystem.FOUND)
	assert_true(notes.any(func(t: String) -> bool: return t.contains("발견") and t.contains(f["name"])), "알림 %s" % [notes])
	var marks := places.map_markers(cm.gen)
	assert_eq(marks.size(), 1)
	assert_eq(marks[0]["pos"], f["center"])
	for e: Dictionary in places.tally(cm.gen):
		assert_eq(e["found"], 1 if e["kind"] == "camp" else 0, e["kind"])
	assert_true(MapScreen.places_text(places.tally(cm.gen)).contains("1/%d" % cm.gen.atlas.places().size()))
	assert_eq(cm.gen.area_name(f["center"].x, f["center"].y), L.t(f["name"]), "지역 이름")


func test_lookout_reveals_places_around_and_compass_points_at_them() -> void:
	_open()
	var f := _kind("fire_tower")
	await _go(_at(f, Vector3(0, 0.1, 4.5)))
	var scope: Lookout = null
	for n: Node in world.find_children("*", "StaticBody3D", true, false):
		if n is Lookout and n.place == f["id"]:
			scope = n
	assert_true(scope != null, "쌍안경이 있음")
	if scope == null:
		return
	assert_eq(GameCommands.sites.request_lookout(player, scope), -1, "땅에서는 손이 안 닿음")
	assert_gt(scope.global_position.y - f["pad_h"], 9.0, "높은 곳에 있음")
	player.global_position = scope.global_position + scope.global_basis * Vector3(0, 0.05, -0.8)
	var reach: float = f["def"]["lookout"]
	var want := 0
	var here := Vector2(scope.global_position.x, scope.global_position.z)
	for o: Dictionary in cm.gen.atlas.places():
		if (o["center"] as Vector2).distance_to(here) <= reach and o["id"] != f["id"]:
			want += 1
	places.known[f["id"]] = PlaceSystem.FOUND
	assert_gt(want, 0)
	assert_eq(GameCommands.sites.request_lookout(player, scope), want, "둘레의 볼거리가 드러남")
	assert_eq(GameCommands.sites.request_lookout(player, scope), 0, "다시 보면 새로 없음")
	assert_eq(places.map_markers(cm.gen).filter(func(m: Dictionary) -> bool: return m.get("glyph", "") == "?").size(), want)
	assert_eq(places.found_count(), 1, "본 것만으로는 발견이 아님")
	for m: Dictionary in places.compass_marks(cm.gen, here):
		assert_true(m["deg"] >= 0.0 and m["deg"] <= 360.0)
	var east := PlaceSystem._mark(Vector2.ZERO, Vector2(10, 0), "?", Color.WHITE)
	var north := PlaceSystem._mark(Vector2.ZERO, Vector2(0, -10), "?", Color.WHITE)
	assert_eq([east["deg"], north["deg"]], [90.0, 0.0], "나침반 방위")


# ---------------------------------------------------------------- 숨긴 물건

func test_note_leads_to_a_buried_box() -> void:
	_open()
	await _go(Vector3(0, cm.gen.height(0, 0) + 0.1, 0))
	player.inventory.add_item("stash_note", 5)
	var slot := -1
	for i in player.inventory.slots.size():
		if player.inventory.slots[i] != null and player.inventory.slots[i]["id"] == "stash_note":
			slot = i
	assert_eq(GameCommands.items.request_use_slot(player, slot), "read")
	assert_eq(player.inventory.count_item("stash_note"), 4, "한 장 씀")
	assert_eq(places.stashes.size(), 1)
	var at: Vector2 = places.stashes[0]["at"]
	assert_true(at.length() > 170.0 and at.length() < 630.0, "거리 %.0f" % at.length())
	assert_lt(cm.gen.water_depth(at.x, at.y), 0.01, "물속이 아님")
	assert_true(places.map_markers(cm.gen).any(func(m: Dictionary) -> bool: return m["pos"] == at and m["glyph"] == "×"))
	GameCommands.items.request_use_slot(player, slot)
	GameCommands.items.request_use_slot(player, slot)
	assert_eq(GameCommands.items.request_use_slot(player, slot), "", "한꺼번에 셋까지")
	assert_eq(player.inventory.count_item("stash_note"), 2, "못 읽으면 쪽지는 그대로")

	await _go(Vector3(at.x + 1.2, cm.gen.height(at.x, at.y) + 0.3, at.y))
	places.update(cm.gen, player)
	var box: LootContainer = places._nodes.get(0)
	assert_true(box != null, "그 자리에 상자가 있음")
	if box == null:
		return
	player.global_position = box.global_position + Vector3(1.0, 0.2, 0)
	box.ensure_rolled()
	assert_true(box.items.any(func(e: Dictionary) -> bool: return e["item"] == "scrap_metal" and e["qty"] >= 15), "고철은 늘 들어 있음")
	assert_eq(places.stashes.size(), 3, "다 꺼내기 전에는 표시가 남음")
	assert_gt(GameCommands.gather.request_loot(player, box), 15)
	assert_true(box.items.is_empty(), "다 꺼냄")
	assert_eq(places.stashes.size(), 2, "다 꺼내면 표시가 사라짐")
	assert_eq(places.dug, 1)
	assert_true(is_instance_valid(box), "빈 상자는 곁에 있는 동안 남음")


# ---------------------------------------------------------------- 자원

func test_barrel_breaks_by_hand_and_gives_scrap() -> void:
	_open()
	var f := _kind("gas_station")
	await _go(_at(f, Vector3(8.0, 0.1, -3.0)))
	var barrel: ResourceNode = null
	for n: Node in world.find_children("*", "StaticBody3D", true, false):
		if n is ResourceNode and n.kind == "barrel" and n.global_position.distance_to(player.global_position) < 8.0:
			barrel = n
	assert_true(barrel != null, "주유소 곁의 드럼통")
	if barrel == null:
		return
	player.global_position = barrel.global_position + Vector3(0.9, 0.1, 0)
	var hits := 0
	while barrel.can_interact() and hits < 20:
		GameCommands.gather.request_harvest(player, barrel)
		hits += 1
	assert_eq(hits, 3, "맨손으로 세 번")
	assert_eq(player.inventory.count_item("scrap_metal"), 4, "고철 넷")


# ---------------------------------------------------------------- 저장

func test_save_keeps_discoveries_and_old_saves_start_empty() -> void:
	_open()
	var f := _kind("camp")
	places.known = {f["id"]: PlaceSystem.FOUND, "p_quarry0": PlaceSystem.SPOTTED}
	var at := places.read_note(cm.gen, Vector2.ZERO)
	assert_eq(SaveSystem.save_game(SLOT), OK)
	places.reset_state()
	assert_true(places.known.is_empty() and places.stashes.is_empty())
	assert_eq(SaveSystem.load_game(SLOT), OK)
	assert_eq(places.known, {f["id"]: PlaceSystem.FOUND, "p_quarry0": PlaceSystem.SPOTTED})
	assert_eq(places.stashes[0]["at"], at)
	assert_eq(places.notes_read, 1)
	places.load_state({"known": 3, "stashes": []})
	assert_true(places.known.is_empty(), "깨진 자료는 비움")


func test_objective_counts_found_places() -> void:
	_open()
	var o: Dictionary = {}
	for i in Objectives.list().size():
		if Objectives.list()[i]["id"] == "places":
			o = Objectives.list()[i]
			player.objectives.active = true
			player.objectives.step = i
	assert_false(o.is_empty(), "목표가 있음")
	var step := player.objectives.step
	assert_true(player.objectives.display_text().contains("0/3"))
	var list := cm.gen.atlas.places()
	for i in 3:
		assert_eq(player.objectives.step, step)
		places._discover(cm.gen, list[i])
	assert_gt(player.objectives.step, step, "세 곳이면 이룸")


## 감시탑과 등대는 걸어서 사다리를 오르면 쌍안경에 손이 닿는다.
func test_climb_to_the_binoculars() -> void:
	_open()
	for kind: String in ["fire_tower", "lighthouse"]:
		var f := _kind(kind)
		await _go(_at(f, Vector3(f["lhalf"].x - 1.0, 0.2, 0)))
		var ladder: FixedLadder = null
		for l in get_tree().get_nodes_in_group("ladders"):
			if l is FixedLadder and (ladder == null or l.global_position.distance_to(player.global_position) < ladder.global_position.distance_to(player.global_position)):
				ladder = l
		assert_true(ladder != null, kind + ": 사다리")
		if ladder == null:
			continue
		var top := ladder.global_position.y
		player.global_position = ladder.global_transform * Vector3(0, -ladder.climb_height() + 0.05, 0.6)
		player.rotation.y = ladder.global_rotation.y
		await physics_frames(10)
		player.move_input = Vector2(0, 1)
		for i in 900:
			await physics_frames(1)
			if player.is_on_floor() and player.global_position.y > top - 0.1:
				break
		player.move_input = Vector2.ZERO
		await physics_frames(20)
		assert_almost(player.global_position.y, top, 0.15, kind + ": 꼭대기에 올라섬")
		assert_true(player.is_on_floor(), kind)
		var scope: Lookout = null
		for n: Node in world.find_children("*", "StaticBody3D", true, false):
			if n is Lookout and n.place == f["id"]:
				scope = n
		assert_true(scope != null and scope.global_position.distance_to(player.global_position) < 4.5, kind + ": 쌍안경이 가까움")
		if scope != null:
			player.global_position = scope.global_position + (player.global_position - scope.global_position).limit_length(1.0)
			assert_true(GameCommands.sites.request_lookout(player, scope) >= 0, kind + ": 둘러봄")
