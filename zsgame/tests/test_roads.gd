extends TestCase
## 도로망·마을·버려진 차량(v0.15). 격자 도로(월드 판 2, 예전 저장)를 시험한다. 섬 도로는 test_island.gd.

var cfg: Dictionary
var bcfg: Dictionary
var g: TerrainGen
var rn: RoadNet

const X0 := Vector2i(0, 0)  # 시작 집 뒤를 지나는 X 도로
const Z0 := Vector2i(1, 0)  # 서쪽 Z 도로


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]
	bcfg = DataFiles.load_dict("res://data/buildings.json")
	g = TerrainGen.new(cfg, {}, 2)
	rn = g.roads


## 화면에 그려지는 지면 높이(2m 격자 삼각형 보간, ChunkBuilder.build_chunk와 같은 감김).
func _mesh_h(x: float, z: float) -> float:
	var cell := g.chunk_size / g.resolution
	var i := floorf(x / cell)
	var j := floorf(z / cell)
	var fx := x / cell - i
	var fz := z / cell - j
	var h00 := g.height(i * cell, j * cell)
	var h10 := g.height((i + 1) * cell, j * cell)
	var h01 := g.height(i * cell, (j + 1) * cell)
	var h11 := g.height((i + 1) * cell, (j + 1) * cell)
	if fx >= fz:
		return h00 + (h10 - h00) * fx + (h11 - h10) * fz
	return h00 + (h11 - h01) * fx + (h01 - h00) * fz


func _first_town() -> Dictionary:
	return g.atlas.town(X0, 0)


func test_roads_deterministic_and_anchored() -> void:
	var g2 := TerrainGen.new(cfg, {}, 2)
	for t in [-500.0, -37.5, 0.0, 123.0, 900.0]:
		assert_eq(rn.center(X0, t), g2.roads.center(X0, t), "같은 시드 = 같은 도로")
	var ax: Array = cfg["roads"]["anchor_x_road"]
	var az: Array = cfg["roads"]["anchor_z_road"]
	assert_almost(rn.center(X0, float(ax[0])), float(ax[1]), 0.001, "X 도로가 기준점을 지남")
	assert_almost(rn.center(Z0, float(az[1])), float(az[0]), 0.001, "Z 도로가 기준점을 지남")
	var near := rn.roads_near(-150.0, -150.0, 150.0, 150.0, 0.0)
	assert_true(X0 in near and Z0 in near, "시작 둘레 300m 안에 두 방향 도로: %s" % [near])
	# 시작 집은 도로 영향 밖
	var start := g.atlas.site_for_chunk(0, -1)
	assert_eq(start.get("type"), "house")
	assert_true(g.atlas.site_clear_of_roads(start, float(bcfg["pad_margin"]) + float(bcfg["pad_falloff"])), "시작 집 부지에 도로 영향 없음")
	assert_true(TerrainGen.new(cfg, {}, 1).roads == null, "월드 판 1은 도로 없음")


func test_ground_under_road_is_road_height_and_smooth() -> void:
	var inner := rn.half_width + rn.shoulder
	var max_grade := 0.0
	var t := -400.0
	while t <= 400.0:
		var c := rn.point(X0, t)
		var n := rn.normal(X0, t)
		for a: float in [-1.0, -0.6, 0.0, 0.6, 1.0]:
			var p := c + n * (a * (inner - 0.05))
			assert_almost(g.height(p.x, p.y), g.road_height(p.x, p.y), 0.0005, "도로·길가 지면 = 도로 높이 (t=%.0f)" % t)
		var c2 := rn.point(X0, t + 2.0)
		max_grade = maxf(max_grade, absf(g.road_height(c2.x, c2.y) - g.road_height(c.x, c.y)) / c.distance_to(c2))
		# 도로에서 바깥으로 0.25m씩: 급한 턱 없음(비탈은 이어짐)
		var prev := g.height(c.x, c.y)
		for k in range(1, 120):
			var q := c + n * (k * 0.25)
			var h := g.height(q.x, q.y)
			assert_lt(absf(h - prev), 0.4, "도로 옆 비탈이 끊기지 않음 (t=%.0f, %.2fm)" % [t, k * 0.25])
			prev = h
		t += 37.0
	print("    [정보] X 도로 최대 경사 %.2f" % max_grade)
	assert_lt(max_grade, 0.6, "도로 경사가 걸을 수 있는 정도")


func test_road_mesh_sits_just_above_ground() -> void:
	var checked := 0
	for cz in range(-2, 0):
		for cx in range(-3, 4):
			var ctx := g.chunk_ctx(cx, cz)
			var r := RoadMesh.build(g, cx, cz, ctx["roads"])
			var tris: PackedVector3Array = r["collision"]
			var o := g.chunk_origin(cx, cz)
			for i in range(0, tris.size(), 3):
				var pts := [tris[i], tris[i + 1], tris[i + 2], (tris[i] + tris[i + 1] + tris[i + 2]) / 3.0, (tris[i] + tris[i + 1]) * 0.5]
				for p: Vector3 in pts:
					var gap := p.y - _mesh_h(o.x + p.x, o.z + p.z)
					assert_gt(gap, 0.004, "아스팔트가 땅 위 (%.1f, %.1f) 차이 %.3f" % [o.x + p.x, o.z + p.z, gap])
					assert_lt(gap, 0.2, "아스팔트가 떠 있지 않음 (%.1f, %.1f)" % [o.x + p.x, o.z + p.z])
					checked += 1
	assert_gt(checked, 2000, "도로 삼각형을 충분히 봄")


func _in_tri(p: Vector2, a: Vector2, b: Vector2, c: Vector2) -> bool:
	var d1 := (p - b).cross(a - b)
	var d2 := (p - c).cross(b - c)
	var d3 := (p - a).cross(c - a)
	var neg := d1 < 0.0 or d2 < 0.0 or d3 < 0.0
	var pos := d1 > 0.0 or d2 > 0.0 or d3 > 0.0
	return not (neg and pos)


## 청크마다 맡은 구간만 그려 이웃 청크와 빈틈·겹침이 없다(X 도로·Z 도로 모두).
func test_road_mesh_seamless_across_chunks() -> void:
	var samples := 0
	for road: Vector2i in [X0, Z0]:
		var tris: Array = []  # [a, b, c] 월드 XZ
		for cz in range(-3, 2):
			for cx in range(-3, 2):
				var r := RoadMesh.build(g, cx, cz, [road] as Array[Vector2i])
				var o := g.chunk_origin(cx, cz)
				var c: PackedVector3Array = r["collision"]
				for i in range(0, c.size(), 3):
					tris.append([Vector2(o.x + c[i].x, o.z + c[i].z), Vector2(o.x + c[i + 1].x, o.z + c[i + 1].z), Vector2(o.x + c[i + 2].x, o.z + c[i + 2].z)])
		var t := -150.0 + 0.13
		while t < 90.0:
			for a: float in [-0.9, 0.05, 0.93]:
				var p := rn.point(road, t) + rn.normal(road, t) * (a * rn.half_width)
				var hits := 0
				for tri: Array in tris:
					if _in_tri(p, tri[0], tri[1], tri[2]):
						hits += 1
				assert_eq(hits, 1, "도로 %s 한 점은 띠 하나에만 (t=%.2f, a=%.2f)" % [road, t, a])
				samples += 1
			t += 0.7
	assert_gt(samples, 1800)


func test_center_line_skips_crossroad() -> void:
	var cross_x := rn.center(Z0, -62.0)
	var cross_z := rn.center(X0, cross_x)
	var c := g.chunk_of(Vector3(cross_x, 0, cross_z))
	var marks := 0
	var near_cross := 0
	for dz in range(-1, 2):
		for dx in range(-1, 2):
			var cc := c + Vector2i(dx, dz)
			var r := RoadMesh.build(g, cc.x, cc.y, g.chunk_ctx(cc.x, cc.y)["roads"])
			var o := g.chunk_origin(cc.x, cc.y)
			var m: PackedVector3Array = r["marks"]
			marks += m.size()
			for v in m:
				if Vector2(o.x + v.x, o.z + v.z).distance_to(Vector2(cross_x, cross_z)) < rn.half_width:
					near_cross += 1
	assert_gt(marks, 100, "중앙선 있음")
	assert_eq(near_cross, 0, "교차로 안에는 중앙선 없음")


func test_first_town_near_start_faces_road() -> void:
	var town := _first_town()
	assert_false(town.is_empty(), "시작 집 뒤 도로에 첫 마을")
	if town.is_empty():
		return
	var tc: Dictionary = cfg["roads"]["town"]
	assert_almost(float(town["t1"]) - float(town["t0"]), float(tc["half_length"]) * 2.0, 0.001)
	var mid := rn.point(X0, (float(town["t0"]) + float(town["t1"])) * 0.5)
	assert_lt(mid.length(), 300.0, "첫 마을이 시작 지점에서 300m 안")
	var lots: Array = town["lots"]
	assert_gt(lots.size(), 8, "필지 수 %d" % lots.size())
	var m := float(bcfg["pad_margin"])
	var f := float(bcfg["pad_falloff"])
	var types := {}
	for lot: Dictionary in lots:
		types[lot["type"]] = true
		# 문(지역 +Z)이 도로를 본다
		var fwd := Vector2(sin(lot["yaw"]), cos(lot["yaw"]))
		var c: Vector2 = lot["center"]
		var to_road := (rn.point(X0, rn.t_of(X0, c.x, c.y)) - c).normalized()
		assert_gt(fwd.dot(to_road), 0.95, "%s 앞이 도로 쪽" % lot["key"])
		assert_true(g.atlas.site_clear_of_roads(lot, m), "%s 바닥이 도로 보호 폭 밖" % lot["key"])
		# 바닥(여유 폭 안)은 평평
		for p in g.atlas.rect_points(lot, m * 0.6):
			assert_almost(g.height(p.x, p.y), lot["pad_h"], 0.0005, "%s 바닥 평평" % lot["key"])
		# 다른 필지의 비탈이 이 바닥에 닿지 않음
		for other: Dictionary in lots:
			if other == lot:
				continue
			for p in g.atlas.rect_points(lot, m):
				assert_gt(g.site_distance(other, p.x, p.y), m + f - 0.02, "%s·%s 비탈이 겹치지 않음" % [lot["key"], other["key"]])
	print("    [정보] 첫 마을 필지 %d개 %s, 차량 %d대, 소품 %d개" % [lots.size(), types.keys(), town["vehicles"].size(), town["props"].size()])
	assert_gt(types.size(), 2, "건물 종류가 섞임")


func test_towns_spread_with_all_lot_types() -> void:
	var towns := {}
	var types := {}
	var tc: Dictionary = cfg["roads"]["town"]
	for t: Dictionary in g.atlas.towns_near(Rect2(-1600, -1600, 3200, 3200)):
		if towns.has(t["id"]):
			continue
		towns[t["id"]] = t
		var mid := rn.point(t["road"], (float(t["t0"]) + float(t["t1"])) * 0.5)
		if t["id"] != _first_town()["id"]:
			assert_true(g.biome(mid.x, mid.y) in tc["biomes"], "마을 %s는 허용 바이옴" % t["id"])
		for lot: Dictionary in t["lots"]:
			types[lot["type"]] = true
		var vs: Array = t["vehicles"]
		for i in vs.size():
			_check_vehicle_clear(vs[i])
			for j in range(i + 1, vs.size()):
				assert_gt((vs[i]["pos"] as Vector2).distance_to(vs[j]["pos"]), 7.49, "마을 %s 차량끼리 띄움" % t["id"])
	# 길가 차량도 교차로를 피함
	var rural := 0
	for road in rn.roads_near(-1600, -1600, 1600, 1600, 0.0):
		for seg in range(floori(-1600.0 / TownGen.RURAL_SEGMENT), floori(1600.0 / TownGen.RURAL_SEGMENT)):
			var v := TownGen.rural_vehicle(g, road, seg)
			if not v.is_empty():
				_check_vehicle_clear(v)
				rural += 1
	# 산악 바이옴에는 마을이 없다(경사 검사를 통과하는 산악 자리도 드물게 있어 넓게 본다: 11.5km 사방)
	var wide := 0
	for axis in 2:
		for k in range(-15, 15):
			for cell in range(-9, 9):
				var t := g.atlas.town(Vector2i(axis, k), cell)
				if t.is_empty() or t["id"] == _first_town()["id"]:
					continue
				wide += 1
				var mid := rn.point(t["road"], (float(t["t0"]) + float(t["t1"])) * 0.5)
				assert_true(g.biome(mid.x, mid.y) in tc["biomes"], "마을 %s는 허용 바이옴" % t["id"])
	print("    [정보] 3.2km 사방 마을 %d곳, 필지 종류 %s, 길가 차량 %d대, 11.5km 사방 마을 %d곳" % [towns.size(), types.keys(), rural, wide])
	assert_gt(towns.size(), 3, "마을이 여러 곳")
	for ty in ["house", "store", "garage", "yard"]:
		assert_true(types.has(ty), "필지 종류 %s 나옴" % ty)


## 차량은 다른 도로(교차로)에서 반폭 + 8m 밖.
func _check_vehicle_clear(v: Dictionary) -> void:
	var p: Vector2 = v["pos"]
	for r in rn.roads_near(p.x, p.y, p.x, p.y, rn.half_width + 10.0):
		if r != v["road"]:
			assert_gt(rn.distance(r, p.x, p.y), rn.half_width + 8.0 - 0.01, "차량 %s가 교차로를 피함" % v["id"])


func test_town_chunks_build_lots_with_unique_ids() -> void:
	var town := _first_town()
	var want := 0
	for lot: Dictionary in town["lots"]:
		if not lot["yard"]:
			want += 1
	var got := 0
	var ids := {}
	var kinds := {}
	var b: Rect2 = town["bbox"]
	for cz in range(floori(b.position.y / 64.0), floori(b.end.y / 64.0) + 1):
		for cx in range(floori(b.position.x / 64.0), floori(b.end.x / 64.0) + 1):
			var d := ChunkBuilder.build_chunk(g, cx, cz)
			for bd: Dictionary in d["buildings"]:
				for c: Dictionary in bd["containers"]:
					assert_false(ids.has(c["id"]), "상자 id 겹치지 않음 %s" % c["id"])
					ids[c["id"]] = true
					kinds[c["kind"]] = true
				if str(bd["type"]) in ["store", "garage", "house", "shed", "ruin"] and d["buildings"].size() > 0:
					pass
			got += (d["buildings"] as Array).size()
			for v: Dictionary in d["vehicles"]:
				assert_false(ids.has(v["id"]), "차량 id 겹치지 않음")
				ids[v["id"]] = true
	# 마을 밖 부지(시작 집 등)도 같은 범위에 있을 수 있어 이상(≥)으로 본다
	assert_true(got >= want, "마을 건물 %d채가 모두 청크에 (%d)" % [want, got])
	assert_true(kinds.has("shelf"), "상점 선반")


func test_vehicles_on_roads_spaced_and_lootable_data() -> void:
	var all: Array = []  # [월드 위치, kind, xform]
	for cz in range(-6, 6):
		for cx in range(-6, 6):
			var ex := TownGen.chunk_extras(g, cx, cz)
			var o := g.chunk_origin(cx, cz)
			for v: Dictionary in ex["vehicles"]:
				var xf: Transform3D = v["xform"]
				all.append([o + xf.origin, v["kind"], xf])
	print("    [정보] 768m 사방 차량 %d대" % all.size())
	assert_gt(all.size(), 5, "버려진 차량이 있음")
	for i in all.size():
		var p: Vector3 = all[i][0]
		var kind: String = all[i][1]
		assert_true(LootDB.has_container(kind), "차량 종류 %s는 파밍 상자" % kind)
		var nr := rn.nearest(rn.roads_near(p.x, p.z, p.x, p.z, 10.0), p.x, p.z)
		assert_lt(nr["d"], rn.half_width + 0.5, "차량이 도로 위 (%.1f, %.1f)" % [p.x, p.z])
		assert_almost(p.y, g.height(p.x, p.z) + rn.lift(nr["road"]) * (1.0 if nr["d"] <= rn.half_width else 0.0), 0.02, "차량이 도로 면에 놓임")
		var up: Vector3 = (all[i][2] as Transform3D).basis.y
		assert_gt(up.normalized().y, 0.85, "차량이 도로 기울기만큼만 기울어짐")
		for j in range(i + 1, all.size()):
			assert_gt(Vector2(p.x, p.z).distance_to(Vector2(all[j][0].x, all[j][0].z)), 7.0, "차량끼리 겹치지 않음")
	var non_empty := 0
	for s in 200:
		if not LootDB.roll_for_container("car_pickup", s + 1).is_empty():
			non_empty += 1
	assert_gt(non_empty, 120, "차량 대부분에 물건")


func test_no_trees_on_roads_and_sites_clear() -> void:
	var clear := rn.half_width + rn.shoulder + rn.falloff * 0.6 - 0.01
	for cz in range(-3, 1):
		for cx in range(-3, 5):
			var d := ChunkBuilder.build_chunk(g, cx, cz)
			var o := g.chunk_origin(cx, cz)
			for obj: Dictionary in d["objects"]:
				var p: Vector3 = o + (obj["pos"] as Vector3)
				var nr := rn.nearest(rn.roads_near(p.x, p.z, p.x, p.z, 30.0), p.x, p.z)
				assert_gt(nr["d"], clear, "도로에 나무·바위 없음 (%.1f, %.1f)" % [p.x, p.z])
	for cz in range(-8, 9):
		for cx in range(-8, 9):
			var s := g.atlas.random_site(cx, cz)
			if s.is_empty() or (cx == 0 and cz == -1):
				continue
			assert_true(g.atlas.site_clear_of_roads(s, float(bcfg["pad_margin"])), "마을 밖 건물이 도로를 피함 %s" % [Vector2i(cx, cz)])


func test_area_name_and_town_test() -> void:
	var mid := rn.point(X0, 170.0)
	assert_true(g.atlas.in_town(mid.x, mid.y + 15.0), "첫 마을 안")
	assert_eq(g.area_name(mid.x, mid.y), L.t("마을"))
	assert_false(g.atlas.in_town(0.0, 0.0), "시작 지점은 마을 밖")
	assert_eq(g.area_name(0.0, 0.0), g.biome_name(g.biome(0.0, 0.0)))


func test_town_assets_recorded_and_loadable() -> void:
	var ledger := FileAccess.get_file_as_string("res://docs/licenses/asset_ledger.csv")
	assert_true(FileAccess.file_exists("res://assets/models/quaternius_town/License.txt"), "원본 라이선스 동봉")
	var files := 0
	for f in DirAccess.get_files_at("res://assets/models/quaternius_town"):
		if not f.ends_with(".gltf"):
			continue
		files += 1
		assert_true(ledger.contains(f.get_basename() + " ") or ledger.contains(f.get_basename() + " .gltf"), "장부에 %s" % f)
	assert_eq(files, 7, "마을 소품 모델 7개")
	for id: String in ["car_pickup", "car_truck", "army_truck", "army_pickup"]:
		assert_true(ledger.contains(id), "장부에 %s" % id)
		var parts := ModelLibrary.container_parts(id, LootDB.container_def(id)["size"])
		assert_true(parts.size() == 1 and parts[0]["material"] != null, "%s: 메시 하나와 구운 재질" % id)
		var size: Vector3 = LootDB.container_def(id)["size"]
		assert_true((ModelLibrary.parts_aabb(parts).size - size).length() < 0.2, "%s: 모델과 충돌 상자 크기가 같음" % id)
	assert_true(ledger.contains("zombie_atlas_muted.png") and ledger.contains("asphalt_01_diff_1k.jpg"), "장부에 팔레트·아스팔트")
	for model: String in ModelLibrary.cfg.get("props", {}):
		if not model.begins_with("_"):
			assert_false(ModelLibrary.prop_parts(model).is_empty(), "소품 모델 %s 읽힘" % model)
	for kind in TownGen.VEHICLE_KINDS:
		var parts := ModelLibrary.container_parts(kind, LootDB.container_def(kind)["size"])
		assert_false(parts.is_empty(), "차량 모델 %s 읽힘" % kind)
		# 원래 크기 그대로(loot.json 크기 = 모델 크기, 5cm 안)
		var box := ModelLibrary.parts_aabb(parts)
		var want: Vector3 = LootDB.container_def(kind)["size"]
		assert_lt((box.size - want).abs().length(), 0.08, "%s 크기 %s ≈ %s" % [kind, box.size, want])
	assert_true(ModelLibrary.validate().is_empty(), ", ".join(ModelLibrary.validate()))


# ---------------------------------------------------------------- 장면

func _load_first_town() -> Dictionary:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.rebuild_world(2)
	var town := cm.gen.atlas.town(X0, 0)
	var v: Dictionary = town["vehicles"][0]
	var vp: Vector2 = v["pos"]
	cm.load_around_now(Vector3(vp.x, 0, vp.y), 1)
	var chunk: TerrainChunk = cm.chunks[cm.gen.chunk_of(Vector3(vp.x, 0, vp.y))]
	var t0 := Time.get_ticks_msec()
	while not chunk.is_nav_synced() and Time.get_ticks_msec() - t0 < 15000:
		await get_tree().physics_frame
	# 맵 갱신도 비동기라, 맵에 실제로 들어갈 때까지 실제 시간으로 기다린다
	t0 = Time.get_ticks_msec()
	while NavigationServer3D.map_get_iteration_id(cm.get_world_3d().navigation_map) == 0 and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().physics_frame
	while not chunk.is_nav_on_map() and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	return {"cm": cm, "chunk": chunk, "vehicle": v}


func _vehicle_node(cm: ChunkManager, id: String) -> LootContainer:
	for c: Vector2i in cm.chunks:
		for lc in (cm.chunks[c] as TerrainChunk).vehicles:
			if lc.node_id == id:
				return lc
	return null


func test_town_scene_has_road_buildings_props_vehicles() -> void:
	var w := await _load_first_town()
	var cm: ChunkManager = w["cm"]
	var roads := 0
	var buildings := 0
	var props := 0
	var vehicles := 0
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		roads += 1 if ch.road_mesh != null else 0
		buildings += ch.buildings.size()
		props += ch.prop_count
		vehicles += ch.vehicles.size()
		assert_eq(ch.buildings.size(), cm.gen.atlas.sites_for_chunk(c.x, c.y).size(), "청크 %s 건물이 모두 지어짐" % [c])
		for v in ch.vehicles:
			assert_false(v._model_meshes.is_empty(), "차량 %s는 모델로 보임" % v.node_id)
			assert_true(v.is_in_group("no_build"), "차량 위에는 못 지음")
			assert_gt(v._model_meshes[0].visibility_range_end, 150.0, "차량은 멀리서도 보임")
	print("    [정보] 첫 마을 둘레 3x3 청크: 도로 %d, 건물 %d, 소품 %d, 차량 %d" % [roads, buildings, props, vehicles])
	assert_gt(roads, 2, "도로 메시")
	assert_gt(buildings, 3, "마을 건물")
	assert_gt(props, 5, "소품")
	assert_gt(vehicles, 0, "차량")
	# 가로등 기둥은 막힌다(소품 충돌)
	var space := cm.get_world_3d().direct_space_state
	await physics_frames(2)
	var hit_props := 0
	for c: Vector2i in cm.chunks:
		var body := (cm.chunks[c] as TerrainChunk).get_node_or_null("PropsBody") as StaticBody3D
		if body == null:
			continue
		assert_true(body.is_in_group("no_build"))
		for cs in body.get_children():
			var p: Vector3 = (cs as CollisionShape3D).global_transform.origin
			var q := PhysicsRayQueryParameters3D.create(p + Vector3(0, 0, 3), p, 1)
			if not space.intersect_ray(q).is_empty():
				hit_props += 1
	assert_gt(hit_props, 3, "소품 충돌 상자가 실제로 막음")
	# 아스팔트 위를 걷는다(도로 충돌 면)
	var road_hits := 0
	var road_rays := 0
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		var rb := ch.get_node_or_null("RoadBody") as StaticBody3D
		if ch.road_mesh == null:
			continue
		assert_true(rb != null, "도로 충돌 몸체")
		if rb == null:
			continue
		var faces: PackedVector3Array = ((rb.get_child(0) as CollisionShape3D).shape as ConcavePolygonShape3D).get_faces()
		for i in range(0, faces.size(), 3 * 37):
			var p := ch.global_transform * ((faces[i] + faces[i + 1] + faces[i + 2]) / 3.0)
			var q := PhysicsRayQueryParameters3D.create(p + Vector3.UP * 0.5, p - Vector3.UP * 0.5, 1)
			var r := space.intersect_ray(q)
			road_rays += 1
			if not r.is_empty() and r["collider"] == rb:
				road_hits += 1
	assert_gt(road_rays, 10)
	assert_gt(road_hits, road_rays * 0.8, "도로 위 광선이 도로 면에 닿음 (%d/%d)" % [road_hits, road_rays])


func test_vehicle_loot_reach_and_dark_when_empty() -> void:
	var w := await _load_first_town()
	var cm: ChunkManager = w["cm"]
	var v: Dictionary = w["vehicle"]
	var lc := _vehicle_node(cm, v["id"])
	assert_true(lc != null, "차량 노드")
	if lc == null:
		return
	# 차 뒤 모서리 바깥(차 가운데에서는 3.5m보다 멀지만 차체에는 가까움)
	var corner := lc.global_transform * Vector3(lc.size.x * 0.5 + 0.6, 0.0, -lc.size.z * 0.5 - 0.6)
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.position = corner + Vector3.UP * 0.3
	add_child(p)
	await physics_frames(10)
	assert_gt(p.get_eye_position().distance_to(lc.global_position), 3.5, "차 가운데는 멂")
	# 가장 가까운 면(차 회전 반영): 옆·앞에서 1m
	for local: Vector3 in [Vector3(lc.size.x * 0.5 + 1.0, 0.5, 0.0), Vector3(0.0, 0.5, lc.size.z * 0.5 + 1.0)]:
		var q := lc.global_transform * local
		assert_almost(lc.closest_point(q).distance_to(q), 1.0, 0.02, "차 면까지 1m (%s)" % local)
	assert_true(lc.get_interaction_prompt().contains(lc.display_name()))
	var expected := LootDB.roll_for_container(lc.kind, lc.loot_seed)
	var before := lc._model_meshes[0].material_override
	var got := GameCommands.gather.request_loot(p, lc)
	var total := 0
	for e: Dictionary in expected:
		total += int(e["qty"])
	assert_eq(got, total, "차에서 물건을 챙김")
	assert_true(lc.searched, "뒤진 것으로 기록")
	if lc.is_empty_looted():
		assert_true(lc._model_meshes[0].material_override != before, "다 비운 차는 어둡게")
	# 멀리서는 안 됨
	var p2: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p2.use_device_input = false
	p2.position = lc.global_position + Vector3(0, 0.3, 14)
	add_child(p2)
	await physics_frames(5)
	lc.load_state({})
	assert_eq(GameCommands.gather.request_loot(p2, lc), 0, "멀면 거부")
	# 저장·다시 올리기 후에도 상태 유지
	lc.ensure_rolled()
	lc.set_items([])
	var saved: Dictionary = JSON.parse_string(JSON.stringify(cm.save_state()))
	lc.load_state({})
	cm.load_state(saved)
	assert_true(lc.is_empty_looted(), "저장/불러오기 후에도 빈 차")


func test_vehicle_blocks_zombie_paths() -> void:
	var w := await _load_first_town()
	var cm: ChunkManager = w["cm"]
	var v: Dictionary = w["vehicle"]
	var lc := _vehicle_node(cm, v["id"])
	var map := cm.get_world_3d().navigation_map
	var center := lc.global_position
	var cp := NavigationServer3D.map_get_closest_point(map, center)
	assert_gt(Vector2(cp.x, cp.z).distance_to(Vector2(center.x, center.z)), minf(lc.size.x, lc.size.z) * 0.5 - 0.1, "차 자리는 길찾기에서 빠짐")
	# 차 옆 도로는 걸을 수 있음
	var side := lc.global_transform * Vector3(lc.size.x * 0.5 + 1.6, 0.0, 0.0)
	var sp := NavigationServer3D.map_get_closest_point(map, side)
	assert_lt(Vector2(sp.x, sp.z).distance_to(Vector2(side.x, side.z)), 0.5, "차 옆 도로는 다닐 수 있음")


func test_old_save_keeps_old_world_without_roads() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.rebuild_world(2)
	cm.load_around_now(Vector3(170, 0, -62), 0)
	assert_eq(int(cm.save_state()["world"]), 2, "저장에 월드 판 기록")
	var mid := cm.gen.roads.point(X0, 170.0)
	var with_road := cm.gen.height(mid.x, mid.y)
	# v0.14 저장: "world" 없음
	cm.load_state({"seed": cm.gen.seed_value, "states": {}})
	assert_eq(cm.gen.world_version, 1, "예전 저장은 판 1")
	assert_true(cm.gen.roads == null, "예전 저장 월드에는 도로 없음")
	assert_eq(cm.chunks.size(), 0, "예전 판으로 다시 만들려고 청크를 내림")
	var old_h := cm.gen.height(mid.x, mid.y)
	assert_almost(old_h, cm.gen.natural_height(mid.x, mid.y), 0.0001, "도로 자리도 원래 지형")
	cm.load_around_now(Vector3(mid.x, 0, mid.y), 0)
	var ch: TerrainChunk = cm.chunks[cm.gen.chunk_of(Vector3(mid.x, 0, mid.y))]
	assert_true(ch.road_mesh == null and ch.vehicles.is_empty(), "예전 판 청크에는 도로·차량 없음")
	assert_eq(int(cm.save_state()["world"]), 1, "다시 저장해도 예전 판 유지")
	cm.load_state({"seed": cm.gen.seed_value, "states": {}, "world": 2})
	assert_eq(cm.gen.world_version, 2)
	assert_almost(cm.gen.height(mid.x, mid.y), with_road, 0.0001, "새 판으로 돌아오면 도로")


func test_more_zombies_in_town() -> void:
	var cm := ChunkManager.new()
	add_child(cm)
	cm.rebuild_world(2)
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.position = Vector3(0, 0.3, 0)
	add_child(p)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	add_child(sp)
	await physics_frames(1)
	var base := sp.current_max()
	assert_eq(sp.town_multiplier(), 1.0, "시작 지점은 마을 밖")
	var mid := cm.gen.roads.point(X0, 170.0)
	p.global_position = Vector3(mid.x, 0.3, mid.y)
	var mul := float(cfg["roads"]["town"]["zombie_multiplier"])
	assert_eq(sp.town_multiplier(), mul, "마을 안 배율")
	assert_eq(sp.current_max(), int(round(base * mul)), "마을 안 좀비 최대 수")
	# 쓰러뜨린 만큼 한동안 덜 생긴다(마을처럼 몰린 곳에서만)
	sp.grows_by_day = true
	WorldTime.day = 12
	var full := sp.current_max()
	var calm: Dictionary = DataFiles.load_dict(RaidDirector.PATH)["wandering"]["calm"]
	var here := p.global_position
	for i in 4:
		sp.spawn("walker", here + Vector3(30 + i * 2, 0, 0)).take_damage(1000.0)
	var guard := sp.spawn("walker", here + Vector3(40, 0, 4))
	guard.post = "x#0"
	guard.take_damage(1000.0)
	sp._tick_calm(here, 0.0)
	sp._tick_calm(here, 0.0)
	assert_almost(sp.calmed, 4.0, 0.1, "자리를 지키던 좀비는 세지 않고, 두 번 세지 않음")
	assert_eq(sp.current_max(), full - 4)
	sp._tick_calm(here, float(calm["refill_sec"]) * 2.0)
	assert_almost(sp.calmed, 2.0, 0.1, "시간이 지나면 돌아옴")
	sp.calmed = 100.0
	assert_eq(sp.current_max(), int(round(full * float(calm["least"]))), "아주 비지는 않음")
	p.global_position = Vector3(0, 0.3, 0)
	assert_eq(sp.current_max(), 10, "들판에서는 줄지 않음")
	sp._tick_calm(here + Vector3(500, 0, 0), 0.0)
	assert_eq(sp.calmed, 0.0, "멀리 가면 풀림")


func test_town_chunk_build_time() -> void:
	var c := g.chunk_of(Vector3(170, 0, -40))
	ChunkBuilder.build_chunk(g, c.x, c.y)
	var t0 := Time.get_ticks_usec()
	for i in 3:
		ChunkBuilder.build_chunk(g, c.x, c.y)
	var ms := (Time.get_ticks_usec() - t0) / 3000.0
	print("    [성능] 마을 청크 1개 생성(GDScript, 클라우드 CPU 1코어): %.1fms" % ms)
	assert_lt(ms, 400.0)


## 청크 메시 정점·길찾기 면(경계 밖 여유 칸 포함)의 높이 = height(). 도로 거리를 열·행 단위로 미리 계산하는 지름길이 맞는지 본다.
func test_chunk_mesh_and_nav_faces_match_height() -> void:
	var inside := 0
	var margin := 0
	var margin_road := 0
	var inner := rn.half_width + rn.shoulder + rn.falloff
	for cz in range(-3, 2):
		for cx in range(-5, 6):
			var d := ChunkBuilder.build_chunk(g, cx, cz)
			var o := g.chunk_origin(cx, cz)
			var v: PackedVector3Array = d["verts"]
			for i in range(0, v.size(), 13):
				var w := o + v[i]
				assert_almost(v[i].y, g.height(w.x, w.z), 0.001, "청크 %s 메시 높이 (%.1f, %.1f)" % [Vector2i(cx, cz), w.x, w.z])
				inside += 1
			var nf: PackedVector3Array = d["nav_faces"]
			for i in range(0, nf.size(), 3):
				var p := nf[i]
				if p.x >= 0.0 and p.z >= 0.0 and p.x <= g.chunk_size and p.z <= g.chunk_size:
					continue  # 청크 안은 위 메시와 같은 격자
				var w := o + p
				assert_almost(p.y, g.height(w.x, w.z), 0.001, "청크 %s 길찾기 여유 칸 높이 (%.1f, %.1f)" % [Vector2i(cx, cz), w.x, w.z])
				margin += 1
				var nr := rn.nearest(rn.roads_near(w.x, w.z, w.x, w.z, inner + 2.0), w.x, w.z)
				if nr["d"] < inner:
					margin_road += 1
	print("    [정보] 메시 점 %d개, 여유 칸 점 %d개(도로 영향 %d개)" % [inside, margin, margin_road])
	assert_gt(margin_road, 50, "도로가 지나는 여유 칸도 봄")


## 청크 목록(chunk_ctx)에 길찾기 여유 칸(청크 밖 NAV_MARGIN_CELLS칸) 높이를 바꾸는 도로가 모두 들어 있다.
## (빠지면 여유 칸 지면이 이웃 청크와 달라져 길찾기 면이 끊김)
func test_chunk_ctx_lists_roads_reaching_nav_margin() -> void:
	var reach := g.road_reach()
	var mg := TerrainGen.NAV_MARGIN_CELLS * g.chunk_size / g.resolution
	var size := g.chunk_size + 2.0 * mg
	var checked := 0
	var outside := 0  # 청크 밖 거리가 길찾기 여유 칸 덕분에만 닿는 경우
	for cz in range(-10, 10):
		for cx in range(-10, 10):
			var o := g.chunk_origin(cx, cz)
			var listed: Array[Vector2i] = g.chunk_ctx(cx, cz)["roads"]
			var cand := rn.roads_near(o.x - mg, o.z - mg, o.x + g.chunk_size + mg, o.z + g.chunk_size + mg, reach + 30.0)
			var lo := Vector2(o.x - mg, o.z - mg)
			for k in range(0, int(size / 2.0) + 1):
				var s := k * 2.0
				for p: Vector2 in [lo + Vector2(s, 0), lo + Vector2(s, size), lo + Vector2(0, s), lo + Vector2(size, s)]:
					for r in cand:
						var d := rn.distance(r, p.x, p.y)
						if d >= reach:
							continue
						checked += 1
						assert_true(r in listed, "청크 %s 목록에 여유 칸 (%.0f, %.0f)에 닿는 도로 %s" % [Vector2i(cx, cz), p.x, p.y, r])
						var cp := Vector2(clampf(p.x, o.x, o.x + g.chunk_size), clampf(p.y, o.z, o.z + g.chunk_size))
						if rn.distance(r, cp.x, cp.y) > reach + 3.0:
							outside += 1
	print("    [정보] 여유 칸 도로 영향 점 %d개(여유 칸에만 닿는 것 %d개)" % [checked, outside])
	assert_gt(outside, 5, "여유 칸에만 닿는 도로도 봄")
