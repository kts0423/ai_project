## 건물 겉모습 장식(v0.21, BuildingGen._details): 벽·길찾기·상자는 그대로, 장식은 문을 막지 않고, 판자 창만 충돌.
extends TestCase

const TYPES := ["house", "shed", "ruin", "store", "garage"]

var bcfg: Dictionary


func before_each() -> void:
	bcfg = DataFiles.load_dict("res://data/buildings.json")


func _build(type: String, sd: int, tcfg: Dictionary = {}) -> Dictionary:
	var t: Dictionary = tcfg if not tcfg.is_empty() else bcfg["types"][type]
	return BuildingGen.build({"type": type, "seed": sd, "yaw": 0.0, "origin": Vector3.ZERO}, t, "t")


func _without_details(type: String) -> Dictionary:
	var t: Dictionary = (bcfg["types"][type] as Dictionary).duplicate(true)
	t.erase("details")
	t.erase("wall_tints")
	return t


func _details(b: Dictionary) -> Array:
	return b["boxes"].filter(func(x: Dictionary) -> bool: return x["mat"] == "detail")


func _non_details(b: Dictionary) -> Array:
	return b["boxes"].filter(func(x: Dictionary) -> bool: return x["mat"] != "detail")


## 회전한 상자의 축 정렬 범위
func _aabb(bx: Dictionary) -> AABB:
	var xf: Transform3D = bx["xform"]
	var h: Vector3 = bx["size"] * 0.5
	var out := AABB(xf * Vector3(-h.x, -h.y, -h.z), Vector3.ZERO)
	for sx: float in [-1.0, 1.0]:
		for sy: float in [-1.0, 1.0]:
			for sz: float in [-1.0, 1.0]:
				out = out.expand(xf * Vector3(sx * h.x, sy * h.y, sz * h.z))
	return out


## 회전한 상자 안에 점이 있는지
func _contains(bx: Dictionary, p: Vector3) -> bool:
	var local: Vector3 = (bx["xform"] as Transform3D).affine_inverse() * p
	var h: Vector3 = bx["size"] * 0.5
	return absf(local.x) <= h.x and absf(local.y) <= h.y and absf(local.z) <= h.z


## 창 가운데 점(바닥 기준 1.5m): 뒷벽 둘(폭 6m 이상), 옆벽 둘
func _window_centers(t: Dictionary) -> Array:
	var w := float(t["size"][0])
	var d := float(t["size"][1])
	var T := BuildingGen.T
	var out: Array = []
	if w >= 6.0:
		for s: float in [-1.0, 1.0]:
			out.append({"c": Vector3(s * w * 0.25, 1.5, -d * 0.5 + T * 0.5), "n": Vector3(0, 0, -1)})
	for s: float in [-1.0, 1.0]:
		out.append({"c": Vector3(s * (w * 0.5 - T * 0.5), 1.5, 0), "n": Vector3(s, 0, 0)})
	return out


func test_details_leave_walls_nav_and_containers_unchanged() -> void:
	for type: String in TYPES:
		for sd in [1, 7, 42, 1234]:
			var a := _build(type, sd)
			var b := _build(type, sd, _without_details(type))
			assert_gt(_details(a).size(), 0, "%s 장식 있음" % type)
			assert_eq(_details(b).size(), 0, "%s 장식 끄면 없음" % type)
			assert_eq(_non_details(a), _non_details(b), "%s %d 벽·지붕·바닥 상자 같음" % [type, sd])
			assert_eq(a["nav_faces"], b["nav_faces"], "%s %d 길찾기 면 같음" % [type, sd])
			assert_eq(a["containers"], b["containers"], "%s %d 상자 같음" % [type, sd])
			for m: String in b["mesh"]:
				assert_eq(a["mesh"][m]["verts"], b["mesh"][m]["verts"], "%s 재질 %s 메시 같음" % [type, m])
			assert_eq(a["mesh"].size(), b["mesh"].size() + 1, "%s 그리기 면은 장식 1개만 늘어남" % type)


func test_details_deterministic_and_varied() -> void:
	var a := _build("house", 99)
	var b := _build("house", 99)
	assert_eq(_details(a), _details(b), "같은 시드 = 같은 장식")
	assert_eq(a["mesh"]["wall"].get("tint"), b["mesh"]["wall"].get("tint"), "같은 시드 = 같은 벽 색")
	var tints := {}
	var boarded := {}
	var chimney_side := {}
	var signs := {}
	for sd in range(1, 41):
		var h := _build("house", sd)
		tints[h["mesh"]["wall"]["tint"]] = true
		var boards := 0
		for bx: Dictionary in _details(h):
			if bx["collide"]:
				boards += 1
			if bx["size"].is_equal_approx(Vector3(0.6, (bx["size"] as Vector3).y, 0.6)) and (bx["xform"].origin as Vector3).y > 3.0:
				chimney_side[signf((bx["xform"].origin as Vector3).x)] = true
		boarded[boards] = true
		var s := _build("store", sd)
		for bx: Dictionary in _details(s):
			if (bx["xform"].origin as Vector3).z > 3.9 and is_equal_approx((bx["size"] as Vector3).z, 0.08) and (bx["size"] as Vector3).x > 5.0:
				signs[bx["color"]] = true
	assert_gt(tints.size(), 2, "주택 벽 색이 여러 가지 (%d)" % tints.size())
	assert_gt(boarded.size(), 2, "판자로 막은 창 수가 집마다 다름 (%s)" % [boarded.keys()])
	assert_eq(chimney_side.size(), 2, "굴뚝이 양쪽에 다 나옴")
	assert_gt(signs.size(), 2, "간판 색이 여러 가지 (%d)" % signs.size())
	for t: String in ["shed", "ruin", "garage"]:
		assert_false(_build(t, 5)["mesh"]["wall"].has("tint"), "%s 벽 색은 그대로" % t)


func test_only_window_boards_collide_and_nothing_is_walkable() -> void:
	for type: String in TYPES:
		var t: Dictionary = bcfg["types"][type]
		var w := float(t["size"][0])
		var d := float(t["size"][1])
		for sd in range(1, 21):
			for bx: Dictionary in _details(_build(type, sd)):
				assert_false(bx["nav"], "%s 장식은 길찾기 면 아님" % type)
				if not bx["collide"]:
					continue
				# 충돌 있는 장식 = 판자: 벽 바깥, 창 높이(1~2m), 벽면과 나란한 얇은 판
				var p: Vector3 = bx["xform"].origin
				assert_true(absf(p.x) > w * 0.5 or absf(p.z) > d * 0.5, "%s 판자는 벽 바깥 (%s)" % [type, p])
				assert_true(p.y > 1.0 and p.y < 2.0, "%s 판자는 창 높이 (y=%.2f)" % [type, p.y])
				assert_almost((bx["size"] as Vector3).z, 0.035, 0.001, "%s 판자 두께" % type)


func test_doorway_stays_clear() -> void:
	for type: String in TYPES:
		var t: Dictionary = bcfg["types"][type]
		var d := float(t["size"][1])
		var door_half := float(t.get("door_width", 1.6)) * 0.5
		var door_h := float(t.get("door_height", BuildingGen.DOOR_H))
		# 문 통로: 문 폭 안, 문 높이 아래, 앞벽 바깥 1m ~ 안쪽 1m
		var lane := AABB(Vector3(-door_half + 0.01, 0.06, d * 0.5 - 1.0), Vector3(door_half * 2.0 - 0.02, door_h - 0.07, 2.0))
		for sd in range(1, 21):
			for bx: Dictionary in _details(_build(type, sd)):
				assert_false(_aabb(bx).intersects(lane), "%s %d 장식이 문을 막지 않음 (%s)" % [type, sd, bx["xform"].origin])


func test_window_frames_surround_open_windows() -> void:
	for type: String in ["house", "store"]:
		var t: Dictionary = bcfg["types"][type]
		for sd in range(1, 16):
			var dets := _details(_build(type, sd))
			for win: Dictionary in _window_centers(t):
				var c: Vector3 = win["c"]
				var trims := 0
				var boards := 0
				for bx: Dictionary in dets:
					var off: Vector3 = (bx["xform"].origin as Vector3) - c
					if off.length() > 1.0:
						continue
					if bx["collide"]:
						boards += 1
					elif bx["color"] != BuildingGen.GLASS:
						trims += 1
				assert_eq(trims, 4, "%s %d 창 %s 틀 4개(위·창턱·양옆)" % [type, sd, c])
				assert_true(boards == 0 or boards == 3, "%s 판자는 0개 또는 3개 (%d)" % [type, boards])
				if boards == 0:
					# 판자 없는 창은 가운데가 뚫려 있음(틀·유리 조각이 가리지 않음)
					for bx: Dictionary in dets:
						assert_false(_contains(bx, c), "%s %d 창 가운데 %s 비어 있음" % [type, sd, c])
				else:
					var covered := false
					for bx: Dictionary in dets:
						if bx["collide"] and _contains(bx, c + win["n"] * (BuildingGen.T * 0.5 + 0.03) + Vector3(0, 0.17 + 0.33 - 0.5, 0)):
							covered = true
					assert_true(covered, "%s %d 판자가 창 앞을 가로지름" % [type, sd])
				# 틀(유리·판자 아님)은 창 구멍 안으로 들어오지 않음: 구멍 1.2×1m, 벽 두께 + 앞뒤 0.1m
				var n: Vector3 = win["n"]
				var along := Vector3(absf(n.z), 0, absf(n.x))
				var ext := along * 0.58 + Vector3(0, 0.48, 0) + Vector3(absf(n.x), 0, absf(n.z)) * (BuildingGen.T * 0.5 + 0.1)
				var hole := AABB(c - ext, ext * 2.0)
				for bx: Dictionary in dets:
					if bx["collide"] or bx["color"] == BuildingGen.GLASS:
						continue
					assert_false(_aabb(bx).intersects(hole), "%s %d 창 %s 틀이 구멍을 막지 않음 (%s)" % [type, sd, c, bx["xform"].origin])


func test_ruin_has_rubble_but_no_window_details() -> void:
	var t: Dictionary = bcfg["types"]["ruin"]
	var door_half := float(t["door_width"]) * 0.5
	var w := float(t["size"][0])
	var d := float(t["size"][1])
	for sd in range(1, 21):
		var dets := _details(_build("ruin", sd))
		assert_eq(dets.size(), int(t["details"]["rubble"]), "폐허 %d 잔해 %d개" % [sd, int(t["details"]["rubble"])])
		for bx: Dictionary in dets:
			var p: Vector3 = bx["xform"].origin
			assert_false(bx["collide"], "잔해는 충돌 없음")
			assert_lt(p.y, 0.15, "잔해는 바닥에 낮게")
			assert_false(absf(p.x) < door_half + 0.4 and p.z > -0.5, "문에서 들어가는 길은 비움 (%s)" % p)
			var r := Vector2((bx["size"] as Vector3).x, (bx["size"] as Vector3).z).length() * 0.5
			var ab := _aabb(bx)
			assert_true(absf(ab.position.x) <= w * 0.5 - BuildingGen.T + 0.01 and absf(ab.end.x) <= w * 0.5 - BuildingGen.T + 0.01, "잔해가 옆벽 안쪽 (%s)" % p)
			assert_true(absf(ab.position.z) <= d * 0.5 - BuildingGen.T + 0.01 and absf(ab.end.z) <= d * 0.5 - BuildingGen.T + 0.01, "잔해가 앞뒤 벽 안쪽 (%s)" % p)
			for c: Dictionary in t["containers"]:
				var cp := Vector2(float(c["pos"][0]), float(c["pos"][1]))
				assert_gt(Vector2(p.x, p.z).distance_to(cp), BuildingGen.RUBBLE_CLEAR + r - 0.001, "잔해가 상자 자리를 비움")


func test_roof_trim_chimney_and_store_front() -> void:
	var t: Dictionary = bcfg["types"]["house"]
	var w := float(t["size"][0])
	var d := float(t["size"][1])
	var h := float(t["wall_height"])
	var a := deg_to_rad(float(t["roof_pitch_deg"]))
	var ridge := h + d * 0.5 * tan(a)
	for sd in [2, 3]:
		var b := _build("house", sd)
		var chimney: Dictionary = {}
		var eaves := 0
		var base := 0
		var corners := 0
		for bx: Dictionary in _details(b):
			var sz: Vector3 = bx["size"]
			var o: Vector3 = bx["xform"].origin
			if is_equal_approx(sz.y, 0.45) and o.y < 0.2:
				base += 1
			if is_equal_approx(sz.x, 0.16) and is_equal_approx(sz.z, 0.16) and sz.y > h:
				corners += 1
				assert_almost(absf(o.x), w * 0.5 - 0.04, 0.01, "모서리 기둥은 집 모서리에")
				assert_almost(absf(o.z), d * 0.5 - 0.04, 0.01, "모서리 기둥은 집 모서리에")
			if is_equal_approx(sz.x, 0.6) and is_equal_approx(sz.z, 0.6):
				chimney = bx
			if is_equal_approx(sz.y, 0.2) and is_equal_approx(sz.z, 0.05) and sz.x > w:
				eaves += 1
		assert_eq(eaves, 2, "처마 끝판 2개(지붕 양쪽)")
		assert_eq(base, 5, "밑단 띠 5개(앞 2·뒤·양옆)")
		assert_eq(corners, 4, "모서리 기둥 4개")
		assert_false(chimney.is_empty(), "굴뚝 있음")
		if not chimney.is_empty():
			var ab := _aabb(chimney)
			var p: Vector3 = chimney["xform"].origin
			var roof_y := ridge - absf(p.z) * tan(a)
			assert_gt(ab.end.y, ridge + 0.3, "굴뚝 꼭대기가 용마루 위")
			assert_lt(ab.position.y, roof_y, "굴뚝 밑이 지붕 속에 묻힘(떠 있지 않음)")
			assert_lt(absf(p.x), w * 0.5, "굴뚝은 지붕 위")
	var s: Dictionary = bcfg["types"]["store"]
	var sh := float(s["wall_height"])
	var s_depth := float(s["size"][1])
	var door_h := float(s["door_height"])
	var b2 := _build("store", 8)
	var sign_found := false
	var parapet := 0
	for bx: Dictionary in _details(b2):
		var ab := _aabb(bx)
		if is_equal_approx((bx["size"] as Vector3).z, 0.08) and ab.position.z > s_depth * 0.5 - 0.01:
			sign_found = true
			assert_gt(ab.position.y, door_h, "간판은 문 위")
			assert_lt(ab.end.y, sh, "간판은 벽 안에")
		if ab.position.y > sh + 0.1 and is_equal_approx((bx["size"] as Vector3).y, 0.45):
			parapet += 1
	assert_true(sign_found, "상점 간판 있음")
	assert_eq(parapet, 4, "옥상 난간 4면")


func test_detail_surface_vertex_colors_and_materials() -> void:
	var b := _build("house", 4)
	var e: Dictionary = b["mesh"]["detail"]
	assert_eq(e["texture"], BuildingGen.DETAIL_TEXTURE, "장식 텍스처")
	assert_eq((e["colors"] as PackedColorArray).size(), (e["verts"] as PackedVector3Array).size(), "정점마다 색")
	assert_eq((e["verts"] as PackedVector3Array).size(), _details(b).size() * 36, "장식 상자마다 정점 36개")
	assert_false(b["mesh"]["wall"].has("colors"), "벽 면에는 정점 색 없음")
	var m := SurfaceMaterials.get_material(BuildingGen.DETAIL_TEXTURE)
	assert_true(m != null and m.albedo_texture != null, "장식 재질 텍스처 있음")
	if m != null:
		assert_true(m.vertex_color_use_as_albedo, "장식 재질이 정점 색을 씀")
		assert_true(m.vertex_color_is_srgb, "정점 색 sRGB")
	assert_true(SurfaceMaterials.get_material("plaster") == SurfaceMaterials.get_material("plaster", 0.0, Color.WHITE), "기본 색은 같은 재질 공유")
	var tinted := SurfaceMaterials.get_material("plaster", 0.0, Color("#c6d4e2"))
	var plain := SurfaceMaterials.get_material("plaster")
	assert_true(tinted != plain, "벽 색마다 다른 재질")
	assert_true(tinted == SurfaceMaterials.get_material("plaster", 0.0, Color("#c6d4e2")), "같은 벽 색은 재질 공유")
	assert_lt(tinted.albedo_color.r, plain.albedo_color.r, "푸른 벽 색은 빨강이 줄어듦")
	# 장식 수 상한(성능): 집 한 채 장식 상자 수
	for type: String in TYPES:
		for sd in range(1, 11):
			assert_lt(_details(_build(type, sd)).size(), 90, "%s 장식 상자 90개 미만" % type)


func test_chunk_mesh_and_boarded_window_blocks() -> void:
	# 판자 창이 있는 집과 없는 창을 찾아 실제 충돌로 확인
	var t: Dictionary = bcfg["types"]["house"]
	var seed_found := -1
	var open_win := Vector3.ZERO
	var board_win := Vector3.ZERO
	var board_n := Vector3.ZERO
	var open_n := Vector3.ZERO
	for sd in range(1, 60):
		var dets := _details(_build("house", sd))
		var bw: Dictionary = {}
		var ow: Dictionary = {}
		for win: Dictionary in _window_centers(t):
			var boards := 0
			for bx: Dictionary in dets:
				if bx["collide"] and ((bx["xform"].origin as Vector3) - (win["c"] as Vector3)).length() < 1.0:
					boards += 1
			if boards > 0:
				bw = win
			else:
				ow = win
		# 벽 색도 기본(흰색 곱)이 아닌 집을 골라 벽 색 재질까지 확인
		if not bw.is_empty() and not ow.is_empty() and not (_build("house", sd)["mesh"]["wall"]["tint"] as Color).is_equal_approx(Color.WHITE):
			seed_found = sd
			board_win = bw["c"]
			board_n = bw["n"]
			open_win = ow["c"]
			open_n = ow["n"]
			break
	assert_gt(seed_found, 0, "판자 창·열린 창·벽 색이 있는 집 찾음")
	if seed_found < 0:
		return
	var b := _build("house", seed_found)
	var root := Node3D.new()
	add_child(root)
	var chunk := TerrainChunk.new()
	chunk._build_building(b, {})
	root.add_child(chunk)
	await physics_frames(2)
	var mi: MeshInstance3D = chunk.building.get_node("Mesh")
	var am := mi.mesh as ArrayMesh
	var found_detail := false
	for i in am.get_surface_count():
		var fmt: int = am.surface_get_format(i)
		var has_color := (fmt & Mesh.ARRAY_FORMAT_COLOR) != 0
		var mat := am.surface_get_material(i) as StandardMaterial3D
		if mat != null and mat.vertex_color_use_as_albedo:
			found_detail = true
			assert_true(has_color, "장식 면에 정점 색 배열")
	assert_true(found_detail, "청크 건물 메시에 장식 면")
	var tint: Color = b["mesh"]["wall"]["tint"]
	var wall_mat := SurfaceMaterials.get_material(str(b["mesh"]["wall"]["texture"]), 0.0, tint)
	var wall_found := false
	for i in am.get_surface_count():
		if am.surface_get_material(i) == wall_mat:
			wall_found = true
	assert_true(wall_found, "청크 건물 벽이 정해진 벽 색 재질 (%s)" % tint.to_html(false))
	var collide := 0
	for bx: Dictionary in b["boxes"]:
		if bx["collide"]:
			collide += 1
	assert_eq((chunk.building.get_node("Body") as StaticBody3D).get_shape_owners().size(), collide, "충돌 모양 수 = 충돌 상자 수")
	var space := get_viewport().world_3d.direct_space_state
	# 창 가운데 높이(1.5m, 가운데 판자 높이)에서 바깥 → 안쪽 광선(층 1)
	var y := Vector3.ZERO
	var q1 := PhysicsRayQueryParameters3D.create(board_win + y + board_n * 2.0, board_win + y - board_n * 0.5, 1)
	assert_false(space.intersect_ray(q1).is_empty(), "판자로 막은 창은 막힘")
	var q2 := PhysicsRayQueryParameters3D.create(open_win + y + open_n * 2.0, open_win + y - open_n * 0.5, 1)
	assert_true(space.intersect_ray(q2).is_empty(), "판자 없는 창은 뚫려 있음")
	root.queue_free()
