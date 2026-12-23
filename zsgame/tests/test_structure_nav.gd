extends TestCase
## 건축물이 좀비 길찾기에 들어간다(v0.16): 벽은 돌아가고, 열린 문틀로 들어오고, 막힌 기지는 부순다.

const C := Vector3(10.0, 0.0, 10.0)  # 시작 지점 근처 평지(나무 없음, 청크 (0,0))
const TOP := 0.1  # 토대 윗면 높이(땅 위)

var cm: ChunkManager
var bs: BuildingSystem
var map: RID
func _all_on_map() -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 15000:
		var ok := true
		for c: Vector2i in cm.chunks:
			if not (cm.chunks[c] as TerrainChunk).is_nav_on_map():
				ok = false
		if ok:
			break
		await get_tree().physics_frame


func _world() -> void:
	cm = ChunkManager.new()
	add_child(cm)
	bs = BuildingSystem.new()
	add_child(bs)
	cm.load_around_now(C, 1)
	map = cm.get_world_3d().navigation_map
	await _all_on_map()


func _chunk() -> TerrainChunk:
	return cm.chunks[cm.gen.chunk_of(C)]


## 2x2 토대(6x6m) 위 방. 남쪽(+z) 왼쪽 칸은 문틀(door면 문까지). 나머지 7칸은 벽.
## gap = true면 남쪽 왼쪽 칸을 비워 둔다(벽 7개).
func _room(south_left := "doorway") -> Dictionary:
	var h := cm.gen.height(C.x, C.z) + TOP
	var out := {"walls": [], "doorway": null, "door": null}
	for dx: float in [-1.5, 1.5]:
		for dz: float in [-1.5, 1.5]:
			bs.place("foundation", Transform3D(Basis(), Vector3(C.x + dx, h, C.z + dz)), 1.0)
	for i in 2:
		var x := C.x - 1.5 + i * 3.0
		var z := C.z - 1.5 + i * 3.0
		out["walls"].append(bs.place("wall", Transform3D(Basis(), Vector3(x, h, C.z - 3.0))))
		out["walls"].append(bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(C.x - 3.0, h, z))))
		out["walls"].append(bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(C.x + 3.0, h, z))))
		if i == 1:
			out["walls"].append(bs.place("wall", Transform3D(Basis(), Vector3(x, h, C.z + 3.0))))
	var dxf := Transform3D(Basis(), Vector3(C.x - 1.5, h, C.z + 3.0))
	match south_left:
		"doorway", "door":
			out["doorway"] = bs.place("doorway", dxf)
			if south_left == "door":
				out["door"] = bs.place("door", dxf * Transform3D(Basis(), Vector3(-StructureDB.DOOR_W * 0.5, 0, 0)))
		"wall":
			out["walls"].append(bs.place("wall", dxf))
	return out


## 다시 굽기가 끝나고 지역·맵에 반영될 때까지(실제 시간) 기다린다.
## 맵은 비동기로 몇 프레임 늦게 바뀌고, 만드는 횟수도 그때그때 달라 번호로는 셀 수 없다 →
## C 둘레 점마다 "맵에서 가장 가까운 점 = 그 청크 지역(새 메시)에서 가장 가까운 점"이 될 때까지 본다.
## 벽이 생긴 곳(옛 맵은 그 점 자체, 새 지역은 벽 가장자리)·없어진 곳 모두 다르게 나오므로 옛 맵이면 걸린다.
func _settle_nav() -> void:
	var t0 := Time.get_ticks_msec()
	await physics_frames(2)
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	var t1 := Time.get_ticks_msec()
	while not _map_matches_regions() and Time.get_ticks_msec() - t1 < 5000:
		await get_tree().physics_frame


## 점은 C 둘레 ±9m, 1m 간격(벽 중심선 C±3, 문, 가시 울타리 줄 C.z+8이 모두 격자 위에 온다).
## 같은 메시면 두 점이 똑같이 나오고, 다르면 벽 두께+여유(약 0.55m)만큼 차이가 난다.
func _map_matches_regions() -> bool:
	for ix in 19:
		for iz in 19:
			var p := Vector3(C.x - 9.0 + ix, 0.0, C.z - 9.0 + iz)
			p.y = cm.gen.height(p.x, p.z)
			var ch: TerrainChunk = cm.chunks.get(cm.gen.chunk_of(p))
			if ch == null or not ch.nav_ready:
				return false
			var rp := NavigationServer3D.region_get_closest_point(ch.nav_region.get_rid(), p)
			if NavigationServer3D.map_get_closest_point(map, p).distance_to(rp) > 0.01:
				return false
	return true


func _inside() -> Vector3:
	return Vector3(C.x, cm.gen.height(C.x, C.z) + TOP, C.z)


func _path_to_inside(from: Vector3) -> PackedVector3Array:
	return NavigationServer3D.map_get_path(map, from, _inside(), true)


func _gap(p: Vector3) -> float:
	var cp := NavigationServer3D.map_get_closest_point(map, p)
	return Vector2(cp.x, cp.z).distance_to(Vector2(p.x, p.z))


func test_walls_cut_navmesh_and_doorway_stays_open() -> void:
	await _world()
	var before := _chunk().nav_rebakes
	var h := cm.gen.height(C.x, C.z)
	var wall_pt := Vector3(C.x + 1.5, h, C.z - 3.0)
	assert_lt(_gap(wall_pt), 0.2, "짓기 전에는 벽 자리도 걸을 수 있음")
	_room()
	await _settle_nav()
	assert_gt(_chunk().nav_rebakes, before, "건축 뒤 청크 길찾기를 다시 구움")
	assert_gt(_gap(wall_pt), 0.25, "벽 자리는 걸을 수 없음 (%.2f)" % _gap(wall_pt))
	# 길찾기 면은 실제 면보다 조금 떠 있다(굽기 격자 높이 0.25m 단위) → 바깥 땅과 같은 만큼 떠 있으면 토대 윗면
	var outside := Vector3(C.x, h, C.z - 8.0)
	var lift := NavigationServer3D.map_get_closest_point(map, outside).y - outside.y
	var top := NavigationServer3D.map_get_closest_point(map, _inside())
	print("    [정보] 길찾기 면 높이: 바깥 땅 +%.2f, 토대 윗면 +%.2f" % [lift, top.y - _inside().y])
	assert_almost(top.y - _inside().y, lift, 0.26, "토대 윗면이 길찾기 면")
	var from := Vector3(C.x + 1.0, h, C.z - 10.0)  # 문 반대쪽(북쪽)
	var path := _path_to_inside(from)
	assert_gt(path.size(), 1)
	if path.size() < 2:
		return
	assert_lt(Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)), 0.5, "방 안까지 길이 있음")
	var door := Vector2(C.x - 1.5, C.z + 3.0)
	var through := false
	for p in path:
		if Vector2(p.x, p.z).distance_to(door) < 1.2:
			through = true
	assert_true(through, "문틀로 들어감")
	# 벽을 뚫고 지나는 구간이 없음: 남쪽 벽선(z = C.z+3)을 지날 때 x가 문틀 안
	for i in path.size() - 1:
		var a := path[i]
		var b := path[i + 1]
		var wz := C.z + 3.0
		if (a.z - wz) * (b.z - wz) < 0.0:
			var x := lerpf(a.x, b.x, (wz - a.z) / (b.z - a.z))
			if absf(x - C.x) < 3.0:
				assert_lt(absf(x - door.x), 0.6, "남쪽 벽은 문틀 안으로만 지남 (x=%.2f)" % x)


func test_closed_door_blocks_then_open_door_lets_through() -> void:
	await _world()
	var r := _room("door")
	await _settle_nav()
	var h := cm.gen.height(C.x, C.z)
	var from := Vector3(C.x - 1.5, h, C.z + 9.0)
	var path := _path_to_inside(from)
	assert_true(path.size() < 2 or Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)) > 2.0, "닫힌 문: 방 안으로 길 없음")
	(r["door"] as StructurePiece).set_open(true)
	await _settle_nav()
	path = _path_to_inside(from)
	assert_gt(path.size(), 1)
	if path.size() > 1:
		assert_lt(Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)), 0.5, "문을 열면 방 안까지 길")
	(r["door"] as StructurePiece).set_open(false)
	await _settle_nav()
	path = _path_to_inside(from)
	assert_true(path.size() < 2 or Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)) > 2.0, "다시 닫으면 길 없음")


func test_breaking_wall_opens_path() -> void:
	await _world()
	var r := _room("wall")
	await _settle_nav()
	var h := cm.gen.height(C.x, C.z)
	var from := Vector3(C.x + 1.5, h, C.z + 9.0)
	var path := _path_to_inside(from)
	assert_true(path.size() < 2 or Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)) > 2.0, "막힌 방: 길 없음")
	var south_right: StructurePiece = null
	for w: StructurePiece in r["walls"]:
		if absf(w.global_position.z - (C.z + 3.0)) < 0.1 and w.global_position.x > C.x:
			south_right = w
	assert_true(south_right != null)
	bs.destroy(south_right)
	await _settle_nav()
	path = _path_to_inside(from)
	assert_gt(path.size(), 1)
	if path.size() > 1:
		assert_lt(Vector2(path[-1].x, path[-1].z).distance_to(Vector2(C.x, C.z)), 0.5, "부순 자리로 길이 남")


func _zombie_vs_player(kind: String, south_left: String) -> Dictionary:
	await _world()
	var r := _room(south_left)
	await _settle_nav()
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.position = _inside() + Vector3(0.8, 0.2, -0.8)
	add_child(p)
	var keep := func() -> void: p.stats.health = 100.0
	get_tree().physics_frame.connect(keep)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	add_child(sp)
	await physics_frames(5)
	var h := cm.gen.height(C.x, C.z - 9.0)
	var z := sp.spawn(kind, Vector3(C.x + 1.0, h + 0.1, C.z - 9.0), 5)  # 문 반대쪽(북쪽)
	var best := 1e9
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 25000:
		z.hear_noise(p.global_position, 40.0)
		await physics_frames(10)
		best = minf(best, Vector2(z.global_position.x, z.global_position.z).distance_to(Vector2(p.global_position.x, p.global_position.z)))
		if best < 1.6 or z.bash_hits > 0:
			break
	get_tree().physics_frame.disconnect(keep)
	return {"zombie": z, "best": best, "room": r, "player": p}


func test_zombie_goes_around_through_doorway_without_bashing() -> void:
	var w := await _zombie_vs_player("walker", "doorway")
	var z: Zombie = w["zombie"]
	assert_lt(w["best"], 1.6, "문틀로 돌아 들어와 플레이어에게 닿음 (최단 %.2fm)" % w["best"])
	assert_eq(z.bash_hits, 0, "열린 길이 있으면 벽을 부수지 않음")
	for wall: StructurePiece in w["room"]["walls"]:
		assert_almost(wall.hp, wall.max_hp(), 0.01, "벽 멀쩡함")


func test_zombie_bashes_closed_base() -> void:
	var w := await _zombie_vs_player("walker", "wall")
	var z: Zombie = w["zombie"]
	assert_gt(z.bash_hits, 0, "막힌 기지는 부수기 시작")
	assert_gt(w["best"], 1.6, "벽을 뚫고 들어가지는 않음")
	var tgt := z.bash_target
	assert_true(tgt != null and StructureDB.piece_class(tgt.type) == "wall", "벽을 부숨(토대가 아님): %s" % (tgt.type if tgt != null else "없음"))


func test_window_wall_and_machine_are_obstacles() -> void:
	# 창문 벽(벽 종류)과 기계(작업대·상자)도 돌아가는 장애물
	await _world()
	var h := cm.gen.height(C.x, C.z)
	bs.place("window", Transform3D(Basis(), Vector3(C.x, h, C.z)))
	bs.place("workbench", Transform3D(Basis(), Vector3(C.x + 6.0, h, C.z)))
	bs.place("storage", Transform3D(Basis(), Vector3(C.x - 6.0, h, C.z)))
	await _settle_nav()
	assert_gt(_gap(Vector3(C.x + 1.0, h, C.z)), 0.25, "창문 벽 자리는 걸을 수 없음")
	assert_gt(_gap(Vector3(C.x + 6.0, h, C.z)), 0.25, "작업대 자리는 걸을 수 없음")
	assert_gt(_gap(Vector3(C.x - 6.0, h, C.z)), 0.25, "상자 자리는 걸을 수 없음")


func test_quick_building_rebakes_once_or_twice() -> void:
	await _world()
	var before := _chunk().nav_rebakes
	_room()
	await _settle_nav()
	var n := _chunk().nav_rebakes - before
	assert_gt(n, 0)
	assert_lt(n, 3, "한 번에 지은 부품 13개 → 다시 굽기 %d번" % n)


func test_chunk_loaded_later_includes_structures() -> void:
	await _world()
	_room("wall")
	await _settle_nav()
	var c := cm.gen.chunk_of(C)
	cm.unload(c)
	await physics_frames(2)
	cm.load_around_now(C, 0)
	var ch := _chunk()
	var t0 := Time.get_ticks_msec()
	while not ch.is_nav_on_map() and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	assert_eq(ch.nav_rebakes, 0, "다시 올린 청크는 처음 굽기에 건축물이 들어감")
	var h := cm.gen.height(C.x, C.z)
	assert_gt(_gap(Vector3(C.x + 1.5, h, C.z - 3.0)), 0.25, "벽 자리는 걸을 수 없음")


func test_load_save_rebakes_and_clear_removes() -> void:
	await _world()
	_room("wall")
	await _settle_nav()
	var saved := bs.save_state()
	var h := cm.gen.height(C.x, C.z)
	var wall_pt := Vector3(C.x + 1.5, h, C.z - 3.0)
	var before := {}
	for c: Vector2i in cm.chunks:
		before[c] = (cm.chunks[c] as TerrainChunk).nav_rebakes
	bs.clear_all()
	await _settle_nav()
	assert_lt(_gap(wall_pt), 0.2, "건축물을 모두 지우면 다시 걸을 수 있음")
	# 모두 지우기·불러오기는 어디가 바뀌었는지 모르므로 올라와 있는 청크를 모두 다시 굽는다
	var all_rebaked := true
	for c: Vector2i in cm.chunks:
		all_rebaked = all_rebaked and (cm.chunks[c] as TerrainChunk).nav_rebakes > int(before.get(c, 999))
	assert_true(all_rebaked, "모두 지우면 청크 %d개 모두 다시 구움" % cm.chunks.size())
	bs.load_state(saved)
	await _settle_nav()
	assert_gt(_gap(wall_pt), 0.25, "불러온 벽이 다시 길을 막음")


func test_zombie_climbs_low_step_like_navmesh() -> void:
	# 길찾기는 0.5m 턱까지 오를 수 있다고 본다 → 좀비도 0.4m 토대 가장자리를 오른다
	var a := TestHelpers.make_arena(self)
	var arena: Node3D = a["root"]
	var player: Player = a["player"]
	player.global_position = Vector3(0, 0.45, -6)
	var keep := func() -> void: player.stats.health = 100.0
	get_tree().physics_frame.connect(keep)
	arena.add_child(TestHelpers.make_box_body(Vector3(6, 0.4, 6), Vector3(0, 0.2, -6)))
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	await physics_frames(5)
	var z := sp.spawn("walker", Vector3(0, 0.05, 2), 3)
	var t0 := Time.get_ticks_msec()
	while z.global_position.y < 0.3 and Time.get_ticks_msec() - t0 < 10000:
		z.hear_noise(player.global_position, 40.0)
		await physics_frames(10)
	get_tree().physics_frame.disconnect(keep)
	assert_gt(z.global_position.y, 0.3, "좀비가 0.4m 턱 위로 올라섬")


func test_building_over_frames_is_batched() -> void:
	# 한 프레임에 하나씩 지어도 잠깐 모았다가 한 번에 굽는다
	await _world()
	var before := _chunk().nav_rebakes
	var h := cm.gen.height(C.x, C.z)
	for i in 8:
		bs.place("spikes", Transform3D(Basis(), Vector3(C.x - 8.0 + i * 2.2, h, C.z + 8.0)))
		# 0.1초(모으는 시간 0.3초보다 짧음) 뒤 다음 것. 그 사이 시작된 굽기가 있으면 끝날 때까지(실제 시간) 기다린다
		await physics_frames(6)
		var t0 := Time.get_ticks_msec()
		while (_chunk().nav_rebaking or not _chunk().is_nav_current()) and Time.get_ticks_msec() - t0 < 5000:
			await get_tree().process_frame
	await _settle_nav()
	var n := _chunk().nav_rebakes - before
	assert_gt(n, 0)
	assert_lt(n, 3, "0.1초 간격으로 지은 부품 8개 → 다시 굽기 %d번" % n)
	assert_gt(_gap(Vector3(C.x - 8.0 + 3 * 2.2, h, C.z + 8.0)), 0.25, "가시 울타리 자리는 돌아감")


func test_structures_placed_before_first_nav_bake() -> void:
	# 불러오기처럼 청크 길찾기가 아직 없을 때 지어진 것도 첫 메시가 들어간 뒤 반영된다
	cm = ChunkManager.new()
	add_child(cm)
	bs = BuildingSystem.new()
	add_child(bs)
	cm.load_around_now(C, 1)
	map = cm.get_world_3d().navigation_map
	_room("wall")
	await _all_on_map()
	await _settle_nav()
	var h := cm.gen.height(C.x, C.z)
	assert_gt(_gap(Vector3(C.x + 1.5, h, C.z - 3.0)), 0.25, "첫 굽기 뒤에 벽이 반영됨")




## 계단 + 2층 바닥: 땅 → 계단 → 2층 바닥
func _stairs_house() -> Dictionary:
	var h := cm.gen.height(C.x, C.z) + TOP
	var a := Vector3(C.x, h, C.z)  # 계단 토대(남쪽)
	var b := Vector3(C.x, h, C.z - 3.0)  # 2층 토대(북쪽)
	bs.place("foundation", Transform3D(Basis(), a), 1.0)
	bs.place("foundation", Transform3D(Basis(), b), 1.0)
	bs.place("wall", Transform3D(Basis(), b + Vector3(0, 0, -1.5)))
	bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), b + Vector3(-1.5, 0, 0)))
	bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), b + Vector3(1.5, 0, 0)))
	var fl := bs.place("floor", Transform3D(Basis(), b + Vector3(0, StructureDB.H, 0)))
	var st := bs.place("stairs", Transform3D(Basis(), a))  # 계단은 -z(북쪽)로 올라감
	return {"floor": fl, "stairs": st, "top": b + Vector3(0, StructureDB.H, 0)}


func test_stairs_lead_to_second_floor() -> void:
	await _world()
	var s := _stairs_house()
	await _settle_nav()
	var top: Vector3 = s["top"]
	var from := Vector3(C.x, cm.gen.height(C.x, C.z + 7.0), C.z + 7.0)
	var path := NavigationServer3D.map_get_path(map, from, top, true)
	assert_gt(path.size(), 1)
	if path.size() > 1:
		assert_lt(Vector2(path[-1].x, path[-1].z).distance_to(Vector2(top.x, top.z)), 0.6, "계단으로 2층 바닥까지 길")
		assert_gt(path[-1].y, top.y - 0.3, "길 끝이 2층 높이 (%.2f)" % path[-1].y)
	# 좀비도 실제로 오른다. 여러 곳에서 출발(계단 칸 모서리에 걸쳐 다음 칸 앞에 끼던 자리 포함)
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	p.position = top + Vector3(0.6, 0.3, -0.6)
	add_child(p)
	var keep := func() -> void: p.stats.health = 100.0
	get_tree().physics_frame.connect(keep)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	add_child(sp)
	await physics_frames(5)
	var offsets: Array[Vector3] = [Vector3.ZERO, Vector3(0.4, 0, 1.4), Vector3(2.6, 0, 1.4), Vector3(3.7, 0, -2.0), Vector3(-4.0, 0, -0.3), Vector3(1.5, 0, -0.3)]
	var stuck: PackedStringArray = []
	for off in offsets:
		var z := sp.spawn("walker", from + off + Vector3(0, 0.1, 0), 9)
		var best_y := -INF
		var frames := 0
		var t0 := Time.get_ticks_msec()
		while frames < 1500 and best_y < top.y - 0.3 and Time.get_ticks_msec() - t0 < 20000:
			z.hear_noise(p.global_position, 40.0)
			await physics_frames(10)
			frames += 10
			best_y = maxf(best_y, z.global_position.y)
		if best_y < top.y - 0.3:
			stuck.append("%s → 최고 %.2f" % [off, best_y])
		z.deactivate()
		await physics_frames(2)
	get_tree().physics_frame.disconnect(keep)
	assert_eq(stuck.size(), 0, "좀비가 계단으로 2층(%.2f)까지 올라옴. 멈춘 출발점: %s" % [top.y, ", ".join(stuck)])
	var stairs: StructurePiece = s["stairs"]
	assert_almost(stairs.hp, stairs.max_hp(), 0.01, "오르는 계단을 부수지 않음")


## 기억해 둔 덩어리는 문을 여닫거나 자리가 바뀌면 새로 구하고, 여닫을 때는 문짝이 떠난 자리까지 알린다(v0.75).
func test_kept_solids_follow_door_and_place() -> void:
	bs = BuildingSystem.new()
	add_child(bs)
	var d := bs.place("door", Transform3D(Basis(), Vector3(2, 0, 3)))
	var shut := d.nav_rect()
	var shut_verts: PackedVector3Array = d.nav_solids()[0]["verts"]
	assert_true(is_same(d.nav_solids(), d.nav_solids()), "그대로면 다시 만들지 않음")
	var told: Array[Rect2] = []
	var hear := func(r: Rect2) -> void: told.append(r)
	EventBus.structure_nav_changed.connect(hear)
	d.set_open(true)
	EventBus.structure_nav_changed.disconnect(hear)
	var wide := d.nav_rect()
	assert_true(d.nav_solids()[0]["verts"] != shut_verts, "열린 문짝 자리")
	assert_true(told.size() == 1 and told[0].encloses(shut) and told[0].encloses(wide), "닫힌 자리와 열린 자리를 함께 알림")
	d.set_open(false)
	assert_eq(d.nav_solids()[0]["verts"], shut_verts, "닫으면 처음과 같음")
	d.global_position += Vector3(5, 0, 0)
	assert_almost(d.nav_rect().position.x, shut.position.x + 5.0, 0.001, "옮기면 따라감")


## 여러 청크가 함께 바뀌어도 한 프레임에 한 청크만 굽기 시작하고, 끝내 모두 굽는다(v0.75).
func test_rebakes_start_one_chunk_per_frame() -> void:
	await _world()
	var before := {}
	for c: Vector2i in cm.chunks:
		before[c] = (cm.chunks[c] as TerrainChunk).nav_rebakes
	EventBus.structure_nav_changed.emit(Rect2())
	assert_eq(cm._nav_dirty.size(), cm.chunks.size())
	var most := 0
	var t0 := Time.get_ticks_msec()
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 15000:
		var had := cm._nav_dirty.size()
		await get_tree().physics_frame
		most = maxi(most, had - cm._nav_dirty.size())
	assert_eq(most, 1, "한 프레임에 시작한 수")
	for c: Vector2i in cm.chunks:
		assert_eq((cm.chunks[c] as TerrainChunk).nav_rebakes, int(before[c]) + 1, "모두 한 번씩 다시 구움")
