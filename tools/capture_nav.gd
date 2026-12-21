## 건축물 길찾기 확인용(개발용, 게임에 포함 안 됨): 기지 둘레 길찾기 메시·건축물·좀비 경로를 JSON으로 내보낸다.
## 실행: godot --headless --path . res://tools/capture_nav.tscn -- --out=/경로/nav.json
## 그림: python3 tools/draw_nav.py nav.json nav.png
extends Node

const C := Vector3(10.0, 0.0, 10.0)


func _ready() -> void:
	var out := "user://nav.json"
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out = arg.substr(6)
	var cm := ChunkManager.new()
	add_child(cm)
	var bs := BuildingSystem.new()
	add_child(bs)
	cm.load_around_now(C, 1)
	var map := cm.get_world_3d().navigation_map
	var chunk: TerrainChunk = cm.chunks[cm.gen.chunk_of(C)]
	var t0 := Time.get_ticks_msec()
	while not chunk.is_nav_on_map() and Time.get_ticks_msec() - t0 < 15000:
		await get_tree().physics_frame
	var h := cm.gen.height(C.x, C.z) + 0.1
	# 6x6m 방(남쪽 왼쪽 칸 = 문틀) + 동쪽에 막힌 방(3x3m)
	for dx: float in [-1.5, 1.5]:
		for dz: float in [-1.5, 1.5]:
			bs.place("foundation", Transform3D(Basis(), Vector3(C.x + dx, h, C.z + dz)), 1.0)
	for i in 2:
		var x := C.x - 1.5 + i * 3.0
		var z := C.z - 1.5 + i * 3.0
		bs.place("wall", Transform3D(Basis(), Vector3(x, h, C.z - 3.0)))
		bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(C.x - 3.0, h, z)))
		bs.place("wall", Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(C.x + 3.0, h, z)))
	bs.place("wall", Transform3D(Basis(), Vector3(C.x + 1.5, h, C.z + 3.0)))
	bs.place("doorway", Transform3D(Basis(), Vector3(C.x - 1.5, h, C.z + 3.0)))
	var e := Vector3(C.x + 9.0, h, C.z)
	bs.place("foundation", Transform3D(Basis(), e), 1.0)
	for k in 4:
		var b := Basis(Vector3.UP, k * PI * 0.5)
		bs.place("wall", Transform3D(b, e + b * Vector3(0, 0, 1.5)))
	for i in 5:
		bs.place("spikes", Transform3D(Basis(), Vector3(C.x - 6.0 + i * 2.4, h - 0.1, C.z - 7.0)))
	await physics_frames(2)
	t0 = Time.get_ticks_msec()
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	# 지역에 새 메시가 들어간 뒤(nav_rebuild_pending) 맵은 비동기로 조금 늦게 바뀐다 → 실제 시간 1.5초 더 기다린다(개발용 그림이라 충분)
	t0 = Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 1500:
		await get_tree().physics_frame
	var polys: Array = []
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		if ch.nav_region == null:
			continue
		var nm := ch.nav_region.navigation_mesh
		var v := nm.get_vertices()
		for i in nm.get_polygon_count():
			var pts: Array = []
			for idx in nm.get_polygon(i):
				var w := ch.global_position + v[idx]
				pts.append([w.x, w.z, w.y])
			polys.append(pts)
	var boxes: Array = []
	for n in get_tree().get_nodes_in_group("structures"):
		var piece := n as StructurePiece
		for b: Dictionary in piece.nav_boxes():
			var xf: Transform3D = b["xform"]
			var hs: Vector3 = b["size"] * 0.5
			var pts: Array = []
			for q: Vector2 in [Vector2(-hs.x, -hs.z), Vector2(hs.x, -hs.z), Vector2(hs.x, hs.z), Vector2(-hs.x, hs.z)]:
				var w := xf * Vector3(q.x, 0, q.y)
				pts.append([w.x, w.z])
			boxes.append({"type": piece.type, "pts": pts, "walkable": piece.is_nav_walkable()})
	var paths: Array = []
	for from: Vector3 in [Vector3(C.x + 1.0, h, C.z - 12.0), Vector3(C.x + 9.0, h, C.z - 8.0)]:
		for to: Vector3 in [Vector3(C.x, h, C.z), e]:
			var pth := NavigationServer3D.map_get_path(map, from, to, true)
			var pts: Array = []
			for p in pth:
				pts.append([p.x, p.z])
			var reached := pth.size() > 1 and Vector2(pth[-1].x, pth[-1].z).distance_to(Vector2(to.x, to.z)) < 0.6
			paths.append({"pts": pts, "reached": reached, "to": [to.x, to.z]})
	var f := FileAccess.open(out, FileAccess.WRITE)
	f.store_string(JSON.stringify({"center": [C.x, C.z], "polys": polys, "boxes": boxes, "paths": paths}))
	f.close()
	print("capture_nav: %d polys, %d boxes, paths %s" % [polys.size(), boxes.size(), paths.map(func(p: Dictionary) -> bool: return p["reached"])])
	TerrainChunk.wait_all_bakes()
	get_tree().quit()


func physics_frames(n: int) -> void:
	for i in n:
		await get_tree().physics_frame
