## 시설 길찾기 점검(개발용): 시드마다 큰 시설 셋을 실제로 올려 길을 굽고, 정문 앞에서 방·문·주둔 자리까지 이어지는지 본다.
## 볼거리(--kind=places)는 땅 가장자리에서 좀비·경비 자리와 바닥에 놓인 상자 앞까지 이어지는지 본다.
## 인자: --world=판 --seeds=1,2,3 --kind=시설|places|places:종류
extends Node

## 시설마다 출발점(시설 기준 z)과 꼭 닿아야 하는 방 [x, z, 높이]
const FROM_Z := {"military": 52.0, "power_plant": 58.0, "research_lab": 50.0, "outpost": 38.0, "city": 92.0, "industrial": 70.0, "strip_mine": 66.0, "chem_plant": 66.0}
const ROOMS := {
	"military": [[7.2, 33.6, 0.0], [0.5, -20.5, 0.0], [-37.5, 23.0, 0.0], [-37.5, 1.5, 0.0]],
	"power_plant": [[7.2, 39.6, 0.0], [-4.0, -8.5, 0.0], [-24.0, -9.0, 0.0], [16.0, 14.0, 0.0], [34.0, 33.0, 0.0], [-39.5, 9.0, 0.0], [30.0, 9.0, 0.0]],
	"industrial": [[7.2, 57.6, 0.0], [-19.0, 47.0, 0.0], [-21.0, 48.0, 3.3], [-21.4, 37.4, 6.6], [-54.0, 40.0, 0.0], [-54.0, 6.0, 0.0], [-66.8, 40.0, 0.0], [0.0, -8.0, 0.0], [-11.8, -15.6, 0.0], [11.0, -8.2, 0.0], [-7.4, -8.2, 0.0], [5.6, -24.6, 0.0],
		[27.5, 8.0, 0.0], [49.0, 35.0, 0.0], [53.0, 38.0, 0.0], [71.0, 14.0, 0.0], [-34.0, 8.0, 0.0]],
	"city": [[-88.0, 60.0, 0.0], [-81.0, 60.0, 0.0], [-95.0, 61.0, 3.3], [-81.0, 55.0, 13.2], [-88.0, 55.0, 16.5], [-9.4, 68.0, 0.0], [-18.0, 73.6, 3.3], [-10.0, 60.0, 6.6], [15.0, 68.0, 0.0], [-68.0, 8.0, 0.0], [-80.0, 2.6, 3.3], [-80.0, 14.0, 6.6],
		[-29.0, 33.0, 0.0], [-38.0, 20.0, 3.3], [12.0, 24.0, 0.0], [24.0, 17.5, 0.0], [11.0, -6.0, 0.0], [22.0, -14.0, 6.6], [74.0, 10.0, 0.0], [70.0, 10.0, 3.3], [84.0, 10.0, 6.6], [87.0, 20.6, 0.0], [31.0, -54.0, 13.2]],
	"strip_mine": [[7.2, 55.6, 0.0], [-32.5, -12.5, 0.2], [-19.0, -8.2, 0.2], [-19.0, -16.0, 0.2], [-13.0, -17.9, 0.2], [-18.0, -16.0, 4.9], [-29.2, -20.0, 4.9], [-51.0, -13.4, -2.5], [-22.0, -16.0, -7.0], [-55.0, -10.0, -7.0], [0.0, 5.0, -3.5],
		[-27.2, 30.4, 0.0], [28.0, 44.7, 0.0], [34.3, 44.7, 0.0], [38.6, 45.4, 0.0], [27.5, 45.3, 3.0], [33.5, 45.3, 3.0], [60.0, 47.0, 0.0], [54.0, 12.0, 0.0], [-54.0, 46.0, 0.0]],
	"chem_plant": [[7.2, 51.6, 0.0], [-9.2, 49.0, 0.0], [-29.0, -2.0, 0.0], [-40.0, -11.0, 0.0], [-28.0, -15.6, 0.0], [-24.0, -15.4, 4.4], [-41.0, -15.4, 4.4], [18.0, 1.4, 0.0], [23.0, 0.0, 0.0], [32.0, -36.0, 0.0], [40.0, -30.0, 0.0],
		[4.0, -33.0, 0.0], [56.0, 0.0, 0.0], [-34.0, 40.0, 0.0], [34.0, 42.0, 0.0], [64.0, 40.0, 0.0], [-66.0, 46.0, 0.0], [-66.0, 18.0, 0.0]],
	"outpost": [[7.2, 23.0, 0.0], [-6.0, -11.2, 0.0], [0.0, -11.2, 0.0], [6.0, -11.2, 0.0], [-18.6, 2.0, 0.0], [23.5, 2.0, 0.0], [-20.0, -16.0, 0.0]],
	"research_lab": [[7.2, 35.6, 0.0], [0.0, -3.0, 0.0], [-15.0, -14.0, -5.2], [-10.0, -2.0, -10.8]],
}


func _ready() -> void:
	var seeds := PackedStringArray(["20261217", "1", "3"])
	var world := TerrainGen.LATEST_WORLD
	var kind := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seeds="):
			seeds = a.substr(8).split(",")
		elif a.begins_with("--world="):
			world = int(a.substr(8))
		elif a.begins_with("--kind="):
			kind = a.substr(7)
	var cm := ChunkManager.new()
	add_child(cm)
	for sd in seeds:
		cm.rebuild_world(world, int(sd))
		for f: Dictionary in cm.gen.atlas.places() if kind.begins_with("places") else []:
			if kind == "places" or kind == "places:" + f["kind"]:
				await _check(cm, f, "판 %d 시드 %s %s" % [world, sd, f["id"]])
		for f: Dictionary in cm.gen.atlas.facilities():
			if kind == "" or f["kind"] == kind:
				await _check(cm, f, "판 %d 시드 %s %s" % [world, sd, f["kind"]])
	get_tree().quit()


func _at(f: Dictionary, x: float, z: float, y: float) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + y, w.y)


func _check(cm: ChunkManager, f: Dictionary, tag: String) -> void:
	cm.load_around_now(_at(f, 0, 0, 0), 2)
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 25000:
		await get_tree().physics_frame
		if cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			break
	var spots: Array = (ROOMS.get(f["kind"], []) as Array).duplicate()
	if PlaceGen.is_place(f):
		for g: Dictionary in f["def"]["guards"]:
			spots.append([g["at"][0], g["at"][1], 0.0])
		for b: Dictionary in f["def"]["buildings"]:
			var xf := Transform3D(Basis(Vector3.UP, deg_to_rad(float(b["yaw_deg"]))), Vector3(b["pos"][0], 0, b["pos"][1]))
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "r", Transform3D())["containers"]:
				var p := xf * ((c["pos"] as Vector3) + Basis(Vector3.UP, c["yaw"]) * Vector3(0, 0, 1.0))
				if absf(p.y) < 1.0:
					spots.append([p.x, p.z, p.y])
	for e: Array in f.get("cave", {}).get("ores", []) + f.get("cave", {}).get("boxes", []):  # 광맥·상자 앞에 설 수 있는지
		var room: Dictionary = {}
		for r: Dictionary in f["cave"]["rooms"]:
			if room.is_empty() or (r["at"] as Vector3).distance_to(e[1]) < (room["at"] as Vector3).distance_to(e[1]):
				room = r
		var p: Vector3 = e[1] + ((room["at"] as Vector3) - (e[1] as Vector3)).normalized() * 1.6
		spots.append([p.x, p.z, p.y])
	for r: Array in f.get("residents", f["def"]["residents"]):
		spots.append([r[1], r[2], r[3] if r.size() > 3 else 0.0])
	for lv: Dictionary in f["def"].get("underground", {}).get("levels", []):
		for d: Array in lv["doors"]:
			spots.append([d[0], d[1], lv["y"]])
	var map := cm.get_world_3d().navigation_map
	var from := _at(f, 0.0, FROM_Z.get(f["kind"], f["lhalf"].y - 0.3), 0.0)
	from.y = cm.gen.height(from.x, from.z)
	var bad: Array = []
	for s: Array in spots:
		var to := _at(f, s[0], s[1], s[2])
		var path := TestHelpers.floor_path(map, from, to)
		var off := path[path.size() - 1].distance_to(to) if path.size() > 1 else 99.0
		if off > 1.3:
			bad.append("%s(%.1f)" % [s, off])
	for r: Dictionary in f.get("cave", {}).get("rooms", []):  # 동굴은 방에서 입구로, 방끼리도
		for q: Vector3 in [Vector3(0, 0, 7.0)] + (f["cave"]["rooms"] as Array).map(func(o: Dictionary) -> Vector3: return o["at"]):
			var a := _at(f, r["at"].x, r["at"].z, r["at"].y)
			var b := _at(f, q.x, q.z, q.y)
			var path := TestHelpers.floor_path(map, a, b)
			if path.is_empty() or path[path.size() - 1].distance_to(b) > 1.3:
				var e := path[path.size() - 1] if not path.is_empty() else a
				bad.append("방 %s에서 %s로(%.1f, 끊긴 곳 청크 안 %.1f,%.1f 높이 %.1f)" % [r["at"].round(), q.round(), e.distance_to(b), fposmod(e.x, 64.0), fposmod(e.z, 64.0), e.y])
	print("%s 각도 %.0f: %d곳 중 못 닿음 %d %s" % [tag, rad_to_deg(f["yaw"]), spots.size(), bad.size(), bad.slice(0, 8)])
