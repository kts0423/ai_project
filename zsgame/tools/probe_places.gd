## 볼거리 배치 조사(개발용): 시드마다 몇 곳이 놓였는지, 계산 시간, 땅의 아무 곳에서 가장 가까운 볼 곳(마을·시설·볼거리)까지의 거리를 적는다.
## 인자: --seeds=1,2,3 --list(자리 전부)
extends Node


func _ready() -> void:
	var seeds := PackedStringArray(["20261217", "1", "2", "3", "7"])
	var full := false
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seeds="):
			seeds = a.substr(8).split(",")
		full = full or a == "--list"
	for e in PlaceGen.validate():
		print("자료 오류: ", e)
	for sd in seeds:
		_survey(int(sd), full)
	get_tree().quit()


func _survey(sd: int, full: bool) -> void:
	var gen := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], DataFiles.load_dict("res://data/buildings.json"), TerrainGen.LATEST_WORLD, sd)
	gen.atlas.all_towns()
	gen.atlas.facilities()
	var t0 := Time.get_ticks_usec()
	var list := gen.atlas.places()
	var ms := (Time.get_ticks_usec() - t0) / 1000.0
	var n := {}
	for f: Dictionary in list:
		n[f["kind"]] = int(n.get(f["kind"], 0)) + 1
		if full:
			print("  %s (%d, %d) 높이 %.1f 방향 %d도" % [f["id"], f["center"].x, f["center"].y, f["pad_h"], rad_to_deg(f["yaw"])])
	var old := PackedVector2Array()
	for t: Dictionary in gen.atlas.all_towns():
		old.append((t["bbox"] as Rect2).get_center())
	for f: Dictionary in gen.atlas.facilities():
		old.append(f["center"])
	var all := old.duplicate()
	for f: Dictionary in list:
		all.append(f["center"])
	var before: Array[float] = []
	var after: Array[float] = []
	for p: Vector2 in PlaceGen._land_points(gen)["wild"]:
		before.append(_nearest(p, old))
		after.append(_nearest(p, all))
	before.sort()
	after.sort()
	print("시드 %d: 볼거리 %d곳 %s, 계산 %.0fms" % [sd, list.size(), n, ms])
	print("  가장 가까운 볼 곳까지(중앙값/상위 90%%/최대): 전 %d/%d/%dm, 후 %d/%d/%dm" % [before[before.size() / 2], before[before.size() * 9 / 10], before[-1], after[after.size() / 2], after[after.size() * 9 / 10], after[-1]])


func _nearest(p: Vector2, list: PackedVector2Array) -> float:
	var best := INF
	for q in list:
		best = minf(best, p.distance_to(q))
	return best
