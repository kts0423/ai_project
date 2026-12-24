## 물자 총량 조사(개발용): 섬 전체의 상자·차량·자원을 세고, 전리품 표 기댓값을 곱해 거리·장소별로 얼마나 있는지 적는다.
## 인자: --seeds=1,2,3 --radius=시작점 둘레 몇 m까지 땅의 자원을 셀지
extends Node

const RINGS := [200.0, 400.0, 800.0, 100000.0]
const ROLLS := 3000

var _mean: Dictionary = {}  # 상자 종류 -> {물건: 평균 개수}


func _ready() -> void:
	var seeds := PackedStringArray(["20261217", "1", "3"])
	var radius := 800.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seeds="):
			seeds = a.substr(8).split(",")
		elif a.begins_with("--radius="):
			radius = float(a.substr(9))
	for sd in seeds:
		_survey(int(sd), radius)
	get_tree().quit()


## 상자 하나에서 나오는 물건의 평균 개수.
func mean_of(kind: String) -> Dictionary:
	if not _mean.has(kind):
		var sum := {}
		for i in ROLLS:
			for e: Dictionary in LootDB.roll_for_container(kind, 1000 + i):
				sum[e["item"]] = float(sum.get(e["item"], 0.0)) + float(e["qty"]) / ROLLS
		_mean[kind] = sum
	return _mean[kind]


func _survey(sd: int, radius: float) -> void:
	var gen := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], DataFiles.load_dict("res://data/buildings.json"), TerrainGen.LATEST_WORLD, sd)
	var boxes := {}  # 자리 -> {상자 종류: 수}
	var nodes := {}  # 고리 -> {자원 종류: 수}
	var from := gen.chunk_of_xz(gen.island.origin)
	var to := gen.chunk_of_xz(gen.island.origin + Vector2.ONE * gen.island.cell * gen.island.n)
	for cz in range(from.y, to.y + 1):
		for cx in range(from.x, to.x + 1):
			var o := gen.chunk_origin(cx, cz)
			var at := Vector2(o.x + 32.0, o.z + 32.0)
			var ring := _ring(at.length())
			for s: Dictionary in gen.atlas.sites_for_chunk(cx, cz):
				for c: Dictionary in BuildingGen.build(s, gen.bcfg["types"][s["type"]], "p")["containers"]:
					_count(boxes, ring, c["kind"])
			for v: Dictionary in TownGen.chunk_extras(gen, cx, cz)["vehicles"]:
				_count(boxes, ring, v["kind"])
			for n: Dictionary in PlaceGen.chunk_objects(gen, cx, cz, PackedVector2Array()):
				_count(nodes, "볼거리·길가 " + ring, n["kind"])
			if at.length() < radius:
				for n: Dictionary in ChunkBuilder.place_objects(gen, cx, cz, gen.chunk_ctx(cx, cz)):
					_count(nodes, ring, n["kind"])
	for f: Dictionary in gen.atlas.facilities():
		if f["def"].get("safe", false):  # 거점 물건은 뒤지지 않는다
			continue
		var p: Vector2 = f["center"]
		var tag := "%s(%dm)" % [f["kind"], int(p.length())]
		for b: Dictionary in f["def"]["buildings"]:
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "p", Transform3D())["containers"]:
				_count(boxes, tag, c["kind"])
		for i in (f["def"].get("underground", {}).get("levels", []) as Array).size():
			for c: Dictionary in Underground.build_level(f["def"], i, 1, "p", Transform3D())["containers"]:
				_count(boxes, tag, c["kind"])
		for v: Array in f["def"]["vehicles"]:
			_count(boxes, tag, v[0])
	for f: Dictionary in gen.atlas.places():
		var ring := _ring((f["center"] as Vector2).length())
		for b: Dictionary in f["def"]["buildings"]:
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "p", Transform3D())["containers"]:
				_count(boxes, "볼거리 " + ring, c["kind"])
		for c: Array in f.get("cave", {}).get("boxes", []):
			_count(boxes, "동굴", c[0])
		for v: Array in f["def"]["vehicles"]:
			_count(boxes, "볼거리 " + ring, v[0])
	for where: String in boxes:
		var total := {}
		var n := 0
		for kind: String in boxes[where]:
			n += boxes[where][kind]
			var m := mean_of(kind)
			for item: String in m:
				total[item] = float(total.get(item, 0.0)) + m[item] * boxes[where][kind]
		var line := PackedStringArray()
		var ids := total.keys()
		ids.sort()
		for item: String in ids:
			line.append("%s %.1f" % [item, total[item]])
		print("시드 %d | %s | 상자 %d %s\n    %s" % [sd, where, n, boxes[where], ", ".join(line)])
	print("시드 %d | 땅의 자원 %s" % [sd, nodes])


func _count(into: Dictionary, where: String, kind: String) -> void:
	if not into.has(where):
		into[where] = {}
	into[where][kind] = int(into[where].get(kind, 0)) + 1


func _ring(d: float) -> String:
	for r: float in RINGS:
		if d < r:
			return "~%dm" % int(r) if r < 9999.0 else "나머지"
	return ""
