## 섬 점검(개발용): 시드마다 땅 넓이·높이·강·도로·마을·시설과 계산 시간을 적고, --out=폴더 면 그림(1칸 = 3화소)도 남긴다.
## 인자: --world=판 --seeds=1,2,3 --out=폴더
extends Node


func _ready() -> void:
	var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
	var seeds := PackedStringArray(["20261217", "1", "3", "77", "4242"])
	var world := TerrainGen.LATEST_WORLD
	var out := ""
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seeds="):
			seeds = a.substr(8).split(",")
		elif a.begins_with("--world="):
			world = int(a.substr(8))
		elif a.begins_with("--out="):
			out = a.substr(6)
	for sd in seeds:
		_probe(TerrainGen.new(cfg, {}, world, int(sd)), out)
	get_tree().quit()


func _probe(g: TerrainGen, out: String) -> void:
	var m := g.island
	var t0 := Time.get_ticks_msec()
	var towns := g.atlas.all_towns()
	var t1 := Time.get_ticks_msec()
	var sites := g.atlas.facilities()
	var t2 := Time.get_ticks_msec()
	var metro := g.atlas.metro()
	var land := 0
	var high := 0
	var snow := 0
	var top := 0.0
	var box := Rect2(m.center, Vector2.ZERO)
	for k in m.land.size():
		var h := m.land[k]
		top = maxf(top, h)
		if h > m.sea:
			land += 1
			box = box.expand(m.origin + Vector2(k % m.n, k / m.n) * m.cell)
			high += 1 if h > 26.0 else 0
			snow += 1 if h > float(m.cfg["snow_line"]) else 0
	var km := m.cell * m.cell / 1e6
	var road := 0.0
	for l in m.roads.lines:
		road += l.length()
	print("%d: 땅 %.1fkm² (산 %.0f%% 눈 %.0f%%) 최고 %.0fm 범위 %s | 강 %d 도로 %d개 %.1fkm(일주 %.1f) 마을 %d 시설 %d 지하철 %.1fkm | 섬 %.0fms 마을 %d 시설 %d 지하철 %.0f" % [
		g.seed_value, land * km, 100.0 * high / land, 100.0 * snow / land, top, box, m.rivers.lines.size(), m.roads.lines.size(), road / 1000.0,
		m.roads.lines[0].length() / 1000.0, towns.size(), sites.size(), metro.line.length() / 1000.0 if metro != null else 0.0,
		m.build_ms, t1 - t0, t2 - t1, metro.build_ms if metro != null else 0.0])
	var share := {}
	var all := 0
	for i in range(0, m.n, 4):
		for j in range(0, m.n, 4):
			var p := m.origin + Vector2(i, j) * m.cell
			if m.coarse(p.x, p.y) > m.sea:
				var b := g.biome(p.x, p.y)
				share[b] = int(share.get(b, 0)) + 1
				all += 1
	var said := PackedStringArray()
	for b: String in share:
		said.append("%s %.1f%%" % [b, 100.0 * share[b] / all])
	print("    바이옴 ", ", ".join(said), " | 이름 ", g.zone_names())
	for f: Dictionary in sites:
		print("    %s %s 시작점에서 %.0fm %s" % [f["id"], (f["center"] as Vector2).round(), (f["center"] as Vector2).length(), g.biome(f["center"].x, f["center"].y)])
	if out == "":
		return
	var img := MapView.paint(g)
	var r := Rect2(m.origin - Vector2.ONE * m.cell * 0.5, Vector2.ONE * m.n * m.cell)
	var s := img.get_width() / r.size.x
	for l in m.rivers.lines:
		_plot(img, l, MapView.RIVER, r, s)
	for l in m.roads.lines:
		_plot(img, l, Color.BLACK, r, s)
	if metro != null:
		_plot(img, metro.line, MapView.METRO, r, s)
	for t: Dictionary in towns:
		_dot(img, ((t["bbox"] as Rect2).get_center() - r.position) * s, 3, MapView.TOWN)
	for f: Dictionary in sites:
		_dot(img, ((f["center"] as Vector2) - r.position) * s, 5, Color.RED)
	_dot(img, -r.position * s, 3, Color.WHITE)
	img.save_png("%s/island_w%d_%d.png" % [out, g.world_version, g.seed_value])


func _plot(img: Image, l: PathLine, c: Color, r: Rect2, s: float) -> void:
	for p in l.pts:
		_dot(img, (p - r.position) * s, 1, c)


func _dot(img: Image, at: Vector2, half: int, c: Color) -> void:
	img.fill_rect(Rect2i(Vector2i(at) - Vector2i.ONE * (half - 1), Vector2i.ONE * (half * 2 - 1)), c)
