## 지하철 노선 점검(개발용): 시드마다 길이·가장 급한 굽이·기울기·땅 두께·계산 시간.
extends Node

func _ready() -> void:
	var cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
	var seeds := [20261217, 2, 9, 77, 5555, 31337, 1, 3, 42, 100, 777, 1234, 9999, 123456, 8, 64]
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--seed="):
			seeds = [int(a.substr(7))]
	for sd: int in seeds:
		var g := TerrainGen.new(cfg, {}, TerrainGen.LATEST_WORLD, sd)
		g.atlas.facilities()
		var m := g.atlas.metro()
		if m == null:
			print("%d: 노선 없음(시설 %d)" % [sd, g.atlas.facilities().size()])
			continue
		var l := m.line
		var tight := INF
		var steep := 0.0
		var cover := INF
		var cover_at := Vector2.ZERO
		var off := 0.0
		for i in l.pts.size() - 1:
			var turn := absf(l.tangent(i * 4.0 - 6.0).angle_to(l.tangent(i * 4.0 + 6.0)))
			tight = minf(tight, 12.0 / maxf(turn, 0.0001))
			steep = maxf(steep, absf(l.h[i + 1] - l.h[i]) / 4.0)
			for side: float in [-3.0, 0.0, 3.0]:
				var p := l.pts[i] + l.tan[i].orthogonal() * side
				var c := g.height(p.x, p.y) - l.h[i] - m.height
				if c < cover:
					cover = c
					cover_at = l.pts[i]
		for s: Dictionary in m.stations:
			for u: float in [-22.0, 0.0, 22.0]:
				var q: Vector2 = MetroMap.track_point(s, u)
				var t := m._t_of(q)
				off = maxf(off, l.point(t).distance_to(q) + absf(l.height_at(t) - MetroMap.track_h(s)))
		var cross := INF  # 떨어져 있어야 할 터널끼리 가장 가까운 거리
		for i in range(0, l.pts.size() - 1, 3):
			for j in range(i + 45, l.pts.size() - 1, 3):
				if l.pts.size() - 1 - j + i >= 45:
					cross = minf(cross, l.pts[i].distance_to(l.pts[j]))
		print("%d: 길이 %.0f 역 %d 옆방 %d 자리 %d | 반지름 %.0f 기울기 %.3f 두께 %.1f@%s 어긋남 %.2f 사이 %.0f | %.0fms %s" % [sd, l.length(), m.stations.size(), m.rooms.size(), m.posts.size(), tight, steep, cover, cover_at.round(), off, cross, m.build_ms, m.stations.map(func(s: Dictionary) -> String: return "%s(%.0f)" % [s["name"], s["pad_h"]])])
	get_tree().quit()
