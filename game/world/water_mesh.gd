## 청크 하나의 물 표면(순수 계산, 작업 스레드에서 호출): 바다는 물에 잠긴 칸마다 네모, 강은 물길을 따라가는 띠.
## 정점 색: r = 깊이(0~8m → 0~1), g = 강이면 1(물살), a = 1. UV = 강을 따라간 거리(물살 방향).
class_name WaterMesh
extends RefCounted

const DEPTH_RANGE := 8.0
## 바다 칸 크기(지면 격자 칸 수)
const SEA_CELLS := 2
## 강 띠의 가로 점(반폭 비율). 물가보다 조금 넓게 깔아 땅과 만나는 선이 자연스럽게 생긴다.
const ACROSS: Array[float] = [-1.0, -0.5, 0.0, 0.5, 1.0]


## {verts, colors, uvs}(좌표는 청크 기준) 또는 물이 없으면 {}. hs = 지면 높이 격자((n+1)²).
static func build(g: TerrainGen, cx: int, cz: int, hs: PackedFloat32Array) -> Dictionary:
	var verts := PackedVector3Array()
	var colors := PackedColorArray()
	var uvs := PackedVector2Array()
	var n := g.resolution
	var cell := g.chunk_size / n
	var sea := g.island.sea
	var o := g.chunk_origin(cx, cz)
	if g.island.coarse(o.x + g.chunk_size * 0.5, o.z + g.chunk_size * 0.5) < sea + 25.0:
		for j in range(0, n, SEA_CELLS):
			for i in range(0, n, SEA_CELLS):
				var low := INF
				for dj in SEA_CELLS + 1:
					for di in SEA_CELLS + 1:
						low = minf(low, hs[(j + dj) * (n + 1) + i + di])
				if low >= sea:
					continue
				var q: Array = []
				for c: Vector2i in [Vector2i(0, 0), Vector2i(SEA_CELLS, 0), Vector2i(SEA_CELLS, SEA_CELLS), Vector2i(0, SEA_CELLS)]:
					var h := hs[(j + c.y) * (n + 1) + i + c.x]
					q.append([Vector3((i + c.x) * cell, sea, (j + c.y) * cell), Color(clampf((sea - h) / DEPTH_RANGE, 0.0, 1.0), 0.0, 0.0), Vector2.ZERO])
				for k: int in [0, 1, 2, 0, 2, 3]:
					verts.append(q[k][0])
					colors.append(q[k][1])
					uvs.append(q[k][2])
	var found := g.island.rivers.segments_in(Rect2(o.x, o.z, g.chunk_size, g.chunk_size).grow(12.0))
	for li: int in found:
		var l := g.island.rivers.lines[li]
		for s: int in found[li]:
			var mid := (l.pts[s] + l.pts[s + 1]) * 0.5
			if floori(mid.x / g.chunk_size) != cx or floori(mid.y / g.chunk_size) != cz:
				continue
			if l.h[s] < sea + 0.02 and l.h[s + 1] < sea + 0.02:
				continue  # 하구: 바다 면이 대신한다
			var rows: Array = [_river_row(l, s, o), _river_row(l, s + 1, o)]
			for a in ACROSS.size() - 1:
				var q: Array = [rows[0][a], rows[0][a + 1], rows[1][a + 1], rows[1][a]]
				# 위에서 볼 때 시계 방향이 앞면
				var up: bool = ((q[2][0] - q[0][0]) as Vector3).cross(q[1][0] - q[0][0]).y > 0.0
				for k: int in ([0, 1, 2, 0, 2, 3] if up else [0, 2, 1, 0, 3, 2]):
					verts.append(q[k][0])
					colors.append(q[k][1])
					uvs.append(q[k][2])
	return {} if verts.is_empty() else {"verts": verts, "colors": colors, "uvs": uvs}


static func _river_row(l: PathLine, i: int, o: Vector3) -> Array:
	var side := l.tan[i].orthogonal()
	var w := l.half_w[i] + 0.9
	var row: Array = []
	for a in ACROSS:
		var p := l.pts[i] + side * (a * w)
		var q := minf(absf(a) * w / l.half_w[i], 1.0)
		row.append([Vector3(p.x - o.x, l.h[i], p.y - o.z), Color(clampf(l.depth[i] * (1.0 - q * q) / DEPTH_RANGE, 0.0, 1.0), 1.0, 0.0), Vector2(a, i * PathLine.STEP)])
	return row
