## 길 여러 개를 칸으로 나눠 담아 "이 점에서 가장 가까운 길"을 빨리 찾는다(도로·강 공용). 만든 뒤에는 읽기만 한다.
class_name PathIndex
extends RefCounted

const CELL := 32.0

var lines: Array[PathLine] = []
var reach: float  ## 이 거리 안의 길만 찾는다
var _cells: Dictionary = {}  # Vector2i -> PackedInt32Array(길 번호 << 16 | 구간 번호)


func _init(path_lines: Array[PathLine], max_reach: float) -> void:
	lines = path_lines
	reach = max_reach
	for li in lines.size():
		var pts := lines[li].pts
		for i in pts.size() - 1:
			var lo := pts[i].min(pts[i + 1]) - Vector2(reach, reach)
			var hi := pts[i].max(pts[i + 1]) + Vector2(reach, reach)
			for cz in range(floori(lo.y / CELL), floori(hi.y / CELL) + 1):
				for cx in range(floori(lo.x / CELL), floori(hi.x / CELL) + 1):
					var k := Vector2i(cx, cz)
					var list: PackedInt32Array = _cells.get(k, PackedInt32Array())
					list.append(li << 16 | i)
					_cells[k] = list


## 길마다 가장 가까운 점 [[길 번호, 거리, t], …](reach 밖의 길은 빠짐). only >= 0이면 그 길만.
func near(x: float, z: float, only := -1) -> Array:
	var out: Array = []
	var list: Variant = _cells.get(Vector2i(floori(x / CELL), floori(z / CELL)))
	if list == null:
		return out
	var cur := -1
	var best := INF
	var best_t := 0.0
	var pts := PackedVector2Array()
	for e: int in (list as PackedInt32Array):
		var li := e >> 16
		if only >= 0 and li != only:
			continue
		if li != cur:
			if cur >= 0 and best < reach * reach:
				out.append([cur, sqrt(best), best_t])
			cur = li
			best = INF
			pts = lines[li].pts
		var i := e & 0xffff
		var a := pts[i]
		var b := pts[i + 1]
		var dx := b.x - a.x
		var dz := b.y - a.y
		var u := clampf(((x - a.x) * dx + (z - a.y) * dz) / (dx * dx + dz * dz), 0.0, 1.0)
		var ex := a.x + dx * u - x
		var ez := a.y + dz * u - z
		var d2 := ex * ex + ez * ez
		if d2 < best:
			best = d2
			best_t = (i + u) * PathLine.STEP
	if cur >= 0 and best < reach * reach:
		out.append([cur, sqrt(best), best_t])
	return out


## 사각형 근처(구간의 가까운 칸 기준)를 지나는 길 -> 그 구간 번호들 {길 번호: PackedInt32Array(오름차순)}.
func segments_in(rect: Rect2) -> Dictionary:
	var out: Dictionary = {}
	for li in lines.size():
		var pts := lines[li].pts
		var list := PackedInt32Array()
		var i := 0
		var n := pts.size() - 1
		while i < n:
			var p := pts[i]
			# 사각형에서 멀면 그 거리만큼 건너뛴다(구간 하나가 4m 남짓)
			var dx := maxf(maxf(rect.position.x - p.x, p.x - rect.end.x), 0.0)
			var dz := maxf(maxf(rect.position.y - p.y, p.y - rect.end.y), 0.0)
			var d := maxf(dx, dz)
			if d > PathLine.STEP * 2.0:
				i += maxi(1, int(d / (PathLine.STEP * 1.05)) - 1)
				continue
			if rect.grow(0.01).intersects(Rect2(p, Vector2.ZERO).expand(pts[i + 1]).grow(0.01)):
				list.append(i)
			i += 1
		if not list.is_empty():
			out[li] = list
	return out
