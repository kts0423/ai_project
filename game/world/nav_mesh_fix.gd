## 구운 길찾기 메시에서 겹친 다각형을 걷어낸다.
## Recast가 드물게(청크 625개 중 5개) 같은 자리에 겹친 삼각형을 내놓는데, 그러면 한 가장자리를 다각형 3개가
## 나눠 갖게 되어 길찾기 서버가 "edge error" 경고를 내고 셋째 연결을 버린다.
## 서버와 같은 방식(맵 격자 cell_size × merge_rasterizer_cell_scale로 꼭짓점 양자화)으로 가장자리를 세어,
## 3개 이상이 나눠 가진 가장자리에 가장 많이 걸린 다각형부터 하나씩 뺀다(다른 다각형이 덮고 있는 겹친 조각).
class_name NavMeshFix
extends RefCounted

## 한 메시에서 뺄 수 있는 최대 다각형 수(이보다 많으면 메시가 크게 잘못된 것이라 손대지 않는다).
const MAX_REMOVE := 16


## 길찾기 서버가 가장자리를 비교할 때 쓰는 격자 크기. map이 없으면 프로젝트 설정으로 같은 값을 계산한다.
static func merge_cell(map: RID = RID()) -> Vector3:
	var cs: float
	var ch: float
	var scale: float
	if map.is_valid():
		cs = NavigationServer3D.map_get_cell_size(map)
		ch = NavigationServer3D.map_get_cell_height(map)
		scale = NavigationServer3D.map_get_merge_rasterizer_cell_scale(map)
	else:
		cs = float(ProjectSettings.get_setting("navigation/3d/default_cell_size", 0.25))
		ch = float(ProjectSettings.get_setting("navigation/3d/default_cell_height", 0.25))
		# 서버는 이 값을 0.1 이하로 묶는다(NavMap3D::set_merge_rasterizer_cell_scale)
		scale = minf(float(ProjectSettings.get_setting("navigation/3d/merge_rasterizer_cell_scale", 1.0)), 0.1)
	return Vector3(cs * scale, ch * scale, cs * scale)


## origin = 지역의 위치(서버는 지역 변환을 적용한 뒤 양자화한다). 3개 이상 나눠 가진 가장자리 수(서버 경고 수와 같음).
static func count_errors(nm: NavigationMesh, origin: Vector3, cell: Vector3) -> int:
	var edges := _edge_map(nm, origin, cell)
	var n := 0
	for k: int in edges:
		var a: Array = edges[k]
		if a.size() > 2:
			n += a.size() - 2
	return n


## 3개 이상이 나눠 가진 가장자리가 있는지(빠른 확인: 정렬한 정수 배열만 쓴다. 대부분의 청크는 여기서 끝난다).
static func has_errors(nm: NavigationMesh, origin: Vector3, cell: Vector3) -> bool:
	var verts := nm.get_vertices()
	var nv := verts.size()
	var pk := PackedInt64Array()
	pk.resize(nv)
	for i in nv:
		var v := verts[i] + origin
		# 칸 번호를 21비트씩 묶는다(±100만 칸 = 격자 0.025m에서 ±26km)
		pk[i] = ((floori(v.x / cell.x) + 1048576) << 42) | ((floori(v.y / cell.y) + 1048576) << 21) | (floori(v.z / cell.z) + 1048576)
	var sorted_pk := pk.duplicate()
	sorted_pk.sort()
	var pid := PackedInt64Array()
	pid.resize(nv)
	for i in nv:
		pid[i] = sorted_pk.bsearch(pk[i])  # 같은 칸 = 같은 번호(가장 앞자리)
	var keys := PackedInt64Array()
	for p in nm.get_polygon_count():
		var poly := nm.get_polygon(p)
		if poly.size() < 3:
			continue
		for j in poly.size():
			var a := pid[poly[j]]
			var b := pid[poly[(j + 1) % poly.size()]]
			keys.append(mini(a, b) * nv + maxi(a, b))
	keys.sort()
	for i in keys.size() - 2:
		if keys[i] == keys[i + 2]:
			return true
	return false


## 겹친 다각형을 빼고 뺀 수를 돌려준다(0이면 메시는 그대로).
## 3개 이상이 나눠 가진 가장자리에서 같은 방향으로 지나는 다각형들은 가장자리의 같은 쪽에 있어 서로 겹친다.
## 그런 겹침에 가장 많이 걸린 다각형을, 같으면 넓이가 가장 작은 것(얇은 조각)을 하나씩 뺀다.
static func remove_overlaps(nm: NavigationMesh, origin: Vector3, cell: Vector3) -> int:
	if not has_errors(nm, origin, cell):
		return 0
	var removed: Array = []
	var edges := _edge_map(nm, origin, cell)
	var verts := nm.get_vertices()
	while removed.size() < MAX_REMOVE:
		var score := {}  # 다각형 → 겹침에 걸린 가장자리 수
		for k: int in edges:
			var a: Array = edges[k]
			if a.size() <= 2:
				continue
			var fwd: Array = []
			var back: Array = []
			for e: Vector2i in a:
				if e.y == 1:
					fwd.append(e.x)
				else:
					back.append(e.x)
			for grp: Array in [fwd, back]:
				if grp.size() >= 2:
					for p: int in grp:
						score[p] = int(score.get(p, 0)) + 1
		if score.is_empty():
			break
		var worst := -1
		var worst_area := 0.0
		for p: int in score:
			var area := polygon_area(verts, nm.get_polygon(p))
			if worst < 0 or int(score[p]) > int(score[worst]) or (int(score[p]) == int(score[worst]) and area < worst_area):
				worst = p
				worst_area = area
		removed.append(worst)
		for k: int in edges:
			var a: Array = edges[k]
			for i in range(a.size() - 1, -1, -1):
				if (a[i] as Vector2i).x == worst:
					a.remove_at(i)
	if removed.is_empty() or removed.size() >= MAX_REMOVE:
		return 0
	var polys: Array = []
	for i in nm.get_polygon_count():
		if not removed.has(i):
			polys.append(nm.get_polygon(i))
	nm.clear_polygons()
	for p: PackedInt32Array in polys:
		nm.add_polygon(p)
	return removed.size()


## 다각형 넓이(위에서 본 XZ 넓이).
static func polygon_area(verts: PackedVector3Array, poly: PackedInt32Array) -> float:
	var a := 0.0
	for j in poly.size():
		var p := verts[poly[j]]
		var q := verts[poly[(j + 1) % poly.size()]]
		a += p.x * q.z - q.x * p.z
	return absf(a) * 0.5


## 가장자리(양자화한 두 꼭짓점, 방향 무시) → [Vector2i(다각형 번호, 방향 1/0)...].
static func _edge_map(nm: NavigationMesh, origin: Vector3, cell: Vector3) -> Dictionary:
	var verts := nm.get_vertices()
	var ids := {}
	var pid := PackedInt32Array()
	pid.resize(verts.size())
	for i in verts.size():
		var v := verts[i] + origin
		# 서버 PointKey와 같은 칸(floor)
		var key := Vector3i(floori(v.x / cell.x), floori(v.y / cell.y), floori(v.z / cell.z))
		if not ids.has(key):
			ids[key] = ids.size()
		pid[i] = ids[key]
	var n := ids.size()
	var edges := {}
	for p in nm.get_polygon_count():
		var poly := nm.get_polygon(p)
		if poly.size() < 3:
			continue
		for j in poly.size():
			var a := pid[poly[j]]
			var b := pid[poly[(j + 1) % poly.size()]]
			var k := mini(a, b) * n + maxi(a, b)
			var e := Vector2i(p, 1 if a < b else 0)
			if edges.has(k):
				(edges[k] as Array).append(e)
			else:
				edges[k] = [e]
	return edges
