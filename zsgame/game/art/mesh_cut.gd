## 메시를 수평면으로 자른다: 나무를 그루터기와 쓰러질 윗부분으로 나눈다. 자른 자리는 나이테 색 면으로 막는다.
class_name MeshCut
extends RefCounted

const CAP_COLOR := Color("c9a36a")
const EPS := 0.0005


## parts([{mesh, xform, material?}])를 높이 y(조각을 놓은 뒤의 좌표)에서 잘라 {"top", "bottom"} 메시로 합친다.
## leaf 조각(잎 카드)은 자르지 않고 통째로 위쪽에 넣는다(자른 면이 잎까지 넓어지지 않게).
## 위쪽 메시는 자른 높이가 y=0이 되도록 내려 둔다(쓰러지는 나무의 회전 중심).
static func split(parts: Array, y: float) -> Dictionary:
	var top := ArrayMesh.new()
	var bottom := ArrayMesh.new()
	var rim := PackedVector2Array()
	for part: Dictionary in parts:
		var mesh: Mesh = part["mesh"]
		for s in mesh.get_surface_count():
			var mat: Material = part.get("material")
			if mat == null:
				mat = mesh.surface_get_material(s)
			_split_surface(mesh.surface_get_arrays(s), part["xform"], y, mat, top, bottom, rim, part.get("leaf", false))
	_add_cap(rim, top, 0.0, false)
	_add_cap(rim, bottom, y, true)
	return {"top": top, "bottom": bottom}


static func _split_surface(arrays: Array, xf: Transform3D, y: float, mat: Material, top: ArrayMesh, bottom: ArrayMesh, rim: PackedVector2Array, whole: bool) -> void:
	var verts: PackedVector3Array = xf * (arrays[Mesh.ARRAY_VERTEX] as PackedVector3Array)
	var normals := PackedVector3Array()
	if arrays[Mesh.ARRAY_NORMAL] != null:
		normals = arrays[Mesh.ARRAY_NORMAL]
	var nb := xf.basis.inverse().transposed()
	var uvs := PackedVector2Array()
	if arrays[Mesh.ARRAY_TEX_UV] != null:
		uvs = arrays[Mesh.ARRAY_TEX_UV]
	var colors := PackedColorArray()
	if arrays[Mesh.ARRAY_COLOR] != null:
		colors = arrays[Mesh.ARRAY_COLOR]
	var idx := PackedInt32Array()
	if arrays[Mesh.ARRAY_INDEX] != null:
		idx = arrays[Mesh.ARRAY_INDEX]
	if idx.is_empty():
		idx = PackedInt32Array(range(verts.size()))
	var hi := SurfaceTool.new()
	var lo := SurfaceTool.new()
	hi.begin(Mesh.PRIMITIVE_TRIANGLES)
	lo.begin(Mesh.PRIMITIVE_TRIANGLES)
	var hi_n := 0
	var lo_n := 0
	for t in range(0, idx.size() - 2, 3):
		var tri: Array = []  # [위치, 법선, uv, 색]
		for k in 3:
			var i := idx[t + k]
			tri.append([verts[i],
				(nb * normals[i]).normalized() if not normals.is_empty() else Vector3.UP,
				uvs[i] if not uvs.is_empty() else Vector2.ZERO,
				colors[i] if not colors.is_empty() else Color.WHITE])
		var above := 0
		for v: Array in tri:
			above += 1 if whole or (v[0] as Vector3).y >= y else 0
		if above == 3:
			hi_n += _emit(hi, tri, -y, not uvs.is_empty(), not colors.is_empty())
		elif above == 0:
			lo_n += _emit(lo, tri, 0.0, not uvs.is_empty(), not colors.is_empty())
		else:
			var up: Array = []
			var down: Array = []
			for k in 3:
				var a: Array = tri[k]
				var b: Array = tri[(k + 1) % 3]
				var a_up := (a[0] as Vector3).y >= y
				(up if a_up else down).append(a)
				if a_up != ((b[0] as Vector3).y >= y):
					var w := (y - (a[0] as Vector3).y) / ((b[0] as Vector3).y - (a[0] as Vector3).y)
					var m: Array = [(a[0] as Vector3).lerp(b[0], w), (a[1] as Vector3).lerp(b[1], w).normalized(),
						(a[2] as Vector2).lerp(b[2], w), (a[3] as Color).lerp(b[3], w)]
					up.append(m)
					down.append(m)
					rim.append(Vector2(m[0].x, m[0].z))
			hi_n += _emit(hi, up, -y, not uvs.is_empty(), not colors.is_empty())
			lo_n += _emit(lo, down, 0.0, not uvs.is_empty(), not colors.is_empty())
	for e: Array in [[hi, hi_n, top], [lo, lo_n, bottom]]:
		if int(e[1]) > 0:
			var am: ArrayMesh = e[2]
			if not uvs.is_empty():  # 껍질 결(법선 그림)에 필요
				(e[0] as SurfaceTool).generate_tangents()
			(e[0] as SurfaceTool).commit(am)
			am.surface_set_material(am.get_surface_count() - 1, mat)


## 볼록 다각형(3~4각)을 부채꼴 삼각형으로 넣는다. 넣은 삼각형 수.
static func _emit(st: SurfaceTool, poly: Array, dy: float, with_uv: bool, with_color: bool) -> int:
	for i in range(1, poly.size() - 1):
		for v: Array in [poly[0], poly[i], poly[i + 1]]:
			st.set_normal(v[1])
			if with_uv:
				st.set_uv(v[2])
			if with_color:
				st.set_color(v[3])
			st.add_vertex((v[0] as Vector3) + Vector3(0, dy, 0))
	return poly.size() - 2


## 자른 자리를 막는 면(자른 점들의 볼록 껍질). up = 윗면(그루터기), 아니면 아랫면(쓰러진 나무 밑동).
static func _add_cap(rim: PackedVector2Array, mesh: ArrayMesh, y: float, up: bool) -> void:
	if rim.size() < 3 or mesh.get_surface_count() == 0:
		return
	var hull := Geometry2D.convex_hull(rim)
	if hull.size() < 4:  # 첫 점을 끝에 한 번 더 돌려준다
		return
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.UP if up else Vector3.DOWN)
	for i in range(1, hull.size() - 2):
		var tri: Array = [hull[0], hull[i], hull[i + 1]]
		# Geometry2D는 (x, z)를 반시계로 준다 → 위에서 보면 시계 방향(앞면)
		if not up:
			tri.reverse()
		for p: Vector2 in tri:
			st.add_vertex(Vector3(p.x, y, p.y))
	st.commit(mesh)
	mesh.surface_set_material(mesh.get_surface_count() - 1, cap_material())


static var _cap_mat: StandardMaterial3D


static func cap_material() -> StandardMaterial3D:
	if _cap_mat == null:
		_cap_mat = StandardMaterial3D.new()
		_cap_mat.albedo_color = CAP_COLOR
		_cap_mat.roughness = 0.9
	return _cap_mat
