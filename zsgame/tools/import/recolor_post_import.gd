@tool
## 가져오기 후처리(편집기 전용, 게임에 포함 안 됨): 텍스처 없는 팩(Kenney Nature·Furniture)의 면들을
## data/models.json "recolor" 색(재질 이름별)으로 정점 색을 굽고 면 하나로 합친다.
## 게임 실행 중에 메시를 읽어 고치면 GPU 읽기 대기가 생겨(Vulkan) 로딩이 수 초 늘어서 가져올 때 미리 한다.
## recolor 색을 바꾸면 해당 glb를 다시 가져와야 한다(시험 test_models가 색이 맞는지 확인).
## "simplify"[팩]에 파일 이름별 최대 삼각형 수가 있으면 자동 LOD로 줄인 모양을 쓴다(Quaternius 나무·덤불).
extends EditorScenePostImport


func _post_import(scene: Node) -> Object:
	var pack := get_source_file().trim_prefix("res://assets/models/").get_slice("/", 0)
	var f := FileAccess.open("res://data/models.json", FileAccess.READ)
	var cfg: Variant = JSON.parse_string(f.get_as_text()) if f != null else null
	var recolor: Dictionary = cfg.get("recolor", {}).get(pack, {}) if cfg is Dictionary else {}
	if recolor.is_empty():
		push_warning("recolor 색 없음: %s" % pack)
		return scene
	var max_tris := simplify_target(cfg.get("simplify", {}).get(pack, {}) if cfg is Dictionary else {}, get_source_file().get_file())
	for n in scene.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh != null:
			mi.mesh = merge_recolored(mi.mesh, recolor)
			if max_tris > 0:
				mi.mesh = simplified(mi.mesh, max_tris)
	return scene


## data/models.json "simplify"[팩]: 파일 이름 앞부분 → 최대 삼각형 수(가장 긴 일치). 0이면 줄이지 않음.
static func simplify_target(table: Dictionary, file_name: String) -> int:
	var best := ""
	for prefix: String in table:
		if not prefix.begins_with("_") and file_name.begins_with(prefix) and prefix.length() > best.length():
			best = prefix
	return int(table.get(best, 0)) if best != "" else 0


## 삼각형이 max_tris보다 많으면 자동 LOD 중 max_tris 이하인 가장 자세한 단계를 기본 모양으로 쓴다(숲에 수백 그루가 그려져서).
## 줄인 모양은 면마다 법선을 다시 계산해 원래처럼 각진(로우폴리) 음영으로 만든다.
static func simplified(mesh: ArrayMesh, max_tris: int) -> ArrayMesh:
	if mesh.get_surface_count() != 1:
		return mesh
	var src := mesh.surface_get_arrays(0)
	if (src[Mesh.ARRAY_INDEX] as PackedInt32Array).size() / 3 <= max_tris:
		return mesh
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, src)
	im.generate_lods(180.0, 180.0, [])  # 같은 위치 정점을 모두 이어야 각진 모델도 줄일 수 있다
	var a := im.get_surface_arrays(0)
	var ix := PackedInt32Array()
	for l in im.get_surface_lod_count(0):
		var cand := im.get_surface_lod_indices(0, l)
		if cand.size() / 3 <= max_tris and cand.size() >= 3:
			ix = cand
			break
	if ix.is_empty():
		return mesh
	var pv: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var pc: PackedColorArray = a[Mesh.ARRAY_COLOR]
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var cols := PackedColorArray()
	for t in range(0, ix.size(), 3):
		var p0 := pv[ix[t]]
		var p1 := pv[ix[t + 1]]
		var p2 := pv[ix[t + 2]]
		var n := (p2 - p0).cross(p1 - p0)
		if n.length_squared() < 1e-12:
			continue  # 넓이 0인 면은 버림
		n = n.normalized()
		for k in 3:
			verts.append(pv[ix[t + k]])
			norms.append(n)
			cols.append(pc[ix[t + k]] if pc.size() == pv.size() else Color.WHITE)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_COLOR] = cols
	var out := ArrayMesh.new()
	out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	out.resource_name = mesh.resource_name
	return out


static func merge_recolored(mesh: Mesh, recolor: Dictionary) -> ArrayMesh:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var cols := PackedColorArray()
	var idxs := PackedInt32Array()
	for i in mesh.get_surface_count():
		if mesh.surface_get_primitive_type(i) != Mesh.PRIMITIVE_TRIANGLES:
			continue
		var src := mesh.surface_get_material(i)
		var mat_name := src.resource_name if src != null else ""
		var c := Color.html(str(recolor.get(mat_name, recolor.get("default", "#808080"))))
		var a := mesh.surface_get_arrays(i)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var n: PackedVector3Array = a[Mesh.ARRAY_NORMAL] if a[Mesh.ARRAY_NORMAL] != null else PackedVector3Array()
		var base := verts.size()
		verts.append_array(v)
		if n.size() == v.size():
			norms.append_array(n)
		else:
			norms.resize(verts.size())
		for k in v.size():
			cols.append(c)
		var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX] if a[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
		if ix.is_empty():
			for k in v.size():
				idxs.append(base + k)
		else:
			for k in ix:
				idxs.append(base + k)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_COLOR] = cols
	arrays[Mesh.ARRAY_INDEX] = idxs
	var out := ArrayMesh.new()
	out.resource_name = mesh.resource_name
	if not verts.is_empty():
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return out
