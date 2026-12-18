@tool
## 가져오기 후처리(편집기 전용, 게임에 포함 안 됨): 텍스처 없는 팩(Kenney Nature·Furniture)의 면들을
## data/models.json "recolor" 색(재질 이름별)으로 정점 색을 굽고 면 하나로 합친다.
## 게임 실행 중에 메시를 읽어 고치면 GPU 읽기 대기가 생겨(Vulkan) 로딩이 수 초 늘어서 가져올 때 미리 한다.
## recolor 색을 바꾸면 해당 glb를 다시 가져와야 한다(시험 test_models가 색이 맞는지 확인).
extends EditorScenePostImport


func _post_import(scene: Node) -> Object:
	var pack := get_source_file().trim_prefix("res://assets/models/").get_slice("/", 0)
	var f := FileAccess.open("res://data/models.json", FileAccess.READ)
	var cfg: Variant = JSON.parse_string(f.get_as_text()) if f != null else null
	var recolor: Dictionary = cfg.get("recolor", {}).get(pack, {}) if cfg is Dictionary else {}
	if recolor.is_empty():
		push_warning("recolor 색 없음: %s" % pack)
		return scene
	for n in scene.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh != null:
			mi.mesh = merge_recolored(mi.mesh, recolor)
	return scene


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
