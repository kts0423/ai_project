@tool
## 가져오기 후처리(편집기 전용, 게임에 포함 안 됨): 한 뼈대에 붙은 여러 피부 메시(몸·눈꺼풀·혀 등)를
## 하나로 합친다. 재질·피부(뼈 묶음)가 같을 때만 합친다. 좀비 한 마리의 그리기 호출을 메시 수만큼에서 1번으로.
## 합친 뒤 거리별 단순화(LOD)를 다시 만든다.
extends EditorScenePostImport


func _post_import(scene: Node) -> Object:
	for sk in scene.find_children("*", "Skeleton3D", true, false):
		merge_under(sk)
	return scene


static func merge_under(sk: Node) -> void:
	var parts: Array[MeshInstance3D] = []
	for c in sk.get_children():
		if c is MeshInstance3D and (c as MeshInstance3D).mesh != null and (c as MeshInstance3D).skin != null:
			parts.append(c)
	if parts.size() < 2:
		return
	var first := parts[0]
	var mat := first.mesh.surface_get_material(0)
	for p in parts:
		if p.mesh.get_surface_count() != 1 or p.mesh.surface_get_material(0) != mat or not _same_skin(p.skin, first.skin) \
				or p.mesh.surface_get_format(0) != first.mesh.surface_get_format(0) or not p.transform.is_equal_approx(first.transform):
			push_warning("피부 메시를 합치지 않음(재질·피부·형식이 다름): %s" % p.name)
			return
	var keys := [Mesh.ARRAY_VERTEX, Mesh.ARRAY_NORMAL, Mesh.ARRAY_TANGENT, Mesh.ARRAY_TEX_UV, Mesh.ARRAY_TEX_UV2, Mesh.ARRAY_COLOR, Mesh.ARRAY_BONES, Mesh.ARRAY_WEIGHTS]
	var merged := []
	merged.resize(Mesh.ARRAY_MAX)
	var idx := PackedInt32Array()
	for p in parts:
		var a := p.mesh.surface_get_arrays(0)
		var base := (merged[Mesh.ARRAY_VERTEX] as PackedVector3Array).size() if merged[Mesh.ARRAY_VERTEX] != null else 0
		for k in keys:
			if a[k] == null:
				continue
			if merged[k] == null:
				merged[k] = a[k]
			else:
				merged[k].append_array(a[k])
		for i in a[Mesh.ARRAY_INDEX]:
			idx.append(base + i)
	merged[Mesh.ARRAY_INDEX] = idx
	var flags: int = first.mesh.surface_get_format(0) & Mesh.ARRAY_FLAG_USE_8_BONE_WEIGHTS
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, merged, [], {}, mat, "body", flags)
	im.generate_lods(25.0, 60.0, [])
	var mesh := im.get_mesh()
	mesh.resource_name = "body"
	first.mesh = mesh
	first.name = "Body"
	for i in range(1, parts.size()):
		parts[i].get_parent().remove_child(parts[i])
		parts[i].free()


static func _same_skin(a: Skin, b: Skin) -> bool:
	if a.get_bind_count() != b.get_bind_count():
		return false
	for i in a.get_bind_count():
		if a.get_bind_name(i) != b.get_bind_name(i) or a.get_bind_bone(i) != b.get_bind_bone(i) or not a.get_bind_pose(i).is_equal_approx(b.get_bind_pose(i)):
			return false
	return true
