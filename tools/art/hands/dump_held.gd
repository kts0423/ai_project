## 손에 드는 물건의 모양을 solve_grips.py가 읽을 파일로 내보낸다(개발용).
## 실행: godot --headless --path . res://tools/art/hands/dump_held.tscn -- --out=/폴더
extends Node


func _ready() -> void:
	var out := "user://held"
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
	DirAccess.make_dir_recursive_absolute(out)
	var ids: Array = ModelLibrary.cfg["held"].keys() if not ModelLibrary.cfg.is_empty() else []
	if ids.is_empty():
		ModelLibrary.held_hands("")
		ids = ModelLibrary.cfg["held"].keys()
	for id: String in ids:
		if id.begins_with("_"):
			continue
		var parts := ModelLibrary.held_parts(id)
		var pos := PackedVector3Array()
		var ix := PackedInt32Array()
		for part: Dictionary in parts:
			var mesh: Mesh = part["mesh"]
			for s in mesh.get_surface_count():
				var a := mesh.surface_get_arrays(s)
				var base := pos.size()
				for v: Vector3 in a[Mesh.ARRAY_VERTEX]:
					pos.append((part["xform"] as Transform3D) * v)
				if a[Mesh.ARRAY_INDEX] != null:
					for i: int in a[Mesh.ARRAY_INDEX]:
						ix.append(base + i)
				else:
					ix.append_array(PackedInt32Array(range(base, pos.size())))
		var f := FileAccess.open("%s/%s.bin" % [out, id], FileAccess.WRITE)
		f.store_32(pos.size())
		f.store_32(ix.size())
		f.store_buffer(pos.to_byte_array())
		f.store_buffer(ix.to_byte_array())
	print("내보냄 %d" % ids.size())
	get_tree().quit()
