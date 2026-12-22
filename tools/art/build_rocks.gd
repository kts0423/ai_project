## 스캔한 바위(Poly Haven, CC0)를 게임용으로 줄인다(개발용): 삼각형을 줄이고 바닥 가운데를 원점에, 높이를 1m로 맞춰 .res로 저장한다.
## 실행: godot --headless --path . -s res://tools/art/build_rocks.gd -- <원본 폴더>
extends SceneTree

const OUT := "res://assets/models/nature/"
## [원본 이름, 저장 이름, 최대 삼각형 수, 눕히는 회전(도), 땅에 묻는 깊이(높이 비율)]
const ROCKS := [
	["boulder_01", "rock_a", 900, Vector3.ZERO, 0.12],
	["namaqualand_boulder_03", "rock_b", 900, Vector3.ZERO, 0.08],
	["rock_07", "rock_c", 800, Vector3(20, 0, 90), 0.12],
]


func _init() -> void:
	var src := OS.get_cmdline_user_args()[0]
	DirAccess.make_dir_recursive_absolute(OUT)
	for r: Array in ROCKS:
		var doc := GLTFDocument.new()
		var state := GLTFState.new()
		var err := doc.append_from_file("%s/%s/%s_1k.gltf" % [src, r[0], r[0]], state)
		assert(err == OK, "읽기 실패: %s" % r[0])
		var im: ImporterMesh = state.get_meshes()[0].mesh
		var clean := ImporterMesh.new()
		clean.add_surface(Mesh.PRIMITIVE_TRIANGLES, im.get_surface_arrays(0))
		clean.generate_lods(60.0, 60.0, [])
		var a := clean.get_surface_arrays(0)
		var index: PackedInt32Array = a[Mesh.ARRAY_INDEX]
		for l in clean.get_surface_lod_count(0):
			index = clean.get_surface_lod_indices(0, l)
			if index.size() / 3 <= int(r[2]):
				break
		var pv: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var pn: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		var pu: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
		var turn := Basis.from_euler((r[3] as Vector3) * PI / 180.0)
		var box := AABB(turn * pv[index[0]], Vector3.ZERO)
		for i in index:
			box = box.expand(turn * pv[i])
		var s := 1.0 / (box.size.y * (1.0 - float(r[4])))
		var base := Vector3(box.get_center().x, box.position.y + box.size.y * float(r[4]), box.get_center().z)
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		for i in index:
			st.set_normal(turn * pn[i])
			st.set_uv(pu[i])
			st.add_vertex((turn * pv[i] - base) * s)
		st.index()
		st.generate_tangents()
		var mesh := st.commit()
		ResourceSaver.save(mesh, OUT + str(r[1]) + ".res", ResourceSaver.FLAG_COMPRESS)
		print("%s 삼각형 %d 크기 %s" % [r[1], index.size() / 3, mesh.get_aabb().size])
	quit()
