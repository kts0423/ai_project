## 스캔 소품 모델을 만든다(개발용): Poly Haven(CC0) 모델의 조각을 합치고, 삼각형을 줄이고, 거리별 단계를 넣는다.
## 실행: godot --headless --path . -s res://tools/art/build_props.gd -- <원본 폴더> [id …]
## 결과: assets/models/props/<id>.res. 좌표: 원점 = 바닥 가운데, +Z = 앞, 원래 크기(m).
extends "res://tools/art/scan_tool.gd"

const OUT := "res://assets/models/props/"
const SMOOTH := 60.0
## id: [원본, 삼각형 한도, 쓰는 조각 이름(빈 목록 = 모두), 돌리기(도)]
const JOBS := {
	"tool_chest": ["metal_tool_chest", 3000, [], 0.0], "mil_crate": ["wooden_military_crate", 2600, [], 0.0],
	"army_crate": ["old_military_crate", 1800, ["_a", "_lid_a", "_loop_a", "_latch_a"], 0.0],
	"med_box": ["medical_box", 1000, [], 0.0], "cabinet": ["painted_wooden_cabinet", 2300, [], 0.0],
	"cupboard": ["painted_wooden_cabinet_02", 1000, [], 0.0], "rack": ["worn_metal_rack", 1600, [], 0.0],
	"carton": ["cardboard_box_01", 500, [], 0.0], "utility_box": ["utility_box_01", 1800, [], 0.0],
	"wood_chest": ["wooden_crate_02", 1500, [], 90.0], "desk": ["metal_office_desk", 2200, [], 0.0],
	"hydrant": ["fire_hydrant", 2600, ["_aged", "_cap_01_aged", "_cap_02_aged", "_cap_03_aged"], 0.0],
	"trash_bag": ["trashbag", 1100, [], 0.0], "barrier_striped": ["concrete_road_barrier", 1400, [], 0.0],
	"barrier_plain": ["concrete_road_barrier_02", 1400, [], 0.0], "tyre": ["old_tyre", 900, [], 0.0],
	"drum": ["barrel_03", 900, [], 0.0], "drum_red": ["Barrel_01", 900, [], 0.0], "fire_pit": ["stone_fire_pit", 2000, [], 0.0],
	"vice": ["bench_vice_01", 1100, [], 0.0], "table": ["wooden_table_02", 200, [], 0.0],
	"covered_car": ["covered_car", 5000, [], 0.0], "generator": ["portable_generator", 5000, [], 0.0],
	"cask": ["wooden_barrels_01", 1400, ["_barrel01"], 0.0],
}


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	src = args[0]
	tex_dir = "res://assets/textures/props/"
	DirAccess.make_dir_recursive_absolute(OUT)
	for id: String in JOBS:
		if args.size() > 1 and not args.has(id):
			continue
		var job: Array = JOBS[id]
		var mesh := _build(id, job[0], job[1], job[2], job[3])
		ResourceSaver.save(mesh, OUT + id + ".res", ResourceSaver.FLAG_COMPRESS)
		print("%s: 삼각형 %d, 크기 %s" % [id, mesh.surface_get_array_index_len(0) / 3, mesh.get_aabb().size.snappedf(0.01)])
	quit()


func _build(id: String, asset: String, limit: int, only: Array, yaw: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var nodes := _nodes(asset)
	var turn := Basis(Vector3.UP, deg_to_rad(yaw))
	var shut := _closing_angle(nodes, asset + "_lid") if id == "tool_chest" else 0.0
	for n: String in nodes:
		if not (only.is_empty() or only.has(n.trim_prefix(asset))):
			continue
		var a: Array = nodes[n][0]
		var xf: Transform3D = Transform3D(turn, Vector3.ZERO) * (nodes[n][1] as Transform3D)
		if n.trim_prefix(asset) in ["_door_01", "_door_02", "_door"]:
			xf.basis = turn  # 살짝 열린 문짝은 닫는다
		elif shut != 0.0 and n.trim_prefix(asset) in ["_lid", "_hinge_lid"]:
			var hinge: Vector3 = (nodes[asset + "_lid"][1] as Transform3D).origin
			xf = Transform3D(Basis(Vector3.RIGHT, shut), hinge) * Transform3D(Basis(), -hinge) * xf
		var nb := xf.basis.inverse().transposed()
		for i in (a[Mesh.ARRAY_INDEX] as PackedInt32Array):
			st.set_normal((nb * (a[Mesh.ARRAY_NORMAL] as PackedVector3Array)[i]).normalized())
			st.set_uv((a[Mesh.ARRAY_TEX_UV] as PackedVector2Array)[i])
			st.add_vertex(xf * (a[Mesh.ARRAY_VERTEX] as PackedVector3Array)[i])
	st.index()
	st.generate_tangents()
	var arrays := _reduced(st.commit_to_arrays(), limit)
	var verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var box := AABB(verts[0], Vector3.ZERO)
	for v in verts:
		box = box.expand(v)
	var c := Vector3(box.get_center().x, box.position.y, box.get_center().z)
	for i in verts.size():
		verts[i] -= c
	arrays[Mesh.ARRAY_VERTEX] = verts
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, _mat(id))
	im.generate_lods(SMOOTH, SMOOTH, [])
	return im.get_mesh()


## 열린 뚜껑을 닫는 각도: 경첩을 축으로 앞으로 돌려 가장 납작해지는 곳.
func _closing_angle(nodes: Dictionary, lid: String) -> float:
	var v: PackedVector3Array = nodes[lid][0][Mesh.ARRAY_VERTEX]
	var best := 0.0
	var low := INF
	for deg in range(-170, 171, 2):
		var t := Transform3D(Basis(Vector3.RIGHT, deg_to_rad(deg)), Vector3.ZERO)
		var a := INF
		var b := -INF
		var front := 0.0
		var up := 0.0
		for p in v:
			var q := t * p
			a = minf(a, q.y)
			b = maxf(b, q.y)
			front += q.z
			up += q.y
		if b - a < low and front > 0.0 and up > 0.0:  # 뒤로 젖혀지거나 뒤집힌 자세는 뺀다
			low = b - a
			best = deg_to_rad(deg)
	return best


## 삼각형을 limit개 아래로 줄이고 안 쓰는 점을 뺀다.
func _reduced(arrays: Array, limit: int) -> Array:
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arrays)
	im.generate_lods(SMOOTH, SMOOTH, [])
	var ix: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	for l in im.get_surface_lod_count(0):
		if ix.size() / 3 <= limit:
			break
		ix = im.get_surface_lod_indices(0, l)
	var a := im.get_surface_arrays(0)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in ix:
		st.set_normal((a[Mesh.ARRAY_NORMAL] as PackedVector3Array)[i])
		st.set_uv((a[Mesh.ARRAY_TEX_UV] as PackedVector2Array)[i])
		st.add_vertex((a[Mesh.ARRAY_VERTEX] as PackedVector3Array)[i])
	st.index()
	st.generate_tangents()
	return st.commit_to_arrays()
