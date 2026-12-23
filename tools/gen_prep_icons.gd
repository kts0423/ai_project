## 미리 만든 모델의 아이콘(개발용, 게임에 포함 안 됨): assets/prep/icons/items(64×64)·pieces(96×96).
## 실행(그래픽 필요): godot --path . res://tools/gen_prep_icons.tscn [-- --only=id,id]
extends "res://tools/gen_item_icons.gd"

const PREP := "res://assets/prep/icons/"
const DROP := "res://assets/models/drop/"
const HELD := "res://assets/prep/held/"
const OUTER := "res://assets/models/outer/"
## id: [모델 [[파일, 자리, 도는 각도(Y)], …], 보는 방향, 표시 칸(간판 marks 번호, 그림 pictures 번호)]
const ITEMS := {
	"signal_smoke": [[[HELD + "signal_smoke", [0, 0, 0], 0]], [30, 60, 38]],
	"keycard_guard": [[[HELD + "keycard_guard", [0, 0, 0], 0]], [72, 0, 24]],
	"keycard_admin": [[[HELD + "keycard_admin", [0, 0, 0], 0]], [72, 0, 24]],
	"keycard_control": [[[HELD + "keycard_control", [0, 0, 0], 0]], [72, 0, 24]],
	"pack_small": [[[DROP + "pack_small", [0, 0, 0], 0]], [14, -28, 0]],
	"pack_hiker": [[[DROP + "pack_hiker", [0, 0, 0], 0]], [14, -28, 0]],
	"pack_army": [[[DROP + "pack_army", [0, 0, 0], 0]], [14, -28, 0]],
}
const PIECES := {
	"outer_wall_wood": [[[OUTER + "wall_wood", [0, 0, 0], 0]], [16, -34, 0]],
	"outer_wall_stone": [[[OUTER + "wall_stone", [0, 0, 0], 0]], [16, -34, 0]],
	"outer_gate_wood": [[[OUTER + "gate_wood_frame", [0, 0, 0], 0], [OUTER + "gate_wood_left", [-2.38, 0, 0], 38], [OUTER + "gate_wood_right", [2.38, 0, 0], -38]], [14, -26, 0]],
	"outer_gate_stone": [[[OUTER + "gate_stone_frame", [0, 0, 0], 0], [OUTER + "gate_stone_left", [-2.18, 0, 0], 38], [OUTER + "gate_stone_right", [2.18, 0, 0], -38]], [14, -26, 0]],
	"wire_top": [[[OUTER + "wire_top_short", [0, 0, 0], 0]], [16, -66, 0]],
	"sign_post": [[[OUTER + "sign_post", [0, 0, 0], 0]], [8, -24, 0], 0],
	"sign_wall": [[[OUTER + "sign_wall", [0, 0, 0], 0]], [8, -24, 0], 2],
	"sign_hanging": [[[OUTER + "sign_hanging", [0, 0, 0], 0]], [8, -64, 0], 3],
	"sign_large": [[[OUTER + "sign_large", [0, 0, 0], 0]], [8, -24, 0], 13],
	"frame_small": [[[OUTER + "frame_small", [0, 0, 0], 0]], [6, -22, 0], 5],
	"frame_large": [[[OUTER + "frame_large", [0, 0, 0], 0]], [6, -22, 0], 1],
}


func _ready() -> void:
	var only: PackedStringArray = []
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--only="):
			only = a.substr(7).split(",")
	for group: Array in [["items", ITEMS, 64, 1.0], ["pieces", PIECES, 96, 1.35]]:
		icon_size = group[2]
		brightness = group[3]
		if _vp != null:
			_vp.free()
		_setup()
		var out := ProjectSettings.globalize_path(PREP + str(group[0]))
		DirAccess.make_dir_recursive_absolute(out)
		for id: String in group[1]:
			if only.is_empty() or only.has(id):
				var e: Array = group[1][id]
				var img := await _render({"prep": e[0], "view": e[1], "cell": e[2] if e.size() > 2 else -1})
				img.save_png(out.path_join(id + ".png"))
	print("prep icons done")
	get_tree().quit()


func _parts_for(spec: Dictionary) -> Array:
	var out: Array = []
	for m: Array in spec["prep"]:
		var p: Array = m[1]
		out.append({"mesh": _above_ground(load(str(m[0]) + ".res"), int(spec["cell"])), "xform": Transform3D(Basis(Vector3.UP, deg_to_rad(m[2])), Vector3(p[0], p[1], p[2])), "material": null})
	return out


## 땅속에 묻히는 부분을 접고, 간판·액자에는 고른 그림을 끼운 복사본.
static func _above_ground(mesh: ArrayMesh, cell: int) -> ArrayMesh:
	var deep := mesh.get_aabb().position.y < -1.0
	var out := ArrayMesh.new()
	for i in mesh.get_surface_count():
		var a := mesh.surface_get_arrays(i)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		if deep:
			for k in v.size():
				v[k].y = maxf(v[k].y, 0.0)
			a[Mesh.ARRAY_VERTEX] = v
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		var mat := mesh.surface_get_material(i) as StandardMaterial3D
		var cols := {"res://assets/materials/sign_face.tres": 6, "res://assets/materials/picture_face.tres": 4}.get(mat.resource_path, 0) as int
		if cell >= 0 and cols > 0:
			mat = mat.duplicate()
			mat.uv1_offset = Vector3(float(cell % cols) / cols, float(cell / cols) / (4.0 if cols == 6 else 2.0), 0)
		out.surface_set_material(i, mat)
	return out
