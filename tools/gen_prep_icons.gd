## 미리 만든 모델의 아이콘(개발용, 게임에 포함 안 됨): assets/prep/icons/items(64×64)·pieces(96×96).
## 실행(그래픽 필요): godot --path . res://tools/gen_prep_icons.tscn [-- --only=id,id]
extends "res://tools/gen_item_icons.gd"

const PREP := "res://assets/prep/icons/"
const DROP := "res://assets/models/drop/"
const HELD := "res://assets/prep/held/"
const OUTER := "res://assets/models/outer/"
const POWER := "res://assets/models/power/"
const FARM := "res://assets/models/farm/"
const PARTS := "res://assets/models/gunparts/"
## id: [모델 [[파일, 자리, 도는 각도(Y), 배율], …], 보는 방향, 표시 칸(간판 marks 번호, 그림 pictures 번호), 띠(tier 면) 색]
const ITEMS := {
	"signal_smoke": [[[HELD + "signal_smoke", [0, 0, 0], 0]], [30, 60, 38]],
	"keycard_guard": [[[HELD + "keycard_guard", [0, 0, 0], 0]], [72, 0, 24]],
	"keycard_admin": [[[HELD + "keycard_admin", [0, 0, 0], 0]], [72, 0, 24]],
	"keycard_control": [[[HELD + "keycard_control", [0, 0, 0], 0]], [72, 0, 24]],
	"pack_small": [[[DROP + "pack_small", [0, 0, 0], 0]], [14, -28, 0]],
	"pack_hiker": [[[DROP + "pack_hiker", [0, 0, 0], 0]], [14, -28, 0]],
	"pack_army": [[[DROP + "pack_army", [0, 0, 0], 0]], [14, -28, 0]],
	"corn": [[[FARM + "corn", [0, 0, 0], 0]], [50, 0, 28]],
	"tomato": [[[FARM + "tomato", [0, 0, 0], 0]], [24, -20, 0]],
	"carrot": [[[FARM + "carrot", [0, 0, 0], 0]], [55, 0, -38]],
	"cabbage": [[[FARM + "cabbage", [0, 0, 0], 0]], [35, -20, 32]],
	"corn_seeds": [[[FARM + "seed_packet", [0, 0, 0], 0], [FARM + "corn", [0.005, 0.02, -0.012], 90, 0.36]], [62, -14, 0], -1, "#d9ad35"],
	"tomato_seeds": [[[FARM + "seed_packet", [0, 0, 0], 0], [FARM + "tomato", [0, 0.018, -0.012], 0, 0.62]], [62, -14, 0], -1, "#c2301f"],
	"carrot_seeds": [[[FARM + "seed_packet", [0, 0, 0], 0], [FARM + "carrot", [0.002, 0.018, -0.014], 38, 0.36]], [62, -14, 0], -1, "#dd7825"],
	"cabbage_seeds": [[[FARM + "seed_packet", [0, 0, 0], 0], [FARM + "cabbage", [0, 0.008, -0.014], 90, 0.24]], [62, -14, 0], -1, "#5f8d34"],
	"fertilizer": [[[FARM + "fertilizer", [0, 0, 0], 180]], [14, -14, 0]],
	"meat_stew": [[[FARM + "meat_stew", [0, 0, 0], 0]], [38, -20, 0]],
	"tomato_soup": [[[FARM + "tomato_soup", [0, 0, 0], 0]], [38, -20, 0]],
	"salad": [[[FARM + "salad", [0, 0, 0], 0]], [34, -20, 0]],
	"roast_corn": [[[FARM + "roast_corn", [0, 0, 0], 0]], [45, 0, 38]],
	"kimchi": [[[FARM + "kimchi", [0, 0, 0], 0]], [38, 25, 0]],
	"suppressor": [[[PARTS + "suppressor", [0, 0, 0], 0]], [20, 60, 30]],
	"sight_reddot": [[[PARTS + "sight_reddot", [0, 0, 0], 0]], [16, 148, 0]],
	"sight_scope": [[[PARTS + "sight_scope", [0, 0, 0], 0]], [18, 128, 10]],
	"mag_extended": [[[PARTS + "mag_rifle", [0, 0, 0], 0]], [8, 62, 0]],
	"crossbow": [[[HELD + "crossbow", [0, 0, 0], 0]], [62, 28, -22]],
	"bolt_wood": [[[HELD + "bolt_wood", [0, 0, 0], 0], [HELD + "bolt_wood", [0.032, 0, 0.014], 5], [HELD + "bolt_wood", [-0.032, 0, 0.014], -5]], [80, 0, -45]],
	"bolt_iron": [[[HELD + "bolt_iron", [0, 0, 0], 0], [HELD + "bolt_iron", [0.032, 0, 0.014], 5], [HELD + "bolt_iron", [-0.032, 0, 0.014], -5]], [80, 0, -45]],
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
	"power_switch": [[[POWER + "switch_box", [0, 0, 0], 0], [POWER + "lamp", [0, 1.215, -0.112], 0], [POWER + "switch_lever", [0, 1.04, -0.135], 0, 1.0, -35]], [8, 155, 0], -1, "#59d06a"],
	"power_timer": [[[POWER + "timer_box", [0, 0, 0], 0], [POWER + "lamp", [0.1, 0.895, -0.112], 0], [POWER + "timer_hand", [0, 1.09, -0.137], 0, 1.0, 0, 215]], [8, 155, 0], -1, "#59d06a"],
	"power_splitter": [[[POWER + "power_splitter", [0, 0, 0], 0], [POWER + "splitter_lever", [0.02, 1.19, -0.16], 0, 1.0, -35], [POWER + "splitter_lever", [0.02, 0.87, -0.16], 0, 1.0, -35], [POWER + "splitter_lever", [0.02, 0.55, -0.16], 0, 1.0, -145],
		[POWER + "lamp", [0.22, 1.19, -0.145], 0], [POWER + "lamp", [0.22, 0.87, -0.145], 0], [POWER + "lamp", [0.22, 0.55, -0.145], 0]], [10, 150, 0], -1, "#59d06a"],
	"battery_gauge": [[[POWER + "battery_gauge", [0, 0, 0], 0], [POWER + "lamp", [0, 0.885, -0.112], 0], [POWER + "gauge_needle", [0, 1.03, -0.137], 0, 1.0, 0, 40]], [8, 155, 0], -1, "#59d06a"],
	"planter_long": [[[FARM + "planter_long", [0, 0, 0], 0], [FARM + "planter_soil", [0, 0, 0], 0], [FARM + "tomato_grown", [-1.1, 0.46, 0.0], 0], [FARM + "carrot_ripe", [-0.35, 0.46, -0.1], 0], [FARM + "cabbage_ripe", [0.35, 0.46, 0.0], 0], [FARM + "corn_grown", [1.1, 0.46, 0.0], 60]], [22, -32, 0]],
	"sprinkler": [[[FARM + "sprinkler", [0, 0, 0], 0], [FARM + "sprinkler_head", [0, 1.32, 0], 25]], [10, 155, 0]],
	"grow_lamp": [[[FARM + "grow_lamp", [0, 0, 0], 0], [FARM + "grow_tubes", [0, 0, 0], 0]], [-16, 150, 0], -1, "#ff9ae6"],
	"compost_bin": [[[FARM + "compost_bin", [0, 0, 0], 0]], [24, 150, 0]],
	"kitchen_counter": [[[FARM + "kitchen_counter", [0, 0, 0], 0], [FARM + "cook_pot", [-0.45, 0.94, 0.02], 0], [FARM + "pot_soup", [-0.45, 0.94, 0.02], 0]], [18, 150, 0]],
	"pot_tripod": [[[FARM + "pot_tripod", [0, 0, 0], 0], [FARM + "cook_pot", [0, 0.52, 0], 0], [FARM + "pot_soup", [0, 0.52, 0], 0]], [14, 150, 0]],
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
				var img := await _render({"prep": e[0], "view": e[1], "cell": e[2] if e.size() > 2 else -1, "band": e[3] if e.size() > 3 else ""})
				img.save_png(out.path_join(id + ".png"))
	print("prep icons done")
	get_tree().quit()


func _parts_for(spec: Dictionary) -> Array:
	var out: Array = []
	for m: Array in spec["prep"]:
		var p: Array = m[1]
		out.append({"mesh": _above_ground(load(str(m[0]) + ".res"), int(spec["cell"]), str(spec.get("band", ""))), "xform": Transform3D(_pose(m), Vector3(p[0], p[1], p[2])), "material": null})
	return out


## [파일, 자리, Y각, 배율, X각, Z각]의 돌림과 배율.
static func _pose(m: Array) -> Basis:
	var turn := Basis.from_euler(Vector3(deg_to_rad(m[4] if m.size() > 4 else 0), deg_to_rad(m[2]), deg_to_rad(m[5] if m.size() > 5 else 0)))
	return turn * Basis.from_scale(Vector3.ONE * float(m[3] if m.size() > 3 else 1.0))


## 땅속에 묻히는 부분을 접고, 간판·액자에는 고른 그림을 끼운 복사본.
static func _above_ground(mesh: ArrayMesh, cell: int, band: String) -> ArrayMesh:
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
		if not band.is_empty() and mat.resource_path.ends_with("/tier.tres"):
			mat = mat.duplicate()
			mat.albedo_color = Color(band)
			if not mesh.resource_path.contains("seed_packet"):  # 등·재배등은 빛난다
				mat.emission_enabled = true
				mat.emission = Color(band)
				mat.emission_energy_multiplier = 0.9
		out.surface_set_material(i, mat)
	return out
