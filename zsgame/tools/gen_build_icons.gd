## 건축 원형 메뉴 아이콘 만들기(개발용, 게임에 포함 안 됨): 부품·기계는 게임 모델 그대로, 망치 동작은 단순 도형으로 찍어
## assets/icons/pieces/<이름>.png(96×96)로 저장한다. 모두 이 프로젝트의 자체 제작물(기계 일부는 장부에 있는 CC0 모델).
## 실행(그래픽 필요): xvfb-run godot --path . res://tools/gen_build_icons.tscn [-- --only=이름,이름 --out=폴더]
extends "res://tools/gen_item_icons.gd"

const BUILD_DIR := "res://assets/icons/pieces"
const TIER_ICON := "tier_"
const PIECE_VIEW := [24, -34, 0]
## 부품마다 잘 보이는 방향(도). 없으면 PIECE_VIEW
const VIEWS := {
	"foundation": [30, -38, 0], "foundation_tri": [34, -24, 0], "foundation_steps": [26, -36, 0], "ramp": [24, -48, 0],
	"floor": [34, -38, 0], "floor_tri": [38, -24, 0], "floor_frame": [38, -38, 0], "floor_tri_frame": [42, -24, 0],
	"roof": [20, -52, 0], "roof_tri": [26, -44, 0],
	"stairs": [20, -58, 0], "stairs_l": [34, -36, 0], "stairs_u": [36, 20, 0], "stairs_spiral": [30, -20, 0],
	"spikes": [22, -34, 0], "power_pole": [14, -30, 0], "radio": [16, 150, 0], "furnace": [16, 152, 0], "workbench": [26, 150, 0], "turret": [18, 140, 0], "bed": [30, 130, 0],
	"wind_turbine": [10, 146, 0], "battery": [24, 150, 0], "grid_box": [18, 146, 0], "light": [-6, -30, 0], "power_switch": [14, 152, 0], "power_timer": [14, 152, 0], "battery_gauge": [14, 152, 0], "power_splitter": [16, 152, 0], "door_opener": [16, 146, 0],
	"ladder_hatch": [16, 24, 0], "caretaker": [14, 150, 0],
	"electric_fence": [12, 152, 0], "sensor": [14, 150, 0], "alarm": [8, 150, 0], "sorter": [26, 146, 0],
	"logger": [16, 140, 0], "pump": [22, 140, 0], "purifier": [14, 152, 0], "ore_drill": [12, 146, 0], "stove": [24, 150, 0], "chair": [18, 146, 0], "table": [26, 146, 0], "rug": [48, 146, 0], "shelf": [12, 152, 0], "planter": [18, 146, 0], "lantern": [10, 150, 0], "sofa": [22, 146, 0], "fireplace": [12, 152, 0], "workbench_2": [20, 150, 0], "workbench_3": [20, 150, 0], "storage_big": [18, 146, 0],
	"outer_wall": [16, -34, 0], "outer_wall_stone": [16, -34, 0], "outer_gate": [14, -26, 0], "outer_gate_stone": [14, -26, 0], "wire_top": [16, -34, 0],
	"sign_post": [8, -24, 0], "sign_large": [8, -24, 0], "sign_wall": [8, -24, 0], "sign_hanging": [8, -64, 0], "frame_small": [8, -24, 0], "frame_large": [8, -24, 0],
	"pier": [24, -34, 0], "garage_frame": [14, -30, 0], "garage_door": [14, -28, 0], "service_bay": [16, 150, 0], "tent": [20, 140, 0], "outpost_flag": [6, 172, 0],
}
## 도형으로 그리는 동작·연결 도구
const ACTIONS := {
	"conveyor": {"prims": [
		{"shape": "box", "size": [1.5, 0.08, 0.46], "color": "#2b2e31"},
		{"shape": "box", "size": [1.56, 0.14, 0.05], "pos": [0, 0, 0.26], "color": "#7d868c", "metallic": 0.5},
		{"shape": "box", "size": [1.56, 0.14, 0.05], "pos": [0, 0, -0.26], "color": "#7d868c", "metallic": 0.5},
		{"shape": "box", "size": [0.3, 0.26, 0.3], "pos": [-0.4, 0.17, 0], "color": "#b5813a"},
		{"shape": "box", "size": [0.3, 0.26, 0.3], "pos": [0.32, 0.17, 0], "color": "#9aa4ab"}], "view": [30, -30, 0]},
	"rotate": {"prims": [
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [0.0, 0.42, 0], "color": "#e8edf0"},
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [0.27, 0.31, 0], "rot_deg": [0, 0, -45], "color": "#e8edf0"},
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [0.4, 0.04, 0], "rot_deg": [0, 0, -84], "color": "#e8edf0"},
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [0.29, -0.24, 0], "rot_deg": [0, 0, -132], "color": "#e8edf0"},
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [0.02, -0.38, 0], "color": "#e8edf0"},
		{"shape": "box", "size": [0.3, 0.11, 0.05], "pos": [-0.26, -0.27, 0], "rot_deg": [0, 0, 132], "color": "#e8edf0"},
		{"shape": "box", "size": [0.26, 0.11, 0.05], "pos": [-0.385, -0.02, 0], "rot_deg": [0, 0, 92], "color": "#e8edf0"},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.2, "height": 0.28, "pos": [-0.33, 0.28, 0], "rot_deg": [0, 0, -40], "color": "#e8edf0"}], "view": [0, 0, 0]},
	"repair": {"held": "hammer", "view": [0, 90, 42]},
	"demolish": {"prims": [
		{"shape": "box", "size": [1.0, 0.2, 0.08], "rot_deg": [0, 0, 45], "color": "#d9534a"},
		{"shape": "box", "size": [1.0, 0.2, 0.08], "rot_deg": [0, 0, -45], "color": "#d9534a"}], "view": [0, 0, 0]},
}


func _ready() -> void:
	icon_size = 96
	brightness = 1.7  # 나무·돌 텍스처가 어두운 메뉴 바탕에서도 잘 보이게
	var out := BUILD_DIR
	var only: PackedStringArray = []
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
	out = ProjectSettings.globalize_path(out) if out.begins_with("res://") else out
	DirAccess.make_dir_recursive_absolute(out)
	_setup()
	var failed := 0
	var list := names()
	for id in only:  # 메뉴에 없는 것(키운 작업대)도 이름을 대면 찍는다
		if not list.has(id) and StructureDB.has_piece(id):
			list.append(id)
	for id: String in list:
		if not only.is_empty() and not only.has(id):
			continue
		var img: Image
		if ACTIONS.has(id):
			img = await _render(ACTIONS[id])
		elif id.ends_with("_stone") and StructureDB.has_piece(id.trim_suffix("_stone")):
			img = await _render_piece(id.trim_suffix("_stone"), "stone")
		elif id.begins_with(TIER_ICON):
			img = await _render_piece("wall", id.trim_prefix(TIER_ICON))
		else:
			img = await _render_piece(id, StructureDB.default_tier(id))
		if img == null:
			failed += 1
			push_error("아이콘 실패: " + id)
			continue
		img.save_png(out.path_join(id + ".png"))
	print("build icons done, failed ", failed)
	get_tree().quit(0 if failed == 0 else 1)


## 있어야 하는 아이콘 이름들: 두 메뉴의 항목, 강화 등급, 망치 동작.
static func names() -> PackedStringArray:
	var out: PackedStringArray = []
	for t: String in StructureDB.menu + StructureDB.machine_menu + StructureDB.outer_menu:
		out.append(t)
	out.append_array(["outer_wall_stone", "outer_gate_stone"])  # 망치 메뉴에서 돌로 올릴 때
	for t: String in StructureDB.higher_tiers("wall", StructureDB.first_tier("wall")):
		out.append(TIER_ICON + t)
	for a: String in ["rotate", "repair", "demolish"]:
		out.append(a)
	return out


func _render_piece(type: String, tier: String) -> Image:
	for c in _pivot.get_children():
		c.free()
	var view: Array = VIEWS.get(type, PIECE_VIEW)
	var piece := StructurePiece.new()
	piece.setup(1, type, tier, 0.7)
	if StructureDB.piece_class(type) == "roof":
		piece.roof_sides = 3
	piece.transform.basis = Basis.from_euler(Vector3(deg_to_rad(view[0]), deg_to_rad(view[1]), deg_to_rad(view[2])), EULER_ORDER_ZXY)
	_pivot.add_child(piece)
	if piece.power_look != null and type in ["light", "lantern"]:
		piece.power_look.set_light(1.0, false, 0.0, 0.0)
	elif piece.power_look != null and type == "electric_fence":
		piece.power_look.set_live(true)
	elif piece.power_look != null and type == "sensor":
		piece.power_look.set_eye(true, true)
	elif piece.power_look != null and type == "alarm":
		piece.power_look.beacon.material_override = PowerLook._mat(Color(1.0, 0.18, 0.1), 3.0)
	elif type == "ladder_hatch":
		piece.set_open(true)
	elif piece.power_look != null and type == "battery":
		piece.power_look.set_charge(1.0)
	elif piece.power_look != null and type == "door_opener":
		piece.power_look.set_eye(true, false)
	return await _shoot()
