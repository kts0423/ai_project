## 건축 모드(플레이어의 자식). B로 켜고 끈다.
## 켜져 있으면 바라보는 곳에 반투명 미리보기(놓을 수 있으면 초록, 없으면 빨강)를 보여 주고,
## 좌클릭 배치, 휠·숫자키 부품 선택, R 회전, U 강화, G 수리, X 철거를 처리한다.
class_name BuildMode
extends Node

const REACH := 6.5
const AIM_MASK := 1 | 16

signal changed

var active := false
var selected := 0
var rot_steps := 0
## 마지막 판정 결과(HUD 표시용)
var last_eval: Dictionary = {}
## 바라보는 건축 부품(강화·수리·철거 대상)
var target_piece: StructurePiece

var _ghost: Node3D
var _ghost_type := ""
var _ghost_depth := -1.0
var _mat_ok: StandardMaterial3D
var _mat_bad: StandardMaterial3D


func _ready() -> void:
	_mat_ok = _ghost_material(Color(0.3, 1.0, 0.4, 0.35))
	_mat_bad = _ghost_material(Color(1.0, 0.25, 0.2, 0.35))
	_ghost = Node3D.new()
	_ghost.name = "BuildGhost"
	_ghost.top_level = true
	_ghost.visible = false
	add_child(_ghost)


static func _ghost_material(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	return m


func player() -> Player:
	return get_parent() as Player


func selected_type() -> String:
	var menu := StructureDB.menu
	return menu[selected] if selected >= 0 and selected < menu.size() else ""


func set_active(on: bool) -> void:
	active = on
	_ghost.visible = false
	target_piece = null
	last_eval = {}
	changed.emit()


func select(index: int) -> void:
	var n := StructureDB.menu.size()
	if n == 0:
		return
	selected = posmod(index, n)
	rot_steps = 0
	changed.emit()


func _unhandled_input(event: InputEvent) -> void:
	var p := player()
	if p == null or not p.use_device_input or p.stats.dead or p._ui_blocking:
		return
	if event.is_action_pressed("toggle_build"):
		set_active(not active)
		get_viewport().set_input_as_handled()
		return
	if not active:
		return
	var handled := true
	if event.is_action_pressed("build_next"):
		select(selected + 1)
	elif event.is_action_pressed("build_prev"):
		select(selected - 1)
	elif event.is_action_pressed("rotate_piece"):
		rot_steps = (rot_steps + 1) % 4
	elif event.is_action_pressed("attack") and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		place_now()
	elif event.is_action_pressed("upgrade_piece"):
		if target_piece != null:
			GameCommands.request_upgrade(p, target_piece)
	elif event.is_action_pressed("repair_piece"):
		if target_piece != null:
			GameCommands.request_repair(p, target_piece)
	elif event.is_action_pressed("demolish_piece"):
		if target_piece != null:
			GameCommands.request_demolish(p, target_piece)
			target_piece = null
	else:
		handled = false
		for i in 8:
			if event.is_action_pressed("build_slot_%d" % (i + 1)):
				select(i)
				handled = true
				break
	if handled:
		get_viewport().set_input_as_handled()


## 지금 바라보는 곳에 선택한 부품을 놓는다. 결과는 GameCommands.request_place와 같다.
func place_now() -> Dictionary:
	var p := player()
	var aim := aim_hit()
	return GameCommands.request_place(p, selected_type(), aim, rot_steps)


## 카메라 시선 레이캐스트(지형·건물·구조물).
func aim_hit() -> Dictionary:
	var p := player()
	var from := p.get_eye_position()
	var to := from + p.get_aim_direction() * REACH
	var q := PhysicsRayQueryParameters3D.create(from, to, AIM_MASK, [p.get_rid()])
	return p.get_world_3d().direct_space_state.intersect_ray(q)


func _physics_process(_delta: float) -> void:
	if not active:
		return
	var p := player()
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if bs == null or p.stats.dead:
		_ghost.visible = false
		return
	var aim := aim_hit()
	var col: Object = aim.get("collider")
	target_piece = col as StructurePiece if col is StructurePiece else null
	var type := selected_type()
	if aim.is_empty() or type.is_empty():
		last_eval = {"ok": false, "reason": "놓을 곳을 바라보세요"}
		_ghost.visible = false
		return
	last_eval = bs.evaluate(type, aim, p.global_position, p.rotation.y, rot_steps)
	var xf: Transform3D = last_eval["xform"]
	if xf == Transform3D.IDENTITY and not last_eval["ok"]:
		_ghost.visible = false
		return
	_update_ghost(type, float(last_eval.get("depth", 1.0)), last_eval["ok"])
	_ghost.global_transform = xf
	_ghost.visible = true


func _update_ghost(type: String, depth: float, ok: bool) -> void:
	if type != _ghost_type or (type == "foundation" and absf(depth - _ghost_depth) > 0.02):
		for c in _ghost.get_children():
			c.queue_free()
		for b: Dictionary in StructureDB.boxes(type, depth):
			var mesh := BoxMesh.new()
			mesh.size = b["size"] + Vector3.ONE * 0.02
			var mi := MeshInstance3D.new()
			mi.mesh = mesh
			mi.transform = b["xform"]
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			_ghost.add_child(mi)
		_ghost_type = type
		_ghost_depth = depth
	for c in _ghost.get_children():
		if c is MeshInstance3D:
			c.material_override = _mat_ok if ok else _mat_bad


## HUD용 요약 문장들.
func status_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	var p := player()
	var parts: PackedStringArray = []
	for i in StructureDB.menu.size():
		var t: String = StructureDB.menu[i]
		var label := "%d %s" % [i + 1, StructureDB.piece_name(t)]
		parts.append("[%s]" % label if i == selected else label)
	out.append("건축 모드 · " + "  ".join(parts))
	var type := selected_type()
	if not type.is_empty():
		var c := StructureDB.cost(type, StructureDB.first_tier(type))
		var have: PackedStringArray = []
		for k: String in c:
			have.append("%s %d/%d" % [ItemDB.get_display_name(k), p.inventory.count_item(k), c[k]])
		var state := "놓을 수 있음" if last_eval.get("ok", false) else str(last_eval.get("reason", ""))
		out.append("%s: %s · %s" % [StructureDB.piece_name(type), ", ".join(have), state])
	if target_piece != null and is_instance_valid(target_piece):
		var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
		var line := "%s 내구도 %d/%d" % [target_piece.display_name(), roundi(target_piece.hp), roundi(target_piece.max_hp())]
		if bs != null:
			var up := bs.upgrade_cost(target_piece)
			if not up.is_empty():
				line += " · U 강화(%s)" % StructureDB.cost_text(up)
			var rep := bs.repair_cost(target_piece)
			if not rep.is_empty():
				line += " · G 수리(%s)" % StructureDB.cost_text(rep)
			line += " · X 철거"
		out.append(line)
	out.append("좌클릭 놓기 · 휠/1~8 부품 · R 회전 · B 끄기")
	return out
