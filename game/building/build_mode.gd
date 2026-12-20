## 건축 모드(플레이어의 자식). B로 켜고 끈다. T로 건축/기계 메뉴를 바꾼다.
## 켜져 있으면 바라보는 곳에 반투명 미리보기(놓을 수 있으면 초록, 없으면 빨강)를 보여 주고,
## 좌클릭 배치, 휠·숫자키 부품 선택, R 회전, U 강화, G 수리, X 철거를 처리한다.
## 컨베이어: 출발 기계를 좌클릭 → 도착 기계를 좌클릭(R 취소).
class_name BuildMode
extends Node

const REACH := 6.5
const AIM_MASK := 1 | 16
## 철거 대상 찾기(컨베이어는 2번 층)
const TARGET_MASK := 1 | 2 | 16
const CATEGORY_NAMES := ["건축", "기계"]
## 숫자 키로 고를 수 있는 칸 수(1~9, 0 = 10번째)
const SLOT_KEYS := 10
## 줄바꿈 때 번호와 이름이 갈라지지 않게
const NBSP := "\u00a0"

signal changed

var active := false
var category := 0
var selected := 0
var rot_steps := 0
## 마지막 판정 결과(HUD 표시용)
var last_eval: Dictionary = {}
## 바라보는 건축 부품(강화·수리·철거 대상)
var target_piece: StructurePiece
## 바라보는 컨베이어(철거 대상), 없으면 0
var target_link := 0
## 컨베이어 출발 기계(고른 뒤 도착 기계를 기다리는 중)
var link_from: StructurePiece

var _ghost: Node3D
var _ghost_type := ""
var _ghost_depth := -1.0
var _ghost_len := -1.0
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


func menu_list() -> Array:
	return StructureDB.machine_menu if category == 1 else StructureDB.menu


func selected_type() -> String:
	var menu := menu_list()
	return menu[selected] if selected >= 0 and selected < menu.size() else ""


func set_active(on: bool) -> void:
	active = on
	_ghost.visible = false
	target_piece = null
	target_link = 0
	link_from = null
	last_eval = {}
	changed.emit()


func select(index: int) -> void:
	var n := menu_list().size()
	if n == 0:
		return
	selected = posmod(index, n)
	rot_steps = 0
	link_from = null
	changed.emit()


func set_category(c: int) -> void:
	category = posmod(c, CATEGORY_NAMES.size())
	selected = 0
	rot_steps = 0
	link_from = null
	changed.emit()


## 이름으로 고른다(메뉴가 바뀌어도 테스트·도구가 쓰기 쉽게).
func select_type(type: String) -> bool:
	for c in CATEGORY_NAMES.size():
		var list: Array = StructureDB.machine_menu if c == 1 else StructureDB.menu
		var i := list.find(type)
		if i >= 0:
			set_category(c)
			select(i)
			return true
	return false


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
	elif event.is_action_pressed("build_category"):
		set_category(category + 1)
	elif event.is_action_pressed("rotate_piece"):
		if link_from != null:
			link_from = null
		else:
			rot_steps = (rot_steps + 1) % 4
	elif event.is_action_pressed("attack") and Player.pointer_ok(event):
		place_now()
	elif event.is_action_pressed("upgrade_piece"):
		if target_piece != null:
			GameCommands.request_upgrade(p, target_piece)
	elif event.is_action_pressed("repair_piece"):
		if target_piece != null:
			GameCommands.request_repair(p, target_piece)
	elif event.is_action_pressed("demolish_piece"):
		if target_link > 0:
			GameCommands.request_unlink(p, target_link)
			target_link = 0
		elif target_piece != null:
			GameCommands.request_demolish(p, target_piece)
			target_piece = null
	else:
		handled = false
		for i in SLOT_KEYS:
			if event.is_action_pressed("build_slot_%d" % (i + 1)):
				select(i)
				handled = true
				break
	if handled:
		get_viewport().set_input_as_handled()


## 지금 바라보는 곳에 선택한 부품을 놓는다(컨베이어는 출발·도착 기계 고르기).
func place_now() -> Dictionary:
	var p := player()
	var aim := aim_hit()
	if selected_type() == StructureDB.CONVEYOR:
		return _conveyor_click(p, aim)
	return GameCommands.request_place(p, selected_type(), aim, rot_steps)


func _conveyor_click(p: Player, aim: Dictionary) -> Dictionary:
	var target := _machine_at(aim)
	if link_from == null or not is_instance_valid(link_from):
		link_from = null
		if target == null:
			EventBus.notification.emit(L.t("출발 기계를 바라보세요"))
			return {"ok": false, "reason": L.t("출발 기계를 바라보세요")}
		var fs := _factory()
		var m: FactorySim.Machine = fs.sim.get_machine(target.piece_id) if fs != null else null
		if m == null or not fs.sim.can_offer(m):
			var why := L.t("%s에서는 꺼낼 것이 없습니다") % target.display_name()
			EventBus.notification.emit(why)
			return {"ok": false, "reason": why}
		link_from = target
		EventBus.notification.emit(L.t("출발: %s → 도착 기계를 바라보고 좌클릭 (%s 취소)") % [target.display_name(), _k("rotate_piece")])
		return {"ok": true, "reason": "", "started": true}
	var res := GameCommands.request_link(p, link_from, target)
	if res["ok"]:
		link_from = null
	return res


func _machine_at(aim: Dictionary) -> StructurePiece:
	var col: Object = aim.get("collider")
	if col is StructurePiece and (col as StructurePiece).is_machine():
		return col
	return null


func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


## 카메라 시선 레이캐스트(지형·건물·구조물).
func aim_hit(mask := AIM_MASK) -> Dictionary:
	var p := player()
	var from := p.get_eye_position()
	var to := from + p.get_aim_direction() * REACH
	var q := PhysicsRayQueryParameters3D.create(from, to, mask, [p.get_rid()])
	return p.get_world_3d().direct_space_state.intersect_ray(q)


func _physics_process(_delta: float) -> void:
	if not active:
		return
	var p := player()
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if bs == null or p.stats.dead:
		_ghost.visible = false
		return
	var tgt := aim_hit(TARGET_MASK)
	var tcol: Object = tgt.get("collider")
	target_link = (tcol as ConveyorBody).link_id if tcol is ConveyorBody else 0
	var aim := aim_hit()
	var col: Object = aim.get("collider")
	target_piece = col as StructurePiece if col is StructurePiece and target_link == 0 else null
	var type := selected_type()
	if type == StructureDB.CONVEYOR:
		_update_conveyor_ghost(aim)
		return
	if aim.is_empty() or type.is_empty():
		last_eval = {"ok": false, "reason": L.t("놓을 곳을 바라보세요")}
		_ghost.visible = false
		return
	last_eval = bs.evaluate(type, aim, p.global_position, p.rotation.y, rot_steps)
	var need := lock_reason(type)
	if not need.is_empty():
		last_eval["ok"] = false
		last_eval["reason"] = L.t("연구 필요: ") + need
	var xf: Transform3D = last_eval["xform"]
	if xf == Transform3D.IDENTITY and not last_eval["ok"]:
		_ghost.visible = false
		return
	_update_ghost(type, float(last_eval.get("depth", 1.0)), last_eval["ok"])
	_ghost.global_transform = xf
	_ghost.visible = true


func _update_conveyor_ghost(aim: Dictionary) -> void:
	var fs := _factory()
	var target := _machine_at(aim)
	if fs == null:
		_ghost.visible = false
		return
	if link_from == null or not is_instance_valid(link_from):
		link_from = null
		_ghost.visible = false
		last_eval = {"ok": target != null, "reason": L.t("출발 기계를 바라보고 좌클릭") if target == null else ""}
		return
	if target == null or target == link_from:
		_ghost.visible = false
		last_eval = {"ok": false, "reason": L.t("도착 기계를 바라보세요")}
		return
	last_eval = fs.evaluate_link(link_from, target)
	var ends: Array = last_eval.get("ends", [])
	if ends.size() != 2:
		_ghost.visible = false
		return
	var a: Vector3 = ends[0]
	var b: Vector3 = ends[1]
	var length := a.distance_to(b)
	if _ghost_type != StructureDB.CONVEYOR or absf(length - _ghost_len) > 0.05:
		for c in _ghost.get_children():
			c.queue_free()
		var mesh := BoxMesh.new()
		mesh.size = Vector3(ConveyorView.WIDTH, ConveyorView.THICK, maxf(length, 0.1))
		var mi := MeshInstance3D.new()
		mi.mesh = mesh
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_ghost.add_child(mi)
		_ghost_type = StructureDB.CONVEYOR
		_ghost_len = length
	for c in _ghost.get_children():
		if c is MeshInstance3D:
			c.material_override = _mat_ok if last_eval["ok"] else _mat_bad
	_ghost.global_transform = Transform3D(ConveyorView._basis_along(b - a), (a + b) * 0.5)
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


## 안내 문구용 키 이름(설정에서 바꾼 키 반영).
static func _k(action: String) -> String:
	return InputSetup.first_key(action)


## 메뉴 항목이 기술로 잠겼으면 필요한 기술 이름, 아니면 "".
func lock_reason(type: String) -> String:
	var p := player()
	if p == null:
		return ""
	return p.tech.lock_reason("machines" if StructureDB.machine_menu.has(type) else "pieces", type)


## HUD용 요약 문장들.
func status_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	var p := player()
	var parts: PackedStringArray = []
	var menu := menu_list()
	for i in menu.size():
		var t: String = menu[i]
		var key := str((i + 1) % 10) + NBSP if i < SLOT_KEYS else ""  # 1~9, 0, 그 뒤는 마우스 휠로만
		var label := "%s%s%s" % [key, StructureDB.piece_name(t).replace(" ", NBSP), L.t("(잠김)").replace(" ", NBSP) if not lock_reason(t).is_empty() else ""]
		parts.append("[%s]" % label if i == selected else label)
	out.append("%s · %s" % [L.t(CATEGORY_NAMES[category]), "  ".join(parts)])
	var type := selected_type()
	var fs := _factory()
	if type == StructureDB.CONVEYOR:
		var line := L.t("컨베이어: ")
		if link_from != null and is_instance_valid(link_from):
			line += L.t("%s에서 → ") % link_from.display_name()
			if last_eval.has("cost") and not (last_eval["cost"] as Dictionary).is_empty():
				line += "%.1fm, %s · " % [float(last_eval.get("length", 0.0)), _have_text(p, last_eval["cost"])]
			line += L.t("연결 가능") if last_eval.get("ok", false) else str(last_eval.get("reason", ""))
		else:
			line += L.t("출발 기계(채굴기·제작기·보관함)를 바라보고 좌클릭")
		out.append(line)
	elif not type.is_empty():
		var c := StructureDB.cost(type, StructureDB.first_tier(type))
		var state := L.t("놓을 수 있음") if last_eval.get("ok", false) else str(last_eval.get("reason", ""))
		out.append("%s: %s · %s" % [StructureDB.piece_name(type), _have_text(p, c), state])
	if target_link > 0 and fs != null:
		out.append(L.t("컨베이어 · %s 철거") % _k("demolish_piece"))
	elif target_piece != null and is_instance_valid(target_piece):
		var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
		var line := L.t("%s 내구도 %d/%d") % [target_piece.display_name(), roundi(target_piece.hp), roundi(target_piece.max_hp())]
		if bs != null:
			var up := bs.upgrade_cost(target_piece)
			if not up.is_empty():
				line += L.t(" · %s 강화(%s)") % [_k("upgrade_piece"), StructureDB.cost_text(up)]
			var rep := bs.repair_cost(target_piece)
			if not rep.is_empty():
				line += L.t(" · %s 수리(%s)") % [_k("repair_piece"), StructureDB.cost_text(rep)]
			line += L.t(" · %s 철거") % _k("demolish_piece")
		out.append(line)
	out.append(L.t("좌클릭 놓기 · 휠/숫자(1~9, 0) 부품 · %s 건축/기계 · %s 회전 · %s 끄기") % [_k("build_category"), _k("rotate_piece"), _k("toggle_build")])
	return out


static func _have_text(p: Player, c: Dictionary) -> String:
	var have: PackedStringArray = []
	for k: String in c:
		have.append("%s %d/%d" % [ItemDB.get_display_name(k), p.inventory.count_item(k), c[k]])
	return ", ".join(have)
