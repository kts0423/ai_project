## 건축 도구(플레이어의 자식). 손에 든 물건에 따라 두 가지로 움직인다.
## 설계도(PLAN): 우클릭 원형 메뉴로 부품·기계를 고르고, 바라보는 곳의 미리보기에 좌클릭으로 놓는다.
## 망치(HAMMER): 바라보는 부품을 좌클릭으로 고치고, 우클릭 원형 메뉴로 강화·회전·철거한다.
## 페인트 붓(BRUSH): 바라보는 부품을 좌클릭으로 칠하고, 우클릭 원형 메뉴로 색과 겉면을 고른다.
## 컨베이어는 설계도의 기계 목록에 있고, 출발 기계 → 도착 기계 순서로 좌클릭한다.
class_name BuildMode
extends Node

enum Mode { OFF, PLAN, HAMMER, BRUSH }

const REACH := 6.5
const AIM_MASK := 1 | 16
## 철거 대상 찾기(컨베이어는 2번 층)
const TARGET_MASK := 1 | 2 | 16
const CATEGORY_NAMES := ["건축", "살림", "기계", "외곽"]
## 숫자 키로 고를 수 있는 칸 수(1~9, 0 = 10번째)
## 메뉴 버튼을 이보다 오래 누르고 있다가 떼면 그때 가리킨 것을 고른다(짧게 누르면 열린 채로 두고 좌클릭으로 고른다).
const HOLD_SEC := 0.2
const HAMMER_COOLDOWN := 0.5
const ICON_DIR := "res://assets/icons/pieces/"

signal changed

var mode := Mode.OFF
## 설계도나 망치를 든 상태(공격·재장전은 꺼짐)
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
var menu: RadialMenu
## 붓: 칠할 색("" = 원래 색), 이어진 같은 종류를 한꺼번에 칠하는가, 메뉴가 겉면 목록인가
var brush_color := "white"
var brush_area := false
var brush_finishes := false

var _ghost: Node3D
var _ghost_mesh: MeshInstance3D
var _ghost_key := ""
var _mat_ok: StandardMaterial3D
var _mat_bad: StandardMaterial3D
var _mat_target: StandardMaterial3D
var _menu_piece: StructurePiece  # 망치 메뉴를 연 대상
var _sign: StructurePiece  # 그림을 고르는 중인 간판·액자
var _menu_time := 0.0
var _menu_held := false
var _hammer_wait := 0.0
var _last_weapon := ""  # 도구를 들기 전에 들고 있던 것


func _ready() -> void:
	_mat_ok = _ghost_material(Color(0.32, 0.62, 1.0, 0.42))
	_mat_bad = _ghost_material(Color(1.0, 0.25, 0.2, 0.40))
	_mat_target = _ghost_material(Color(1.0, 0.85, 0.45, 0.16))
	_ghost = Node3D.new()
	_ghost.name = "BuildGhost"
	_ghost.top_level = true
	_ghost.visible = false
	_ghost_mesh = MeshInstance3D.new()
	_ghost_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_ghost.add_child(_ghost_mesh)
	add_child(_ghost)
	var layer := CanvasLayer.new()
	layer.name = "BuildMenuLayer"
	layer.layer = 11
	add_child(layer)
	menu = RadialMenu.new()
	menu.name = "RadialMenu"
	layer.add_child(menu)
	menu.picked.connect(_on_picked)
	if not player().is_local:  # 다른 화면의 사람: 든 도구만 따라간다. 미리보기와 메뉴는 그 사람의 화면에서 돈다
		for part: String in ["process", "physics_process", "process_input", "process_unhandled_input"]:
			call("set_" + part, false)
		return
	EventBus.ui_blocking_changed.connect(func(b: bool) -> void:
		if b:
			menu.close())


static func _ghost_material(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	return m


func player() -> Player:
	return get_parent() as Player


# ---------------------------------------------------------------- 도구 들기

## 든 물건이 바뀌었다(Player.set_equipped).
func follow_hand() -> void:
	var p := player()
	if p == null:
		return
	if p.seat.is_mounted():  # 말·차·열차를 모는 동안에는 짓지 않는다
		_set_mode(Mode.OFF)
		return
	match ItemDB.get_build_tool(p.equipped_id):
		"plan":
			_set_mode(Mode.PLAN)
		"hammer":
			_set_mode(Mode.HAMMER)
		"brush":
			_set_mode(Mode.BRUSH)
		_:
			_last_weapon = p.equipped_id
			_set_mode(Mode.OFF)


## 말이나 열차에 타고 내릴 때: 든 도구에 맞게 다시 맞춘다.
func refresh_mode() -> void:
	if _holds_tool():
		follow_hand()


func _holds_tool() -> bool:
	var p := player()
	return p != null and not ItemDB.get_build_tool(p.equipped_id).is_empty()


## 설계도 상태를 물건 없이 바로 켜고 끈다(시험·도구용). 게임에서는 드는 물건이 정한다.
func set_active(on: bool) -> void:
	_set_mode(Mode.PLAN if on else Mode.OFF)


func _set_mode(m: Mode) -> void:
	mode = m
	active = m != Mode.OFF
	_ghost.visible = false
	target_piece = null
	target_link = 0
	link_from = null
	last_eval = {}
	menu.close()
	changed.emit()


## 설계도·망치 꺼내기. 이미 들고 있으면 넣고 전에 들던 것으로 돌아간다. 없으면 만드는 법을 알린다.
func toggle_tool(tool: String) -> bool:
	var p := player()
	var id := ItemDB.find_build_tool(tool)
	if p.equipped_id == id:
		GameCommands.items.request_equip(p, _last_weapon if p.inventory.count_item(_last_weapon) > 0 else "")
		return false
	if p.inventory.count_item(id) <= 0:
		var c: Dictionary = CraftingDB.get_recipe(id).get("inputs", {})
		player().tell(L.josa(L.t("%s이(가) 없습니다. 제작 창(%s)에서 만드세요: %s") % [ItemDB.get_display_name(id), _k("toggle_crafting"), StructureDB.cost_text(c)]))
		return false
	return GameCommands.items.request_equip(p, id) == "equipped"


## 패드의 건축 단추 하나로 설계도 → 망치 → 넣기. 없는 도구는 건너뛴다.
func next_tool() -> void:
	var p := player()
	var has := func(tool: String) -> bool: return p.inventory.count_item(ItemDB.find_build_tool(tool)) > 0
	if mode == Mode.PLAN and has.call("hammer") or mode != Mode.HAMMER and not has.call("plan") and has.call("hammer"):
		toggle_tool("hammer")
	else:
		toggle_tool("hammer" if mode == Mode.HAMMER else "plan")


# ---------------------------------------------------------------- 부품 고르기

func menu_list() -> Array:
	return StructureDB.menus()[category]


func selected_type() -> String:
	var list := menu_list()
	return list[selected] if selected >= 0 and selected < list.size() else ""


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


## 이름으로 고른다.
func select_type(type: String) -> bool:
	for c in CATEGORY_NAMES.size():
		var i: int = StructureDB.menus()[c].find(type)
		if i >= 0:
			if category != c:
				set_category(c)
			select(i)
			return true
	return false


# ---------------------------------------------------------------- 원형 메뉴

func menu_open() -> bool:
	return menu != null and menu.is_open()


## 지금 도구의 원형 메뉴를 연다. 망치는 바라보는 부품이 있어야 한다.
func open_menu() -> bool:
	if mode == Mode.PLAN:
		_open_plan_menu(selected_type())
		_ghost.visible = false
		return true
	if mode == Mode.BRUSH:
		_menu_piece = target_piece if target_piece != null and is_instance_valid(target_piece) else null
		if brush_finishes and _finishes_of(_menu_piece).is_empty():
			brush_finishes = false
		_open_brush_menu()
		return true
	if mode == Mode.HAMMER:
		if target_piece == null or not is_instance_valid(target_piece):
			player().tell(L.t("강화할 건축물을 바라보세요"))
			return false
		_menu_piece = target_piece
		menu.open(_piece_line(_menu_piece), _hammer_items(_menu_piece), "", L.t("버튼을 떼거나 좌클릭으로 선택 · 가운데에서 떼면 닫기"))
		return true
	return false


func _open_plan_menu(current: String) -> void:
	var list: Array[Dictionary] = []
	var p := player()
	for t: String in menu_list():
		var lock := lock_reason(t)
		var cost: Dictionary = MachineDB.conveyor_cost(1.0) if t == StructureDB.CONVEYOR else StructureDB.cost(t, StructureDB.first_tier(t))
		list.append({"id": t, "icon": icon(t), "name": StructureDB.piece_name(t), "desc": StructureDB.piece_desc(t), "cost": _cost_list(p, cost),
			"note": L.t("연구 필요: ") + lock if not lock.is_empty() else "", "enabled": lock.is_empty()})
	var other: String = CATEGORY_NAMES[(category + 1) % CATEGORY_NAMES.size()]
	menu.open(L.t("%s 고르기") % L.t(CATEGORY_NAMES[category]), list, current,
		L.t("%s 또는 휠: %s 목록 · 버튼을 떼거나 좌클릭으로 선택") % [_k("build_category"), L.t(other)])


## 이 부품에서 고를 수 있는 겉면(등급 기본 "" 포함). 바꿀 수 없으면 빈 목록.
static func _finishes_of(piece: StructurePiece) -> Array:
	if piece == null or piece.is_machine() or not DecorDB.can_paint(piece):
		return []
	return [""] + DecorDB.finishes_for(piece.tier)


func _open_brush_menu() -> void:
	var list: Array[Dictionary] = []
	if brush_finishes:
		for id: String in _finishes_of(_menu_piece):
			var surface := DecorDB.surface_of(id, _menu_piece.tier)
			list.append({"id": "finish:" + id, "icon": _surface_icon(surface), "tint": SurfaceMaterials.get_material(surface).albedo_color,
				"name": DecorDB.finish_name(id, _menu_piece.tier), "desc": L.t("%s의 겉면을 바꿉니다") % _menu_piece.display_name()})
		menu.open(L.t("겉면 고르기"), list, "finish:" + _menu_piece.finish, L.t("%s 또는 휠: 색 목록 · 버튼을 떼거나 좌클릭으로 선택") % _k("build_category"))
		return
	for id: String in [""] + DecorDB.color_ids():
		var known: bool = id.is_empty() or player().tech.knows_paint(id)
		list.append({"id": "color:" + id, "icon": swatch(id), "name": DecorDB.color_name(id),
			"desc": L.t("칠을 벗겨 원래대로 돌립니다") if id.is_empty() else "", "enabled": known,
			"note": "" if known else L.t("탐험에서 페인트 통을 찾아 열면 배웁니다")})
	menu.open(L.t("색 고르기"), list, "color:" + brush_color,
		L.t("%s 또는 휠: 겉면 목록 · 버튼을 떼거나 좌클릭으로 선택") % _k("build_category") if not _finishes_of(_menu_piece).is_empty() else L.t("버튼을 떼거나 좌클릭으로 선택 · 가운데에서 떼면 닫기"))


static var _swatches: Dictionary = {}


## 색 견본 그림(동그라미). "" = 원래 색(빗금).
static func swatch(id: String) -> Texture2D:
	if not _swatches.has(id):
		var img := Image.create_empty(64, 64, false, Image.FORMAT_RGBA8)
		var c := DecorDB.color(id) if not id.is_empty() else Color(0.35, 0.36, 0.38)
		for y in 64:
			for x in 64:
				var d := Vector2(x - 31.5, y - 31.5).length()
				var px := c if d < 26.0 else c.lightened(0.45)
				if id.is_empty() and absf(x + y - 63) < 5 and d < 26.0:
					px = Color(0.85, 0.35, 0.28)
				px.a = clampf(30.0 - d, 0.0, 1.0)
				img.set_pixel(x, y, px)
		_swatches[id] = ImageTexture.create_from_image(img)
	return _swatches[id]


## 겉면 견본: 그림의 한 귀퉁이.
static func _surface_icon(surface: String) -> Texture2D:
	var at := AtlasTexture.new()
	at.atlas = SurfaceMaterials.get_material(surface).albedo_texture
	at.region = Rect2(Vector2.ZERO, at.atlas.get_size() * 0.4)
	return at


## 붓질: 바라보는 부품(또는 이어진 같은 종류)을 고른 색으로.
func brush_hit() -> bool:
	if _hammer_wait > 0.0:
		return false
	_hammer_wait = HAMMER_COOLDOWN
	player().view_model.play_attack(HAMMER_COOLDOWN)
	if target_piece == null or not is_instance_valid(target_piece):
		return false
	return GameCommands.build.request_paint(player(), target_piece, brush_color, null, brush_area) > 0


func _brush_picked(id: String) -> void:
	if id.begins_with("color:"):
		brush_color = id.trim_prefix("color:")
		changed.emit()
	elif _menu_piece != null and is_instance_valid(_menu_piece):
		GameCommands.build.request_paint(player(), _menu_piece, null, id.trim_prefix("finish:"), brush_area)


func _brush_input(event: InputEvent) -> bool:
	if event.is_action_pressed("attack") and Player.pointer_ok(event):
		brush_hit()
	elif event.is_action_pressed("rotate_piece"):
		brush_area = not brush_area
		changed.emit()
	else:
		return false
	return true


func _brush_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	var scope := L.t("이어진 같은 종류 모두") if brush_area else L.t("하나씩")
	out.append(L.t("칠할 색: %s · %s") % [DecorDB.color_name(brush_color), scope])
	if target_piece == null or not is_instance_valid(target_piece):
		out.append(L.t("칠할 건축물이나 가구를 바라보세요"))
	else:
		var why := GameCommands.build.paint_block(target_piece)
		out.append("%s · %s" % [target_piece.display_name(), why if not why.is_empty() else L.t("지금: %s") % _decor_text(target_piece)])
	out.append(L.t("좌클릭 칠하기 · 우클릭 색·겉면 고르기 · %s 하나씩/이어진 것 모두") % _k("rotate_piece"))
	return out


static func _decor_text(piece: StructurePiece) -> String:
	var c := DecorDB.color_name(piece.color)
	return c if piece.is_machine() else "%s, %s" % [DecorDB.finish_name(piece.finish, piece.tier), c]


## 망치 메뉴: 올릴 수 있는 등급들, 수리, 회전, 철거.
func _hammer_items(piece: StructurePiece) -> Array[Dictionary]:
	var list: Array[Dictionary] = []
	var p := player()
	var bs := _buildings()
	for t: String in StructureDB.higher_tiers(piece.type, piece.tier):
		var lock := p.tech.lock_reason("tiers", t)
		var hp := StructureDB.max_hp(piece.type, t)
		list.append({"id": "tier:" + t, "icon": tier_icon(piece.type, t), "name": L.t("%s 등급으로 강화") % StructureDB.tier_name(t),
			"desc": L.t("내구도 %d") % roundi(hp), "cost": _cost_list(p, StructureDB.cost(piece.type, t)),
			"note": L.t("연구 필요: ") + lock if not lock.is_empty() else "", "enabled": lock.is_empty()})
	var rep := bs.repair_cost(piece)
	list.append({"id": "repair", "icon": icon("repair"), "name": L.t("수리"),
		"desc": L.t("내구도 %d/%d") % [roundi(piece.hp), roundi(piece.max_hp())], "cost": _cost_list(p, rep),
		"note": L.t("수리할 필요가 없습니다") if rep.is_empty() else "", "enabled": not rep.is_empty()})
	if StructureDB.piece_class(piece.type) in ["wall", "stairs", "roof", "outer"]:
		list.append({"id": "rotate", "icon": icon("rotate"), "name": L.t("회전"), "desc": L.t("놓인 방향을 바꿉니다")})
	var back := bs.refund(piece)
	list.append({"id": "demolish", "icon": icon("demolish"), "name": L.t("철거"),
		"desc": L.t("돌려받음: %s") % StructureDB.cost_text(back) if not back.is_empty() else L.t("돌려받는 재료 없음")})
	return list


## 간판·액자의 그림 고르기(손에 든 것과 상관없이 E로 연다).
func open_sign_menu(piece: StructurePiece) -> void:
	var list: Array[Dictionary] = []
	var marks := OuterShapes.marks_for(piece.type)
	for i in marks.size():
		list.append({"id": "mark:%d" % i, "icon": OuterShapes.mark_icon(piece.type, i), "name": L.t(marks[i]), "desc": "" if OuterShapes.is_frame(piece.type) else L.t("색은 페인트 붓으로 칠합니다")})
	_sign = piece
	_menu_held = false
	menu.open(L.t("그림 고르기"), list, "mark:%d" % piece.mark, L.t("좌클릭으로 선택 · 우클릭으로 닫기"))


static func _cost_list(p: Player, c: Dictionary) -> Array:
	var out: Array = []
	for k: String in c:
		var have: int = p.inventory.count_item(k)
		out.append(["%s %d/%d" % [ItemDB.get_display_name(k), have, int(c[k])], have >= int(c[k])])
	return out


## 부품을 그 등급으로 올릴 때 보여 줄 그림: 등급마다 모양이 다른 외곽 부품은 그 모양, 나머지는 등급 견본.
static func tier_icon(type: String, tier: String) -> Texture2D:
	var own := icon("%s_%s" % [type, tier])
	return own if own != null else icon("tier_" + tier)


static func icon(name: String) -> Texture2D:
	var path := ICON_DIR + name + ".png"
	return load(path) as Texture2D if ResourceLoader.exists(path) else null


func _on_picked(id: String) -> void:
	if id.begins_with("mark:"):
		if is_instance_valid(_sign):
			GameCommands.build.request_set_mark(player(), _sign, int(id.trim_prefix("mark:")))
		return
	if mode == Mode.PLAN:
		select_type(id)
		return
	if mode == Mode.BRUSH:
		_brush_picked(id)
		return
	if _menu_piece == null or not is_instance_valid(_menu_piece):
		return
	_hammer_action(id, _menu_piece)


func _hammer_action(id: String, piece: StructurePiece) -> bool:
	var p := player()
	var ok := false
	if id.begins_with("tier:"):
		ok = GameCommands.build.request_upgrade(p, piece, id.trim_prefix("tier:"))
	else:
		match id:
			"repair":
				ok = GameCommands.build.request_repair(p, piece)
			"rotate":
				ok = GameCommands.build.request_rotate(p, piece)
			"demolish":
				ok = GameCommands.build.request_demolish(p, piece)
				if ok:
					target_piece = null
	if ok or p.mirror:  # 손님은 방장의 답을 기다리지 않고 휘두른다
		p.view_model.play_attack(HAMMER_COOLDOWN)
	return ok


# ---------------------------------------------------------------- 입력

## 메뉴가 열려 있는 동안의 입력은 화면의 다른 것보다 먼저 받아 모두 메뉴에 쓴다(시점·공격·일시정지로 새지 않게).
func _input(event: InputEvent) -> void:
	var p := player()
	if not menu_open() or p == null or not p.use_device_input:
		return
	if p.stats.dead:
		menu.close()
		return
	var used := true
	if event is InputEventMouseMotion:
		menu.move_pointer((event as InputEventMouseMotion).screen_relative)
	elif event.is_action_pressed("attack"):
		menu.choose()
	elif event.is_action_released("build_menu"):
		if _menu_held and _menu_time >= HOLD_SEC and not menu.choose():
			menu.close()
		_menu_held = false
	elif event.is_action_pressed("build_menu") or event.is_action_pressed("release_mouse") or event.is_action_pressed("ui_cancel") or event.is_action_pressed("toggle_build") or event.is_action_pressed("toggle_hammer"):
		menu.close()
	elif mode == Mode.PLAN and (event.is_action_pressed("build_category") or event.is_action_pressed("build_next") or event.is_action_pressed("build_prev")):
		set_category(category + 1)
		_open_plan_menu("")
	elif mode == Mode.BRUSH and (event.is_action_pressed("build_category") or event.is_action_pressed("build_next") or event.is_action_pressed("build_prev")):
		if brush_finishes or not _finishes_of(_menu_piece).is_empty():
			brush_finishes = not brush_finishes
			_open_brush_menu()
	else:
		# 걷기·저장 같은 나머지 키는 그대로 둔다. 도구를 바꾸는 창 열기는 메뉴부터 닫는다
		used = event is InputEventMouseButton
		if event.is_action_pressed("toggle_inventory") or event.is_action_pressed("toggle_crafting"):
			menu.close()
	if used:
		get_viewport().set_input_as_handled()


func _unhandled_input(event: InputEvent) -> void:
	var p := player()
	if p == null or not p.use_device_input or p.stats.dead or p.ui_blocking:
		return
	var handled := true
	if event.is_action_pressed("toggle_build"):
		if event is InputEventJoypadButton:
			next_tool()
		else:
			toggle_tool("plan")
	elif event.is_action_pressed("toggle_hammer"):
		toggle_tool("hammer")
	elif not active:
		handled = false
	elif event.is_action_pressed("build_menu") and Player.pointer_ok(event):
		_menu_held = open_menu()
		_menu_time = 0.0
	elif mode == Mode.PLAN:
		handled = _plan_input(event)
	elif mode == Mode.BRUSH:
		handled = _brush_input(event)
	else:
		handled = _hammer_input(event)
	if handled:
		get_viewport().set_input_as_handled()


func _plan_input(event: InputEvent) -> bool:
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
			rot_steps = (rot_steps + 1) % 12
	elif event.is_action_pressed("attack") and Player.pointer_ok(event):
		place_now()
	else:
		return false
	return true


func _hammer_input(event: InputEvent) -> bool:
	if event.is_action_pressed("attack") and Player.pointer_ok(event):
		hammer_hit()
	elif event.is_action_pressed("upgrade_piece"):
		if target_piece != null:
			_hammer_action("tier:" + StructureDB.next_tier(target_piece.type, target_piece.tier), target_piece)
	elif event.is_action_pressed("repair_piece"):
		if target_piece != null:
			_hammer_action("repair", target_piece)
	elif event.is_action_pressed("rotate_piece"):
		if target_piece != null:
			_hammer_action("rotate", target_piece)
	elif event.is_action_pressed("demolish_piece"):
		if target_link > 0:
			GameCommands.machines.request_unlink(player(), target_link)
			target_link = 0
		elif target_piece != null:
			_hammer_action("demolish", target_piece)
	else:
		return false
	return true


## 망치질: 휘두르고, 바라보는 부품이 다쳤으면 고친다.
func hammer_hit() -> bool:
	if _hammer_wait > 0.0:
		return false
	_hammer_wait = HAMMER_COOLDOWN
	player().view_model.play_attack(HAMMER_COOLDOWN)
	player().hear("swing")
	if target_piece == null or not is_instance_valid(target_piece):
		return false
	return GameCommands.build.request_repair(player(), target_piece)


func _process(delta: float) -> void:
	_hammer_wait = maxf(0.0, _hammer_wait - delta)
	if not menu_open():
		return
	_menu_time += delta
	var p := player()
	if p.use_device_input:
		menu.point_direction(Input.get_vector("look_left", "look_right", "look_up", "look_down"))


# ---------------------------------------------------------------- 놓기

## 지금 바라보는 곳에 선택한 부품을 놓는다(컨베이어는 출발·도착 기계 고르기).
func place_now() -> Dictionary:
	var p := player()
	var aim := aim_hit()
	if selected_type() == StructureDB.CONVEYOR:
		return _conveyor_click(p, aim)
	if p.mirror and not lock_reason(selected_type()).is_empty():
		p.tell(L.t("연구 필요: ") + lock_reason(selected_type()))
		return {"ok": false, "reason": L.t("연구 필요")}
	var res := GameCommands.build.request_place(p, selected_type(), aim, rot_steps)
	if not res["ok"] and str(res["reason"]) == L.t("연구 필요"):
		player().tell(L.t("연구 필요: ") + lock_reason(selected_type()))
	return res


func _conveyor_click(p: Player, aim: Dictionary) -> Dictionary:
	var target := _machine_at(aim)
	if link_from == null or not is_instance_valid(link_from):
		link_from = null
		if target == null:
			player().tell(L.t("출발 기계를 바라보세요"))
			return {"ok": false, "reason": L.t("출발 기계를 바라보세요")}
		var fs := _factory()
		var m: FactorySim.Machine = fs.sim.get_machine(target.piece_id) if fs != null else null
		if m == null or not fs.sim.can_offer(m):
			var why := L.t("%s에서는 꺼낼 것이 없습니다") % target.display_name()
			player().tell(why)
			return {"ok": false, "reason": why}
		link_from = target
		player().tell(L.t("출발: %s → 도착 기계를 바라보고 좌클릭 (%s 취소)") % [target.display_name(), _k("rotate_piece")])
		return {"ok": true, "reason": "", "started": true}
	var fits: bool = p.mirror and _factory().evaluate_link(link_from, target)["ok"]
	var res := GameCommands.machines.request_link(p, link_from, target)
	if res["ok"] or fits:
		link_from = null
	return res


func _machine_at(aim: Dictionary) -> StructurePiece:
	var col: Object = aim.get("collider")
	if col is StructurePiece and (col as StructurePiece).is_machine():
		return col
	return null


func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _buildings() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


## 카메라 시선 레이캐스트(지형·건물·구조물). 맞은 것이 없어도 시선(from, dir)은 담는다.
func aim_hit(mask := AIM_MASK) -> Dictionary:
	var p := player()
	return look(p, p.get_eye_position(), p.get_aim_direction(), mask).merged({"stand": p.global_position, "yaw": p.rotation.y})


static func look(p: Player, from: Vector3, dir: Vector3, mask := AIM_MASK) -> Dictionary:
	var q := PhysicsRayQueryParameters3D.create(from, from + dir * REACH, mask, [p.get_rid()])
	var out := p.get_world_3d().direct_space_state.intersect_ray(q)
	out["from"] = from
	out["dir"] = dir
	return out


func _physics_process(_delta: float) -> void:
	if not active:
		return
	var p := player()
	var bs := _buildings()
	if bs == null or p.stats.dead:
		_ghost.visible = false
		return
	if menu_open():
		return  # 고르는 동안에는 대상과 미리보기를 그대로 둔다
	var tcol: Object = aim_hit(TARGET_MASK).get("collider")
	target_link = (tcol as ConveyorBody).link_id if tcol is ConveyorBody else 0
	var aim := aim_hit()
	var col: Object = aim.get("collider")
	target_piece = col as StructurePiece if col is StructurePiece and target_link == 0 else null
	if mode != Mode.PLAN:
		_show_target()
		return
	var type := selected_type()
	if type == StructureDB.CONVEYOR:
		_update_conveyor_ghost(aim)
		return
	if type.is_empty():
		_ghost.visible = false
		return
	last_eval = bs.placer.evaluate(type, aim, p.global_position, p.rotation.y, rot_steps)
	var need := lock_reason(type)
	if not need.is_empty():
		last_eval["ok"] = false
		last_eval["reason"] = L.t("연구 필요: ") + need
	var xf: Transform3D = last_eval["xform"]
	if xf == Transform3D.IDENTITY and not last_eval["ok"]:
		_ghost.visible = false
		return
	_update_ghost(type, float(last_eval.get("depth", 1.0)), _mat_ok if last_eval["ok"] else _mat_bad)
	_ghost.global_transform = xf
	_ghost.visible = true


## 망치: 어느 부품을 다루는지 옅게 덧칠한다.
func _show_target() -> void:
	if target_piece == null:
		_ghost.visible = false
		return
	if mode == Mode.BRUSH and (not DecorDB.can_paint(target_piece) or (target_piece.color == brush_color and not brush_area)):
		_ghost.visible = false  # 이미 칠했으면 결과가 그대로 보이게
		return
	var tint := Color(1.0, 0.85, 0.45, 0.16)
	if mode == Mode.BRUSH:
		tint = Color(DecorDB.color(brush_color), 0.4) if not brush_color.is_empty() else Color(1, 1, 1, 0.16)
	_mat_target.albedo_color = tint
	_update_ghost(target_piece.type, target_piece.depth, _mat_target, 1.015, target_piece.tier, target_piece.roof_sides if target_piece.is_outer() else 3)
	_ghost.global_transform = target_piece.global_transform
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
	var key := "%s|%.1f" % [StructureDB.CONVEYOR, a.distance_to(b)]
	if key != _ghost_key:
		var mesh := BoxMesh.new()
		mesh.size = Vector3(ConveyorView.WIDTH, ConveyorView.THICK, maxf(a.distance_to(b), 0.1))
		_ghost_mesh.mesh = mesh
		_ghost_mesh.scale = Vector3.ONE
		_ghost_key = key
	_ghost_mesh.material_override = _mat_ok if last_eval["ok"] else _mat_bad
	_ghost.global_transform = Transform3D(ConveyorView._basis_along(b - a), (a + b) * 0.5)
	_ghost.visible = true


func _update_ghost(type: String, depth: float, mat: Material, grow := 1.004, tier := "wood", sides := 3) -> void:
	var cls := StructureDB.piece_class(type)
	var d := snappedf(depth, 0.05) if cls == "foundation" else 1.0
	if cls == "wire" and sides == 3:  # 미리보기: 겨눈 담의 종류에 맞는 폭과 높이
		sides = _wire_host()
	var key := "%s|%.2f|%s|%d" % [type, d, tier, sides if cls == "wire" else 0]
	if key != _ghost_key:
		_ghost_mesh.mesh = PieceShapes.mesh_of(StructureDB.solids(type, d, sides if cls in ["roof", "wire"] else 0, tier))
		_ghost_key = key
	_ghost_mesh.scale = Vector3.ONE * grow
	_ghost_mesh.material_override = mat


func _wire_host() -> int:
	var host := target_piece
	if host == null or StructureDB.piece_class(host.type) != "outer":
		return 0
	return (2 if host.is_outer_gate() else 0) + (1 if host.tier == "stone" else 0)


# ---------------------------------------------------------------- 안내

## 안내 문구용 키 이름(설정에서 바꾼 키 반영).
static func _k(action: String) -> String:
	return InputSetup.first_key(action)


## 메뉴 항목이 기술로 잠겼으면 필요한 기술 이름, 아니면 "".
func lock_reason(type: String) -> String:
	var p := player()
	if p == null:
		return ""
	return p.tech.lock_reason("machines" if StructureDB.machine_menu.has(type) else "pieces", type)


func _piece_line(piece: StructurePiece) -> String:
	var line := L.t("%s 내구도 %d/%d") % [piece.display_name(), roundi(piece.hp), roundi(piece.max_hp())]
	if not piece.is_machine():
		line += L.t(" · 안정도 %d%%") % roundi(piece.stability * 100.0)
	return line


## HUD용 요약 문장들.
func status_lines() -> PackedStringArray:
	if mode == Mode.HAMMER:
		return _hammer_lines()
	if mode == Mode.BRUSH:
		return _brush_lines()
	var out: PackedStringArray = []
	var p := player()
	var type := selected_type()
	var lock := lock_reason(type)
	var head := "%s · %s%s" % [L.t(CATEGORY_NAMES[category]), StructureDB.piece_name(type), L.t("(잠김)") if not lock.is_empty() else ""]
	if type == StructureDB.CONVEYOR:
		var line := ""
		if link_from != null and is_instance_valid(link_from):
			line += L.t("%s에서 → ") % link_from.display_name()
			if last_eval.has("cost") and not (last_eval["cost"] as Dictionary).is_empty():
				line += "%.1fm, %s · " % [float(last_eval.get("length", 0.0)), have_text(p, last_eval["cost"])]
			line += L.t("연결 가능") if last_eval.get("ok", false) else str(last_eval.get("reason", ""))
		else:
			line += L.t("출발 기계(채굴기·제작기·보관함)를 바라보고 좌클릭")
		out.append("%s · %s" % [head, line])
	elif not type.is_empty():
		var c := StructureDB.cost(type, StructureDB.first_tier(type))
		out.append("%s · %s" % [head, have_text(p, c)])
		if last_eval.get("ok", false):
			var st := L.t("놓을 수 있음")
			if not StructureDB.machine_menu.has(type) and not StructureDB.outer_menu.has(type):
				st += L.t(" · 안정도 %d%%") % roundi(float(last_eval.get("stability", 1.0)) * 100.0)
			out.append(st)
		else:
			out.append(str(last_eval.get("reason", "")))
	if target_piece != null and is_instance_valid(target_piece):
		out.append(_piece_line(target_piece))
	out.append(L.t("좌클릭 놓기 · 우클릭 부품 고르기 · 휠 앞뒤 부품 · %s 회전 · %s 목록 바꾸기 · %s 넣기") % [_k("rotate_piece"), _k("build_category"), _k("toggle_build")])
	return out


func _hammer_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	var bs := _buildings()
	if target_link > 0:
		out.append(L.t("컨베이어 · %s 철거") % _k("demolish_piece"))
	elif target_piece != null and is_instance_valid(target_piece) and bs != null:
		out.append(_piece_line(target_piece))
		var line: PackedStringArray = []
		var up := bs.upgrade_cost(target_piece)
		if not up.is_empty():
			line.append(L.t("%s %s 강화(%s)") % [_k("upgrade_piece"), StructureDB.tier_name(StructureDB.next_tier(target_piece.type, target_piece.tier)), StructureDB.cost_text(up)])
		var rep := bs.repair_cost(target_piece)
		if not rep.is_empty():
			line.append(L.t("좌클릭 수리(%s)") % StructureDB.cost_text(rep))
		line.append(L.t("%s 철거") % _k("demolish_piece"))
		out.append(" · ".join(line))
	else:
		out.append(L.t("건축물을 바라보세요"))
	out.append(L.t("우클릭 강화·회전·철거 메뉴 · %s 넣기") % _k("toggle_hammer"))
	return out


static func have_text(p: Player, c: Dictionary) -> String:
	var have: PackedStringArray = []
	for k: String in c:
		have.append("%s %d/%d" % [ItemDB.get_display_name(k), p.inventory.count_item(k), c[k]])
	return ", ".join(have)
