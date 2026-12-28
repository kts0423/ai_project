## 가방 창과 입은 것 창: 칸 목록·끌어 옮기기·나누기·쓰기·버리기.
class_name HudBag
extends RefCounted

var hud: Hud

var inv_panel: PanelContainer
var inv_list: ItemList
var _inv_detail: Label
var _use_button: Button
var _drop_button: Button
var _split_button: Button
var _parts_row := GunPartsRow.new()
var inv_hint := Label.new()
var outside := Control.new()  # 가방 창 밖: 여기로 끌어다 놓으면 버린다
var gear_panel := GearPanel.new()
## 인벤토리 칸 그림(테두리 + 아이콘) 캐시: 아이템 id("" = 빈 칸) -> ImageTexture
var _slot_tex: Dictionary = {}
const INV_COLUMNS := 6
const SLOT_PX := 56
var last_inventory: Inventory


func _init(h: Hud) -> void:
	hud = h


## 가방 창과 입은 것 창.
func build_bag(root: Control) -> void:
	inv_panel = PanelContainer.new()
	inv_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	inv_panel.name = "InventoryPanel"
	Hud.place(inv_panel, Vector2(0.5, 0.5), Hud.BAG_RECT)
	inv_panel.visible = false
	root.add_child(inv_panel)
	var vb := VBoxContainer.new()
	inv_panel.add_child(vb)
	var title := Label.new()
	title.name = "InventoryTitle"
	L.set_text(title, "인벤토리")
	title.add_theme_font_size_override("font_size", 20)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var head := HBoxContainer.new()
	vb.add_child(head)
	head.add_child(title)
	var sort := Button.new()
	sort.name = "SortBag"
	L.set_text(sort, "가방 정리")
	sort.focus_mode = Control.FOCUS_NONE
	sort.pressed.connect(func() -> void:
		if hud.player() != null:
			Sfx.play_ui("ui_click")
			inv_list.deselect_all()
			GameCommands.items.request_sort_bag(hud.player()))
	head.add_child(sort)
	# 칸 격자(6열): 칸마다 아이콘과 개수, 고른 칸의 이름은 아래 줄에
	inv_list = ItemList.new()
	inv_list.name = "Slots"
	inv_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	inv_list.max_columns = INV_COLUMNS
	inv_list.same_column_width = true
	inv_list.fixed_column_width = SLOT_PX + 6
	inv_list.icon_mode = ItemList.ICON_MODE_TOP
	inv_list.fixed_icon_size = Vector2i(SLOT_PX, SLOT_PX)
	inv_list.max_text_lines = 1
	inv_list.add_theme_font_size_override("font_size", 14)
	inv_list.allow_search = false  # 숫자 키는 빠른 칸으로 옮기기에 쓴다
	inv_list.allow_rmb_select = true
	inv_list.item_clicked.connect(func(_i: int, _at: Vector2, button: int) -> void:
		if button == MOUSE_BUTTON_RIGHT:
			gear_panel.list.deselect_all()
			_refresh_inv_detail()
			ask_split())
	inv_list.item_activated.connect(_on_inventory_activated)
	inv_list.item_selected.connect(func(_i: int) -> void:
		gear_panel.list.deselect_all()
		_refresh_inv_detail())
	vb.add_child(inv_list)
	_inv_detail = Label.new()
	_inv_detail.name = "SlotDetail"
	_inv_detail.add_theme_font_size_override("font_size", 17)
	_inv_detail.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_inv_detail.custom_minimum_size.y = 72  # 줄 수가 바뀌어도 칸이 움직이지 않게
	vb.add_child(_inv_detail)
	var acts := HBoxContainer.new()
	acts.add_theme_constant_override("separation", 8)
	vb.add_child(acts)
	_use_button = UiTheme.button("사용", func() -> void: _use_selected(), "PrimaryButton", Vector2(110, 34))
	_drop_button = UiTheme.button("버리기", func() -> void: drop_selected(), "", Vector2(110, 34))
	_split_button = UiTheme.button("나누기", ask_split, "", Vector2(110, 34))
	for b: Button in [_use_button, _drop_button, _split_button]:
		b.focus_mode = Control.FOCUS_NONE
		acts.add_child(b)
	acts.add_child(_parts_row)
	refresh_hint()
	inv_hint.add_theme_font_size_override("font_size", 14)
	inv_hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vb.add_child(inv_hint)

	inv_list.set_drag_forwarding(_drag_from_bag, _can_drop, func(at: Vector2, d: Variant) -> void: _drop_on_slot(d, inv_list.get_item_at_position(at, true)))
	hud.hotbar.set_drag_forwarding(Callable(), _can_drop, func(at: Vector2, d: Variant) -> void: _drop_on_slot(d, hud.hotbar.slot_at(at)))
	outside.set_drag_forwarding(Callable(), _can_drop, func(_at: Vector2, d: Variant) -> void: _throw_out(int(d["slot"]), int(d.get("qty", -1))))
	gear_panel.set_drag_forwarding(Callable(), _can_drop, _wear_dropped)
	gear_panel.list.set_drag_forwarding(Callable(), _can_drop, _wear_dropped)

	Hud.place(gear_panel, Vector2(0.5, 0.5), Hud.GEAR_RECT)
	gear_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	gear_panel.visible = false
	root.add_child(gear_panel)
	gear_panel.take_off_requested.connect(_on_take_off)
	gear_panel.slot_selected.connect(func() -> void:  # 두 목록 가운데 한쪽만 골라진 상태로
		inv_list.deselect_all()
		_refresh_inv_detail())
	inv_list.focus_neighbor_left = inv_list.get_path_to(gear_panel.list)
	gear_panel.list.focus_neighbor_right = gear_panel.list.get_path_to(inv_list)


func _on_inventory_activated(index: int) -> void:
	var p := hud.player()
	if p != null:
		GameCommands.items.request_use_slot(p, index)
		refresh_inventory()


func refresh_hint() -> void:
	if InputSetup.on_pad:
		L.set_text(inv_hint, "A: 쓰기 · X: 버리기 · Y: 나누기 · LB/RB: 빠른 칸(첫 줄)으로 옮기기")
	else:
		L.set_text(inv_hint, "더블클릭/Enter: 쓰기 · 끌어서 옮기기, 창 밖으로 끌면 버리기 · Shift를 누르고 끌면 절반만 · 우클릭: 나누기 · 숫자 1~6: 빠른 칸(첫 줄)으로")


## 인벤토리 창에서 숫자 키: 고른 칸의 물건을 그 번호의 빠른 칸으로 옮긴다(있던 것과 맞바꿈). 패드는 LB·RB로 빠른 칸을 하나씩 옮긴다.
func move_to_hotbar(event: InputEvent) -> bool:
	if event is InputEventJoypadButton:
		var by := int(event.is_action_pressed("build_next")) - int(event.is_action_pressed("build_prev"))
		if by == 0 or inv_list.get_selected_items().is_empty():
			return by != 0
		var from := inv_list.get_selected_items()[0]
		var to := posmod(from + by, Inventory.HOTBAR_SLOTS) if from < Inventory.HOTBAR_SLOTS else (0 if by > 0 else Inventory.HOTBAR_SLOTS - 1)
		if GameCommands.items.request_move_slot(hud.player(), from, to):
			inv_list.select(to)
			_refresh_inv_detail()
		return true
	for i in Inventory.HOTBAR_SLOTS:
		if not event.is_action_pressed("hotbar_%d" % (i + 1)):
			continue
		var sel := inv_list.get_selected_items()
		if not sel.is_empty() and GameCommands.items.request_move_slot(hud.player(), sel[0], i):
			inv_list.select(i)
			_refresh_inv_detail()
		return true
	return false


func _use_selected() -> void:
	var worn := gear_panel.selected_slot()
	var sel := inv_list.get_selected_items()
	if not worn.is_empty():
		_on_take_off(worn)
	elif not sel.is_empty():
		_on_inventory_activated(sel[0])


## 가방 칸 끌기 시작: 물건 그림이 따라다닌다.
func _drag_from_bag(at: Vector2) -> Variant:
	var slot := inv_list.get_item_at_position(at, true)
	var s: Variant = last_inventory.get_slot(slot) if slot >= 0 and last_inventory != null else null
	if s == null:
		return null
	var pic := TextureRect.new()
	pic.texture = ItemDB.get_icon(s["id"])
	pic.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	pic.size = Vector2(48, 48)
	pic.modulate.a = 0.85
	inv_list.set_drag_preview(pic)
	var half := Input.is_key_pressed(KEY_SHIFT) and int(s["count"]) > 1
	return {"slot": slot, "id": s["id"], "qty": ceili(int(s["count"]) * 0.5) if half else -1}


func _can_drop(_at: Vector2, d: Variant) -> bool:
	return typeof(d) == TYPE_DICTIONARY and d.has("slot")


## 끄는 사이에 그 칸의 물건이 바뀌었으면(다 써 버림 등) 아무것도 안 한다.
func _still_there(d: Dictionary) -> bool:
	var s: Variant = last_inventory.get_slot(int(d["slot"])) if last_inventory != null else null
	return s != null and s["id"] == d["id"]


func _drop_on_slot(d: Dictionary, to: int) -> void:
	if to < 0 or not _still_there(d):
		return
	var there: Variant = last_inventory.get_slot(to)
	if there != null and GunKit.fits(there["id"], d["id"]):  # 부착물을 총 위에 끌어 놓으면 단다
		GameCommands.combat.request_fit(hud.player(), there["id"], d["id"])
		inv_list.select(to)
		_refresh_inv_detail()
		return
	var qty := int(d.get("qty", -1))
	if GameCommands.items.request_split_slot(hud.player(), int(d["slot"]), qty, to) >= 0 if qty > 0 else GameCommands.items.request_move_slot(hud.player(), int(d["slot"]), to):
		Sfx.play_ui("ui_click", -6.0)
		inv_list.select(to)
		_refresh_inv_detail()


func _wear_dropped(_at: Vector2, d: Dictionary) -> void:
	if _still_there(d) and not ItemDB.get_wear(d["id"]).is_empty():
		_on_inventory_activated(int(d["slot"]))


func _throw_out(slot: int, qty := -1) -> void:
	if hud.player() != null:
		GameCommands.items.request_drop(hud.player(), slot, qty)


## 고른 묶음을 몇 개로 나눌지 묻는다. 그 수만큼 빈칸으로 떼거나 버린다.
func ask_split() -> void:
	var sel := inv_list.get_selected_items()
	var s: Variant = last_inventory.get_slot(sel[0]) if not sel.is_empty() and last_inventory != null else null
	if s == null or int(s["count"]) < 2:
		return
	var from := {"slot": sel[0], "id": s["id"]}
	AmountBox.ask(hud.canvas, L.t("%s 나누기") % ItemDB.get_display_name(s["id"]), ItemDB.get_icon(s["id"]), int(s["count"]) - 1, ceili(int(s["count"]) * 0.5), [
		["빈칸으로 나누기", func(n: int) -> void:
			var at := GameCommands.items.request_split_slot(hud.player(), from["slot"], n) if _still_there(from) else -1
			if at >= 0:
				inv_list.select(at)
				_refresh_inv_detail(), "PrimaryButton"],
		["이만큼 버리기", func(n: int) -> void:
			if _still_there(from):
				_throw_out(from["slot"], n)]])


## 인벤토리 창에서 버리기 키: 고른 칸을 통째로(one = 하나만) 앞에 던져 버린다.
func drop_selected(one := false) -> void:
	var sel := inv_list.get_selected_items()
	if not sel.is_empty() and hud.player() != null:
		GameCommands.items.request_drop(hud.player(), sel[0], 1 if one else -1)
		_refresh_inv_detail()


## 칸마다 "번호. 이름  x개수"(빈 칸 "-"): 칸 아이콘의 말풍선 글과 같다(시험·도구용).
func get_inventory_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in inv_list.item_count:
		var tip := inv_list.get_item_tooltip(i) if inv_list.is_item_tooltip_enabled(i) else ""
		out.append("%2d.  %s" % [i + 1, tip if not tip.is_empty() else "-"])
	return out


func refresh_inventory() -> void:
	var keep := inv_list.get_selected_items()
	inv_list.clear()
	if last_inventory == null:
		var p := Players.me()
		if p != null:
			last_inventory = p.inventory
	if last_inventory == null:
		return
	for i in last_inventory.slot_count:
		var s: Variant = last_inventory.get_slot(i)
		if s == null:
			inv_list.add_item("", slot_texture(""))
			inv_list.set_item_tooltip_enabled(i, false)
		else:
			var n: int = s["count"]
			var dur := last_inventory.get_durability(i)
			if dur >= 0 and not WornGear.is_pack(s["id"]):  # 무기·도구: 칸에 남은 내구도(%)
				var pct := roundi(100.0 * dur / maxi(1, ItemDB.get_max_durability(s["id"])))
				inv_list.add_item("%d%%" % pct, slot_texture(s["id"]))
				inv_list.set_item_tooltip(i, L.t("%s  x%d  내구도 %d/%d") % [ItemDB.get_display_name(s["id"]), n, dur, ItemDB.get_max_durability(s["id"])])
			else:
				inv_list.add_item("x%d" % n if n > 1 else " ", slot_texture(s["id"]))
				inv_list.set_item_tooltip(i, "%s  x%d" % [ItemDB.get_display_name(s["id"]), n])
	for i in mini(Inventory.HOTBAR_SLOTS, inv_list.item_count):
		inv_list.set_item_custom_bg_color(i, Color(0.91, 0.69, 0.29, 0.16))  # 빠른 칸 줄
	if not keep.is_empty() and keep[0] < inv_list.item_count:
		inv_list.select(keep[0])
	_refresh_inv_detail()


func refresh_gear() -> void:
	var p := hud.player() as Player
	if hud.inventory_open and p != null:
		gear_panel.refresh(p.gear, slot_texture)
		_refresh_inv_detail()


## 입은 것을 벗어 인벤토리로.
func _on_take_off(slot: String) -> void:
	if hud.player() != null:
		GameCommands.items.request_take_off(hud.player(), slot)
		refresh_gear()


## 고른 칸의 이름·개수와 하는 일(아래 줄), 쓰기·버리기 단추.
func _refresh_inv_detail() -> void:
	var worn := gear_panel.selected_slot()
	var worn_id := ""
	if not worn.is_empty() and hud.player() is Player:
		worn_id = (hud.player() as Player).gear.worn_id(worn)
	var sel := inv_list.get_selected_items()
	var s: Variant = last_inventory.get_slot(sel[0]) if worn.is_empty() and not sel.is_empty() and last_inventory != null else null
	_drop_button.disabled = s == null
	_split_button.disabled = s == null or int(s["count"]) < 2
	_split_button.text = "%s (%s)" % [L.t("나누기"), InputSetup.first_key("reload")]
	_drop_button.text = "%s (%s)" % [L.t("버리기"), "X" if InputSetup.on_pad else InputSetup.first_key("drop_item")]
	_use_button.disabled = worn_id.is_empty() and (s == null or not _usable(s["id"]))
	_use_button.text = L.t("벗기") if not worn_id.is_empty() else _use_word(s["id"] if s != null else "")
	_parts_row.show_for(hud.player() as Player, str(s["id"]) if s != null and worn_id.is_empty() else "")
	if not worn_id.is_empty():
		_inv_detail.text = "%s\n%s" % [ItemDB.get_display_name(worn_id) + L.t("  내구도 %d/%d") % [int((hud.player() as Player).gear.get_worn(worn)["dur"]), ItemDB.get_max_durability(worn_id)], WornGear.describe(worn_id)]
		return
	if s == null:
		_inv_detail.text = ""
		return
	var id: String = s["id"]
	_inv_detail.text = "%s  x%d" % [ItemDB.get_display_name(id), s["count"]]
	if s.has("dur"):
		_inv_detail.text += L.t("  내구도 %d/%d") % [int(s["dur"]), ItemDB.get_max_durability(id)]
	var facts := L.t("읽으면(더블클릭) 숨긴 물건의 자리가 지도에 표시됩니다") if id == ItemCommands.STASH_NOTE else ItemFacts.describe(id, (hud.player() as Player).arms.kit.stats(id) if hud.player() is Player else {})
	if not facts.is_empty():
		_inv_detail.text += "\n" + facts


static func _usable(id: String) -> bool:
	return ItemDB.is_handy(id) or not ItemDB.get_wear(id).is_empty() or not ItemDB.get_part(id).is_empty() or not BlueprintDB.recipe_of(id).is_empty() or not VehicleDB.boat_of_item(id).is_empty() or not VehicleDB.heli_of_item(id).is_empty() \
		or id in [ItemCommands.STASH_NOTE, ItemCommands.BOTTLE_LETTER, DecorDB.PAINT_CAN, Flashlight.ITEM]


static func _use_word(id: String) -> String:
	if not ItemDB.get_wear(id).is_empty():
		return L.t("입기")
	if not ItemDB.get_part(id).is_empty():
		return L.t("총에 달기")
	return L.t("손에 들기") if not id.is_empty() and GameCommands.items.can_equip(id) else L.t("사용")


## 인벤토리 칸 그림: 어두운 칸 테두리 위에 아이템 아이콘(없는 아이템은 아이템 색 네모).
func slot_texture(item_id: String) -> Texture2D:
	if _slot_tex.has(item_id):
		return _slot_tex[item_id]
	var img := Image.create(SLOT_PX, SLOT_PX, false, Image.FORMAT_RGBA8)
	img.fill(Color(0.32, 0.34, 0.37, 0.9))
	img.fill_rect(Rect2i(2, 2, SLOT_PX - 4, SLOT_PX - 4), Color(0.1, 0.11, 0.12, 0.9))
	if not item_id.is_empty():
		var icon := ItemDB.get_icon_image(item_id)
		if icon != null:
			var ii := icon.duplicate() as Image  # 원본(공유)을 줄이지 않게 복사
			ii.resize(SLOT_PX - 8, SLOT_PX - 8, Image.INTERPOLATE_LANCZOS)
			img.blend_rect(ii, Rect2i(Vector2i.ZERO, ii.get_size()), Vector2i(4, 4))
		else:
			img.fill_rect(Rect2i(14, 14, SLOT_PX - 28, SLOT_PX - 28), ItemDB.get_color(item_id))
	var tex := ImageTexture.create_from_image(img)
	_slot_tex[item_id] = tex
	return tex
