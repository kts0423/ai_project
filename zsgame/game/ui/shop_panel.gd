## 거래 창: 상인·마을 생존자·자판기가 함께 쓴다. 줄 하나가 교환 하나(받는 물건, 내는 것, 오늘 남은 횟수).
## 누르면 한 번, Shift를 누른 채면 BULK번 바꾼다. 방향키·십자키로 줄을 옮기고 Enter·A로 산다.
class_name ShopPanel
extends PanelContainer

signal trade_requested(index: int, times: int)
signal invite_requested(job: String)

const BULK := 5
const ICON := 44
const COST_ICON := 24
const OK := Color(0.95, 0.95, 0.9)
const OFF := Color(0.55, 0.55, 0.55)
const SHORT := Color(0.9, 0.45, 0.35)

var rows: Array[Button] = []
var actions: Array = []
var _title := Label.new()
var _note := Label.new()
var _wallet := Label.new()
var _box := VBoxContainer.new()
var _scroll := ScrollContainer.new()
var _hint := Label.new()
## 기지로 부르기: 맡길 일을 고르는 단추 셋(일 → Button)과 부를 수 없는 까닭
var invite := VBoxContainer.new()
var invites: Dictionary = {}
var _invite_note := Label.new()
const HINT := "클릭/Enter: 한 번 바꾸기 · Shift와 함께: 5번 · 매일 아침 6시에 다시 채워집니다"


func _init() -> void:
	name = "ShopPanel"
	visible = false
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 8)
	add_child(vb)
	var head := HBoxContainer.new()
	vb.add_child(head)
	_title.add_theme_font_size_override("font_size", 22)
	_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	head.add_child(_title)
	head.add_child(_icon_rect(BlueprintDB.CURRENCY, COST_ICON + 4))
	_wallet.name = "Wallet"
	_wallet.add_theme_font_size_override("font_size", 20)
	_wallet.add_theme_color_override("font_color", Color(1.0, 0.92, 0.6))
	head.add_child(_wallet)
	_note.add_theme_font_size_override("font_size", 16)
	_note.modulate = Color(1, 1, 1, 0.8)
	_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_note.custom_minimum_size.x = 600
	vb.add_child(_note)
	invite.name = "Invite"
	invite.add_theme_constant_override("separation", 4)
	_invite_note.add_theme_font_size_override("font_size", 16)
	invite.add_child(_invite_note)
	var picks := HBoxContainer.new()
	picks.add_theme_constant_override("separation", 6)
	invite.add_child(picks)
	for id: String in SettlerDB.roles():
		var b := Button.new()
		b.icon = SettlerDB.job_icon(id)
		b.expand_icon = true
		b.custom_minimum_size.y = 42
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.add_theme_constant_override("icon_max_width", 30)
		b.pressed.connect(func() -> void: invite_requested.emit(id))
		picks.add_child(b)
		invites[id] = b
	vb.add_child(invite)
	_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_scroll.follow_focus = true
	vb.add_child(_scroll)
	_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_box.add_theme_constant_override("separation", 5)
	_scroll.add_child(_box)
	L.set_text(_hint, HINT)
	_hint.add_theme_font_size_override("font_size", 14)
	_hint.modulate = Color(1, 1, 1, 0.7)
	vb.add_child(_hint)


## 새 상점을 열 때: 첫 줄부터.
func open(info: Dictionary, inv: Inventory) -> void:
	for r in rows:
		r.queue_free()
	rows.clear()
	visible = true
	L.set_text(_hint, str(info.get("hint", HINT)))
	refresh(info, inv)
	_scroll.scroll_vertical = 0
	if not rows.is_empty():
		rows[0].grab_focus()


## 내용만 새로 쓴다(고른 줄은 그대로).
func refresh(info: Dictionary, inv: Inventory) -> void:
	actions = info.get("actions", [])
	_title.text = str(info.get("title", ""))
	_note.text = str(info.get("note", ""))
	_note.visible = not _note.text.is_empty()
	invite.visible = info.has("invite")
	if invite.visible:
		var why := str(info["invite"])
		_invite_note.text = L.t("기지로 부르기: 맡길 일을 고르세요(★ 잘하는 일, 나중에 바꿀 수 있음)") if why == "" else L.t("기지로 부르기: %s") % why
		for id: String in invites:
			var b: Button = invites[id]
			b.disabled = why != ""
			b.text = SettlerDB.job_name(id) + (" ★" if SettlerDB.has_perk(str(info.get("role", "")), id) else "")
			b.tooltip_text = SettlerDB.job_desc(id)
	_wallet.text = str(inv.count_item(BlueprintDB.CURRENCY)) if inv != null else "0"
	while rows.size() < actions.size():
		_add_row(actions[rows.size()])
	for i in rows.size():
		_fill(rows[i], actions[i], inv)


func _add_row(a: Dictionary) -> void:
	var index := rows.size()
	var b := Button.new()
	b.custom_minimum_size.y = ICON + 12
	b.pressed.connect(func() -> void: trade_requested.emit(index, BULK if Input.is_key_pressed(KEY_SHIFT) else 1))
	var hb := HBoxContainer.new()
	hb.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT, Control.PRESET_MODE_MINSIZE, 6)
	hb.add_theme_constant_override("separation", 8)
	hb.mouse_filter = Control.MOUSE_FILTER_IGNORE
	b.add_child(hb)
	var names: PackedStringArray = []
	for item: String in a["get"]:
		hb.add_child(_icon_rect(item, ICON))
		var l := _text(hb, 18)
		names.append("%s  ×%d" % [ItemDB.get_display_name(item), int(a["get"][item])])
		l.text = names[-1] if a["get"].size() == 1 else "×%d" % int(a["get"][item])  # 여럿이면 줄이 넘치지 않게 이름은 도움말로
	b.set_meta("names", ", ".join(names))
	var gap := Control.new()
	gap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	gap.mouse_filter = Control.MOUSE_FILTER_IGNORE
	hb.add_child(gap)
	var costs: Array = []
	for item: String in a["give"]:
		hb.add_child(_icon_rect(item, COST_ICON))
		var l := _text(hb, 17)
		l.text = str(int(a["give"][item])) if item == BlueprintDB.CURRENCY else "%s %d" % [ItemDB.get_display_name(item), int(a["give"][item])]
		costs.append([l, item, int(a["give"][item])])
	var stock := _text(hb, 15)
	stock.custom_minimum_size.x = 118
	stock.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	b.set_meta("costs", costs)
	b.set_meta("stock", stock)
	b.set_meta("row", hb)
	_box.add_child(b)
	rows.append(b)


func _fill(b: Button, a: Dictionary, inv: Inventory) -> void:
	(b.get_meta("row") as Control).modulate = OK if a["ok"] else OFF.lightened(0.25)
	b.tooltip_text = str(a["why"]) if not str(a["why"]).is_empty() or a["get"].size() == 1 else str(b.get_meta("names"))
	for c: Array in b.get_meta("costs"):
		var enough := inv != null and inv.count_item(c[1]) >= int(c[2])
		(c[0] as Label).add_theme_color_override("font_color", OK if enough else SHORT)
	var stock: Label = b.get_meta("stock")
	if a.has("stock_text"):  # 재활용기: 가진 수
		stock.text = str(a["stock_text"])
		return
	stock.text = L.t("%d번 남음") % int(a["left"]) if int(a["left"]) > 0 else L.t("다 팔림")


## 줄이 지금 바꿀 수 있는 것으로 보이는가(시험용).
func row_ok(i: int) -> bool:
	return (rows[i].get_meta("row") as Control).modulate == OK


static func _icon_rect(item: String, px: int) -> TextureRect:
	var t := TextureRect.new()
	t.texture = ItemDB.get_icon(item)
	t.custom_minimum_size = Vector2(px, px)
	t.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	t.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	t.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	t.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return t


static func _text(parent: Node, px: int) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", px)
	l.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l
