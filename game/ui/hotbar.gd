## 화면 아래 가운데 빠른 칸 6개: 인벤토리 첫 줄을 그대로 보여 준다. 숫자 1~6·마우스 휠(게임패드 LB·RB)로 고른다.
class_name Hotbar
extends HBoxContainer

const CELL := 62
const COLOR_BG := Color(0.2, 0.19, 0.18, 0.5)
const COLOR_EDGE := Color(0.5, 0.49, 0.46, 0.18)
const COLOR_ACTIVE := Color("e8b04a")

var _cells: Array[Dictionary] = []


func _init() -> void:
	name = "Hotbar"
	add_theme_constant_override("separation", 5)
	alignment = BoxContainer.ALIGNMENT_CENTER
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	for i in Inventory.HOTBAR_SLOTS:
		_cells.append(_make_cell(i))


func _make_cell(i: int) -> Dictionary:
	var panel := Panel.new()
	panel.custom_minimum_size = Vector2(CELL, CELL)
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var box := StyleBoxFlat.new()
	box.bg_color = COLOR_BG
	box.border_color = COLOR_EDGE
	box.set_border_width_all(2)
	box.set_corner_radius_all(2)
	panel.add_theme_stylebox_override("panel", box)
	add_child(panel)
	var icon := TextureRect.new()
	icon.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	icon.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	icon.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT, Control.PRESET_MODE_MINSIZE, 6)
	icon.mouse_filter = Control.MOUSE_FILTER_IGNORE
	panel.add_child(icon)
	var num := _text(panel, 12, HORIZONTAL_ALIGNMENT_LEFT, Rect2(5, 1, 20, 16))
	num.text = str(i + 1)
	num.modulate.a = 0.75
	var count := _text(panel, 14, HORIZONTAL_ALIGNMENT_RIGHT, Rect2(4, CELL - 21, CELL - 9, 18))
	var wear := ColorRect.new()
	wear.position = Vector2(5, CELL - 7)
	wear.size = Vector2(CELL - 10, 3)
	wear.mouse_filter = Control.MOUSE_FILTER_IGNORE
	panel.add_child(wear)
	return {"panel": panel, "box": box, "icon": icon, "count": count, "wear": wear}


static func _text(parent: Control, size_: int, align: HorizontalAlignment, rect: Rect2) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", size_)
	l.add_theme_constant_override("outline_size", 4)
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.8))
	l.horizontal_alignment = align
	l.position = rect.position
	l.size = rect.size
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l


func refresh(inv: Inventory, equipped_id: String) -> void:
	var active := inv.first_slot_of(equipped_id) if inv != null and not equipped_id.is_empty() else -1
	for i in _cells.size():
		var c := _cells[i]
		var s: Variant = inv.get_slot(i) if inv != null else null
		(c["icon"] as TextureRect).texture = ItemDB.get_icon(s["id"]) if s != null else null
		(c["count"] as Label).text = str(s["count"]) if s != null and int(s["count"]) > 1 else ""
		var wear: ColorRect = c["wear"]
		var dur := inv.get_durability(i) if s != null else -1
		wear.visible = dur >= 0
		if dur >= 0:
			var ratio := float(dur) / maxi(1, ItemDB.get_max_durability(s["id"]))
			wear.size.x = maxf(2.0, (CELL - 10) * ratio)
			wear.color = Color("d9534f").lerp(Color("7fbf5f"), clampf(ratio * 1.4 - 0.2, 0.0, 1.0))
		(c["box"] as StyleBoxFlat).border_color = COLOR_ACTIVE if i == active else COLOR_EDGE


## 이 자리(빠른 칸 안의 좌표)에 있는 칸 번호. 없으면 -1.
func slot_at(at: Vector2) -> int:
	for i in _cells.size():
		var c: Panel = _cells[i]["panel"]
		if Rect2(c.position, c.size).has_point(at):
			return i
	return -1


## 칸마다 "아이템 id x개수"(빈칸 "-"), 들고 있는 칸은 앞에 *(시험용).
func lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for c in _cells:
		var on := (c["box"] as StyleBoxFlat).border_color == COLOR_ACTIVE
		var tex := (c["icon"] as TextureRect).texture
		out.append(("*" if on else "") + ("-" if tex == null else "item" + (c["count"] as Label).text))
	return out
