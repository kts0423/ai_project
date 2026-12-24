## 가방 창 아래: 고른 총의 부착물 자리(총구·조준·탄창). 누르면 달린 것을 떼고, 빈 자리면 가방에 있는 맞는 것을 단다.
class_name GunPartsRow
extends HBoxContainer

const CELL := 40

var gun := ""
var _cells: Dictionary = {}  # 자리 -> Button


func _init() -> void:
	name = "GunParts"
	add_theme_constant_override("separation", 6)
	size_flags_horizontal = Control.SIZE_EXPAND | Control.SIZE_SHRINK_END
	for slot: String in GunKit.SLOTS:
		var b := Button.new()
		b.name = slot.capitalize()
		b.custom_minimum_size = Vector2(CELL, CELL)
		b.expand_icon = true
		b.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
		b.focus_mode = Control.FOCUS_NONE
		for look: String in ["normal", "hover", "pressed", "disabled"]:  # 작은 칸에 그림이 꽉 차게
			var box := StyleBoxFlat.new()
			box.bg_color = Color(0.1, 0.11, 0.12, 0.9) if look != "hover" else Color(0.2, 0.21, 0.23, 0.95)
			box.border_color = Color(0.32, 0.34, 0.37, 0.9) if look != "hover" else UiTheme.ACCENT
			box.set_border_width_all(2)
			box.set_content_margin_all(4)
			b.add_theme_stylebox_override(look, box)
		b.add_theme_font_size_override("font_size", 13)
		b.pressed.connect(_press.bind(slot))
		add_child(b)
		_cells[slot] = b
	visible = false


## 고른 칸이 총이면 자리를 보인다(부착물을 달 수 없는 것이면 숨김).
func show_for(p: Player, item: String) -> void:
	var slots := GunKit.slots_for(item) if p != null else []
	gun = item if not slots.is_empty() else ""
	visible = not gun.is_empty()
	for slot: String in _cells:
		var b: Button = _cells[slot]
		b.visible = slots.has(slot)
		if not b.visible:
			continue
		var on := p.arms.kit.get_part(gun, slot)
		var ready_part := _in_bag(p, slot)
		b.icon = ItemDB.get_icon(on) if not on.is_empty() else null
		b.text = "" if not on.is_empty() else L.t(GunKit.SLOT_NAMES[slot])
		b.disabled = on.is_empty() and ready_part.is_empty()
		if not on.is_empty():
			b.tooltip_text = L.t("%s (누르면 뗌)") % ItemDB.get_display_name(on)
		elif not ready_part.is_empty():
			b.tooltip_text = L.t("%s 달기") % ItemDB.get_display_name(ready_part)
		else:
			b.tooltip_text = L.t("이 자리에 달 부착물이 가방에 없음")


func _in_bag(p: Player, slot: String) -> String:
	for part: String in ItemDB.get_gun(gun).get("parts", {}):
		if GunKit.slot_of(part) == slot and p.inventory.count_item(part) > 0:
			return part
	return ""


func _press(slot: String) -> void:
	var p := get_tree().get_first_node_in_group("player") as Player
	if p == null or gun.is_empty():
		return
	if p.arms.kit.get_part(gun, slot).is_empty():
		GameCommands.combat.request_fit(p, gun, _in_bag(p, slot))
	else:
		GameCommands.combat.request_unfit(p, gun, slot)
	show_for(p, gun)
