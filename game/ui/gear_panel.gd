## 인벤토리 옆 "입은 것" 창: 부위별로 막는 정도를 색으로 보여 주는 몸 그림, 입은 물건(칸마다 하나), 합친 추위·비·걸음.
class_name GearPanel
extends PanelContainer

signal take_off_requested(slot: String)
signal slot_selected

const ICON_PX := 30
const BARE := Color(0.33, 0.35, 0.38)
const COVERED := Color("e8b04a")
const FULL := Color("7fbf5f")
const LOW := Color("ff7f7f")

var list := ItemList.new()
var figure := BodyFigure.new()
var _title := Label.new()
var _sum := Label.new()
var _gear: WornGear


func _init() -> void:
	name = "GearPanel"
	var vb := VBoxContainer.new()
	add_child(vb)
	_title.add_theme_font_size_override("font_size", 20)
	vb.add_child(_title)
	figure.custom_minimum_size = Vector2(0, 178)
	vb.add_child(figure)
	list.name = "Worn"
	list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	list.fixed_icon_size = Vector2i(ICON_PX, ICON_PX)
	list.add_theme_font_size_override("font_size", 14)
	list.allow_search = false
	list.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	list.item_activated.connect(func(i: int) -> void: take_off_requested.emit(WornGear.SLOTS[i]))
	list.item_selected.connect(func(_i: int) -> void: slot_selected.emit())
	vb.add_child(list)
	_sum.name = "GearSum"
	_sum.add_theme_font_size_override("font_size", 14)
	_sum.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vb.add_child(_sum)


## slot_icon(아이템 id) = 칸 그림
func refresh(gear: WornGear, slot_icon: Callable) -> void:
	_gear = gear
	_title.text = L.t("입은 것")
	var keep := list.get_selected_items()
	list.clear()
	for i in WornGear.SLOTS.size():
		var slot := WornGear.SLOTS[i]
		var id := gear.worn_id(slot)
		var part := L.t(WornGear.SLOT_NAMES[slot])
		if id.is_empty():
			list.add_item(L.t("%s: 없음") % part, slot_icon.call(""))
			list.set_item_custom_fg_color(i, Color(0.62, 0.64, 0.67))
			list.set_item_tooltip_enabled(i, false)
			continue
		var c := gear.condition(slot)
		list.add_item("%s: %s" % [part, ItemDB.get_display_name(id)] + ("" if WornGear.is_pack(id) else "  %d%%" % maxi(1, roundi(c * 100.0))), slot_icon.call(id))
		list.set_item_tooltip(i, "%s\n%s" % [ItemDB.get_display_name(id), WornGear.describe(id)])
		if c <= float(gear.cfg["warn_at"]):
			list.set_item_custom_fg_color(i, LOW)
	if not keep.is_empty():
		list.select(keep[0])
	var sum := WornGear.comfort_text(gear.cold_guard(), gear.rain_guard(), gear.speed_multiplier(), gear.heat_guard())
	_sum.text = " · ".join(sum) if not sum.is_empty() else L.t("추위와 비를 막아 주는 옷이 없습니다")
	figure.show_gear(gear)


func selected_slot() -> String:
	var sel := list.get_selected_items()
	return WornGear.SLOTS[sel[0]] if not sel.is_empty() else ""


func lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in list.item_count:
		out.append(list.get_item_text(i))
	out.append(_sum.text)
	return out


## 앞에서 본 몸. 부위마다 좀비 공격을 막는 비율만큼 색이 차고, 옆에 숫자를 적는다.
class BodyFigure extends Control:
	const TOP := 6.0
	## 부위 -> 글을 놓을 쪽(-1 왼쪽, 1 오른쪽)과 높이(그림 기준 0~1)
	const LABELS := {"head": [1, 0.07], "hands": [-1, 0.42], "body": [1, 0.33], "legs": [1, 0.68], "feet": [-1, 0.94]}
	var _shield: Dictionary = {}

	func show_gear(gear: WornGear) -> void:
		for part in WornGear.SLOTS:
			_shield[part] = gear.protection(part, "claw")
		queue_redraw()

	func color_of(part: String) -> Color:
		var p: float = _shield.get(part, 0.0)
		return BARE if p <= 0.0 else COVERED.lerp(FULL, clampf(p / 0.5, 0.0, 1.0))

	func _draw() -> void:
		var h := size.y - TOP * 2.0
		var mid := Vector2(size.x * 0.5, TOP)
		var u := h / 100.0  # 키 100칸
		var skin := color_of("head")
		draw_circle(mid + Vector2(0, 8.5) * u, 7.5 * u, skin)
		_box(mid, Rect2(-2.6, 15, 5.2, 4), u, skin)
		_box(mid, Rect2(-11, 19, 22, 29), u, color_of("body"), 4.0)
		for side: float in [-1.0, 1.0]:
			_limb(mid + Vector2(side * 13.5, 22) * u, mid + Vector2(side * 17.5, 47) * u, 5.6 * u, color_of("hands"))
			draw_circle(mid + Vector2(side * 18, 51) * u, 3.4 * u, color_of("hands"))
			_limb(mid + Vector2(side * 5.8, 52) * u, mid + Vector2(side * 7.2, 88) * u, 8.0 * u, color_of("legs"))
			_box(mid, Rect2(side * 7.6 - 5.0 + side * 1.2, 92, 10, 6), u, color_of("feet"), 2.0)
		var font := get_theme_default_font()
		for part: String in LABELS:
			var spec: Array = LABELS[part]
			var side := float(spec[0])
			var y: float = TOP + h * float(spec[1]) + 5.0
			var text := "%s %d%%" % [L.t(WornGear.SLOT_NAMES[part]), roundi(_shield.get(part, 0.0) * 100.0)]
			var w := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, 14).x
			var x := mid.x + 40.0 * u if side > 0.0 else mid.x - 40.0 * u - w
			var ink := Color(0.9, 0.91, 0.92) if _shield.get(part, 0.0) > 0.0 else Color(0.62, 0.64, 0.67)
			draw_string(font, Vector2(x, y), text, HORIZONTAL_ALIGNMENT_LEFT, -1, 14, ink)

	func _box(mid: Vector2, r: Rect2, u: float, color: Color, round_ := 1.0) -> void:
		var sb := StyleBoxFlat.new()
		sb.bg_color = color
		sb.set_corner_radius_all(roundi(round_ * u))
		draw_style_box(sb, Rect2(mid + r.position * u, r.size * u))

	func _limb(a: Vector2, b: Vector2, w: float, color: Color) -> void:
		draw_line(a, b, color, w)
		draw_circle(a, w * 0.5, color)
		draw_circle(b, w * 0.5, color)
