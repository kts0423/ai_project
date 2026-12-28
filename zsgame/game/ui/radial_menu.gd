## 원형 메뉴: 항목을 위에서부터 시계 방향으로 둘러놓고, 마우스를 움직인 방향(또는 게임패드 스틱)으로 하나를 가리킨다.
## 무엇을 고를지와 언제 여닫을지는 쓰는 쪽(BuildMode)이 정한다. 화면에 그리기와 가리키기만 맡는다.
class_name RadialMenu
extends Control

signal picked(id: String)
signal closed

## 720p 기준 크기(px). 화면이 크면 같은 비율로 커진다.
const R_IN := 158.0
const R_OUT := 270.0
const DEAD_ZONE := 36.0
const GAP := 0.012  # 칸 사이 틈(라디안)
const C_BACK := Color(0.06, 0.07, 0.08, 0.80)
const C_WEDGE := Color(0.15, 0.17, 0.19, 0.86)
const C_HOVER := Color(0.80, 0.42, 0.16, 0.95)
const C_CURRENT := Color(0.30, 0.33, 0.36, 0.92)
const C_LOCK := Color(0.10, 0.10, 0.11, 0.86)
const C_BAD := Color("ff7f6e")
const C_GOOD := Color("cfe8c4")

## 항목 {id, icon(Texture2D), tint(그림에 곱할 색), name, desc, cost: [[문장, 충분한가], …], note(고를 수 없는 까닭), enabled}
var items: Array[Dictionary] = []
var hovered := -1
var pointer := Vector2.ZERO  # 가운데에서 가리키는 곳(720p 기준 px)
var current_id := ""

var _box: VBoxContainer
var _title: Label
var _name: Label
var _desc: Label
var _cost: HBoxContainer
var _note: Label
var _hint: Label


func _ready() -> void:
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	visible = false
	_box = VBoxContainer.new()
	_box.alignment = BoxContainer.ALIGNMENT_CENTER
	_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_box.add_theme_constant_override("separation", 6)
	add_child(_box)
	_title = _label(14, Color(0.72, 0.76, 0.8))
	_name = _label(23, Color.WHITE)
	_desc = _label(14, Color(0.85, 0.87, 0.9))
	_cost = HBoxContainer.new()
	_cost.alignment = BoxContainer.ALIGNMENT_CENTER
	_cost.add_theme_constant_override("separation", 12)
	_cost.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_box.add_child(_cost)
	_note = _label(14, C_BAD)
	_hint = Label.new()
	_hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_hint.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.8))
	_hint.add_theme_constant_override("outline_size", 4)
	_hint.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var back := StyleBoxFlat.new()  # 손에 든 밝은 설계도 위에서도 읽히게
	back.bg_color = Color(0, 0, 0, 0.6)
	back.set_corner_radius_all(4)
	back.content_margin_left = 12
	back.content_margin_right = 12
	_hint.add_theme_stylebox_override("normal", back)
	add_child(_hint)
	resized.connect(_layout)


func _label(font_size: int, color: Color) -> Label:
	var l := Label.new()
	l.set_meta("font_size", font_size)
	l.add_theme_color_override("font_color", color)
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_box.add_child(l)
	return l


## 화면 크기에 맞춘 배율.
func scale_factor() -> float:
	return maxf(0.6, minf(size.y / 720.0, size.x / 1000.0))


func _layout() -> void:
	var k := scale_factor()
	var w := (R_IN - 22.0) * 2.0 * k
	_box.size = Vector2(w, R_IN * 1.5 * k)
	_box.position = size * 0.5 - _box.size * 0.5
	for l: Label in [_title, _name, _desc, _note]:
		l.add_theme_font_size_override("font_size", roundi(int(l.get_meta("font_size")) * k))
		l.custom_minimum_size.x = w
	_hint.add_theme_font_size_override("font_size", roundi(15 * k))
	_hint.size = Vector2.ZERO  # 글자 폭만큼
	_hint.size = _hint.get_combined_minimum_size()
	_hint.position = Vector2((size.x - _hint.size.x) * 0.5, size.y * 0.5 + (R_OUT + 14.0) * k)
	queue_redraw()


## 연다. current = 지금 고른 항목(옅게 표시하고, 아무것도 가리키지 않으면 설명을 보여 준다).
func open(title: String, list: Array[Dictionary], current := "", hint := "") -> void:
	items = list
	current_id = current
	pointer = Vector2.ZERO
	hovered = -1
	_title.text = title
	_hint.text = InputSetup.device_words(hint)
	visible = true
	_layout()
	_refresh()


func is_open() -> bool:
	return visible


func close() -> void:
	if not visible:
		return
	visible = false
	closed.emit()


## 마우스를 움직인 만큼 가리키는 곳을 옮긴다.
func move_pointer(rel: Vector2) -> void:
	_set_pointer((pointer + rel / scale_factor()).limit_length(R_OUT))


## 스틱 방향(길이 0~1)으로 바로 가리킨다. 놓으면 마지막에 가리킨 것을 그대로 둔다.
func point_direction(dir: Vector2) -> void:
	if dir.length() > 0.45:
		_set_pointer(dir.normalized() * (R_IN + R_OUT) * 0.5)


func _set_pointer(p: Vector2) -> void:
	pointer = p
	var h := index_at(p)
	if h != hovered:
		hovered = h
		if h >= 0:
			Sfx.play_ui("ui_click", -14.0)
		_refresh()
	queue_redraw()


## 가운데에서 p만큼 떨어진 곳이 가리키는 칸. 가운데 빈 곳이면 -1.
func index_at(p: Vector2) -> int:
	if items.is_empty() or p.length() < DEAD_ZONE:
		return -1
	var a := fposmod(p.angle() + PI * 0.5, TAU)  # 위가 0, 시계 방향
	return int(floorf(a / (TAU / items.size()) + 0.5)) % items.size()


## i번째 칸을 가리키는 자리(시험·키보드용).
func point_at(i: int) -> void:
	_set_pointer(Vector2.from_angle(i * TAU / items.size() - PI * 0.5) * (R_IN + R_OUT) * 0.5)


func find(id: String) -> int:
	for i in items.size():
		if items[i]["id"] == id:
			return i
	return -1


## 가리킨 항목을 고르고 닫는다. 고를 수 없는 항목이면 닫지 않고 false.
func choose() -> bool:
	if hovered < 0 or hovered >= items.size():
		return false
	if not bool(items[hovered].get("enabled", true)):
		Sfx.play_ui("dry_fire", -8.0)
		return false
	var id: String = items[hovered]["id"]
	close()
	Sfx.play_ui("ui_click")
	picked.emit(id)
	return true


func shown_item() -> Dictionary:
	var i := hovered if hovered >= 0 else find(current_id)
	return items[i] if i >= 0 else {}


## 가운데 설명.
func _refresh() -> void:
	var it := shown_item()
	_name.text = str(it.get("name", ""))
	_desc.text = str(it.get("desc", "")) if not it.is_empty() else L.t("마우스를 움직여 고르세요")
	_note.text = str(it.get("note", ""))
	_note.visible = not _note.text.is_empty()
	for c in _cost.get_children():
		_cost.remove_child(c)
		c.queue_free()
	for e: Array in it.get("cost", []):
		var l := Label.new()
		l.text = e[0]
		l.add_theme_font_size_override("font_size", roundi(16 * scale_factor()))
		l.add_theme_color_override("font_color", C_GOOD if e[1] else C_BAD)
		_cost.add_child(l)
	queue_redraw()


func center_text() -> String:
	var parts: PackedStringArray = [_title.text, _name.text, _desc.text]
	for c in _cost.get_children():
		parts.append((c as Label).text)
	if _note.visible:
		parts.append(_note.text)
	return "\n".join(parts)


func _draw() -> void:
	if items.is_empty():
		return
	var k := scale_factor()
	var c := size * 0.5
	draw_circle(c, (R_IN - 6.0) * k, C_BACK, true, -1.0, true)
	var step := TAU / items.size()
	var arc_len := step * (R_IN + R_OUT) * 0.5
	var icon := minf(arc_len * 0.86, 74.0) * k
	for i in items.size():
		var it := items[i]
		var mid := i * step - PI * 0.5
		var enabled := bool(it.get("enabled", true))
		var color := C_WEDGE if enabled else C_LOCK
		if i == hovered:
			color = C_HOVER if enabled else Color(0.45, 0.16, 0.13, 0.95)
		elif it["id"] == current_id:
			color = C_CURRENT
		var out := R_OUT + (8.0 if i == hovered else 0.0)
		draw_colored_polygon(_wedge(c, R_IN * k, out * k, mid - step * 0.5 + GAP * 0.5, mid + step * 0.5 - GAP * 0.5), color)
		var tex: Texture2D = it.get("icon")
		if tex != null:
			var at := c + Vector2.from_angle(mid) * (R_IN + out) * 0.5 * k
			draw_texture_rect(tex, Rect2(at - Vector2.ONE * icon * 0.5, Vector2.ONE * icon), false, it.get("tint", Color.WHITE) if enabled else Color(0.6, 0.6, 0.62, 0.45))
	if pointer.length() > 6.0:
		var tip := c + pointer.limit_length(R_IN - 14.0) * k
		draw_circle(tip, 4.0 * k, Color(1, 1, 1, 0.85), true, -1.0, true)


static func _wedge(c: Vector2, r0: float, r1: float, a0: float, a1: float) -> PackedVector2Array:
	var n := maxi(2, ceili((a1 - a0) / 0.09))
	var out := PackedVector2Array()
	for i in n + 1:
		out.append(c + Vector2.from_angle(lerpf(a0, a1, float(i) / n)) * r1)
	for i in n + 1:
		out.append(c + Vector2.from_angle(lerpf(a1, a0, float(i) / n)) * r0)
	return out
