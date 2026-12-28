## 조준점의 상호작용 표시: 쓸 수 있는 것을 가까이에서 바라보면 조준점에 고리가 생기고, 그 아래에 누를 단추와 할 일이 크게 뜬다.
## 글은 "[단추] 할 일 (자세한 것)" 꼴 한 줄로 받는다. [ ]는 단추 그림, 첫 " · "나 괄호 뒤는 둘째 줄이 된다.
## 단추로 시작하지 않는 글은 지금은 못 하는 것(까닭)이라 고리와 글이 흐리다.
class_name InteractPrompt
extends Control

const CLICKS := ["좌클릭", "LMB", "Left Click", "Left click"]
const BIG := 24
const SMALL := 17
const TOP := 34.0  # 조준점에서 글 상자까지
const PAD := Vector2(16, 9)
const GAP := 9.0
const RING := 13.0
const POP_SEC := 0.14
const PRESS_SEC := 0.18
const BACK := Color(0.035, 0.04, 0.045, 0.8)
const DARK := Color(0.07, 0.07, 0.065)

var text := "":
	set(v):
		if v == text:
			return
		if head_of(v) != head_of(text):  # 남은 양만 바뀐 것은 새로 튀어나오지 않는다
			_pop = 0.0
		text = v
		_rows = split_rows(v)
		queue_redraw()
## 조준점에 고리를 그린다(조준경·붉은 점을 보는 동안은 끔).
var ring := true:
	set(v):
		if v != ring:
			ring = v
			queue_redraw()

var _rows: Array = []  # 줄마다 조각 [{key, text}]
var _pop := 1.0
var _press := 0.0
static var _token := RegEx.create_from_string("\\[([^\\[\\]]+)\\]")


func _init() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE


## 지금 할 수 있는 일인가(단추로 시작함).
func is_ready() -> bool:
	return text.begins_with("[")


static func _cut(t: String) -> int:
	var dot := t.find(" · ")
	var paren := t.find(" (")
	return maxi(dot, paren) if mini(dot, paren) < 0 else mini(dot, paren)


static func head_of(t: String) -> String:
	var at := _cut(t)
	return t if at < 0 else t.left(at)


static func split_rows(t: String) -> Array:
	if t.is_empty():
		return []
	var out := [_pieces(head_of(t))]
	var rest := t.substr(head_of(t).length()).trim_prefix(" · ").strip_edges()
	if rest.begins_with("(") and rest.find(")") == rest.length() - 1:
		rest = rest.substr(1, rest.length() - 2)
	elif rest.begins_with("(") and rest.contains(") · "):  # "(남은 양 3) · 까닭"은 까닭을 먼저
		var end := rest.find(") · ")
		rest = rest.substr(end + 4) + " · " + rest.substr(1, end - 1)
	if not rest.is_empty():
		out.append(_pieces(rest))
	return out


static func _pieces(t: String) -> Array:
	var out := []
	var at := 0
	for m in _token.search_all(t):
		var before := t.substr(at, m.get_start() - at).strip_edges()
		if not before.is_empty():
			out.append({"key": false, "text": before})
		out.append({"key": true, "text": m.get_string(1)})
		at = m.get_end()
	var left := t.substr(at).strip_edges()
	if not left.is_empty():
		out.append({"key": false, "text": left})
	return out


func _process(delta: float) -> void:
	if text.is_empty() or not is_visible_in_tree():
		return
	if InputMap.has_action("interact") and Input.is_action_just_pressed("interact"):
		_press = 1.0
	if _pop < 1.0 or _press > 0.0:
		_pop = minf(1.0, _pop + delta / POP_SEC)
		_press = maxf(0.0, _press - delta / PRESS_SEC)
		queue_redraw()


func _draw() -> void:
	if _rows.is_empty():
		return
	var can := is_ready()
	var ease_in := 1.0 - pow(1.0 - _pop, 3.0)
	modulate.a = 0.35 + 0.65 * ease_in
	if ring:
		var r := lerpf(RING * 1.9, RING, ease_in) - _press * 3.0
		draw_arc(Vector2.ZERO, r, 0, TAU, 40, Color(0, 0, 0, 0.55), 4.5, true)
		draw_arc(Vector2.ZERO, r, 0, TAU, 40, UiTheme.ACCENT if can else Color(UiTheme.SOFT, 0.8), 2.2, true)
	var font := get_theme_default_font()
	var wide := 0.0
	var tall := PAD.y * 2.0
	for i in _rows.size():
		wide = maxf(wide, _row_width(font, _rows[i], _size_of(i)))
		tall += _row_height(_size_of(i))
	var box := Rect2(-wide / 2.0 - PAD.x, TOP, wide + PAD.x * 2.0, tall)
	draw_style_box(UiTheme.box(BACK, 5, Vector2.ZERO, Color(UiTheme.ACCENT, 0.75) if can else UiTheme.EDGE, 1), box)
	var y := box.position.y + PAD.y
	for i in _rows.size():
		var size_px := _size_of(i)
		var h := _row_height(size_px)
		var x := -_row_width(font, _rows[i], size_px) / 2.0
		for piece: Dictionary in _rows[i]:
			var w := _piece_width(font, piece, size_px)
			if piece["key"]:
				_draw_key(font, str(piece["text"]), Rect2(x, y + 2.0, w, h - 4.0), size_px, i == 0)
			else:
				var ink := UiTheme.INK if i == 0 else UiTheme.SOFT
				if not can:
					ink = UiTheme.SOFT if i == 0 else UiTheme.BAD
				_write(font, str(piece["text"]), x, y, h, size_px, ink)
			x += w + GAP
		y += h


func _size_of(row: int) -> int:
	return BIG if row == 0 else SMALL


static func _row_height(size_px: int) -> float:
	return size_px * 1.55


func _row_width(font: Font, row: Array, size_px: int) -> float:
	var w := GAP * (row.size() - 1)
	for piece: Dictionary in row:
		w += _piece_width(font, piece, size_px)
	return w


func _piece_width(font: Font, piece: Dictionary, size_px: int) -> float:
	var w := font.get_string_size(piece["text"], HORIZONTAL_ALIGNMENT_LEFT, -1, size_px).x
	if not piece["key"]:
		return w
	var icon := size_px * 0.95 if piece["text"] in CLICKS else 0.0
	return maxf(w + icon + size_px * 0.75, _row_height(size_px) - 4.0)


func _write(font: Font, t: String, x: float, y: float, h: float, size_px: int, ink: Color) -> void:
	var base := y + (h + font.get_ascent(size_px) - font.get_descent(size_px)) / 2.0
	draw_string(font, Vector2(x, base), t, HORIZONTAL_ALIGNMENT_LEFT, -1, size_px, ink)


## 단추 그림: 밝은 자판 한 칸. 왼쪽 클릭이면 왼쪽 단추를 칠한 마우스를 곁들인다.
func _draw_key(font: Font, t: String, r: Rect2, size_px: int, main: bool) -> void:
	var down := _press * 2.0 if main else 0.0
	draw_style_box(UiTheme.box(Color(0, 0, 0, 0.6), 5), Rect2(r.position + Vector2(0, 3), r.size))
	draw_style_box(UiTheme.box(UiTheme.INK.lerp(UiTheme.ACCENT, _press) if main else UiTheme.SOFT, 5), Rect2(r.position + Vector2(0, down), r.size))
	var w := font.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, size_px).x
	var x := r.get_center().x - w / 2.0
	if t in CLICKS:
		var icon := size_px * 0.95
		x += icon / 2.0
		var mouse := Rect2(x - icon, r.get_center().y - size_px * 0.46 + down, size_px * 0.64, size_px * 0.92)
		var body := UiTheme.box(Color.TRANSPARENT, int(size_px * 0.3), Vector2.ZERO, DARK, 2)
		var left := UiTheme.box(DARK, 0)
		left.corner_radius_top_left = int(size_px * 0.3)
		draw_style_box(left, Rect2(mouse.position, Vector2(mouse.size.x / 2.0, mouse.size.y * 0.45)))
		draw_style_box(body, mouse)
	_write(font, t, x, r.position.y + down, r.size.y, size_px, DARK)
