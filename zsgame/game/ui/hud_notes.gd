## 알림 줄들. 평소에는 왼쪽 위에 쌓이고, 창이 열려 있으면 창 밖의 빈 곳(room)에 들어가는 만큼만 새것부터 보인다.
## 자리가 없어 숨은 알림은 시간이 흐르지 않으므로 앞의 것이 사라지거나 창을 닫으면 나온다.
class_name HudNotes
extends VBoxContainer

const SECONDS := 3.0
## 긴 알림은 더 오래 보인다: 이 글자 수를 넘으면 한 글자마다 늘어나는 초
const SHORT_CHARS := 40
const SECONDS_PER_CHAR := 0.05
const FADE_SEC := 0.5
const MOST := 6
const WIDTH := 360.0
const FONT := 16
const PAD := Vector2(12, 6)

var _room := INF  # 이 높이를 넘지 않게 보인다


func _init() -> void:
	name = "Notifications"
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	z_index = 6  # 빈 곳이 한 줄도 안 되면 창 제목 줄에라도 읽히게


func add(text: String) -> void:
	for n: Label in get_children():
		if n.get_meta("note") == text:  # 같은 알림이 쌓이지 않게 새것만 남긴다
			_drop(n)
	var l := Label.new()
	l.name = "Note"
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	l.set_meta("note", text)
	l.set_meta("left", SECONDS + maxi(0, text.length() - SHORT_CHARS) * SECONDS_PER_CHAR + FADE_SEC)
	l.add_theme_font_size_override("font_size", FONT)
	l.add_theme_stylebox_override("normal", UiTheme.strip(Color(0.04, 0.045, 0.05, 0.78), UiTheme.ACCENT, PAD))
	l.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN  # 짧은 알림은 글자만큼만 가린다
	add_child(l)
	while get_child_count() > MOST:
		_drop(get_child(0))
	arrange()


func _drop(n: Node) -> void:
	remove_child(n)
	n.queue_free()


## 알림이 들어갈 칸. 높이가 INF면 모두 다 보인다.
func fit(area: Rect2) -> void:
	Hud.place(self, Vector2.ZERO, Rect2(area.position, Vector2(area.size.x, minf(area.size.y, 200.0))))
	_room = area.size.y
	arrange()


## 새것부터 칸에 들어가는 만큼 보인다. 가장 새것은 자리가 모자라도 줄여서 보인다.
func arrange() -> void:
	var width := offset_right - offset_left - PAD.x * 2.0 - 2.0
	var left := _room
	var gap := float(get_theme_constant("separation"))
	var list := get_children()
	list.reverse()
	for l: Label in list:
		var lines := L.wrap_words(l, str(l.get_meta("note")), width).split("\n")
		var most := floori((left - PAD.y * 2.0) / l.get_line_height()) if left < INF else lines.size()
		l.visible = l == list[0] or lines.size() <= most
		most = maxi(1, most)
		if not l.visible:
			left = 0.0  # 더 옛것이 앞질러 나오지 않게
			continue
		l.text = "\n".join(lines) if lines.size() <= most else "\n".join(lines.slice(0, most - 1) + PackedStringArray([_cut(l, " ".join(lines.slice(most - 1)), width)]))
		left -= mini(lines.size(), most) * l.get_line_height() + PAD.y * 2.0 + gap


## 폭에 맞게 끝을 "…"로 줄인 한 줄.
static func _cut(l: Label, text: String, width: float) -> String:
	var font := l.get_theme_font("font")
	var n := text.length()
	while n > 0 and font.get_string_size(text.left(n).strip_edges() + "…", HORIZONTAL_ALIGNMENT_LEFT, -1, l.get_theme_font_size("font_size")).x > width:
		n -= 1
	return text.left(n).strip_edges() + "…"


func _process(delta: float) -> void:
	var gone := false
	for l: Label in get_children():
		if not l.visible:
			continue
		var left := float(l.get_meta("left")) - delta
		l.set_meta("left", left)
		l.modulate.a = clampf(left / FADE_SEC, 0.0, 1.0)
		if left <= 0.0:
			_drop(l)
			gone = true
	if gone:
		arrange()
