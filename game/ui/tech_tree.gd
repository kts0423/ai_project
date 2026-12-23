## 기술 나무: 연구를 왼쪽에서 오른쪽으로 늘어놓고 선행 기술을 선으로 잇는다. 아래에는 뜯어보기(설계도 제작법)가 붙는다.
## 자리는 data/tech.json의 at. 고르면 그 기술까지 가는 길이 밝아진다. 두 번 누르거나 Enter·A를 누르면 연구한다.
class_name TechTree
extends ScrollContainer

signal picked_changed
signal activated(id: String)

enum { DONE, READY, SHORT, BLOCKED }  # 끝남 / 지금 할 수 있음 / 재료나 작업대가 모자람 / 선행 기술이 먼저

const NODE := Vector2(152, 36)
const STEP := Vector2(184, 46)
const PAD := Vector2(6, 6)
const TAG_ROOM := 34.0
const SAMPLE := Vector2(216, 34)
const SAMPLE_COLUMNS := 4
const LINE := Color(1, 1, 1, 0.16)
const LINE_DONE := Color(0.61, 0.81, 0.42, 0.55)

var picked := ""
var states: Dictionary = {}  # id -> 상태
var _nodes: Dictionary = {}  # id -> Button
var _inks: Dictionary = {}  # id -> 글자색을 맞춘 상태
var _looks: Dictionary = {}  # id -> 지금 입힌 바탕(같으면 다시 안 입힌다)
var _canvas := Control.new()
var _samples := UiTheme.title("뜯어보기", 15)
var _boxes: Dictionary = {}  # [상태, 작은 글이 있음] -> [보통, 가리킴, 고름] 바탕


func _init() -> void:
	name = "Research"
	follow_focus = true
	_canvas.draw.connect(_draw_lines)
	add_child(_canvas)
	_samples.add_theme_color_override("font_color", UiTheme.ACCENT)
	_canvas.add_child(_samples)
	for st: int in [DONE, READY, SHORT, BLOCKED]:
		var bg: Color = {DONE: Color(0.2, 0.28, 0.15), READY: Color(0.3, 0.24, 0.12), SHORT: Color(0.17, 0.18, 0.19), BLOCKED: Color(0.105, 0.11, 0.115)}[st]
		var edge: Color = {DONE: Color(UiTheme.GOOD, 0.55), READY: UiTheme.ACCENT, SHORT: Color(1, 1, 1, 0.22), BLOCKED: Color(1, 1, 1, 0.1)}[st]
		for tagged: bool in [false, true]:
			var three := [UiTheme.box(bg, 3, Vector2(9, 4), edge, 1), UiTheme.box(bg.lightened(0.12), 3, Vector2(9, 4), edge, 1), UiTheme.box(bg.lightened(0.1), 3, Vector2(9, 4), Color.WHITE, 2)]
			if tagged:  # 이름이 오른쪽 작은 글 밑으로 들어가지 않게
				for b: StyleBoxFlat in three:
					b.content_margin_right = TAG_ROOM
			_boxes[[st, tagged]] = three


## 새로 채우기 시작한다. 이어서 put을 부르고 done으로 끝낸다.
func begin() -> void:
	states.clear()


## 칸 하나. title = 이름, tag = 오른쪽 작은 글(작업대 단계), tip = 가리키면 뜨는 글.
func put(id: String, title: String, tag: String, tip: String, state: int) -> void:
	var same: bool = _nodes.has(id) and _inks.get(id, -1) == state
	states[id] = state
	_inks[id] = state
	var b := button_of(id)
	if b == null:
		b = Button.new()
		b.alignment = HORIZONTAL_ALIGNMENT_LEFT
		b.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		b.clip_text = true
		b.focus_entered.connect(select.bind(id))
		b.gui_input.connect(_on_node_input.bind(id))
		var t := Label.new()
		t.name = "Tag"
		t.add_theme_font_size_override("font_size", 12)
		t.add_theme_color_override("font_color", UiTheme.ACCENT)
		t.mouse_filter = Control.MOUSE_FILTER_IGNORE
		b.add_child(t)
		_canvas.add_child(b)
		_nodes[id] = b
	b.text = ("✓ " if state == DONE else "") + title
	b.tooltip_text = tip
	var l := b.get_node("Tag") as Label
	l.text = tag
	if same:
		return
	var ink: Color = {DONE: UiTheme.GOOD.lightened(0.35), READY: Color.WHITE, SHORT: UiTheme.INK, BLOCKED: UiTheme.FAINT.lightened(0.12)}[state]
	for c: String in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color"]:
		b.add_theme_color_override(c, ink)


func done() -> void:
	for id: String in _nodes.keys():
		if not states.has(id):
			(_nodes[id] as Button).queue_free()
			_canvas.remove_child(_nodes[id])
			_nodes.erase(id)
			_looks.erase(id)
	if not states.has(picked):
		picked = ""
	_lay_out()
	_paint()


func _lay_out() -> void:
	var far := Vector2.ZERO
	var k := 0
	var samples: Array[Button] = []
	for id: String in states:
		var b: Button = _nodes[id]
		if TechDB.has_tech(id):
			b.position = PAD + Vector2(TechDB.get_tech(id)["at"]) * STEP
			b.size = NODE
		elif id == CraftPanel.GROW_BENCH:  # 오른쪽 위 빈자리
			b.position = PAD + Vector2(2, 0) * STEP
			b.size = Vector2(STEP.x * 2.0 + NODE.x, NODE.y)
		else:
			samples.append(b)
			continue
		far = far.max(b.position + b.size)
	_samples.visible = not samples.is_empty()
	_samples.position = Vector2(PAD.x, far.y + 14.0)
	for b in samples:
		b.position = Vector2(PAD.x + (k % SAMPLE_COLUMNS) * (SAMPLE.x + 8.0), far.y + 42.0 + (k / SAMPLE_COLUMNS) * (SAMPLE.y + 6.0))
		b.size = SAMPLE
		k += 1
	if not samples.is_empty():
		far = far.max(samples.back().position + SAMPLE)
	_canvas.custom_minimum_size = far + PAD
	for id: String in _nodes:
		var b: Button = _nodes[id]
		var l := b.get_node("Tag") as Label
		var w := l.get_combined_minimum_size()
		var room := b.size.x - 9.0 - (TAG_ROOM if not l.text.is_empty() else 9.0)
		var px := 14
		while px > 12 and b.get_theme_font("font").get_string_size(b.text, HORIZONTAL_ALIGNMENT_LEFT, -1, px).x > room:
			px -= 1  # 긴 영어 이름
		if b.get_theme_font_size("font_size") != px or not b.has_theme_font_size_override("font_size"):
			b.add_theme_font_size_override("font_size", px)
		l.position = Vector2(b.size.x - w.x - 8.0, (b.size.y - w.y) * 0.5)


func _paint() -> void:
	for id: String in _nodes:
		var b: Button = _nodes[id]
		var on := id == picked
		var look := int(states[id]) * 2 + int(on)
		if _looks.get(id, -1) == look:
			continue
		_looks[id] = look
		var set_: Array = _boxes[[states[id], not (b.get_node("Tag") as Label).text.is_empty()]]
		b.add_theme_stylebox_override("normal", set_[2] if on else set_[0])
		b.add_theme_stylebox_override("hover", set_[2] if on else set_[1])
		b.add_theme_stylebox_override("pressed", set_[2])
	_canvas.queue_redraw()


## 이 기술과 그 앞의 모든 선행 기술.
func way_to(id: String) -> Dictionary:
	var out := {}
	var todo: Array = [id]
	while not todo.is_empty():
		var t: String = todo.pop_back()
		if out.has(t) or not TechDB.has_tech(t):
			continue
		out[t] = true
		todo.append_array(TechDB.get_tech(t)["requires"])
	return out


func _draw_lines() -> void:
	var way := way_to(picked)
	var bright: Array = []
	for id: String in states:
		if not TechDB.has_tech(id):
			continue
		for r: String in TechDB.get_tech(id)["requires"]:
			if not _nodes.has(r):
				continue
			if way.has(id):
				bright.append([r, id])
			else:
				_line(r, id, LINE_DONE if states[r] == DONE else LINE, 2.0)
	for pair: Array in bright:  # 밝은 길은 다른 선 위에
		_line(pair[0], pair[1], UiTheme.ACCENT, 3.0)


func _line(from: String, to: String, color: Color, width: float) -> void:
	var a: Button = _nodes[from]
	var b: Button = _nodes[to]
	var p := a.position + Vector2(a.size.x, a.size.y * 0.5)
	var q := b.position + Vector2(0, b.size.y * 0.5)
	var bend := (STEP.x - NODE.x) * 1.1
	var pts: PackedVector2Array = []
	for i in 25:
		pts.append(p.bezier_interpolate(p + Vector2(bend, 0), q - Vector2(bend, 0), q, i / 24.0))
	_canvas.draw_polyline(pts, color, width, true)


func select(id: String) -> void:
	if picked == id or not _nodes.has(id):
		return
	picked = id
	_paint()
	picked_changed.emit()


## 바로 할 수 있는 첫 연구를 골라 둔다(없으면 첫 칸).
func select_first() -> void:
	for want: int in [READY, SHORT, BLOCKED, DONE]:
		for id: String in states:
			if states[id] == want:
				select(id)
				return


func button_of(id: String) -> Button:
	return _nodes.get(id)


func show_node(id: String) -> void:
	if _nodes.has(id):
		ensure_control_visible(_nodes[id])


func focus_picked() -> void:
	if not _nodes.has(picked):
		return
	(_nodes[picked] as Button).grab_focus()
	# 막 연 창은 아직 크기가 정해지지 않아 엉뚱한 곳까지 밀린다: 자리가 잡힌 뒤 처음부터 다시 맞춘다
	await get_tree().process_frame
	await get_tree().process_frame
	scroll_horizontal = 0
	scroll_vertical = 0
	show_node(picked)


func _on_node_input(event: InputEvent, id: String) -> void:
	var click := event as InputEventMouseButton
	if click != null and click.double_click and click.button_index == MOUSE_BUTTON_LEFT or event.is_action_pressed("ui_accept"):
		select(id)
		(_nodes[id] as Button).accept_event()
		activated.emit(id)
