## 연결 도움말 창: 화면을 덮고 안내를 위아래로 넘겨 읽는다. 닫는 법은 ConfirmBox와 같다.
class_name HelpBox
extends ConfirmBox

const TALL := 430.0
const STEP := 60

var _scroll := ScrollContainer.new()


static func open(parent: Control) -> HelpBox:
	var c := HelpBox.new()
	c._build("연결 도움말", "", NetHelp.guide())
	c._back = parent.get_viewport().gui_get_focus_owner() if parent.is_inside_tree() else null
	parent.add_child(c)
	L.set_text(c._cancel, "닫기")
	c._cancel.grab_focus()
	return c


func _build(heading: String, _body: String, pages: Array) -> void:
	var vb := _frame(heading, 640)
	_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_scroll.custom_minimum_size = Vector2(640, TALL)
	vb.add_child(_scroll)
	var text := VBoxContainer.new()
	text.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	text.add_theme_constant_override("separation", 8)
	_scroll.add_child(text)
	for page: Array in pages:
		text.add_child(_line(page[0], UiTheme.ACCENT, 18))
		for t: String in page[1]:
			text.add_child(_line("• " + t, UiTheme.SOFT, 16))
	_cancel = UiTheme.button("닫기", _close)
	vb.add_child(_cancel)


static func _line(text: String, color: Color, px: int) -> Label:
	var l := Label.new()
	l.text = text
	l.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.add_theme_font_size_override("font_size", px)
	l.add_theme_color_override("font_color", color)
	return l


## 키보드와 패드로도 넘긴다(닫기 단추에 커서가 있는 채로).
func _input(event: InputEvent) -> void:
	for d: Array in [["ui_down", STEP], ["ui_up", -STEP], ["ui_page_down", int(TALL)], ["ui_page_up", -int(TALL)]]:
		if event.is_action_pressed(d[0], true):
			_scroll.scroll_vertical += d[1]
			get_viewport().set_input_as_handled()
			return
	super(event)
