## 엔딩 화면(최종 목표: 구조대 도착). 기록을 보여 주고, 계속 살아남기 또는 시작 메뉴로. 열려 있는 동안 게임이 멈춘다.
class_name EndingScreen
extends CanvasLayer

const MAIN_MENU := "res://game/ui/main_menu.tscn"

var is_open := false
var _root: Control
var _title: Label
var _body: Label
var _continue: Button
var _last: Dictionary = {}


func _ready() -> void:
	add_to_group("ending_screen")
	layer = 19  # 일시정지 메뉴(20) 아래, HUD(10) 위
	process_mode = Node.PROCESS_MODE_ALWAYS
	_root = Control.new()
	_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.visible = false
	add_child(_root)
	var dim := ColorRect.new()
	dim.color = Color(0.02, 0.03, 0.05, 0.78)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(dim)
	var frame := PanelContainer.new()
	frame.add_theme_stylebox_override("panel", UiTheme.box(Color(UiTheme.PANEL, 0.72), 4, Vector2(48, 32), UiTheme.EDGE, 1))
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(center)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 14)
	box.custom_minimum_size = Vector2(560, 0)
	center.add_child(frame)
	frame.add_child(box)
	_title = Label.new()
	_title.add_theme_font_size_override("font_size", 40)
	_title.add_theme_color_override("font_color", UiTheme.ACCENT)
	_title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(_title)
	_body = Label.new()
	_body.add_theme_font_size_override("font_size", 20)
	_body.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_body.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_body.custom_minimum_size = Vector2(560, 0)
	box.add_child(_body)
	_continue = _button(box, "계속 살아남기", close)
	_continue.theme_type_variation = "PrimaryButton"
	_button(box, "시작 메뉴로", to_main_menu)
	EventBus.rescue_arrived.connect(open)
	Settings.language_changed.connect(func() -> void:
		L.retranslate(box)
		if is_open:
			_fill(_last))


func _button(parent: Node, msgid: String, cb: Callable) -> Button:
	var b := Button.new()
	L.set_text(b, msgid)
	b.custom_minimum_size = Vector2(300, 44)
	b.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	b.pressed.connect(func() -> void:
		Sfx.play_ui("ui_click")
		cb.call())
	parent.add_child(b)
	return b


func _fill(stats: Dictionary) -> void:
	_title.text = L.t("구조되었습니다!")
	_body.text = "\n".join([
		L.t("%d일째, 무전을 듣고 온 구조대와 함께 살아남았습니다.") % int(stats.get("day", 0)),
		"",
		L.t("쓰러진 좀비: %d") % int(stats.get("kills", 0)),
		L.t("막아낸 습격: %d") % int(stats.get("raids", 0)),
		L.t("지은 건축물: %d") % int(stats.get("built", 0)),
		L.t("플레이 시간: %s") % UiTheme.span(SaveSystem.play_sec),
		"",
		L.t("계속하면 같은 세계에서 자유롭게 살아남을 수 있습니다."),
	])


func open(stats: Dictionary) -> void:
	_last = stats
	_fill(stats)
	is_open = true
	_root.visible = true
	get_tree().paused = true
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	_continue.grab_focus()
	EventBus.ui_blocking_changed.emit(true)


func close() -> void:
	if not is_open:
		return
	is_open = false
	_root.visible = false
	get_tree().paused = false
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(false)


func to_main_menu() -> void:
	is_open = false
	get_tree().paused = false
	get_tree().change_scene_to_file(MAIN_MENU)


func get_text() -> String:
	return _title.text + "\n" + _body.text


## 열려 있는 동안 Esc·B는 "계속"으로(일시정지 메뉴가 겹쳐 열리지 않게).
func _input(event: InputEvent) -> void:
	if not is_open:
		return
	if event.is_action_pressed("release_mouse") or event.is_action_pressed("ui_cancel"):
		close()
		get_viewport().set_input_as_handled()
