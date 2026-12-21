## 일시정지 메뉴(Esc): 계속·저장·불러오기·설정·시작 메뉴로·종료. 열려 있는 동안 게임이 멈춘다.
class_name PauseMenu
extends CanvasLayer

const MAIN_MENU := "res://game/ui/main_menu.tscn"

var is_open := false
var settings: SettingsPanel
var _menu: VBoxContainer
var _info: Label
var _root: Control


func _ready() -> void:
	add_to_group("pause_menu")
	layer = 20
	process_mode = Node.PROCESS_MODE_ALWAYS
	_root = Control.new()
	_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.visible = false
	add_child(_root)
	var dim := ColorRect.new()
	dim.color = Color(0, 0, 0, 0.55)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(dim)
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(center)
	_menu = VBoxContainer.new()
	_menu.add_theme_constant_override("separation", 10)
	center.add_child(_menu)
	var title := Label.new()
	L.set_text(title, "일시정지")
	title.add_theme_font_size_override("font_size", 32)
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_menu.add_child(title)
	_button("계속하기", close)
	_button("저장하기 (F5)", func() -> void:
		SaveSystem.save_game(SaveSystem.QUICK_SLOT)
		_refresh_info())
	_button("불러오기 (가장 최근 저장)", func() -> void:
		var slot := SaveSystem.latest_slot()
		if slot.is_empty():
			EventBus.notification.emit(L.t("저장 파일이 없습니다"))
			return
		close()
		SaveSystem.load_game(slot))
	_button("설정", _open_settings)
	_button("시작 메뉴로", to_main_menu)
	_button("게임 종료", func() -> void: Sfx.quit_game())
	_info = Label.new()
	_info.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_info.modulate = Color(0.75, 0.75, 0.75)
	_menu.add_child(_info)
	settings = SettingsPanel.new()
	settings.visible = false
	settings.closed.connect(func() -> void: _menu.visible = true)
	center.add_child(settings)
	Settings.language_changed.connect(_on_language_changed)


func _on_language_changed() -> void:
	L.retranslate(_menu)
	_refresh_info()


func _button(msgid: String, cb: Callable) -> Button:
	var b := Button.new()
	L.set_text(b, msgid)
	b.custom_minimum_size = Vector2(300, 42)
	b.pressed.connect(func() -> void:
		Sfx.play_ui("ui_click")
		cb.call())
	_menu.add_child(b)
	return b


func open() -> void:
	if is_open:
		return
	is_open = true
	_root.visible = true
	_menu.visible = true
	settings.visible = false
	_refresh_info()
	get_tree().paused = true
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	(_menu.get_child(1) as Button).grab_focus()
	EventBus.ui_blocking_changed.emit(true)


func close() -> void:
	if not is_open:
		return
	if settings.visible:
		settings.close_panel()
	is_open = false
	_root.visible = false
	get_tree().paused = false
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(false)


func _refresh_info() -> void:
	var slot := SaveSystem.latest_slot()
	if slot.is_empty():
		_info.text = L.t("저장 없음 · 5분마다 자동 저장")
	else:
		var t := SaveSystem.saved_at(slot) + int(Time.get_time_zone_from_system().get("bias", 0)) * 60
		_info.text = L.t("마지막 저장 %s (%s) · 5분마다 자동 저장") % [Time.get_datetime_string_from_unix_time(t, true), L.t("빠른 저장") if slot == SaveSystem.QUICK_SLOT else L.t("자동 저장")]


func _open_settings() -> void:
	_menu.visible = false
	settings.refresh()
	settings.visible = true


func to_main_menu() -> void:
	get_tree().paused = false
	is_open = false
	get_tree().change_scene_to_file(MAIN_MENU)


func _unhandled_input(event: InputEvent) -> void:
	if is_open and (event.is_action_pressed("release_mouse") or event.is_action_pressed("ui_cancel")):
		if settings.visible:
			settings.close_panel()
		else:
			close()
		get_viewport().set_input_as_handled()
