## 일시정지 메뉴(Esc): 계속·저장·불러오기·설정·시작 메뉴로·종료. 열려 있는 동안 게임이 멈춘다.
class_name PauseMenu
extends CanvasLayer

const MAIN_MENU := "res://game/ui/main_menu.tscn"

var is_open := false
var settings: SettingsPanel
var saves: SavesPanel
var _menu: VBoxContainer
var _info: Label
var _save_button: Button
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
	dim.color = Color(0.02, 0.025, 0.03, 0.72)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(dim)
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	_root.add_child(center)
	_menu = VBoxContainer.new()
	_menu.add_theme_constant_override("separation", 6)
	center.add_child(_menu)
	_menu.add_child(UiTheme.title("일시정지", 34))
	_button("계속하기", close)
	_save_button = _button("빠른 저장", func() -> void:
		SaveSystem.save_game(SaveSystem.QUICK_SLOT)
		_refresh_info())
	_button("저장·불러오기", _open_saves)
	_button("설정", _open_settings)
	_button("시작 메뉴로", func() -> void: _ask_leave("시작 메뉴로 나갈까요?", to_main_menu))
	_button("게임 종료", func() -> void: _ask_leave("게임을 끝낼까요?", func() -> void: Sfx.quit_game()))
	_info = Label.new()
	_info.add_theme_font_size_override("font_size", 15)
	_info.add_theme_color_override("font_color", UiTheme.SOFT)
	_menu.add_child(_info)
	settings = SettingsPanel.new()
	settings.visible = false
	saves = SavesPanel.new(true)
	saves.load_requested.connect(_load)
	for p: Control in [settings, saves]:
		p.connect("closed", func() -> void:
			_menu.visible = true
			_refresh_info()
			(_menu.get_child(1) as Button).grab_focus())
		center.add_child(p)
	Settings.language_changed.connect(_on_language_changed)


func _on_language_changed() -> void:
	L.retranslate(_menu)
	L.retranslate(saves)
	_refresh_info()


func _button(msgid: String, cb: Callable) -> Button:
	var b := UiTheme.button(msgid, cb, "MenuEntry", Vector2(360, 44))
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	_menu.add_child(b)
	return b


func open() -> void:
	if is_open or LoadingScreen.is_up(get_tree()):
		return
	is_open = true
	_root.visible = true
	_menu.visible = true
	settings.visible = false
	saves.visible = false
	_refresh_info()
	get_tree().paused = true
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	(_menu.get_child(1) as Button).grab_focus()
	for h in get_tree().get_nodes_in_group("hud"):  # 메뉴 뒤로 안내 글이 비치지 않게(닫으면 HUD가 스스로 다시 보인다)
		h.visible = false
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
	_save_button.text = "%s (%s)" % [L.t("빠른 저장"), InputSetup.first_key("quick_save")]
	_save_button.disabled = _dead()
	var slot := SaveSystem.latest_slot()
	if slot.is_empty():
		_info.text = L.t("저장 없음 · 5분마다 자동 저장")
	else:
		_info.text = L.t("마지막 저장 %s (%s) · 5분마다 자동 저장") % [UiTheme.local_time(SaveSystem.saved_at(slot)), SaveSystem.slot_name(slot)]


func _dead() -> bool:
	var p := get_tree().get_first_node_in_group("player") as Player
	return p != null and p.stats.dead


func _open_settings() -> void:
	_menu.visible = false
	settings.open()


func _open_saves() -> void:
	_menu.visible = false
	saves.open(_root)


## 저장하지 않고 나가 진행을 잃지 않게 묻는다. 저장은 자동 저장 칸에 한다(직접 남긴 저장은 그대로).
func _ask_leave(heading: String, leave: Callable) -> void:
	var choices := [["저장하고 나가기", func() -> void:
		if SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT) == OK:
			leave.call()
		else:
			_info.text = L.t("저장하지 못했습니다. 디스크 공간을 확인하세요"), "PrimaryButton"], ["저장하지 않고 나가기", leave]]
	if _dead():
		choices.remove_at(0)
	ConfirmBox.ask(_root, heading, _info.text, choices)


func _load(slot: String) -> void:
	is_open = false
	SaveSystem.pending_load_slot = slot
	SaveSystem.pending_new_game = false
	LoadingScreen.enter_world(get_tree())


func to_main_menu() -> void:
	get_tree().paused = false
	is_open = false
	get_tree().change_scene_to_file(MAIN_MENU)


func _unhandled_input(event: InputEvent) -> void:
	if is_open and (event.is_action_pressed("release_mouse") or event.is_action_pressed("ui_cancel")):
		if settings.visible:
			settings.close_panel()
		elif saves.visible:
			saves.close()
		else:
			close()
		get_viewport().set_input_as_handled()
