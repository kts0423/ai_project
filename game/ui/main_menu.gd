## 시작 메뉴: 이어하기(가장 최근 저장)·새 게임·불러오기·설정·제작 정보·종료. 실행 파일의 첫 장면.
## "-- --selfcheck"로 실행하면 바로 월드로 넘어가 자체 점검을, "-- --perf=full"이면 성능 측정(PerfRun)을 한다.
extends Control

const WORLD_SCENE := "res://game/world/open_world.tscn"
const LEFT := 84.0

var continue_button: Button
var settings: SettingsPanel
var saves: SavesPanel
var credits: CreditsPanel
var new_game: NewGamePanel
var together: TogetherPanel
var _menu: VBoxContainer
var _side: Control  # 제목과 메뉴 줄
var _continue_info: Label
var _load_button: Button
var _back_to: Button  # 창을 닫으면 돌아갈 줄


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	if OS.get_cmdline_user_args().has("--selfcheck"):
		get_tree().change_scene_to_file.call_deferred(WORLD_SCENE)
		return
	if PerfRun.requested():
		add_child(PerfRun.new())
		return
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	get_tree().paused = false
	Music.enter_menu()
	add_child(MenuBackdrop.new())
	_build_menu()
	var ver := Label.new()
	ver.text = "v%s" % ProjectSettings.get_setting("application/config/version", "?")
	ver.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_RIGHT, Control.PRESET_MODE_MINSIZE, 20)
	ver.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	ver.add_theme_font_size_override("font_size", 14)
	ver.modulate = Color(1, 1, 1, 0.55)
	add_child(ver)
	var center := FitBox.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(center)
	settings = SettingsPanel.new()
	settings.visible = false
	saves = SavesPanel.new()
	saves.load_requested.connect(_load)
	credits = CreditsPanel.new()
	new_game = NewGamePanel.new()
	new_game.visible = false
	new_game.started.connect(start_new_game)
	together = TogetherPanel.new()
	together.host_requested.connect(_host)
	together.dialogs = self
	for p: Control in _panels():
		p.connect("closed", show_menu)
		center.add_child(p)
	Settings.language_changed.connect(_on_language_changed)
	show_menu()
	if not Net.ended.is_empty():
		_tell_ended.call_deferred()


func _build_menu() -> void:
	var side := VBoxContainer.new()
	_side = side
	side.set_anchors_and_offsets_preset(Control.PRESET_LEFT_WIDE)
	side.offset_left = LEFT
	side.offset_right = LEFT + 420
	side.alignment = BoxContainer.ALIGNMENT_CENTER
	add_child(side)
	var title := Label.new()
	title.text = "ZSGame"
	title.add_theme_font_size_override("font_size", 64)
	side.add_child(title)
	var sub := UiTheme.title("좀비에게 넘어간 섬에서 탐험하고, 짓고, 살아남기", 17)
	sub.add_theme_color_override("font_color", UiTheme.SOFT)
	side.add_child(sub)
	var gap := Control.new()
	gap.custom_minimum_size.y = 26
	side.add_child(gap)
	_menu = VBoxContainer.new()
	_menu.add_theme_constant_override("separation", 6)
	_menu.custom_minimum_size.x = 340
	_menu.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	side.add_child(_menu)
	continue_button = _button("이어하기", _on_continue)
	_continue_info = Label.new()
	_continue_info.add_theme_font_size_override("font_size", 15)
	_continue_info.add_theme_color_override("font_color", UiTheme.SOFT)
	var pad := MarginContainer.new()
	pad.add_theme_constant_override("margin_left", 22)
	pad.add_theme_constant_override("margin_bottom", 6)
	pad.add_child(_continue_info)
	_menu.add_child(pad)
	_button("새 게임", _on_new_game)
	_load_button = _button("불러오기", open_saves)
	_button("함께 하기", _on_together)
	_button("설정", _on_settings)
	_button("제작 정보", _on_credits)
	_button("종료", func() -> void: Sfx.quit_game())
	if Settings.auto_quality_applied:
		# 처음 실행이 내장 그래픽이라 품질을 맞춰 시작했음을 알린다(설정에서 올릴 수 있음)
		var note := UiTheme.title("내장 그래픽이라 그래픽 품질을 '보통'으로 시작합니다. 설정에서 바꿀 수 있습니다." if Settings.quality() == "medium"
			else "내장 그래픽이라 그래픽 품질을 '낮음'으로 시작합니다. 설정에서 바꿀 수 있습니다.", 15)
		note.name = "AutoQualityNote"
		note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		note.custom_minimum_size.x = 400
		note.add_theme_color_override("font_color", UiTheme.ACCENT)
		side.add_child(note)


func _button(msgid: String, cb: Callable) -> Button:
	var b := UiTheme.button(msgid, func() -> void: pass, "MenuEntry", Vector2(340, 44))
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	b.pressed.connect(func() -> void:
		_back_to = b
		cb.call())
	_menu.add_child(b)
	return b


func _panels() -> Array[Control]:
	return [settings, saves, credits, new_game, together]


func show_menu() -> void:
	for p: Control in _panels():
		p.visible = false
	_side.visible = true
	_refresh_continue_text()
	var to := _back_to if _back_to != null and not _back_to.disabled else (continue_button if continue_button.visible else _menu.get_child(2) as Button)
	to.grab_focus()


func _refresh_continue_text() -> void:
	var latest := SaveSystem.latest_slot()
	continue_button.disabled = latest.is_empty()
	continue_button.visible = not latest.is_empty()  # 처음 켠 사람에게는 새 게임이 첫 줄
	_continue_info.get_parent_control().visible = not latest.is_empty()
	_load_button.disabled = SaveSystem.slots().is_empty()
	_continue_info.text = "" if latest.is_empty() else "%s\n%s · %s" % [SaveSystem.describe(latest), SaveSystem.slot_name(latest), UiTheme.local_time(SaveSystem.saved_at(latest))]


## 설정에서 언어를 바꾸면 메뉴 글자를 다시 쓴다(설정 화면은 스스로 다시 씀).
func _on_language_changed() -> void:
	for p: Control in [_side, new_game, saves, credits, together]:
		L.retranslate(p)
	_refresh_continue_text()


func _open(panel: Control) -> void:
	_side.visible = false
	panel.visible = true


func _on_continue() -> void:
	_load(SaveSystem.latest_slot())


func _load(slot: String) -> void:
	SaveSystem.pending_load_slot = slot
	SaveSystem.pending_new_game = false
	LoadingScreen.enter_world(get_tree())


func _on_new_game() -> void:
	_open(new_game)
	new_game.open()


func start_new_game(island_seed: int) -> void:
	SaveSystem.pending_load_slot = ""
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = island_seed
	SaveSystem.pending_drop_on_death = new_game.drop_on_death()
	LoadingScreen.enter_world(get_tree())


func _on_together() -> void:
	_open(together)
	together.open()


## 저장한 섬(또는 새 섬)을 열고 바로 방을 만든다.
func _host(slot: String, room: Dictionary) -> void:
	Net.pending_room = room
	if slot.is_empty():
		start_new_game(-1)
	else:
		_load(slot)


## 함께 하던 방이 끝나서 여기로 왔으면 까닭을 알린다.
func _tell_ended() -> void:
	var why := Net.ended
	Net.ended = ""
	if Net.back.active:  # 저절로 끊겼으면 다시 이어 보는 것을 보여 준다
		_open(together)
		together.open_return()
		return
	var again := [["다시 들어가기", func() -> void:
		_open(together)
		together.open_again(Net.last_visit), "PrimaryButton"]] if why != "kicked" else []
	ConfirmBox.ask(self, "방에서 나왔습니다", RoomDoor.reason_text(why), again, "닫기")


func open_saves() -> void:
	_open(saves)
	saves.open(self)


func _on_settings() -> void:
	_open(settings)
	settings.open()


func _on_credits() -> void:
	_open(credits)
	credits.open()


## Esc·B: 열린 창을 닫고 메뉴로.
func _unhandled_input(event: InputEvent) -> void:
	if not (event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse")):
		return
	if settings.visible:
		settings.close_panel()
	elif not _side.visible:
		show_menu()
	else:
		return
	get_viewport().set_input_as_handled()
