## 시작 메뉴: 이어하기(가장 최근 저장)·새 게임·설정·종료. 실행 파일의 첫 장면.
## "-- --selfcheck"로 실행하면 바로 월드로 넘어가 자체 점검을 한다.
extends Control

const WORLD_SCENE := "res://game/world/open_world.tscn"

var continue_button: Button
var settings: SettingsPanel
var _menu: VBoxContainer


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	if OS.get_cmdline_user_args().has("--selfcheck"):
		get_tree().change_scene_to_file.call_deferred(WORLD_SCENE)
		return
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	get_tree().paused = false
	var bg := ColorRect.new()
	bg.color = Color(0.06, 0.07, 0.07)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(center)
	_menu = VBoxContainer.new()
	_menu.add_theme_constant_override("separation", 12)
	center.add_child(_menu)
	var title := Label.new()
	title.text = "ZSGame (가제)"
	title.add_theme_font_size_override("font_size", 48)
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_menu.add_child(title)
	var sub := Label.new()
	sub.text = "오픈월드 좀비 생존 · 프로토타입"
	sub.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	sub.modulate = Color(0.75, 0.75, 0.75)
	_menu.add_child(sub)
	_menu.add_child(Control.new())
	continue_button = _button("이어하기", _on_continue)
	var latest := SaveSystem.latest_slot()
	continue_button.disabled = latest.is_empty()
	if not latest.is_empty():
		var t := SaveSystem.saved_at(latest)
		continue_button.text = "이어하기 (%s)" % Time.get_datetime_string_from_unix_time(t + _tz_offset_sec(), true)
	_button("새 게임", _on_new_game)
	_button("설정", _on_settings)
	_button("종료", func() -> void: Sfx.quit_game())
	var ver := Label.new()
	ver.text = "v%s" % ProjectSettings.get_setting("application/config/version", "?")
	ver.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
	ver.position = Vector2(-120, -36)
	ver.modulate = Color(0.6, 0.6, 0.6)
	add_child(ver)
	settings = SettingsPanel.new()
	settings.visible = false
	settings.closed.connect(func() -> void: _menu.visible = true)
	center.add_child(settings)
	(continue_button if not continue_button.disabled else _menu.get_child(4) as Button).grab_focus()


static func _tz_offset_sec() -> int:
	return int(Time.get_time_zone_from_system().get("bias", 0)) * 60


func _button(text: String, cb: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.custom_minimum_size = Vector2(320, 46)
	b.add_theme_font_size_override("font_size", 20)
	b.pressed.connect(func() -> void:
		Sfx.play_ui("ui_click")
		cb.call())
	_menu.add_child(b)
	return b


func _on_continue() -> void:
	SaveSystem.pending_load_slot = SaveSystem.latest_slot()
	SaveSystem.pending_new_game = false
	get_tree().change_scene_to_file(WORLD_SCENE)


func _on_new_game() -> void:
	SaveSystem.pending_load_slot = ""
	SaveSystem.pending_new_game = true
	get_tree().change_scene_to_file(WORLD_SCENE)


func _on_settings() -> void:
	_menu.visible = false
	settings.refresh()
	settings.visible = true
