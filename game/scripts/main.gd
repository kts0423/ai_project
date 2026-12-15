extends Node
## 화면 전환: 메인 메뉴(상점) -> 한 판(Run) -> 결과 화면

const MenuScreen := preload("res://scripts/ui/menu.gd")
const RunScene := preload("res://scripts/run/run.gd")
const ResultScreen := preload("res://scripts/ui/result.gd")

var current: Node
var fade: ColorRect


func _ready() -> void:
	# 화면이 바뀔 때 크림색으로 덮였다가 부드럽게 걷히는 전환 효과
	var fl := CanvasLayer.new()
	fl.layer = 60
	add_child(fl)
	fade = ColorRect.new()
	fade.color = Color("fff6ea")
	fade.mouse_filter = Control.MOUSE_FILTER_IGNORE
	fade.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	fade.process_mode = Node.PROCESS_MODE_ALWAYS
	fl.add_child(fade)
	show_menu()


## 휴대폰 뒤로가기 버튼과 앱 전환 처리
func _notification(what: int) -> void:
	match what:
		NOTIFICATION_WM_GO_BACK_REQUEST:
			_on_back()
		NOTIFICATION_APPLICATION_FOCUS_OUT, NOTIFICATION_APPLICATION_PAUSED:
			# 전화가 오거나 홈으로 나가면 자동으로 일시정지하고 저장합니다.
			if current is RunScene and not current.finished and not current.hud.is_paused and not current.levelup.visible:
				current.hud.toggle_pause()
			GameData.save_game()
		NOTIFICATION_WM_CLOSE_REQUEST:
			GameData.save_game()


var _back_t := 0


func _on_back() -> void:
	if current is RunScene:
		var r = current
		if r.finished or r.levelup.visible:
			return
		r.hud.toggle_pause()
		return
	var ui: Node = current.get_child(0) if current and current.get_child_count() > 0 else null
	if ui != null and ui.has_method("handle_back") and ui.handle_back():
		return
	# 메뉴에서 2초 안에 두 번 누르면 종료
	var now := Time.get_ticks_msec()
	if now - _back_t < 2000:
		GameData.save_game()
		get_tree().quit()
		return
	_back_t = now
	if ui != null and ui.has_method("show_toast"):
		ui.show_toast("한 번 더 누르면 종료돼요")


func _swap(n: Node) -> void:
	get_tree().paused = false
	Engine.time_scale = 1.0  # 멈칫 연출 중에 화면이 바뀌어도 느린 시간이 남지 않게
	if current:
		current.queue_free()
	current = n
	add_child(n)
	if fade:
		fade.modulate.a = 1.0
		fade.visible = true
		var tw := fade.create_tween()
		tw.tween_property(fade, "modulate:a", 0.0, 0.3).set_ease(Tween.EASE_OUT)
		tw.tween_callback(func(): fade.visible = false)  # 다 걷히면 그리지 않음


## UI 화면은 CanvasLayer 에 담아 이전 판의 카메라 위치에 영향받지 않게 합니다.
func _wrap_ui(c: Control) -> CanvasLayer:
	var layer := CanvasLayer.new()
	layer.add_child(c)
	return layer


func show_menu() -> void:
	var m := MenuScreen.new()
	m.start_pressed.connect(start_run.bind("normal"))
	m.endless_pressed.connect(start_run.bind("endless"))
	m.daily_pressed.connect(start_run.bind("daily"))
	_swap(_wrap_ui(m))


var last_mode := "normal"


func start_run(mode: String = "") -> void:
	if mode != "":
		last_mode = mode
	var r := RunScene.new()
	r.mode = last_mode
	r.stage = GameData.daily_stage() if last_mode == "daily" else GameData.selected_stage
	r.hard = last_mode == "normal" and GameData.hard_active(r.stage)
	r.run_finished.connect(show_result)
	_swap(r)


func show_result(stats: Dictionary) -> void:
	var res := ResultScreen.new()
	res.stats = stats
	res.retry_pressed.connect(start_run.bind(""))
	res.menu_pressed.connect(show_menu)
	_swap(_wrap_ui(res))
