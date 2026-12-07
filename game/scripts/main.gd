extends Node
## 화면 전환: 메인 메뉴(상점) -> 한 판(Run) -> 결과 화면

const MenuScreen := preload("res://scripts/ui/menu.gd")
const RunScene := preload("res://scripts/run/run.gd")
const ResultScreen := preload("res://scripts/ui/result.gd")

var current: Node


func _ready() -> void:
	show_menu()


func _swap(n: Node) -> void:
	get_tree().paused = false
	if current:
		current.queue_free()
	current = n
	add_child(n)


## UI 화면은 CanvasLayer 에 담아 이전 판의 카메라 위치에 영향받지 않게 합니다.
func _wrap_ui(c: Control) -> CanvasLayer:
	var layer := CanvasLayer.new()
	layer.add_child(c)
	return layer


func show_menu() -> void:
	var m := MenuScreen.new()
	m.start_pressed.connect(start_run)
	_swap(_wrap_ui(m))


func start_run() -> void:
	var r := RunScene.new()
	r.run_finished.connect(show_result)
	r.quit_to_menu.connect(show_menu)
	_swap(r)


func show_result(stats: Dictionary) -> void:
	var res := ResultScreen.new()
	res.stats = stats
	res.retry_pressed.connect(start_run)
	res.menu_pressed.connect(show_menu)
	_swap(_wrap_ui(res))
