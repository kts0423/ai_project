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
	m.start_pressed.connect(start_run.bind("normal"))
	m.endless_pressed.connect(start_run.bind("endless"))
	_swap(_wrap_ui(m))


var last_mode := "normal"


func start_run(mode: String = "") -> void:
	if mode != "":
		last_mode = mode
	var r := RunScene.new()
	r.mode = last_mode
	r.stage = GameData.selected_stage
	r.run_finished.connect(show_result)
	_swap(r)


func show_result(stats: Dictionary) -> void:
	var res := ResultScreen.new()
	res.stats = stats
	res.retry_pressed.connect(start_run.bind(""))
	res.menu_pressed.connect(show_menu)
	_swap(_wrap_ui(res))
