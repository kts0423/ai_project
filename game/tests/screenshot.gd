extends Node
## 렌더링 확인용: 메뉴 → 전투 화면을 PNG로 저장합니다.
## 실행: godot --path . res://tests/screenshot.tscn -- <출력폴더>

var main
var t := 0.0
var step := 0
var out_dir := "user://"


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out_dir = args[0]
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _shot(name: String) -> void:
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(name))
	print("saved ", name)


func _process(delta: float) -> void:
	t += delta
	if step == 0 and t > 1.0:
		_shot("menu.png")
		main.start_run()
		step = 1
		t = 0.0
	elif step == 1 and t > 6.0:
		_shot("run.png")
		main.current._gain_xp(30)
		step = 2
		t = 0.0
	elif step == 2 and t > 1.0:
		_shot("levelup.png")
		main.show_result({"victory": true, "time": 185.0, "level": 12, "kills": 640, "coins_raw": 30, "coins": 80,
			"records": {"time": true, "level": true, "kills": false}})
		step = 3
		t = 0.0
	elif step == 3 and t > 1.6:
		_shot("result.png")
		get_tree().quit()


func _dump(n: Node, d: int) -> void:
	if d > 5:
		return
	var info := ""
	if n is Control:
		info = "pos=%s size=%s vis=%s" % [n.position, n.size, n.is_visible_in_tree()]
	print("  ".repeat(d), n.get_class(), " ", n.name, " ", info)
	for c in n.get_children():
		_dump(c, d + 1)
