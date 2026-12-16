extends Node
## 온라인 랭킹 화면 스크린샷 (로컬 Firebase Emulator 필요).
## 실행: xvfb-run -a godot --path . --rendering-driver opengl3 res://tests/online_ui_tour.tscn -- <출력폴더>
## 결과: ranking_join.png(참여 전) / ranking_board.png(참여 후) / result_rank.png(무한 모드 결과)

const O := preload("res://scripts/autoload/online.gd")
const CFG := {"api_key": "fake-api-key", "project_id": "demo-mallang",
	"auth_emulator": "127.0.0.1:9099", "firestore_emulator": "127.0.0.1:8080"}
const NAMES := ["콩떡대장", "Mochi", "별사탕러버", "두부두부", "jelly_king", "말랑말랑", "보스헌터", "새벽한시",
	"딸기우유", "pudding", "구름빵", "뽀짝"]
const CHARS := ["mallang", "kong", "berry", "mallang"]

var main
var out_dir := "user://"
var fails := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out_dir = args[0]
	_run.call_deferred()


func _shot(file: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(file))
	print("saved ", file)


func _wait(sec: float) -> void:
	await get_tree().create_timer(sec).timeout


func _run() -> void:
	var tmp: Node = O.new()
	tmp.local_path = "user://online_tour_tmp.cfg"
	add_child(tmp)
	tmp.configure(CFG)
	await tmp._request(HTTPClient.METHOD_DELETE, "http://127.0.0.1:8080/emulator/v1/projects/demo-mallang/databases/(default)/documents", PackedStringArray(), "")
	await tmp._request(HTTPClient.METHOD_DELETE, "http://127.0.0.1:9099/emulator/v1/projects/demo-mallang/accounts", PackedStringArray(), "")
	# 다른 게스트 12명
	for i in NAMES.size():
		var c: Node = O.new()
		c.local_path = "user://online_tour_%d.cfg" % i
		add_child(c)
		c.reset_local()
		c.configure(CFG)
		var t := 1500.0 - i * 97.0
		var r: Dictionary = await c.join(NAMES[i], O.make_record(t, int(t / 150.0), 20 + i, 3000 - i * 100, CHARS[i % CHARS.size()]))
		if not r["ok"]:
			fails += 1
			print("FAIL seed ", NAMES[i], " ", r)
	GameData.reset_save()
	GameData.tutorial_done = true
	GameData.max_stage = 3
	GameData.total_runs = 5
	GameData.best_endless_time = 431.0
	GameData.best_endless_bosses = 2
	Online.reset_local()
	Online.configure(CFG)
	main = load("res://scripts/main.gd").new()
	add_child(main)
	await _wait(0.6)
	var menu = main.current.get_child(0)
	menu._open_ranking()
	await _wait(1.5)
	await _shot("ranking_join.png")
	# 닉네임 입력 후 참여 (예전 기록 7:11 이 함께 올라감)
	var edit: LineEdit = menu.popup.find_child("NickEdit", true, false)
	edit.text = "말랑"
	(menu.popup.find_child("NickOk", true, false) as Button).pressed.emit()
	await _wait(2.5)
	if not Online.is_joined() or Online.submitted.get("time_ds", 0) != 4310:
		fails += 1
		print("FAIL join from UI ", Online.submitted)
	await _shot("ranking_board.png")
	menu._close_popup()
	# 무한 모드 결과: 새 기록 → 순위 표시
	main.show_result({"victory": false, "time": 905.3, "level": 33, "kills": 2400, "mode": "endless", "bosses": 6,
		"coins_raw": 300, "coins": 480, "bonus": 180, "records": {"endless_time": true}, "stage": 1, "char": "berry"})
	await _wait(3.0)
	var res = main.current.get_child(0)
	if res.rank_label == null or not res.rank_label.text.contains("위"):
		fails += 1
		print("FAIL result rank label: ", res.rank_label.text if res.rank_label else "null")
	await _shot("result_rank.png")
	Online.reset_local()
	print("RESULT OK" if fails == 0 else "RESULT FAIL (%d)" % fails)
	get_tree().quit()
