extends Node
## 몬스터 도감 캡처: 모든 잡몹과 보스를 한 화면에 세워 놓고 찍습니다.
## 실행: godot --path . --rendering-driver opengl3 res://tests/gallery.tscn -- <출력폴더>

var main
var run
var t := 0.0
var step := 0
var out_dir := "user://"
var placed: Array = []


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out_dir = args[0]
	main = load("res://scripts/main.gd").new()
	add_child(main)
	main.start_run("endless")
	run = main.current
	run.player.max_hp = 1000000.0
	run.player.hp = 1000000.0
	run.player.weapons.clear()
	run.next_swarm = 99999.0
	run.next_elite = 99999.0
	run.next_boss_time = 99999.0


func _place(kinds: Array, cols: int, spacing: Vector2, origin: Vector2) -> void:
	for e in placed:
		e.dead = true
		e.visible = false
	placed.clear()
	for i in kinds.size():
		var p: Vector2 = run.player.position + origin + Vector2(i % cols, i / cols) * spacing
		var e = run._spawn_enemy(kinds[i], p)
		e.speed = 0.0
		e.ai_t = 9999.0
		e.ai_t2 = -9999.0
		placed.append(e)


func _process(delta: float) -> void:
	t += delta
	run.spawn_acc = 0.0
	for e in run.enemies:
		if not placed.has(e):
			e.dead = true
			e.visible = false
	for e in placed:
		e.target = run.player
	match step:
		0:
			if t > 0.3:
				_place(["jelly", "bat", "mush", "rock", "dasher", "spitter", "splitter", "minijelly", "ghost", "bomber", "tank", "elite"],
					3, Vector2(170, 130), Vector2(-170, -520))
				step = 1
				t = 0.0
		1:
			if t > 1.0:
				_shot("gallery_mobs.png")
				run.player.position += Vector2(0, 2000)
				_place(["boss", "queen", "golem", "owl"], 2, Vector2(300, 360), Vector2(-150, -330))
				step = 2
				t = 0.0
		2:
			if t > 1.0:
				_shot("gallery_bosses.png")
				get_tree().quit()


func _shot(file: String) -> void:
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(file))
	print("saved ", file)
