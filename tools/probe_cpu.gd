## 어느 스크립트가 프레임마다 CPU를 얼마나 쓰는지(개발용, 게임에 포함 안 됨): 자리마다 스크립트 종류를 하나씩 멈춰 보고
## 줄어든 시간을 적는다. 화면 없이 1초 60프레임으로 돈다(그리기 비용은 안 들어감).
## 실행: godot --headless --path . res://tools/probe_cpu.tscn -- --spot=city --hour=15 [--sec=1.2] [--min=0.05] [--slot=quicksave]
extends Node

var args := {"spot": "city", "hour": "15", "sec": "1.2", "min": "0.05"}
var world: Node3D
var player: Player
var cm: ChunkManager
var _begin := 0
var _us: PackedInt64Array = []


func _ready() -> void:
	process_priority = 1000000
	process_mode = Node.PROCESS_MODE_ALWAYS
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		if kv.size() == 2:
			args[kv[0]] = kv[1]
	Settings.reset_to_defaults()
	Engine.max_fps = 60
	WorldTime.set_hour(float(args["hour"]))
	WorldTime.force_weather("clear")
	if args.has("slot"):  # user://saves에 넣어 둔 저장을 펼치고 그 자리에서 잰다
		SaveSystem.pending_load_slot = str(args["slot"])
	world = load("res://game/world/open_world.tscn").instantiate()
	world.set("autosave_sec", 0.0)
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	get_tree().physics_frame.connect(_mark)
	get_tree().process_frame.connect(_mark)
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	if not args.has("slot"):
		var at := DrawCuts.stand(cm.gen, player.global_position, str(args["spot"]))
		player.global_position = at[0]
		player.rotation.y = at[1]
	cm.load_around_now(player.global_position, 1)
	var calm := 0
	while calm < 90:
		await get_tree().physics_frame
		calm = calm + 1 if cm._pending.is_empty() and cm._collision_queue.is_empty() else 0
	await get_tree().create_timer(6.0).timeout  # 길찾기 굽기와 좀비가 자리를 잡을 때까지
	await _probe()
	get_tree().quit()


func _mark() -> void:
	if _begin == 0:
		_begin = Time.get_ticks_usec()


func _process(_delta: float) -> void:
	_us.append(Time.get_ticks_usec() - _begin)
	_begin = 0


func _measure(sec: float) -> float:
	await get_tree().process_frame
	_us.clear()
	await get_tree().create_timer(sec).timeout
	var v := Array(_us)
	v.sort()
	var cut: Array = v.slice(0, int(v.size() * 0.9))  # 가끔 튀는 프레임은 뺀다
	return cut.reduce(func(a: int, b: int) -> int: return a + b, 0) / 1000.0 / maxi(1, cut.size())


func _probe() -> void:
	var by := {}
	for n: Node in get_tree().root.find_children("*", "", true, false):
		if n == self or n.get_script() == null or not (n.is_physics_processing() or n.is_processing()):
			continue
		var id := str((n.get_script() as Script).resource_path).get_file()
		if not by.has(id):
			by[id] = []
		by[id].append(n)
	var rows: Array = []
	var before := await _measure(float(args["sec"]) * 2.0)
	var first := before
	for id: String in by:
		var was: Array = by[id].map(func(n: Node) -> Array: return [n, n.is_processing(), n.is_physics_processing()])
		for w: Array in was:
			w[0].set_process(false)
			w[0].set_physics_process(false)
		var t := await _measure(float(args["sec"]))
		for w: Array in was:
			if is_instance_valid(w[0]):
				w[0].set_process(w[1])
				w[0].set_physics_process(w[2])
		var after := await _measure(float(args["sec"]) * 0.6)
		rows.append([(before + after) * 0.5 - t, id, was.size()])
		before = after
	for id: String in by:
		for n: Variant in by[id]:
			if is_instance_valid(n):
				n.set_process(false)
				n.set_physics_process(false)
	var rest := await _measure(1.0)
	rows.sort_custom(func(a: Array, b: Array) -> bool: return a[0] > b[0])
	print("[%s] 모두 %.2fms → 마지막 %.2fms, 스크립트를 모두 멈추면 %.2fms" % [args["spot"], first, before, rest])
	for r: Array in rows:
		if r[0] >= float(args["min"]):
			print("  %-28s %5.2fms (%d개)" % [r[1], r[0], r[2]])
