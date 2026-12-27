## 좀비 모델 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 종류별 모델 줄 세우기, 동작(걷기·뛰기·공격·비명·자폭·죽음).
## 실행: godot --path . res://tools/capture_zombies.tscn -- --out=/경로
extends Node

var out_dir := "user://captures"
var world: Node3D
var player: Player
var sp: ZombieSpawner
var cm: ChunkManager
var specials_only := false
var pick: PackedStringArray = []
const TYPES := ["walker", "runner", "screamer", "brute", "bloater"]
const SPECIALS := ["spitter", "armored", "tyrant", "soldier", "worker", "researcher", "subject"]


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg == "--specials":  # 특수 좀비 3종과 병사 좀비만
			specials_only = true
		elif arg.begins_with("--pick="):  # 고른 종류만 앞·옆모습
			specials_only = true
			pick = arg.substr(7).split(",")
	DirAccess.make_dir_recursive_absolute(out_dir)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(15.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	sp = world.get_node("ZombieSpawner")
	cm = world.get_node("ChunkManager")
	world.get_node("EnvironmentController").apply_now()
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	await _frames(120)
	await _wait_nav()
	var base := Vector3(0, _h(0, 0) + 0.05, 0)
	player.global_position = base
	await _frames(5)
	if specials_only:
		await _capture_specials(base)
		Sfx.quit_game(0)
		return
	# 1) 줄 세우기: 서 있는 다섯 종류(왼쪽부터 걷는 좀비, 러너, 비명꾼, 브루트, 자폭꾼)
	var zs: Array[Zombie] = []
	for i in TYPES.size():
		var x := (i - 2) * 1.9
		var z := sp.spawn(TYPES[i], Vector3(x, _h(x, -6) + 0.1, -6), 100 + i)
		_freeze_idle(z)
		z.face(base)
		zs.append(z)
	_look(base, Vector3(0, base.y + 1.0, -6), -0.08)
	await _physics(40)
	await _shot("zq_01_lineup")
	# 2) 비스듬히 옆에서
	var side := Vector3(5.5, 0, -2.0)
	side.y = _h(side.x, side.z) + 0.05
	_look(side, Vector3(0, side.y + 0.9, -6), -0.1)
	await _physics(10)
	await _shot("zq_02_side")
	# 3) 동작: 걷는 좀비 걷기, 러너 뛰기, 비명꾼 비명, 브루트 공격, 자폭꾼 심지
	_look(base, Vector3(0, base.y + 1.0, -6), -0.08)
	var walker := zs[0]
	var runner := zs[1]
	for z in [walker, runner]:
		z.global_position.z = -9.0
		z.set_physics_process(false)  # 캡처가 직접 움직이고 애니메이션을 돌린다
	zs[2].figure.scream_anim = 1.0
	zs[3].figure.attack_anim = 1.0
	zs[4]._light_fuse()
	zs[4].fuse_left = 99.0
	for i in 22:
		await get_tree().physics_frame
		_drive(walker, 1.0)
		_drive(runner, 4.5)
	await _shot("zq_03_actions")
	print("ACTIONS ", TYPES.map(func(t: String) -> String: return t + "=" + zs[TYPES.find(t)].figure.current_action()))
	# 4) 죽음: 걷는 좀비·브루트 쓰러짐
	zs[4].fuse_left = -1.0
	zs[4].figure.refresh_look()
	for z in [walker, runner]:
		z.set_physics_process(true)
		_freeze_idle(z)
	zs[0].take_damage(9999.0)
	zs[3].take_damage(9999.0)
	await _physics(70)
	await _shot("zq_04_dead")
	# 5) 밤(손전등 없음, 달빛·안개)
	WorldTime.set_hour(21.5)
	world.get_node("EnvironmentController").apply_now()
	for i in [1, 2, 4]:
		zs[i].figure.scream_anim = 0.0
	await _physics(10)
	await _shot("zq_05_night")
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


## 산성꾼·철갑꾼·폭군·병사 좀비: 앞모습, 옆모습, 산성 침과 웅덩이, 폭군의 준비 동작과 체력 막대.
func _capture_specials(base: Vector3) -> void:
	var zs: Array[Zombie] = []
	var kinds: Array = SPECIALS if pick.is_empty() else Array(pick)
	for i in kinds.size():
		var x := (i - 1) * 1.8
		var z := sp.spawn(kinds[i], Vector3(x, _h(x, -4) + 0.1, -4), 200 + i)
		_freeze_idle(z)
		z.face(base)
		zs.append(z)
	_look(base, Vector3(0, base.y + 1.0, -4), -0.12)
	await _physics(40)
	await _shot("sp_01_front")
	var side := Vector3(4.2, 0, -2.0)
	side.y = _h(side.x, side.z) + 0.05
	_look(side, Vector3(0, side.y + 0.9, -4), -0.1)
	await _physics(10)
	await _shot("sp_02_side")
	_look(base, Vector3(0, base.y + 1.0, -4), -0.12)
	if not pick.is_empty():
		return
	zs[0].skills._begin("ranged", base + Vector3(-1.5, 0.2, -2.0), 0.75, false)
	zs[2].skills._begin("slam", base + Vector3(1.5, 0, -2.0), 0.8, false)
	await _physics(28)
	await _shot("sp_03_windup")
	await _physics(34)
	await _shot("sp_04_release")


## AI 판단을 멈추고 서 있게 한다(모델 애니메이션은 계속).
func _freeze_idle(z: Zombie) -> void:
	z._set_state(Zombie.State.IDLE)
	z.idle_left = 1e9
	z.think_left = 1e9


## 캡처용: 좀비 한 마리를 앞(+Z, 카메라 쪽)으로 지정 속도로 움직이며 그 속도의 애니메이션을 재생한다.
func _drive(z: Zombie, speed: float) -> void:
	z.global_position += Vector3(0, 0, speed / float(Engine.physics_ticks_per_second))
	z.face(z.global_position + Vector3(0, 0, 1))
	z.figure.view_dist = 5.0
	z.figure.animate(1.0 / float(Engine.physics_ticks_per_second), speed)


func _h(x: float, z: float) -> float:
	return cm.gen.height(x, z)


func _look(pos: Vector3, at: Vector3, pitch: float) -> void:
	player.global_position = pos
	player.velocity = Vector3.ZERO
	var to := at - pos
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = pitch


func _wait_nav() -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 30000:
		var all := true
		for w in cm.wanted_chunks(player.global_position):
			all = all and cm.chunks.has(w) and cm.chunks[w].is_nav_on_map()
		if all:
			return
		await get_tree().process_frame


func _frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func _physics(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot(name: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png("%s/%s.png" % [out_dir, name])
	print("shot ", name)
