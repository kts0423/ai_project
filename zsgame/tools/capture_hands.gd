## 1인칭 손·무기 자세 확인용 캡처(개발용, 게임에 포함 안 됨): 월드 없이 플레이어만 놓고 손에 드는 물건과 맨손을 한 장에 모은다.
## 실행: godot --path . res://tools/capture_hands.tscn -- --out=/경로/파일.png [--pose=rest|swing|reload|aim|bow] [--only=id,…]
## swing·reload는 동작 진행도별로 한 줄씩. 부착물은 "rifle+suppressor+sight_scope"처럼 id 뒤에 이어 적는다.
extends Node3D

const TILE := Vector2i(480, 270)
const WEAPONS := ["", "knife", "pipe", "wood_club", "stone_axe", "fire_axe", "barbed_bat", "saw_bat", "spear", "pistol", "smg", "rifle", "sniper_rifle", "shotgun", "bow", "crossbow", "stone_pickaxe", "iron_axe", "iron_pickaxe", "hammer", "pipe_bomb"]
const GUNS := ["pistol", "smg", "rifle", "sniper_rifle", "shotgun", "crossbow"]

var out := "user://hands.png"
var pose := "rest"
var only: PackedStringArray = []


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out = arg.substr(6)
		elif arg.begins_with("--pose="):
			pose = arg.substr(7)
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
	# 창 설정(전체 화면·가장 작은 크기)과 상관없이 한 장이 TILE 크기로 나오게
	get_window().mode = Window.MODE_WINDOWED
	get_window().content_scale_mode = Window.CONTENT_SCALE_MODE_DISABLED
	get_window().min_size = Vector2i.ZERO
	get_window().size = TILE
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.55, 0.63, 0.7)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.7, 0.75, 0.8)
	env.ambient_light_energy = 0.6
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 40, 0)
	add_child(sun)
	var floor_body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(shape)
	add_child(floor_body)
	var player: Player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	var vm := player.view_model
	vm.set_process(false)
	player.set_process(false)
	player.set_physics_process(false)
	var steps: Array = [0.0]
	var ids: Array = Array(only) if not only.is_empty() else WEAPONS.duplicate()
	if pose == "swing":
		steps = [0.0, 0.16, 0.3, 0.45, 0.7]
		ids = ids.filter(func(id: String) -> bool: return not GUNS.has(id.get_slice("+", 0)))
	elif pose == "reload":
		steps = [0.0, 0.2, 0.4, 0.65, 0.8]
		ids = ids.filter(func(id: String) -> bool: return GUNS.has(id.get_slice("+", 0)) or id == "spear")
	elif pose == "aim":  # 총을 눈앞으로 올리는 세 순간
		steps = [0.0, 0.5, 1.0]
		ids = ids.filter(func(id: String) -> bool: return GUNS.has(id.get_slice("+", 0)) or id == "spear")
	elif pose == "bow":  # 내린 활, 반쯤·다 당김, 쏜 뒤 새 화살을 거는 세 순간
		steps = [0.0, 0.5, 1.0, 1.15, 1.4, 1.7]
		ids = ["bow"]
	var cols := 3 if pose == "bow" else 4 if pose == "rest" else steps.size()
	var count := ids.size() * steps.size()
	var sheet := Image.create(TILE.x * cols, TILE.y * ceili(count / float(cols)), false, Image.FORMAT_RGB8)
	var n := 0
	for spec: String in ids:
		var id := spec.get_slice("+", 0)
		player.equipped_id = id
		vm.fitted = Array(spec.split("+")).slice(1)
		for p: float in steps:
			vm.show_item(id, false)
			if pose == "swing":
				vm.play_attack(0.5)
				vm.swing.time = p * vm.swing.length
			elif pose == "reload":
				vm.set_reload(p)
			elif pose == "aim":
				vm.set_aim(p)
			elif pose == "bow":
				vm.set_bow(minf(p, 1.0), "stone_arrow")
				if p > 1.0:
					vm.play_loose(0.55)
					vm.sway.bump.stop()
					vm.sway.twist.stop()
					vm._nock = p - 1.0
			if vm.crossbow != null:
				vm.set_bolt("bolt_iron" if pose != "reload" else "", "bolt_iron")
			vm.apply_pose()
			await get_tree().create_timer(4.0 if n == 0 else 0.4).timeout  # 셰이더가 준비될 때까지
			await RenderingServer.frame_post_draw
			var img := get_viewport().get_texture().get_image()
			img.convert(Image.FORMAT_RGB8)
			sheet.blit_rect(img, Rect2i(Vector2i.ZERO, TILE), Vector2i(n % cols, n / cols) * TILE)
			n += 1
	sheet.save_png(out)
	print("저장: ", out)
	get_tree().quit()
