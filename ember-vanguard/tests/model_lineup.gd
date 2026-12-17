extends SceneTree
## 3D 모델 라인업 렌더 (검증용). 실행: godot --path . --rendering-driver opengl3 -s res://tests/model_lineup.gd -- --set=heroes|mobs --out=경로.png [--yaw=도(90=뒷모습)]
var frames := 0
var sv: SubViewport
var out := "/home/user/shots/lineup.png"
var models: Array = []

func _init():
	var args := OS.get_cmdline_user_args()
	var set_name := "heroes"
	var pitch := 45.0
	var dist := 9.0
	var w := 1440
	var h := 900
	var yaw_arg := INF
	for a in args:
		if a.begins_with("--yaw="): yaw_arg = float(a.substr(6))
		if a.begins_with("--set="): set_name = a.substr(6)
		if a.begins_with("--out="): out = a.substr(6)
		if a.begins_with("--pitch="): pitch = float(a.substr(8))
		if a.begins_with("--dist="): dist = float(a.substr(7))
	sv = SubViewport.new()
	sv.size = Vector2i(w, h)
	sv.msaa_3d = Viewport.MSAA_4X
	sv.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	sv.own_world_3d = true
	root.add_child(sv)
	var cam := Camera3D.new()
	cam.fov = 30
	sv.add_child(cam)
	var pr := deg_to_rad(pitch)
	cam.transform = Transform3D(Basis(), Vector3(0, 0.7 + dist * sin(pr), dist * cos(pr))).looking_at(Vector3(0, 0.7, 0), Vector3.UP)
	var sun := DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.rotation_degrees = Vector3(-55, -40, 0)
	sun.light_energy = 1.0
	sun.light_color = Color(1.0, 0.97, 0.9)
	sv.add_child(sun)
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.55, 0.75, 0.95)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.78, 0.95)
	env.ambient_light_energy = 0.45
	env.glow_enabled = true
	env.glow_intensity = 0.7
	env.glow_bloom = 0.05
	env.glow_hdr_threshold = 1.0
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 6.0
	var we := WorldEnvironment.new()
	we.environment = env
	sv.add_child(we)
	var ground := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(60, 40)
	ground.mesh = pm
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color(0.55, 0.78, 0.42)
	ground.material_override = gm
	sv.add_child(ground)
	var keys: Array
	if set_name == "heroes":
		keys = ["guardian", "berserker", "swordsman", "archer", "rogue", "elementalist", "shaman", "healer"]
	else:
		keys = ["mon_slime", "mon_mushroom", "mon_bat", "mon_scorpion", "mon_imp", "mon_wisp", "mon_goblin", "mon_yeti", "boss_stage", "boss_moss", "boss_raid"]
	var n := keys.size()
	var spacing := 1.25 if set_name == "heroes" else 1.15
	for i in n:
		var m: Model3D = CharModels.hero(keys[i]) if set_name == "heroes" else CharModels.mob(keys[i])
		sv.add_child(m)
		m.position = Vector3((i - (n - 1) / 2.0) * spacing, 0, 0)
		var yaw := -40.0 if set_name == "heroes" else -140.0
		if yaw_arg != INF:
			yaw = yaw_arg
		m.rotation_degrees.y = yaw
		if keys[i].begins_with("boss"):
			m.scale = Vector3.ONE * 1.0
		m.apply({}, 0.0)
		models.append(m)

func _process(dt):
	frames += 1
	for m in models:
		m.apply({}, 0.0)
	if frames == 20:
		var img := sv.get_texture().get_image()
		img.save_png(out)
		print("saved ", out)
		quit()
	return false
