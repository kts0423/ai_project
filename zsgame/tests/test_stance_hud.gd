## 웅크리기·눈높이·시야각과 화면 배치(나침반, 오른쪽 아래 생존 수치, 조작 안내).
extends TestCase

var world: Node3D
var player: Player
var hud: Node


func before_each() -> void:
	world = load("res://game/world/test_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	hud = world.get_node("HUD")
	await physics_frames(30)


func after_each() -> void:
	Settings.reset_to_defaults()
	EventBus.ui_blocking_changed.emit(false)


func _block(size: Vector3, at: Vector3) -> void:
	var b := StaticBody3D.new()
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = size
	c.shape = s
	b.add_child(c)
	world.add_child(b)
	b.global_position = player.global_position + at


func _eye() -> float:
	return player.get_eye_position().y - player.global_position.y


func test_crouch_lowers_eye_and_slows() -> void:
	assert_almost(_eye(), Player.EYE_STAND, 0.03, "선 눈높이")
	player.crouch_input = true
	player.sprint_input = true
	player.move_input = Vector2(0, 1)
	await physics_frames(60)
	assert_true(player.is_crouching)
	assert_false(player.is_sprinting, "웅크린 채로는 달리지 않음")
	assert_almost(Vector2(player.velocity.x, player.velocity.z).length(), player.crouch_speed, 0.1, "웅크려 걷는 속도")
	assert_almost(player.head.position.y, Player.EYE_CROUCH, 0.03, "낮아진 눈높이")
	assert_true(player.is_on_floor(), "몸이 낮아져도 바닥에 서 있음")
	player.crouch_input = false
	await physics_frames(60)
	assert_false(player.is_crouching)
	assert_almost(player.head.position.y, Player.EYE_STAND, 0.03, "다시 일어섬")
	assert_almost(player.global_position.y, 0.0, 0.05, "일어설 때 떠오르거나 박히지 않음")


func test_low_gap_needs_crouch_and_blocks_standing() -> void:
	player.rotation.y = 0.0
	var z0 := player.global_position.z
	_block(Vector3(3, 1.0, 1.6), Vector3(0, 1.75, -1.6))  # 아래 1.25m만 트인 틈(깊이 1.6m)
	await physics_frames(2)
	player.move_input = Vector2(0, 1)
	await physics_frames(60)
	assert_gt(player.global_position.z - z0, -0.8, "서서는 못 지나감")
	player.crouch_input = true
	for i in 200:
		await physics_frames(1)
		if player.global_position.z - z0 < -1.6:
			break
	player.move_input = Vector2.ZERO
	await physics_frames(10)
	assert_lt(player.global_position.z - z0, -1.5, "웅크려서 들어감")
	player.crouch_input = false
	await physics_frames(20)
	assert_true(player.is_crouching, "머리 위가 막혀 일어서지 못함")
	player.move_input = Vector2(0, 1)
	await physics_frames(120)
	assert_false(player.is_crouching, "틈을 나오면 저절로 일어섬")


func test_crouch_hides_behind_low_wall() -> void:
	_block(Vector3(3, 1.2, 0.3), Vector3(0, 0.6, -0.9))
	await physics_frames(2)
	var watcher := player.global_position + Vector3(0, 1.5, -14)
	var space := player.get_world_3d().direct_space_state
	assert_false(AreaHit.is_covered(space, watcher, player.get_eye_position()), "서 있으면 보임")
	player.crouch_input = true
	await physics_frames(50)
	assert_true(AreaHit.is_covered(space, watcher, player.get_eye_position()), "웅크리면 머리가 가려짐")
	assert_true(AreaHit.is_covered(space, watcher, player.get_chest_position()), "가슴도 가려짐")


func test_gamepad_crouch_toggles() -> void:
	player.use_device_input = true
	var ev := InputEventAction.new()
	ev.action = "crouch_toggle"
	ev.pressed = true
	player._unhandled_input(ev)
	await physics_frames(5)
	assert_true(player.is_crouching, "한 번 누르면 웅크림")
	player._unhandled_input(ev)
	await physics_frames(5)
	assert_false(player.is_crouching, "다시 누르면 일어섬")
	player.use_device_input = false


func test_fov_setting() -> void:
	assert_almost(player.camera.fov, 75.0, 0.01, "기본 시야각")
	Settings.set_value("fov", 90.0)
	assert_almost(player.camera.fov, 90.0, 0.01, "바로 반영")
	await physics_frames(20)
	assert_almost(player.camera.fov, 90.0, 0.1, "그대로 유지")
	Settings.set_value("fov", 140.0)
	assert_almost(float(Settings.get_value("fov")), Settings.FOV_RANGE.y, 0.01, "범위 밖은 잘라 냄")


func test_compass_follows_view() -> void:
	player.rotation.y = 0.0
	await get_tree().process_frame
	var c: CompassBar = hud.compass
	assert_almost(absf(angle_difference(deg_to_rad(c.heading), 0.0)), 0.0, 0.02, "-Z가 북쪽")
	assert_eq(CompassBar.label(0), "북")
	assert_eq(CompassBar.label(90), "동")
	assert_eq(CompassBar.label(30), "30")
	assert_true(c.offset_of(45.0) > 0.0, "북동은 오른쪽")
	assert_eq(c.offset_of(180.0), INF, "등 뒤는 안 보임")
	player.rotation.y = -PI * 0.5
	await get_tree().process_frame
	assert_almost(c.heading, 90.0, 1.0, "오른쪽으로 돌면 동쪽")
	player.head.rotation.x = -PI * 0.499
	await get_tree().process_frame
	assert_almost(c.heading, 90.0, 1.0, "아래를 봐도 방향 유지")


func test_vitals_bottom_right_and_clear_of_panels() -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	var view: Vector2 = hud._cross.get_viewport_rect().size
	var last := 0.0
	for k: String in ["health", "thirst", "hunger"]:
		var r: Rect2 = hud.vitals._bars[k].get_global_rect()
		assert_true(r.end.x <= view.x and r.position.x > view.x * 0.75 and r.position.y > view.y * 0.8 and r.end.y <= view.y, "%s 오른쪽 아래 %s" % [k, r])
		assert_gt(r.position.y, last, "체력, 물, 음식 순서")
		last = r.position.y
	var top: Rect2 = hud.vitals._bars["health"].get_global_rect()
	hud.set_inventory_open(true)
	await get_tree().process_frame
	for p: Control in [hud.bag.inv_panel, hud.bag.gear_panel, hud._craft_panel, hud.desk.mach_panel, hud.hotbar]:
		assert_false(p.get_global_rect().intersects(top.merge(hud.vitals._bars["hunger"].get_global_rect())), "%s 창이 생존 수치를 가리지 않음" % p.name)
	assert_false(hud.bag.inv_panel.get_global_rect().intersects(hud.bag.gear_panel.get_global_rect()), "입은 것 칸과 인벤토리가 겹치지 않음")
	hud.set_inventory_open(false)


func test_status_rows_show_only_when_needed() -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	assert_false(hud.vitals._bars["stamina"].visible, "가득 찬 스태미나는 숨김")
	assert_false(hud.vitals._bars["rest"].visible)
	assert_false(hud.vitals._temp_label.visible, "체온이 정상이면 숨김")
	player.stats.stamina = 40.0
	player.stats.bleeding = true
	await get_tree().process_frame
	await get_tree().process_frame
	assert_true(hud.vitals._bars["stamina"].visible and hud.vitals._bleed_label.visible)
	assert_lt(hud.vitals._bleed_label.get_global_rect().position.y, hud.vitals._bars["health"].get_global_rect().position.y, "상태 줄은 체력 위")
	hud._help_left = 0.0
	await get_tree().process_frame
	assert_false(hud._help.visible, "조작 안내는 처음에만")


func test_settings_panel_fits_screen() -> void:
	for lang: String in ["ko", "en"]:
		Settings.set_value("language", lang)
		var sp := SettingsPanel.new()
		add_child(sp)
		await get_tree().process_frame
		await get_tree().process_frame
		assert_true(sp.size.y <= 700.0 and sp.size.x <= 1240.0, "720p 화면에 들어감(%s) %s" % [lang, sp.size])
		(sp.control_for("fov") as HSlider).value = 85.0
		assert_eq((sp._shown["fov"][0] as Label).text, "85°")
		sp.queue_free()
