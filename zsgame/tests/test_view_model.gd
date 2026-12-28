extends TestCase
## 1인칭 손·팔(ViewModel): 모든 무기를 쥔 손, 맨손, 휘두르기·재장전 때 손 움직임, 사망 때 숨김.

const GRIP_SLACK := 0.03  # 쥔 곳이 모델 겉상자에서 벗어나도 되는 거리(m)

var player: Player
var vm: ViewModel


func before_each() -> void:
	player = TestHelpers.make_arena(self)["player"]
	vm = player.view_model
	await physics_frames(3)


## 손에 들 수 있는 물건(무기·도구·총) 전부.
func _holdables() -> PackedStringArray:
	var out: PackedStringArray = []
	for id: String in ItemDB.get_all_ids():
		if not ItemDB.get_weapon(id).is_empty() or not ItemDB.get_tool(id).is_empty() or ItemDB.is_gun(id):
			out.append(id)
	return out


## 카메라 기준 점이 화면 안(세로 시야각 75도, 16:9).
func _on_screen(p: Vector3) -> bool:
	var half := tan(deg_to_rad(player.camera.fov / 2.0)) * -p.z
	return p.z < 0.0 and absf(p.y) < half and absf(p.x) < half * 16.0 / 9.0


func test_every_weapon_is_held_by_a_visible_hand() -> void:
	var ids := _holdables()
	assert_gt(ids.size(), 11)
	for id in ids:
		vm.show_item(id, false)
		assert_true(vm.weapon.visible, id)
		assert_true(vm.arms["right"].visible, "%s: 오른손" % id)
		assert_true(vm.arms["right"].mesh != null, "팔 모델")
		assert_true(_on_screen(vm.arms["right"].position), "%s: 오른손이 화면 안 %s" % [id, vm.arms["right"].position])
		var box := ModelLibrary.parts_aabb(ModelLibrary.held_parts(id)).grow(GRIP_SLACK)
		var hands := ModelLibrary.held_hands(id)
		for side: String in hands:
			assert_true(box.has_point(hands[side]["at"]), "%s: %s 손이 물건에 닿음" % [id, side])
			assert_true(vm.arms[side].position.is_equal_approx(vm.weapon.transform * (hands[side]["at"] as Vector3)), "%s: %s 손이 쥔 곳에 있음" % [id, side])
	for id in ["pistol", "shotgun", "rifle", "smg", "fire_axe", "barbed_bat", "saw_bat", "spear"]:
		assert_true(ModelLibrary.held_hands(id).has("left"), "%s: 두 손으로 듦" % id)
	vm.show_item("pipe", false)
	assert_false(vm.arms["left"].visible, "한 손 무기는 왼손을 숨김")


func test_bare_hands_show_two_fists_and_punch_alternates() -> void:
	player.set_equipped("")
	assert_false(vm.weapon.visible)
	var rest := {}
	for side: String in ["right", "left"]:
		assert_true(vm.arms[side].visible and _on_screen(vm.arms[side].position), "%s 주먹" % side)
	await process_frames(30)
	for side: String in ["right", "left"]:
		rest[side] = vm.arms[side].position
	var used: Array = []
	for i in 2:
		player.attack_cooldown_left = 0.0
		assert_true(player.try_attack()["attacked"])
		var reach := {"right": 0.0, "left": 0.0}
		for f in 40:
			await process_frames(1)
			for side: String in reach:
				reach[side] = maxf(reach[side], rest[side].z - vm.arms[side].position.z)
		var punched := "right" if reach["right"] > reach["left"] else "left"
		used.append(punched)
		assert_gt(reach[punched], 0.2, "주먹을 뻗음")
		assert_true(vm.arms[punched].position.is_equal_approx(rest[punched]), "제자리로")
	assert_true(used[0] != used[1], "양손을 번갈아")


func test_swing_returns_to_rest_and_forearm_never_flips() -> void:
	for id in _holdables():
		if ItemDB.is_gun(id):
			continue
		vm.show_item(id, false)
		var rest: Transform3D = vm.weapon.transform
		vm.play_attack(0.6)
		var last := {}
		var moved := 0.0
		for step in 51:
			vm._swing = step / 50.0
			vm.apply_pose()
			moved = maxf(moved, rest.origin.distance_to(vm.weapon.position))
			for side: String in vm.arms:
				if not vm.arms[side].visible:
					continue
				var forearm: Vector3 = vm.arms[side].basis.z
				if last.has(side):
					assert_lt(rad_to_deg(forearm.angle_to(last[side])), 30.0, "%s %s 팔이 %.2f에서 뒤집힘" % [id, side, vm._swing])
				last[side] = forearm
		assert_gt(moved, 0.1, "%s 움직임" % id)
		vm._process(1.0)
		assert_true(vm.is_idle() and vm.weapon.transform.is_equal_approx(rest), "%s 제자리로" % id)


func test_swing_fits_in_attack_cooldown() -> void:
	for id in _holdables():
		if not ItemDB.is_gun(id):
			player.set_equipped(id)
			var cooldown := float(player.arms.get_weapon_stats()["cooldown"])
			vm.play_attack(cooldown)
			assert_lt(vm._swing_time, cooldown, "%s 동작이 다음 공격 전에 끝남" % id)


func test_left_hand_works_the_magazine_while_reloading() -> void:
	for id in ["pistol", "shotgun", "rifle", "smg"]:
		player.set_equipped(id)
		await process_frames(30)
		var gun_rest: Transform3D = vm.weapon.transform
		var grip: Vector3 = gun_rest.affine_inverse() * vm.arms["left"].position
		player.arms.start_reload(id, 1.0)
		var away := 0.0
		var tilted := 0.0
		while player.arms.is_reloading():
			away = maxf(away, (vm.weapon.transform.affine_inverse() * vm.arms["left"].position).distance_to(grip))
			tilted = maxf(tilted, vm.weapon.basis.x.angle_to(gun_rest.basis.x))
			await physics_frames(1)
		await process_frames(2)
		assert_gt(away, 0.25, "%s 왼손이 총에서 떨어져 탄창을 가져옴" % id)
		assert_gt(tilted, 0.3, "%s 총을 기울임" % id)
		assert_true(vm.weapon.transform.is_equal_approx(gun_rest), "%s 다시 겨눔" % id)
		assert_lt((vm.weapon.transform.affine_inverse() * vm.arms["left"].position).distance_to(grip), 0.001, "%s 왼손 제자리" % id)
	# 재장전 중에 무기를 바꾸면 바로 풀린다
	player.arms.start_reload("smg", 1.0)
	await process_frames(20)
	player.set_equipped("pipe")
	await process_frames(30)
	assert_true(vm.weapon.transform.is_equal_approx(ModelLibrary.held_view("pipe")))


func test_hands_hidden_while_dead() -> void:
	await process_frames(1)
	assert_true(vm.visible)
	player.stats.take_damage(1000.0)
	await process_frames(2)
	assert_false(vm.visible)
	player.waking.respawn_after_death()
	await process_frames(2)
	assert_true(vm.visible)


func test_view_materials_do_not_touch_shared_materials() -> void:
	var shared := SurfaceMaterials.coated("paint", Color.RED)
	var view := ModelLibrary.view_material(shared) as SurfaceMat
	assert_true(view != shared and view.is_held(), "벽에 파묻히지 않는 화면용 복사본")
	assert_false(shared.is_held(), "세상에 놓인 모델의 재질은 그대로")
	assert_true(ModelLibrary.view_material(shared) == view, "하나를 공유")
	for side: String in ["left", "right"]:
		var arm: Mesh = vm.arms[side].mesh
		assert_gt(arm.get_surface_count(), 1, "살과 옷이 따로")
		for i in arm.get_surface_count():
			var worn := arm.surface_get_material(i)
			assert_true(worn is ShaderMaterial and (worn as ShaderMaterial).shader == ArmMesh.SKIN or worn is BaseMaterial3D and (worn as BaseMaterial3D).use_z_clip_scale, "%s 팔 %d면도 벽에 파묻히지 않음" % [side, i])


## 자세마다 만들어 둔 팔이 있고, 긴 소매와 장갑을 끼면 그만큼 살이 가려진다.
func test_arm_poses_and_clothes() -> void:
	for pose: Array in [["right", "grip"], ["right", "fist"], ["right", "trigger"], ["left", "grip"], ["left", "fist"], ["left", "support"]]:
		assert_true(ResourceLoader.exists(ArmMesh.FILE % pose), "%s %s 자세" % pose)
	assert_true(ArmMesh.mesh_for("right", "grip") == ArmMesh.mesh_for("right", "grip"), "같은 모습은 하나를 공유")
	var skin := func(look: Dictionary) -> int:
		var m := ArmMesh.mesh_for("right", "grip", look)
		for i in m.get_surface_count():
			if m.surface_get_material(i) == ArmMesh.material("skin"):
				return m.surface_get_array_index_len(i)
		return 0
	var bare: int = skin.call({})
	var sleeved: int = skin.call({"sleeve": Color.GREEN})
	assert_gt(bare, sleeved)
	assert_gt(sleeved, skin.call({"sleeve": Color.GREEN, "glove": Color.BLACK}))
