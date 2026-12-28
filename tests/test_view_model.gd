extends TestCase
## 1인칭 손·팔(ViewModel): 모든 물건을 쥔 손, 맨손, 화면을 가리지 않는 자세, 휘두르기·사격·재장전 때 손목과 팔꿈치가 사람 관절의 한도 안에 있는지, 사망 때 숨김.

const DT := 1.0 / 60.0
const GRIP_SLACK := 0.045  # 손바닥 가운데가 모델 겉상자에서 벗어나도 되는 거리(m)
const FLESH := 0.0135  # 손가락 뼈에서 살갗까지(m)
const FORCED := 6.0  # 손목이 한도를 넘어 아래팔을 옮겨 맞춰도 눈에 띄지 않는 정도(도)
const TWIST := 88.0  # 아래팔 비틀림(도)
const CLEAR := 0.04  # 조준점 둘레에서 늘 비워 두는 반지름(화면 높이의 비)
const COLUMN := 0.17  # 비워 두는 가운데 기둥의 반너비(화면 높이의 비. 화면 너비의 40~60%)

var player: Player
var vm: ViewModel


func before_each() -> void:
	player = TestHelpers.make_arena(self)["player"]
	vm = player.view_model
	await physics_frames(40)  # 바닥에 내려서 손이 가라앉을 때까지


## 손에 들 수 있는 물건(무기·도구·총) 전부.
func _holdables() -> PackedStringArray:
	var out: PackedStringArray = []
	for id: String in ItemDB.get_all_ids():
		if not ItemDB.get_weapon(id).is_empty() or not ItemDB.get_tool(id).is_empty() or ItemDB.is_gun(id):
			out.append(id)
	return out


## 손의 시야각으로 그린 점(카메라 기준)이 화면 안(16:9).
func _on_screen(p: Vector3) -> bool:
	var half := tan(deg_to_rad(ViewModel.FOV / 2.0)) * -p.z
	return p.z < 0.0 and absf(p.y) < half and absf(p.x) < half * 16.0 / 9.0


## 팔의 점(왼팔은 뒤집은 값)을 카메라 기준으로.
func _seen(arm: ArmRig, p: Vector3) -> Vector3:
	return p * HandPose.MIRROR if arm.left else p


## 손의 어느 한 곳이라도 화면에 나온다.
func _hand_shown(arm: ArmRig) -> bool:
	if _on_screen(arm.palm()):
		return true
	for b in range(ArmRig.FINGERS, arm.skel.get_bone_count()):
		if _on_screen(_seen(arm, arm.skel.get_bone_global_pose(b).origin)):
			return true
	return false


func _hold(id: String) -> void:
	player.equipped_id = id
	vm.show_item(id, false)
	vm.sway.reset()
	vm._process(DT)


# ---------------------------------------------------------------- 쥔 손

func test_every_weapon_is_held_by_a_visible_hand() -> void:
	var ids := _holdables()
	assert_gt(ids.size(), 11)
	for id in ids:
		vm.show_item(id, false)
		assert_true(vm.weapon.visible, id)
		assert_true(vm.arms["right"].visible, "%s: 오른손" % id)
		if vm._left_free and ModelLibrary.held_hands(id).has("left"):
			assert_false(vm.arms["left"].visible, "%s: 허리에서는 오른손만" % id)
			vm.set_aim(1.0)
			assert_true(vm.arms["left"].visible, "%s: 겨누면 왼손이 받침" % id)
		var box := ModelLibrary.parts_aabb(ModelLibrary.held_parts(id)).grow(GRIP_SLACK)
		for side: String in ModelLibrary.held_hands(id):
			var arm := vm.arms[side] as ArmRig
			assert_true(HandPose.of(id, side) != null, "%s: %s 손의 쥔 모양(data/grips.json)" % [id, side])
			if vm._kind != "plan" and not (vm._kind == "two" and side == "left"):  # 설계도와 두 손 도구의 아래쪽 손은 화면 바로 밑에 있다
				assert_true(_hand_shown(arm), "%s: %s 손이 화면 안 %s" % [id, side, arm.palm()])
			if ItemDB.get_bow(id).is_empty():  # 활은 모델이 따로
				assert_true(box.has_point(vm.weapon.transform.affine_inverse() * arm.palm()), "%s: %s 손이 물건에 닿음" % [id, side])
	for id in ["shotgun", "rifle", "smg", "fire_axe", "barbed_bat", "saw_bat"]:
		vm.show_item(id, false)
		assert_true(vm.arms["left"].visible, "%s: 두 손으로 듦" % id)
	for id in ["pipe", "spear"]:
		vm.show_item(id, false)
		assert_false(vm.arms["left"].visible, "%s: 한 손에 든 것은 왼손을 숨김" % id)


## 손가락이 물건에 정말 닿아 있다: 손가락마다 마디 하나는 살이 물건의 겉에 닿는다.
func test_fingers_touch_what_they_hold() -> void:
	var things := {}
	for id in _holdables():
		var parts := ModelLibrary.held_parts(id)
		if parts.is_empty() or not ItemDB.get_bow(id).is_empty() or id == "crossbow":
			continue
		var body := StaticBody3D.new()
		body.position = Vector3(0, 60, things.size() * 4.0)
		add_child(body)
		for p: Dictionary in parts:
			var shape := CollisionShape3D.new()
			shape.shape = (p["mesh"] as Mesh).create_trimesh_shape()
			(shape.shape as ConcavePolygonShape3D).backface_collision = true
			shape.transform = p["xform"]
			body.add_child(shape)
		things[id] = body
	await physics_frames(2)
	var space := player.get_world_3d().direct_space_state
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = SphereShape3D.new()
	(q.shape as SphereShape3D).radius = FLESH
	for id: String in things:
		vm.show_item(id, false)
		var into: Transform3D = (things[id] as StaticBody3D).global_transform * vm.weapon.transform.affine_inverse()
		for side: String in ModelLibrary.held_hands(id):
			if id == "pistol" and side == "left":  # 총이 아니라 오른손을 감싼다
				continue
			var arm := vm.arms[side] as ArmRig
			var touching := 0
			for f in 5:
				for k in 3:
					var bone := arm.skel.get_bone_global_pose(ArmRig.FINGERS + f * 3 + k)
					q.transform = Transform3D(Basis.IDENTITY, into * _seen(arm, bone * Vector3(0, 0.012, 0)))
					if not space.intersect_shape(q, 1).is_empty():
						touching += 1
						break
			assert_gt(touching, 2, "%s: %s 손가락 %d개가 닿음" % [id, side, touching])


## 맨손은 평소 화면 밖에 내려 두고, 지르면 올라와 두 손을 번갈아 뻗은 뒤 다시 내려간다.
func test_fists_rise_to_punch_and_sink_again() -> void:
	player.set_equipped("")
	assert_false(vm.weapon.visible)
	await process_frames(30)
	for side: String in ["right", "left"]:
		assert_false(vm.arms[side].visible, "%s: 평소에는 보이지 않음" % side)
	var used: Array = []
	for i in 2:
		player.attack_cooldown_left = 0.0
		assert_true(player.try_attack()["attacked"])
		var from := {"right": INF, "left": INF}
		var reach := {"right": 0.0, "left": 0.0}
		for f in 40:
			await process_frames(1)
			for side: String in reach:
				var z: float = vm.arms[side].hand.origin.z
				from[side] = minf(from[side], -z)
				reach[side] = maxf(reach[side], -z - from[side])
		var punched := "right" if reach["right"] > reach["left"] else "left"
		used.append(punched)
		assert_gt(reach[punched], 0.2, "주먹을 뻗음")
		for side: String in reach:
			assert_true(vm.arms[side].visible and _on_screen(vm.arms[side].palm()), "%s: 지른 뒤 잠시 들고 있음" % side)
	assert_true(used[0] != used[1], "양손을 번갈아")
	await process_frames(ceili((ViewModel.FISTS_STAY + ViewModel.FISTS_SINK) * 60.0) + 10)
	for side: String in ["right", "left"]:
		assert_false(vm.arms[side].visible, "%s: 다시 내려감" % side)


# ---------------------------------------------------------------- 관절

## 물건 하나로 하는 모든 동작: [이름, 프레임 수, 준비, 프레임마다 할 일].
func _motions(id: String) -> Array:
	var nothing := func(_i: int) -> void: pass
	var out: Array = [["꺼내기", 24, func() -> void: vm.show_item(id, true), nothing]]
	out.append(["달리기", 100, func() -> void: pass, func(i: int) -> void:
		vm.pace = 5.5 if i < 70 else 0.0
		vm.sprinting = i < 70
		vm.sway.amount = 1.0
		vm.sway.stride += 3.1 * DT])
	if ItemDB.is_gun(id):
		var gun := ItemDB.get_gun(id)
		var kick := float(gun["recoil"])
		var frames := int(maxf(float(gun["cooldown"]), 0.3) / DT)
		out.append(["겨누기", 30, func() -> void: pass, func(i: int) -> void: vm.set_aim(clampf(i / 14.0, 0.0, 1.0))])
		out.append(["쏘기", frames, func() -> void: vm.play_recoil(kick), nothing])
		out.append(["겨눠 쏘기", frames, func() -> void:
			vm.set_aim(1.0)
			vm._process(DT)
			vm.play_recoil(kick), nothing])
		out.append(["재장전", 130, func() -> void: pass, func(i: int) -> void: vm.set_reload(i / 120.0 if i <= 120 else -1.0)])
	elif not ItemDB.get_bow(id).is_empty():
		out.append(["당겨 쏘기", 90, func() -> void: vm.set_bow(0.0, "stone_arrow"), func(i: int) -> void:
			if i <= 40:
				vm.set_bow(i / 40.0, "stone_arrow")
			elif i == 50:
				vm.play_loose(0.55)
				vm.set_bow(0.0, "stone_arrow")])
	elif not ItemDB.get_throwable(id).is_empty():
		out.append(["던지기", 45, func() -> void: vm.play_throw(1.1), nothing])
	else:
		var weapon := ItemDB.get_weapon(id)
		var cooldown := float(weapon["cooldown"]) if not weapon.is_empty() else 0.5
		for shape in 2:
			for hit: bool in [true, false]:
				out.append(["휘두르기 %d %s" % [shape, "맞음" if hit else "빗나감"], int(cooldown / DT) + 2, func() -> void:
					for k in shape + 1:
						vm.play_attack(cooldown), func(_i: int) -> void:
					if vm.swing.active() and vm.swing.time >= vm.swing.strike and vm.swing.landed < 0:
						vm.swing.land(hit)])
		if ModelLibrary.held_swing(id) == "cast":
			out.append(["물고기가 당김", 40, func() -> void: pass, func(i: int) -> void: vm.set_pull(clampf(i / 20.0, 0.0, 1.0) if i < 39 else 0.0)])
		if not ItemDB.get_hurl(id).is_empty():
			out.append(["어깨 위로 들기", 30, func() -> void: pass, func(i: int) -> void: vm.set_aim(clampf(i / 14.0, 0.0, 1.0))])
			out.append(["어깨 위에서 던지기", 45, func() -> void:
				vm.set_aim(1.0)
				vm._process(DT)
				vm.play_throw(1.1)
				vm.set_aim(0.0), nothing])
	return out


## 모든 물건의 모든 동작을 프레임마다 살핀다: 손목과 팔꿈치가 꺾일 수 있는 만큼만 꺾이고, 손이 홱 돌거나 튀지 않고, 끊긴 어깨가 보이지 않는다.
func test_joints_stay_human_in_every_motion() -> void:
	vm.set_process(false)
	var ids := _holdables()
	ids.append("")
	for id in ids:
		_hold(id)
		for m: Array in _motions(id):
			_hold(id)
			(m[2] as Callable).call()
			var worst := {"꺾임": 0.0, "비틀림": 0.0, "돌기": 0.0, "튐": 0.0}
			var cut := ""
			var last := {}  # 화면에 나온 손의 앞 프레임 자리
			for i: int in m[1]:
				(m[3] as Callable).call(i)
				vm._process(DT)
				for side: String in vm.arms:
					var arm := vm.arms[side] as ArmRig
					if not arm.visible:
						last.erase(side)
						continue
					worst["꺾임"] = maxf(worst["꺾임"], arm.forced)
					worst["비틀림"] = maxf(worst["비틀림"], absf(arm.bend.z))
					var shown := _hand_shown(arm)
					if last.has(side) and shown:
						var was: Transform3D = last[side]
						worst["돌기"] = maxf(worst["돌기"], rad_to_deg(was.basis.get_rotation_quaternion().angle_to(arm.hand.basis.get_rotation_quaternion())))
						worst["튐"] = maxf(worst["튐"], was.origin.distance_to(arm.hand.origin))
					if shown:
						last[side] = arm.hand
					else:
						last.erase(side)
					var shoulder := _seen(arm, arm.skel.get_bone_pose_position(ArmRig.UPPER))
					if _on_screen(shoulder):
						cut = "%s %d번째 %s" % [side, i, shoulder]
			var what := "%s %s" % [id if not id.is_empty() else "맨손", m[0]]
			assert_lt(worst["꺾임"], FORCED, "%s: 손목이 한도를 넘음" % what)
			assert_lt(worst["비틀림"], TWIST, "%s: 아래팔 비틀림" % what)
			assert_lt(worst["돌기"], 36.0, "%s: 한 프레임에 손이 돈 각" % what)
			assert_lt(worst["튐"], 0.14, "%s: 한 프레임에 손이 옮겨 간 거리" % what)
			assert_eq(cut, "", "%s: 끊긴 어깨가 보임" % what)


## 손가락 마디도 사람이 굽힐 수 있는 만큼만 굽는다.
func test_finger_joints_stay_human() -> void:
	var table := HandPose.data()
	for id: String in table:
		if id.begins_with("_"):
			continue
		for hand: String in table[id]:
			var fingers: Array = table[id][hand]["fingers"]
			assert_eq(fingers.size(), 5, "%s %s" % [id, hand])
			for f in range(1, 5):
				var b: Array = fingers[f]
				var what := "%s %s 손가락 %d %s" % [id, hand, f, b]
				assert_true(absf(b[0]) < 21.0 and b[1] > -31.0 and b[1] < 96.0, what)
				assert_true(b[2] > -6.0 and b[2] < 116.0 and b[3] > -11.0 and b[3] < 80.0, what)


# ---------------------------------------------------------------- 가리지 않는 화면

## 눈에서 화면의 한 점으로 나가는 방향. 화면 가운데가 (0, 0), 화면 높이가 1.
func _through(at: Vector2) -> Vector3:
	var tall := 2.0 * tan(deg_to_rad(ViewModel.FOV / 2.0))
	return Vector3(at.x * tall, at.y * tall, -1.0)


## 화면의 점들 가운데 든 물건에 가려진 곳(없으면 INF).
func _covered(shapes: Array, spots: Array[Vector2]) -> Vector2:
	for s: Array in shapes:
		var to := (vm.weapon.transform * (s[1] as Transform3D)).affine_inverse()
		for at in spots:
			if not (s[0] as TriangleMesh).intersect_ray(to.origin, (to.basis * _through(at)).normalized()).is_empty():
				return at
	return Vector2.INF


## 서 있거나 달릴 때 손과 든 물건이 조준점 둘레와 가운데 기둥의 위 절반을 가리지 않는다. 도구를 들고 서 있으면 가운데 기둥이 통째로 빈다.
func test_hands_leave_the_view_open() -> void:
	vm.set_process(false)
	var middle: Array[Vector2] = [Vector2.ZERO]
	for i in 8:
		middle.append(Vector2.from_angle(i * TAU / 8.0) * CLEAR)
	var above: Array[Vector2] = []
	var below: Array[Vector2] = []
	for x in range(-4, 5):
		for y in range(-6, 7):
			(above if y >= 0 else below).append(Vector2(x / 4.0 * COLUMN, y * 0.08))
	var seen := 0
	for id: String in ItemDB.get_all_ids():
		if not ModelLibrary.cfg["held"].get(id, {}).has("view"):
			continue
		seen += 1
		var shapes: Array = []
		for part: Dictionary in ModelLibrary.held_parts(id):
			shapes.append([(part["mesh"] as Mesh).generate_triangle_mesh(), part["xform"]])
		_hold(id)
		for i in 72:
			vm.pace = 5.5 if i > 0 else 0.0
			vm.sprinting = i > 0
			vm.sway.stride += 3.1 * DT if i > 0 else 0.0
			vm._process(DT)
			if i % 6 != 0:
				continue
			var what := "%s %s" % [id, "달리기 %d번째" % i if i > 0 else "서 있기"]
			var whole := i == 0 and vm._kind in ["one", "two", "pistol", "plan"]
			assert_eq(_covered(shapes, middle), Vector2.INF, "%s: 조준점 둘레를 가림" % what)
			assert_eq(_covered(shapes, above + below if whole else above), Vector2.INF, "%s: 가운데 기둥을 가림" % what)
			for side: String in vm.arms:
				var arm := vm.arms[side] as ArmRig
				for b in range(ArmRig.FINGERS, arm.skel.get_bone_count() if arm.visible else 0):
					var p := _seen(arm, arm.skel.get_bone_global_pose(b).origin)
					var at := Vector2(p.x, p.y) / (-p.z * 2.0 * tan(deg_to_rad(ViewModel.FOV / 2.0)))
					assert_true(p.z > -0.05 or at.length() > CLEAR + 0.02, "%s: %s 손이 조준점 둘레를 가림 %s" % [what, side, at])
					assert_true(p.z > -0.05 or absf(at.x) > COLUMN or at.y < (-0.5 if whole else 0.0), "%s: %s 손이 가운데 기둥을 가림 %s" % [what, side, at])
	assert_gt(seen, 20)


# ---------------------------------------------------------------- 동작

## 물건마다 두 번(서로 다른 모양) 휘두르면 움직였다가 제자리로 돌아온다.
func test_swing_returns_to_rest() -> void:
	vm.set_process(false)
	for id in _holdables():
		if ItemDB.is_gun(id):
			continue
		_hold(id)
		for i in 30:
			vm._process(DT)
		var rest: Transform3D = vm.weapon.transform
		for turn in 4:
			vm.play_attack(0.7)
			var moved := 0.0
			while vm.swing.active():
				vm._process(DT)
				if vm.swing.time >= vm.swing.strike and vm.swing.landed < 0:
					vm.swing.land(turn % 2 == 0)
				moved = maxf(moved, rest.origin.distance_to(vm.weapon.position))
			assert_gt(moved, 0.02 if ModelLibrary.held_swing(id) in ["pour", "stroke", "nudge"] else 0.1, "%s 움직임" % id)
			for i in 120:  # 맞은 손의 울림이 가라앉을 때까지
				vm._process(DT)
			assert_true(vm.is_idle() and vm.weapon.transform.is_equal_approx(rest), "%s 제자리로" % id)


func test_swing_fits_in_attack_cooldown() -> void:
	for id in _holdables():
		if not ItemDB.is_gun(id):
			player.set_equipped(id)
			var cooldown := float(player.arms.get_weapon_stats()["cooldown"])
			vm.play_attack(cooldown)
			vm.swing.land(false)
			assert_lt(vm.swing.length, cooldown + 0.001, "%s 동작이 다음 공격 전에 끝남" % id)
			assert_lt(vm.swing.strike, cooldown * 0.5, "%s 빨리 닿음" % id)


## 달리면 손이 걸음에 맞춰 흔들리고, 멈추면 제자리로 가라앉는다.
func test_running_pumps_the_hands() -> void:
	for id in ["", "stone_axe", "rifle"]:
		player.set_equipped(id)
		await process_frames(40)
		var arm := vm.arms["right"] as ArmRig
		var rest := arm.hand.origin
		vm.set_process(false)
		var box := AABB(rest, Vector3.ZERO)
		for i in 60:
			vm.sway.stride = i / 20.0
			vm.sway.amount = 1.0
			vm.sway.step(DT, 5.5, true, Vector2.ZERO, 0.0, 0.0)
			vm.apply_pose()
			if i > 30:
				box = box.expand(arm.hand.origin)
		assert_gt(box.size.length(), 0.03, "달리는 손의 폭: %s" % id)
		for i in 180:
			vm.sway.step(DT, 0.0, false, Vector2.ZERO, 0.0, 0.0)
		vm.apply_pose()
		assert_lt(arm.hand.origin.distance_to(rest), 0.002, "제자리: %s" % id)
		vm.set_process(true)


## 소총은 쏠 때마다 오른손이 노리쇠를, 산탄총은 왼손이 앞 손잡이를 당긴다. 다음 발을 쏘기 전에 끝난다.
func test_action_cycles_after_each_shot() -> void:
	vm.set_process(false)
	for id: String in ["rifle", "sniper_rifle", "shotgun", "pistol", "smg"]:
		_hold(id)
		vm.play_recoil(0.1)
		var spent := 0.0
		var pulled := 0.0
		var off := INF  # 노리쇠 손잡이와 오른손 검지 사이
		while vm.guns.spent >= 0.0 and spent < 3.0:
			vm._process(DT)
			spent += DT
			pulled = maxf(pulled, vm._moving.position.z)
			if vm.guns.cycle.has("lift") and vm.guns.cycled().z > 0.9:
				var at: Array = vm.guns.cycle["at"]
				var knob := vm.weapon.transform * vm._moving.transform * Vector3(at[0], at[1], at[2])
				off = minf(off, knob.distance_to(vm.arms["right"].skel.get_bone_global_pose(ArmRig.FINGERS + 5).origin))
		assert_gt(pulled, 0.03, "%s 당겨짐" % id)
		assert_lt(spent, float(ItemDB.get_gun(id)["cooldown"]) + 0.02, "%s 다음 발 전에 끝남" % id)
		assert_true(vm._moving.transform.is_equal_approx(Transform3D.IDENTITY), "%s 제자리" % id)
		if vm.guns.cycle.has("lift"):
			assert_lt(off, 0.045, "%s 노리쇠를 손으로 쥐고 당김" % id)


## 재장전: 왼손이 빈 탄창을 뽑아 내리고 새것을 가져와 끼운다. 탄창은 손을 따라간다.
func test_left_hand_works_the_magazine_while_reloading() -> void:
	for id in ["pistol", "shotgun", "rifle", "smg"]:
		player.set_equipped(id)
		await process_frames(40)
		var gun_rest: Transform3D = vm.weapon.transform
		var arm := vm.arms["left"] as ArmRig
		var grip: Vector3 = gun_rest.affine_inverse() * arm.palm()
		var magazine: MeshInstance3D = vm._magazine[0][0]
		player.arms.start_reload(id, 1.0)
		var away := 0.0
		var tilted := 0.0
		var carried := 0.0
		while player.arms.is_reloading():
			away = maxf(away, (vm.weapon.transform.affine_inverse() * arm.palm()).distance_to(grip))
			tilted = maxf(tilted, vm.weapon.basis.x.angle_to(gun_rest.basis.x))
			if magazine.visible:
				carried = maxf(carried, magazine.position.length())
			await physics_frames(1)
		await process_frames(60)
		assert_gt(away, 0.25, "%s 왼손이 총에서 떨어져 탄창을 가져옴" % id)
		assert_gt(carried, 0.1, "%s 탄창이 손을 따라감" % id)
		assert_gt(tilted, 0.3, "%s 총을 기울임" % id)
		assert_true(vm.weapon.transform.is_equal_approx(gun_rest), "%s 다시 겨눔" % id)
		assert_true(magazine.transform.is_equal_approx(vm._magazine[0][1]) and magazine.visible == (id != "shotgun"), "%s 탄창이 끼워짐" % id)
		assert_lt((vm.weapon.transform.affine_inverse() * arm.palm()).distance_to(grip), 0.001, "%s 왼손 제자리" % id)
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


# ---------------------------------------------------------------- 겉모습

## 손과 든 물건은 벽에 파묻히지 않게, 설정의 시야각과 상관없이 같은 크기로 그린다. 세상에 놓인 같은 재질은 그대로다.
func test_view_materials_do_not_touch_shared_materials() -> void:
	var shared := SurfaceMaterials.coated("paint", Color.RED)
	var view := ModelLibrary.view_material(shared) as SurfaceMat
	assert_true(view != shared and view.is_held(), "벽에 파묻히지 않는 화면용 복사본")
	assert_false(shared.is_held(), "세상에 놓인 모델의 재질은 그대로")
	assert_true(ModelLibrary.view_material(shared) == view, "하나를 공유")
	for look: Dictionary in [{}, {"sleeve": Color.GREEN, "glove": Color.BLACK}]:
		vm.set_look(look)
		for side: String in ["left", "right"]:
			for part: MeshInstance3D in ArmMesh.parts(vm.arms[side].skel):
				var m := part.material_override as ShaderMaterial
				if part.visible:
					assert_true(m != null and is_equal_approx(m.get_shader_parameter("hand_fov"), ViewModel.FOV), "%s %s" % [side, part.name])


## 입은 것에 맞춰 살·장갑·소매 가운데 보일 것만 보인다.
func test_clothes_cover_the_arm() -> void:
	var skel: Skeleton3D = vm.arms["right"].skel
	for case: Array in [
		[{}, ["Palm", "Fore", "Rolled"]],
		[{"glove": Color.BLACK}, ["Glove", "Cuff", "Fore", "Rolled"]],
		[{"sleeve": Color.GREEN}, ["Palm", "Sleeve"]],
		[{"sleeve": Color.GREEN, "glove": Color.BLACK}, ["Glove", "Sleeve"]],
	]:
		vm.set_look(case[0])
		for part: MeshInstance3D in ArmMesh.parts(skel):
			assert_eq(part.visible, case[1].has(str(part.name)), "%s일 때 %s" % [case[0], part.name])
