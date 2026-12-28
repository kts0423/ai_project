## v0.43 저격총과 총 겨누기(조준경·숨 참기), 골절과 부목, 밤에만 나오는 야행꾼.
extends TestCase

const NOON := 12.0
const MIDNIGHT := 0.0

var arena: Node3D
var ground: Node
var player: Player
var spawner: ZombieSpawner
var bs: BuildingSystem
var fs: FactorySystem
var notes: PackedStringArray


func before_each() -> void:
	WorldTime.set_hour(MIDNIGHT)
	WorldTime.force_weather("clear")
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.stats.rng.seed = 4343
	GameCommands.combat.shoot_rng.seed = 4343
	notes = PackedStringArray()
	EventBus.notification.connect(_note)
	await physics_frames(10)


func after_each() -> void:
	WorldTime.set_hour(NOON)
	EventBus.notification.disconnect(_note)


func _note(t: String) -> void:
	notes.append(t)


func _noted(part: String) -> bool:
	for n in notes:
		if n.contains(part):
			return true
	return false


func _arm(id: String) -> void:
	player.inventory.add_item(id, 1)
	assert_eq(GameCommands.items.request_equip(player, id), "equipped", id)
	player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]))


func _raise() -> void:
	player.aiming.held = true
	await physics_frames(40)


## 그 자리에 세워 둔 좀비(판단하지 않음).
func _statue(type: String, pos: Vector3) -> Zombie:
	var z := spawner.spawn(type, pos, 43)
	z.idle_left = 1e6
	z.think_left = 1e6
	return z


func _put(type: String, pos: Vector3) -> FactorySim.Machine:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	assert_true(ev["ok"], type + ": " + str(ev["reason"]))
	return fs.sim.get_machine(bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"]).piece_id)


# --- 저격총과 겨누기 ---

func test_sniper_data_and_sources() -> void:
	assert_eq(ItemDB.load_errors, PackedStringArray())
	assert_eq(ZombieDB.validate(), PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	var g := ItemDB.get_gun("sniper_rifle")
	assert_eq(str(g["ammo"]), "rifle_ammo")
	assert_true(bool(GunAim.spec(g)["scope"]), "조준경")
	for id: String in ["pistol", "shotgun", "smg", "rifle", "sniper_rifle"]:
		assert_false(GunAim.spec(ItemDB.get_gun(id)).is_empty(), "%s 겨누기" % id)
	assert_eq(TechDB.unlocked_by("recipes", "sniper_rifle"), "marksman")
	assert_eq(TechDB.unlocked_by("recipes", "splint"), "basics", "부목은 처음부터")
	for snd: String in ["sniper_shot", "bone_crack", "stalker_lunge"]:
		assert_true(Sfx.has_sound(snd), snd)


func test_aiming_centers_gun_narrows_view_and_spread() -> void:
	_arm("rifle")
	var rifle := ItemDB.get_gun("rifle")
	var wide := player.camera.fov
	assert_almost(player.aiming.spread_multiplier(rifle, 0.0), 1.0, 0.001, "안 겨누면 그대로")
	await _raise()
	assert_almost(player.aiming.amount, 1.0, 0.001)
	assert_almost(player.aiming.spread_multiplier(rifle, 0.0), 0.2, 0.001, "겨누면 덜 퍼짐")
	assert_lt(player.camera.fov, wide * 0.75, "조금 당겨 보임")
	assert_false(player.sight.is_scoped(), "소총에는 조준경이 없음")
	player._process(0.016)
	assert_almost(player.weapon_view.position.x, 0.0, 0.02, "총이 화면 가운데로")
	player.aiming.held = false
	await physics_frames(60)
	assert_almost(player.camera.fov, wide, 0.5, "놓으면 돌아옴")


func test_scope_view_zooms_and_slows_look() -> void:
	_arm("sniper_rifle")
	var base := player.sight.base_fov
	await _raise()
	assert_true(player.sight.is_scoped())
	assert_almost(player.camera.fov, GunAim.zoom_fov(base, 6.0), 0.01, "6배")
	assert_almost(player.sight.look_scale(), 1.0 / 6.0, 0.001, "시점도 6배 천천히")
	player._process(0.016)
	assert_false(player.view_model.visible, "조준경을 볼 때는 총이 안 보임")
	var view := ScopeView.new()
	arena.add_child(view)
	view.show_for(player)
	assert_true(view.visible, "조준경 그림")
	assert_true(view.get_hint().contains("숨 참기"), view.get_hint())
	player.set_equipped("")
	view.show_for(player)
	assert_false(view.visible, "내려놓으면 사라짐")
	await physics_frames(2)
	assert_almost(player.camera.fov, base, 0.5, "시야도 바로 돌아옴")


func test_scoped_shot_hits_far_target_and_hip_shot_scatters() -> void:
	_arm("sniper_rifle")
	var g := ItemDB.get_gun("sniper_rifle")
	var z := _statue("brute", Vector3(0, 0.05, -26))
	await physics_frames(3)
	await _raise()
	player.aiming.hold_breath = true
	player.stats.stamina = 100.0
	await physics_frames(50)
	# 눈에서 몸통을 정확히 겨눈다(흔들림까지 셈해서)
	var to := z.global_position + Vector3.UP * 1.0 - player.get_eye_position()
	player.head.rotation.x += atan2(to.y, Vector2(to.x, to.z).length()) - asin(player.get_aim_direction().y)
	player.rotation.y += atan2(-to.x, -to.z) - atan2(-player.get_aim_direction().x, -player.get_aim_direction().z)
	var r := player.try_attack()
	await physics_frames(3)  # 총알이 닿을 때까지
	assert_eq(r["hits"], 1, "26m 몸통")
	assert_almost(float(r["damage"]), float(g["damage"]), 0.01)
	assert_almost(player.aiming.spread_multiplier(g, 0.0), 0.0, 0.001, "조준경은 겨눈 곳 그대로")
	player.aiming.drop()
	assert_almost(player.aiming.spread_multiplier(g, 0.0), 1.0, 0.001)
	assert_gt(float(g["spread_deg"]), 3.0, "안 겨누고 쏘면 빗나감")


func _sway_size(frames: int) -> float:
	var most := 0.0
	for i in frames:
		await get_tree().physics_frame
		most = maxf(most, player.aiming.sway.length())
	return most


func test_breath_steadies_scope_until_stamina_runs_out() -> void:
	_arm("sniper_rifle")
	await _raise()
	var loose: float = await _sway_size(150)
	assert_gt(loose, deg_to_rad(0.15), "숨 때문에 흔들림")
	player.stats.stamina = 60.0
	player.aiming.hold_breath = true
	await physics_frames(60)
	var held: float = await _sway_size(60)
	assert_true(player.aiming.steady)
	assert_lt(held, loose * 0.25, "숨을 참으면 거의 멎음")
	assert_lt(player.stats.stamina, 40.0, "스태미나를 씀")
	await physics_frames(200)
	assert_false(player.aiming.steady, "힘이 다하면 못 참음")
	player.stats.stamina = 100.0
	await physics_frames(5)
	assert_false(player.aiming.steady, "버튼을 뗐다가 다시 눌러야 함")
	player.aiming.hold_breath = false
	await physics_frames(2)
	player.aiming.hold_breath = true
	await physics_frames(2)
	assert_true(player.aiming.steady)


func test_aim_stops_sprint_and_reload_lowers_gun() -> void:
	_arm("rifle")
	player.inventory.add_item("rifle_ammo", 5)
	await _raise()
	player.move_input = Vector2(0, 1)
	player.sprint_input = true
	await physics_frames(60)
	assert_false(player.is_sprinting, "겨눈 채로는 못 달림")
	assert_lt(Vector2(player.velocity.x, player.velocity.z).length(), player.walk_speed * 0.7, "천천히 걸음")
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	player.arms.set_mag("rifle", 1)
	assert_true(GameCommands.combat.request_reload(player))
	await physics_frames(40)
	assert_almost(player.aiming.amount, 0.0, 0.001, "재장전하는 동안 내림")


# --- 골절 ---

func test_hard_fall_breaks_leg_and_splint_helps() -> void:
	var st := player.stats
	assert_eq(st.try_injure("fall", 10.0), "", "가볍게 떨어지면 멀쩡")
	assert_eq(st.try_injure("bite", 90.0), "", "물려서는 안 부러짐")
	assert_true(st.can_start_sprint())
	player.apply_damage(50.0, false, false, "fall")
	assert_true(st.fractures.has("leg"), "크게 떨어지면 다리가 부러짐")
	assert_true(_noted("다리가 부러졌습니다"), str(notes))
	assert_false(st.can_start_sprint(), "달릴 수 없음")
	assert_almost(st.speed_multiplier(), 0.55, 0.001)
	assert_almost(st.jump_multiplier(), 0.6, 0.001)
	player.inventory.add_item("splint", 2)
	assert_eq(GameCommands.items.request_use_slot(player, _slot("splint")), "used")
	assert_almost(st.speed_multiplier(), 1.0 - 0.45 * 0.4, 0.001, "부목을 대면 덜 느림")
	assert_eq(GameCommands.items.request_use_slot(player, _slot("splint")), "", "이미 댔으면 안 씀")
	assert_eq(player.inventory.count_item("splint"), 1)
	assert_true(_noted("부러진 곳이 없습니다"))


func _slot(id: String) -> int:
	return player.inventory.first_slot_of(id)


func test_fracture_heals_faster_with_splint_and_not_while_running() -> void:
	var st := SurvivalStats.new()
	var healed: Array = []
	st.healed.connect(func(p: String) -> void: healed.append(p))
	st.fracture("leg")
	st.tick(100.0, false)
	var bare: float = 1.0 - st.fractures["leg"]["left"]
	assert_true(st.splint())
	st.tick(100.0, false)
	var with_splint: float = 1.0 - st.fractures["leg"]["left"] - bare
	assert_almost(with_splint / bare, 5.0, 0.01, "부목을 대면 5배 빨리")
	var before: float = st.fractures["leg"]["left"]
	st.tick(1.0, true)
	assert_almost(st.fractures["leg"]["left"], before, 1e-6, "뛰는 동안에는 안 나음")
	st.sleep_tick(50.0)
	assert_almost(before - float(st.fractures["leg"]["left"]), 50.0 * 2.0 / 480.0, 1e-4, "자면 두 배")
	for i in 40:
		st.sleep_tick(10.0)
	assert_eq(healed, ["leg"])
	assert_almost(st.speed_multiplier(), 1.0, 0.001)


func test_broken_arm_slows_hands_and_painkillers_ease() -> void:
	_arm("rifle")
	player.arms.set_mag("rifle", 0)
	player.inventory.add_item("rifle_ammo", 5)
	var rifle := ItemDB.get_gun("rifle")
	var st := player.stats
	st.fracture("arm")
	assert_true(_noted("팔이 부러졌습니다"), str(notes))
	assert_almost(player.aiming.spread_multiplier(rifle, st.arm_penalty()), GunAim.ARM_SPREAD, 0.001, "더 퍼짐")
	assert_true(GameCommands.combat.request_reload(player))
	assert_almost(player.arms.reload_left, float(rifle["reload"]) * 1.7, 0.05, "재장전이 느림")
	assert_true(st.can_start_sprint(), "팔은 달리기와 상관없음")
	player.inventory.add_item("painkillers", 1)
	assert_eq(GameCommands.items.request_use_slot(player, _slot("painkillers")), "used")
	assert_almost(st.arm_penalty(), 0.25, 0.001, "진통제")
	st.fracture("leg")
	assert_true(st.can_start_sprint(), "진통제를 먹으면 부러진 다리로도 뜀")
	st.tick(181.0, false)
	assert_almost(st.arm_penalty(), 1.0, 0.001, "약효가 끝나면 다시 아픔")
	# 휘두르는 힘
	player.set_equipped("")
	var z := _statue("brute", player.global_position + Vector3(0, 0, -1.2))
	await physics_frames(3)
	player.attack_cooldown_left = 0.0
	st.stamina = 100.0
	var r := player.try_attack()
	assert_true(r["hit"], "맨손")
	assert_almost(float(r["damage"]), float(PlayerArms.FISTS["damage"]) * 0.65, 0.01)
	assert_true(z.is_active())


func test_armor_keeps_bones_whole() -> void:
	# 같은 충격이라도 막고 남은 피해로 굴리므로 방어구를 입으면 덜 부러진다
	var c: Dictionary = player.stats.cfg["injury"]["causes"]["slam"]
	var bare := 0
	var worn := 0
	for i in 400:
		player.stats.fractures = {}
		bare += int(not player.stats.try_injure("slam", 45.0).is_empty())
		worn += int(not player.stats.try_injure("slam", 45.0 * 0.5).is_empty())
	assert_almost(bare / 400.0, (45.0 - float(c["from"])) / (float(c["full"]) - float(c["from"])), 0.08, "맨몸 확률")
	assert_lt(worn, bare * 0.4, "절반을 막으면 훨씬 덜: %d/%d" % [worn, bare])


func test_fracture_saved_and_cleared_on_respawn() -> void:
	var st := player.stats
	st.fracture("arm")
	st.splint()
	st.tick(48.0, false)
	st.numb_left = 30.0
	var d: Dictionary = JSON.parse_string(JSON.stringify(st.to_dict()))
	var back := SurvivalStats.new()
	back.from_dict(d)
	assert_almost(back.fractures["arm"]["left"], 0.9, 0.001)
	assert_true(back.fractures["arm"]["splint"])
	assert_almost(back.numb_left, 30.0, 0.001)
	d.erase("fractures")
	d.erase("numb")
	back.from_dict(d)
	assert_true(back.fractures.is_empty(), "예전 저장은 멀쩡")
	st.reset()
	assert_true(st.fractures.is_empty(), "되살아나면 멀쩡")


func test_hud_shows_fracture_line() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	player.stats.fracture("leg")
	hud._process(0.016)
	assert_true(hud.vitals.get_condition_text().contains("다리 골절 (부목 필요)"), hud.vitals.get_condition_text())
	player.stats.splint()
	player.stats.tick(120.0, false)
	hud._process(0.016)
	assert_true(hud.vitals.get_condition_text().contains("아무는 중 25%"), hud.vitals.get_condition_text())


# --- 야행꾼 ---

func test_stalker_only_appears_at_night() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 43
	var day := 0
	var night := 0
	for i in 1500:
		day += int(ZombieDB.pick_weighted(rng, false) == "stalker")
		night += int(ZombieDB.pick_weighted(rng, true) == "stalker")
	assert_eq(day, 0, "낮에는 안 나옴")
	assert_gt(night, 100, "밤에는 섞여 나옴: %d" % night)
	var rd := RaidDirector.new()
	rd.enabled = false
	arena.add_child(rd)
	WorldTime.set_hour(NOON)
	for i in 300:
		assert_true(rd._pick(rd.raid_cfg()["mix"], true) != "stalker", "낮 습격에는 없음")


func test_stalker_is_silent_keen_and_lunges() -> void:
	var z := spawner.spawn("stalker", Vector3(0, 0.05, -6), 43)
	z.face(player.global_position)
	var walker := spawner.spawn("walker", Vector3(30, 0.05, 30), 43)
	assert_gt(z.sight_range(), walker.sight_range() * 1.8, "밤눈이 밝음")
	var fastest := 0.0
	for i in 120:
		await get_tree().physics_frame
		fastest = maxf(fastest, Vector2(z.velocity.x, z.velocity.z).length())
	assert_almost(fastest, float(z.cfg["chase_speed"]) * 1.25 * 1.7, 0.4, "달려듦: %.2f" % fastest)
	assert_gt(z.skills.lunge_left, 0.0, "다시 달려들 때까지 쉼")
	assert_lt(player.stats.health, 100.0, "할큄")


func test_lamp_and_campfire_weaken_stalker() -> void:
	var z := _statue("stalker", Vector3(6, 0.05, 6))
	await physics_frames(40)
	assert_false(z.skills.lit, "캄캄하면 멀쩡")
	var fast := z.chase_speed()
	var fire := _put("campfire", Vector3(8, 0, 6))
	fs.sim.insert(fire, "wood", 5)
	await physics_frames(90)
	assert_true(fs.sim.is_burning(fire), "불이 탐")
	assert_true(z.skills.lit, "모닥불 곁")
	assert_false(z.skills.burning, "불빛에는 타지 않음")
	assert_almost(z.chase_speed(), fast * 0.5, 0.01, "느려짐")
	assert_almost(z.skills.damage_multiplier(), 0.5, 0.001)
	assert_almost(z.health, z.max_health, 0.001)
	# 전등: 전기가 들어올 때만
	var lamp := _put("light", Vector3(-10, 0, -10))
	assert_false(fs.is_lit(Vector3(-8, 0, -10)), "전기가 없으면 어두움")
	var gen := _put("generator", Vector3(-10, 0, -7))
	fs.sim.insert(gen, "wood", 20)
	await physics_frames(90)
	assert_gt(lamp.power, 0.0, "전등이 켜짐")
	assert_true(fs.is_lit(Vector3(-8, 0, -10)))
	assert_false(fs.is_lit(Vector3(-10, 0, -30)), "먼 곳은 어두움")


func test_sunlight_burns_stalker_but_roof_shelters() -> void:
	WorldTime.set_hour(NOON)
	var roof := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(4, 0.3, 4)
	cs.shape = box
	roof.add_child(cs)
	roof.position = Vector3(12, 4, 12)
	arena.add_child(roof)
	var inside := _statue("stalker", Vector3(12, 0.05, 12))
	var outside := _statue("stalker", Vector3(-12, 0.05, 12))
	await physics_frames(120)
	assert_true(outside.skills.burning)
	assert_lt(outside.health, outside.max_health - 9.0, "햇빛에 탐")
	assert_false(inside.skills.burning, "지붕 아래는 괜찮음")
	assert_almost(inside.health, inside.max_health, 0.001)
	await physics_frames(480)
	assert_true(outside.is_dead(), "계속 있으면 쓰러짐")
	assert_true(inside.is_active() and not inside.is_dead())
	# 되살려 쓸 때 타던 상태가 남지 않는다
	outside.activate("walker", Vector3(-12, 0.05, 12), 5)
	assert_false(outside.skills.burning or outside.skills.lit)
