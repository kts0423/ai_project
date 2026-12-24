extends TestCase

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	await physics_frames(30)


func _aim(collider: Object, pos: Vector3) -> Dictionary:
	return {"collider": collider, "position": pos, "normal": Vector3.UP}


func _place(type: String, aim: Dictionary, viewer := Vector3(0, 0.3, 8)) -> StructurePiece:
	var ev := bs.placer.evaluate(type, aim, viewer, 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"])


func test_step_up_low_ledge_but_not_high() -> void:
	arena.add_child(TestHelpers.make_box_body(Vector3(4, 0.3, 4), Vector3(0, 0.15, -4)))
	arena.add_child(TestHelpers.make_box_body(Vector3(4, 0.7, 4), Vector3(8, 0.35, -4)))
	await physics_frames(5)
	player.global_position = Vector3(0, 0.05, 0)
	player.move_input = Vector2(0, 1)
	await physics_frames(60)  # 약 4m 전진(턱 위 4m 구간을 넘지 않게)
	assert_almost(player.global_position.y, 0.3, 0.06, "0.3m 턱은 걸어서 오름")
	assert_lt(player.global_position.z, -2.5, "턱 위로 계속 전진")
	player.move_input = Vector2.ZERO
	player.global_position = Vector3(8, 0.05, 0)
	player.velocity = Vector3.ZERO
	await physics_frames(10)
	player.move_input = Vector2(0, 1)
	await physics_frames(90)
	assert_almost(player.global_position.y, 0.0, 0.06, "0.7m 턱은 못 오름(점프 필요)")
	assert_gt(player.global_position.z, -2.1, "막힘")


func test_walls_still_block() -> void:
	arena.add_child(TestHelpers.make_box_body(Vector3(6, 3, 0.3), Vector3(0, 1.5, -3)))
	await physics_frames(5)
	player.move_input = Vector2(0, 1)
	await physics_frames(90)
	assert_gt(player.global_position.z, -2.9, "벽은 통과 못 함")
	assert_almost(player.global_position.y, 0.0, 0.06)


func test_walk_up_stairs() -> void:
	var f := _place("foundation", _aim(ground, Vector3(0, 0, -4)))
	await physics_frames(2)
	var st := _place("stairs", _aim(f, f.global_position + Vector3(0, 0.05, 0)), Vector3(0, 0.3, 8))
	assert_true(st != null, "계단 배치")
	if st == null:
		return
	# 보는 방향(-Z)으로 올라가는 계단
	assert_gt((-st.global_basis.z).dot(Vector3(0, 0, -1)), 0.99)
	await physics_frames(5)
	player.global_position = Vector3(0, 0.05, 0)
	player.move_input = Vector2(0, 1)
	var top := 0.0
	for i in 200:
		await get_tree().physics_frame
		top = maxf(top, player.global_position.y)
	assert_gt(top, f.global_position.y + 2.8, "계단 꼭대기(3m)까지 오름 (최고 %.2f)" % top)


func test_build_mode_ghost_and_place() -> void:
	var bm := player.build
	assert_true(bm != null, "플레이어에 건축 모드")
	bm.set_active(true)
	bm.select(StructureDB.menu.find("foundation"))
	player.head.rotation.x = -0.42  # 약 3.5m 앞 바닥(토대가 플레이어와 겹치지 않는 거리)
	await physics_frames(3)
	assert_true(bm.last_eval.get("ok", false), "바닥을 보면 토대 가능: %s" % bm.last_eval.get("reason"))
	assert_true(bm._ghost.visible, "미리보기 보임")
	assert_eq(bm._ghost_mesh.material_override, bm._mat_ok, "놓을 수 있는 색")
	var r := bm.place_now()
	assert_false(r["ok"], "재료 없음")
	player.inventory.add_item("wood", 40)
	r = bm.place_now()
	assert_true(r["ok"], "배치됨")
	assert_eq((r["piece"] as StructurePiece).tier, "twig", "항상 잔가지로 놓임")
	assert_eq(player.inventory.count_item("wood"), 35, "잔가지 값 나무 5")
	await physics_frames(3)
	# 같은 곳(이제 토대 위)을 보면 옆 칸 토대 자리로 맞춰짐
	assert_true(bm.target_piece != null, "바라보는 부품 인식")
	var lines := bm.status_lines()
	assert_true("\n".join(lines).contains("안정도 100%"), "바라보는 부품의 안정도: %s" % "\n".join(lines))
	bm._set_mode(BuildMode.Mode.HAMMER)
	await physics_frames(3)
	assert_true("\n".join(bm.status_lines()).contains("U 나무 강화"), "망치 강화 안내: %s" % "\n".join(bm.status_lines()))
	bm.set_active(false)
	assert_false(bm._ghost.visible)


func test_zombie_bashes_wall_in_its_way() -> void:
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(3)
	var f := _place("foundation", _aim(ground, Vector3(0, 0, 0)))
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0, 0.1, -1.3)), Vector3(0, 0.3, -8))
	assert_true(w != null)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	player.global_position = Vector3(0, 0.15, 0.5)
	var z := sp.spawn("brute", Vector3(0, 0.05, -5), 7)
	z.hear_noise(player.global_position, 50.0)  # 벽 너머 소리를 듣고 다가옴
	var hp0 := w.hp
	var t0 := Time.get_ticks_msec()
	while z.bash_hits < 2 and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	assert_gt(z.bash_hits, 1, "막힌 좀비가 벽을 부수기 시작")
	assert_lt(w.hp, hp0, "벽 내구도 감소")
	assert_lt(z.global_position.z, -1.4, "벽을 통과하지 못함")
	# 벽이 부서지면 다시 이동
	w.apply_damage(99999.0)
	await physics_frames(30)
	assert_true(z.bash_target == null, "대상 사라지면 부수기 중단")
	# 부순 뒤에도 원래 노리던 곳(플레이어 쪽)으로 계속 간다
	t0 = Time.get_ticks_msec()
	while z.global_position.z < -0.6 and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	assert_gt(z.global_position.z, -0.6, "벽이 사라진 뒤 목표 쪽으로 계속 이동")


func test_bash_noise_draws_others_to_target() -> void:
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(3)
	var f := _place("foundation", _aim(ground, Vector3(0, 0, 0)))
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0, 0.1, -1.3)), Vector3(0, 0.3, -8))
	assert_true(w != null)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	player.global_position = Vector3(0, 0.15, 0.5)
	var basher := sp.spawn("walker", Vector3(0, 0.05, -4), 11)
	var other := sp.spawn("walker", Vector3(3.0, 0.05, -4.5), 12)
	basher.hear_noise(player.global_position, 50.0)
	var t0 := Time.get_ticks_msec()
	while basher.bash_hits < 1 and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	assert_gt(basher.bash_hits, 0, "첫 좀비가 벽을 부수기 시작")
	assert_lt(basher.last_known_pos.distance_to(player.global_position), 0.5, "자기 소리로 목표를 잃지 않음")
	assert_eq(other.state, Zombie.State.INVESTIGATE, "부수는 소리를 들은 좀비가 다가옴")
	assert_lt(other.last_known_pos.distance_to(player.global_position), 0.5, "소리 난 자리가 아니라 같은 목표로 감")


func test_walls_block_zombie_sight() -> void:
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	player.global_position = Vector3(0, 0.05, 0)
	var z := sp.spawn("walker", Vector3(0, 0.05, -6), 3)
	z.face(player.global_position)
	await physics_frames(3)
	assert_true(z.can_see(player), "가림 없으면 보임")
	var f := _place("foundation", _aim(ground, Vector3(0, 0, -3)))
	await physics_frames(2)
	_place("wall", _aim(f, f.global_position + Vector3(0, 0.05, 1.3)))
	await physics_frames(3)
	assert_false(z.can_see(player), "벽 뒤는 안 보임")


func test_spikes_hurt_zombies_and_wear() -> void:
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	var spikes := _place("spikes", _aim(ground, Vector3(0, 0, -3)))
	assert_true(spikes != null)
	if spikes == null:
		return
	player.global_position = Vector3(0, 0.05, 1)
	var z := sp.spawn("walker", Vector3(0, 0.05, -6), 5)
	var zhp := z.health
	z.hear_noise(player.global_position, 50.0)
	var t0 := Time.get_ticks_msec()
	while z.health >= zhp and Time.get_ticks_msec() - t0 < 10000:
		await get_tree().physics_frame
	assert_lt(z.health, zhp, "가시에 닿은 좀비가 다침")
	assert_lt(spikes.hp, spikes.max_hp(), "가시도 닳음")
	assert_lt(z.global_position.z, -2.3, "가시 울타리를 넘지 못함")


func test_spikes_upgrade_to_metal() -> void:
	var spikes := _place("spikes", _aim(ground, Vector3(0, 0, -3)))
	assert_true(spikes != null)
	if spikes == null:
		return
	player.global_position = Vector3(0, 0.05, 1)
	var hp0 := spikes.max_hp()
	var dmg0 := spikes.spike_damage()
	assert_eq(StructureDB.next_tier("spikes", "wood"), "metal", "나무 → 철")
	player.inventory.add_item("metal_plate", 3)
	assert_true(GameCommands.build.request_upgrade(player, spikes), "철로 강화")
	assert_eq(spikes.tier, "metal")
	assert_eq(player.inventory.count_item("metal_plate"), 0, "철판 3개 사용")
	assert_gt(spikes.max_hp(), hp0 * 4.0, "철 가시는 훨씬 튼튼")
	assert_gt(spikes.spike_damage(), dmg0, "철 가시는 더 아픔")
	assert_true(spikes.display_name().contains("철"), spikes.display_name())


func test_bloater_blows_up_blocking_wall() -> void:
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(3)
	var f := _place("foundation", _aim(ground, Vector3(0, 0, 0)))
	await physics_frames(2)
	var w := _place("wall", _aim(f, Vector3(0, 0.1, -1.3)), Vector3(0, 0.3, -8))
	assert_true(w != null)
	if w == null:
		return
	var sp := ZombieSpawner.new()
	sp.enabled = false
	arena.add_child(sp)
	player.global_position = Vector3(0, 0.15, 0.5)
	var b := sp.spawn("bloater", Vector3(0, 0.05, -4), 13)
	b.hear_noise(player.global_position, 50.0)
	var hp0 := w.hp
	var t0 := Time.get_ticks_msec()
	while not b.exploded and Time.get_ticks_msec() - t0 < 12000:
		await get_tree().physics_frame
	assert_true(b.exploded, "벽에 막힌 자폭꾼은 터진다")
	var cfg_sp: Dictionary = b.cfg["special"]
	assert_gt(hp0 - w.hp, float(cfg_sp["structure_damage"]) * 0.4 - 0.01, "벽에 큰 피해 (%.0f → %.0f)" % [hp0, w.hp])


func test_ramp_not_skipped_by_step_up() -> void:
	# 걸을 수 있는 경사로에서는 턱 오르기가 끼어들지 않는다(순간 이동처럼 빨라지면 안 됨)
	var ramp := TestHelpers.make_box_body(Vector3(3, 0.3, 10), Vector3.ZERO)
	ramp.transform = Transform3D(Basis(Vector3.RIGHT, deg_to_rad(15)), Vector3(0, 1.2, -6))
	arena.add_child(ramp)
	await physics_frames(5)
	player.global_position = Vector3(0, 0.05, 1)
	player.move_input = Vector2(0, 1)
	var prev := player.global_position
	var max_step := 0.0
	for i in roundi(400.0 / player.walk_speed):
		await get_tree().physics_frame
		max_step = maxf(max_step, Vector2(player.global_position.x - prev.x, player.global_position.z - prev.z).length())
		prev = player.global_position
	assert_gt(player.global_position.y, 1.0, "경사로를 올라감")
	assert_lt(max_step, 0.1, "한 프레임 이동이 걷기 속도 수준 (최대 %.3fm)" % max_step)


func test_no_foundation_on_rock_top() -> void:
	var tw: Node3D = load("res://game/world/test_world.tscn").instantiate()
	tw.get_node("ZombieSpawner").enabled = false
	arena.add_child(tw)
	await physics_frames(5)
	var tbs: BuildingSystem = tw.get_node("BuildingSystem")
	var rock: ResourceNode = null
	for r in tw.get_node("Resources").get_children():
		if r.kind == "rock":
			rock = r
			break
	# 바위 위를 겨눠도 땅 높이로 판정되고, 바위와 겹치므로 거부
	var ev := tbs.placer.evaluate("foundation", {"collider": rock, "position": rock.global_position + Vector3(0, 0.8, 0), "normal": Vector3.UP}, rock.global_position + Vector3(0, 0, 6), 0.0)
	assert_false(ev["ok"], "바위와 겹치면 불가")
