## v0.36: 물리 — 건축 붕괴 잔해, 물리로 쓰러지는 좀비, 던지고 버리는 물건, 폭발 충격, 낙하 피해.
extends TestCase

var made: Array[Node] = []


func before_each() -> void:
	Ragdoll.enabled = true


func after_each() -> void:
	for n in made:
		if is_instance_valid(n):
			n.queue_free()
	made.clear()
	Ragdoll.active.clear()


func _keep(n: Node) -> Node:
	add_child(n)
	made.append(n)
	return n


func _floor(size := 60.0) -> StaticBody3D:
	var b := StaticBody3D.new()
	b.collision_layer = 1
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(size, 1, size)
	cs.shape = box
	cs.position.y = -0.5
	b.add_child(cs)
	return _keep(b)


func _player(at := Vector3(0, 0.1, 8)) -> Player:
	var p: Player = load(TestHelpers.PLAYER_SCENE).instantiate()
	p.use_device_input = false
	_keep(p)
	p.global_position = at
	return p


func _zombie(at: Vector3, type := "walker") -> Zombie:
	var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
	_keep(z)
	z.activate(type, at, 7)
	return z


func _pickups() -> Node3D:
	var root: Node3D = load("res://game/world/dynamic_pickups.gd").new()
	return _keep(root)


# ---------------------------------------------------------------- 조각 자르기

func test_split_keeps_volume_and_convexity() -> void:
	for type: String in ["wall", "floor_tri", "roof", "ramp"]:
		for s: Dictionary in PieceShapes.solids(type):
			var c := Breakup.center_of(s)
			var ax := Breakup._axes(s)
			var halves := Breakup.split(s, c, ax[0])
			assert_eq(halves.size(), 2, type)
			var v := Breakup.volume(halves[0]) + Breakup.volume(halves[1])
			assert_almost(v / Breakup.volume(s), 1.0, 0.02, type + " 부피 보존")
			break


func test_every_piece_and_tier_breaks_into_chunks() -> void:
	for type: String in StructureDB.menu:
		for tier: String in ["twig", "wood", "stone", "metal", "steel"]:
			var list := Breakup.chunks(type, tier)
			assert_true(list.size() >= 1 and list.size() <= Breakup.MAX_CHUNKS, "%s %s 조각 %d개" % [type, tier, list.size()])
			var share := 0.0
			for c: Dictionary in list:
				share += float(c["share"])
				assert_true((c["mesh"] as ArrayMesh).get_surface_count() == 1 and (c["shape"] as ConvexPolygonShape3D).points.size() >= 6)
			assert_almost(share, 1.0, 0.01)
	assert_true(Breakup.chunks("wall", "wood").size() >= 4, "나무 벽은 널 여러 장")
	assert_true(Breakup.chunks("wall", "wood") == Breakup.chunks("wall", "wood"), "한 번만 계산")
	var wall := PieceShapes.solids("wall")
	assert_gt(Breakup.mass_of(wall, "stone"), Breakup.mass_of(wall, "wood") * 3.0, "돌은 나무보다 훨씬 무거움")


# ---------------------------------------------------------------- 붕괴

func _tower() -> Array:
	_floor()
	var bs: BuildingSystem = _keep(BuildingSystem.new())
	var f := bs.place("foundation", Transform3D(), 0.5, "stone")
	var w := bs.place("wall", Transform3D(Basis(), Vector3(0, 0, 1.5)), 1.0, "stone")
	var deck := bs.place("floor", Transform3D(Basis(), Vector3(0, 3.0, 0)), 1.0, "stone")
	return [bs, f, w, deck]


func test_destroyed_piece_scatters_away_from_the_blow() -> void:
	var t := _tower()
	_player()
	var bs: BuildingSystem = t[0]
	var deck: StructurePiece = t[3]
	assert_gt(deck.stability, 0.05, "바닥은 벽이 받침")
	(t[2] as StructurePiece).apply_damage(99999.0, Vector3(0, 1, 4))  # 남쪽에서 때림
	assert_eq(bs.pieces.size(), 1, "벽이 부서지고 바닥도 무너짐")
	var chunks := bs.debris.bodies.filter(func(b: LooseChunk) -> bool: return not b.whole)
	var whole := bs.debris.bodies.filter(func(b: LooseChunk) -> bool: return b.whole)
	assert_gt(chunks.size(), 3, "벽 조각")
	assert_eq(whole.size(), 1, "바닥은 통째로 떨어짐")
	var z := 0.0
	for b: LooseChunk in chunks:
		z += b.linear_velocity.z / chunks.size()
	assert_lt(z, -0.5, "조각이 때린 쪽 반대로 튐 %.2f" % z)


func test_falling_piece_shatters_on_the_ground_and_is_cleaned_up() -> void:
	var t := _tower()
	_player()
	var bs: BuildingSystem = t[0]
	bs.destroy(t[2])
	await physics_frames(12)
	assert_eq(bs.debris.bodies.filter(func(b: LooseChunk) -> bool: return b.whole).size(), 1, "아직 떨어지는 중")
	var top := 0.0
	for i in 20:
		await physics_frames(6)
		if bs.debris.bodies.filter(func(b: LooseChunk) -> bool: return b.whole).is_empty():
			break
	assert_eq(bs.debris.bodies.filter(func(b: LooseChunk) -> bool: return b.whole).size(), 0, "토대에 부딪혀 쪼개짐")
	await physics_frames(150)
	for b in bs.debris.bodies:
		top = maxf(top, b.global_position.y)
		assert_gt(b.global_position.y, -0.6, "땅을 뚫지 않음")
	assert_lt(top, 1.2, "모두 내려앉음")
	for b in bs.debris.bodies:
		b.age = 100.0
	await physics_frames(100)
	assert_eq(bs.debris.bodies.size(), 0, "시간이 지나면 사라짐")


func test_falling_debris_hurts_zombie_and_player_once() -> void:
	var t := _tower()
	var bs: BuildingSystem = t[0]
	bs.place("wall", Transform3D(Basis(), Vector3(0, 0, -1.5)), 1.0, "stone")
	bs.destroy(bs.pieces[4])  # 받침 하나만 없앰: 아직 서 있음
	assert_eq(bs.pieces.size(), 3)
	var p := _player(Vector3(-0.9, 0.05, 0))
	var z := _zombie(Vector3(0.9, 0.05, 0), "brute")
	z.set_physics_process(false)  # 플레이어를 때리지 않게
	await physics_frames(5)
	bs.debris.clear()
	var hp := z.health
	bs.destroy(t[2])
	await physics_frames(70)
	assert_lt(z.health, hp, "좀비가 깔림")
	assert_lt(p.stats.health, 100.0, "플레이어도 다침")
	assert_gt(p.stats.health, 100.0 - DebrisField.CRUSH_PLAYER_MAX - 5.0, "여러 번 다치지 않음 %.0f" % p.stats.health)


func test_body_limit_and_far_or_loading_makes_none() -> void:
	_floor()
	var bs: BuildingSystem = _keep(BuildingSystem.new())
	var p := _player(Vector3(200, 0, 0))
	var f := bs.place("foundation", Transform3D(), 0.5, "wood")
	bs.destroy(f)
	assert_eq(bs.debris.bodies.size(), 0, "멀면 만들지 않음")
	p.global_position = Vector3(0, 0, 6)
	for i in 30:
		bs.destroy(bs.place("wall", Transform3D(Basis(), Vector3(i * 0.5, 0, 0)), 1.0, "wood", 0, true))
	assert_true(bs.debris.bodies.size() <= DebrisField.body_limit() and bs.debris.room() >= int(DebrisField.body_limit() * 0.25), "상한을 지키고 떨어질 부품 자리를 남김 %d" % bs.debris.bodies.size())
	bs.clear_all()
	assert_eq(bs.debris.bodies.size(), 0, "불러오기 전에 치움")


# ---------------------------------------------------------------- 쓰러지는 좀비

func test_zombie_falls_as_ragdoll_in_hit_direction_and_settles() -> void:
	_floor()
	var p := _player()
	var z := _zombie(Vector3(0, 0.02, 0))
	await physics_frames(5)
	var before := z.global_position
	z.note_hit(z.global_position + Vector3(0, 1.2, 0), Vector3(0, 60, -420))
	z.take_damage(9999.0, p)
	assert_true(z.ragdoll != null, "가까이서는 물리로 쓰러짐")
	assert_eq(z.ragdoll.bodies.size(), Ragdoll.PARTS.size())
	await physics_frames(60)
	var c := z.ragdoll.center()
	assert_lt(c.z, before.z - 0.6, "맞은 쪽으로 밀려남 %.2f" % c.z)
	assert_lt(c.y, 0.75, "쓰러짐 %.2f" % c.y)
	for n: String in z.ragdoll.bodies:
		var b: RigidBody3D = z.ragdoll.bodies[n]
		assert_gt(b.global_position.y, -0.1, n + " 땅 위")
		assert_lt(b.global_position.distance_to(c), 2.2, n + " 떨어져 나가지 않음")
	await physics_frames(int(Ragdoll.LIFE_SEC * 60))
	assert_true(z.ragdoll.settled, "멈추면 굳음")
	assert_eq(Ragdoll.active.size(), 0)
	var skel: Skeleton3D = z._skel
	var head: Vector3 = skel.global_transform * skel.get_bone_global_pose(skel.find_bone("Head")).origin
	assert_lt(head.y, 0.7, "굳은 뒤에도 누운 자세 %.2f" % head.y)
	# 풀에서 다시 쓰면 선 자세로
	z.deactivate()
	z.activate("walker", Vector3(3, 0.02, 0), 9)
	assert_true(z.ragdoll == null)
	await physics_frames(3)
	head = skel.global_transform * skel.get_bone_global_pose(skel.find_bone("Head")).origin
	assert_gt(head.y, 0.9, "다시 일어섬 %.2f" % head.y)


func test_ragdoll_limits() -> void:
	_floor()
	var p := _player()
	var far := _zombie(Vector3(0, 0, -60))
	far.take_damage(9999.0, p)
	assert_true(far.ragdoll == null, "멀면 애니메이션")
	assert_eq(far.figure.current_action(), "death")
	var n := 0
	for i in Ragdoll.limit() + 3:
		var z := _zombie(Vector3(i * 1.5 - 9.0, 0.02, -4))
		z.take_damage(9999.0, p)
		n += 1 if z.ragdoll != null else 0
	assert_eq(n, Ragdoll.limit(), "동시에 움직이는 수 제한")
	for type: String in ["runner", "brute", "bloater", "spitter", "armored", "tyrant", "screamer"]:
		Ragdoll.active.clear()
		if ZombieDB.get_type(type).is_empty():
			continue
		var z := _zombie(Vector3(4, 0.02, 2), type)
		z.take_damage(99999.0, p)
		assert_true(z.ragdoll != null, type + "도 물리로 쓰러짐")


func test_zombie_falling_from_height_is_hurt() -> void:
	_floor()
	_player()
	var z := _zombie(Vector3(0, 9, 0), "brute")
	await physics_frames(120)
	assert_true(z.is_on_floor() or z.is_dead())
	assert_lt(z.health, z.max_health, "9m 낙하")


# ---------------------------------------------------------------- 폭탄

func test_pipe_bomb_is_thrown_bounces_and_explodes() -> void:
	_floor()
	var p := _player(Vector3(0, 0.05, 8))
	await physics_frames(5)
	assert_true(CraftingDB.get_recipe("pipe_bomb").size() > 0 and ItemDB.is_handy("pipe_bomb"))
	p.inventory.add_item("pipe_bomb", 2)
	assert_eq(GameCommands.items.request_equip(p, "pipe_bomb"), "equipped")
	p.rotation.y = 0.0
	var near := _zombie(Vector3(0, 0.02, -4.5))
	var hidden := _zombie(Vector3(0, 0.02, 30))
	near.set_physics_process(false)
	hidden.set_physics_process(false)
	var noises: Array = []
	var on_noise := func(_pos: Vector3, r: float) -> void: noises.append(r)
	EventBus.noise_emitted.connect(on_noise)
	var bomb := p.arms.try_throw()
	assert_true(bomb != null, "던짐")
	assert_eq(p.inventory.count_item("pipe_bomb"), 1)
	assert_true(p.arms.try_throw() == null, "바로 또 던질 수 없음")
	assert_false(p.view_model.weapon.visible, "손을 떠남")
	var start := bomb.global_position
	await physics_frames(100)
	assert_true(is_instance_valid(bomb), "심지가 타는 동안은 안 터짐")
	assert_gt(bomb.bounces, 0, "땅에 튕김")
	assert_lt(bomb.global_position.z, start.z - 6.0, "앞으로 날아감")
	assert_gt(bomb.global_position.y, -0.05)
	assert_true(p.view_model.weapon.visible, "다음 폭탄을 꺼냄")
	bomb.global_position = Vector3(0.8, 0.1, -3.5)
	bomb.linear_velocity = Vector3.ZERO
	await physics_frames(100)
	assert_false(is_instance_valid(bomb), "터짐")
	assert_true(near.is_dead(), "가까운 좀비")
	assert_true(near.ragdoll != null and near.ragdoll.center().distance_to(Vector3(0, 0, -4.5)) > 1.0, "날아감")
	assert_eq(hidden.health, hidden.max_health, "먼 좀비는 무사")
	assert_true(noises.max() >= 60.0, "큰 소리")
	EventBus.noise_emitted.disconnect(on_noise)


func test_wall_shields_from_blast_and_blast_moves_loose_things() -> void:
	_floor()
	var bs: BuildingSystem = _keep(BuildingSystem.new())
	bs.place("wall", Transform3D(Basis(), Vector3(0, 0, 0)), 1.0, "steel", 0, true)
	var p := _player(Vector3(0, 0.05, 1.2))
	var root := _pickups()
	var item: Pickup = root.spawn("wood", 3, Vector3(1.5, 0.13, -3))
	item.throw_with(Vector3.ZERO)
	await physics_frames(3)
	var hp := p.stats.health
	Blast.explode(p, Vector3(0, 0.6, -1.5), {"radius": 5.0, "player_damage": 75.0, "structure_damage": 10.0, "push": 8.0})
	assert_eq(p.stats.health, hp, "벽 뒤는 안전")
	await physics_frames(20)
	assert_gt(item.global_position.distance_to(Vector3(1.5, 0.13, -3)), 0.8, "바닥 물건이 날아감")
	p.global_position = Vector3(0, 0.05, -3)
	await physics_frames(3)
	Blast.explode(p, Vector3(0, 0.6, -1.5), {"radius": 5.0, "player_damage": 75.0, "push": 8.0})
	assert_lt(p.stats.health, hp - 30.0, "가까이는 크게 다침")
	assert_gt(p.sight.shake, 0.3, "시점이 흔들림")


# ---------------------------------------------------------------- 버리기

## 오래 돌아다녀도 물건이 끝없이 쌓이지 않는다: 다 주운 것은 지우고, 멀리 두고 온 전리품은 30분 뒤 없어진다.
func test_old_loot_and_picked_up_items_are_cleared() -> void:
	_floor()
	var root := _pickups()
	var p := _player(Vector3(0, 0.05, 0))
	p.add_to_group("player")
	var rng := RandomNumberGenerator.new()
	var loot := [{"item": "cloth", "chance": 1.0, "min": 1, "max": 1}]
	var near: Pickup = GameCommands.gather.drop_loot(Vector3(4, 0, 0), loot, rng)[0]
	var far: Pickup = GameCommands.gather.drop_loot(Vector3(200, 0, 0), loot, rng)[0]
	var mine: Pickup = root.spawn("wood", 3, Vector3(200, 0, 5))
	var taken: Pickup = root.spawn("wood", 3, Vector3(2, 0, 0))
	taken.set_remaining(0)
	assert_eq(far.left_sec, root.LOOT_SEC, "전리품에는 남은 시간이 있음")
	assert_eq(mine.left_sec, -1.0, "버린 물건에는 없음")
	far.left_sec = 1.0
	near.left_sec = 1.0
	var saved: Dictionary = root.save_state()
	assert_eq((saved["pickups"] as Array).size(), 3, "다 주운 것은 저장하지 않음")
	await physics_frames(200)
	assert_false(is_instance_valid(taken), "다 주운 것은 지움")
	assert_false(is_instance_valid(far), "멀리 두고 온 전리품은 없어짐")
	assert_true(is_instance_valid(near) and near.left_sec == 1.0, "곁의 전리품은 그대로")
	assert_true(is_instance_valid(mine), "직접 버린 물건은 남음")
	var next: int = saved["next_id"]
	root.load_state(saved)
	assert_eq(root.save_state()["next_id"], next, "불러오기가 번호를 늘리지 않음")
	assert_eq(root.get_children().map(func(q: Pickup) -> float: return q.left_sec), [1.0, 1.0, -1.0], "남은 시간도 저장됨")


func test_drop_item_flies_rolls_and_keeps_wear() -> void:
	_floor()
	var root := _pickups()
	var p := _player(Vector3(0, 0.05, 0))
	await physics_frames(5)
	p.inventory.add_item("wood", 12)
	var slot := p.inventory.first_slot_of("wood")
	var d := GameCommands.items.request_drop(p, slot, 5)
	assert_true(d != null and d.quantity == 5 and d.is_moving())
	assert_eq(p.inventory.count_item("wood"), 7)
	await physics_frames(30)
	var saved: Dictionary = root.save_state()
	assert_eq((saved["pickups"] as Array).size(), 1, "나는 중에도 저장됨")
	for i in 40:
		await physics_frames(10)
		if not d.is_moving():
			break
	assert_false(d.is_moving(), "멈춤")
	assert_lt(d.global_position.z, -0.8, "앞에 떨어짐")
	assert_almost(d.global_position.y, d.solid_size().y * 0.5, 0.12, "바닥에 놓임")
	# 닳은 도구는 닳은 채로
	p.inventory.add_item("fire_axe", 1, [33])
	GameCommands.items.request_equip(p, "fire_axe")
	var axe := p.drop_held()
	assert_eq(axe.durability, 33)
	assert_eq(p.equipped_id, "", "버리면 맨손")
	assert_true(axe.get_node("Mesh").get_child_count() > 0, "도끼 모양 그대로")
	assert_true(p.drop_held() == null, "맨손은 버릴 것이 없음")
	assert_eq(GameCommands.items.request_drop(p, 20), null, "빈 칸")


func test_item_on_floor_falls_when_floor_is_gone() -> void:
	var t := _tower()
	_player()
	var root := _pickups()
	var item: Pickup = root.spawn("stone", 2, Vector3(0, 3.15, -0.5))
	(t[0] as BuildingSystem).destroy(t[2])
	await physics_frames(90)
	assert_lt(item.global_position.y, 1.2, "바닥과 함께 내려감")


func test_bullet_pushes_loose_items() -> void:
	_floor()
	var root := _pickups()
	var p := _player(Vector3(0, 0.05, 4))
	var item: Pickup = root.spawn("cloth", 1, Vector3(0, 0.2, 0))
	item.throw_with(Vector3.ZERO)
	await physics_frames(20)
	GameCommands.combat.push_loose(p, Vector3(0, 0.15, 3), Vector3(0, 0.1, -5), 90.0)
	await physics_frames(20)
	assert_lt(item.global_position.z, -0.3, "총알에 밀림")


# ---------------------------------------------------------------- 낙하

func test_fall_damage_curve_and_landing() -> void:
	assert_eq(Player.fall_damage(9.0), 0.0, "4m쯤은 괜찮음")
	assert_gt(Player.fall_damage(12.5), 15.0)
	assert_lt(Player.fall_damage(12.5), 35.0, "8m")
	assert_true(Player.fall_damage(18.5) >= 100.0, "17m는 죽음")
	_floor()
	var p := _player(Vector3(0, 2.5, 0))
	await physics_frames(60)
	assert_true(p.is_on_floor())
	assert_eq(p.stats.health, 100.0, "2.5m는 안 다침")
	p.global_position = Vector3(0, 9.0, 0)
	p.velocity = Vector3.ZERO
	await physics_frames(100)
	assert_lt(p.stats.health, 90.0, "9m는 다침 %.0f" % p.stats.health)
	assert_gt(p.stats.health, 40.0, "죽지는 않음")
