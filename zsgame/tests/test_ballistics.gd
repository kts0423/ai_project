extends TestCase
## 날아가는 총알(BulletFlight): 걸리는 시간·낙차·앞질러 겨누기·사거리·벽, 사람이 아닌 것의 겨냥 보정, 움직이는 바닥.

const G := 9.8

var arena: Node3D
var player: Player
var spawner: ZombieSpawner


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	GameCommands.combat.shoot_rng.seed = 4242
	await physics_frames(10)


## 넓은 하늘에 세운 판. 바닥에서 떨어져 있어 다른 것과 겹치지 않는다.
func _board(at: Vector3, size: Vector3) -> StaticBody3D:
	var b := TestHelpers.make_box_body(size, at)
	arena.add_child(b)
	return b


func _hits_of(from: Vector3, dir: Vector3, speed: float, reach: float) -> Array:
	var got: Array = []
	var trace := func(a: Vector3, b: Vector3) -> Dictionary:
		return arena.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a, b, 1))
	var t0 := Engine.get_physics_frames()
	BulletFlight.fire(player, from, [dir], speed, reach, from, trace, func(hits: Array) -> void: got.append([Engine.get_physics_frames() - t0, hits[0]["position"]]))
	return got


func _arm(id: String) -> void:
	player.inventory.add_item(id, 1)
	player.set_equipped(id)
	player.arms.set_mag(id, int(ItemDB.get_gun(id)["magazine"]))
	player.attack_cooldown_left = 0.0


func test_every_gun_has_a_speed_and_the_right_order() -> void:
	var v := func(id: String) -> float: return float(ItemDB.get_gun(id)["speed"])
	assert_true(v.call("sniper_rifle") > v.call("rifle") and v.call("rifle") > v.call("pistol") and v.call("pistol") > v.call("smg") and v.call("smg") > v.call("shotgun"))
	for t: String in ScientistDB.cfg()["types"]:
		assert_true(ItemDB.get_gun(str(ScientistDB.cfg()["types"][t]["gun"]["model"])).has("speed"), t)
	assert_true(ItemFacts.describe("rifle").contains("375"), "설명에 탄속")


func test_flight_takes_time_and_drops() -> void:
	var from := Vector3(0, 60, 0)
	_board(Vector3(0, 60, -150), Vector3(8, 8, 0.1))
	await physics_frames(2)
	for speed: float in [225.0, 375.0, 656.0]:
		var got := _hits_of(from, Vector3.FORWARD, speed, 200.0)
		await physics_frames(60)
		assert_eq(got.size(), 1)
		var sec := 149.95 / speed
		# 쏘는 순간 한 프레임 몫이 가고, 여기서는 프레임이 시작할 때 쏘므로 그 프레임 몫도 바로 간다
		assert_almost(float(got[0][0] + 2) / 60.0, sec, 1.01 / 60.0, "초속 %d: 걸린 시간" % speed)
		assert_almost(60.0 - (got[0][1] as Vector3).y, 0.5 * G * sec * sec, 0.02, "초속 %d: 낙차" % speed)


func test_reach_ends_the_flight_and_thin_walls_stop_it() -> void:
	var from := Vector3(0, 60, 0)
	_board(Vector3(0, 60, -100), Vector3(8, 8, 0.02))
	await physics_frames(2)
	var short := _hits_of(from, Vector3.FORWARD, 656.0, 99.0)
	var full := _hits_of(from, Vector3.FORWARD, 656.0, 101.0)
	await physics_frames(30)
	assert_eq([short.size(), full.size()], [0, 1])
	assert_eq(arena.get_children().filter(func(n: Node) -> bool: return n is BulletFlight).size(), 0, "끝난 총알은 치운다")


func test_close_shots_land_at_once() -> void:
	_arm("pistol")
	var z := spawner.spawn("walker", Vector3(0, 0, -4), 31)
	z.stun_left = 1e6
	await physics_frames(3)
	player.head.rotation.x = -atan2(player.get_eye_position().y - 0.6, 4.0)
	var r := player.arms.try_shoot()
	assert_eq(r["hits"], 1, "코앞은 쏘는 순간")
	assert_almost(z.health, z.max_health - 34.0, 0.01)


func test_moving_target_must_be_led() -> void:
	var from := Vector3(0, 60, 0)
	var mark := _board(Vector3(0, 60, -100), Vector3(1.0, 1.8, 1.0))
	var pace := Vector3(5, 0, 0)
	var move := func() -> void: mark.global_position += pace / 60.0
	for lead: bool in [false, true]:
		mark.global_position = Vector3(0, 60, -100)
		await physics_frames(2)
		get_tree().physics_frame.connect(move)
		await physics_frames(2)
		var at := mark.global_position
		var aim := BulletFlight.lead(from, at, pace if lead else Vector3.ZERO, 375.0)
		var got := _hits_of(from, (aim - from).normalized(), 375.0, 120.0)
		await physics_frames(25)
		get_tree().physics_frame.disconnect(move)
		assert_eq(got.size(), 1 if lead else 0, "앞을 겨눔 %s" % lead)
		if lead:
			var off: Vector3 = got[0][1] - (at + pace * float(got[0][0]) / 60.0)
			assert_lt(Vector2(off.x, off.y).length(), 0.2, "겨눈 한가운데에 맞음 %s" % off)


func test_gun_in_the_air_keeps_its_own_numbers() -> void:
	_arm("rifle")
	player.aiming.amount = 1.0
	var z := spawner.spawn("brute", Vector3(0, 0, -45), 31)
	z.stun_left = 1e6
	await physics_frames(3)
	var eye := player.get_eye_position()
	player.head.rotation.x = atan2(BulletFlight.lead(eye, Vector3(0, 0.9, -45), Vector3.ZERO, 375.0).y - eye.y, 45.0)
	var r := GameCommands.combat.request_shoot(player)
	assert_eq(r["hits"], 0, "아직 나는 중")
	assert_eq(z.health, z.max_health)
	player.set_equipped("")
	await physics_frames(10)
	assert_eq(r["hits"], 1)
	assert_almost(r["damage"], 75.0, 0.01, "쏠 때의 총으로 셈한다")
	# 쏜 사람이 사라지면 총알도 조용히 사라진다
	var gone := Node3D.new()
	arena.add_child(gone)
	var hits: Array = []
	BulletFlight.fire(gone, Vector3(0, 60, 0), [Vector3.FORWARD], 300.0, 60.0, Vector3(0, 60, 0), func(_a: Vector3, _b: Vector3) -> Dictionary: return {}, func(h: Array) -> void: hits.append(h))
	gone.free()
	await physics_frames(4)
	assert_eq(arena.get_children().filter(func(n: Node) -> bool: return n is BulletFlight).size(), 0)


func test_streak_leaves_the_muzzle_and_joins_the_path() -> void:
	var from := Vector3(0, 60, 0)
	var muzzle := from + Vector3(0.2, -0.2, -0.6)
	var none := func(_a: Vector3, _b: Vector3) -> Dictionary: return {}
	var f := BulletFlight.fire(player, from, [Vector3.FORWARD], 300.0, 60.0, muzzle, none, func(_h: Array) -> void: pass)
	assert_eq(f._streaks.size(), 1)
	assert_gt(f._streaks[0].global_position.x, 0.1, "총구 쪽에서 나온다")
	assert_lt(f._streaks[0].global_position.z, -BulletFlight.SEEN_FROM, "눈앞은 가리지 않는다")
	await physics_frames(8)
	assert_almost(f._streaks[0].global_position.x, 0.0, 0.001, "탄길과 만난다")
	await physics_frames(8)
	assert_false(is_instance_valid(f))
