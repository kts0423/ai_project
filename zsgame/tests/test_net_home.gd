## v0.97: 함께 타기·시설·잠·엔딩. 탈것의 모습 나르기와 옆자리, 스스로 흘러가는 것의 바뀜 가려내기, 여럿이 함께 자기.
## 게임 두 개로 하는 점검은 tools/net_play.py의 rides·sites·people·far·rest·ending.
extends TestCase

var arena: Node3D
var player: Player
var guest: Player
var bs: BuildingSystem
var fs: FactorySystem
var told: Array[String] = []


func after_each() -> void:
	GameCommands.rest._in_bed.clear()
	if is_instance_valid(arena):
		arena.free()
	arena = null
	told.clear()
	Net.role = NetSession.Role.SOLO


func _yard() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 6)
	guest = Players.add_body(arena, "Guest", Vector3(3, 0.05, 6))
	guest.told.connect(func(t: String) -> void: told.append(t))
	await physics_frames(5)


func _put(type: String, at: Vector3) -> StructurePiece:
	return bs.place(type, Transform3D(Basis(), at), 0.5, "", 0, true)


# ---------------------------------------------------------------- 탈것

func test_ride_pose_survives_the_trip() -> void:
	var p := RidePose.new()
	p.id = 513
	p.at = Vector3(-1234.5, 12.25, 987.0)
	p.turn = Quaternion(Vector3(0.1, 1, 0.05).normalized(), 2.1)
	p.v = -7.25
	p.steer = 0.42
	p.throttle = -1.0
	p.flags = RidePose.BRAKE | RidePose.AFLOAT
	p.jumps = 255
	var b := PackedByteArray()
	b.resize(RidePose.BYTES + 3)
	p.write(b, 3)
	var q := RidePose.read(b, 3)
	assert_eq([q.id, q.at, q.flags, q.jumps, q.v, q.throttle], [513, p.at, p.flags, 255, -7.25, -1.0])
	assert_true(q.turn.angle_to(p.turn) < 0.001 and absf(q.steer - 0.42) < 0.01)
	assert_true(RidePose.read(b, 4) == null or RidePose.read(b, 4).at.is_finite(), "어긋난 자리에서 읽어도")
	b.encode_float(3 + 2, NAN)
	assert_eq(RidePose.read(b, 3), null, "수가 아닌 자리는 받지 않음")
	var zero := PackedByteArray()
	zero.resize(RidePose.BYTES)
	assert_eq(RidePose.read(zero, 0), null, "방향이 없는 모습은 받지 않음")


func test_ride_track_is_smooth_and_knows_when_it_ends() -> void:
	var t := RideTrack.new()
	for i in 10:
		var p := RidePose.new()
		p.at = Vector3(i * 0.5, 0, 0)
		t.add(100.0 + i * 0.05, p, 5.0 + i * 0.05 + (0.02 if i % 2 == 1 else 0.0))
	var was := -1.0
	for i in 20:
		var x := t.at(5.15 + i * 0.016).at.x
		assert_true(x >= was and x - was < 0.4 or was < 0.0, "%.2f → %.2f" % [was, x])
		was = x
	assert_false(t.is_over(5.4))
	assert_true(t.is_over(6.5))
	assert_almost(t.last_sent(), 100.45, 0.001)
	t.add(100.2, RidePose.new(), 5.6)
	assert_almost(t.last_sent(), 100.45, 0.001, "늦게 온 옛 소식은 버림")


func test_friends_sit_beside_the_driver() -> void:
	await _yard()
	var sys := VehicleSystem.new()
	arena.add_child(sys)
	var car := sys.add_vehicle("car_pickup", Transform3D(Basis(), Vector3(0, 0.05, 0)))
	car.parts = (car.def["parts"] as Dictionary).duplicate()
	car.fuel = 20.0
	for p: Player in [player, guest]:
		p.global_position = Vector3(1.7, 0.05, 0)
	await physics_frames(3)
	assert_true(GameCommands.rides.request_drive(guest, car))
	assert_true(GameCommands.rides.request_drive(player, car))
	assert_eq([guest.seat.place, player.seat.place, car.driver], [0, 1, guest])
	assert_true(car.eye_point(0).distance_to(car.eye_point(1)) > 0.5, "다른 자리")
	assert_false(GameCommands.rides.request_recover_vehicle(player, car), "사람이 탄 차는 끌어내지 않음")
	guest.seat.get_off()
	assert_eq([guest.seat.is_mounted(), player.seat.driving, car.driver], [false, car, null], "모는 사람이 내려도 옆 사람은 그대로")
	player.seat.get_off()
	assert_true(car.is_empty())
	assert_eq(sys.by_id(car.net_id), car)


# ---------------------------------------------------------------- 스스로 흘러가는 것

func test_only_real_changes_are_told() -> void:
	var a := NetSites.sign_of({"power": "starting", "left": 60.0})
	assert_eq(NetSites.sign_of({"power": "starting", "left": 31.5}), a, "흐르는 수는 바뀐 것이 아님")
	assert_true(a[1], "흐르고 있어 가끔 바로잡음")
	assert_true(NetSites.sign_of({"power": "on", "left": 0.0})[0] != a[0])
	assert_false(NetSites.sign_of({"power": "on", "left": 0.0})[1])
	assert_true(NetSites.sign_of({"left": -1.0})[0] != NetSites.sign_of({"left": 5.0})[0], "시작한 것은 바뀐 것")


func test_facility_follows_the_host() -> void:
	arena = Node3D.new()
	add_child(arena)
	var host := FacilitySystem.new()
	var other := FacilitySystem.new()
	arena.add_child(host)
	arena.add_child(other)
	host.state_of("f_x")["power"] = FacilitySystem.POWER_STARTING
	host.state_of("f_x")["left"] = 42.0
	host.state_of("f_x")["steps"] = {"fuel": true}
	other.follow("f_x", bytes_to_var(var_to_bytes(host.net_parts()["f_x"])), 0.0)
	assert_eq([other.power("f_x"), other.state_of("f_x")["left"], other.has_step("f_x", "fuel")], [FacilitySystem.POWER_STARTING, 42.0, true])
	for bad: Variant in [3, "x", [], {"power": 7, "left": "x", "steps": 3}]:
		other.follow("f_x", bad, 0.0)
	assert_true(other.state_of("f_x")["steps"] is Dictionary, "엉뚱한 값에도 모양은 그대로")


func test_unknown_names_find_nothing() -> void:
	await _yard()
	for kind: String in [NetAsks.SITE, NetAsks.TRAIN, NetAsks.SHOP, NetAsks.VEHICLE, NetAsks.THING, NetAsks.CREATURE]:
		for bad: Variant in [null, 0, -1, 999, "", "~", "~없음", "s:", "v:x", "h:x", "?", [], ["controls"], ["controls", 1.0], ["x", {}], {}, Vector3.INF, Vector3.ZERO, NAN]:
			assert_eq(NetAsks._find(kind, bad, guest), null, "%s %s" % [kind, bad])


# ---------------------------------------------------------------- 잠

func test_everyone_must_lie_down_before_morning() -> void:
	await _yard()
	WorldTime.set_hour(23.0)
	var day := WorldTime.day
	var beds: Array[StructurePiece] = [_put("bed", Vector3(0, 0, 4)), _put("bed", Vector3(4, 0, 4))]
	for p: Player in [player, guest]:
		p.stats.fatigue = 60.0
	player.global_position = Vector3(0, 0.05, 5.2)
	guest.global_position = Vector3(4, 0.05, 5.2)
	await physics_frames(3)
	assert_eq(GameCommands.rest.request_sleep(guest, beds[1])["reason"], "waiting")
	assert_eq(GameCommands.rest.bed_of(guest), beds[1])
	assert_true(told.any(func(t: String) -> bool: return t.contains("1/2")), str(told))
	await physics_frames(30)
	assert_eq(WorldTime.day, day, "혼자서는 시간이 건너뛰지 않음")
	assert_true(guest.stats.fatigue < 60.0, "그래도 누워 있으면 피로가 풀림")
	assert_eq(GameCommands.rest.request_sleep(guest, beds[1])["reason"], "", "한 번 더 누르면 일어남")
	assert_eq(GameCommands.rest.bed_of(guest), null)
	GameCommands.rest.request_sleep(guest, beds[1])
	guest.global_position += Vector3(2, 0, 0)
	await physics_frames(2)
	assert_eq(GameCommands.rest.bed_of(guest), null, "걸으면 일어남")
	guest.global_position = Vector3(4, 0.05, 5.2)
	await physics_frames(2)
	GameCommands.rest.request_sleep(guest, beds[1])
	GameCommands.rest.request_sleep(player, beds[0])
	await physics_frames(3)
	assert_eq(WorldTime.day, day + 1, "모두 누우면 아침")
	assert_true(player.stats.fatigue < 5.0 and guest.stats.fatigue < 5.0)
	assert_eq([player.waking.home_bed, guest.waking.home_bed], [beds[0].piece_id, beds[1].piece_id], "저마다의 침대")


func test_the_dead_do_not_keep_others_awake() -> void:
	await _yard()
	WorldTime.set_hour(23.0)
	var day := WorldTime.day
	var bed := _put("bed", Vector3(0, 0, 4))
	player.stats.fatigue = 60.0
	player.global_position = Vector3(0, 0.05, 5.2)
	guest.apply_damage(500.0, false, false, "fall")
	await physics_frames(3)
	assert_true(GameCommands.rest.request_sleep(player, bed)["slept"])
	assert_eq(WorldTime.day, day + 1)


## 침대를 정하지 않은 손님이 빈 침대를 차지하지 않는다.
func test_a_guest_without_a_bed_leaves_beds_free() -> void:
	await _yard()
	var home := SettlerSystem.new()
	arena.add_child(home)
	var mine := _put("bed", Vector3(0, 0, 0))
	var spare := _put("bed", Vector3(4, 0, 0))
	player.waking.home_bed = mine.piece_id
	assert_eq(home.free_beds(), [spare] as Array[StructurePiece])
	player.waking.home_bed = 0
	assert_eq(home.free_beds(), [mine] as Array[StructurePiece], "아무도 정하지 않았으면 일어날 침대 하나를 남김")
