## v0.99: 여럿이 함께 하기 다듬기. 끊긴 사람의 자리 맡아 두기, 돌아온 사람이 설 자리, 맡겨 둔 짐, 사람 수에 맞춘 적, 들어가지 못할 때의 도움말, 방 규칙.
extends TestCase

const PORT := 28850
const KEY := "0123456789abcdef0123456789abcdef"
const KEY2 := "f123456789abcdef0123456789abcdef"

var world: Node3D
var player: Player


func after_each() -> void:
	Net.leave()
	Net.part_now()
	if is_instance_valid(world):
		world.free()
	world = null
	Net.book.load_pages(null)
	WorldTime.following = false


func _open_world() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	(world.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	await physics_frames(10)


func _person(key: String, seat: int, body: Player = null) -> NetPerson:
	var p := NetPerson.new()
	p.key = key
	p.seat = seat
	p.name = "손님 %d" % seat
	p.body = body
	p.here = true
	return p


# ---------------------------------------------------------------- 자리 맡아 두기

func test_seat_waits_for_the_one_who_was_cut_off() -> void:
	var s := KeptSeats.new()
	s.keep(_person(KEY, 2), 100.0)
	assert_eq(s.seat_of(KEY), 2)
	assert_eq([s.count(), s.count(KEY), s.count(KEY2)], [1, 0, 1], "본인에게는 남의 자리가 아니다")
	assert_true(s.is_kept(2))
	assert_false(s.is_kept(2, KEY))
	assert_almost(float(s.waiting(130.0)[0]["left"]), KeptSeats.HOLD_SEC - 30.0, 0.01)
	assert_false(s.expire(100.0 + KeptSeats.HOLD_SEC - 1.0))
	assert_true(s.expire(100.0 + KeptSeats.HOLD_SEC + 1.0))
	assert_eq(s.count(), 0)


func test_free_seat_skips_kept_ones() -> void:
	Net.people = {0: NetPerson.new(), 1: _person(KEY2, 1)}
	Net.seats.keep(_person(KEY, 2), 0.0)
	assert_eq(Net._free_seat("새 사람"), 3)
	assert_eq(Net._free_seat(KEY), 2)
	Net.people[3] = _person("다른", 3)
	assert_eq(Net._free_seat("새 사람"), 2, "남은 자리가 그것뿐이면(방장이 인원을 늘려 받음) 준다")
	Net.people = {}
	Net.seats.clear()


## 기다리면 풀릴 까닭이면 이어서 해 보고, 아니면 그만둔다.
func test_return_gives_up_when_it_cannot_help() -> void:
	var back := Net.back
	back.begin()
	assert_true(back.active)
	assert_almost(back.wait_left, NetReturn.WAITS[0], 0.01)
	back.tries = 3
	back._on_refused("unreachable")
	assert_true(back.active)
	assert_almost(back.wait_left, NetReturn.WAITS[3], 0.01)
	assert_true(back.text().contains(str(ceili(back.wait_left))))
	for why: String in ["version", "password", "closed", "kicked", "full"]:
		back.begin()
		back._on_refused(why)
		assert_false(back.active, why)
	back.begin()
	back._until = 0.0
	back._on_refused("unreachable")
	assert_false(back.active, "정한 시간이 지나면 그만둔다")


# ---------------------------------------------------------------- 돌아온 사람

func test_returning_guest_stands_where_it_is_safe() -> void:
	await _open_world()
	var guest := Players.add_body(world, "Guest1", player.global_position + Vector3(3, 0.1, 0))
	await physics_frames(2)
	var at := guest.global_position
	assert_false(GuestPlace.settle(guest, player, {}, false), "빈 자리면 그대로")
	assert_eq(guest.global_position, at)
	guest.global_position = player.global_position + Vector3(60, 0, 0)
	assert_true(GuestPlace.settle(guest, player, {}, true), "처음 온 사람은 방장이 멀어졌으면 곁으로")
	assert_lt(guest.global_position.distance_to(player.global_position), 4.0)
	var bs := world.get_node("BuildingSystem") as BuildingSystem
	var spot := player.global_position + Vector3(8, 0, 0)
	bs.place("foundation", Transform3D(Basis.IDENTITY, spot), 0.0)
	await physics_frames(2)
	guest.global_position = spot + Vector3(0, -0.6, 0)
	assert_true(GuestPlace.settle(guest, player, {}, false), "그사이 지은 것 속에 서게 되면 방장 곁으로")
	assert_lt(guest.global_position.distance_to(player.global_position), 4.0)
	guest.global_position = player.global_position + Vector3(12, 40, 0)
	assert_true(GuestPlace.settle(guest, player, {}, false), "날던 헬기에서 끊긴 사람은 하늘에 세우지 않음")
	assert_lt(guest.global_position.distance_to(player.global_position), 4.0)


func test_place_goes_through_the_save_file() -> void:
	var book := GuestBook.new()
	book.load_pages(JSON.parse_string(JSON.stringify({KEY: {"name": "가", "at": 5, "state": {}, "place": {"afloat": true}}, KEY2: {"name": "나", "at": 9, "state": {}, "place": 3}})))
	assert_eq(book.place_of(KEY), {"afloat": true})
	assert_eq(book.place_of(KEY2), {})
	assert_eq(book.absent([]).map(func(d: Dictionary) -> String: return d["name"]), ["나", "가"], "최근에 온 사람부터")
	assert_eq(book.absent([KEY2]).size(), 1)


## 다시 오지 않을 사람의 짐은 방장이 꺼낼 수 있다: 하나도 잃어버리거나 늘지 않는다.
func test_left_things_can_be_taken_out() -> void:
	await _open_world()
	var guest := Players.add_body(world, "Guest1", player.global_position + Vector3(2, 0.1, 0))
	await physics_frames(2)
	guest.inventory.add_item("bandage", 3)
	guest.inventory.add_item("rifle", 1)
	guest.arms.set_mag("rifle", 4)
	var wear := ""
	for id: String in ItemDB._items:
		if WornGear.slot_of(id) == "head":
			wear = id
	guest.gear.put_on({"id": wear, "dur": 11})
	Net.book.note(_person(KEY, 1, guest))
	guest.remove_from_group(Players.GROUP)
	guest.free()
	var people := Players.all().size()
	assert_gt(Net.book.empty_out(KEY, player), 3)
	await physics_frames(2)
	assert_eq(Players.all().size(), people)
	assert_eq(Net.book.pages.size(), 0)
	var got := {}
	for s: Dictionary in DeathBags.find(get_tree()).bags()[0].items:
		got[s["id"]] = int(got.get(s["id"], 0)) + int(s["count"])
	assert_eq([got["bandage"], got["rifle"], got[wear], got[ItemDB.get_gun("rifle")["ammo"]]], [3, 1, 1, 4])
	assert_eq(Net.book.empty_out(KEY, player), 0)


# ---------------------------------------------------------------- 사람 수에 맞춘 적

func test_foes_grow_with_people_and_the_room_setting() -> void:
	for what: String in ["wave", "boss", "horde", "wander", "garrison"]:
		assert_almost(PartyScale.of(what, 1), 1.0, 0.0001, what + ": 혼자면 그대로")
		assert_gt(PartyScale.of(what, 4), PartyScale.of(what, 2), what)
	assert_almost(PartyScale.of("wave", 3), 2.0, 0.0001)
	var before: Variant = Settings.get_value("together_foes")
	Settings.set_value("together_foes", 0)
	assert_almost(PartyScale.of("wave", 4), 1.0, 0.0001, "그대로")
	Settings.set_value("together_foes", 2)
	assert_almost(PartyScale.of("wave", 3), 2.6, 0.0001, "더 많이")
	Settings.set_value("together_foes", before)


func test_garrison_grows_but_not_where_it_was_cleared() -> void:
	await _open_world()
	var list: Array = []
	for i in 8:
		list.append(["walker", player.global_position + Vector3(i * 3.0, 0, 0)])
	list.append(["tyrant", player.global_position])
	var here := player.global_position
	var f := {"center": Vector2(here.x, here.z), "pad_h": here.y, "lhalf": Vector2(20, 20)}
	assert_eq(FacilitySystem._more_posts(list, f), [])
	for i in 2:
		Players.add_body(world, "Guest%d" % i, here + Vector3(2 + i, 0.1, 0))
	var more := FacilitySystem._more_posts(list, f)
	assert_eq(more.size(), 4, "셋이면 여덟 자리에 넷을 더")
	assert_eq(more.map(func(e: Array) -> int: return e[2]), [0, 2, 4, 6], "고르게")
	assert_false(more.any(func(e: Array) -> bool: return e[0] == "tyrant"), "보스는 늘리지 않는다")


## 습격 도중에 온 사람만큼 다음 웨이브부터 커지고, 나가면 다시 준다. 저장에는 혼자일 때의 크기가 남는다.
func test_waves_follow_who_is_there() -> void:
	await _open_world()
	var rd := world.get_node("RaidDirector") as RaidDirector
	rd.enabled = false
	WorldTime.day = 5
	rd.start_raid()
	var alone := rd.wave_size
	var guest := Players.add_body(world, "Guest1", player.global_position + Vector3(3, 0.1, 0))
	rd._begin_wave()
	assert_eq(rd.wave_size, roundi(alone * 1.5))
	assert_eq(rd.save_state()["wave_size"], alone)
	guest.remove_from_group(Players.GROUP)
	guest.free()
	rd._begin_wave()
	assert_eq(rd.wave_size, alone)
	rd.end_raid("dawn")


# ---------------------------------------------------------------- 방 규칙

func test_rules_are_read_strictly() -> void:
	var mine := RoomRules.from_settings()
	assert_eq(RoomRules.read(mine.merged({"more": 3})), mine)
	assert_eq(RoomRules.read({"own_tech": true}), {})
	assert_eq(RoomRules.read(mine.merged({"together_foes": "2"}, true)), {})
	assert_eq(RoomRules.lines(mine).size(), 4)
	assert_eq(RoomRules.lines({}).size(), 0)


## 연구를 각자 하는 방: 처음 온 사람은 처음부터, 함께 쓰던 사람은 방장이 아는 데서 갈라지고, 함께 쓰는 방으로 돌아가도 잃지 않는다.
func test_own_tech_splits_and_survives() -> void:
	await _open_world()
	player.tech.start_new()
	var first: String = TechDB.start_techs()[0]
	var more := ""
	for id: String in TechDB.techs.keys():
		if not player.tech.has_tech(id):
			more = id
			break
	player.tech.unlock(more)
	Net.people = {0: NetPerson.new()}
	Net.rules = RoomRules.from_settings().merged({"own_tech": true}, true)
	var a := _person(KEY, 1)
	Net._give_body(a)
	assert_eq([a.body.tech.has_tech(first), a.body.tech.has_tech(more)], [true, false], "처음 온 사람")
	var state := a.body.save_state()
	state.erase("tech")
	Net.book.pages[KEY2] = {"name": "나", "look": "", "at": 1, "state": state, "place": {}}
	var b := _person(KEY2, 2)
	Net._give_body(b)
	assert_true(b.body.tech.has_tech(more), "함께 쓰던 사람은 방장이 아는 데서")
	assert_false(b.body.tech == player.tech)
	var third := ""
	for id: String in TechDB.techs.keys():
		if not player.tech.has_tech(id):
			third = id
	b.body.tech.unlock(third)
	assert_false(player.tech.has_tech(third))
	Net.book.note(b)
	Net.rules["own_tech"] = false
	b.body.remove_from_group(Players.GROUP)
	b.body.free()
	Net._give_body(b)
	assert_true(b.body.tech == player.tech, "함께 쓰는 방")
	Net.book.note(b)
	assert_true((Net.book.state_of(KEY2)["tech"]["unlocked"] as Array).has(third), "각자 익힌 것은 그대로 남는다")
	Net.people = {}
	Net.rules = {}


func _duel(on: bool) -> NetPerson:
	var host := NetPerson.new()
	host.here = true
	var p := _person(KEY, 1, Players.add_body(world, "Guest1", player.global_position + Vector3(0, 0, -4)))
	Net.people = {0: host, 1: p}
	Net.role = NetSession.Role.HOST
	Net.rules = RoomRules.from_settings().merged({"friendly_fire": on}, true)
	p.body.set_physics_process(false)
	player.set_physics_process(false)
	return p


func _end_duel() -> void:
	Net.role = NetSession.Role.SOLO
	Net.people = {}
	Net.rules = {}


func test_friends_are_hurt_only_when_the_room_says_so() -> void:
	await _open_world()
	var p := _duel(false)
	await physics_frames(2)
	player.rotation.y = 0.0
	player.head.rotation.x = 0.0
	player.inventory.add_item("rifle", 1)
	player.set_equipped("rifle")
	player.arms.set_mag("rifle", 5)
	GameCommands.combat.shoot_rng.seed = 3
	var level := p.body.global_position
	level.y = player.global_position.y
	p.body.global_position = level
	var past := GameCommands.combat.request_shoot(player)
	await physics_frames(20)  # 총알이 다 날아갈 때까지
	assert_eq(past["hits"], 0)
	assert_almost(p.body.stats.health, 100.0, 0.01, "꺼 두면 지나간다")
	Net.rules["friendly_fire"] = true
	player.attack_cooldown_left = 0.0
	var got: Dictionary = GameCommands.combat.request_shoot(player)
	await physics_frames(20)
	assert_eq(got["hits"], 1)
	assert_lt(p.body.stats.health, 100.0)
	p.body.stats.health = 100.0
	var was := p.body.stats.health
	var arrow := Arrow.shoot(world, "stone_arrow", player.get_eye_position(), Vector3(0, 0, -40), player, GameCommands.combat.shoot_rng)
	await physics_frames(20)
	assert_lt(p.body.stats.health, was, "화살")
	assert_false(is_instance_valid(arrow))
	p.body.stats.health = 100.0
	was = 100.0
	Blast.explode(world, p.body.global_position + Vector3(1, 1, 0), {"radius": 4.0, "player_damage": 20.0}, null, player)
	assert_lt(p.body.stats.health, was, "폭탄")
	_end_duel()


## 손님이 맞혔다는 말: 사람이 그 언저리에 있을 때만, 규칙을 켠 방에서만 받는다. 자기 자신은 맞힐 수 없다.
func test_claims_on_people_are_checked() -> void:
	await _open_world()
	var p := _duel(true)
	await physics_frames(2)
	var chest := player.global_position + Vector3.UP
	var c := NetClaim.new()
	c.add(chest, Vector3.BACK, Net.people[0].target())
	assert_eq(c.hits[0][0], -1)
	assert_false(c.body_hit(c.hits[0], p.body).is_empty())
	assert_true(c.body_hit([-2, p.body.global_position, Vector3.BACK, false], p.body).is_empty(), "자기 자신")
	assert_true(c.body_hit([-1, chest + Vector3(6, 0, 0), Vector3.BACK, false], p.body).is_empty(), "멀리")
	assert_true(c.body_hit([-4, chest, Vector3.BACK, false], p.body).is_empty(), "없는 사람")
	var was := player.stats.health
	(c.body_hit(c.hits[0], p.body)["target"] as PersonTarget).take_damage(20.0, p.body)
	assert_lt(player.stats.health, was)
	Net.rules["friendly_fire"] = false
	assert_true(c.body_hit(c.hits[0], p.body).is_empty())
	_end_duel()


# ---------------------------------------------------------------- 도움말

func test_help_reads_the_address() -> void:
	var mine := PackedStringArray(["192.168.0.7", "127.0.0.1", "100.90.1.2"])
	var vpn := PackedStringArray(["100.90.1.2"])
	var kinds := {"127.0.0.1": "self", "192.168.0.7:28760": "self", "192.168.0.5": "near", "192.168.1.5": "far_home", "10.0.0.3": "far_home",
		"100.80.3.4": "vpn", "8.8.8.8": "internet", "[2001:db8::1]:28760": "internet", "my.home.net": "name", "없는 곳": ""}
	for a: String in kinds:
		assert_eq(NetHelp.kind_of(a, mine, vpn), kinds[a], a)
	assert_eq(NetHelp.kind_of("100.80.3.4", mine, []), "carrier")
	var said := {}
	for k: String in ["self", "near", "far_home", "vpn", "carrier", "internet", "name"]:
		said[NetHelp._hint(k)] = true
	assert_eq(said.size(), 7)
	assert_eq(NetLink.vpn_addresses([{"friendly": "Tailscale", "name": "7", "addresses": ["100.90.1.2", "fe80::1"]}, {"friendly": "Wi-Fi", "name": "3", "addresses": ["192.168.0.7"]}]), PackedStringArray(["100.90.1.2"]))


func test_help_says_who_must_update() -> void:
	assert_true(NetHelp.is_older("0.9.1", "0.10.0"))
	assert_false(NetHelp.is_older("1.0", "1.0.0"))
	assert_true(NetHelp.why("version", "", "99.0.0").contains("v99.0.0"))
	assert_true(NetHelp.why("version", "", "99.0.0") != NetHelp.why("version", "", "0.1.0"))
	assert_eq(NetHelp.why("full", "8.8.8.8"), RoomDoor.reason_text("full"))
	assert_eq(NetHelp.guide().size(), 4)
	var box := HelpBox.open(get_tree().root.get_child(0) as Control if get_tree().root.get_child(0) is Control else _holder())
	await get_tree().process_frame
	assert_true(box._cancel.has_focus())
	box._close()


func _holder() -> Control:
	var c := Control.new()
	add_child(c)
	return c
