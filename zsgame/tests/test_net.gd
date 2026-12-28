## v0.94: 함께 하기의 연결. 글·주소·문 앞 확인·움직임 묶음·손님 장부·손님 몸의 속도와 벽 확인, 한 컴퓨터에서 방장과 손님을 함께 돌려 보기.
## 게임 두 개로 하는 점검은 tools/net_play.py.
extends TestCase

const PORT := 28840
const KEY := "0123456789abcdef0123456789abcdef"

var arena: Node3D
var world: Node3D
var player: Player
var guest: Player
var holder: Node
var friend: NetSession  # 같은 프로세스 안의 손님


func after_each() -> void:
	if is_instance_valid(holder):
		holder.free()
	Net.leave()
	Net.part_now()
	for n: Node in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	holder = null
	Net.book.load_pages(null)
	Net.last_visit = {}
	Settings.values["person_name"] = ""
	WorldTime.following = false


func _until(cond: Callable, sec: float) -> bool:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < sec * 1000.0:
		if cond.call():
			return true
		await get_tree().process_frame
	return false


# ---------------------------------------------------------------- 글과 주소

func test_words_from_other_computers_are_cleaned() -> void:
	assert_eq(NetWords.plain("  안녕\n하세요\u202e! ", 20), "안녕 하세요!")
	assert_eq(NetWords.plain("가나다라마", 3), "가나다")
	assert_eq(NetWords.plain("\u200b\u0007", 10), "")
	assert_eq(NetWords.read(PackedByteArray([1, 2])), null)
	assert_eq(NetWords.read(var_to_bytes({"a": 1})), {"a": 1})
	assert_true(NetWords.fits({"a": 1, "b": "x"}, {"a": TYPE_INT}))
	assert_false(NetWords.fits({"a": "1"}, {"a": TYPE_INT}))
	assert_false(NetWords.fits(null, {}))
	assert_true(NetWords.is_plain([1, {"a": Vector3.ONE}]))
	assert_false(NetWords.is_plain([self]))


func test_addresses() -> void:
	assert_eq(NetLink.parse_address(" 192.168.0.5 "), ["192.168.0.5", NetLink.PORT])
	assert_eq(NetLink.parse_address("192.168.0.5:9000"), ["192.168.0.5", 9000])
	assert_eq(NetLink.parse_address("[::1]:9000"), ["::1", 9000])
	assert_eq(NetLink.parse_address("my-home.example"), ["my-home.example", NetLink.PORT])
	for bad: String in ["", "없는 곳", "1.2.3.4:99999", "1.2.3.4:x", "[::1", "a b"]:
		assert_eq(NetLink.parse_address(bad), [], bad)
	assert_eq(NetLink.show_address("192.168.0.5", NetLink.PORT), "192.168.0.5")
	assert_eq(NetLink.show_address("192.168.0.5", 9000), "192.168.0.5:9000")
	assert_eq(NetLink.parse_address(NetLink.show_address("fe80::1", 9000)), ["fe80::1", 9000])
	assert_true(NetLink.is_home("192.168.1.9") and NetLink.is_home("10.0.0.2") and not NetLink.is_home("8.8.8.8"))
	assert_true(NetLink.is_public("8.8.8.8") and not NetLink.is_public("100.64.3.2") and not NetLink.is_public("192.168.0.1") and not NetLink.is_public(""))


func test_beacon_answers_are_checked() -> void:
	var good := {"id": "a", "name": "섬\n하나", "now": 1, "max": 4, "lock": false, "version": "1", "port": 28760}
	var pack := func(d: Variant) -> PackedByteArray: return RoomBeacon.ANSWER.to_ascii_buffer() + var_to_bytes(d)
	assert_eq(RoomBeacon.read_answer(pack.call(good))["name"], "섬 하나")
	assert_eq(RoomBeacon.read_answer(pack.call(good.merged({"port": 0}, true))), {})
	assert_eq(RoomBeacon.read_answer(pack.call(good.merged({"now": "1"}, true))), {})
	assert_eq(RoomBeacon.read_answer(pack.call([1])), {})
	assert_eq(RoomBeacon.read_answer("hello".to_ascii_buffer()), {})


# ---------------------------------------------------------------- 문 앞

func _card(secret: String, nonce: PackedByteArray) -> Dictionary:
	return RoomDoor.reply({"key": KEY, "name": "손님", "look": "sam", "lang": "ko"}, secret, nonce)


func test_door_checks_version_data_and_password() -> void:
	var door := RoomDoor.new()
	door.password = "열려라"
	var nonce := RoomDoor.fresh_nonce()
	assert_eq(RoomDoor.check_hello(door.hello(nonce)), "")
	assert_eq(RoomDoor.check_hello(door.hello(nonce).merged({"version": "0"}, true)), "version")
	assert_eq(RoomDoor.check_hello(door.hello(nonce).merged({"data": "0"}, true)), "data")
	assert_eq(RoomDoor.check_hello(door.hello(nonce).merged({"nonce": PackedByteArray()}, true)), "broken")
	assert_eq(RoomDoor.check_hello({}), "broken")
	assert_eq(door.judge(_card("열려라", nonce), nonce, "a", 0.0), "")
	assert_eq(door.judge(_card("열려라", nonce), RoomDoor.fresh_nonce(), "a", 0.0), "password", "엿들은 답은 다시 쓸 수 없다")
	assert_eq(door.judge(_card("열려라", nonce).merged({"version": "0"}, true), nonce, "a", 0.0), "version")
	assert_eq(door.judge(_card("열려라", nonce).merged({"key": "../x"}, true), nonce, "a", 0.0), "broken")
	assert_eq(door.judge("x", nonce, "a", 0.0), "broken")


func test_door_rests_after_wrong_passwords() -> void:
	var door := RoomDoor.new()
	door.password = "1234"
	var nonce := RoomDoor.fresh_nonce()
	for i in RoomDoor.MAX_WRONG:
		assert_eq(door.judge(_card("x", nonce), nonce, "b", 10.0), "password")
	assert_eq(door.judge(_card("1234", nonce), nonce, "b", 11.0), "rest")
	assert_eq(door.judge(_card("1234", nonce), nonce, "c", 11.0), "", "다른 주소는 상관없다")
	assert_eq(door.judge(_card("1234", nonce), nonce, "b", 11.0 + RoomDoor.WRONG_REST_SEC), "")


func test_every_reason_has_its_own_text() -> void:
	var texts := {}
	for why: String in ["address", "unreachable", "broken", "version", "data", "password", "locked", "rest", "full", "island", "kicked", "closed", "again", "lost"]:
		texts[RoomDoor.reason_text(why)] = true
	assert_eq(texts.size(), 14)


# ---------------------------------------------------------------- 움직임

func test_pose_survives_the_trip() -> void:
	var a := PersonPose.new()
	a.at = Vector3(-1234.56, 7.25, 2100.01)
	a.yaw = -1.2
	a.pitch = 0.7
	a.flags = PersonPose.CROUCH | PersonPose.LIGHT
	a.held = "rifle"
	a.act = 200
	var b := PackedByteArray()
	b.resize(3 + PersonPose.BYTES)
	a.write(b, 3)
	var c := PersonPose.read(b, 3)
	assert_lt(c.at.distance_to(a.at), 0.001)
	assert_almost(angle_difference(c.yaw, a.yaw), 0.0, 0.0002)
	assert_almost(c.pitch, a.pitch, 0.0002)
	assert_eq([c.flags, c.held, c.act], [a.flags, "rifle", 200])
	b.encode_float(3, NAN)
	assert_eq(PersonPose.read(b, 3), null)
	b.encode_float(3, 1e9)
	assert_eq(PersonPose.read(b, 3), null)
	assert_eq(PersonPose.read(b, 10), null)


func test_track_is_smooth_when_packets_are_late_or_lost() -> void:
	var track := PoseTrack.new()
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	var inbox: Array = []
	for i in 80:  # 초당 5m로 4초, 50~90ms 늦고 다섯에 하나는 사라진다
		if rng.randf() > 0.2:
			var p := PersonPose.new()
			p.at = Vector3(i * 0.05 * 5.0, 0, 0)
			inbox.append([i * 0.05 + rng.randf_range(0.05, 0.09), i * 0.05, p])
	inbox.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var now := 0.0
	var was := 0.0
	var worst := 0.0
	while now < 3.9:
		while not inbox.is_empty() and float(inbox[0][0]) <= now:
			var e: Array = inbox.pop_front()
			track.add(e[1], e[2], now)
		if now > 0.6:
			var x := track.at(now).at.x
			assert_gt(x, was - 0.001, "되돌아가지 않는다")
			worst = maxf(worst, x - was) if was > 0.0 else 0.0
			was = x
		now += 1.0 / 60.0
	assert_gt(was, 3.6 * 5.0 - 1.0)
	assert_lt(worst, 0.35, "한 프레임에 크게 뛰지 않는다")


func test_track_does_not_glide_through_a_jump() -> void:
	var track := PoseTrack.new()
	for i in 6:
		var p := PersonPose.new()
		p.at = Vector3(0 if i < 3 else 500, 0, 0)
		track.add(i * 0.05, p, i * 0.05)
	for i in 20:
		var x := track.at(0.1 + i * 0.01).at.x
		assert_true(is_equal_approx(x, 0.0) or is_equal_approx(x, 500.0), str(x))


# ---------------------------------------------------------------- 방장이 확인하는 손님의 몸

func _posted(at := Vector3(0, 0, 0)) -> GuestBody:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	guest = Players.add_body(arena, "Guest", at)
	guest.post = GuestBody.new(guest)
	return guest.post


func _pose_at(at: Vector3) -> PersonPose:
	var p := PersonPose.new()
	p.at = at
	return p


func test_guest_body_follows_honest_steps_and_refuses_leaps() -> void:
	var post := _posted(Vector3(3, 0, 3))
	var moves := [0]
	post.placed.connect(func(_off: bool) -> void: moves[0] += 1)
	await physics_frames(2)
	for i in 60:
		post.take(_pose_at(guest.global_position + Vector3(0.08, 0, 0)), post.turn)
		await physics_frames(1)
	assert_almost(guest.global_position.x, 3.0 + 60 * 0.08, 0.2)
	assert_eq([post.refused, moves[0]], [0, 0])
	var here := guest.global_position
	for i in 45:
		post.take(_pose_at(here + Vector3(40, 0, 0)), post.turn)
		await physics_frames(1)
	assert_eq(guest.global_position, here)
	assert_gt(post.refused, 20)
	assert_eq(moves[0], 1, "손님에게 제자리를 알린다")
	post.take(_pose_at(here + Vector3(1, 0, 0)), post.turn - 1)
	await physics_frames(2)
	assert_eq(guest.global_position, here, "옮겨지기 전에 보낸 움직임은 버린다")


func test_guest_body_cannot_pass_walls() -> void:
	var post := _posted(Vector3(0, 0, 4))
	arena.add_child(TestHelpers.make_box_body(Vector3(8, 3, 0.3), Vector3(0, 1.5, 2)))
	await physics_frames(3)
	post.take(_pose_at(Vector3(0, 0, 0)), post.turn)
	await physics_frames(2)
	assert_almost(guest.global_position.z, 4.0, 0.01)
	post.take(_pose_at(Vector3(1, 0, 4)), post.turn)
	await physics_frames(2)
	assert_almost(guest.global_position.x, 1.0, 0.01)


func test_unnoticed_guest_is_left_alone_but_still_falls() -> void:
	_posted(Vector3(2, 0, 2))
	await physics_frames(1)
	guest.unnoticed = true
	assert_false(Players.living().has(guest))
	assert_eq(Players.party(), 1, "습격의 사람 수에 치지 않는다")
	guest.apply_damage(30.0)
	assert_almost(guest.stats.health, 100.0, 0.5)
	guest.apply_damage(30.0, false, false, "fall")
	assert_lt(guest.stats.health, 90.0)


# ---------------------------------------------------------------- 손님 장부

func test_guest_book_goes_through_the_save_file() -> void:
	_posted()
	await physics_frames(1)
	guest.inventory.add_item("bandage", 3)
	var p := NetPerson.new()
	p.key = KEY
	p.name = "손님"
	p.body = guest
	var book := GuestBook.new()
	book.note(p)
	assert_false(book.pages[KEY]["state"].has("tech"), "연구는 방이 함께 쓴다")
	var again := GuestBook.new()
	again.load_pages(JSON.parse_string(JSON.stringify(book.pages)))
	guest.inventory.slots.fill(null)
	guest.load_state(again.state_of(KEY))
	assert_eq(guest.inventory.count_item("bandage"), 3)
	assert_eq(again.state_of("없음"), {})
	again.load_pages({"x": 3, "y": {"state": 1}, "z": {"state": {}}})
	assert_eq(again.pages.keys(), ["z"])
	for i in GuestBook.MOST + 3:
		p.key = "%032x" % i
		book.note(p)
	assert_eq(book.pages.size(), GuestBook.MOST)


# ---------------------------------------------------------------- 요청

## 남의 방에서는 어떤 요청도 이 컴퓨터의 월드를 바꾸면 안 된다: 모든 요청이 첫 줄에서 묻는다.
func test_every_request_asks_first() -> void:
	var n := 0
	for file in DirAccess.get_files_at("res://game/core/commands"):
		if not file.ends_with(".gd"):
			continue
		var code := FileAccess.get_file_as_string("res://game/core/commands/" + file).split("\n")
		for i in code.size():
			if code[i].begins_with("func request_"):
				n += 1
				var id := code[i].trim_prefix("func ").get_slice("(", 0)
				if NetAsks.GUESSED.has(StringName(id)):  # 제 화면에서 먼저 하고 맞힌 것을 알린다
					assert_true(NetAsks.TABLE.has(StringName(id)), id)
					continue
				var args := code[i].get_slice("(", 1).get_slice(")", 0).split(", ")
				var names := Array(args).map(func(a: String) -> String: return a.get_slice(":", 0).strip_edges())
				assert_eq(code[i + 1].strip_edges(), 'if Net.body.asks(%s, &"%s", [%s]):' % [names[0], id, ", ".join(names.slice(1))], id)
	assert_gt(n, 80)
	for id: StringName in NetAsks.TABLE:
		var group: Node = GameCommands.get(NetAsks.TABLE[id][0])
		assert_true(group.has_method(id), id)
		assert_eq(group.get_method_argument_count(id), NetAsks.TABLE[id].size(), "%s: 사람 + 값의 수" % id)


## 손님이 엉뚱한 값을 보내도 가방의 물건이 늘거나 사라지지 않는다.
func test_odd_values_do_not_harm_the_bag() -> void:
	_posted()
	await physics_frames(1)
	guest.inventory.add_item("bandage", 5)
	guest.inventory.add_item("stone_axe", 1)
	var numbers := [-9999999999, -1, 0, 3, 999, 9999999999]
	for id: StringName in NetAsks.TABLE:
		if id == &"request_use_slot" or NetAsks.TABLE[id][0] != &"items":
			continue
		var shape: Array = NetAsks.TABLE[id].slice(1)
		for a: int in numbers:
			for b: int in numbers:
				var args: Array = []
				for i in shape.size():
					match shape[i]:
						TYPE_INT:
							args.append([a, b, a][i])
						TYPE_STRING:
							args.append(["", "없음", "../x", "bandage", "rifle", "head"][numbers.find(a)])
						_:
							args.append(a > 0)
				GameCommands.items.callv(id, [guest] + args)
	assert_eq([guest.inventory.count_item("bandage"), guest.inventory.count_item("stone_axe"), guest.inventory.count_item("rifle")], [5, 1, 0])
	assert_true(guest.equipped_id != "rifle", "없는 총을 들 수 없다")
	GameCommands.items.request_use_slot(guest, 9999999999)
	GameCommands.items.request_use_slot(guest, -5)


# ---------------------------------------------------------------- 한 컴퓨터에서 방장과 손님

func _open_world() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	(world.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	await physics_frames(10)


func _add_friend() -> void:
	holder = Node.new()
	get_tree().root.add_child(holder)
	get_tree().set_multiplayer(SceneMultiplayer.new(), holder.get_path())
	friend = NetSession.new()
	friend.name = "Net"
	friend.enters_world = false
	holder.add_child(friend)


func _try_join(password: String) -> String:
	var why := [""]
	var note := func(w: String) -> void: why[0] = w
	friend.refused.connect(note)
	friend.join("127.0.0.1:%d" % int(Net.room["port"]), password)
	await _until(func() -> bool: return why[0] != "" or not friend.welcome.is_empty(), 20.0)
	friend.refused.disconnect(note)
	return why[0]


func test_host_and_guest_in_one_process() -> void:
	await _open_world()
	_add_friend()
	assert_eq(Net.open_room({"name": "시험", "max": 2, "password": "ab", "port": PORT}), "")
	assert_eq(await _try_join(""), "locked")
	assert_eq(await _try_join("no"), "password")
	assert_eq(Net.people.size(), 1)
	player.inventory.add_item("wood", 7)
	assert_eq(await _try_join("ab"), "")
	assert_eq(Net.people.size(), 2)
	assert_eq(friend.my_seat, 1)
	assert_eq(friend.welcome["nodes"][ChunkManager.PERSIST_KEY]["seed"] as int, Net.chunks().gen.seed_value)
	assert_false(friend.welcome.has("guests"))
	assert_eq(friend.welcome["nodes"][Player.PERSIST_KEY]["inventory"], JSON.parse_string(JSON.stringify(Net.people[1].body.inventory.to_dict())), "방장의 가방이 아니라 손님의 빈 가방")
	guest = Net.people[1].body
	assert_lt(guest.global_position.distance_to(player.global_position), 4.0)
	assert_true(guest.tech == player.tech)
	friend.arrive()
	assert_true(await _until(func() -> bool: return Net.people[1].here, 3.0))
	var heard: Array = []
	friend.talk.said.connect(func(who: String, text: String, _c: Color) -> void: heard.append([who, text]))
	friend.talk.say("하나")
	assert_true(await _until(func() -> bool: return heard.size() == 1, 3.0))
	assert_eq(heard[0][1], "하나")
	for i in 20:  # 쏟아내면 막힌다
		friend.talk.say("도배 %d" % i)
	await _until(func() -> bool: return heard.size() > 12, 1.0)
	assert_lt(heard.size(), 9)
	guest.inventory.add_item("bandage", 2)
	assert_eq(SaveSystem.build_save_data()["guests"].size(), 1)
	assert_true(Net.is_shared())
	assert_eq(SaveSystem.load_game("없는 저장"), ERR_UNAVAILABLE, "함께 있는 동안은 불러올 수 없다")
	Net.kick(1)
	assert_true(await _until(func() -> bool: return friend.role == NetSession.Role.SOLO, 5.0))
	assert_eq(Net.people.size(), 1)
	assert_eq(await _try_join("ab"), "")
	assert_eq(Net.people[1].body.inventory.count_item("bandage"), 2, "다시 오면 가방이 그대로")
	var bye := [""]
	friend.refused.connect(func(w: String) -> void: bye[0] = w)
	Net.leave()
	assert_eq(Players.all().size(), 1)
	assert_true(await _until(func() -> bool: return friend.role == NetSession.Role.SOLO, 5.0))
	assert_eq(bye[0], "closed")


func test_menu_does_not_stop_a_shared_game() -> void:
	Net.hold(true)
	assert_true(get_tree().paused)
	Net.hold(false)
	Net.role = NetSession.Role.HOST
	Net.people = {0: NetPerson.new(), 1: NetPerson.new()}
	Net.hold(true)
	assert_false(get_tree().paused)
	Net.people = {}
	Net.role = NetSession.Role.SOLO


# ---------------------------------------------------------------- 화면

func test_person_view_picks_the_right_action() -> void:
	var p := PersonPose.new()
	assert_eq(PersonView.action_of(p, 0.0), "work_idle")
	assert_eq(PersonView.action_of(p, 1.5), "work_walk")
	assert_eq(PersonView.action_of(p, 5.0), "work_run")
	p.held = "rifle"
	assert_eq(PersonView.action_of(p, 5.0), "rifle_run")
	p.flags = PersonPose.CROUCH
	assert_eq(PersonView.action_of(p, 0.0), "rifle_crouch")
	for action: String in ["work_idle", "work_walk", "work_run", "work_low", "death", "hit_chop", "hit_bash", "hit_jab", "rifle_idle", "rifle_walk", "rifle_run", "rifle_crouch", "pistol_idle", "pistol_walk", "pistol_run", "pistol_crouch"]:
		assert_true(People.library().has_animation(action), action)


func test_together_panel_reports_and_recovers() -> void:
	var panel := TogetherPanel.new()
	add_child(panel)
	panel.visible = true
	panel.open()
	panel.address_edit.text = "없는 곳"
	panel.join()
	await _until(func() -> bool: return panel.status.text == RoomDoor.reason_text("address"), 1.0)
	assert_eq(panel.status.text, RoomDoor.reason_text("address"))
	assert_true(panel.address_edit.editable)
	panel.show_page(1)
	assert_eq(panel.form.want()["max"], NetSession.MOST_PEOPLE)
	panel.free()
