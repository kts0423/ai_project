## v0.95: 함께 캐고 짓기. 요청 속 물건의 이름표, 엉뚱한 값, 바뀐 것 적어 두기와 따르기, 양쪽 월드의 지문, 손님 월드가 스스로 정하지 않는 것.
## 게임 두 개로 하는 점검은 tools/net_play.py의 dig·build·home.
extends TestCase

const PORT := 28841

var arena: Node3D
var world: Node3D
var player: Player
var guest: Player
var bs: BuildingSystem
var fs: FactorySystem
var pickups: Node
var holder: Node
var friend: NetSession


func after_each() -> void:
	if is_instance_valid(holder):
		holder.free()
	Net.leave()
	Net.part_now()
	Net.role = NetSession.Role.SOLO
	Net.people = {}
	for n: Node in [arena, world]:
		if is_instance_valid(n):
			n.free()
	arena = null
	world = null
	holder = null
	Net.book.load_pages(null)
	Net.last_visit = {}
	Settings.values["guests_tear_down"] = true
	WorldTime.following = false


func _until(cond: Callable, sec: float) -> bool:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < sec * 1000.0:
		if cond.call():
			return true
		await get_tree().process_frame
	return false


func _yard() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	pickups = load("res://game/world/dynamic_pickups.gd").new()
	arena.add_child(pickups)
	player.global_position = Vector3(0, 0.05, 6)
	await physics_frames(5)


func _put(type: String, at: Vector3, yaw := 0.0) -> StructurePiece:
	return bs.place(type, Transform3D(Basis(Vector3.UP, yaw), at), 0.5, "", 0, true)


## 손님의 월드인 것처럼 what을 한다.
func _as_guest(what: Callable) -> void:
	Net.role = NetSession.Role.GUEST
	what.call()
	Net.role = NetSession.Role.SOLO


# ---------------------------------------------------------------- 요청의 이름표

func test_things_travel_by_name() -> void:
	await _yard()
	var wall := _put("foundation", Vector3(0, 0.1, 0))
	var wood: Pickup = pickups.spawn("wood", 3, Vector3(1, 0.1, 5))
	assert_eq(NetAsks.pack(&"request_upgrade", [wall, "wood"]), [wall.piece_id, "wood"])
	assert_eq(NetAsks.unpack(&"request_upgrade", [wall.piece_id, "wood"], player), [wall, "wood"])
	assert_eq(NetAsks.unpack(&"request_pickup", NetAsks.pack(&"request_pickup", [wood]), player), [wood])
	assert_eq(NetAsks.unpack(&"request_paint", [wall.piece_id, null, "brick", false], player), [wall, null, "brick", false])
	assert_eq(NetAsks.pack(&"request_harvest", [player]), null, "청크에 없는 것은 이름이 없다")
	assert_eq(NetAsks.pack(&"request_upgrade", [null, ""]), null)
	for bad: Array in [[], [wall.piece_id], [wall.piece_id, 3], ["x", "wood"], [99999, "wood"], [wall.piece_id, "wood", 1], [null, null], [{}, "wood"]]:
		assert_eq(NetAsks.unpack(&"request_upgrade", bad, player), null, str(bad))
	for bad: Variant in ["", "x", "0,0", "0,0/없음", "a,b/c", "1,2,3/x", "99999999999,0/x", 3, null]:
		assert_eq(NetAsks.unpack(&"request_harvest", [bad], player), null, str(bad))
	var many: Array = []
	many.resize(NetAsks.MOST_NUMBERS + 1)
	many.fill(1)
	assert_eq(NetAsks.unpack(&"request_control_targets", [wall.piece_id, many, true], player), null)
	assert_eq(NetAsks.unpack(&"request_control_targets", [wall.piece_id, [1, "2"], true], player), null)


func test_aim_is_looked_again_by_the_host() -> void:
	await _yard()
	var base := _put("foundation", Vector3(0, 0.1, 3))
	await physics_frames(2)
	player.rotation.y = 0.0
	player.head.rotation.x = -0.6
	await physics_frames(1)
	var aim := player.build.aim_hit()
	var words: Variant = NetAsks.pack(&"request_place", ["wall", aim, 0])
	var again: Array = NetAsks.unpack(&"request_place", words, player)
	assert_eq(again[1].get("collider"), base)
	assert_eq([again[1]["stand"], again[1]["yaw"]], [player.global_position, player.rotation.y])
	var eye := player.get_eye_position()
	for bad: Variant in [[], [eye, Vector3.ZERO, eye, 0.0], [eye + Vector3(9, 0, 0), Vector3.DOWN, player.global_position, 0.0], [eye, Vector3.DOWN, player.global_position + Vector3(0, 0, 9), 0.0],
			[eye, Vector3.DOWN, Vector3(NAN, 0, 0), 0.0], [eye, Vector3.DOWN, player.global_position, INF], [eye, Vector3.DOWN, player.global_position, 1], {"from": eye}, "x"]:
		assert_eq(NetAsks.unpack(&"request_place", ["wall", bad, 0], player), null, str(bad))


## 이름은 맞고 값이 엉뚱한 요청을 모두 해 봐도 멀쩡하고, 가방의 물건이 늘지 않는다.
func test_odd_values_do_no_harm() -> void:
	await _yard()
	guest = Players.add_body(arena, "Guest", Vector3(1, 0, 5))
	guest.post = GuestBody.new(guest)
	await physics_frames(2)
	var box := _put("storage", Vector3(2, 0.1, 4))
	var press := _put("furnace", Vector3(-2, 0.1, 4))
	pickups.spawn("wood", 2, Vector3(1, 0.1, 4))
	guest.inventory.add_item("wood", 50)
	var before := guest.inventory.count_item("wood")
	for id: StringName in NetAsks.TABLE:
		if id in [&"request_drop", &"request_demolish", &"request_pickup"]:
			continue
		for n: int in [-9999999999, -1, 0, 7, 9999999999]:
			var words: Array = []
			for kind: Variant in NetAsks.TABLE[id].slice(1):
				match kind:
					TYPE_INT:
						words.append(n)
					TYPE_BOOL:
						words.append(n > 0)
					TYPE_STRING, NetAsks.WORD:
						words.append(["", "없음", "wood", "../x", "storage"][absi(n) % 5])
					NetAsks.PIECE:
						words.append(box.piece_id if n < 0 else press.piece_id)
					NetAsks.NUMBERS:
						words.append([n, n, -n])
					NetAsks.PICKUP:
						words.append(str(n))
					NetAsks.AIM:
						words.append([guest.get_eye_position(), Vector3.DOWN, guest.global_position, 0.0])
					_:
						words.append(guest.global_position)
			var args: Variant = NetAsks.unpack(id, words, guest)
			if args != null:
				GameCommands.get(NetAsks.TABLE[id][0]).callv(id, [guest] + args)
	var held := guest.inventory.count_item("wood")
	for m: FactorySim.Machine in fs.sim.machines.values():
		held += int(m.inputs.get("wood", 0)) + int(m.outputs.get("wood", 0))
	assert_true(held <= before, "%d <= %d" % [held, before])
	assert_true(held > 0)


# ---------------------------------------------------------------- 따르기

func test_guest_buildings_follow_and_match() -> void:
	await _yard()
	var base := _put("foundation", Vector3(0, 0.1, 0))
	var wall := _put("wall", Vector3(0, 0.1, -1.5))
	var frame := _put("doorway", Vector3(0, 0.1, 1.5))
	var door := bs.place("door", Transform3D(Basis.IDENTITY, Vector3(0, 0.1, 1.5)), 0.0, "", 0, true)
	var old := {}
	for p: StructurePiece in bs.pieces.values():
		old[p.piece_id] = p.save_state()
	var old_lines := Net.world.lines_of(NetWorld.PIECES)
	wall.set_tier("wood")
	wall.set_decor("", "white")
	wall.apply_damage(20.0)
	door.set_open(true)
	bs.destroy(frame)
	await physics_frames(2)
	var now := {}
	for id: int in old:
		now[id] = bs.get_piece(id).save_state() if bs.get_piece(id) != null else NetWorld.GONE
	var now_lines := Net.world.lines_of(NetWorld.PIECES)
	assert_true(now_lines != old_lines)
	_as_guest(func() -> void: bs.follow(old))
	await physics_frames(2)
	assert_eq(Net.world.lines_of(NetWorld.PIECES), old_lines, "없던 것은 세우고 바뀐 것은 되돌린다")
	assert_eq(bs.get_piece(wall.piece_id), wall, "있던 것은 새로 만들지 않는다")
	_as_guest(func() -> void: bs.follow(now))
	await physics_frames(2)
	assert_eq(Net.world.lines_of(NetWorld.PIECES), now_lines)
	_as_guest(func() -> void: bs.follow({base.piece_id: {"id": base.piece_id}, 77: "x", 78: null, 79: {"id": 80, "type": "wall"}, 81: {"id": 81, "type": "없음", "pos": [0, 0, 0]}}))
	assert_eq(Net.world.lines_of(NetWorld.PIECES), now_lines, "모양이 다른 상태는 버린다")


func test_guest_decides_nothing_in_the_world() -> void:
	await _yard()
	var base := _put("foundation", Vector3(0, 0.1, 0))
	var wall := _put("wall", Vector3(0, 0.1, -1.5))
	var wood: Pickup = pickups.spawn("wood", 3, Vector3(3, 0.1, 5))
	Net.role = NetSession.Role.GUEST
	wall.apply_damage(1e6)
	assert_eq(bs.pieces.size(), 2, "부서짐은 방장이 정한다")
	pickups._physics_process(1e6)
	assert_true(is_instance_valid(wood) and wood.quantity == 3, "오래된 물건도 손님은 치우지 않는다")
	Net.role = NetSession.Role.SOLO
	bs.destroy(base)
	assert_true(bs.pieces.size() < 2)


func test_guest_machines_links_and_pickups_follow() -> void:
	await _yard()
	var a := _put("storage", Vector3(-3, 0.1, 0))
	var b := _put("storage", Vector3(3, 0.1, 0))
	fs.sim.get_machine(a.piece_id).inputs = {"wood": 5}
	var link := fs.sim.links.size()
	GameCommands.machines.request_link(player, a, b)
	var states := {}
	for id: int in fs.sim.machines:
		states[id] = FactorySave.machine_state(fs.sim, fs.sim.get_machine(id))
	var links := {}
	for id: int in fs.sim.links:
		links[id] = FactorySave.link_state(fs.sim.links[id])
	var lines := [Net.world.lines_of(NetWorld.MACHINES), Net.world.lines_of(NetWorld.LINKS)]
	fs.sim.get_machine(a.piece_id).inputs = {"stone": 1}
	for id: int in links:
		fs.remove_link(id)
	_as_guest(func() -> void:
		fs.follow_links(links)
		fs.follow_machines(states))
	assert_eq([Net.world.lines_of(NetWorld.MACHINES), Net.world.lines_of(NetWorld.LINKS)], lines)
	_as_guest(func() -> void: fs.follow_links({999: null, 998: "x", 997: {"id": 997, "from": 1}}))
	assert_eq(Net.world.lines_of(NetWorld.LINKS), lines[1])
	assert_true(link == 0)
	var p: Pickup = pickups.spawn("wood", 3, Vector3(3, 0.1, 5))
	var state: Variant = pickups.state_of(p)
	var ground := Net.world.lines_of(NetWorld.PICKUPS)
	p.set_remaining(1)
	_as_guest(func() -> void: pickups.follow({p.pickup_id: state}))
	assert_eq(Net.world.lines_of(NetWorld.PICKUPS), ground)
	_as_guest(func() -> void: pickups.follow({p.pickup_id: null, "dyn_없음": null, "x": {"item": "없음"}}))
	await physics_frames(2)
	assert_eq(Net.world.lines_of(NetWorld.PICKUPS), [])


# ---------------------------------------------------------------- 진짜 연결로

func _open_world() -> void:
	world = load("res://game/world/open_world.tscn").instantiate()
	(world.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	bs = world.get_node("BuildingSystem")
	await physics_frames(10)
	holder = Node.new()
	get_tree().root.add_child(holder)
	get_tree().set_multiplayer(SceneMultiplayer.new(), holder.get_path())
	friend = NetSession.new()
	friend.name = "Net"
	friend.enters_world = false
	holder.add_child(friend)
	friend.motion.set_physics_process(false)  # 친구에게는 제 몸이 없다: 방장의 자리를 제 자리로 알리지 않게
	assert_eq(Net.open_room({"name": "시험", "max": 3, "password": "", "port": PORT}), "")
	friend.join("127.0.0.1:%d" % int(Net.room["port"]), "")
	assert_true(await _until(func() -> bool: return not friend.welcome.is_empty(), 20.0))
	guest = Net.people[1].body


func _friend_asks(what: String, words: Array, yaw := 0.0, pitch := 0.0) -> void:
	friend.body._ask.rpc_id(1, what, words, yaw, pitch)
	await _until(func() -> bool: return false, 0.15)


func test_changes_wait_until_the_guest_is_here() -> void:
	await _open_world()
	var p: NetPerson = Net.people[1]
	assert_eq(p.owed, {}, "들어올 때 받은 상태에 다 있다")
	var piece := bs.place("foundation", Transform3D(Basis.IDENTITY, player.global_position + Vector3(6, 0.2, 0)), 0.5, "", 0, true)
	piece.set_tier("wood")
	assert_eq(p.owed[NetWorld.PIECES], {piece.piece_id: NetWorld.GONE}, "두 번 바뀌어도 한 번")
	await _until(func() -> bool: return false, 0.3)
	assert_true(p.owed.has(NetWorld.PIECES), "섬을 만드는 동안에는 밀려 있다")
	friend.arrive()
	assert_true(await _until(func() -> bool: return p.owed.is_empty(), 5.0))
	# 손님의 요청: 방장이 확인하고, 방장의 규칙대로
	guest.inventory.add_item("wood", 60)
	guest.global_position = piece.global_position + Vector3(0, 0.1, 0)
	await physics_frames(3)
	var eye := guest.get_eye_position()
	var edge := piece.global_position + Vector3(0, 0, -1.45)
	var words := ["wall", [eye, (edge - eye).normalized(), guest.global_position, 0.0], 0]
	assert_true(player.tech.is_unlocked("pieces", "wall"))
	await _friend_asks("request_place", words)
	assert_eq(bs.pieces.size(), 2)
	assert_eq(guest.inventory.count_item("wood"), 55)
	var wall: StructurePiece = bs.pieces.values().back()
	assert_true(player.objectives._is_built("wall"), "목표는 방의 것")
	Settings.values["guests_tear_down"] = false
	await _friend_asks("request_demolish", [wall.piece_id])
	assert_eq(bs.pieces.size(), 2, "방장이 철거를 막음")
	Settings.values["guests_tear_down"] = true
	await _friend_asks("request_demolish", [wall.piece_id])
	assert_eq(bs.pieces.size(), 1)
	# 표에 없는 일, 모양이 다른 값, 멀리 있는 것
	guest.global_position += Vector3(30, 0.5, 0)
	for bad: Array in [["request_demolish", [piece.piece_id]], ["queue_free", []], ["request_melee", []], ["request_place", ["wall"]], ["request_demolish", ["1"]], ["request_upgrade", [piece.piece_id, "steel"]]]:
		friend.body._ask.rpc_id(1, bad[0], bad[1], 0.0, 0.0)
	friend.body._ask.rpc_id(1, "request_sort_bag", [], NAN, 0.0)
	await _until(func() -> bool: return false, 0.3)
	assert_eq([bs.pieces.size(), piece.tier], [1, "wood"])
	assert_true(is_finite(guest.rotation.y))


func test_guest_digs_at_the_pace_of_the_tool() -> void:
	await _open_world()
	friend.arrive()
	await _until(func() -> bool: return Net.people[1].here, 5.0)
	var tree: ResourceNode = null
	for n in get_tree().get_nodes_in_group("resource_nodes"):
		var r := n as ResourceNode
		if r.kind == "tree" and r.can_interact() and (tree == null or r.global_position.distance_to(player.global_position) < tree.global_position.distance_to(player.global_position)):
			tree = r
	guest.global_position = tree.global_position + Vector3(1.4, 0.2, 0)
	guest.velocity = Vector3.ZERO
	await physics_frames(3)
	var key: String = NetAsks.key_of(tree)
	assert_eq(Net.chunks().find_thing(key), tree)
	assert_eq(Net.chunks().thing_state(key), null, "처음 그대로")
	var full := tree.remaining
	for i in 20:
		friend.body._ask.rpc_id(1, "request_harvest", [key], PI * 0.5, 0.0)
	await _until(func() -> bool: return false, 0.4)
	var got := guest.inventory.count_item("wood")
	assert_gt(got, 0)
	assert_lt(got, 9, "한꺼번에 스무 번 부탁해도 한두 번")
	assert_eq(tree.remaining, full - got)
	var state: Dictionary = Net.chunks().thing_state(key)
	assert_eq(int(state["remaining"]), tree.remaining)
	var line := Net.world.lines_of(NetWorld.THINGS)
	tree.load_state({})
	assert_true(Net.world.lines_of(NetWorld.THINGS) != line)
	_as_guest_world(func() -> void: Net.chunks().follow({key: state, "없는것": {}, "9,9/x": 3, 5: {}}))
	assert_eq(Net.world.lines_of(NetWorld.THINGS), line)
	# 낚시: 물이 아닌 곳에서 낚았다고 하면 받지 않는다
	guest.inventory.add_item("fishing_rod", 1)
	GameCommands.items.request_equip(guest, "fishing_rod")
	friend.body._land.rpc_id(1, "trout", 1, "", guest.global_position)
	friend.body._land.rpc_id(1, "rifle", 1, "", Vector3(NAN, 0, 0))
	await _until(func() -> bool: return false, 0.2)
	assert_eq([guest.inventory.count_item("trout"), guest.inventory.count_item("rifle")], [0, 0])


## 방을 열어 둔 채로 손님의 월드인 것처럼.
func _as_guest_world(what: Callable) -> void:
	Net.role = NetSession.Role.GUEST
	what.call()
	Net.role = NetSession.Role.HOST


func test_goals_count_everyone() -> void:
	await _open_world()
	friend.arrive()
	await _until(func() -> bool: return Net.people[1].here, 5.0)
	player.objectives.from_dict({"active": true, "step": 0, "id": "wood"})
	player.inventory.add_item("wood", 2)
	guest.inventory.add_item("wood", 2)
	assert_eq(player.objectives.gathered(), 4)
	assert_eq(player.objectives.current()["id"], "wood")
	guest.inventory.add_item("wood", 1)
	assert_true(await _until(func() -> bool: return player.objectives.current()["id"] == "stone", 3.0))
	player.objectives.from_dict({"active": true, "step": 0, "id": "axe"})
	guest.inventory.add_item("stone", 5)
	guest.inventory.add_item("wood", 5)
	await _friend_asks("request_craft", ["stone_axe", 1])
	assert_eq(guest.inventory.count_item("stone_axe"), 1)
	assert_eq(player.objectives.current()["id"], "equip")
	await _friend_asks("request_equip", ["stone_axe"])
	assert_true(await _until(func() -> bool: return player.objectives.current()["id"] == "plan", 3.0))
