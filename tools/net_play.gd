## 함께 하기 점검용 게임: 밖의 스크립트(net_play.py)가 파일로 시키는 일을 하나씩 하고 결과를 적는다.
## 실행: godot res://tools/net_play.tscn -- --dir=주고받을_폴더
extends Node

var dir := ""
var _busy := false
var _heard: Array[String] = []
var _said: Array = []
var _marks: Array = []
var _refused := ""
var _awake := true
var _playing := false  # 봇이 실제 입력으로 하는 중
var _ended := ""  # 시작 메뉴가 보여 주고 지우므로 따로 적어 둔다


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--dir="):
			dir = a.trim_prefix("--dir=")
		elif a == "--no-draw":  # 창은 입력을 받는 데만 쓴다
			RenderingServer.render_loop_enabled = false
			get_viewport().disable_3d = true
			Engine.max_fps = 60
	EventBus.notification.connect(func(t: String) -> void: _heard.append(t))
	Net.refused.connect(func(why: String) -> void: _refused = why)
	Net.talk.said.connect(func(who: String, text: String, _c: Color) -> void: _said.append([who, text]))
	Net.talk.marked.connect(func(at: Vector3, who: String, _c: Color) -> void: _marks.append([who, _v(at)]))
	reparent.call_deferred(get_tree().root)  # 장면이 바뀌어도 남는다
	await get_tree().process_frame
	await get_tree().process_frame
	var here := Node.new()  # 바꿔 치울 장면이 있어야 한다
	get_tree().root.add_child(here)
	get_tree().current_scene = here
	_answer(0, "ready")


func _process(_delta: float) -> void:
	if not Net.ended.is_empty():
		_ended = Net.ended
	if Players.me() != null and not _playing:  # 저절로 돌아온 뒤에도 시키는 대로만 움직인다
		Players.me().use_device_input = false
	var path := dir + "/ask.json"
	if _busy or not FileAccess.file_exists(path):
		return
	var ask: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	DirAccess.remove_absolute(path)
	_busy = true
	var result: Variant = await callv("do_" + str(ask["do"]), ask["args"])
	_busy = false
	_answer(int(ask["id"]), result)


func _answer(id: int, result: Variant) -> void:
	var f := FileAccess.open(dir + "/answer.tmp", FileAccess.WRITE)
	f.store_string(JSON.stringify({"id": id, "result": result}))
	f.close()
	DirAccess.rename_absolute(dir + "/answer.tmp", dir + "/answer.json")


static func _v(v: Vector3) -> Array:
	return [snappedf(v.x, 0.01), snappedf(v.y, 0.01), snappedf(v.z, 0.01)]


func _wait(sec: float) -> void:
	await get_tree().create_timer(sec, true, false, true).timeout


func _in_world(limit := 120.0) -> bool:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < limit * 1000.0:
		await get_tree().process_frame
		if Players.me() != null and not LoadingScreen.is_up(get_tree()):
			Players.me().use_device_input = false
			return true
	return false


func do_name(person: String, look: String) -> bool:
	if DisplayServer.get_name() != "headless":
		Settings.apply_quality("low")  # 그림 카드 없이 찍을 때도 두 게임이 흐르게
	Settings.values["person_name"] = person
	Settings.values["person_look"] = look
	return true


## 새 섬(slot이 비면) 또는 저장을 열고, room이 있으면 방까지 연다.
func do_start(slot: String, island_seed: int, room: Dictionary) -> bool:
	SaveSystem.pending_load_slot = slot
	SaveSystem.pending_new_game = slot.is_empty()
	SaveSystem.pending_seed = island_seed
	Net.pending_room = room
	LoadingScreen.enter_world(get_tree())
	await _wait(0.3)
	var ok := await _in_world()
	for n in ["RaidDirector", "ZombieSpawner", "Animals"]:
		get_tree().current_scene.get_node(n).process_mode = Node.PROCESS_MODE_DISABLED
	return ok


## 들어가기. 결과: {in, why, sec}
func do_join(address: String, password: String) -> Dictionary:
	_refused = ""
	_ended = ""
	var t0 := Time.get_ticks_msec()
	Net.join(address, password)
	while _refused.is_empty() and not Net.in_world and Time.get_ticks_msec() - t0 < 150000 and _ended.is_empty():
		await get_tree().process_frame
	if Players.me() != null:
		Players.me().use_device_input = false
	return {"in": Net.in_world, "why": _refused + _ended, "sec": snappedf((Time.get_ticks_msec() - t0) / 1000.0, 0.1)}


func do_state() -> Dictionary:
	var me := Players.me()
	var out := {"role": Net.role, "seat": Net.my_seat, "ended": _ended, "scene": get_tree().current_scene.scene_file_path.get_file() if get_tree().current_scene != null else "",
		"room": Net.room, "heard": _heard.duplicate(), "said": _said.duplicate(), "marks": _marks.duplicate(), "bodies": Players.all().size(),
		"clock": [WorldTime.day, snappedf(WorldTime.hour, 0.001), WorldTime.weather], "people": [], "book": Net.book.pages.size(), "in_world": Net.in_world, "returning": Net.back.active, "status": Net.back.text() if Net.back.active else "",
		"kept": Net.seats.waiting(0.0).map(func(w: Dictionary) -> String: return w["name"]), "paused": get_tree().paused}
	_heard.clear()
	for p: NetPerson in Net.people.values():
		out["people"].append({"seat": p.seat, "name": p.name, "look": p.look, "here": p.here, "lag": p.lag, "shown": _v(p.shown.at) if p.shown != null else null,
			"held": p.shown.held if p.shown != null else "", "action": p.view.current_action() if is_instance_valid(p.view) else "", "acts": p.view.swings if is_instance_valid(p.view) else 0,
			"steps": p.view.steps if is_instance_valid(p.view) else 0, "refused": p.body.post.refused if p.body != null else 0, "body": _v(p.body.global_position) if p.body != null else null,
			"bag": _bag(p.body) if p.body != null else {}, "health": p.body.stats.health if p.body != null else 0.0})
	if me != null:
		var bs := get_tree().current_scene.get_node("BuildingSystem") as BuildingSystem
		out["me"] = {"at": _v(me.global_position), "yaw": me.rotation.y, "bag": _bag(me), "held": me.equipped_id, "health": snappedf(me.stats.health, 0.1), "dead": me.stats.dead, "mirror": me.mirror,
			"food": snappedf(me.stats.hunger, 0.1), "techs": me.tech.to_dict(), "pieces": bs.pieces.size(), "stamina": snappedf(me.stats.stamina, 0.1)}
	return out


static func _bag(p: Player) -> Dictionary:
	var out := {}
	for i in p.inventory.slot_count:
		var s: Variant = p.inventory.get_slot(i)
		if s != null:
			out[s["id"]] = int(out.get(s["id"], 0)) + int(s["count"])
	return out


## 정해진 쪽으로 sec초 동안 걷거나 뛴다. 지나온 자리들을 돌려준다.
func do_walk(yaw: float, sec: float, run: bool) -> Array:
	var me := Players.me()
	me.rotation.y = yaw
	me.move_input = Vector2(0, -1)
	me.sprint_input = run
	await _wait(sec)
	me.move_input = Vector2.ZERO
	me.sprint_input = false
	return _v(me.global_position)


## sec초 동안 seat번 사람이 화면에서 움직인 것을 잰다: {steps: 프레임마다 옮긴 거리의 가장 큰 값, back: 되돌아간 거리}
func do_watch(seat: int, sec: float) -> Dictionary:
	var t0 := Time.get_ticks_msec()
	var was := Vector3.INF
	var far := 0.0
	var most := 0.0
	var fastest := 0.0
	var last := Time.get_ticks_usec()
	var still := 0
	var gate := INF  # ENet이 움직임 소식을 흘려보내는 정도(32 = 모두, 0 = 모두 버림)
	while Time.get_ticks_msec() - t0 < sec * 1000.0:
		await get_tree().process_frame
		var way := Net._link._packet_peer(1 if Net.is_guest() else (Net.people[seat] as NetPerson).peer)
		if way != null:
			gate = minf(gate, way.get_statistic(ENetPacketPeer.PEER_PACKET_THROTTLE))
		var p: NetPerson = Net.people.get(seat)
		if p == null or not is_instance_valid(p.view):
			continue
		var now := p.view.global_position
		var dt := (Time.get_ticks_usec() - last) / 1e6
		last = Time.get_ticks_usec()
		if was != Vector3.INF:
			var d := now.distance_to(was)
			far += d
			most = maxf(most, d)
			fastest = maxf(fastest, d / maxf(dt, 0.008))
			still += int(d < 0.0005)
		was = now
	return {"far": snappedf(far, 0.01), "most": snappedf(most, 0.001), "fastest": snappedf(fastest, 0.1), "still": still, "gate": gate, "at": _v(was) if was != Vector3.INF else null}


func do_give(seat: int, item: String, n: int) -> int:
	var p := Players.me() if seat == Net.my_seat else (Net.people[seat] as NetPerson).body
	var left := p.inventory.add_item(item, n)
	return n - left


## 요청 하나: GameCommands의 묶음과 이름.
func do_ask(group: String, what: String, args: Array) -> String:
	return str((GameCommands.get(group) as Node).callv(what, [Players.me()] + args))


func do_use(item: String) -> String:
	var inv := Players.me().inventory
	for i in inv.slot_count:
		if inv.get_slot(i) != null and inv.get_slot(i)["id"] == item:
			return GameCommands.items.request_use_slot(Players.me(), i)
	return "없음"


func do_hurt(seat: int, amount: float) -> float:
	var p := Players.me() if seat == Net.my_seat else (Net.people[seat] as NetPerson).body
	p.apply_damage(amount, false, false, "fall")
	return p.stats.health


func do_move_body(seat: int, by: Array) -> Array:
	var p := (Net.people[seat] as NetPerson).body
	p.global_position += Vector3(by[0], by[1], by[2])
	return _v(p.global_position)


## 손님이 속여서 순간이동한 척.
func do_cheat(by: Array) -> Array:
	Players.me().global_position += Vector3(by[0], by[1], by[2])
	return _v(Players.me().global_position)


func do_wake() -> bool:
	Players.me().waking.respawn_after_death()
	return true


func do_say(text: String) -> bool:
	Net.talk.say(text)
	return true


func do_mark(at: Array) -> bool:
	return Net.talk.mark(Vector3(at[0], at[1], at[2]))


func do_hour(h: float, weather: String) -> bool:
	WorldTime.set_hour(h)
	return WorldTime.force_weather(weather)


func do_place(piece: String) -> int:
	var bs := get_tree().current_scene.get_node("BuildingSystem") as BuildingSystem
	var me := Players.me()
	bs.place(piece, Transform3D(Basis.IDENTITY, me.global_position + Vector3(6, 0.2, 0)), 0.0)
	return bs.pieces.size()


func do_open(room: Dictionary) -> String:
	return Net.open_room(room)


## 공유기 자동 열기의 결과.
func do_router() -> Array:
	return [Net.router.get("state", ""), Net.router.get("address", ""), RoomPanel.router_text(Net.router, int(Net.room["port"]))]


func do_kick(seat: int) -> bool:
	Net.kick(seat)
	return true


## 방장: 맡아 둔 자리를 모두 내준다.
func do_let_go() -> bool:
	for w: Dictionary in Net.seats.waiting(0.0):
		Net.let_seat_go(w["key"])
	return true


func do_leave() -> bool:
	Net.leave()
	return true


func do_menu() -> bool:
	Net.leave()
	get_tree().change_scene_to_file(PauseMenu.MAIN_MENU)
	await _wait(1.0)
	return true


func do_save(slot: String) -> int:
	return SaveSystem.save_game(slot)


func do_find(sec: float) -> Array:
	Net.beacon.look()
	await _wait(sec)
	Net.beacon.stop_looking()
	return Net.beacon.rooms


## 보이는 단추 가운데 글이 text로 시작하는 것을 누른다.
func do_click(text: String) -> bool:
	for b: Button in get_tree().root.find_children("*", "Button", true, false):
		if b.is_visible_in_tree() and b.text.begins_with(text) and not b.disabled:
			b.pressed.emit()
			await _wait(0.4)
			return true
	return false


func do_type(text: String) -> bool:
	var at := get_viewport().gui_get_focus_owner() as LineEdit
	if at == null:
		return false
	at.text = text
	at.text_changed.emit(text)
	at.text_submitted.emit(text)
	return true


## 키 하나를 눌렀다 뗀다.
func do_key(code: int) -> bool:
	for down: bool in [true, false]:
		var e := InputEventKey.new()
		e.physical_keycode = code
		e.keycode = code
		e.pressed = down
		Input.parse_input_event(e)
		await _wait(0.1)
	return true


func do_look_at(at: Array) -> bool:
	var me := Players.me()
	var to := Vector3(at[0], at[1], at[2]) - me.get_eye_position()
	me.rotation.y = atan2(-to.x, -to.z)
	me.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())
	return true


func do_scene(path: String) -> bool:
	get_tree().change_scene_to_file(path)
	await _wait(2.0)
	return true


func do_shot(path: String) -> bool:
	await RenderingServer.frame_post_draw
	return get_viewport().get_texture().get_image().save_png(path) == OK


func do_version(v: String) -> bool:
	ProjectSettings.set_setting("application/config/version", v)
	return true


# ---------------------------------------------------------------- 캐고 짓기

func _bs() -> BuildingSystem:
	return get_tree().current_scene.get_node("BuildingSystem") as BuildingSystem


func _fs() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


## 이 게임의 월드 지문과, 다시 받은 횟수, 아직 못 보낸 것의 수.
func do_prints() -> Dictionary:
	var out := {"healed": Net.world.healed, "owed": 0, "prints": {}, "sizes": {}, "goal": Players.me().objectives.current().get("id", "")}
	for kind: String in NetWorld.ORDER:
		out["prints"][kind] = str(Net.world.print_of(kind))
		out["sizes"][kind] = Net.world.lines_of(kind).size()
	for p in Net.guests():
		for kind: String in p.owed:
			out["owed"] += (p.owed[kind] as Dictionary).size()
	return out


func do_lines(kind: String) -> Array:
	return Net.world.lines_of(kind)


## 방장: seat번 몸을 이 자리로 옮긴다(걸어가는 시간을 아낀다. 손님은 방장이 옮긴 자리를 따른다).
func do_put(seat: int, at: Array) -> bool:
	var p := Players.me() if seat == Net.my_seat else (Net.people[seat] as NetPerson).body
	p.global_position = Vector3(at[0], at[1], at[2])
	p.velocity = Vector3.ZERO
	return true


func _near(group: String, kind: String) -> Node3D:
	var best: Node3D = null
	for n: Node3D in get_tree().get_nodes_in_group(group):
		if (kind.is_empty() or n.get("kind") == kind) and n.call("can_interact") and NetAsks.key_of(n) != null and absf(n.global_position.y - Players.me().global_position.y) < 5.0:
			if best == null or n.global_position.distance_to(Players.me().global_position) < best.global_position.distance_to(Players.me().global_position):
				best = n
	return best


## 가장 가까운 자원(resource_nodes)이나 상자(loot_containers): {key, at, kind, left}
func do_near(group: String, kind: String) -> Variant:
	var n := _near(group, kind)
	return do_thing(NetAsks.key_of(n)) if n != null else null


func do_thing(key: String) -> Variant:
	var n := Net.chunks().find_thing(key)
	if n == null:
		return null
	return {"key": key, "at": _v(n.global_position), "kind": n.get("kind"), "left": n.get("remaining") if n is ResourceNode else n.get("items"), "can": n.call("can_interact"),
		"weak": _v(n.to_global(n.weak_pos)) if n is ResourceNode and n.weak_active else null}


## 쓰러지면 가방을 남기는 규칙(새 게임에서 고르는 것)을 켠다.
func do_drop_on_death() -> bool:
	DeathBags.find(get_tree()).drop_on_death = true
	return true


func do_bags() -> Array:
	return DeathBags.find(get_tree()).bags().map(func(b: DropBag) -> Dictionary: return {"at": _v(b.global_position), "n": b.items.size()})


func do_slot(i: int) -> String:
	var s: Variant = Players.me().inventory.get_slot(i) if i < Players.me().inventory.slot_count else null
	return s["id"] if s != null else ""


func do_know(techs: Array) -> bool:
	for t: String in techs:
		if TechDB.has_tech(t):
			Players.me().tech.unlock(t)
	return true


func do_setting(what: String, v: Variant) -> bool:
	Settings.set_value(what, v)
	return true


func do_break_piece(id: int) -> bool:
	_bs().get_piece(id).apply_damage(1e6)
	return true


func do_pieces() -> Array:
	return _bs().pieces.values().map(func(p: StructurePiece) -> Dictionary:
		return {"id": p.piece_id, "type": p.type, "tier": p.tier, "hp": p.hp, "open": p.is_open, "color": p.color, "at": _v(p.global_position)})


func do_pickups() -> Array:
	return get_tree().get_first_node_in_group("dynamic_pickups_root").get_children().filter(func(p: Pickup) -> bool: return p.quantity > 0).map(func(p: Pickup) -> Dictionary:
		return {"id": p.pickup_id, "item": p.item_id, "n": p.quantity, "at": _v(p.global_position)})


func do_machine(id: int) -> Dictionary:
	var m := _fs().sim.get_machine(id)
	return {"in": m.inputs, "out": m.outputs, "keeps": m.keeps, "on": m.enabled, "recipe": m.recipe, "power": m.powered if "powered" in m else null} if m != null else {}


func do_links() -> Array:
	return _fs().sim.links.keys()


## 값 속의 이름표를 이 월드의 물건으로 바꿔 요청한다: {"piece": 번호}, {"thing": 이름}, {"pickup": 번호}, {"aim": 바라볼 자리},
## {"foe": 번호}, {"bag": 몇째}, {"car": 번호}, {"shop": 이름이나 자리}, {"site": 자리}, {"train": 종류, "way": 쪽}
func do_act(group: String, what: String, args: Array) -> String:
	var out: Array = []
	for a: Variant in args:
		if a is float and a == floorf(a):
			a = int(a)
		elif a is Dictionary and a.has("piece"):
			a = _bs().get_piece(int(a["piece"]))
		elif a is Dictionary and a.has("thing"):
			a = NetAsks._find(NetAsks.THING, a["thing"], Players.me())
		elif a is Dictionary and a.has("pickup"):
			a = get_tree().get_first_node_in_group("dynamic_pickups_root").find(a["pickup"])
		elif a is Dictionary and a.has("foe"):
			a = _foe_of(int(a["foe"]))
		elif a is Dictionary and a.has("bag"):
			a = DeathBags.find(get_tree()).bags()[int(a["bag"])]
		elif a is Dictionary and a.has("car"):
			a = Net.rides.car(int(a["car"]))
		elif a is Dictionary and a.has("shop"):
			a = _shop(a["shop"])
		elif a is Dictionary and a.has("site"):
			a = _site(a["site"])
		elif a is Dictionary and a.has("train"):
			a = NetAsks._find(NetAsks.TRAIN, [a["train"], float(a["way"])], Players.me())
		elif a is Dictionary and a.has("aim"):
			do_look_at(a["aim"])
			a = Players.me().build.aim_hit()
		out.append(a)
	return str((GameCommands.get(group) as Node).callv(what, [Players.me()] + out))


## 방장: sec초 동안 둘레의 것을 쉬지 않고 바꾼다(그동안 손님이 들어오거나 지켜본다). 바꾼 횟수.
func do_busy(sec: float, around: Array) -> int:
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	var at := Vector3(around[0], around[1], around[2])
	var made := {}
	var n := 0
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < sec * 1000.0:
		await _wait(0.04)
		n += 1
		var mine := _bs().pieces.values().filter(func(q: StructurePiece) -> bool: return made.has(q.piece_id))
		match rng.randi() % 7:
			0, 1:
				var spot := at + Vector3(rng.randi_range(-6, 6) * 3, 4.0 + rng.randi_range(0, 2) * 3, rng.randi_range(-6, 6) * 3)
				var type: String = ["foundation", "wall", "doorway", "door", "storage"][rng.randi() % 5]
				if not mine.any(func(q: StructurePiece) -> bool: return q.global_position.distance_to(spot) < 1.0):
					made[_bs().place(type, Transform3D(Basis.IDENTITY, spot), 0.5, "", 0, true).piece_id] = true
			2:
				if mine.size() > 20:
					_bs().destroy(mine[rng.randi() % mine.size()])
			3:
				if not mine.is_empty():
					var q: StructurePiece = mine[rng.randi() % mine.size()]
					q.set_open(not q.is_open)
					q.apply_damage(5.0)
			4:
				if not mine.is_empty():
					var m := _fs().sim.get_machine(mine[rng.randi() % mine.size()].piece_id)
					if m != null:
						m.inputs["wood"] = rng.randi_range(1, 90)
			5:
				get_tree().get_first_node_in_group("dynamic_pickups_root").toss("wood", rng.randi_range(1, 9), at + Vector3(rng.randf_range(-5, 5), 2, rng.randf_range(-5, 5)), Vector3.ZERO)
			6:
				var tree := _near("resource_nodes", "") as ResourceNode
				if tree != null:
					tree.take_yield(3, Vector3.RIGHT)
	return n


## 손님: 월드 하나를 몰래 어긋나게 한다. 지문이 알아채야 한다.
func do_spoil(kind: String) -> bool:
	match kind:
		NetWorld.PIECES:
			(_bs().pieces.values()[0] as StructurePiece).hp -= 9.0
		NetWorld.THINGS:
			(_near("resource_nodes", "tree") as ResourceNode).set_remaining(1)
		NetWorld.PICKUPS:
			get_tree().get_first_node_in_group("dynamic_pickups_root").spawn("stone", 2, Players.me().global_position)
		_:
			return false
	return true


## 방장: 이 갈래의 지문을 바로 보낸다.
func do_compare(kind: String) -> bool:
	Net.world._check_next = NetWorld.ORDER.find(kind)
	Net.world._check_left = 0.0
	return true


func do_know_all() -> bool:
	for t: String in TechDB.techs.keys():
		Players.me().tech.unlock(t)
	Net.body.progress_changed = true
	return true


## 방장: 갈래마다 지문 하나를 내는 데 걸리는 시간(ms)과 줄 수, 기계를 살피는 데 프레임마다 드는 시간.
func do_cost() -> Dictionary:
	var out := {}
	for kind: String in NetWorld.ORDER:
		var t0 := Time.get_ticks_usec()
		for i in 5:
			Net.world.print_of(kind)
		out[kind] = [Net.world.lines_of(kind).size(), snappedf((Time.get_ticks_usec() - t0) / 5000.0, 0.01)]
	var most := 0
	var all := 0
	for i in 200:
		var t0 := Time.get_ticks_usec()
		Net.world.tick(1.0 / 60.0)
		most = maxi(most, Time.get_ticks_usec() - t0)
		all += Time.get_ticks_usec() - t0
	out["tick"] = [snappedf(all / 200000.0, 0.001), snappedf(most / 1000.0, 0.01)]
	return out


## 방장: 건축물 n개와 도는 기계 m개짜리 큰 기지를 한꺼번에 세운다.
func do_big_base(n: int, m: int, around: Array) -> int:
	var at := Vector3(around[0], around[1] + 12.0, around[2])
	for i in n:
		_bs().place(["foundation", "wall", "floor"][i % 3], Transform3D(Basis.IDENTITY, at + Vector3(i % 30, (i / 900) * 3, (i / 30) % 30) * 3.0), 0.5, "", 0, true)
	for i in m:
		var q := _bs().place("storage", Transform3D(Basis.IDENTITY, at + Vector3(i % 20, -3, i / 20) * 2.0), 0.5, "", 0, true)
		_fs().sim.get_machine(q.piece_id).inputs = {"wood": 10 + i, "stone": 5}
	return _bs().pieces.size()


## 실제 입력으로 목표를 따라가는 봇(net_bot.gd). 창이 있어야 한다(화면은 그리지 않는다).
func do_bot(until: String, sec: float) -> Dictionary:
	_playing = true
	Players.me().use_device_input = true
	var bot: Node = load("res://tools/net_bot.gd").new()
	bot.until = until
	add_child(bot)
	var out: Dictionary = await bot.play(sec)
	bot.queue_free()
	_playing = false
	Players.me().use_device_input = false
	return out


# ---------------------------------------------------------------- 싸우기

## 방장: 적들이 살아 움직이게 한다. 저절로 생기지는 않고 점검에 부른 것만 있다. on이 아니면 부른 것은 굳은 채 서 있는다.
func do_awake(on: bool) -> bool:
	_awake = on
	for n in ["ZombieSpawner", "Animals", "Scientists"]:
		get_tree().current_scene.get_node(n).process_mode = Node.PROCESS_MODE_INHERIT
	(get_tree().current_scene.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	(get_tree().current_scene.get_node("Animals") as AnimalSystem).enabled = false
	return true


## 방장: 적 하나를 세운다.
func do_foe(kind: String, type: String, at: Array) -> bool:
	var pos := Players.me().global_position + Vector3(at[0], at[1], at[2])
	var hit := Players.me().get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(pos + Vector3.UP * 20.0, pos + Vector3.DOWN * 30.0, 1 | 16))
	pos = hit["position"] if not hit.is_empty() else pos
	var c: Creature = null
	match kind:
		"zombie":
			c = (get_tree().current_scene.get_node("ZombieSpawner") as ZombieSpawner).spawn(type, pos, 7)
		"animal":
			c = (get_tree().current_scene.get_node("Animals") as AnimalSystem).spawn(type, pos)
		"scientist":
			var sys := ScientistSystem.find(get_tree())
			c = sys.spawn(type, {"key": "", "pos": pos, "yaw": PI, "fixed": true, "patrol": []}, ScientistSquad.new("점검", sys.cover))
	if not _awake:
		c.stun_left = 1e6
	return true


func do_clear_foes() -> bool:
	(get_tree().current_scene.get_node("ZombieSpawner") as ZombieSpawner).despawn_all()
	for c in get_tree().get_nodes_in_group(Creature.GROUP):
		if c is Animal or c is Scientist:
			c.call("deactivate")
	return true


func _foe_of(id: int) -> Creature:
	return Net.foes.body_of(id)


## 이 화면에 있는 적들 {번호: {type, at, hp, dead, stuck}}
func do_foes() -> Dictionary:
	var out := {}
	for id: int in (Net.foes.shown if Net.is_guest() else Net.foes.notes):
		var c := _foe_of(id)
		if c != null:
			out[str(id)] = {"type": c.type_id, "at": _v(c.global_position), "hp": snappedf(c.health / c.max_health, 0.01), "dead": c.is_dead(), "stuck": c._arrow_nodes.size(), "action": String(c._anim.current_animation) if c._anim != null else ""}
	return out


func _aim_at(c: Creature, head: bool) -> void:
	var to := c.global_position + Vector3.UP * c.aim_height()
	if head and c._skel != null and c._head_bone >= 0:
		to = (c._skel.global_transform * c._skel.get_bone_global_pose(c._head_bone)).origin + Vector3.UP * 0.09
	do_look_at(_exact(to))


static func _exact(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


## 겨누고 공격 단추를 한 번 누른다(활이면 끝까지 당겼다 놓는다). 결과의 hit·hits.
func do_attack(id: int, head: bool, up := 0.0) -> Dictionary:
	var me := Players.me()
	var c := _foe_of(id)
	if c == null:
		return {"none": true}
	_aim_at(c, head)
	me.head.rotation.x += up
	if not ItemDB.get_bow(me.equipped_id).is_empty():
		me.attack_held = true
		await _wait(2.5)
		_aim_at(c, head)
		me.head.rotation.x += up
		me.attack_held = false
		await _wait(0.1)
		return {}
	while me.attack_cooldown_left > 0.0 or me.arms.is_reloading():
		await get_tree().physics_frame
	_aim_at(c, head)
	me.head.rotation.x += up
	var r := me.try_attack()
	await _wait(1.0)  # 총알이 닿을 때까지
	return {"fired": r.get("fired", r.get("attacked", false)), "hits": int(r.get("hits", int(r.get("hit", false)))), "head": r.get("headshots", 0), "reloading": r.get("reloading", false)}


## 바라보는 쪽으로 활을 한 번 쏜다.
func do_shoot_ahead() -> bool:
	Players.me().attack_held = true
	await _wait(2.5)
	Players.me().attack_held = false
	return true


## 이 화면에서 본 과학자의 총소리.
func do_shots_seen() -> int:
	return ScientistRifle.shown


func do_heal(seat: int) -> bool:
	var s := (Players.me() if seat == Net.my_seat else (Net.people[seat] as NetPerson).body).stats
	s.health = 100.0
	s.bleeding = false
	return true


func do_blasts() -> Array:
	return [Net.fight.blasts, _v(Net.fight.last_blast)]


func do_arms() -> Dictionary:
	var me := Players.me()
	return {"mag": me.arms.gun_mag.duplicate(), "bag": _bag(me), "reloading": me.arms.is_reloading()}


## 방장이 아는 seat번의 탄창과 가방.
func do_arms_of(seat: int) -> Dictionary:
	var b := (Net.people[seat] as NetPerson).body
	return {"mag": b.arms.gun_mag.duplicate(), "bag": _bag(b), "reloading": b.arms.is_reloading()}


## 습격을 sec초까지 막는 봇: 가장 가까운 적을 겨눠 쏘고, 비면 갈아 끼우고, 다치면 붕대를 감고, 붙으면 물러난다.
func do_defend(sec: float) -> Dictionary:
	var me := Players.me()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var out := {"shots": 0, "hits": 0, "seen": 0, "lowest": 100.0, "deaths": 0}
	var t0 := Time.get_ticks_msec()
	var began := false
	var healed_at := -10000
	var volleys: Array = []
	await _hold("rifle")
	while Time.get_ticks_msec() - t0 < sec * 1000.0 and not (began and not rd.active):
		await get_tree().physics_frame
		began = began or rd.active
		out["lowest"] = minf(out["lowest"], me.stats.health)
		if me.stats.dead:
			out["deaths"] += 1
			await _wait(1.0)
			me.waking.respawn_after_death()
			await _wait(1.5)
			continue
		var best: Creature = null
		var n := 0
		for node in get_tree().get_nodes_in_group("zombies"):
			var z := node as Creature
			if z.is_active() and not z.is_dead():
				n += 1
				if best == null or z.global_position.distance_to(me.global_position) < best.global_position.distance_to(me.global_position):
					best = z
		out["seen"] = maxi(out["seen"], n)
		me.move_input = Vector2.ZERO
		if me.stats.health < 60.0 and Time.get_ticks_msec() - healed_at > 3000 and me.inventory.count_item("bandage") > 0:
			healed_at = Time.get_ticks_msec()
			do_use("bandage")
		if best == null:
			continue
		var far := best.global_position.distance_to(me.global_position)
		_aim_at(best, far < 15.0)
		if far < 9.0:
			me.move_input = Vector2(0, -1)
		if far < 40.0 and me.attack_cooldown_left <= 0.0 and not me.arms.is_reloading():
			var r := me.try_attack()
			if r.get("fired", false):
				out["shots"] += 1
				volleys.append(r)
	me.move_input = Vector2.ZERO
	await _wait(1.0)
	for r: Dictionary in volleys:  # 총알이 닿은 뒤에 채워진다
		out["hits"] += int(r["hits"])
	out["sec"] = (Time.get_ticks_msec() - t0) / 1000
	out["result"] = rd.last_result
	out["active"] = rd.active
	out["hud"] = rd.hud_text()
	return out


## 방장: day일째 밤의 습격을 지금 시작한다.
func do_raid(day: int) -> Array:
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	do_awake(true)
	WorldTime.day = day
	WorldTime.set_hour(21.5)
	rd.process_mode = Node.PROCESS_MODE_INHERIT
	rd.start_raid_now()
	return [rd.waves_total, rd.wave_size]


func do_raid_state() -> Dictionary:
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	return {"active": rd.active, "wave": rd.waves_spawned, "of": rd.waves_total, "hud": rd.hud_text(), "result": rd.last_result, "made": rd.spawned_total, "alive": rd.alive_raiders(), "sent": Net.foes.sent_bytes, "believed": NetClaim.believed, "doubted": NetClaim.doubted}


# ---------------------------------------------------------------- 탈것과 시설

## 짧은 GDScript 한 토막을 이 게임에서 돌린다. 쓸 수 있는 것: me(내 몸), scene(지금 장면), body(손님의 몸, 방장만), a(넘긴 값들).
func do_run(code: String, a: Array = []) -> Variant:
	var s := GDScript.new()
	s.source_code = "extends RefCounted\nfunc run(me: Player, scene: Node, body: Player, a: Array) -> Variant:\n\tvar tree := scene.get_tree()\n" + code.indent("\t") + "\n\treturn null\n"
	if s.reload() != OK:
		return "틀린 코드"
	var guests := Net.guests()
	return await s.new().call("run", Players.me(), get_tree().current_scene, guests[0].body if not guests.is_empty() else null, a)


## 이 자리의 땅을 올리고 다 될 때까지 기다린다.
func do_land(at: Array) -> bool:
	var cm := Net.chunks()
	cm.load_around_now(Vector3(at[0], at[1], at[2]), 1)
	for i in 600:
		await get_tree().physics_frame
		if i > 10 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			return true
	return false


## 곧고 평평한 길 한 토막: [자리, 향한 쪽]
func do_road() -> Array:
	var gen := Net.chunks().gen
	var best: Array = []
	var least := INF
	for l: PathLine in gen.island.roads.lines:
		var t := 60.0
		while t < l.length() - 260.0:
			var bend := 0.0
			var hill := 0.0
			for k in 12:
				var u := t + k * 14.0
				bend += absf(l.tangent(u).angle_to(l.tangent(u + 14.0)))
				hill = maxf(hill, absf(l.height_at(u + 14.0) - l.height_at(u)))
				if gen.atlas.in_town(l.point(u).x, l.point(u).y) or gen.water_depth(l.point(u).x, l.point(u).y) > 0.0:
					bend += 9.0
			if bend + hill * 0.3 < least:
				least = bend + hill * 0.3
				var p := l.point(t)
				var f := l.tangent(t)
				best = [[p.x, l.height_at(t) + 0.25, p.y], atan2(f.x, f.y)]
			t += 40.0
	return best


## 뭍에서 가까운 너른 물: [자리, 향한 쪽]
func do_water() -> Array:
	var gen := Net.chunks().gen
	var me := Players.me().global_position
	for r in range(100, 4000, 40):
		for k in 32:
			var dir := Vector2.from_angle(k * TAU / 32.0)
			var at := Vector2(me.x, me.z) + dir * r
			var ok := true
			for m in 8:
				var q := at + dir * m * 20.0
				ok = ok and gen.water_depth(q.x, q.y) > 2.5 and absf(gen.water_level(q.x, q.y) - gen.water_level(at.x, at.y)) < 0.01
			if ok:
				return [[at.x, gen.water_level(at.x, at.y) - 0.1, at.y], atan2(dir.x, dir.y)]
	return []


## 방장: 다 갖춘 차나 배 하나. 번호를 돌려준다.
func do_car(kind: String, at: Array, yaw: float) -> int:
	var v := VehicleSystem.find(get_tree()).add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw), Vector3(at[0], at[1], at[2])))
	for item: String in v.def["parts"]:
		v.parts[item] = int(v.def["parts"][item])
	v.fuel = float(v.def["tank"])
	v.refresh_look()
	return v.net_id


func do_cars() -> Dictionary:
	var out := {}
	for v in VehicleSystem.find(get_tree()).all():
		out[str(v.net_id)] = {"kind": v.kind, "at": _v(v.global_position), "yaw": snappedf(v.yaw(), 0.01), "fuel": snappedf(v.fuel, 0.1), "hp": v.hp_percent(), "lights": v.lights_on, "parts": v.parts, "hold": v.hold.inputs,
			"crew": v.crew.map(func(who: Variant) -> String: return "" if who == null else (who.name as String if who is NetPerson else ("나" if who == Players.me() else "몸")))}
	return out


## 내가 앉은 곳: [무엇, 몇째 자리, 발의 자리]
func do_seat() -> Array:
	var s := Players.me().seat
	return ["" if not s.is_mounted() else ("car" if s.driving != null else ("horse" if s.mount != null else "train")), s.place, _v(Players.me().global_position)]


## sec초 동안 손잡이를 잡는다(x = 옆, y = 앞).
func do_steer(x: float, y: float, sec: float) -> Array:
	Players.me().move_input = Vector2(x, y)
	await _wait(sec)
	if Players.me() == null:  # 그사이 끊겨 메뉴로 나갔다
		return []
	Players.me().move_input = Vector2.ZERO
	return do_seat()


## 이 화면에서 차(번호) 또는 사람(-자리)이 움직인 모습: 한 프레임에 가장 빨랐던 빠르기, 간 거리, 뒤로 튄 거리
func do_watch_ride(id: int, sec: float) -> Dictionary:
	var t0 := Time.get_ticks_msec()
	var it: Node3D = Net.rides.car(id) if id > 0 else (Net.people[-id - 1] as NetPerson).view
	var out := {"far": 0.0, "fastest": 0.0, "back": 0.0}
	var was := it.global_position
	var way := Vector3.ZERO
	var last := Time.get_ticks_usec()
	while Time.get_ticks_msec() - t0 < sec * 1000.0 and is_instance_valid(it):
		await get_tree().process_frame
		var step := it.global_position - was
		var dt := (Time.get_ticks_usec() - last) / 1e6
		last = Time.get_ticks_usec()
		was = it.global_position
		out["far"] += step.length()
		out["fastest"] = maxf(out["fastest"], step.length() / maxf(dt, 0.008))
		if way.length() > 0.02 and step.dot(way.normalized()) < 0.0:
			out["back"] = maxf(out["back"], -step.dot(way.normalized()))
		if step.length() > 0.02:
			way = step
	out["at"] = _v(was)
	return out


func _shop(id: Variant) -> Node:
	if id is Array:
		return NetAsks._shop(get_tree(), Vector3(id[0], id[1], id[2]))
	if Net.is_guest() and (id as String).begins_with("h:"):
		for n in get_tree().root.find_children("*", "SettlerView", true, false):
			if (n as SettlerView).key == (id as String).substr(2):
				return n
		return null
	return NetAsks._shop(get_tree(), id)


## 기지 사람이 이 화면에 서 있는 자리(보이지 않으면 null).
func do_settler(key: String) -> Variant:
	var n := _shop("h:" + key) as Node3D
	return _v(n.global_position) if n != null else null


func _site(at: Array) -> Node3D:
	return NetAsks._find(NetAsks.SITE, Vector3(at[0], at[1], at[2]), Players.me())


## 가까운 순서로 이 종류(클래스 이름)의 손댈 수 있는 것: [{at, can, prompt}]
func do_sites(kind: String, reach := 60.0) -> Array:
	var me := Players.me().global_position
	var list := get_tree().get_nodes_in_group(NetAsks.SITE_PARTS).filter(func(n: Node3D) -> bool:
		return (n.get_script() as Script).get_global_name() == kind and n.global_position.distance_to(me) < reach)
	list.sort_custom(func(p: Node3D, q: Node3D) -> bool: return p.global_position.distance_to(me) < q.global_position.distance_to(me))
	return list.map(func(n: Node3D) -> Dictionary: return {"at": _exact(n.global_position), "can": not n.has_method("can_interact") or n.call("can_interact"), "prompt": n.call("get_interaction_prompt"), "kind": n.get("kind"), "facility": n.get("facility")})


## 스스로 흘러가는 것들의 상태(흐르는 수는 뺌). 양쪽이 같아야 한다.
func do_flows() -> Dictionary:
	var out := {}
	for kind: String in NetSites.SYSTEMS:
		var sys := Net.sites._system(kind)
		var parts: Dictionary = sys.call("net_parts") if sys != null else {}
		out[kind] = {}
		for id: String in parts:
			var d: Variant = parts[id]
			if d is Dictionary:
				d = (d as Dictionary).duplicate()
				for k: String in NetSites.FLOWS:
					d.erase(k)
			out[kind][id] = JSON.stringify(d, "", true)
	return out


## sec초 동안 사람처럼 이것저것 한다(실제 요청으로): 걷고, 캐고, 짓고, 문을 여닫고, 줍고 버리고, 만들고, 가까운 적과 싸우고, 다치면 감고,
## 쓰러지면 일어난다. home에서 멀어지면 돌아온다. 한 일의 수를 돌려준다.
func do_wander(sec: float, luck: int, home: Array) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = luck
	var out := {}
	var base := Vector3(home[0], home[1], home[2])
	var until := Time.get_ticks_msec() + int(sec * 1000.0)
	while Time.get_ticks_msec() < until and Players.me() != null and Net.in_world:
		var what: String = ["walk", "chop", "build", "build", "door", "drop", "pick", "craft", "loot", "chat", "break"][rng.randi() % 11]
		var me := Players.me()
		if me.stats.dead:
			await _wait(1.0)
			me.waking.respawn_after_death()
			await _wait(1.5)
			what = "wake"
		elif me.seat.is_mounted():
			await _wait(1.0)
			what = "ride"
		elif me.stats.health < 55.0 and me.inventory.count_item("bandage") > 0:
			do_use("bandage")
			await _wait(1.0)
			what = "bandage"
		elif _threat(22.0) != null:
			await _shoot_for(4.0)
			what = "fight"
		elif me.global_position.distance_to(base) > 45.0:
			await _stroll(base, 6.0)
			what = "home"
		else:
			await _errand(what, rng)
		out[what] = int(out.get(what, 0)) + 1
		await _wait(rng.randf_range(0.1, 0.6))
	if Players.me() != null:
		Players.me().move_input = Vector2.ZERO
	return out


func _errand(what: String, rng: RandomNumberGenerator) -> void:
	var me := Players.me()
	var around := func(far: float) -> Vector3: return me.global_position + Vector3.FORWARD.rotated(Vector3.UP, rng.randf() * TAU) * far
	match what:
		"walk":
			await _stroll(around.call(rng.randf_range(4.0, 14.0)), 4.0, rng.randf() < 0.5)
		"chop":
			var n := _near("resource_nodes", ["tree", "rock"][rng.randi() % 2])
			if n == null:
				return
			await _hold(["stone_axe", "stone_pickaxe"][rng.randi() % 2])
			if Players.me() != me or not is_instance_valid(n):  # 기다리는 사이 끊겨 월드가 바뀌었다
				return
			await _stroll(n.global_position, 7.0, false, 1.9)
			for i in 3:
				if is_instance_valid(n) and n.call("can_interact") and n.global_position.distance_to(me.global_position) < 3.0:
					do_look_at(_exact(n.global_position + Vector3.UP * 1.1))
					me.try_attack()
					await _wait(1.1)
		"build":
			var type: String = ["foundation", "wall", "doorway", "door", "storage", "floor", "campfire"][rng.randi() % 7]
			var spots: Array = _bs().pieces.values().filter(func(q: StructurePiece) -> bool: return q.type == "foundation" and q.global_position.distance_to(me.global_position) < 6.0)
			for i in 4:
				if Players.me() != me:
					return
				spots = spots.filter(func(q: Variant) -> bool: return is_instance_valid(q))  # 그사이 부서진 것
				do_look_at(_exact(around.call(3.0) + Vector3.DOWN * 0.2 if spots.is_empty() or type == "foundation" else (spots[rng.randi() % spots.size()] as Node3D).global_position + Vector3(rng.randf_range(-1.4, 1.4), 0.4, rng.randf_range(-1.4, 1.4))))
				GameCommands.build.request_place(me, type, me.build.aim_hit(), rng.randi() % 4)
				await _wait(0.15)
		"door", "break":
			var mine: Array = _bs().pieces.values().filter(func(q: StructurePiece) -> bool: return q.global_position.distance_to(me.global_position) < 4.5 and (what == "break" or q.is_door()))
			if not mine.is_empty():
				var q: StructurePiece = mine[rng.randi() % mine.size()]
				do_look_at(_exact(q.global_position + Vector3.UP * 0.8))
				if what == "door":
					GameCommands.build.request_toggle_door(me, q)
				elif rng.randf() < 0.4:
					await _hold("hammer")
					if Players.me() == me and is_instance_valid(q):
						GameCommands.build.request_demolish(me, q)
				else:
					GameCommands.build.request_upgrade(me, q, "wood")
		"drop":
			var i := rng.randi() % me.inventory.slot_count
			var s: Variant = me.inventory.get_slot(i)
			if s != null and s["id"] in ["wood", "stone", "cloth", "scrap_metal"]:
				GameCommands.items.request_drop(me, i, mini(3, int(s["count"])))
		"pick":
			for it: Pickup in get_tree().get_first_node_in_group("dynamic_pickups_root").get_children():
				if it.quantity > 0 and it.global_position.distance_to(me.global_position) < 12.0:
					await _stroll(it.global_position, 4.0, false, 1.0)
					if is_instance_valid(it) and it.quantity > 0:
						do_look_at(_exact(it.global_position))
						GameCommands.gather.request_pickup(me, it)
					return
		"craft":
			GameCommands.craft.request_craft(me, ["stone_arrow", "bandage", "stone_axe"][rng.randi() % 3], 1)
		"loot":
			var box := _near("loot_containers", "")
			if box != null and box.global_position.distance_to(me.global_position) < 25.0:
				await _stroll(box.global_position, 7.0, false, 1.2)
				if is_instance_valid(box) and box.global_position.distance_to(me.global_position) < 2.5:
					do_look_at(_exact(box.global_position))
					GameCommands.gather.request_loot(me, box)
		"chat":
			do_say("말 %d" % (rng.randi() % 100))


func _hold(item: String) -> void:
	if Players.me().equipped_id != item and Players.me().inventory.count_item(item) > 0:
		GameCommands.items.request_equip(Players.me(), item)
		await _wait(0.5)


## to 쪽으로 걷는다. 막혀 나아가지 못하면 뛰어넘어 본다.
func _stroll(to: Vector3, sec: float, run := true, close := 1.5) -> void:
	var me := Players.me()
	var t0 := Time.get_ticks_msec()
	var was := me.global_position
	var stuck := 0
	while Time.get_ticks_msec() - t0 < sec * 1000.0 and Players.me() == me and not me.stats.dead:
		var way := to - me.global_position
		if Vector2(way.x, way.z).length() < close:
			break
		me.rotation.y = atan2(-way.x, -way.z)
		me.move_input = Vector2(0, -1)
		me.sprint_input = run
		await _wait(0.25)
		if not is_instance_valid(me):
			return
		stuck = stuck + 1 if me.global_position.distance_to(was) < 0.15 else 0
		was = me.global_position
		me.jump_requested = stuck in [2, 5]
		if stuck > 8:
			break
	if is_instance_valid(me):
		me.move_input = Vector2.ZERO
		me.sprint_input = false


func _threat(reach: float) -> Creature:
	var best: Creature = null
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Creature
		if z.is_active() and not z.is_dead() and z.global_position.distance_to(Players.me().global_position) < reach:
			reach = z.global_position.distance_to(Players.me().global_position)
			best = z
	return best


func _shoot_for(sec: float) -> void:
	await _hold("rifle")
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < sec * 1000.0 and Players.me() != null and not Players.me().stats.dead:
		var z := _threat(30.0)
		if z == null:
			return
		var me := Players.me()
		_aim_at(z, true)
		me.move_input = Vector2(0, 1) if z.global_position.distance_to(me.global_position) < 5.0 else Vector2.ZERO
		if me.attack_cooldown_left <= 0.0 and not me.arms.is_reloading():
			me.try_attack()
		await get_tree().physics_frame


## 방장: 습격과 떠도는 적까지 실제 게임처럼 모두 흐르게 한다.
func do_live() -> bool:
	do_awake(true)
	for n in ["ZombieSpawner", "Animals", "RaidDirector"]:
		get_tree().current_scene.get_node(n).process_mode = Node.PROCESS_MODE_INHERIT
		get_tree().current_scene.get_node(n).set("enabled", true)
	return true


## 초당 그리는 횟수의 한도(화면이 없으면 끝없이 돌아, 게임 넷이 컴퓨터를 다 쓴다).
func do_fps(most: int) -> bool:
	Engine.max_fps = most
	return true


func do_rule(what: String, v: Variant) -> bool:
	Net.set_rule(what, int(v) if v is float else v)
	return true


## 이 게임이 쓰는 메모리(MB)·객체 수·한 프레임의 시간(ms)·노드 수.
func do_load() -> Dictionary:
	return {"mb": roundi(Performance.get_monitor(Performance.MEMORY_STATIC) / 1048576.0), "objects": int(Performance.get_monitor(Performance.OBJECT_COUNT)), "nodes": int(Performance.get_monitor(Performance.OBJECT_NODE_COUNT)),
		"frame": snappedf(Performance.get_monitor(Performance.TIME_PROCESS) * 1000.0, 0.1), "physics": snappedf(Performance.get_monitor(Performance.TIME_PHYSICS_PROCESS) * 1000.0, 0.1), "raids": (get_tree().get_first_node_in_group("raid_director") as RaidDirector).raid_day if Players.me() != null else 0}


func do_wait(sec: float) -> bool:
	await _wait(sec)
	return true


func do_quit() -> void:
	_answer(-1, "bye")
	Net.leave()
	Sfx.quit_game()
