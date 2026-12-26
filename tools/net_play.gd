## 함께 하기 점검용 게임: 밖의 스크립트(net_play.py)가 파일로 시키는 일을 하나씩 하고 결과를 적는다.
## 실행: godot res://tools/net_play.tscn -- --dir=주고받을_폴더
extends Node

var dir := ""
var _busy := false
var _heard: Array[String] = []
var _said: Array = []
var _marks: Array = []
var _refused := ""
var _ended := ""  # 시작 메뉴가 보여 주고 지우므로 따로 적어 둔다


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--dir="):
			dir = a.trim_prefix("--dir=")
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
		"clock": [WorldTime.day, snappedf(WorldTime.hour, 0.001), WorldTime.weather], "people": [], "book": Net.book.pages.size(), "paused": get_tree().paused}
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
	while Time.get_ticks_msec() - t0 < sec * 1000.0:
		await get_tree().process_frame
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
	return {"far": snappedf(far, 0.01), "most": snappedf(most, 0.001), "fastest": snappedf(fastest, 0.1), "still": still, "at": _v(was) if was != Vector3.INF else null}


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


func do_wait(sec: float) -> bool:
	await _wait(sec)
	return true


func do_quit() -> void:
	_answer(-1, "bye")
	Net.leave()
	Sfx.quit_game()
