## 이어서 하는 플레이 점검(개발용): 시작 메뉴부터 실제 입력(키·마우스 사건)만으로 새 게임을 진행하고, 단계마다 화면과 겹친 글자를 남긴다.
## 게임 함수는 부르지 않는다. 상태를 읽는 것(가까운 나무 찾기, 길찾기)만 한다. 진행 순서는 목표 안내(objectives.json)를 따른다.
## 실행(그리기 필요): Xvfb에서 godot --fixed-fps 60 --disable-vsync res://tools/play_through.tscn -- --out=/경로 [--seed=] [--until=목표id] [--lang=en] [--continue] [--tough] [--calm] [--give=] [--jump=목표id] [--check-save]
## 그리기는 찍을 때만 켜서 빠르게 돈다.
extends Node

const HOUSE_TRIES := 6
const FEW := ["final_", "ending", "after_ending", "no_room", "stuck_", "no_panel", "end", "nofit"]

var lang := "ko"
var out_dir := "/tmp/play"
var until := ""
var quiet := ""  # 이 목표에 이를 때까지는 찍지 않는다
var from_save := false
var island := -1
var tough := false
var calm := false
var give := ""
var jump := ""
var hud: Node
var p: Player
var cm: ChunkManager
var bs: BuildingSystem
var shot_no := 0
var held := {}
var skip := {}
var base := Vector3.INF  # 기지 토대 가운데
var fights := 0
var max_tries := 12
var few := false  # --few: 오래 돌릴 때는 막힌 곳과 끝만 찍는다(그리기가 느리다)
var _asked := {}
var t0 := 0


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out_dir = a.substr(6)
		elif a.begins_with("--until="):
			until = a.substr(8)
		elif a.begins_with("--shots-from="):
			quiet = a.substr(13)
		elif a.begins_with("--seed="):
			island = int(a.substr(7))
		elif a == "--continue":
			from_save = true
		elif a == "--tough":  # 싸움에서 쓰러지지 않게 해, 피할 줄 모르는 봇으로 뒤쪽 목표를 확인할 때
			tough = true
		elif a.begins_with("--give="):  # 물건을 쥐여 주고 시작: 뒤쪽 단계만 볼 때 (gear:4,cloth:10)
			give = a.substr(7)
		elif a.begins_with("--jump="):  # 이 목표부터 시작
			jump = a.substr(7)
		elif a == "--few":
			few = true
		elif a == "--calm":  # 좀비와 짐승 없이: 모으기·만들기 흐름만 빨리 볼 때
			calm = true
		elif a.begins_with("--lang="):
			lang = a.substr(7)
	if not OS.get_cmdline_user_args().has("--pretty"):  # 화면 글자만 볼 때는 가볍게 그린다
		Settings.set_value("grass", 0)
		Settings.set_value("shadows", false)
		Settings.set_value("render_scale", 0.5)
	Settings.set_value("language", lang)
	DirAccess.make_dir_recursive_absolute(out_dir)
	process_mode = Node.PROCESS_MODE_ALWAYS
	_start.call_deferred()


## 장면이 바뀌어도 남도록 뿌리로 옮긴 뒤 시작한다.
func _start() -> void:
	get_tree().current_scene = null
	reparent(get_tree().root)
	_run()


func _run() -> void:
	t0 = Time.get_ticks_msec()
	EventBus.notification.connect(func(t: String) -> void: say("알림: " + t))
	EventBus.player_damaged.connect(func(n: float) -> void:
		if n >= 1.0:
			say("다침 %.0f: %s" % [n, _attackers()]))
	EventBus.player_died.connect(func() -> void: say("!! 쓰러짐"))
	EventBus.objective_changed.connect(func() -> void:
		if p != null and is_instance_valid(p):
			say("목표> " + p.objectives.display_text().replace("\n", " | ")))
	RenderingServer.render_loop_enabled = false
	get_viewport().disable_3d = true
	get_tree().change_scene_to_file("res://game/ui/main_menu.tscn")
	await wait(20)
	await shot("menu")
	if from_save:
		await click_button("이어하기")
	else:
		await click_button("새 게임")
		await wait(120)
		if island >= 0:
			await click_at(_find_type(get_tree().current_scene, "LineEdit"))
			await key("ui_text_select_all", KEY_A, true)
			for ch in str(island):
				await press(KEY_0 + int(ch))
			await wait(150)
		await shot("new_game")
		await click_button("시작")
	await world_up()
	_bind()
	await wait(120)
	_bind()
	await shot("start")
	if not jump.is_empty():
		p.objectives.from_dict({"active": true, "step": 0, "id": jump})
	if not give.is_empty():
		await stash()
	for g in give.split(",", false):
		p.inventory.add_item(g.get_slice(":", 0), int(g.get_slice(":", 1)))
	if OS.get_cmdline_user_args().has("--check-save"):  # 저장 흐름만 보고 끝낸다
		await check_save()
		say("끝")
		get_tree().quit()
		return
	await before_goals()
	var last := ""
	var tried := 0
	while p.objectives.active and not p.objectives.is_finished() and not OS.get_cmdline_user_args().has("--finale"):
		var o := p.objectives.current()
		var id: String = o["id"]
		tried = tried + 1 if id == last else 0
		last = id
		if tried > max_tries:
			say("!! 막힘: " + id)
			await shot("stuck_" + id)
			break
		if id == until:
			break
		if id == quiet:
			quiet = ""
		await _care()
		await stash()
		await sleep_night()
		say("-- 시도 %d: %s" % [tried, id])
		if has_method("do_" + id):
			await call("do_" + id)
		else:
			say("!! 할 줄 모름: " + id)
			break
		if p.objectives.current().get("id", "") != id:
			await shot("done_" + id)
			if id == "bed" and not from_save:
				await check_save()
			await keep_save(id)
	if p.objectives.is_finished() or OS.get_cmdline_user_args().has("--finale"):  # --finale 남은 목표를 두고 바로 구조 요청으로
		await finale()
	await wait(30)
	await shot("end")
	say("끝")
	get_tree().quit()


## 뒤쪽 도구(play_late.gd)가 채운다.
func before_goals() -> void:
	pass


func finale() -> void:
	pass


var _beat := 0
var _beat_frames := 0


func _process(_delta: float) -> void:
	if Time.get_ticks_msec() - _beat > 20000:  # 살아 있는지, 얼마나 빨리 도는지
		say("박동: 초당 %d물리, 한 번 %.1fms, 움직이는 적 %d, 그리기 %s" % [(Engine.get_physics_frames() - _beat_frames) * 1000 / maxi(1, Time.get_ticks_msec() - _beat), Performance.get_monitor(Performance.TIME_PHYSICS_PROCESS) * 1000.0, cm.get_parent().get_node("ZombieSpawner").get_active().size() if cm != null else 0, RenderingServer.render_loop_enabled])
		_beat = Time.get_ticks_msec()
		_beat_frames = Engine.get_physics_frames()
	if tough and p != null and is_instance_valid(p) and p.stats != null:
		p.stats.health = 100.0
		p.stats.bleeding = false
	if calm and Engine.get_process_frames() % 30 == 0 and cm != null and is_instance_valid(cm) and cm.is_inside_tree():
		(cm.get_parent().get_node("ZombieSpawner") as ZombieSpawner).enabled = false
		cm.get_parent().get_node("ZombieSpawner").despawn_all()
		for a: Animal in Animal.everyone.duplicate():
			if a.type_id != "horse":
				a.deactivate()


func _bind() -> void:
	var w := get_tree().current_scene
	p = w.get_node("Player")
	hud = w.get_node("HUD")
	cm = w.get_node("ChunkManager")
	bs = w.get_node("BuildingSystem")
	for q: StructurePiece in bs.pieces.values():
		if q.type == "foundation" and base == Vector3.INF:
			base = q.global_position


func say(t: String) -> void:
	var where := ""
	if p != null and is_instance_valid(p):
		var s := p.stats
		where = "%d일 %s 체%d 허%d 갈%d @%s" % [WorldTime.day, "%05.2f" % WorldTime.hour, s.health, s.hunger, s.thirst, Vector3i(p.global_position)]
	print("[%4ds %s] %s" % [(Time.get_ticks_msec() - t0) / 1000, where, t])


# ---------------------------------------------------------------- 화면

func shot(what: String) -> void:
	if not quiet.is_empty() or few and not FEW.any(func(w: String) -> bool: return what.begins_with(w)):
		return
	RenderingServer.render_loop_enabled = true
	RenderingServer.viewport_set_active(get_viewport().get_viewport_rid(), true)
	get_viewport().disable_3d = false
	for i in 3:
		await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	RenderingServer.render_loop_enabled = false
	RenderingServer.viewport_set_active(get_viewport().get_viewport_rid(), false)
	get_viewport().disable_3d = true  # 끄지 않으면 그리지 않을 때도 소프트웨어 렌더러에서 열 배 넘게 느리다
	shot_no += 1
	img.save_jpg("%s/%02d_%s.jpg" % [out_dir, shot_no, what], 0.85)
	say("shot %02d_%s" % [shot_no, what])
	var over := overlaps()
	if not over.is_empty():
		say("겹침 %s %d개: %s" % [what, over.size(), over[0]])


## 보이는 글자끼리 겹치거나 화면 밖으로 나간 곳, 줄임표로 잘린 곳.
func overlaps() -> PackedStringArray:
	var out: PackedStringArray = []
	var list: Array = []
	_labels(get_tree().root, list)
	var screen := get_viewport().get_visible_rect()
	for i in list.size():
		var a: Array = list[i]
		if not screen.grow(1).encloses(a[1]):
			out.append("화면 밖 '%s' %s" % [a[0], a[1]])
		for j in range(i + 1, list.size()):
			var b: Array = list[j]
			var x: Rect2 = (a[1] as Rect2).intersection(b[1])
			if x.size.x > 2.0 and x.size.y > 4.0:
				out.append("'%s' × '%s' (%s)" % [a[0], b[0], x])
	return out


func _labels(n: Node, out: Array) -> void:
	if n is CanvasItem and not (n as CanvasItem).visible or n is CanvasLayer and not (n as CanvasLayer).visible:
		return
	if n is Label and not (n as Label).text.strip_edges().is_empty() and (n as Label).is_visible_in_tree() and (n as Label).modulate.a > 0.1:
		var l := n as Label
		var r := Rect2()
		for i in l.text.length():
			var c := l.get_character_bounds(i)
			if c.size.x > 0.0:
				r = c if r.size == Vector2.ZERO else r.merge(c)
		if l.name != "Debug":
			out.append([l.text.left(24).replace("\n", "/"), l.get_global_transform() * r])
	for c in n.get_children():
		_labels(c, out)


# ---------------------------------------------------------------- 입력

func wait(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


## 한 일의 결과가 나타날 때까지.
func settle() -> void:
	await wait(5)


func press(code: Key, down_frames := 3, shift := false) -> void:
	_key(code, true, shift)
	await wait(down_frames)
	_key(code, false, shift)
	await wait(3)


func _key(code: Key, down: bool, shift := false, ctrl := false) -> void:
	var e := InputEventKey.new()
	e.physical_keycode = code
	e.keycode = code
	e.pressed = down
	e.shift_pressed = shift
	e.ctrl_pressed = ctrl
	if down and code >= KEY_0 and code <= KEY_9:
		e.unicode = code
	Input.parse_input_event(e)


func key(_what: String, code: Key, ctrl := false) -> void:
	_key(code, true, false, ctrl)
	await wait(3)
	_key(code, false, false, ctrl)
	await wait(3)


## 게임 액션의 기본 키를 누른다.
func act(action: String) -> void:
	await press(InputSetup.DEFAULT_KEYS[action][0])


func hold(action: String, on: bool) -> void:
	if held.get(action, false) != on:
		held[action] = on
		_key(InputSetup.DEFAULT_KEYS[action][0], on)


func release_all() -> void:
	for a: String in held:
		hold(a, false)


func mouse(b: MouseButton, down: bool, pos := Vector2.INF, dbl := false) -> void:
	var e := InputEventMouseButton.new()
	e.button_index = b
	e.pressed = down
	e.double_click = dbl
	e.position = pos if pos != Vector2.INF else get_viewport().get_visible_rect().size * 0.5
	e.global_position = e.position
	Input.parse_input_event(e)


func click(b := MOUSE_BUTTON_LEFT, frames := 3) -> void:
	mouse(b, true)
	await wait(frames)
	mouse(b, false)
	await wait(3)


func move_mouse(rel: Vector2) -> void:
	var e := InputEventMouseMotion.new()
	e.relative = rel
	e.screen_relative = rel
	e.position = get_viewport().get_visible_rect().size * 0.5
	Input.parse_input_event(e)


func click_at(c: Variant, dbl := false) -> void:
	var pos: Vector2 = c if c is Vector2 else (c as Control).get_global_rect().get_center()
	var e := InputEventMouseMotion.new()
	e.position = pos
	e.global_position = pos
	Input.parse_input_event(e)
	await wait(2)
	mouse(MOUSE_BUTTON_LEFT, true, pos)
	await wait(2)
	mouse(MOUSE_BUTTON_LEFT, false, pos)
	await wait(2)
	if dbl:
		mouse(MOUSE_BUTTON_LEFT, true, pos, true)
		await wait(2)
		mouse(MOUSE_BUTTON_LEFT, false, pos)
		await wait(2)


## 불러오는 화면이 걷힐 때까지 기다린다. 땅을 만드는 일은 실제 시간으로 걸리므로 프레임 수로 끊지 않는다.
func world_up() -> void:
	await wait(5)
	await shot("loading")
	var from := Time.get_ticks_msec()
	while LoadingScreen.is_up(get_tree()):
		if Time.get_ticks_msec() - from > 90000:
			say("!! 불러오는 화면이 안 끝남")
			return
		await wait(1)
	say("불러오는 데 %.1f초" % ((Time.get_ticks_msec() - from) / 1000.0))
	await wait(40)


## 지금 떠 있는 되묻는 창.
func _box() -> Node:
	for c in _find_all(get_tree().root, "ConfirmBox"):
		if not c.is_queued_for_deletion():
			return c
	return get_tree().root


func click_button(text: String, inside: Node = null) -> bool:
	for b in _find_all(inside if inside != null else get_tree().root, "Button"):
		if (b as Button).is_visible_in_tree() and (b as Button).text.begins_with(L.t(text)):
			await click_at(b)
			await wait(10)
			return true
	say("!! 단추 없음: " + text)
	return false


func _find_all(n: Node, type: String) -> Array:
	return n.find_children("*", type, true, false)


func _find_type(n: Node, type: String) -> Node:
	for c in _find_all(n, type):
		if (c as Control).is_visible_in_tree():
			return c
	return null


## 목록에서 이 metadata(또는 글)를 가진 줄을 휠로 찾아 더블클릭한다.
func pick_row(list: ItemList, want: Variant) -> bool:
	list.force_update_list_size()  # 그리지 않는 동안에는 줄의 자리가 예전 것이다
	for i in list.item_count:
		var hit: bool = list.get_item_metadata(i) == want if typeof(want) != TYPE_CALLABLE else (want as Callable).call(i)
		if not hit:
			continue
		for k in 80:
			var r := list.get_item_rect(i)
			var y := r.get_center().y - list.get_v_scroll_bar().value
			if y > 8.0 and y < list.size.y - 8.0:
				await click_at(list.global_position + Vector2(r.get_center().x if list.max_columns > 1 else minf(r.get_center().x, list.size.x * 0.5), y), true)
				return true
			var wheel := MOUSE_BUTTON_WHEEL_DOWN if y > 0.0 else MOUSE_BUTTON_WHEEL_UP
			mouse(wheel, true, list.get_global_rect().get_center())
			mouse(wheel, false, list.get_global_rect().get_center())
			await wait(2)
		say("!! 휠로 닿지 않음: %s" % want)
	return false


## 기술 나무에서 이 연구를 두 번 누른다.
func pick_tech(id: String) -> bool:
	var b: Button = hud._research_list.button_of(id)
	if b == null:
		return false
	hud._research_list.show_node(id)
	await wait(2)
	await click_at(b.get_global_rect().get_center(), true)
	return true


# ---------------------------------------------------------------- 보고 걷기

## 한 번에 이 점을 바라보게 마우스를 움직인다.
func look(at: Vector3) -> void:
	var d := at - p.get_eye_position()
	var yaw := wrapf(atan2(-d.x, -d.z) - p.rotation.y, -PI, PI)
	var pitch := atan2(d.y, Vector2(d.x, d.z).length()) - p.head.rotation.x
	move_mouse(Vector2(-yaw, -pitch) / p.mouse_sensitivity / maxf(0.01, p.sight.look_scale()))


## 앞을 막은 닫힌 문을 바라보고 연다.
func _open_door() -> bool:
	for q: StructurePiece in bs.pieces.values():
		if q.type == "door" and not q.is_open and q.global_position.distance_to(p.global_position) < 3.2:
			release_all()
			return await interact_with(q, q.global_position + Vector3.UP * 1.0)
	return false


func flat(a: Vector3) -> float:
	return Vector2(a.x - p.global_position.x, a.z - p.global_position.z).length()


## 길찾기. 게임을 실제보다 빨리 돌리면 새 청크의 길이 늦게 이어지므로, 가까운데 끊겨 있으면 잠깐(실제 시간) 기다렸다 다시 찾는다.
func _path(to: Vector3) -> PackedVector3Array:
	var out := PackedVector3Array()
	for k in 4:
		out = NavigationServer3D.map_get_path(p.get_world_3d().navigation_map, p.global_position, to, true)
		if flat(to) > 60.0 or (not out.is_empty() and Vector2(out[-1].x - to.x, out[-1].z - to.z).length() < 4.0) or _asked.has(Vector3i(to)):
			break
		release_all()
		var until_ms := Time.get_ticks_msec() + 600
		while Time.get_ticks_msec() < until_ms:
			await wait(2)
	_asked[Vector3i(to)] = true
	if skip.has("trace"):
		var near := NavigationServer3D.map_get_closest_point(p.get_world_3d().navigation_map, p.global_position)
		print("길: 나 %s 바닥 %s → %s : %s" % [p.global_position.snappedf(0.1), near.snappedf(0.1), to.round(), Array(out).slice(0, 5).map(func(v: Vector3) -> Vector3: return v.snappedf(0.1))])
	return out


func go(to: Vector3, reach := 1.8, limit := 240.0) -> bool:
	var spent := 0.0
	var best := INF
	var stuck := 0.0
	var path := PackedVector3Array()
	var i := 1
	var again := 0.0
	while spent < limit and not p.stats.dead:
		if flat(to) <= reach:
			release_all()
			await wait(8)
			return true
		if not p.water.swimming and _threat(8.0) != null:  # 헤엄칠 때는 갈 길을 간다
			release_all()
			await fight()
			again = 0.0
		again -= 0.1
		if again <= 0.0:
			again = 3.0
			path = await _path(to)
			i = 1
		while i < path.size() - 1 and flat(path[i]) < 0.6:
			i += 1
		var wp := path[i] if i < path.size() else to
		if i >= path.size() - 1 and flat(wp) < 1.5 and flat(to) > reach + 3.0:  # 길이 물가에서 끝났으면 곧장 헤엄쳐 건넌다
			wp = to
		if p.water.swimming and stuck < 3.0:  # 물속에는 길이 없다: 곧장 헤엄친다
			wp = to
		look(Vector3(wp.x, p.get_eye_position().y - 0.25, wp.z))
		hold("move_forward", true)
		hold("sprint", p.stats.stamina > (15.0 if p.is_sprinting else 60.0) and flat(to) > 10.0)
		await wait(6)
		spent += 0.1
		if flat(to) < best - 0.3:
			best = flat(to)
			stuck = 0.0
		else:
			stuck += 0.1
			if stuck > 0.6 and fmod(stuck, 1.0) < 0.11 and await _open_door():
				again = 0.0
			if stuck > 2.0 and fmod(stuck, 2.0) < 0.11:
				await act("jump")
			if stuck > 3.0 and fmod(stuck, 3.0) < 0.11:  # 옆으로 비켜 돌아간다
				var side := "move_left" if fmod(stuck, 6.0) < 1.0 else "move_right"
				hold("move_forward", false)
				var wall: StructurePiece = null
				for q: StructurePiece in bs.pieces.values():
					if q.global_position.distance_to(p.global_position) < 2.6 and (wall == null or flat(q.global_position) < flat(wall.global_position)) and StructureDB.piece_class(q.type) == "wall":
						wall = q
				if wall != null:  # 벽에 바짝 붙으면 길의 시작이 벽 너머로 잡히므로 먼저 벽에서 물러난다
					var out := p.global_position - wall.global_position
					var n := wall.global_basis.z * signf(out.dot(wall.global_basis.z))
					look(p.get_eye_position() + n * 5.0)
					hold("move_forward", true)
					await wait(40)
					hold("move_forward", false)
				hold("move_back", wall == null)
				await wait(30)
				hold("move_back", false)
				hold(side, true)
				await wait(110)
				hold(side, false)
				again = 0.0
			if stuck > 12.0:
				say("!! 길 막힘: %s까지 %.1fm" % [Vector3i(to), flat(to)])
				await shot("path_stuck")
				break
	release_all()
	return false


## 가까이에서 나를 노리는 것들(다친 까닭을 적을 때).
func _attackers() -> String:
	var out: PackedStringArray = []
	if cm == null or not is_instance_valid(cm) or cm.get_parent() == null:
		return "?"
	for z: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
		if z.global_position.distance_to(p.global_position) < 12.0:
			out.append("%s %.0fm" % [z.type_id, z.global_position.distance_to(p.global_position)])
	for a in Animal.everyone:
		if a.state == Animal.State.HUNT and a.global_position.distance_to(p.global_position) < 12.0:
			out.append("%s %.0fm" % [a.type_id, a.global_position.distance_to(p.global_position)])
	return ", ".join(out)


func _threat(r: float) -> Creature:
	var best: Creature = null
	for z: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
		var d := z.global_position.distance_to(p.global_position)
		if d < r and z.state in [Zombie.State.CHASE, Zombie.State.ATTACK]:
			r = d
			best = z
	for a in Animal.everyone:
		var d := a.global_position.distance_to(p.global_position)
		if d < r and a.state == Animal.State.HUNT:
			r = d
			best = a
	return best


func fight() -> void:
	fights += 1
	if not ["fire_axe", "spear", "pipe", "wood_club"].any(func(id: String) -> bool: return p.inventory.count_item(id) > 0) and CraftingDB.has_inputs(p.inventory, "wood_club"):
		await craft("wood_club")
	await equip_best()
	var spent := 0.0
	while spent < 40.0 and not p.stats.dead:
		var foe := _threat(12.0)
		if foe == null:
			break
		look(foe.global_position + Vector3.UP * (1.1 if foe is Zombie else 0.5))
		var d := flat(foe.global_position)
		hold("move_forward", d > 1.6)
		hold("move_back", d < 1.0)
		if d < 2.0:
			await click()
		await wait(4)
		spent += 0.1
	release_all()
	if p.stats.bleeding or p.stats.health < 40:
		await _heal()


func _heal() -> void:
	for id: String in ["bandage", "first_aid_kit"]:
		if p.inventory.count_item(id) > 0:
			await use_item(id)
			return
	if p.inventory.count_item("cloth") >= 5:
		await craft("bandage")
		await use_item("bandage")


func equip_best() -> void:
	for id: String in ["fire_axe", "spear", "pipe", "wood_club", "stone_axe", "knife"]:
		if p.inventory.count_item(id) > 0:
			await equip(id)
			return


## 빠른 칸에 있으면 숫자 키, 아니면 인벤토리 창에서 더블클릭.
func use_item(id: String) -> void:
	var slot := p.inventory.first_slot_of(id)
	if slot < 0:
		return
	if slot < Inventory.HOTBAR_SLOTS:
		await press(KEY_1 + slot)
		return
	await act("toggle_inventory")
	await pick_row(hud.bag.inv_list, func(i: int) -> bool: return i == slot)
	await act("toggle_inventory")


func equip(id: String) -> void:
	if p.equipped_id != id:
		await use_item(id)
		await wait(20)
		if p.equipped_id != id:
			say("!! 못 듦: " + id)


func _care() -> void:
	if hud.inventory_open or hud.crafting_open or hud.machine_open:
		say("!! 창이 열린 채였음")
		await act("release_mouse")
	if p.stats.dead:
		await shot("dead")
		await act("respawn")
		await wait(60)
	if p.stats.bleeding:
		await _heal()
	if p.stats.hunger < 50.0:
		for id: String in ["cooked_meat", "canned_food", "energy_bar", "berries"]:
			if p.inventory.count_item(id) > 0:
				await use_item(id)
				break
	if p.stats.thirst < 50.0 and p.inventory.count_item("water_bottle") > 0:
		await use_item("water_bottle")


# ---------------------------------------------------------------- 할 일

## 바라보고 E(나무·바위는 공격 버튼으로 때림). 안내 문구가 떴을 때만 true.
func interact_with(n: Node3D, at := Vector3.INF) -> bool:
	for k in 8:
		if not is_instance_valid(n):
			return false
		var c: Vector3 = at if at != Vector3.INF else n.global_position + Vector3.UP * [0.5, 0.9, 0.3, 1.2, 0.15, 1.6, 0.7, 0.05][k]
		look(c)
		await wait(4)
		if p.get_focused() == n:
			if n is ResourceNode and (n as ResourceNode).is_strike():
				await click()
			else:
				await act("interact")
			return true
	return false


func gather(item: String, count: int) -> void:
	var misses := 0
	while p.inventory.count_item(item) < count and misses < 8 and not p.stats.dead:
		await _care()
		var node := _near_node(item)
		if node == null:
			say("!! 가까이에 없음: " + item)
			await _roam()
			misses += 1
			continue
		var kind := node.kind
		var nid := node.node_id
		var there := await go(node.global_position, 1.9)
		if not is_instance_valid(node):  # 멀어져 땅과 함께 사라짐
			continue
		if not there:
			skip[nid] = true
			misses += 1
			continue
		var tool := "stone_axe" if kind == "tree" else "stone_pickaxe"
		if p.inventory.count_item(tool) > 0 and kind in ["tree", "rock", "iron", "sulfur"]:
			await equip(tool)
		var before := p.inventory.count_item(item)
		var dry := 0
		while is_instance_valid(node) and node.can_interact() and p.inventory.count_item(item) < count and dry < 6 and not p.stats.dead:
			var had := p.inventory.count_item(item)
			if node.weak_active:
				await interact_with(node, node.to_global(node.weak_pos))
			else:
				await interact_with(node)
			await wait(int(float(p.arms.get_weapon_stats()["cooldown"]) * 60.0) - 3)
			await settle()
			if p.inventory.count_item(item) == had:
				dry += 1
				await wait(60)
			if _threat(7.0) != null:
				await fight()
				break
		if p.inventory.count_item(item) == before:
			say("!! 못 캠: %s %s, 바라본 것 %s, 안내 '%s'" % [kind, node, p.get_focused(), hud.get_prompt_text()])
			await shot("cannot_harvest")
			skip[node.node_id] = true
			misses += 1


func _near_node(item: String) -> ResourceNode:
	var best: ResourceNode = null
	var bd := INF
	for n in get_tree().get_nodes_in_group("resource_nodes"):
		var r := n as ResourceNode
		if r.item_id != item or not r.can_interact() or skip.has(r.node_id) or not HarvestDB.can_harvest(r.kind, "stone_pickaxe" if p.inventory.count_item("stone_pickaxe") > 0 else ""):
			continue
		var d := flat(r.global_position)
		if d < bd:
			bd = d
			best = r
	return best


func _roam() -> void:
	var a := randf() * TAU
	await go(p.global_position + Vector3(cos(a), 0, sin(a)) * 60.0, 6.0, 60.0)


func craft(recipe: String) -> bool:
	await act("toggle_crafting")
	var before := p.inventory.count_item(recipe)
	var ok := await pick_row(hud._craft_list, recipe)
	await settle()
	await act("toggle_crafting")
	if not ok or p.inventory.count_item(recipe) <= before:
		say("!! 제작 실패: " + recipe)
		return false
	return true


## want가 나올 수 있는 종류의 상자인지(플레이어가 상자 이름을 보고 고르듯).
func _may_hold(kind: String, want: String) -> bool:
	if want.is_empty():
		return true
	var d: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://data/loot.json"))
	var table: Dictionary = d["tables"].get(d["containers"].get(kind, {}).get("table", ""), {})
	return table.get("items", table.get("entries", [])).any(func(e: Dictionary) -> bool: return e["item"] == want)


func loot_until(done: Callable, tries := 10, want := "") -> void:
	var kinds := {}
	for k in tries:
		if done.call() or p.stats.dead:
			return
		await _care()
		var best: LootContainer = null
		var bd := INF
		for n in get_tree().get_nodes_in_group("loot_containers"):
			var c := n as LootContainer
			if c.searched or skip.has(c.node_id) or not c.can_interact():
				continue
			if not kinds.has(c.kind):
				kinds[c.kind] = _may_hold(c.kind, want)
			if not kinds[c.kind] or c.global_position.y < p.global_position.y - 6.0:
				continue
			if flat(c.global_position) < bd:
				bd = flat(c.global_position)
				best = c
		if best == null:
			await _roam()
			continue
		say("상자로: %s %.0fm" % [best.kind, bd])
		var id := best.node_id
		var there := await go(best.global_position, 1.9 + maxf(best.size.x, best.size.z) * 0.3)
		if not is_instance_valid(best):  # 멀어져 땅과 함께 사라짐
			skip[id] = true
			continue
		if not there or not await interact_with(best, best.global_transform * Vector3(0, best.size.y * 0.5, 0)):
			say("!! 상자에 못 닿음: %s @%s, 안내 '%s'" % [best.kind, Vector3i(best.global_position), hud.get_prompt_text()])
			await shot("loot_fail")
		skip[id] = true
		await wait(20)


func need(c: Dictionary) -> void:
	for item: String in c:
		if p.inventory.count_item(item) >= int(c[item]):
			continue
		if item in ["wood", "stone", "scrap_metal", "berries"]:
			await gather(item, int(c[item]))
		elif item == "metal_plate" and not machines("furnace").is_empty():
			await smelt(int(c[item]))
		else:
			await loot_until(func() -> bool: return p.inventory.count_item(item) >= int(c[item]), 14, item)


func do_wood() -> void:
	await gather("wood", 5)


func do_stone() -> void:
	await gather("stone", 3)


func do_axe() -> void:
	await need({"wood": 4, "stone": 3})
	await act("toggle_crafting")
	await shot("crafting")
	await act("toggle_crafting")
	await craft("stone_axe")


func do_equip() -> void:
	await equip("stone_axe")


func do_plan() -> void:
	await need({"wood": 5})
	await craft("building_plan")


func do_loot() -> void:
	await loot_until(func() -> bool: return p.objectives.current()["id"] != "loot")


## 원형 메뉴에서 고른다: 목록(T) 맞추기 → 우클릭 → 마우스로 가리키기 → 좌클릭.
func choose_piece(type: String) -> bool:
	if p.build.mode != BuildMode.Mode.PLAN:
		await act("toggle_build")
		await wait(10)
	for k in 3:
		if type in p.build.menu_list():
			break
		await act("build_category")
	await click(MOUSE_BUTTON_RIGHT)
	await wait(5)
	var m := p.build.menu
	var i := m.find(type)
	if not m.is_open() or i < 0:
		say("!! 메뉴에 없음: " + type)
		return false
	move_mouse(Vector2.from_angle(i * TAU / m.items.size() - PI * 0.5) * 214.0 * m.scale_factor())
	await wait(5)
	if not DirAccess.dir_exists_absolute(out_dir + "/x") and not skip.has("menu_" + type):
		skip["menu_" + type] = true
		await shot("menu_" + type)
	await click()
	await wait(5)
	if m.is_open():
		say("!! 고를 수 없음: %s (%s)" % [type, m.center_text().replace("\n", " / ")])
		await click(MOUSE_BUTTON_RIGHT)
		return false
	return p.build.selected_type() == type


func cost_of(type: String) -> Dictionary:
	return StructureDB.cost(type, StructureDB.first_tier(type))


## at을 바라보고 놓는다. 놓였으면 true.
func place(type: String, at: Vector3, stand := Vector3.INF) -> bool:
	await need(cost_of(type))
	if base != Vector3.INF and flat(base) > 12.0:
		await go(base + Vector3(0, 0, 4.5), 1.0)
	if stand != Vector3.INF:
		await go(stand, 0.5, 20.0)
	if not await choose_piece(type):
		return false
	var before := bs.pieces.size()
	look(at)
	await wait(6)
	if not p.build.last_eval.get("ok", false):
		say("놓을 수 없음 %s: %s" % [type, p.build.last_eval.get("reason", "")])
		return false
	await click()
	await settle()
	var ok := bs.pieces.size() > before
	if not ok:
		say("!! 놓기 실패: %s | %s" % [type, " / ".join(p.build.status_lines())])
	return ok


## 둘레를 돌며 놓을 자리를 찾는다.
func place_near(type: String, dist := 2.6) -> bool:
	return await _place_near(type, dist, true) or await _place_near(type, dist, false)


func _place_near(type: String, dist: float, airy: bool) -> bool:
	await need(cost_of(type))
	for spot: Vector2 in ([Vector2(0, 5.0), Vector2(6.5, 5.5), Vector2(-6.5, 5.5), Vector2(0, 9.0)] if base != Vector3.INF else [Vector2.ZERO]):
		if base != Vector3.INF and not await go(base + Vector3(spot.x, 0, spot.y), 1.0, 30.0):
			continue
		if not await choose_piece(type):
			return false
		for k in 24:
			var a := TAU * k / 24.0
			var at := p.global_position + Vector3(cos(a), 0, sin(a)) * dist
			if airy and base != Vector3.INF and _crowded(at):
				continue
			look(at)
			await wait(4)
			if p.build.last_eval.get("ok", false):
				var before := bs.pieces.size()
				await click()
				await settle()
				if bs.pieces.size() > before:
					return true
	say("!! 둘레에 놓을 자리 없음: %s (%s)" % [type, p.build.last_eval.get("reason", "")])
	await shot("no_room_" + type)
	return false


## 문 앞이거나 다른 것과 붙어 지나다닐 틈이 없어지는 자리.
func _crowded(at: Vector3) -> bool:
	return bs.pieces.values().any(func(q: StructurePiece) -> bool:
		return Vector2(q.global_position.x - at.x, q.global_position.z - at.z).length() < (3.2 if q.type == "doorway" else 2.7 if q.is_machine() else 0.0))


func do_workbench() -> void:
	await need({"wood": 20, "stone": 10})
	await place_near("workbench")


func go_bench() -> bool:
	var q := _bench()
	return q != null and await go(q.global_position, 2.4)


## 가장 가까운 작업대(함께 하면 둘일 수 있다).
func _bench() -> StructurePiece:
	var best: StructurePiece = null
	for q: StructurePiece in bs.pieces.values():
		if MachineDB.bench_level(q.type) > 0 and (best == null or q.global_position.distance_to(p.global_position) < best.global_position.distance_to(p.global_position)):
			best = q
	return best


func research(id: String) -> bool:
	if p.tech.unlocked.has(id):
		return true
	for r: String in TechDB.get_tech(id).get("requires", []):
		if not await research(r):
			return false
	await need(TechDB.get_tech(id)["cost"])
	await go_bench()
	if p.build.active:
		await act("toggle_build")
	var bench := _bench()
	if bench == null or not await interact_with(bench):
		say("!! 작업대를 바라볼 수 없음")
		return false
	await wait(6)
	if not hud.crafting_open:
		say("!! 작업대 E로 창이 안 열림")
		return false
	if not skip.has("research_shot"):
		skip["research_shot"] = true
		await shot("research")
	await pick_tech(id)
	await settle()
	await act("toggle_crafting")
	if not p.tech.unlocked.has(id):
		say("!! 연구 실패: " + id)
	return p.tech.unlocked.has(id)


func do_research() -> void:
	await research("fire")


func do_campfire() -> void:
	if await research("fire"):
		await place_near("campfire", 2.4)


## 3×3m 토대 하나에 벽 셋과 문틀, 지붕.
func do_shelter() -> void:
	if p.inventory.count_item("stone_pickaxe") == 0:
		await need({"wood": 5, "stone": 5})
		await craft("stone_pickaxe")
	await need({"wood": 45})
	await go_bench()
	if base == Vector3.INF:
		if not await choose_piece("foundation"):
			return
		for k in 24:
			var a := TAU * k / 24.0
			look(p.global_position + Vector3(cos(a), 0, sin(a)) * 4.0)
			await wait(4)
			if p.build.last_eval.get("ok", false):
				var before := bs.pieces.size()
				await click()
				await settle()
				if bs.pieces.size() > before:
					base = (bs.pieces.values().back() as StructurePiece).global_position
					break
		if base == Vector3.INF:
			say("!! 토대 놓을 자리 없음: " + str(p.build.last_eval.get("reason", "")))
			await shot("no_foundation")
			await _roam()
			return
		await shot("foundation")
	await go(base, 0.4, 30.0)
	await wall_side("wall", 0)


## 토대 가운데 서서 k번째 변을 바라보고 놓는다.
func wall_side(type: String, k: int) -> bool:
	await need(cost_of(type))
	if flat(base) > 0.6:
		await go(base, 0.4)
	var b: Basis = Basis.IDENTITY
	for q: StructurePiece in bs.pieces.values():
		if q.type == "foundation" and q.global_position.distance_to(base) < 0.5:
			b = q.global_basis
	var dir := b * Vector3(0, 0, -1).rotated(Vector3.UP, k * PI * 0.5)
	return await place(type, base + dir * 1.45 + Vector3.UP * 0.1)


func do_door() -> void:
	await need({"wood": 45})
	await wall_side("wall", 1)
	await wall_side("wall", 2)
	await wall_side("doorway", 3)
	await shot("inside_walls")
	await wall_side("door", 3)
	await ceiling()


## 벽을 바라보고 그 위에 천장을 얹는다.
func ceiling() -> void:
	for q: StructurePiece in bs.pieces.values():
		if q.type == "floor":
			return
	await need(cost_of("floor"))
	await go(base, 0.5)
	await choose_piece("floor")
	for up: float in [2.6, 2.0, 1.4]:
		for q: StructurePiece in bs.pieces.values():
			if q.type != "wall":
				continue
			look(q.global_position.lerp(base, 0.03) + Vector3.UP * up)
			await wait(6)
			var ev := p.build.last_eval
			if ev.get("ok", false) and flat(ev["xform"].origin) < 1.2:
				await click()
				await shot("ceiling")
				return
	say("!! 천장을 얹을 자리를 못 찾음: %s" % p.build.last_eval.get("reason", ""))
	await shot("no_ceiling")


func inside(type: String, off: Vector3) -> bool:
	await need(cost_of(type))
	if flat(base) > 1.2:
		await go(base, 0.5)
	if await place(type, base + off):
		return true
	return await place_near(type)


func do_storage() -> void:
	await inside("storage", Vector3(1.0, 0.1, 0.0))


func do_bed() -> void:
	await inside("bed", Vector3(-0.8, 0.1, 0.0))


## 저장 → 딴짓 → 불러오기 → 시작 메뉴 → 이어하기. 그때마다 상태가 저장한 때와 같은지 본다.
func check_save() -> void:
	if p.build.active:
		await act("toggle_build")
	var want := _digest()
	await act("quick_save")
	await act("move_forward")
	hold("move_forward", true)
	await wait(90)
	release_all()
	await act("quick_load")
	await wait(30)
	_compare("빠른 불러오기", want)
	await act("release_mouse")
	await wait(5)
	await shot("pause")
	await click_button("시작 메뉴로")
	await wait(5)
	await click_button("저장하지 않고 나가기")
	await wait(30)
	await shot("menu_again")
	await click_button("이어하기")
	await world_up()
	_bind()
	await wait(60)
	_compare("이어하기", want)
	await shot("continued")
	# 시작 메뉴로 나가 새 게임을 시작하면 처음부터여야 한다
	await act("release_mouse")
	await wait(5)
	await click_button("시작 메뉴로")
	await wait(5)
	await click_button("저장하지 않고 나가기")
	await wait(30)
	await click_button("새 게임")
	await wait(30)
	await shot("new_game_again")
	await click_button("시작")
	await world_up()
	_bind()
	await wait(60)
	say("새 게임 다시: %s" % JSON.stringify(_digest()))
	await shot("start_again")
	await act("release_mouse")
	await wait(5)
	await click_button("저장·불러오기")
	await wait(5)
	await shot("saves")
	await click_button("불러오기")
	await wait(5)
	await click_button("불러오기", _box())
	await wait(5)
	await world_up()
	_bind()
	_compare("새 게임에서 불러오기", want)


## 목표를 이룰 때마다 빠른 저장하고 저장 폴더를 out_dir/save_목표id로 베껴 둔다(뒤쪽을 이어서 다시 볼 때 play.sh의 FROM=).
func keep_save(id: String) -> void:
	await act("quick_save")
	await wait(20)
	var to := "%s/save_%s" % [out_dir, id]
	DirAccess.make_dir_recursive_absolute(to)
	for f in DirAccess.get_files_at("user://saves"):
		DirAccess.copy_absolute(ProjectSettings.globalize_path("user://saves/" + f), to + "/" + f)


func _digest() -> Dictionary:
	var kinds := {}
	for q: StructurePiece in bs.pieces.values():
		kinds[q.type + ":" + q.tier] = int(kinds.get(q.type + ":" + q.tier, 0)) + 1
	return {"pos": Vector3i((p.global_position * 2.0).round()), "items": JSON.stringify(p.inventory.to_dict()), "equipped": p.equipped_id, "pieces": kinds, "goal": p.objectives.current().get("id", ""),
		"tech": p.tech.unlocked.keys() if p.tech.unlocked is Dictionary else p.tech.unlocked, "day": WorldTime.day, "hour": snappedf(WorldTime.hour, 0.1), "weather": WorldTime.weather, "hp": roundi(p.stats.health), "gear": p.gear.to_dict(), "home_bed": p.waking.home_bed}


func _compare(what: String, want: Dictionary) -> void:
	var now := _digest()
	var bad := 0
	for k: String in want:
		if str(now[k]) != str(want[k]) and not (k == "hour" and absf(now[k] - want[k]) < 0.11 or k == "hp" and absi(now[k] - want[k]) < 3):
			bad += 1
			say("!! %s 뒤 다름 %s: %s → %s" % [what, k, str(want[k]).left(400), str(now[k]).left(400)])
	if bad == 0:
		say("%s: 저장한 때와 같음" % what)


func do_comfort() -> void:
	await ceiling()
	await research("furnishing")
	for t: String in ["chair", "table", "planter", "rug", "lantern", "shelf"]:
		if p.stats.dead or p.objectives.current().get("id", "") != "comfort":
			return
		await inside(t, Vector3(0.9, 0.1, 1.0))


func do_furnace() -> void:
	if await research("mining"):
		await place_near("furnace")


## 부품을 강화할 때 설 자리(뒤에 덧지은 칸은 그 앞에 선다).
func upgrade_spot(_q: StructurePiece) -> Vector3:
	return base


func upgrade(tier: String, count: int) -> void:
	if p.inventory.count_item("hammer") == 0:
		await need({"wood": 8, "stone": 2})
		await craft("hammer")
	for x: Variant in bs.pieces.values():
		if not is_instance_valid(x):  # 그사이 부서짐
			continue
		var q := x as StructurePiece
		if p.stats.dead or not StructureDB.higher_tiers(q.type, q.tier).has(tier) or q.is_machine() or q.type == "door":
			continue
		if p.objectives.current().get("kind", "") != "tier":
			return
		await need(StructureDB.cost(q.type, tier))
		if not is_instance_valid(q):
			continue
		await go(base if q.global_position.distance_to(base) < 4.0 else upgrade_spot(q), 0.6)
		if p.build.mode != BuildMode.Mode.HAMMER:
			await act("toggle_hammer")
			await wait(10)
		if not is_instance_valid(q):
			continue
		look(q.global_position + (Vector3.UP * (2.75 if q.type == "doorway" else 0.8) if StructureDB.piece_class(q.type) == "wall" else Vector3.ZERO))
		await wait(5)
		if StructureDB.piece_class(q.type) == "foundation":  # 양탄자나 가구에 덮였으면 드러난 모서리를 본다
			for c: Vector2 in [Vector2(1.3, 1.3), Vector2(-1.3, 1.3), Vector2(1.3, -1.3), Vector2(-1.3, -1.3), Vector2(0, 1.3), Vector2(0, -1.3), Vector2(1.3, 0), Vector2(-1.3, 0)]:
				if p.build.target_piece == q or not is_instance_valid(q):
					break
				look(q.global_transform * Vector3(c.x, 0, c.y))
				await wait(5)
		if p.build.target_piece != q:
			say("망치가 다른 것을 봄: %s 대신 %s" % [q.type, p.build.target_piece])
			continue
		await click(MOUSE_BUTTON_RIGHT)
		await wait(4)
		var m := p.build.menu
		var i := m.find("tier:" + tier)
		if i < 0:
			say("!! 망치 메뉴에 없음: " + tier)
			continue
		move_mouse(Vector2.from_angle(i * TAU / m.items.size() - PI * 0.5) * 214.0 * m.scale_factor())
		await wait(3)
		if not skip.has("hammer_shot"):
			skip["hammer_shot"] = true
			await shot("hammer_menu")
		await click()
		await wait(8)
		if q.tier != tier:
			say("!! 강화 안 됨: %s %s" % [q.type, q.tier])


func do_stone_base() -> void:
	if await research("fortify"):
		await upgrade("stone", 8)


func do_garden() -> void:
	if await research("farming"):
		await place_near("garden", 3.0)


func do_places() -> void:
	var ps := PlaceSystem.find(get_tree())
	var here := Vector2(p.global_position.x, p.global_position.z)
	var best := {}
	for f: Dictionary in cm.gen.atlas.places():
		if skip.has(f["id"]) or ps.known.get(f["id"], 0) == PlaceSystem.FOUND:
			continue
		if best.is_empty() or here.distance_to(f["center"]) < here.distance_to(best["center"]):
			best = f
	say("볼거리로: %s %.0fm" % [best["kind"], here.distance_to(best["center"])])
	var n := ps.found_count()
	await go(Vector3(best["center"].x, cm.gen.height(best["center"].x, best["center"].y), best["center"].y), 8.0, 400.0)
	skip[best["id"]] = true
	await shot("place_%s%s" % [best["kind"], "" if ps.found_count() > n else "_not_found"])


func machines(type: String) -> Array:
	return bs.pieces.values().filter(func(q: StructurePiece) -> bool: return q.type == type)


## 기계 앞으로 가서 E로 창을 연다.
func open_panel(type: String) -> bool:
	for q: StructurePiece in machines(type):
		await _care()
		if p.build.active:
			await act("toggle_build")
		await go(q.global_position, 2.2)
		if await interact_with(q):
			await wait(6)
		if hud.machine_open:
			return true
	say("!! 창을 못 엶: " + type)
	await shot("no_panel_" + type)
	return false


## 열린 기계 창에서 kind·물건이 맞는 줄을 두 번 눌러 쓴다.
func panel_do(kind: String, item: String) -> bool:
	if hud.desk.storage_panel.visible:  # 보관함 창은 목록 둘과 단추
		if kind == "insert_all":
			return await click_button("모두 넣기")
		var list: ItemList = hud.desk.storage_panel.store_list if kind == "take" else hud.desk.storage_panel.bag_list
		for i in list.item_count:
			if list.get_item_metadata(i) == item:
				await pick_row(list, item)
				await wait(4)
				return true
		return false
	for i in hud.desk._mach_actions.size():
		var a: Dictionary = hud.desk._mach_actions[i]
		if a.get("kind", "") == kind and item in [a.get("item", ""), a.get("recipe", "")]:
			hud.desk._mach_list.ensure_current_is_visible()
			await pick_row(hud.desk._mach_list, func(j: int) -> bool: return j == i)
			await wait(4)
			return true
	return false


## 광석을 캐서 화로에 넣고 다 녹을 때까지 기다렸다 꺼낸다.
func smelt(count: int) -> void:
	var left := count - p.inventory.count_item("metal_plate")
	var ore := int(CraftingDB.get_recipe("smelt_iron")["inputs"]["iron_ore"]) * left
	await gather("iron_ore", ore)
	await gather("wood", 20)
	if p.stats.dead or not await open_panel("furnace"):
		return
	await panel_do("recipe", "smelt_iron")
	await panel_do("insert", "wood")
	await panel_do("insert", "iron_ore")
	await shot("furnace_panel")
	say("화로: " + " / ".join(hud.desk.get_machine_lines()) + " | " + hud.desk._mach_info.text.replace("\n", " | "))
	await press(KEY_ESCAPE)
	await wait(4)
	for k in 40:
		await wait(300)
		if _threat(7.0) != null:
			await fight()
		if p.stats.dead or not await open_panel("furnace"):
			return
		await panel_do("take", "metal_plate")
		await press(KEY_ESCAPE)
		if p.inventory.count_item("metal_plate") >= count:
			return
	say("!! 다 녹이지 못함: %d/%d" % [p.inventory.count_item("metal_plate"), count])


## 가방이 거의 차면 당장 안 쓰는 것을 보관함에 넣는다.
func stash() -> void:
	var used := p.inventory.slots.filter(func(x: Variant) -> bool: return x != null and not (x as Dictionary).is_empty())
	if used.size() < 19 or machines("storage").is_empty() or not await open_panel("storage"):
		return
	await shot("storage_before")
	await panel_do("insert_all", "")
	for item: String in ["gear", "metal_plate", "iron_ore", "wood", "stone", "cloth", "scrap_metal", "hammer", "circuit", "copper_wire", "steel", "charcoal", "radio_parts", "ammo"]:
		await panel_do("take", item)
	await shot("storage_after")
	await press(KEY_ESCAPE)
	await wait(4)


## 밤이면 침대에서 아침까지 잔다(잘 수 없으면 까닭이 알림으로 남는다).
func sleep_night() -> void:
	if not WorldTime.is_night() or machines("bed").is_empty():
		return
	var bed: StructurePiece = p.waking.home_bed_piece()  # 다른 침대에는 함께 사는 사람이 잔다
	if p.build.active:
		await act("toggle_build")
	var from := WorldTime.format_clock()
	await go(bed.global_position, 1.4, 60.0)
	var ok := await interact_with(bed)
	if not ok:
		say("!! 침대를 쓸 수 없음, 바라본 것 %s, 침대 %s 나 %s" % [p.get_focused(), bed.global_position, p.global_position])
		await shot("bed_fail")
		return
	await wait(20)
	await shot("sleeping")
	await wait(500)
	say("잠: %s → %s" % [from, WorldTime.format_clock()])


func do_bench2() -> void:
	await need({"gear": 4, "wood": 30, "metal_plate": 10})
	await go_bench()
	for q: StructurePiece in machines("workbench"):
		if not await interact_with(q):
			say("!! 작업대를 바라볼 수 없음")
			return
	await wait(6)
	await shot("bench_row")
	await pick_tech(CraftPanel.GROW_BENCH)
	await wait(6)
	await act("toggle_crafting")


func do_gears() -> void:
	await loot_until(func() -> bool: return p.inventory.count_item("gear") >= 4, 25, "gear")
