## 함께 하는 동안의 채팅 칸(왼쪽 아래)과 위치 표시. 혼자일 때는 아무것도 보이지 않는다.
class_name HudTalk
extends VBoxContainer

const KEEP := 40
const SHOWN := 7  # 적고 있지 않을 때 보이는 줄 수
const STAY_SEC := 12.0
const FADE_SEC := 1.0
const WIDTH := 380.0
const MARK_REACH := 300.0

var hud: Hud
var typing := false
var edit := LineEdit.new()
var marks: Array[SpotMark] = []
var _log := VBoxContainer.new()
var _silent := UiTheme.title("방장에게서 소식이 없습니다. 기다리는 중…", 16)


func _init(h: Hud) -> void:
	hud = h
	name = "Talk"
	alignment = BoxContainer.ALIGNMENT_END
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_theme_constant_override("separation", 4)
	_silent.visible = false
	_silent.add_theme_color_override("font_color", UiTheme.BAD)
	_silent.add_theme_constant_override("outline_size", 5)
	add_child(_silent)
	_log.add_theme_constant_override("separation", 1)
	_log.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_log)
	edit.visible = false
	edit.max_length = NetWords.CHAT
	L.set_text(edit, "")
	edit.context_menu_enabled = false
	edit.text_submitted.connect(_send)
	edit.gui_input.connect(_on_edit_input)
	edit.focus_exited.connect(func() -> void:
		if typing:
			stop())
	add_child(edit)
	Net.talk.said.connect(show_line)
	Net.talk.marked.connect(show_mark)


## 처리했으면 true(HUD의 입력에서 부른다).
func take(event: InputEvent) -> bool:
	if Net.role == NetSession.Role.SOLO or typing:
		return false
	if event.is_action_pressed("chat"):
		start()
		return true
	if event.is_action_pressed("mark_spot"):
		return point_out()
	return false


func start() -> void:
	typing = true
	edit.visible = true
	edit.placeholder_text = L.t("모두에게 (Enter 보내기, Esc 닫기)")
	edit.text = ""
	edit.grab_focus()
	for l in _log.get_children():
		l.visible = true
	hud.update_ui_blocking()


func stop() -> void:
	typing = false
	edit.visible = false
	edit.release_focus()
	_tidy()
	hud.update_ui_blocking()


func _send(text: String) -> void:
	Net.talk.say(text)
	stop()


func _on_edit_input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse"):
		stop()
		get_viewport().set_input_as_handled()


func show_line(person: String, text: String, color: Color) -> void:
	var l := Label.new()
	l.text = L.wrap_words(l, "%s: %s" % [person, text], custom_minimum_size.x - 8.0)
	l.add_theme_font_size_override("font_size", 16)
	l.add_theme_color_override("font_color", color.lerp(Color.WHITE, 0.45))
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
	l.add_theme_constant_override("outline_size", 5)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	l.set_meta("left", STAY_SEC)
	_log.add_child(l)
	if _log.get_child_count() > KEEP:
		var old := _log.get_child(0)
		_log.remove_child(old)
		old.queue_free()
	_tidy()
	Sfx.play_ui("ui_click", -8.0)


## 적고 있지 않으면 최근 몇 줄만, 시간이 지나면 흐려진다.
func _tidy() -> void:
	var n := _log.get_child_count()
	for i in n:
		var l := _log.get_child(i) as Label
		var left := float(l.get_meta("left"))
		l.visible = (i >= n - SHOWN) and (typing or left > 0.0)
		l.modulate.a = 1.0 if typing else clampf(left / FADE_SEC, 0.0, 1.0)


func lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for l in _log.get_children():
		if l.visible:
			out.append((l as Label).text)
	return out


func _process(delta: float) -> void:
	for l in _log.get_children():
		l.set_meta("left", float(l.get_meta("left")) - delta)
	if _log.get_child_count() > 0 and not typing:
		_tidy()
	_silent.visible = Net.is_host_silent()
	visible = typing or not hud.is_covered()
	marks = marks.filter(func(m: Variant) -> bool: return is_instance_valid(m))


# ---------------------------------------------------------------- 위치 표시

## 바라보는 곳을 모두에게 표시한다.
func point_out() -> bool:
	var p := Players.me()
	if p == null or p.stats.dead or p.ui_blocking:
		return false
	var at := looked_spot(p)
	return at != Vector3.INF and Net.talk.mark(at)


## 바라보는 땅이나 물건의 자리. 하늘이면 INF.
static func looked_spot(p: Player) -> Vector3:
	var from := p.get_eye_position()
	var way := p.get_aim_direction()
	var hit := p.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, from + way * MARK_REACH, 1 | 2 | 8 | 16, [p.get_rid()]))
	if not hit.is_empty():
		return hit["position"]
	var g := p.water.gen_of(p)
	var t := 4.0
	while g != null and t < MARK_REACH:  # 먼 땅은 부딪힐 몸이 없으므로 높이로 찾는다
		var at := from + way * t
		var ground := maxf(g.height(at.x, at.z), g.water_level(at.x, at.z))
		if at.y < ground:
			return Vector3(at.x, ground, at.z)
		t += 4.0
	return Vector3.INF


## 한 사람에 하나씩: 새로 표시하면 앞의 것은 사라진다.
func show_mark(at: Vector3, person: String, color: Color) -> void:
	var world := get_tree().current_scene
	if world == null or Players.me() == null:
		return
	for m in marks:
		if is_instance_valid(m) and m.person == person:
			m.queue_free()
	marks = marks.filter(func(m: SpotMark) -> bool: return is_instance_valid(m) and not m.is_queued_for_deletion())
	var it := SpotMark.new(person, color)
	it.position = at
	world.add_child(it)
	marks.append(it)
	Sfx.play_ui("ui_click", -2.0)


## 나침반에 보일 것: 함께 하는 사람들과 위치 표시.
func compass_marks(at: Vector2) -> Array:
	var out := Net.motion.compass_marks(at)
	for m in marks:
		if is_instance_valid(m):
			out.append(PlaceSystem._mark(at, Vector2(m.position.x, m.position.z), SpotMark.GLYPH, m.color))
	return out
