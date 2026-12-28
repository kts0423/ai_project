## 지도 창(M): 섬 전체 지도에 내 위치·잠자리·내 건물을 표시한다. 열려 있는 동안에도 시간은 흐른다.
## 휠(패드 LB·RB)로 확대·축소하고, 끌어서(패드 오른쪽 스틱) 옮긴다.
class_name MapScreen
extends PanelContainer

const VIEW_PX := 588.0
const REFRESH_SEC := 0.25
const ZOOM_STEP := 1.25
const PIN_COLOR := Color("ff9ad5")
const PIN_GLYPH := "◆"
const PIN_PICK_PX := 14.0  # 표식에서 이만큼 안을 누르면 지운다
const PAD_PAN := 520.0  # 스틱을 끝까지 기울였을 때 초당 화소

var view := MapView.new()
var _title := Label.new()
var _keys := Label.new()  # 다루는 법
var _info := Label.new()
var _found := Label.new()  # 볼거리 발견 기록
var _camps := Label.new()  # 전진 기지의 살림
var _left := 0.0


func _init() -> void:
	name = "MapPanel"
	visible = false
	var back := StyleBoxFlat.new()  # 뒤의 풍경이 비치지 않게
	back.bg_color = Color(0.07, 0.08, 0.085, 0.97)
	back.set_content_margin_all(12)
	back.set_corner_radius_all(4)
	add_theme_stylebox_override("panel", back)
	var box := VBoxContainer.new()
	add_child(box)
	_title.name = "MapTitle"
	_title.add_theme_font_size_override("font_size", 18)
	_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_keys.add_theme_font_size_override("font_size", 13)
	_keys.add_theme_color_override("font_color", UiTheme.SOFT)
	_keys.size_flags_vertical = Control.SIZE_SHRINK_END
	var head := HBoxContainer.new()
	head.add_child(_title)
	head.add_child(_keys)
	box.add_child(head)
	view.custom_minimum_size = Vector2(VIEW_PX, VIEW_PX)
	view.mouse_filter = Control.MOUSE_FILTER_STOP
	view.gui_input.connect(_on_view_input)
	box.add_child(view)
	_info.add_theme_font_size_override("font_size", 14)
	_info.modulate = Color(0.85, 0.85, 0.85)
	box.add_child(_info)
	_found.name = "MapPlaces"
	_found.add_theme_font_size_override("font_size", 13)
	_found.modulate = Color(0.95, 0.86, 0.62)
	_found.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_found.custom_minimum_size.x = VIEW_PX
	box.add_child(_found)
	_camps.name = "MapOutposts"
	_camps.add_theme_font_size_override("font_size", 13)
	_camps.modulate = OutpostSystem.COLOR
	box.add_child(_camps)


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


## 이 월드에 지도가 있는가(섬 월드만).
func available() -> bool:
	var g := _gen()
	return g != null and g.island != null


func open() -> void:
	view.set_gen(_gen())
	visible = true
	var pl := Players.me()
	if pl != null:  # 확대해 둔 채로 다시 열면 내가 있는 곳부터
		view.focus = Vector2(pl.global_position.x, pl.global_position.z)
	refresh()


func _on_view_input(event: InputEvent) -> void:
	var mb := event as InputEventMouseButton
	if mb != null and mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
		if view.is_drawn():
			view.zoom_at(mb.position, ZOOM_STEP if mb.button_index == MOUSE_BUTTON_WHEEL_UP else 1.0 / ZOOM_STEP)
		view.accept_event()
	if mb != null and mb.pressed and mb.button_index == MOUSE_BUTTON_RIGHT and view.is_drawn():
		_toggle_pin(mb.position)
		view.accept_event()
	var mm := event as InputEventMouseMotion
	if mm != null and mm.button_mask & MOUSE_BUTTON_MASK_LEFT and view.is_drawn():
		view.pan(mm.relative)
		view.accept_event()


## 누른 자리에 표식을 찍는다. 있던 표식을 누르면 지운다.
func _toggle_pin(at: Vector2) -> void:
	var pl := Players.me()
	if pl == null:
		return
	Sfx.play_ui("ui_click")
	if pl.has_map_pin() and view.to_map(pl.map_pin).distance_to(at) <= PIN_PICK_PX:
		pl.map_pin = Vector2.INF
	else:
		pl.map_pin = view.to_world(at)
	refresh()


func _input(event: InputEvent) -> void:
	if not visible or not view.is_drawn() or not event is InputEventJoypadButton:
		return
	if event.is_action_pressed("interact"):  # 패드 X: 지도 가운데에 표식
		_toggle_pin(view.size * 0.5)
		get_viewport().set_input_as_handled()
	if event.is_action_pressed("build_next") or event.is_action_pressed("build_prev"):
		view.zoom_at(view.size * 0.5, ZOOM_STEP if event.is_action_pressed("build_next") else 1.0 / ZOOM_STEP)
		get_viewport().set_input_as_handled()


func refresh() -> void:
	_title.text = L.t("섬 지도")
	_keys.text = L.t("LB/RB 확대 · 오른쪽 스틱으로 이동 · X 가운데에 표식 · B 닫기") if InputSetup.on_pad else L.t("휠 확대 · 끌어서 이동 · 우클릭 표식 · %s·Esc 닫기") % InputSetup.first_key("toggle_map")
	var pl := Players.me()
	var list: Array = []
	var seen: Dictionary = {}
	for n in get_tree().get_nodes_in_group("structures"):
		var at := Vector2((n as Node3D).global_position.x, (n as Node3D).global_position.z)
		var k := Vector2i((at / 24.0).floor())
		if not seen.has(k):  # 가까이 모인 부품은 점 하나로
			seen[k] = true
			list.append({"pos": at, "color": Color(0.45, 0.85, 1.0), "size": 3.0})
	var places := PlaceSystem.find(get_tree())
	_found.visible = places != null and view.gen != null and not view.gen.atlas.places().is_empty()
	if _found.visible:
		list.append_array(places.map_markers(view.gen))
		_found.text = L.wrap_words(_found, places_text(places.tally(view.gen)), VIEW_PX)
	var stock := Restock.find(get_tree())
	if stock != null and view.gen != null:
		list.append_array(stock.map_markers(view.gen, places.known if places != null else {}))
	list.append_array(event_markers(get_tree()))
	var herd := AnimalSystem.find(get_tree())
	for at: Vector3 in herd.owned_horses() if herd != null else []:
		list.append({"pos": Vector2(at.x, at.z), "color": Color(0.95, 0.75, 0.4), "size": 4.0, "label": L.t("내 말")})
	var garage := VehicleSystem.find(get_tree())
	for at: Vector3 in garage.markers() if garage != null else []:
		list.append({"pos": Vector2(at.x, at.z), "color": Color(0.5, 0.75, 1.0), "size": 4.0, "label": L.t("내 차")})
	for at: Vector3 in garage.markers(true) if garage != null else []:
		list.append({"pos": Vector2(at.x, at.z), "color": Color(0.45, 0.95, 0.95), "size": 4.0, "label": L.t("내 배")})
	for at: Vector3 in garage.heli_markers() if garage != null else []:
		list.append({"pos": Vector2(at.x, at.z), "color": Color(1.0, 0.62, 0.35), "size": 4.0, "label": L.t("내 헬기")})
	var camps := OutpostSystem.find(get_tree())
	_camps.text = camps.map_text() if camps != null else ""
	_camps.visible = not _camps.text.is_empty()
	if camps != null:
		list.append_array(camps.map_markers())
	list.append_array(Net.motion.map_markers())
	list.append_array(SpotMark.map_markers(get_tree()))
	if pl != null:
		var home := Vector2(pl.waking.wake_point().x, pl.waking.wake_point().z)
		list.append({"pos": home, "color": Color(0.6, 1.0, 0.6), "size": 4.0, "label": L.t("되살아나는 곳")})
		var p := Vector2(pl.global_position.x, pl.global_position.z)
		if pl.has_map_pin():
			list.append({"pos": pl.map_pin, "color": PIN_COLOR, "size": 6.0, "glyph": PIN_GLYPH, "label": L.t("내 표식 %dm") % roundi(p.distance_to(pl.map_pin))})
		list.append({"pos": p, "color": Color(1.0, 0.35, 0.25), "size": 8.0, "yaw": pl.rotation.y})
		_info.text = L.t("현재 칸 %s · 지역 %s · 높이 %dm · 섬 시드 %d") % [view.cell_name(p), view.gen.area_name(p.x, p.y), roundi(pl.global_position.y - view.gen.island.sea), view.gen.seed_value]
	view.markers = list
	view.queue_redraw()


## 잠깐 있다 사라지는 것들의 지도 표시: 시설 사건, 보급품, 쓰러진 자리의 가방, 화물선.
static func event_markers(tree: SceneTree) -> Array:
	var out: Array = []
	for n: Node in [SiteEvents.find(tree), AirDrops.find(tree), DeathBags.find(tree), SeaSystem.find(tree)]:
		if n != null:
			out.append_array(n.map_markers())
	return out


## 같은 것들의 나침반 표시.
static func event_marks(tree: SceneTree, from: Vector2) -> Array:
	var out: Array = []
	for n: Node in [SiteEvents.find(tree), AirDrops.find(tree), DeathBags.find(tree), SeaSystem.find(tree)]:
		if n != null:
			out.append_array(n.compass_marks(from))
	return out


## 볼거리 기록 한 줄: 찾은 종류만 이름을 적고, 못 찾은 종류는 수만 알린다.
static func places_text(tally: Array) -> String:
	var found := 0
	var total := 0
	var unseen := 0
	var parts: PackedStringArray = []
	for e: Dictionary in tally:
		found += int(e["found"])
		total += int(e["total"])
		if int(e["found"]) > 0:
			parts.append("%s %d/%d" % [L.t(e["name"]), e["found"], e["total"]])
		elif int(e["total"]) > 0:
			unseen += 1
	var text := L.t("발견한 볼거리 %d/%d") % [found, total]
	if not parts.is_empty():
		text += "  ·  " + "  ·  ".join(parts)
	if unseen > 0:
		text += "  ·  " + L.t("아직 못 본 종류 %d") % unseen
	return text


func _process(delta: float) -> void:
	if not visible:
		return
	var stick := Input.get_vector("look_left", "look_right", "look_up", "look_down")
	if stick != Vector2.ZERO and view.is_drawn():
		view.pan(-stick * PAD_PAN * delta)
	_left -= delta
	if _left <= 0.0:
		_left = REFRESH_SEC
		refresh()
