## 화면 UI: 조준점, 상호작용 안내, 알림, 인벤토리 창, 조작법, 디버그(FPS 등).
## 코드로 구성해 씬 파일 없이도 동작한다. 게임 로직은 없고 EventBus 신호만 받는다.
extends CanvasLayer

const NOTIFY_SECONDS := 3.0

var debug_visible := true
var inventory_open := false

var _prompt: Label
var _notify_box: VBoxContainer
var _inv_panel: PanelContainer
var _inv_list: ItemList
var _debug: Label
var _help: Label
var _last_inventory: Inventory


func _ready() -> void:
	layer = 10
	_build()
	EventBus.interaction_focus_changed.connect(_on_focus_changed)
	EventBus.notification.connect(show_notification)
	EventBus.inventory_changed.connect(_on_inventory_changed)
	if not DisplayServer.get_name() == "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _build() -> void:
	var root := Control.new()
	root.name = "Root"
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root)

	var cross := ColorRect.new()
	cross.name = "Crosshair"
	cross.color = Color(1, 1, 1, 0.85)
	cross.size = Vector2(4, 4)
	cross.set_anchors_preset(Control.PRESET_CENTER)
	cross.position = -cross.size / 2
	cross.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(cross)

	_prompt = _label(root, "Prompt", 20)
	_prompt.set_anchors_preset(Control.PRESET_CENTER)
	_prompt.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_prompt.size = Vector2(600, 30)
	_prompt.position = Vector2(-300, 36)

	_notify_box = VBoxContainer.new()
	_notify_box.name = "Notifications"
	_notify_box.position = Vector2(16, 16)
	_notify_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_notify_box)

	_help = _label(root, "Help", 15)
	_help.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_help.position = Vector2(16, -36)
	_help.text = "WASD 이동 · Shift 달리기 · Space 점프 · E 줍기 · Tab 인벤토리 · F5 저장 · F9 불러오기 · F3 정보 · Esc 마우스 해제"

	_debug = _label(root, "Debug", 15)
	_debug.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_debug.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_debug.size = Vector2(420, 120)
	_debug.position = Vector2(-436, 16)

	_inv_panel = PanelContainer.new()
	_inv_panel.name = "InventoryPanel"
	_inv_panel.set_anchors_preset(Control.PRESET_CENTER)
	_inv_panel.size = Vector2(440, 520)
	_inv_panel.position = -_inv_panel.size / 2
	_inv_panel.visible = false
	root.add_child(_inv_panel)
	var vb := VBoxContainer.new()
	_inv_panel.add_child(vb)
	var title := Label.new()
	title.text = "인벤토리  (Tab으로 닫기)"
	title.add_theme_font_size_override("font_size", 20)
	vb.add_child(title)
	_inv_list = ItemList.new()
	_inv_list.name = "Slots"
	_inv_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_inv_list.add_theme_font_size_override("font_size", 17)
	vb.add_child(_inv_list)


func _label(parent: Node, n: String, font_size: int) -> Label:
	var l := Label.new()
	l.name = n
	l.add_theme_font_size_override("font_size", font_size)
	l.add_theme_color_override("font_outline_color", Color.BLACK)
	l.add_theme_constant_override("outline_size", 4)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("toggle_inventory"):
		set_inventory_open(not inventory_open)
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_debug"):
		debug_visible = not debug_visible
		_debug.visible = debug_visible
	elif event.is_action_pressed("release_mouse"):
		if inventory_open:
			set_inventory_open(false)
		else:
			Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	elif event is InputEventMouseButton and event.pressed and not inventory_open:
		if Input.mouse_mode != Input.MOUSE_MODE_CAPTURED:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
			get_viewport().set_input_as_handled()


func set_inventory_open(open: bool) -> void:
	inventory_open = open
	_inv_panel.visible = open
	if open:
		_refresh_inventory()
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if open else Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(open)


func show_notification(text: String) -> void:
	var l := _label(_notify_box, "Note", 17)
	l.text = text
	var tw := create_tween()
	tw.tween_interval(NOTIFY_SECONDS)
	tw.tween_property(l, "modulate:a", 0.0, 0.5)
	tw.tween_callback(l.queue_free)
	while _notify_box.get_child_count() > 6:
		var old := _notify_box.get_child(0)
		_notify_box.remove_child(old)
		old.queue_free()


func get_prompt_text() -> String:
	return _prompt.text


func get_inventory_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _inv_list.item_count:
		out.append(_inv_list.get_item_text(i))
	return out


func _on_focus_changed(prompt: String) -> void:
	_prompt.text = prompt


func _on_inventory_changed(inv: Inventory) -> void:
	_last_inventory = inv
	if inventory_open:
		_refresh_inventory()


func _refresh_inventory() -> void:
	_inv_list.clear()
	if _last_inventory == null:
		var p := get_tree().get_first_node_in_group("player")
		if p != null:
			_last_inventory = p.inventory
	if _last_inventory == null:
		return
	for i in _last_inventory.slot_count:
		var s: Variant = _last_inventory.get_slot(i)
		if s == null:
			_inv_list.add_item("%2d.  -" % (i + 1))
		else:
			_inv_list.add_item("%2d.  %s  x%d" % [i + 1, ItemDB.get_display_name(s["id"]), s["count"]])
			_inv_list.set_item_custom_fg_color(i, ItemDB.get_color(s["id"]).lightened(0.35))


func _process(_delta: float) -> void:
	if not debug_visible:
		return
	var p := get_tree().get_first_node_in_group("player") as Node3D
	var pos := p.global_position if p != null else Vector3.ZERO
	_debug.text = "FPS %d\n렌더러 %s · %s\nGPU %s\n위치 %.1f, %.1f, %.1f\n네이티브 모듈 %s" % [
		Engine.get_frames_per_second(),
		RenderingServer.get_current_rendering_method(),
		RenderingServer.get_current_rendering_driver_name(),
		RenderingServer.get_video_adapter_name(),
		pos.x, pos.y, pos.z,
		NativeStatus.describe(),
	]
