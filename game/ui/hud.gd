## 화면 UI: 조준점, 상호작용 안내, 알림, 인벤토리 창, 조작법, 디버그(FPS 등).
## 코드로 구성해 씬 파일 없이도 동작한다. 게임 로직은 없고 EventBus 신호만 받는다.
extends CanvasLayer

const NOTIFY_SECONDS := 3.0
## 긴 알림은 더 오래 보인다: 이 글자 수를 넘으면 한 글자마다 늘어나는 초
const NOTIFY_SHORT_CHARS := 40
const NOTIFY_SECONDS_PER_CHAR := 0.05
const BRAKE_NOTICE_SEC := 3.0  # 열차가 역에 서려면 제동해야 할 때를 이만큼 먼저 알린다
const MACHINE_WIDTH := 600.0
const NOTIFY_WIDTH := 360.0
## 창들의 자리(화면 가운데에서). 1280×720보다 좁게 보이면(글자를 크게 했을 때) _fit_panels가 줄이고 옮긴다.
const CRAFT_RECT := Rect2(-460, -280, 880, 560)  # 오른쪽 끝은 생존 수치(오른쪽 아래)와 겹치지 않게
const TREE_RECT := Rect2(-628, -346, 1256, 692)
const MAP_RECT := Rect2(-306, -352, 612, 704)
const BAG_RECT := Rect2(-240, -258, 480, 516)
const GEAR_RECT := Rect2(-602, -258, 352, 516)
const SHOP_RECT := Rect2(-400, -270, 760, 540)
const SETTLER_RECT := Rect2(-320, -270, 640, 540)
const MACHINE_RECT := Rect2(-MACHINE_WIDTH * 0.5, -250, MACHINE_WIDTH, 500)
const EDGE := 8.0
const OBJECTIVE_WIDTH := 310.0
## 오른쪽 아래 묶음(얻은 물건 → 몸 상태 → 생존 수치)의 폭. 가운데 창들의 오른쪽 끝(x 1040)과 겹치지 않는다.
const STACK_WIDTH := 204.0
## 조작 안내 줄은 새 게임을 시작하고 이만큼(초)만 보인다. 그 뒤에는 설정의 키 설정에서 본다.
const HELP_SECONDS := 60.0

## F3 정보 표시. 개발 실행에서는 켜고 시작, 출시 빌드에서는 끄고 시작(F3으로 켬).
var debug_visible := true
var inventory_open := false
var crafting_open := false
var machine_open := false
var map_open := false
var map_screen := MapScreen.new()

var _prompt: Label
var _notify_box: VBoxContainer
var _inv_panel: PanelContainer
var _inv_list: ItemList
var _inv_detail: Label
var _use_button: Button
var _drop_button: Button
var _split_button: Button
var _parts_row := GunPartsRow.new()
var _dot := Panel.new()  # 붉은 점 조준기의 점
var _root: Control
var captions := SoundCaptions.new()
var _outside := Control.new()  # 가방 창 밖: 여기로 끌어다 놓으면 버린다
var gear_panel := GearPanel.new()
## 인벤토리 칸 그림(테두리 + 아이콘) 캐시: 아이템 id("" = 빈 칸) -> ImageTexture
var _slot_tex: Dictionary = {}
const INV_COLUMNS := 6
const SLOT_PX := 56
var _debug: Label
var _help: Label
var _last_inventory: Inventory
var _craft_panel := CraftPanel.new()
var _craft_list: ItemList = _craft_panel.recipes
var _research_list: TechTree = _craft_panel.research
var _bars: Dictionary = {}
var _bleed_label: Label
var _infection_label: Label
var _toxin_label: Label
var _filter_label: Label
var _mask_shown := -1.0
var _fatigue_label: Label
var _comfort_label: Label
var _meal_label: Label
var _fracture_label: Label
var _scope := ScopeView.new()
var _cross: ColorRect
var _vignette := ColorRect.new()
var compass := CompassBar.new()
var _stack: VBoxContainer
var _help_left := HELP_SECONDS
var _sleep_fade: ColorRect
var _equip_label: Label
var hotbar: Hotbar
var gains: GainFeed
var _objective_box: PanelContainer
var _objective_lines: Array[Label] = []  # 장 이름, 할 일, 하는 법
var _objective_text := ""  # 줄을 나누기 전 목표 글
var _death_overlay: ColorRect
var _death_info := Label.new()  ## 쓰러진 까닭과 지금까지의 기록
var _wake_box := VBoxContainer.new()  ## 일어날 곳 고르기(잠자리가 여러 곳일 때)
var _clock_label: Label
var _build_label: Label
var _ride_label: Label
var _fish_bar := FishingBar.new()
var _temp_label: Label
var _damage_flash: ColorRect
var hit_direction: HitDirection
var _mach_panel: PanelContainer
var _mach_title: Label
var _mach_info: Label
var _mach_list: ItemList
var _mach_piece: StructurePiece
## 거래 창과 지금 거래하는 상대(Survivor 또는 VendingMachine)
var shop_panel := ShopPanel.new()
var storage_panel := StoragePanel.new()
var settler_panel := SettlerPanel.new()
var _trunk: Vehicle  ## 짐칸을 연 차
var _settler: SettlerBody  ## 창을 연 기지 식구
var _shop: Node3D
var _zone_label: Label
var _mach_actions: Array = []
var _mach_refresh := 0.0
var _sub := ""  # 기계 창에서 연 목록(제작법, 맡길 기계 …). 첫 화면이면 ""
var _objective_refresh := 0.0
var _mach_opened_frame := -1
const BOSS_BAR_DISTANCE := 60.0
var _boss_box: VBoxContainer
var _boss_label: Label
var _boss_bar: ProgressBar


func _ready() -> void:
	layer = 10
	add_to_group("hud")
	_build()
	_refresh_panel_hints()
	EventBus.interaction_focus_changed.connect(_on_focus_changed)
	EventBus.notification.connect(show_notification)
	EventBus.harvested.connect(gains.add)
	EventBus.inventory_changed.connect(_on_inventory_changed)
	EventBus.player_damaged.connect(_on_player_damaged)
	EventBus.player_died.connect(func() -> void: _set_dead(true))
	EventBus.player_respawned.connect(func() -> void: _set_dead(false))
	EventBus.equipped_changed.connect(_on_equipped_changed)
	EventBus.gear_changed.connect(func(_g: WornGear) -> void: _refresh_gear())
	EventBus.ammo_changed.connect(func(_id: String) -> void: refresh_equip_label())
	EventBus.objective_changed.connect(refresh_objective)
	# 엔딩 화면 뒤로 안내 글이 비치지 않게 숨겼다가, 계속하면 다시 보인다
	EventBus.rescue_arrived.connect(func(_stats: Dictionary) -> void: visible = false)
	EventBus.ui_blocking_changed.connect(func(blocking: bool) -> void:
		if not blocking:
			visible = true)
	EventBus.machine_opened.connect(open_machine)
	EventBus.survivor_opened.connect(open_shop)
	EventBus.settler_opened.connect(open_settler)
	EventBus.game_loaded.connect(func(_slot: String, ok: bool) -> void:
		if ok:
			_help_left = 0.0)  # 이어서 하는 사람에게는 조작 안내를 되풀이하지 않는다
	EventBus.trunk_opened.connect(open_trunk)
	EventBus.player_slept.connect(_on_player_slept)
	Settings.language_changed.connect(_on_language_changed)
	if not DisplayServer.get_name() == "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _build() -> void:
	var root := Control.new()
	root.name = "Root"
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root)
	_root = root

	_outside.name = "OutsideDrop"
	_outside.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	_outside.visible = false
	root.add_child(_outside)
	_vignette.name = "Vignette"
	_vignette.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	_vignette.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var vm := ShaderMaterial.new()
	vm.shader = preload("res://game/ui/vignette.gdshader")
	_vignette.material = vm
	root.add_child(_vignette)
	_apply_vignette()
	Settings.changed.connect(_apply_vignette)
	root.add_child(_scope)

	var cross := ColorRect.new()
	_cross = cross
	cross.name = "Crosshair"
	cross.color = Color(1, 1, 1, 0.85)
	_place(cross, Vector2(0.5, 0.5), Rect2(-2, -2, 4, 4))
	cross.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(cross)
	_dot.name = "RedDot"
	var glow := StyleBoxFlat.new()
	glow.bg_color = Color(1.0, 0.16, 0.1)
	glow.set_corner_radius_all(3)
	glow.shadow_color = Color(1.0, 0.1, 0.05, 0.35)
	glow.shadow_size = 3
	_dot.add_theme_stylebox_override("panel", glow)
	_place(_dot, Vector2(0.5, 0.5), Rect2(-2.5, -2.5, 5, 5))
	_dot.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_dot.visible = false
	root.add_child(_dot)

	_prompt = _label(root, "Prompt", 20)
	_prompt.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_place(_prompt, Vector2(0.5, 0.5), Rect2(0, 36, 0, 32))
	_prompt.grow_horizontal = Control.GROW_DIRECTION_BOTH

	_notify_box = VBoxContainer.new()
	_notify_box.name = "Notifications"
	# 너비 360: 1280 화면에서 가운데 위 시계·목표 줄(습격 중 x≈390부터)과 겹치지 않게. 긴 알림은 줄바꿈.
	_place(_notify_box, Vector2(0, 0), Rect2(16, 16, NOTIFY_WIDTH, 200))
	_notify_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_notify_box.z_index = 6  # 창(왼쪽 입은 것 칸)이 열려도 알림은 읽히게
	root.add_child(_notify_box)

	hotbar = Hotbar.new()
	_place(hotbar, Vector2(0.5, 1), Rect2(-220, -14 - Hotbar.CELL, 440, Hotbar.CELL))
	root.add_child(hotbar)
	_place(compass, Vector2(0.5, 0), Rect2(-230, 14, 460, 30))
	root.add_child(compass)

	_place(map_screen, Vector2(0.5, 0.5), MAP_RECT)
	map_screen.z_index = 5
	root.add_child(map_screen)

	_help = _label(root, "Help", 13)
	_help.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_help.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_place(_help, Vector2(0.5, 1), Rect2(-440, -158, 880, 48))
	refresh_help()
	Settings.changed.connect(refresh_help)
	Settings.changed.connect(_refresh_panel_hints)

	_build_label = _label(root, "Build", 16)
	_build_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_place(_build_label, Vector2(0.5, 1), Rect2(-350, -268, 700, 160))  # 오른쪽 아래 생존 수치와 겹치지 않게 폭 제한·줄바꿈
	_build_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_build_label.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_build_label.visible = false
	_ride_label = _label(root, "Ride", 17)
	_ride_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_ride_label.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_place(_ride_label, Vector2(0.5, 1), Rect2(-350, -230, 700, 100))
	_ride_label.visible = false
	root.add_child(_fish_bar)
	_place(_fish_bar, Vector2(0.5, 1), Rect2(-300, -300, 600, 60))

	_debug = _label(root, "Debug", 15)
	_debug.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_place(_debug, Vector2(1, 0), Rect2(-516, 16, 500, 190))
	debug_visible = DevMode.enabled()
	_debug.visible = debug_visible

	_inv_panel = PanelContainer.new()
	_inv_panel.add_theme_stylebox_override("panel", panel_box())
	_inv_panel.name = "InventoryPanel"
	_place(_inv_panel, Vector2(0.5, 0.5), BAG_RECT)
	_inv_panel.visible = false
	root.add_child(_inv_panel)
	var vb := VBoxContainer.new()
	_inv_panel.add_child(vb)
	var title := Label.new()
	title.name = "InventoryTitle"
	L.set_text(title, "인벤토리")
	title.add_theme_font_size_override("font_size", 20)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var head := HBoxContainer.new()
	vb.add_child(head)
	head.add_child(title)
	var sort := Button.new()
	sort.name = "SortBag"
	L.set_text(sort, "가방 정리")
	sort.focus_mode = Control.FOCUS_NONE
	sort.pressed.connect(func() -> void:
		if _player() != null:
			Sfx.play_ui("ui_click")
			_inv_list.deselect_all()
			GameCommands.items.request_sort_bag(_player()))
	head.add_child(sort)
	# 칸 격자(6열): 칸마다 아이콘과 개수, 고른 칸의 이름은 아래 줄에
	_inv_list = ItemList.new()
	_inv_list.name = "Slots"
	_inv_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_inv_list.max_columns = INV_COLUMNS
	_inv_list.same_column_width = true
	_inv_list.fixed_column_width = SLOT_PX + 6
	_inv_list.icon_mode = ItemList.ICON_MODE_TOP
	_inv_list.fixed_icon_size = Vector2i(SLOT_PX, SLOT_PX)
	_inv_list.max_text_lines = 1
	_inv_list.add_theme_font_size_override("font_size", 14)
	_inv_list.allow_search = false  # 숫자 키는 빠른 칸으로 옮기기에 쓴다
	_inv_list.allow_rmb_select = true
	_inv_list.item_clicked.connect(func(_i: int, _at: Vector2, button: int) -> void:
		if button == MOUSE_BUTTON_RIGHT:
			gear_panel.list.deselect_all()
			_refresh_inv_detail()
			_ask_split())
	_inv_list.item_activated.connect(_on_inventory_activated)
	_inv_list.item_selected.connect(func(_i: int) -> void:
		gear_panel.list.deselect_all()
		_refresh_inv_detail())
	vb.add_child(_inv_list)
	_inv_detail = Label.new()
	_inv_detail.name = "SlotDetail"
	_inv_detail.add_theme_font_size_override("font_size", 17)
	_inv_detail.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_inv_detail.custom_minimum_size.y = 72  # 줄 수가 바뀌어도 칸이 움직이지 않게
	vb.add_child(_inv_detail)
	var acts := HBoxContainer.new()
	acts.add_theme_constant_override("separation", 8)
	vb.add_child(acts)
	_use_button = UiTheme.button("사용", func() -> void: _use_selected(), "PrimaryButton", Vector2(110, 34))
	_drop_button = UiTheme.button("버리기", func() -> void: _drop_selected(), "", Vector2(110, 34))
	_split_button = UiTheme.button("나누기", _ask_split, "", Vector2(110, 34))
	for b: Button in [_use_button, _drop_button, _split_button]:
		b.focus_mode = Control.FOCUS_NONE
		acts.add_child(b)
	acts.add_child(_parts_row)
	var inv_hint := Label.new()
	L.set_text(inv_hint, "더블클릭/Enter: 쓰기 · 끌어서 옮기기, 창 밖으로 끌면 버리기 · Shift를 누르고 끌면 절반만 · 우클릭: 나누기 · 숫자 1~6: 빠른 칸(첫 줄)으로")
	inv_hint.add_theme_font_size_override("font_size", 14)
	inv_hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vb.add_child(inv_hint)

	_inv_list.set_drag_forwarding(_drag_from_bag, _can_drop, func(at: Vector2, d: Variant) -> void: _drop_on_slot(d, _inv_list.get_item_at_position(at, true)))
	hotbar.set_drag_forwarding(Callable(), _can_drop, func(at: Vector2, d: Variant) -> void: _drop_on_slot(d, hotbar.slot_at(at)))
	_outside.set_drag_forwarding(Callable(), _can_drop, func(_at: Vector2, d: Variant) -> void: _throw_out(int(d["slot"]), int(d.get("qty", -1))))
	gear_panel.set_drag_forwarding(Callable(), _can_drop, _wear_dropped)
	gear_panel.list.set_drag_forwarding(Callable(), _can_drop, _wear_dropped)

	_place(gear_panel, Vector2(0.5, 0.5), GEAR_RECT)
	gear_panel.add_theme_stylebox_override("panel", panel_box())
	gear_panel.visible = false
	root.add_child(gear_panel)
	gear_panel.take_off_requested.connect(_on_take_off)
	gear_panel.slot_selected.connect(func() -> void:  # 두 목록 가운데 한쪽만 골라진 상태로
		_inv_list.deselect_all()
		_refresh_inv_detail())
	_inv_list.focus_neighbor_left = _inv_list.get_path_to(gear_panel.list)
	gear_panel.list.focus_neighbor_right = gear_panel.list.get_path_to(_inv_list)

	_place(_craft_panel, Vector2(0.5, 0.5), CRAFT_RECT)
	_craft_panel.tab_changed.connect(_fit_panels)
	root.add_child(_craft_panel)
	_craft_panel.craft_requested.connect(_on_craft)
	_craft_panel.research_requested.connect(_on_research)

	_mach_panel = PanelContainer.new()
	_mach_panel.add_theme_stylebox_override("panel", panel_box())
	_mach_panel.name = "MachinePanel"
	_place(_mach_panel, Vector2(0.5, 0.5), MACHINE_RECT)
	_mach_panel.visible = false
	root.add_child(_mach_panel)
	var mvb := VBoxContainer.new()
	_mach_panel.add_child(mvb)
	_mach_title = Label.new()
	_mach_title.add_theme_font_size_override("font_size", 20)
	mvb.add_child(_mach_title)
	_mach_info = Label.new()
	_mach_info.add_theme_font_size_override("font_size", 16)
	_mach_info.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	mvb.add_child(_mach_info)
	_mach_list = ItemList.new()
	_mach_list.name = "MachineActions"
	_mach_list.allow_search = false
	_mach_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_mach_list.add_theme_font_size_override("font_size", 17)
	_mach_list.fixed_icon_size = Vector2i(28, 28)
	_mach_list.item_activated.connect(_on_machine_action)
	mvb.add_child(_mach_list)
	var mhint := Label.new()
	mhint.name = "MachineHint"
	mhint.text = L.t("더블클릭/Enter: 실행")
	mvb.add_child(mhint)

	shop_panel.add_theme_stylebox_override("panel", panel_box())
	_place(shop_panel, Vector2(0.5, 0.5), SHOP_RECT)
	root.add_child(shop_panel)
	shop_panel.trade_requested.connect(_on_trade)
	shop_panel.invite_requested.connect(_on_invite)
	settler_panel.add_theme_stylebox_override("panel", panel_box())
	_place(settler_panel, Vector2(0.5, 0.5), SETTLER_RECT)
	root.add_child(settler_panel)
	settler_panel.job_chosen.connect(_on_settler_job)
	settler_panel.trade_pressed.connect(func() -> void:
		if is_instance_valid(_settler):
			open_shop(_settler))
	settler_panel.leave_pressed.connect(_on_settler_leave)
	storage_panel.add_theme_stylebox_override("panel", panel_box())
	_place(storage_panel, Vector2(0.5, 0.5), CRAFT_RECT)
	root.add_child(storage_panel)
	storage_panel.requested.connect(_on_storage)
	storage_panel.amount_asked.connect(_ask_storage_amount)

	# 오른쪽 아래: 위에서부터 얻은 물건, 몸 상태(있을 때만), 가는 줄(스태미나·휴식), 체력·물·음식
	_stack = VBoxContainer.new()
	_stack.name = "Bars"
	_stack.alignment = BoxContainer.ALIGNMENT_END
	_stack.add_theme_constant_override("separation", 3)
	_stack.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_place(_stack, Vector2(1, 1), Rect2(-STACK_WIDTH - 14, -434, STACK_WIDTH, 420))
	root.add_child(_stack)
	gains = GainFeed.new()
	_stack.add_child(gains)
	_zone_label = _status("Zone")
	_temp_label = _status("BodyTemp")
	_fracture_label = _status("Fracture")
	_bleed_label = _status("Bleeding")
	L.set_text(_bleed_label, "출혈 중 (붕대 필요)")
	_tint(_bleed_label, Color("ff4d4d"))
	_toxin_label = _status("Toxin")
	_filter_label = _status("Filter")
	_infection_label = _status("Infection")
	_fatigue_label = _status("Fatigue")
	_meal_label = _status("Meal")
	_tint(_meal_label, Color("b6dc8a"))
	_comfort_label = _status("Comfort")
	_tint(_comfort_label, Color("ffc98a"))
	for spec: Array in [["rest", Color("8e7cc3"), true], ["stamina", Color("e3c65b"), true], ["health", Color("7fa03c"), false], ["thirst", Color("3f86b5"), false], ["hunger", Color("bf6a35"), false]]:
		var bar := VitalBar.new(spec[0], spec[1], spec[2])
		_stack.add_child(bar)
		_bars[spec[0]] = bar

	# 목표 칸(오른쪽 위): 장 이름, 할 일, 하는 법. 풍경 한가운데를 가리지 않고 밝은 하늘에서도 읽힌다
	_objective_box = PanelContainer.new()
	_objective_box.name = "Objective"
	_objective_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_objective_box.add_theme_stylebox_override("panel", UiTheme.strip(Color(0.04, 0.045, 0.05, 0.6), UiTheme.ACCENT, Vector2(14, 9)))
	_place(_objective_box, Vector2(1, 0), Rect2(-OBJECTIVE_WIDTH - 16, 16, OBJECTIVE_WIDTH, 0))
	_objective_box.custom_minimum_size.x = OBJECTIVE_WIDTH  # 글이 짧아도 오른쪽 끝에 붙어 있게
	root.add_child(_objective_box)
	var ovb := VBoxContainer.new()
	ovb.add_theme_constant_override("separation", 2)
	ovb.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_objective_box.add_child(ovb)
	for spec: Array in [[14, UiTheme.ACCENT], [17, UiTheme.INK], [14, UiTheme.SOFT.lightened(0.15)]]:
		var line := Label.new()
		line.add_theme_font_size_override("font_size", spec[0])
		line.add_theme_color_override("font_color", spec[1])
		line.mouse_filter = Control.MOUSE_FILTER_IGNORE
		ovb.add_child(line)
		_objective_lines.append(line)
	_build_boss_bar(root)
	_equip_label = _label(root, "Equipped", 16)
	_place(_equip_label, Vector2(0.5, 1), Rect2(-240, -Hotbar.CELL - 42, 480, 24))  # 빠른 칸 바로 위
	_equip_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_equip_label.grow_horizontal = Control.GROW_DIRECTION_BOTH  # 글자가 길면(총 + 예비 탄 + 내구도) 양쪽으로
	_equip_label.text = L.t("장착: 맨손")

	_clock_label = _label(root, "Clock", 14)
	_clock_label.modulate.a = 0.85
	_clock_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_place(_clock_label, Vector2(0.5, 0), Rect2(-250, 47, 500, 22))

	_damage_flash = ColorRect.new()
	_damage_flash.name = "DamageFlash"
	_damage_flash.color = Color(0.8, 0, 0, 0)
	_damage_flash.set_anchors_preset(Control.PRESET_FULL_RECT)
	_damage_flash.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_damage_flash)

	hit_direction = HitDirection.new()
	root.add_child(hit_direction)

	_sleep_fade = ColorRect.new()
	_sleep_fade.name = "SleepFade"
	_sleep_fade.color = Color(0, 0, 0, 0)
	_sleep_fade.set_anchors_preset(Control.PRESET_FULL_RECT)
	_sleep_fade.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(_sleep_fade)

	_death_overlay = ColorRect.new()
	_death_overlay.name = "DeathOverlay"
	_death_overlay.color = Color(0.07, 0.01, 0.01, 0.82)
	_death_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_death_overlay.visible = false
	root.add_child(_death_overlay)
	var dl := UiTheme.title("쓰러졌습니다", 44)
	_place(dl, Vector2(0.5, 0.5), Rect2(-300, -190, 600, 60))
	_death_overlay.add_child(dl)
	_death_info.add_theme_font_size_override("font_size", 18)
	_place(_death_info, Vector2(0.5, 0.5), Rect2(-300, -122, 600, 80))
	_death_overlay.add_child(_death_info)
	for l: Label in [dl, _death_info]:
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_place(captions, Vector2(0, 1), Rect2(16, -330, 260, 160))
	root.add_child(captions)
	root.resized.connect(_fit_screen)
	for p: Control in [_inv_panel, gear_panel, _craft_panel, storage_panel, shop_panel, settler_panel, _mach_panel]:
		p.z_index = 5  # 글자를 크게 하면 창이 시계·나침반 자리까지 온다
	_wake_box.name = "WakePlaces"
	_wake_box.add_theme_constant_override("separation", 8)
	_place(_wake_box, Vector2(0.5, 0.5), Rect2(-230, -20, 460, 240))
	_death_overlay.add_child(_wake_box)
	_fit_screen()


## 보스 이름과 체력 막대(위 가운데, 목표 안내 아래).
func _build_boss_bar(root: Control) -> void:
	_boss_box = VBoxContainer.new()
	_boss_box.name = "BossBar"
	_boss_box.add_theme_constant_override("separation", 2)
	_boss_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_boss_box.visible = false
	_place(_boss_box, Vector2(0.5, 0), Rect2(-210, 84, 420, 44))
	root.add_child(_boss_box)
	_boss_label = _label(_boss_box, "BossName", 18)
	_boss_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_boss_label.add_theme_color_override("font_color", Color("ff8a70"))
	_boss_bar = ProgressBar.new()
	_boss_bar.custom_minimum_size = Vector2(420, 14)
	_boss_bar.show_percentage = false
	_boss_bar.max_value = 1.0
	_boss_bar.step = 0.0
	for part: Array in [["fill", Color("a32020")], ["background", Color(0, 0, 0, 0.6)]]:
		var box := StyleBoxFlat.new()
		box.bg_color = part[1]
		_boss_bar.add_theme_stylebox_override(part[0], box)
	_boss_box.add_child(_boss_bar)


## 열차를 모는 동안: 속도·다음 역·연료와 조작 안내.
func _refresh_ride(p: Player) -> void:
	_fish_bar.refresh(p)
	_ride_label.visible = p != null and p.seat.is_mounted() and not p.stats.dead
	if not _ride_label.visible:
		return
	if p.seat.mount != null:
		_ride_label.text = _horse_text(p.seat.mount)
		return
	if p.seat.driving != null:
		_ride_label.text = _vehicle_text(p.seat.driving)
		return
	var sys := p.seat.riding
	var info := sys.ride_info()
	var fs := FacilitySystem.find(get_tree())
	var power := L.t("전력망으로 달리는 중") if fs != null and fs.grid_on() else "%s %.1f/%d" % [ItemDB.get_display_name(sys.fuel_item()), sys.fuel, sys.tank()]
	var brake := sys.stopping_distance()
	var near := brake > 1.0 and float(info[2]) < brake + float(info[0]) / 3.6 * BRAKE_NOTICE_SEC
	var note := ("\n" + L.t("곧 역입니다. [%s]로 멈추세요") % InputSetup.first_key("move_back")) if near else ""
	var here := sys.stopped_at()
	if not here.is_empty():
		note = "\n" + L.t("%s에 섰습니다. 조작대를 놓고 승강장으로 내리세요") % MetroMap.station_name(here)
	_ride_label.text = L.t("%d km/h · 다음 %s %dm · %s") % [roundi(info[0]), info[1], roundi(info[2]), power] \
		+ note \
		+ "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 조작대 놓기") % [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("interact")]


## 말을 탄 동안: 속도·지구력·체력·배부름과 조작 안내.
func _horse_text(horse: Animal) -> String:
	var r := horse.ride
	var top := L.t("%d km/h · 지구력 %d%% · 말 체력 %d%% · 배부름 %d%%") % [roundi(absf(r.v) * 3.6), roundi(r.stamina / float(r.cfg["stamina"]) * 100.0), roundi(horse.health / horse.max_health * 100.0), roundi(r.fed)]
	if r.tired:
		top += " · " + L.t("지침")
	return top + "\n" + L.t("[%s] 앞으로 · [%s] 전속력 · [%s] 멈춤·뒤로 · [%s] 뛰어넘기 · [%s] 내리기") % [InputSetup.first_key("move_forward"), InputSetup.first_key("sprint"), InputSetup.first_key("move_back"), InputSetup.first_key("jump"), InputSetup.first_key("interact")]


## 차를 모는 동안: 속도·연료·차체·짐과 조작 안내. 못 가는 까닭이 있으면 그것부터.
func _vehicle_text(car: Vehicle) -> String:
	var top := L.t("%d km/h · 연료 %d/%d · 차체 %d%% · 짐 %d/%d") % [roundi(absf(car.drive.v) * 3.6), ceili(car.fuel), int(car.def["tank"]), car.hp_percent(), car.cargo_count(), int(car.def["capacity"])]
	if not car.why_not().is_empty():
		top = car.why_not()
	if car is Boat:
		return _boat_text(car, top)
	if car.wedged:
		top += "\n" + L.t("[%s] 끼인 차 끌어내기") % InputSetup.first_key("reload")
	var gate := GameCommands.build.garage_ahead(_player())
	var keys := [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("jump"), InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")]
	if gate != null:  # 이때 좌클릭은 경적이 아니라 문이다
		top += "\n" + (L.t("[좌클릭] 대문 %s") if gate.is_outer_gate() else L.t("[좌클릭] 차고 문 %s")) % (L.t("닫기") if gate.is_open else L.t("열기"))
		return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 손 브레이크 · [%s] 전조등 · [%s] 내리기") % keys
	return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 손 브레이크 · [%s] 전조등 · [좌클릭] 경적 · [%s] 내리기") % keys


## 배를 모는 동안. 열린 배라 좌클릭은 손에 든 것에 쓴다.
func _boat_text(boat: Boat, top: String) -> String:
	if boat.is_row() and boat.why_not().is_empty():
		top = L.t("%.1f km/h · 선체 %d%% · 짐 %d/%d") % [absf(boat.drive.v) * 3.6, boat.hp_percent(), boat.cargo_count(), int(boat.def["capacity"])]
	elif boat.why_not().is_empty():
		top = L.t("%d km/h · 연료 %d/%d · 선체 %d%% · 짐 %d/%d") % [roundi(absf(boat.drive.v) * 3.6), ceili(boat.fuel), int(boat.def["tank"]), boat.hp_percent(), boat.cargo_count(), int(boat.def["capacity"])]
	if boat.wedged:
		top += "\n" + L.t("[%s] 걸린 배를 물로 밀기") % InputSetup.first_key("reload")
	var keys := [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("jump")]
	if boat.is_row():
		return top + "\n" + L.t("[%s] 노 젓기 · [%s] 뒤로 · [%s] 멈추기 · [%s] 내리기") % (keys + [InputSetup.first_key("interact")])
	return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 멈추기 · [%s] 전조등 · [%s] 내리기") % (keys + [InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")])


## 가까운 보스가 있으면 막대를 보인다(여럿이면 가장 가까운 것).
func _refresh_boss_bar(pl: Node3D) -> void:
	var boss: Zombie = null
	var best := BOSS_BAR_DISTANCE
	if pl != null:
		for n in get_tree().get_nodes_in_group(Zombie.BOSS_GROUP):
			var d := (n as Zombie).global_position.distance_to(pl.global_position)
			if d < best:
				best = d
				boss = n
	_boss_box.visible = boss != null
	if boss != null:
		_boss_label.text = ZombieDB.display_name(boss.type_id) + (L.t(" (격분)") if boss.skills.enraged else "")
		_boss_bar.value = boss.health / boss.max_health


## 앵커 한 점(0~1 비율)을 기준으로 rect만큼 떨어진 곳에 고정한다. 창 크기가 바뀌어도 유지된다.
func _place(c: Control, anchor: Vector2, rect: Rect2) -> void:
	c.anchor_left = anchor.x
	c.anchor_right = anchor.x
	c.anchor_top = anchor.y
	c.anchor_bottom = anchor.y
	c.offset_left = rect.position.x
	c.offset_top = rect.position.y
	c.offset_right = rect.position.x + rect.size.x
	c.offset_bottom = rect.position.y + rect.size.y


## 화면이 넓어지거나 좁아지면(창 크기·글자 크기) 가장자리 표시들이 서로 겹치지 않게 폭과 자리를 다시 잡는다.
func _fit_screen() -> void:
	var w := _root.size.x
	if w < 1.0:
		return
	var side := NOTIFY_WIDTH + 24.0
	var strip := clampf(w - side * 2.0, 300.0, 460.0)
	_place(compass, Vector2(0.5, 0), Rect2(-strip * 0.5, 14, strip, 30))
	compass.queue_redraw()
	var middle := w - (STACK_WIDTH + 22.0) * 2.0
	var half := minf(700.0, middle) * 0.5
	_place(_build_label, Vector2(0.5, 1), Rect2(-half, -268, half * 2.0, 160))
	_place(_ride_label, Vector2(0.5, 1), Rect2(-half, -230, half * 2.0, 100))
	half = minf(600.0, middle) * 0.5
	_place(_fish_bar, Vector2(0.5, 1), Rect2(-half, -300, half * 2.0, 60))
	half = 440.0 if w >= 1200.0 else middle * 0.5
	_place(_help, Vector2(0.5, 1), Rect2(-half, -190, half * 2.0, 80))
	refresh_help()
	_fit_panels()


## 가운데 창들을 화면 안에 넣는다: 목록이 있는 창은 높이·폭을 줄이고, 줄일 수 없는 지도와 나란한 가방 창은 통째로 작게 그린다.
func _fit_panels() -> void:
	var view := _root.size
	if view.x < 1.0:
		return
	var all := Rect2(Vector2.ONE * EDGE, view - Vector2.ONE * EDGE * 2.0)
	var beside := all  # 가방은 먹고 마시며 생존 수치를 보므로 그 왼쪽까지만
	beside.size.x = view.x - STACK_WIDTH - 22.0 - EDGE
	_fit([gear_panel, _inv_panel], [GEAR_RECT, BAG_RECT], beside, true)
	_fit([map_screen], [MAP_RECT], all, true)
	for pair: Array in [[_craft_panel, TREE_RECT if _craft_panel.on_research() else CRAFT_RECT], [storage_panel, CRAFT_RECT],
			[shop_panel, SHOP_RECT], [settler_panel, SETTLER_RECT], [_mach_panel, MACHINE_RECT]]:
		_fit([pair[0]], [pair[1]], all, false)
	_clear_stack()
	# 기술 나무는 화면을 거의 채운다: 알림은 갈래 단추를 가리지 않게 제목 줄 가운데로
	var wide := _craft_panel.visible and _craft_panel.on_research()
	var top := 16.0 if wide or _root.size.x * 0.5 + compass.offset_left > NOTIFY_WIDTH + 16.0 else 76.0
	_place(_notify_box, Vector2.ZERO, Rect2(236.0 if wide else 16.0, top, NOTIFY_WIDTH, 200))


## 창들(rects = 화면 가운데에서의 자리)을 area 안에. rigid = 크기를 못 줄이는 창.
func _fit(list: Array[Control], rects: Array[Rect2], area: Rect2, rigid: bool) -> void:
	var whole := rects[0]
	for r in rects:
		whole = whole.merge(r)
	var room := whole.size if rigid else whole.size.min(area.size)
	var s := minf(1.0, minf(area.size.x / room.x, area.size.y / room.y))
	var at := (_root.size * 0.5 + whole.get_center() * s - room * s * 0.5).clamp(area.position, area.end - room * s)
	for i in list.size():
		list[i].scale = Vector2.ONE * s
		_place(list[i], Vector2(0.5, 0.5), Rect2(at - _root.size * 0.5 + (rects[i].position - whole.position) * s, rects[i].size if rigid else room))


## 넓은 창이 오른쪽 아래 생존 수치를 덮으면 그동안 수치를 감춘다(창 뒤로 비치지 않게).
func _clear_stack() -> void:
	var left := _root.size.x - STACK_WIDTH - 14.0
	var hidden := false
	for c: Control in [_craft_panel, storage_panel, map_screen, shop_panel, settler_panel, _mach_panel]:
		hidden = hidden or c.visible and c.position.x + c.size.x * c.scale.x > left
	_stack.modulate.a = 0.0 if hidden else 1.0


## 창 바탕: 뒤의 풍경에 글이 묻히지 않는 짙은 색과 안쪽 여백.
static func panel_box() -> StyleBoxFlat:
	return UiTheme.box(UiTheme.PANEL, 4, Vector2(14, 12), UiTheme.EDGE, 1)


## 몸 상태 한 줄(오른쪽 아래, 있을 때만 보임): 색 바탕에 글자. 색은 _tint로 정한다.
func _status(n: String) -> Label:
	var l := _label(_stack, n, 14)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.custom_minimum_size = Vector2(STACK_WIDTH, 0)
	l.add_theme_constant_override("outline_size", 0)
	var box := StyleBoxFlat.new()
	box.set_content_margin_all(4)
	box.content_margin_left = 9
	box.border_width_left = 4
	l.add_theme_stylebox_override("normal", box)
	_tint(l, Color.WHITE)
	l.visible = false
	return l


## 상태 줄의 색: 어두운 바탕 + 왼쪽 색 띠.
func _tint(l: Label, c: Color) -> void:
	var box := l.get_theme_stylebox("normal") as StyleBoxFlat
	if box.border_color == c:
		return  # 매 프레임 불려도 다시 그리지 않게
	box.border_color = c
	box.bg_color = Color(c.r * 0.34, c.g * 0.34, c.b * 0.34, 0.78)
	l.add_theme_color_override("font_color", c.lerp(Color.WHITE, 0.6))


func _apply_vignette() -> void:
	_mask_shown = -1.0
	_show_mask(0.0)


## 방독면을 쓰면 화면 둘레에 유리창 테가 보인다(가장자리 어둡게와 같은 그림이라 더 그리는 비용이 없다).
func _show_mask(on: float) -> void:
	if on == _mask_shown:
		return
	_mask_shown = on
	var edge := bool(Settings.get_value("vignette"))
	_vignette.visible = edge or on > 0.0
	(_vignette.material as ShaderMaterial).set_shader_parameter("mask", on)
	(_vignette.material as ShaderMaterial).set_shader_parameter("strength", 0.26 if edge else 0.0)


func _label(parent: Node, n: String, font_size: int) -> Label:
	var l := Label.new()
	l.name = n
	l.add_theme_font_size_override("font_size", font_size)
	l.add_theme_color_override("font_outline_color", Color.BLACK)
	l.add_theme_constant_override("outline_size", 4)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l


## 창의 목록이 고른 상태면 Tab은 옆 목록으로 옮기는 데 쓰여 여기까지 오지 않는다 → 먼저 받아 창을 여닫는다.
func _input(event: InputEvent) -> void:
	if (inventory_open or crafting_open or machine_open or map_open) and event.is_action_pressed("toggle_inventory"):
		_unhandled_input(event)


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("quick_save"):
		SaveSystem.save_game("quicksave")
	elif event.is_action_pressed("quick_load"):
		SaveSystem.load_game("quicksave")
	elif machine_open and (event.is_action_pressed("interact") or event.is_action_pressed("release_mouse") or event.is_action_pressed("toggle_inventory") or event.is_action_pressed("ui_cancel")):
		if Engine.get_process_frames() != _mach_opened_frame:
			close_machine()
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_map") or (map_open and (event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse"))):
		set_map_open(not map_open)
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_inventory"):
		set_inventory_open(not inventory_open)
		get_viewport().set_input_as_handled()
	elif inventory_open and event.is_action_pressed("drop_item"):
		_drop_selected(event is InputEventWithModifiers and (event as InputEventWithModifiers).shift_pressed)
		get_viewport().set_input_as_handled()
	elif inventory_open and event.is_action_pressed("reload"):
		_ask_split()
		get_viewport().set_input_as_handled()
	elif inventory_open and _move_to_hotbar(event):
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_crafting"):
		set_crafting_open(not crafting_open)
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("ui_cancel") and (inventory_open or crafting_open):
		# 게임패드 B(키보드 Esc는 위 release_mouse가 먼저 처리)
		set_inventory_open(false)
		set_crafting_open(false)
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_debug"):
		debug_visible = not debug_visible
		_debug.visible = debug_visible
	elif event.is_action_pressed("release_mouse"):
		if inventory_open:
			set_inventory_open(false)
		elif crafting_open:
			set_crafting_open(false)
		else:
			var pm := get_tree().get_first_node_in_group("pause_menu") as PauseMenu
			if pm != null:
				pm.open()
				get_viewport().set_input_as_handled()
			else:
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	elif event is InputEventMouseButton and event.pressed and not inventory_open and not crafting_open and not machine_open and not map_open:
		if Input.mouse_mode != Input.MOUSE_MODE_CAPTURED:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
			get_viewport().set_input_as_handled()


## 지도 창. 섬이 아닌 예전 월드에는 지도가 없다.
func set_map_open(open: bool) -> void:
	if open and not map_screen.available():
		show_notification(L.t("이 월드에는 지도가 없습니다(새 게임의 섬에서 쓸 수 있음)"))
		return
	if open:
		if machine_open:
			close_machine()
		set_inventory_open(false)
		set_crafting_open(false)
	if map_open != open:
		Sfx.play_ui("ui_click")
	map_open = open
	if open:
		map_screen.open()
	else:
		map_screen.visible = false
	_update_ui_blocking()


func set_inventory_open(open: bool) -> void:
	if open and map_open:
		set_map_open(false)
	if open and machine_open:
		close_machine()
	if open and crafting_open:
		set_crafting_open(false)
	if inventory_open != open:
		Sfx.play_ui("ui_click")
	inventory_open = open
	_inv_panel.visible = open
	gear_panel.visible = open
	_outside.visible = open
	hotbar.mouse_filter = Control.MOUSE_FILTER_STOP if open else Control.MOUSE_FILTER_IGNORE
	if open:
		_refresh_inventory()
		_refresh_gear()
		_inv_list.grab_focus()
	_update_ui_blocking()


func set_crafting_open(open: bool, at_research := false) -> void:
	if open and map_open:
		set_map_open(false)
	if open and machine_open:
		close_machine()
	if open and inventory_open:
		set_inventory_open(false)
	if crafting_open != open:
		Sfx.play_ui("ui_click")
	crafting_open = open
	_craft_panel.visible = false
	if open:
		_craft_panel.open(_player() as Player, _bench(), at_research)
	_update_ui_blocking()


func _update_ui_blocking() -> void:
	var blocking := inventory_open or crafting_open or machine_open or map_open
	_prompt.visible = not blocking
	_objective_box.visible = not blocking and not _objective_text.is_empty()  # 창과 겹치지 않게
	captions.visible = not blocking
	if not blocking:
		for c in _root.get_children():
			if c is AmountBox:
				(c as AmountBox).close()
	_fit_panels()
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if blocking else Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(blocking)


# --- 기계 창 ---

func open_machine(piece: Node) -> void:
	if not piece is StructurePiece:
		return
	if bool(MachineDB.get_def(piece.type).get("workbench", false)):
		set_crafting_open(true, true)  # 작업대는 제작·연구 창(연구 쪽부터)
		return
	if inventory_open:
		set_inventory_open(false)
	if crafting_open:
		set_crafting_open(false)
	_trunk = null
	_close_shop()
	_close_settler()
	_mach_piece = piece
	_sub = ""
	machine_open = true
	_place(_mach_panel, Vector2(0.5, 0.5), MACHINE_RECT)
	Sfx.play_ui("ui_click")
	_mach_opened_frame = Engine.get_process_frames()
	var is_store := _store_open()
	_mach_panel.visible = not is_store
	storage_panel.visible = false
	if is_store:
		storage_panel.open(slot_texture)
	refresh_machine()
	(storage_panel.store_list if is_store else _mach_list).grab_focus()
	_update_ui_blocking()


## 차 짐칸(보관함과 같은 창).
func open_trunk(car: Node) -> void:
	if not car is Vehicle:
		return
	close_machine()
	if inventory_open:
		set_inventory_open(false)
	if crafting_open:
		set_crafting_open(false)
	_trunk = car
	machine_open = true
	Sfx.play_ui("ui_click")
	_mach_opened_frame = Engine.get_process_frames()
	storage_panel.open(slot_texture, true)
	refresh_machine()
	storage_panel.store_list.grab_focus()
	_update_ui_blocking()


func _refresh_trunk(p: Player) -> void:
	if not is_instance_valid(_trunk) or p == null or _trunk.driver != null or p.get_eye_position().distance_to(_trunk.closest_point(p.get_eye_position())) > 4.5:
		close_machine()
		return
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var stores: Array[FactorySim.Machine] = [_trunk.trunk()]
	if fs != null:
		stores.append_array(StorageNet.near(fs.sim, _trunk.global_position))
	storage_panel.show_store(L.t("%s 짐칸") % _trunk.display_name(), _trunk.trunk(), stores, p.inventory)


func _on_trunk(p: Player, kind: String, item: String, half: bool, amount := -1) -> void:
	Sfx.play_ui("ui_click")
	match kind:
		"take":
			GameCommands.rides.request_trunk_take(p, _trunk, item, ceili(storage_panel.held_count(item) * 0.5) if half else amount)
		"put":
			GameCommands.rides.request_trunk_put(p, _trunk, item, ceili(p.inventory.count_item(item) * 0.5) if half else amount)
		"put_all":
			GameCommands.rides.request_trunk_put_all(p, _trunk)
		"unload":
			GameCommands.rides.request_unload(p, _trunk)
		"sort_bag":
			GameCommands.items.request_sort_bag(p)
	refresh_machine()


## 거래 창(상인·마을 생존자·자판기).
func open_shop(shop: Node) -> void:
	if not (shop is Survivor or shop is SettlerBody or shop is VendingMachine or shop is Recycler):
		return
	_trunk = null
	_close_settler()
	if inventory_open:
		set_inventory_open(false)
	if crafting_open:
		set_crafting_open(false)
	_mach_piece = null
	_mach_panel.visible = false
	storage_panel.visible = false
	_shop = shop
	machine_open = true
	Sfx.play_ui("ui_click")
	_mach_opened_frame = Engine.get_process_frames()
	var p := _player()
	shop_panel.open(_shop.panel_info(p.inventory), p.inventory)
	_update_ui_blocking()


## 기지에 사는 생존자의 창.
func open_settler(body: Node) -> void:
	if not body is SettlerBody:
		return
	if inventory_open:
		set_inventory_open(false)
	if crafting_open:
		set_crafting_open(false)
	_trunk = null
	_close_shop()
	_mach_piece = null
	_mach_panel.visible = false
	storage_panel.visible = false
	_settler = body
	machine_open = true
	Sfx.play_ui("ui_click")
	_mach_opened_frame = Engine.get_process_frames()
	settler_panel.open(_settler.sys, _settler.who)
	_update_ui_blocking()


func _close_settler() -> void:
	_settler = null
	settler_panel.visible = false


func _on_settler_job(job: String) -> void:
	if is_instance_valid(_settler):
		Sfx.play_ui("ui_click")
		GameCommands.people.request_settler_job(_player(), _settler, job)
	refresh_machine()


func _on_settler_leave() -> void:
	if is_instance_valid(_settler) and GameCommands.people.request_settler_leave(_player(), _settler):
		close_machine()


func _on_invite() -> void:
	if is_instance_valid(_shop) and GameCommands.people.request_invite(_player(), _shop):
		close_machine()


func _close_shop() -> void:
	_shop = null
	shop_panel.visible = false


func close_machine() -> void:
	machine_open = false
	_mach_piece = null
	_trunk = null
	_mach_panel.visible = false
	storage_panel.visible = false
	_close_shop()
	_close_settler()
	_update_ui_blocking()


func refresh_machine() -> void:
	var p := _player()
	if settler_panel.visible:
		if is_instance_valid(_settler) and _settler.is_active() and p != null and p.get_eye_position().distance_to(_settler.global_position) < 6.0:
			settler_panel.refresh(_settler.sys, _settler.who)
		else:
			close_machine()
		return
	if _shop != null:
		_refresh_shop(p)
		return
	if _trunk != null:
		_refresh_trunk(p)
		return
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	if fs == null or _mach_piece == null or not is_instance_valid(_mach_piece) or fs.machine_piece(_mach_piece.piece_id) != _mach_piece:
		close_machine()
		return
	if _store_open():
		var m := fs.sim.get_machine(_mach_piece.piece_id)
		storage_panel.show_store(L.t("%s  (내구도 %d/%d)") % [_mach_piece.display_name(), roundi(_mach_piece.hp), roundi(_mach_piece.max_hp())], m, StorageNet.near(fs.sim, m.pos), p.inventory)
		return
	var info := fs.panel_info(_mach_piece.piece_id, p.inventory if p != null else null, p.tech if p != null else null)
	_mach_title.text = L.t("%s  (내구도 %d/%d)") % [info.get("title", ""), roundi(_mach_piece.hp), roundi(_mach_piece.max_hp())]
	_mach_info.text = L.wrap_words(_mach_info, "\n".join(info.get("lines", PackedStringArray())), MACHINE_WIDTH - 24.0)
	_mach_info.visible = _sub in ["", "recipes", "ranks", "ranks/each"]  # 고르는 목록은 넓게 보여 준다
	var sel := _mach_list.get_selected_items()
	var keep := sel[0] if not sel.is_empty() else -1
	_mach_actions = info.get("actions", [])
	if not _sub.is_empty():
		_mach_actions = fs.sub_actions(_mach_piece.piece_id, _sub, p.inventory if p != null else null, p.tech if p != null else null)
	_mach_list.clear()
	for a: Dictionary in _mach_actions:
		_mach_list.add_item(str(a["label"]), ItemDB.get_icon(str(a.get("item", ""))) if a.has("item") else null)
	if keep >= 0 and keep < _mach_list.item_count:
		_mach_list.select(keep)


## 연 기계가 보관함인가(보관함 창을 쓴다).
func _store_open() -> bool:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs != null and _mach_piece != null and StorageNet.is_store(fs.sim.get_machine(_mach_piece.piece_id))


## 보관함·짐칸에서 옮길 개수를 고른다. 하나뿐이면 묻지 않는다.
func _ask_storage_amount(kind: String, item: String) -> void:
	var p := _player()
	if p == null or item.is_empty():
		return
	var most: int = mini(storage_panel.held_count(item), p.inventory.room_for(item)) if kind == "take" else p.inventory.count_item(item)
	if most <= 1:
		_on_storage(kind, item, false)
		return
	AmountBox.ask(_root, ItemDB.get_display_name(item), ItemDB.get_icon(item), most, ceili(most * 0.5),
		[["꺼내기" if kind == "take" else "넣기", func(n: int) -> void: _on_storage(kind, item, false, n), "PrimaryButton"]])


## amount = 옮길 개수(-1 = 모두). half면 절반.
func _on_storage(kind: String, item: String, half: bool, amount := -1) -> void:
	var p := _player()
	if p != null and is_instance_valid(_trunk):
		_on_trunk(p, kind, item, half, amount)
		return
	if p == null or _mach_piece == null or not is_instance_valid(_mach_piece):
		return
	Sfx.play_ui("ui_click")
	var qty := amount
	match kind:
		"take":
			if half:
				qty = ceili(storage_panel.held_count(item) * 0.5)
			if storage_panel.around:
				GameCommands.machines.request_take_around(p, _mach_piece, item, qty)
			else:
				GameCommands.machines.request_machine_take(p, _mach_piece, item, qty)
		"put":
			if half:
				qty = ceili(p.inventory.count_item(item) * 0.5)
			GameCommands.machines.request_machine_insert(p, _mach_piece, item, qty)
		"put_all":
			GameCommands.machines.request_machine_insert_all(p, _mach_piece)
		"put_away":
			GameCommands.machines.request_put_away(p, _mach_piece)
		"tidy":
			GameCommands.machines.request_tidy(p, _mach_piece)
		"group":
			GameCommands.machines.request_store_group(p, _mach_piece, item)
		"sort_bag":
			GameCommands.items.request_sort_bag(p)
	refresh_machine()


func _refresh_shop(p: Node) -> void:
	if not is_instance_valid(_shop) or not _shop.is_inside_tree() or p == null:
		close_machine()
		return
	shop_panel.refresh(_shop.panel_info(p.inventory), p.inventory)


func _on_trade(index: int, times: int) -> void:
	var p := _player()
	if p == null or _shop == null or not is_instance_valid(_shop):
		return
	Sfx.play_ui("ui_click")
	GameCommands.people.request_trade(p, _shop, index, times)
	refresh_machine()


## 기계 창 동작 문구들(테스트·도구용).
func get_machine_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _mach_list.item_count:
		out.append(_mach_list.get_item_text(i))
	return out


func _on_machine_action(index: int) -> void:
	var p := _player()
	if p == null or index < 0 or index >= _mach_actions.size() or _mach_piece == null:
		return
	var a: Dictionary = _mach_actions[index]
	Sfx.play_ui("ui_click")
	match str(a.get("kind", "")):
		"insert":
			GameCommands.machines.request_machine_insert(p, _mach_piece, str(a["item"]))
		"insert_all":
			GameCommands.machines.request_machine_insert_all(p, _mach_piece)
		"take":
			GameCommands.machines.request_machine_take(p, _mach_piece, str(a["item"]))
		"recipe":
			GameCommands.machines.request_machine_recipe(p, _mach_piece, str(a["recipe"]))
			_show_sub("")
		"sub":
			_show_sub(str(a["sub"]))
		"pick":
			GameCommands.machines.request_sorter_pick(p, _mach_piece, int(a["link"]), str(a["pick"]), bool(a["on"]))
		"limit":
			if GameCommands.machines.request_sorter_limit(p, _mach_piece, int(a["link"]), str(a["pick"]), int(a["least"]), int(a["most"])):
				_show_sub(_sub.get_slice("/", 0))
		"target":
			GameCommands.machines.request_control_targets(p, _mach_piece, a["ids"], bool(a["on"]))
		"mark":
			if GameCommands.machines.request_control_mark(p, _mach_piece, bool(a["turns_on"]), int(a["value"])):
				_show_sub("")
		"rank":
			GameCommands.machines.request_power_rank(p, _mach_piece, a["ids"], int(a["rank"]))
		"row":
			GameCommands.machines.request_power_row(p, _mach_piece, int(a["row"]))
		"toggle":
			GameCommands.machines.request_machine_toggle(p, _mach_piece)
		"service":
			GameCommands.rides.request_bay_service(p, _mach_piece, a["car"])
		"unload_car":
			GameCommands.rides.request_bay_unload(p, _mach_piece, a["car"])
		"call_rescue":
			GameCommands.machines.request_call_rescue(p, _mach_piece)
	refresh_machine()


func _show_sub(key: String) -> void:
	_sub = key
	_mach_list.deselect_all()
	_mach_list.get_v_scroll_bar().value = 0.0


func _player() -> Node:
	return get_tree().get_first_node_in_group("player")


func _on_inventory_activated(index: int) -> void:
	var p := _player()
	if p != null:
		GameCommands.items.request_use_slot(p, index)
		_refresh_inventory()


## 인벤토리 창에서 숫자 키: 고른 칸의 물건을 그 번호의 빠른 칸으로 옮긴다(있던 것과 맞바꿈).
func _move_to_hotbar(event: InputEvent) -> bool:
	for i in Inventory.HOTBAR_SLOTS:
		if not event.is_action_pressed("hotbar_%d" % (i + 1)):
			continue
		var sel := _inv_list.get_selected_items()
		if not sel.is_empty() and GameCommands.items.request_move_slot(_player(), sel[0], i):
			_inv_list.select(i)
			_refresh_inv_detail()
		return true
	return false


func _use_selected() -> void:
	var worn := gear_panel.selected_slot()
	var sel := _inv_list.get_selected_items()
	if not worn.is_empty():
		_on_take_off(worn)
	elif not sel.is_empty():
		_on_inventory_activated(sel[0])


## 가방 칸 끌기 시작: 물건 그림이 따라다닌다.
func _drag_from_bag(at: Vector2) -> Variant:
	var slot := _inv_list.get_item_at_position(at, true)
	var s: Variant = _last_inventory.get_slot(slot) if slot >= 0 and _last_inventory != null else null
	if s == null:
		return null
	var pic := TextureRect.new()
	pic.texture = ItemDB.get_icon(s["id"])
	pic.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	pic.size = Vector2(48, 48)
	pic.modulate.a = 0.85
	_inv_list.set_drag_preview(pic)
	var half := Input.is_key_pressed(KEY_SHIFT) and int(s["count"]) > 1
	return {"slot": slot, "id": s["id"], "qty": ceili(int(s["count"]) * 0.5) if half else -1}


func _can_drop(_at: Vector2, d: Variant) -> bool:
	return typeof(d) == TYPE_DICTIONARY and d.has("slot")


## 끄는 사이에 그 칸의 물건이 바뀌었으면(다 써 버림 등) 아무것도 안 한다.
func _still_there(d: Dictionary) -> bool:
	var s: Variant = _last_inventory.get_slot(int(d["slot"])) if _last_inventory != null else null
	return s != null and s["id"] == d["id"]


func _drop_on_slot(d: Dictionary, to: int) -> void:
	if to < 0 or not _still_there(d):
		return
	var there: Variant = _last_inventory.get_slot(to)
	if there != null and GunKit.fits(there["id"], d["id"]):  # 부착물을 총 위에 끌어 놓으면 단다
		GameCommands.combat.request_fit(_player(), there["id"], d["id"])
		_inv_list.select(to)
		_refresh_inv_detail()
		return
	var qty := int(d.get("qty", -1))
	if GameCommands.items.request_split_slot(_player(), int(d["slot"]), qty, to) >= 0 if qty > 0 else GameCommands.items.request_move_slot(_player(), int(d["slot"]), to):
		Sfx.play_ui("ui_click", -6.0)
		_inv_list.select(to)
		_refresh_inv_detail()


func _wear_dropped(_at: Vector2, d: Dictionary) -> void:
	if _still_there(d) and not ItemDB.get_wear(d["id"]).is_empty():
		_on_inventory_activated(int(d["slot"]))


func _throw_out(slot: int, qty := -1) -> void:
	if _player() != null:
		GameCommands.items.request_drop(_player(), slot, qty)


## 고른 묶음을 몇 개로 나눌지 묻는다. 그 수만큼 빈칸으로 떼거나 버린다.
func _ask_split() -> void:
	var sel := _inv_list.get_selected_items()
	var s: Variant = _last_inventory.get_slot(sel[0]) if not sel.is_empty() and _last_inventory != null else null
	if s == null or int(s["count"]) < 2:
		return
	var from := {"slot": sel[0], "id": s["id"]}
	AmountBox.ask(_root, L.t("%s 나누기") % ItemDB.get_display_name(s["id"]), ItemDB.get_icon(s["id"]), int(s["count"]) - 1, ceili(int(s["count"]) * 0.5), [
		["빈칸으로 나누기", func(n: int) -> void:
			var at := GameCommands.items.request_split_slot(_player(), from["slot"], n) if _still_there(from) else -1
			if at >= 0:
				_inv_list.select(at)
				_refresh_inv_detail(), "PrimaryButton"],
		["이만큼 버리기", func(n: int) -> void:
			if _still_there(from):
				_throw_out(from["slot"], n)]])


## 인벤토리 창에서 버리기 키: 고른 칸을 통째로(one = 하나만) 앞에 던져 버린다.
func _drop_selected(one := false) -> void:
	var sel := _inv_list.get_selected_items()
	if not sel.is_empty() and _player() != null:
		GameCommands.items.request_drop(_player(), sel[0], 1 if one else -1)
		_refresh_inv_detail()


func _on_recipe_activated(index: int) -> void:
	_on_craft(str(_craft_list.get_item_metadata(index)), 1)


func _on_craft(recipe: String, times: int) -> void:
	if _player() != null and not recipe.is_empty():
		GameCommands.craft.request_craft(_player(), recipe, times)
		_refresh_crafting()


func _bench() -> StructurePiece:
	var p := _player() as Player
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs.bench_near(p.global_position) if fs != null and p != null else null


func _refresh_crafting() -> void:
	_craft_panel.refresh(_bench())


func _on_research_activated(index: int) -> void:
	get_research_lines()
	_on_research(_craft_panel.research_ids[index])


func _on_research(id: String) -> void:
	var p := _player()
	if p == null or id.is_empty():
		return
	if id == CraftPanel.GROW_BENCH:
		GameCommands.craft.request_upgrade_bench(p)
	elif id.begins_with(CraftPanel.ANALYZE):
		GameCommands.craft.request_analyze(p, id.trim_prefix(CraftPanel.ANALYZE))
	else:
		GameCommands.craft.request_research(p, id)
	_craft_panel.sort_rows(_bench())
	_refresh_crafting()


func get_research_lines() -> PackedStringArray:
	if crafting_open and _craft_panel._stale:
		_craft_panel.fill_research()
	return _craft_panel.research_lines


func get_clock_text() -> String:
	return _clock_label.text


func get_crafting_lines() -> PackedStringArray:
	return _craft_panel.recipe_lines


func is_death_screen_visible() -> bool:
	return _death_overlay.visible


func _set_dead(dead: bool) -> void:
	_death_overlay.visible = dead
	_fill_wake_places(dead)
	_stack.visible = not dead
	if dead:
		var p := _player() as Player
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		_death_info.text = (p.waking.death_cause() if p != null else "") + "\n" + L.t("%d일째") % WorldTime.day \
			+ (" · " + L.t("플레이 %s") % UiTheme.span(SaveSystem.play_sec) if SaveSystem.play_sec >= 60.0 else "") \
			+ (" · " + L.t("쓰러뜨린 좀비 %d") % eg.kills if eg != null else "")
		var bags := DeathBags.find(get_tree())
		if bags != null and bags.drop_on_death:
			_death_info.text += "\n" + L.t("가방의 물건은 쓰러진 자리에 남았습니다. 지도에서 ◆를 찾으세요")
		set_map_open(false)
		if machine_open:
			close_machine()
		set_inventory_open(false)
		set_crafting_open(false)
		if DisplayServer.get_name() != "headless":
			Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	elif DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


## 잠자리가 두 곳 이상이면 어디서 일어날지 단추로 보인다. 첫 단추(마지막으로 잔 곳)는 R 키와 같다.
func _fill_wake_places(dead: bool) -> void:
	for n in _wake_box.get_children():
		_wake_box.remove_child(n)
		n.queue_free()
	var camps := OutpostSystem.find(get_tree()) if is_inside_tree() else null
	var p := _player() as Player
	var list: Array = camps.wake_places(p) if dead and camps != null and p != null else []
	if not dead or p == null:
		return
	var head := Label.new()
	head.text = L.t("%s 키·게임패드 A: 다시 일어나기") % InputSetup.first_key("respawn") if list.size() < 2 else L.t("일어날 곳 고르기 (%s 키는 첫 번째)") % InputSetup.first_key("respawn")
	head.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	head.add_theme_color_override("font_color", UiTheme.SOFT)
	_wake_box.add_child(head)
	if list.size() < 2:
		list = [{"id": 0}]
	for i in list.size():
		var w: Dictionary = list[i]
		var b := Button.new()
		b.custom_minimum_size.y = 40
		b.text = L.t("%s · 쓰러진 곳에서 %dm") % [w["name"], roundi(w["distance"])] + (L.t(" · 마지막으로 잔 곳") if i == 0 else "") if w.has("name") else L.t("다시 일어나기")
		b.disabled = true
		b.pressed.connect(func() -> void:
			if p.stats.dead:
				p.waking.respawn_after_death(int(w["id"])))
		_wake_box.add_child(b)
	var first := _wake_box.get_child(1) as Button
	var tw := first.create_tween()  # 단추에 묶어, 그 전에 창이 새로 그려지면 함께 사라진다
	tw.tween_interval(PlayerWaking.WAKE_GUARD)
	tw.tween_callback(func() -> void:
		for n in _wake_box.get_children():
			if n is Button:
				(n as Button).disabled = false
		first.grab_focus())


func _on_player_damaged(amount: float) -> void:
	_damage_flash.color.a = clampf(0.15 + amount / 60.0, 0.15, 0.5)
	var tw := create_tween()
	tw.tween_property(_damage_flash, "color:a", 0.0, 0.4)


## 잠에서 깨면 화면이 어두웠다가 밝아진다.
func _on_player_slept(_hours: float, _reason: String) -> void:
	_sleep_fade.color.a = 1.0
	var tw := create_tween()
	tw.tween_interval(0.4)
	tw.tween_property(_sleep_fade, "color:a", 0.0, 1.6)


func is_sleep_fade_visible() -> bool:
	return _sleep_fade.color.a > 0.01


func _on_equipped_changed(_item_id: String) -> void:
	refresh_equip_label()
	refresh_hotbar()


func refresh_hotbar() -> void:
	var p := _player()
	if p != null:
		hotbar.refresh(p.inventory, p.equipped_id)


## 첫 목표(튜토리얼) 줄. 첫 목표를 다 하면 최종 목표(구조 요청) 줄로 바뀐다.
## 첫 목표 안내가 꺼진 예전 저장은 구조를 요청한 뒤에만(남은 시간) 보인다.
func refresh_objective() -> void:
	var p := _player()
	var text := ""
	if p != null and p.get("objectives") != null:
		var obj: Objectives = p.objectives
		text = obj.display_text()
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame if is_inside_tree() else null
		if eg != null:
			if eg.called and not eg.rescued:  # 구조를 요청했으면 남은 시간이 먼저
				text = eg.hud_text()
			elif obj.is_finished():
				text = L.t("구조 완료! 이제 자유롭게 살아남으세요") if eg.rescued else eg.hud_text()
	_objective_text = text
	# "장 1/10: 할 일\n하는 법" → 세 칸으로
	var head := text.get_slice("\n", 0)
	var cut := head.find(": ")
	var parts := [head.left(maxi(cut, 0)), head.substr(cut + 2) if cut >= 0 else head, text.substr(head.length() + 1)]
	for i in 3:
		_objective_lines[i].text = L.wrap_words(_objective_lines[i], parts[i], OBJECTIVE_WIDTH - 30.0)
		_objective_lines[i].visible = not str(parts[i]).is_empty()
	_objective_box.reset_size()
	_objective_box.visible = _objective_box.visible and not text.is_empty()


## 언어를 바꾸면 한 번만 정한 글자(L.set_text)와 목록·안내를 다시 쓴다. 알림·바라보는 대상 안내는 다음에 바뀔 때 새 언어로 나온다.
func _on_language_changed() -> void:
	L.retranslate(self)
	refresh_help()
	_refresh_panel_hints()
	refresh_objective()
	refresh_equip_label()
	if inventory_open:
		_refresh_inventory()
	if crafting_open:
		_refresh_crafting()
	if machine_open:
		refresh_machine()


func get_objective_text() -> String:
	return _objective_text


## "장착: 권총 8/12 (예비 20)" — 총이면 탄창/최대(인벤토리 탄약), 재장전 중이면 표시.
func refresh_equip_label() -> void:
	var p := _player()
	var id: String = p.equipped_id if p != null else ""
	var text := L.t("장착: ") + (L.t("맨손") if id.is_empty() else ItemDB.get_display_name(id))
	var g: Dictionary = p.arms.held_gun() if p != null else {}
	if g.has("bolts"):
		var next: String = p.arms.gun_ammo(id)
		text += "  " + (ItemDB.get_display_name(p.arms.loaded_bolt) if p.arms.get_mag(id) > 0 and not p.arms.loaded_bolt.is_empty() else L.t("장전 안 됨"))
		text += L.t("  (예비 %s x%d)") % [ItemDB.get_display_name(next), p.inventory.count_item(next)]
	elif not g.is_empty():
		text += L.t("  %d/%d (예비 %d)") % [p.arms.get_mag(id), int(g["magazine"]), p.inventory.count_item(str(g["ammo"]))]
	if not g.is_empty():
		if p.arms.is_reloading():
			text += L.t("  재장전 중")
	if p != null and not ItemDB.get_bow(id).is_empty():
		var arrow: String = p.arms.current_arrow()
		text += L.t("  화살 없음") if arrow.is_empty() else "  %s x%d" % [ItemDB.get_display_name(arrow), p.inventory.count_item(arrow)]
		if p.arms.usable_arrows().size() > 1:
			text += L.t("  (%s 바꾸기)") % InputSetup.first_key("reload")
	if p != null and not ItemDB.get_hurl(id).is_empty():
		text += L.t("  (우클릭으로 겨누고 던지기)")
	if p != null and not ItemDB.get_throwable(id).is_empty():
		text += "  x%d" % p.inventory.count_item(id)
	if p != null:
		var dur: Array = p.arms.equipped_durability()
		if int(dur[0]) >= 0:
			text += L.t("  내구도 %d%%") % roundi(100.0 * int(dur[0]) / maxi(1, int(dur[1])))
	_equip_label.text = text


func show_notification(text: String) -> void:
	for n: Label in _notify_box.get_children():
		if n.get_meta("note", "") == text:  # 같은 알림이 쌓이지 않게 새것만 남긴다
			_notify_box.remove_child(n)
			n.queue_free()
	var l := _label(_notify_box, "Note", 16)
	l.set_meta("note", text)
	l.add_theme_stylebox_override("normal", UiTheme.strip(Color(0.04, 0.045, 0.05, 0.78), UiTheme.ACCENT, Vector2(12, 6)))
	l.add_theme_constant_override("outline_size", 0)
	l.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN  # 짧은 알림은 글자만큼만 가린다
	l.text = L.wrap_words(l, text, NOTIFY_WIDTH - 26.0)
	var tw := create_tween()
	tw.tween_interval(NOTIFY_SECONDS + maxi(0, text.length() - NOTIFY_SHORT_CHARS) * NOTIFY_SECONDS_PER_CHAR)
	tw.tween_property(l, "modulate:a", 0.0, 0.5)
	tw.tween_callback(l.queue_free)
	while _notify_box.get_child_count() > 6:
		var old := _notify_box.get_child(0)
		_notify_box.remove_child(old)
		old.queue_free()


func get_prompt_text() -> String:
	return _prompt.text


## 칸마다 "번호. 이름  x개수"(빈 칸 "-"): 칸 아이콘의 말풍선 글과 같다(시험·도구용).
func get_inventory_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _inv_list.item_count:
		var tip := _inv_list.get_item_tooltip(i) if _inv_list.is_item_tooltip_enabled(i) else ""
		out.append("%2d.  %s" % [i + 1, tip if not tip.is_empty() else "-"])
	return out


func _on_focus_changed(prompt: String) -> void:
	_prompt.text = prompt.replace("[E]", "[%s]" % InputSetup.first_key("interact"))
	_prompt.add_theme_stylebox_override("normal", StyleBoxEmpty.new() if prompt.is_empty() else UiTheme.box(Color(0.04, 0.045, 0.05, 0.55), 3, Vector2(12, 3)))
	_prompt.reset_size()


## 화면 아래 조작 안내(바꾼 키 반영).
func refresh_help() -> void:
	var k := InputSetup.first_key
	var move := "%s%s%s%s" % [k.call("move_forward"), k.call("move_left"), k.call("move_back"), k.call("move_right")]
	var line := L.t("%s 이동 · %s 달리기 · %s 웅크리기 · %s 점프 · 좌클릭 공격 · 우클릭 겨누기 · %s 재장전 · %s 줍기/채집/뒤지기 · %s 설계도 · %s 망치 · %s 인벤토리 · %s 제작 · %s 지도 · %s 손전등 · %s/%s 저장·불러오기 · F3 정보 · Esc 메뉴") % [
		move, k.call("sprint"), k.call("crouch"), k.call("jump"), k.call("reload"), k.call("interact"), k.call("toggle_build"), k.call("toggle_hammer"),
		k.call("toggle_inventory"), k.call("toggle_crafting"), k.call("toggle_map"), k.call("toggle_light"), k.call("quick_save"), k.call("quick_load")]
	# 폭에 맞는 줄 수로 고르게 나눈다: 자동 줄바꿈은 한글 낱말 가운데를 자른다
	var font := _help.get_theme_font("font")
	var width := func(t: String) -> float: return font.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, _help.get_theme_font_size("font_size")).x
	var room := _help.offset_right - _help.offset_left
	var rows := maxi(2, ceili(width.call(line) * 1.06 / maxf(1.0, room)))
	var share: float = width.call(line) / rows
	var out: PackedStringArray = [""]
	for part in line.split(" · "):
		var longer := part if out[-1].is_empty() else out[-1] + " · " + part
		if not out[-1].is_empty() and out.size() < rows and width.call(longer) > share * 1.04:
			out.append(part)
		else:
			out[-1] = longer
	_help.text = "\n".join(out)


func get_help_text() -> String:
	return _help.text


## 창 제목의 닫기 안내(바꾼 키 반영, 게임패드는 B).
func _refresh_panel_hints() -> void:
	var k := InputSetup.first_key
	_craft_panel.set_hint(L.t("%s·Esc 닫기 · 더블클릭/Enter로 만들기") % k.call("toggle_crafting"))
	var mh := _mach_panel.find_child("MachineHint", true, false) as Label
	if mh != null:
		mh.text = L.t("더블클릭/Enter: 실행 · %s/Esc: 닫기") % k.call("interact")


func _on_inventory_changed(inv: Inventory) -> void:
	_last_inventory = inv
	refresh_hotbar()
	refresh_equip_label()  # 예비 탄약 수
	refresh_objective()  # 모은 개수
	if inventory_open:
		_refresh_inventory()
	if crafting_open:
		_refresh_crafting()


func _refresh_inventory() -> void:
	var keep := _inv_list.get_selected_items()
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
			_inv_list.add_item("", slot_texture(""))
			_inv_list.set_item_tooltip_enabled(i, false)
		else:
			var n: int = s["count"]
			var dur := _last_inventory.get_durability(i)
			if dur >= 0 and not WornGear.is_pack(s["id"]):  # 무기·도구: 칸에 남은 내구도(%)
				var pct := roundi(100.0 * dur / maxi(1, ItemDB.get_max_durability(s["id"])))
				_inv_list.add_item("%d%%" % pct, slot_texture(s["id"]))
				_inv_list.set_item_tooltip(i, L.t("%s  x%d  내구도 %d/%d") % [ItemDB.get_display_name(s["id"]), n, dur, ItemDB.get_max_durability(s["id"])])
			else:
				_inv_list.add_item("x%d" % n if n > 1 else " ", slot_texture(s["id"]))
				_inv_list.set_item_tooltip(i, "%s  x%d" % [ItemDB.get_display_name(s["id"]), n])
	for i in mini(Inventory.HOTBAR_SLOTS, _inv_list.item_count):
		_inv_list.set_item_custom_bg_color(i, Color(0.91, 0.69, 0.29, 0.16))  # 빠른 칸 줄
	if not keep.is_empty() and keep[0] < _inv_list.item_count:
		_inv_list.select(keep[0])
	_refresh_inv_detail()


func _refresh_gear() -> void:
	var p := _player() as Player
	if inventory_open and p != null:
		gear_panel.refresh(p.gear, slot_texture)
		_refresh_inv_detail()


## 입은 것을 벗어 인벤토리로.
func _on_take_off(slot: String) -> void:
	if _player() != null:
		GameCommands.items.request_take_off(_player(), slot)
		_refresh_gear()


## 고른 칸의 이름·개수와 하는 일(아래 줄), 쓰기·버리기 단추.
func _refresh_inv_detail() -> void:
	var worn := gear_panel.selected_slot()
	var worn_id := ""
	if not worn.is_empty() and _player() is Player:
		worn_id = (_player() as Player).gear.worn_id(worn)
	var sel := _inv_list.get_selected_items()
	var s: Variant = _last_inventory.get_slot(sel[0]) if worn.is_empty() and not sel.is_empty() and _last_inventory != null else null
	_drop_button.disabled = s == null
	_split_button.disabled = s == null or int(s["count"]) < 2
	_split_button.text = "%s (%s)" % [L.t("나누기"), InputSetup.first_key("reload")]
	_drop_button.text = "%s (%s)" % [L.t("버리기"), InputSetup.first_key("drop_item")]
	_use_button.disabled = worn_id.is_empty() and (s == null or not _usable(s["id"]))
	_use_button.text = L.t("벗기") if not worn_id.is_empty() else _use_word(s["id"] if s != null else "")
	_parts_row.show_for(_player() as Player, str(s["id"]) if s != null and worn_id.is_empty() else "")
	if not worn_id.is_empty():
		_inv_detail.text = "%s\n%s" % [ItemDB.get_display_name(worn_id) + L.t("  내구도 %d/%d") % [int((_player() as Player).gear.get_worn(worn)["dur"]), ItemDB.get_max_durability(worn_id)], WornGear.describe(worn_id)]
		return
	if s == null:
		_inv_detail.text = ""
		return
	var id: String = s["id"]
	_inv_detail.text = "%s  x%d" % [ItemDB.get_display_name(id), s["count"]]
	if s.has("dur"):
		_inv_detail.text += L.t("  내구도 %d/%d") % [int(s["dur"]), ItemDB.get_max_durability(id)]
	var facts := L.t("읽으면(더블클릭) 숨긴 물건의 자리가 지도에 표시됩니다") if id == ItemCommands.STASH_NOTE else ItemFacts.describe(id, (_player() as Player).arms.kit.stats(id) if _player() is Player else {})
	if not facts.is_empty():
		_inv_detail.text += "\n" + facts


static func _usable(id: String) -> bool:
	return ItemDB.is_handy(id) or not ItemDB.get_wear(id).is_empty() or not ItemDB.get_part(id).is_empty() or not BlueprintDB.recipe_of(id).is_empty() or not VehicleDB.boat_of_item(id).is_empty() \
		or id in [ItemCommands.STASH_NOTE, ItemCommands.BOTTLE_LETTER, DecorDB.PAINT_CAN, Flashlight.ITEM]


static func _use_word(id: String) -> String:
	if not ItemDB.get_wear(id).is_empty():
		return L.t("입기")
	if not ItemDB.get_part(id).is_empty():
		return L.t("총에 달기")
	return L.t("손에 들기") if not id.is_empty() and GameCommands.items.can_equip(id) else L.t("사용")


## 인벤토리 칸 그림: 어두운 칸 테두리 위에 아이템 아이콘(없는 아이템은 아이템 색 네모).
func slot_texture(item_id: String) -> Texture2D:
	if _slot_tex.has(item_id):
		return _slot_tex[item_id]
	var img := Image.create(SLOT_PX, SLOT_PX, false, Image.FORMAT_RGBA8)
	img.fill(Color(0.32, 0.34, 0.37, 0.9))
	img.fill_rect(Rect2i(2, 2, SLOT_PX - 4, SLOT_PX - 4), Color(0.1, 0.11, 0.12, 0.9))
	if not item_id.is_empty():
		var icon := ItemDB.get_icon_image(item_id)
		if icon != null:
			var ii := icon.duplicate() as Image  # 원본(공유)을 줄이지 않게 복사
			ii.resize(SLOT_PX - 8, SLOT_PX - 8, Image.INTERPOLATE_LANCZOS)
			img.blend_rect(ii, Rect2i(Vector2i.ZERO, ii.get_size()), Vector2i(4, 4))
		else:
			img.fill_rect(Rect2i(14, 14, SLOT_PX - 28, SLOT_PX - 28), ItemDB.get_color(item_id))
	var tex := ImageTexture.create_from_image(img)
	_slot_tex[item_id] = tex
	return tex


## 골절 상태 줄: "다리 골절 (부목 필요)", 부목을 댔으면 나은 정도. 둘 다 다쳤으면 이어서.
func _refresh_fractures(st: SurvivalStats) -> void:
	_fracture_label.visible = not st.fractures.is_empty()
	if not _fracture_label.visible:
		return
	var lines: PackedStringArray = []
	var bare := false
	for part: String in st.fractures:
		var f: Dictionary = st.fractures[part]
		var where := L.t("다리 골절") if part == "leg" else L.t("팔 골절")
		bare = bare or not f["splint"]
		lines.append("%s (%s)" % [where, L.t("아무는 중 %d%%") % floori((1.0 - float(f["left"])) * 100.0) if f["splint"] else L.t("부목 필요")])
	_fracture_label.text = " · ".join(lines)
	_tint(_fracture_label, Color("ff7f7f") if bare else Color("e8d44d"))


## 중독과 방독면 필터 줄. 필터는 독한 공기 속에서나 얼마 안 남았을 때, 가방을 열었을 때 보인다.
func _refresh_air(pl: Player) -> void:
	var st := pl.stats
	var bad := pl.breathing.air > Breathing.NOTICE_AIR
	_toxin_label.visible = st.toxin >= 1.0 or (bad and pl.gear.filter_left() <= 0)
	if _toxin_label.visible:
		var stage := L.t("기침이 남") if st.is_poisoned() else (L.t("독한 공기") if st.toxic_dose > 0.01 else L.t("빠지는 중"))
		if st.is_badly_poisoned():
			stage = L.t("체력 감소!")
		_toxin_label.text = L.t("중독 %d%% (%s)") % [roundi(st.toxin), stage]
		_tint(_toxin_label, Color("ff4d4d") if st.is_badly_poisoned() else (Color("d6c93f") if st.is_poisoned() or st.toxic_dose > 0.01 else Color("a9b36a")))
	var worn := WornGear.is_filter(pl.gear.worn_id("face"))
	var left := pl.gear.filter_left()
	var low := left <= int(st.cfg["toxin"]["filter_warn_sec"])
	_filter_label.visible = worn and (bad or low or inventory_open)
	if _filter_label.visible:
		_filter_label.text = L.t("방독면 필터 %d:%02d") % [left / 60, left % 60] if left > 0 else L.t("방독면 필터가 다 됨")
		_tint(_filter_label, Color("ff7f7f") if low else Color("9fd0c0"))
	_show_mask(1.0 if worn else 0.0)


## 감염·피로 상태 줄(없으면 숨김).
func _refresh_conditions(st: SurvivalStats) -> void:
	_infection_label.visible = st.is_infected() or st.is_immune()
	if st.is_immune():
		_infection_label.text = L.t("백신 효과 %.1f일 남음") % maxf(0.1, st.immune_left / float(WorldTime.cfg["time"]["day_length_sec"]))
		_tint(_infection_label, Color("7fd8e6"))
	elif _infection_label.visible:
		var stage := L.t("항생제 필요")
		var col := Color("e8d44d")
		if st.is_severely_infected():
			stage = L.t("위독! 항생제 필요")
			col = Color("ff4d4d")
		elif st.is_fevered():
			stage = L.t("발열, 항생제 필요")
			col = Color("ff9f43")
		_infection_label.text = L.t("감염 %d%% (%s)") % [maxi(1, roundi(st.infection)), stage]
		_tint(_infection_label, col)
	_comfort_label.visible = st.is_home() or st.rested > 0.0
	if st.is_home():
		_comfort_label.text = L.t("아늑함 %d · 쉬는 중") % roundi(st.comfort)
	elif st.rested > 0.0:
		_comfort_label.text = L.t("푹 쉼 %d:%02d") % [int(st.rested) / 60, int(st.rested) % 60]
	_meal_label.visible = not st.meals.is_empty()
	if _meal_label.visible:
		var fed: PackedStringArray = []
		for kind: String in st.meals:
			fed.append("%s %d:%02d" % [L.t(str(st.cfg["meal"][kind]["name"])), int(st.meals[kind]) / 60, int(st.meals[kind]) % 60])
		_meal_label.text = " · ".join(fed)
	_fatigue_label.visible = st.is_tired()
	if _fatigue_label.visible:
		_fatigue_label.text = L.t("기진맥진! 침대에서 자세요") if st.is_exhausted() else L.t("피곤함 (침대에서 자세요)")
		_tint(_fatigue_label, Color("ff7f7f") if st.is_exhausted() else Color("c9b8ff"))


func get_condition_text() -> String:
	var parts: PackedStringArray = []
	for l: Label in [_fracture_label, _bleed_label, _toxin_label, _infection_label, _fatigue_label]:
		if l.visible:
			parts.append(l.text)
	return " | ".join(parts)


func _process(delta: float) -> void:
	var pl := _player()
	if machine_open:
		_mach_refresh -= delta
		if _mach_refresh <= 0.0:
			_mach_refresh = 0.3
			if pl != null and _mach_piece != null and is_instance_valid(_mach_piece) and pl.get_eye_position().distance_to(_mach_piece.global_position) > 6.0:
				close_machine()
			elif pl != null and _shop != null and is_instance_valid(_shop) and (pl.get_eye_position().distance_to(_shop.global_position) > 6.0 or (_shop.outpost and SafeZone.is_hostile(get_tree()))):
				close_machine()
			else:
				refresh_machine()
	var bm: BuildMode = pl.get("build") if pl != null else null
	var menu_open := bm != null and bm.menu_open()
	_build_label.visible = bm != null and bm.active and not menu_open
	# 원형 메뉴는 화면 가운데를 다 쓴다: 겹치는 안내와 빠른 칸은 비켜 준다
	var blocked := inventory_open or crafting_open or machine_open or map_open
	_prompt.visible = not blocked and not menu_open and not _death_overlay.visible
	_objective_box.visible = not blocked and not menu_open and not _death_overlay.visible and not _objective_text.is_empty()
	_objective_box.offset_top = 210.0 if debug_visible else 16.0
	_equip_label.visible = not blocked and not menu_open and not _death_overlay.visible
	hotbar.visible = not menu_open and not _death_overlay.visible
	if _build_label.visible:
		_build_label.text = "\n".join(bm.status_lines())
	if pl != null and pl.get("stats") != null:
		var st: SurvivalStats = pl.stats
		_bars["health"].value = st.health
		_bars["hunger"].value = st.hunger
		_bars["thirst"].value = st.thirst
		_bars["stamina"].value = st.stamina
		_bars["rest"].value = st.max_of("fatigue") - st.fatigue
		_bars["stamina"].visible = st.stamina < st.max_of("stamina") - 0.5
		_bars["rest"].visible = st.is_tired() or inventory_open
		_bleed_label.visible = st.bleeding
		_refresh_conditions(st)
		if pl is Player:
			_refresh_air(pl as Player)
		_refresh_fractures(st)
		var state := ""
		if st.is_hypothermic():
			state = L.t("  저체온! 체력 감소")
		elif st.is_cold():
			state = L.t("  추움")
		elif st.is_heatstruck():
			state = L.t("  열사병! 체력 감소")
		elif st.is_fevered():
			state = L.t("  발열")
		elif st.is_hot():
			state = L.t("  더움")
		_temp_label.visible = not state.is_empty() or inventory_open
		_temp_label.text = L.t("체온 %.1f°C%s") % [st.body_temp, state]
		_tint(_temp_label, Color("7fb3ff") if st.is_cold() else (Color("ff9f43") if st.is_hot() else Color.WHITE))
	_scope.show_for(pl as Player)
	_refresh_ride(pl as Player)
	var clear := not _scope.visible and not blocked and not _death_overlay.visible
	_dot.visible = clear and pl is Player and (pl as Player).aiming.shows_dot((pl as Player).arms.aim_spec())
	_cross.visible = clear and not _dot.visible
	if pl is Player:
		compass.look((pl as Player).get_aim_direction())
	if _help_left > 0.0:
		_help_left -= delta
	_help.visible = _help_left > 0.0 and not (_death_overlay.visible or _build_label.visible or _ride_label.visible or inventory_open or crafting_open or machine_open or map_open or menu_open)
	_refresh_boss_bar(pl as Node3D)
	_objective_refresh -= delta
	if _objective_refresh <= 0.0:
		_objective_refresh = 0.5
		var zone := SafeZone.find(get_tree())
		_zone_label.text = zone.hud_text() if zone != null else ""
		_zone_label.visible = not _zone_label.text.is_empty()
		var places := PlaceSystem.find(get_tree())
		if places != null and places.current_gen() != null and pl is Player:
			var here := (pl as Player).global_position
			var camps := OutpostSystem.find(get_tree())
			var at := Vector2(here.x, here.z)
			compass.set_marks(places.compass_marks(places.current_gen(), at) + MapScreen.event_marks(get_tree(), at) + (camps.compass_marks(at) if camps != null else []) + ([PlaceSystem._mark(at, (pl as Player).map_pin, MapScreen.PIN_GLYPH, MapScreen.PIN_COLOR)] if (pl as Player).has_map_pin() else []))
		_tint(_zone_label, Color("ff7a5c") if zone != null and zone.hostile_left > 0.0 else Color("9fe08a"))
		# 최종 목표 남은 시간·부품 수
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		if eg != null and eg.called and not eg.rescued:
			refresh_objective()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var raid_txt := rd.hud_text() if rd != null else ""
	_clock_label.text = L.t("%s · %s · 기온 %.0f°C%s%s") % [WorldTime.format_clock(), WorldTime.weather_name(), (pl as Player).senses.local_temperature() if pl is Player else WorldTime.ambient_temperature(), L.t("  (밤)") if WorldTime.is_night() else "", raid_txt]
	if not debug_visible:
		return
	var p := pl as Node3D
	var pos := p.global_position if p != null else Vector3.ZERO
	var zs := get_tree().get_first_node_in_group("zombie_spawner")
	var area := ""
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		area = L.t("\n지역 %s · 청크 %d개") % [cm.gen.area_name(pos.x, pos.z) if cm.gen.atlas.cave_at(pos).is_empty() else L.t(cm.gen.atlas.cave_at(pos)["name"]), cm.chunks.size()]
	_debug.text = L.t("FPS %d\n렌더러 %s · %s\nGPU %s\n위치 %.1f, %.1f, %.1f\n네이티브 모듈 %s\n좀비 %d%s") % [
		Engine.get_frames_per_second(),
		RenderingServer.get_current_rendering_method(),
		RenderingServer.get_current_rendering_driver_name(),
		RenderingServer.get_video_adapter_name(),
		pos.x, pos.y, pos.z,
		NativeStatus.describe(),
		zs.active_count() if zs != null else 0,
		area,
	] + L.t("\n3D 해상도 %d%% · %s") % [roundi(float(Settings.get_value("render_scale")) * 100.0), "FSR" if Settings.uses_fsr() else L.t("단순 확대")]
