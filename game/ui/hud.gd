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
const OBJECTIVE_WIDTH := 520.0  # 넓으면 왼쪽 알림과 겹친다
## 오른쪽 아래 묶음(얻은 물건 → 몸 상태 → 생존 수치)의 폭. 가운데 창들의 오른쪽 끝(x 1040)과 겹치지 않는다.
const STACK_WIDTH := 204.0
## 조작 안내 줄은 시작하고 이만큼(초)만 보인다. 그 뒤에는 설정의 키 설정에서 본다.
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
var gear_panel := GearPanel.new()
## 인벤토리 칸 그림(테두리 + 아이콘) 캐시: 아이템 id("" = 빈 칸) -> ImageTexture
var _slot_tex: Dictionary = {}
const INV_COLUMNS := 6
const SLOT_PX := 56
var _debug: Label
var _help: Label
var _last_inventory: Inventory
var _craft_panel: PanelContainer
var _craft_list: ItemList
## 제작·연구 목록의 순서: 창을 열 때와 연구를 마쳤을 때만 정한다(열어 둔 동안 줄이 움직이면 잘못 누르기 쉽다)
var _craft_order: PackedStringArray = []
var _research_order: PackedStringArray = []
var _research_title: Label
var _research_list: ItemList
var _bars: Dictionary = {}
var _bleed_label: Label
var _infection_label: Label
var _fatigue_label: Label
var _comfort_label: Label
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
var _objective_label: Label
var _objective_text := ""  # 줄을 나누기 전 목표 글
var _death_overlay: ColorRect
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
var _picking := false  # 기계 창에서 제작법 목록을 연 상태
var _objective_refresh := 0.0
var _mach_opened_frame := -1
const BOSS_BAR_DISTANCE := 60.0
## 연구 목록에서 뜯어보기 줄의 값 앞에 붙는 표시
const ANALYZE := "analyze:"
const GROW_BENCH := "bench"
var _boss_box: VBoxContainer
var _boss_label: Label
var _boss_bar: ProgressBar


func _ready() -> void:
	layer = 10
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

	_prompt = _label(root, "Prompt", 20)
	_prompt.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_place(_prompt, Vector2(0.5, 0.5), Rect2(-300, 36, 600, 32))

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

	_place(map_screen, Vector2(0.5, 0.5), Rect2(-306, -352, 612, 704))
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
	_place(_inv_panel, Vector2(0.5, 0.5), Rect2(-240, -258, 480, 516))
	_inv_panel.visible = false
	root.add_child(_inv_panel)
	var vb := VBoxContainer.new()
	_inv_panel.add_child(vb)
	var title := Label.new()
	title.name = "InventoryTitle"
	title.text = L.t("인벤토리")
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
			GameCommands.request_sort_bag(_player()))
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
	_inv_list.item_activated.connect(_on_inventory_activated)
	_inv_list.item_selected.connect(func(_i: int) -> void:
		gear_panel.list.deselect_all()
		_refresh_inv_detail())
	vb.add_child(_inv_list)
	_inv_detail = Label.new()
	_inv_detail.name = "SlotDetail"
	_inv_detail.add_theme_font_size_override("font_size", 17)
	_inv_detail.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vb.add_child(_inv_detail)
	var inv_hint := Label.new()
	L.set_text(inv_hint, "더블클릭/Enter: 먹기·입기·장착 · 숫자 1~6: 고른 물건을 빠른 칸(첫 줄)으로")
	inv_hint.add_theme_font_size_override("font_size", 14)
	inv_hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vb.add_child(inv_hint)

	_place(gear_panel, Vector2(0.5, 0.5), Rect2(-602, -258, 352, 516))
	gear_panel.add_theme_stylebox_override("panel", panel_box())
	gear_panel.visible = false
	root.add_child(gear_panel)
	gear_panel.take_off_requested.connect(_on_take_off)
	gear_panel.slot_selected.connect(func() -> void:  # 두 목록 가운데 한쪽만 골라진 상태로
		_inv_list.deselect_all()
		_refresh_inv_detail())
	_inv_list.focus_neighbor_left = _inv_list.get_path_to(gear_panel.list)
	gear_panel.list.focus_neighbor_right = gear_panel.list.get_path_to(_inv_list)

	_craft_panel = PanelContainer.new()
	_craft_panel.add_theme_stylebox_override("panel", panel_box())
	_craft_panel.name = "CraftingPanel"
	_place(_craft_panel, Vector2(0.5, 0.5), Rect2(-460, -268, 860, 536))  # 연구 줄이 길어(특히 영어) 넓다. 오른쪽 끝은 생존 수치(오른쪽 아래)와 겹치지 않게
	_craft_panel.visible = false
	root.add_child(_craft_panel)
	var cvb := VBoxContainer.new()
	_craft_panel.add_child(cvb)
	var ctitle := Label.new()
	ctitle.name = "CraftingTitle"
	ctitle.text = L.t("제작")
	ctitle.add_theme_font_size_override("font_size", 20)
	cvb.add_child(ctitle)
	_craft_list = ItemList.new()
	_craft_list.name = "Recipes"
	_craft_list.allow_search = false  # 글자 키는 창 여닫기에 쓴다
	_craft_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_craft_list.add_theme_font_size_override("font_size", 17)
	_craft_list.fixed_icon_size = Vector2i(28, 28)
	_craft_list.item_activated.connect(_on_recipe_activated)
	cvb.add_child(_craft_list)
	_research_title = Label.new()
	L.set_text(_research_title, "연구  (작업대 근처 · 더블클릭/Enter로 연구)")
	_research_title.add_theme_font_size_override("font_size", 20)
	cvb.add_child(_research_title)
	_research_list = ItemList.new()
	_research_list.name = "Research"
	_research_list.allow_search = false
	_research_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_research_list.add_theme_font_size_override("font_size", 16)
	_research_list.item_activated.connect(_on_research_activated)
	cvb.add_child(_research_list)

	_mach_panel = PanelContainer.new()
	_mach_panel.add_theme_stylebox_override("panel", panel_box())
	_mach_panel.name = "MachinePanel"
	_place(_mach_panel, Vector2(0.5, 0.5), Rect2(-MACHINE_WIDTH * 0.5, -250, MACHINE_WIDTH, 500))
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
	_place(shop_panel, Vector2(0.5, 0.5), Rect2(-400, -270, 760, 540))
	root.add_child(shop_panel)
	shop_panel.trade_requested.connect(_on_trade)
	shop_panel.invite_requested.connect(_on_invite)
	settler_panel.add_theme_stylebox_override("panel", panel_box())
	_place(settler_panel, Vector2(0.5, 0.5), Rect2(-320, -270, 640, 540))
	root.add_child(settler_panel)
	settler_panel.job_chosen.connect(_on_settler_job)
	settler_panel.trade_pressed.connect(func() -> void:
		if is_instance_valid(_settler):
			open_shop(_settler))
	settler_panel.leave_pressed.connect(_on_settler_leave)
	storage_panel.add_theme_stylebox_override("panel", panel_box())
	_place(storage_panel, Vector2(0.5, 0.5), Rect2(-460, -280, 880, 560))
	root.add_child(storage_panel)
	storage_panel.requested.connect(_on_storage)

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
	_infection_label = _status("Infection")
	_fatigue_label = _status("Fatigue")
	_comfort_label = _status("Comfort")
	_tint(_comfort_label, Color("ffc98a"))
	for spec: Array in [["rest", Color("8e7cc3"), true], ["stamina", Color("e3c65b"), true], ["health", Color("7fa03c"), false], ["thirst", Color("3f86b5"), false], ["hunger", Color("bf6a35"), false]]:
		var bar := VitalBar.new(spec[0], spec[1], spec[2])
		_stack.add_child(bar)
		_bars[spec[0]] = bar

	_objective_label = _label(root, "Objective", 17)
	_place(_objective_label, Vector2(0.5, 0), Rect2(-OBJECTIVE_WIDTH * 0.5, 72, OBJECTIVE_WIDTH, 56))  # 나침반·시계 아래(왼쪽 위는 알림)
	_objective_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_objective_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_objective_label.add_theme_color_override("font_color", Color(1.0, 0.92, 0.6))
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
	_death_overlay.color = Color(0.15, 0, 0, 0.75)
	_death_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_death_overlay.visible = false
	root.add_child(_death_overlay)
	var dl := Label.new()
	L.set_text(dl, "사망했습니다\nR 키(게임패드 A)를 눌러 다시 일어나기")
	dl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	dl.add_theme_font_size_override("font_size", 30)
	_place(dl, Vector2(0.5, 0.5), Rect2(-300, -150, 600, 100))
	_death_overlay.add_child(dl)
	_wake_box.name = "WakePlaces"
	_wake_box.add_theme_constant_override("separation", 8)
	_place(_wake_box, Vector2(0.5, 0.5), Rect2(-230, -30, 460, 240))
	_death_overlay.add_child(_wake_box)


## 보스 이름과 체력 막대(위 가운데, 목표 안내 아래).
func _build_boss_bar(root: Control) -> void:
	_boss_box = VBoxContainer.new()
	_boss_box.name = "BossBar"
	_boss_box.add_theme_constant_override("separation", 2)
	_boss_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_boss_box.visible = false
	_place(_boss_box, Vector2(0.5, 0), Rect2(-210, 128, 420, 44))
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
	_ride_label.visible = p != null and p.is_mounted() and not p.stats.dead
	if not _ride_label.visible:
		return
	if p.mount != null:
		_ride_label.text = _horse_text(p.mount)
		return
	if p.driving != null:
		_ride_label.text = _vehicle_text(p.driving)
		return
	var sys := p.riding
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
	var gate := GameCommands.garage_ahead(_player())
	var keys := [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("jump"), InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")]
	if gate != null:  # 이때 좌클릭은 경적이 아니라 문이다
		top += "\n" + L.t("[좌클릭] 차고 문 %s") % (L.t("닫기") if gate.is_open else L.t("열기"))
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
	_boss_box.offset_top = maxf(128.0, _objective_label.offset_top + _objective_label.get_minimum_size().y + 6.0)  # 목표가 여러 줄이면 그 아래로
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


## 창 바탕: 뒤의 풍경에 글이 묻히지 않는 짙은 색과 안쪽 여백.
static func panel_box() -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = Color(0.1, 0.11, 0.12, 0.88)
	box.border_color = Color(0.42, 0.44, 0.47, 0.6)
	box.set_border_width_all(1)
	box.set_corner_radius_all(6)
	box.set_content_margin_all(10)
	return box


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
	_vignette.visible = bool(Settings.get_value("vignette"))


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
	if open:
		_refresh_inventory()
		_refresh_gear()
		_inv_list.grab_focus()
	_update_ui_blocking()


func set_crafting_open(open: bool) -> void:
	if open and map_open:
		set_map_open(false)
	if open and machine_open:
		close_machine()
	if open and inventory_open:
		set_inventory_open(false)
	if crafting_open != open:
		Sfx.play_ui("ui_click")
	crafting_open = open
	_craft_panel.visible = open
	if open:
		_sort_crafting()
		_refresh_crafting()
		_craft_list.get_v_scroll_bar().value = 0.0
		_research_list.get_v_scroll_bar().value = 0.0
		_craft_list.grab_focus()
	_update_ui_blocking()


func _update_ui_blocking() -> void:
	var blocking := inventory_open or crafting_open or machine_open or map_open
	_prompt.visible = not blocking
	_objective_label.visible = not blocking  # 창과 겹치지 않게
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if blocking else Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(blocking)


# --- 기계 창 ---

func open_machine(piece: Node) -> void:
	if not piece is StructurePiece:
		return
	if bool(MachineDB.get_def(piece.type).get("workbench", false)):
		set_crafting_open(true)  # 작업대는 제작·연구 창
		return
	if inventory_open:
		set_inventory_open(false)
	if crafting_open:
		set_crafting_open(false)
	_trunk = null
	_close_shop()
	_close_settler()
	_mach_piece = piece
	_picking = false
	machine_open = true
	_place(_mach_panel, Vector2(0.5, 0.5), Rect2(-MACHINE_WIDTH * 0.5, -250, MACHINE_WIDTH, 500))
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


func _on_trunk(p: Player, kind: String, item: String, half: bool) -> void:
	Sfx.play_ui("ui_click")
	match kind:
		"take":
			GameCommands.request_trunk_take(p, _trunk, item, ceili(storage_panel.held_count(item) * 0.5) if half else -1)
		"put":
			GameCommands.request_trunk_put(p, _trunk, item, ceili(p.inventory.count_item(item) * 0.5) if half else -1)
		"put_all":
			GameCommands.request_trunk_put_all(p, _trunk)
		"unload":
			GameCommands.request_unload(p, _trunk)
		"sort_bag":
			GameCommands.request_sort_bag(p)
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
		GameCommands.request_settler_job(_player(), _settler, job)
	refresh_machine()


func _on_settler_leave() -> void:
	if is_instance_valid(_settler) and GameCommands.request_settler_leave(_player(), _settler):
		close_machine()


func _on_invite() -> void:
	if is_instance_valid(_shop) and GameCommands.request_invite(_player(), _shop):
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
	var sel := _mach_list.get_selected_items()
	var keep := sel[0] if not sel.is_empty() else -1
	_mach_actions = info.get("actions", [])
	if _picking:
		_mach_actions = [{"label": L.t("◂ 돌아가기"), "kind": "pick_back"}]
		_mach_actions.append_array(fs.recipe_actions(_mach_piece.piece_id, p.inventory if p != null else null, p.tech if p != null else null))
	_mach_list.clear()
	for a: Dictionary in _mach_actions:
		_mach_list.add_item(str(a["label"]), ItemDB.get_icon(str(a.get("item", ""))) if a.has("item") else null)
	if keep >= 0 and keep < _mach_list.item_count:
		_mach_list.select(keep)


## 연 기계가 보관함인가(보관함 창을 쓴다).
func _store_open() -> bool:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs != null and _mach_piece != null and StorageNet.is_store(fs.sim.get_machine(_mach_piece.piece_id))


func _on_storage(kind: String, item: String, half: bool) -> void:
	var p := _player()
	if p != null and is_instance_valid(_trunk):
		_on_trunk(p, kind, item, half)
		return
	if p == null or _mach_piece == null or not is_instance_valid(_mach_piece):
		return
	Sfx.play_ui("ui_click")
	var qty := -1
	match kind:
		"take":
			if half:
				qty = ceili(storage_panel.held_count(item) * 0.5)
			if storage_panel.around:
				GameCommands.request_take_around(p, _mach_piece, item, qty)
			else:
				GameCommands.request_machine_take(p, _mach_piece, item, qty)
		"put":
			if half:
				qty = ceili(p.inventory.count_item(item) * 0.5)
			GameCommands.request_machine_insert(p, _mach_piece, item, qty)
		"put_all":
			GameCommands.request_machine_insert_all(p, _mach_piece)
		"put_away":
			GameCommands.request_put_away(p, _mach_piece)
		"tidy":
			GameCommands.request_tidy(p, _mach_piece)
		"group":
			GameCommands.request_store_group(p, _mach_piece, item)
		"sort_bag":
			GameCommands.request_sort_bag(p)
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
	GameCommands.request_trade(p, _shop, index, times)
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
			GameCommands.request_machine_insert(p, _mach_piece, str(a["item"]))
		"insert_all":
			GameCommands.request_machine_insert_all(p, _mach_piece)
		"take":
			GameCommands.request_machine_take(p, _mach_piece, str(a["item"]))
		"recipe":
			GameCommands.request_machine_recipe(p, _mach_piece, str(a["recipe"]))
			_show_picking(false)
		"pick_recipe":
			_show_picking(true)
		"pick_back":
			_show_picking(false)
		"filter":
			GameCommands.request_sorter_filter(p, _mach_piece, int(a["link"]), str(a["filter"]))
		"toggle":
			GameCommands.request_machine_toggle(p, _mach_piece)
		"service":
			GameCommands.request_bay_service(p, _mach_piece, a["car"])
		"unload_car":
			GameCommands.request_bay_unload(p, _mach_piece, a["car"])
		"call_rescue":
			GameCommands.request_call_rescue(p, _mach_piece)
	refresh_machine()


func _show_picking(on: bool) -> void:
	_picking = on
	_mach_list.deselect_all()
	_mach_list.get_v_scroll_bar().value = 0.0


func _player() -> Node:
	return get_tree().get_first_node_in_group("player")


func _on_inventory_activated(index: int) -> void:
	var p := _player()
	if p != null:
		GameCommands.request_use_slot(p, index)
		_refresh_inventory()


## 인벤토리 창에서 숫자 키: 고른 칸의 물건을 그 번호의 빠른 칸으로 옮긴다(있던 것과 맞바꿈).
func _move_to_hotbar(event: InputEvent) -> bool:
	for i in Inventory.HOTBAR_SLOTS:
		if not event.is_action_pressed("hotbar_%d" % (i + 1)):
			continue
		var sel := _inv_list.get_selected_items()
		if not sel.is_empty() and GameCommands.request_move_slot(_player(), sel[0], i):
			_inv_list.select(i)
			_refresh_inv_detail()
		return true
	return false


## 인벤토리 창에서 버리기 키: 고른 칸을 통째로(one = 하나만) 앞에 던져 버린다.
func _drop_selected(one := false) -> void:
	var sel := _inv_list.get_selected_items()
	if not sel.is_empty() and _player() != null:
		GameCommands.request_drop(_player(), sel[0], 1 if one else -1)
		_refresh_inv_detail()


func _on_recipe_activated(index: int) -> void:
	var p := _player()
	if p != null:
		GameCommands.request_craft(p, _craft_list.get_item_metadata(index))
		_refresh_crafting()


## 지금 만들 수 있는 것 → 재료가 모자란 것 → 연구가 필요한 것. 연구는 할 수 있는 것부터, 끝난 것은 맨 뒤.
func _sort_crafting() -> void:
	var p := _player()
	if p == null:
		return
	var ranked: Array = []
	for id in CraftingDB.get_recipe_ids():
		var locked: bool = not str(p.tech.lock_reason("recipes", id)).is_empty()
		ranked.append([2 if locked else (0 if CraftingDB.has_inputs(p.inventory, id) else 1), ranked.size(), id])
	_craft_order = _ids_by_rank(ranked)
	var level := _bench_level(p)
	ranked = []
	for id in TechDB.order:
		if not TechDB.get_tech(id)["start"]:
			ranked.append([_research_state(p, id, level)[0], ranked.size(), id])
	_research_order = _ids_by_rank(ranked)


static func _ids_by_rank(ranked: Array) -> PackedStringArray:
	ranked.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]))
	var out: PackedStringArray = []
	for r: Array in ranked:
		out.append(r[2])
	return out


func _bench_level(p: Node) -> int:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var bench := fs.bench_near(p.global_position) if fs != null else null
	return MachineDB.bench_level(bench.type) if bench != null else 0


## 연구 하나의 [순서(0 = 바로 할 수 있음 ~ 4 = 끝남), 꼬리표].
func _research_state(p: Node, id: String, level: int) -> Array:
	if p.tech.unlocked.has(id):
		return [4, L.t("[완료]")]
	var block: String = p.tech.research_block(id)
	if not block.is_empty():
		return [3, "[%s]" % block]
	if level > 0 and level < TechDB.bench_of(id) or level == 0 and TechDB.bench_of(id) > 1:
		return [2, L.t("[%d단계 작업대 필요]") % TechDB.bench_of(id)]
	var has_all := true
	var cost: Dictionary = TechDB.get_tech(id)["cost"]
	for item: String in cost:
		has_all = has_all and p.inventory.count_item(item) >= int(cost[item])
	if level == 0:
		return [0 if has_all else 1, L.t("[작업대 근처에서]")]
	return [0, L.t("[연구 가능]")] if has_all else [1, L.t("[재료 부족]")]


## 다시 채워도 고른 줄과 보던 곳을 지킨다(같은 것을 이어서 만들 때).
func _refill(list: ItemList, fill: Callable) -> void:
	var sel := list.get_selected_items()
	var keep: Variant = list.get_item_metadata(sel[0]) if not sel.is_empty() else null
	var scroll := list.get_v_scroll_bar().value
	list.clear()
	fill.call()
	for i in list.item_count:
		if keep != null and list.get_item_metadata(i) == keep:
			list.select(i)
	list.get_v_scroll_bar().set_deferred("value", scroll)


func _refresh_crafting() -> void:
	if _craft_order.is_empty():
		_sort_crafting()
	_refill(_craft_list, _fill_recipes)
	_refill(_research_list, _fill_research)


func _fill_recipes() -> void:
	var p := _player()
	for id in _craft_order:
		var need: String = p.tech.lock_reason("recipes", id) if p != null else ""
		var ok: bool = p != null and need.is_empty() and CraftingDB.has_inputs(p.inventory, id)
		var tag := "[%s]" % p.tech.lock_text("recipes", id) if not need.is_empty() else (L.t("[가능]") if ok else L.t("[재료 부족]"))
		var inputs: Dictionary = CraftingDB.get_recipe(id)["inputs"]
		var i := _craft_list.add_item("%s  ←  %s   %s" % [CraftingDB.get_display_name(id), BuildMode.have_text(p, inputs) if p != null else CraftingDB.describe_inputs(id), tag], _recipe_icon(id))
		_craft_list.set_item_metadata(i, id)
		_craft_list.set_item_custom_fg_color(i, Color(0.95, 0.95, 0.9) if ok else (Color(0.5, 0.5, 0.5) if need.is_empty() else Color(0.55, 0.45, 0.35)))


## 연구 목록: 새 게임(진행 요소 켜짐)에서만 보인다.
func _fill_research() -> void:
	var p := _player()
	var on: bool = p != null and p.tech.enabled
	_research_title.visible = on
	_research_list.visible = on
	if not on:
		return
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var bench := fs.bench_near(p.global_position) if fs != null else null
	var level := MachineDB.bench_level(bench.type) if bench != null else 0
	var near := level > 0
	_add_bench_row(p, bench)
	for id in _research_order:
		var t := TechDB.get_tech(id)
		var st := _research_state(p, id, level)
		var done: bool = st[0] == 4
		# 줄이 길면 끝이 잘리므로 꼬리표와 재료를 설명보다 앞에 적는다
		var i := _research_list.add_item("%s %s  ←  %s — %s" % [st[1], L.t(t["name"]), StructureDB.cost_text(t["cost"]) if done else BuildMode.have_text(p, t["cost"]), L.t(t["desc"])])
		_research_list.set_item_metadata(i, id)
		_research_list.set_item_custom_fg_color(i, Color(0.6, 0.85, 0.6) if done else (Color(0.95, 0.95, 0.9) if st[0] == 0 and near else Color(0.5, 0.5, 0.5)))
	# 설계도로 배우는 것: 같은 물건이 있으면 뜯어보고 배울 수 있다
	for recipe: String in BlueprintDB.all():
		var c := BlueprintDB.analyze_cost(recipe)
		var done: bool = not p.tech.can_learn(recipe)
		var has_all: bool = p.inventory.count_item(BlueprintDB.sample_of(recipe)) >= 1 and p.inventory.count_item(BlueprintDB.CURRENCY) >= int(c[BlueprintDB.CURRENCY])
		var tag := L.t("[완료]") if done else (L.t("[작업대 근처에서]") if not near else (L.t("[뜯어보기 가능]") if has_all else L.t("[재료 부족]")))
		var i := _research_list.add_item(L.t("뜯어보기 — %s 제작법  ←  %s   %s") % [CraftingDB.get_display_name(recipe), StructureDB.cost_text(c), tag])
		_research_list.set_item_metadata(i, ANALYZE + recipe)
		_research_list.set_item_custom_fg_color(i, Color(0.6, 0.85, 0.6) if done else (Color(0.95, 0.95, 0.9) if has_all and near else Color(0.5, 0.5, 0.5)))


## 연구 목록 첫 줄: 곁의 작업대를 다음 단계로 키우기.
func _add_bench_row(p: Node, bench: StructurePiece) -> void:
	var nxt := MachineDB.next_stage(bench.type) if bench != null else {}
	if nxt.is_empty():
		return
	var ok := true
	for item: String in nxt["cost"]:
		ok = ok and p.inventory.count_item(item) >= int(nxt["cost"][item])
	var i := _research_list.add_item(L.t("▲ 작업대 키우기: %s → %s  ←  %s   %s") % [bench.display_name(), MachineDB.machine_name(nxt["type"]), BuildMode.have_text(p, nxt["cost"]), L.t("[가능]") if ok else L.t("[재료 부족]")])
	_research_list.set_item_metadata(i, GROW_BENCH)
	_research_list.set_item_custom_fg_color(i, Color(1.0, 0.85, 0.45) if ok else Color(0.7, 0.62, 0.42))


func _on_research_activated(index: int) -> void:
	var p := _player()
	if p != null:
		var id: String = _research_list.get_item_metadata(index)
		if id == GROW_BENCH:
			GameCommands.request_upgrade_bench(p)
		elif id.begins_with(ANALYZE):
			GameCommands.request_analyze(p, id.trim_prefix(ANALYZE))
		else:
			GameCommands.request_research(p, id)
		_sort_crafting()
		_refresh_crafting()


func get_research_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _research_list.item_count:
		out.append(_research_list.get_item_text(i))
	return out


func get_clock_text() -> String:
	return _clock_label.text


func get_crafting_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _craft_list.item_count:
		out.append(_craft_list.get_item_text(i))
	return out


func is_death_screen_visible() -> bool:
	return _death_overlay.visible


func _set_dead(dead: bool) -> void:
	_death_overlay.visible = dead
	_fill_wake_places(dead)
	if dead:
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
	if list.size() < 2:
		return
	var head := Label.new()
	L.set_text(head, "또는 일어날 곳 고르기")
	head.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_wake_box.add_child(head)
	for i in list.size():
		var w: Dictionary = list[i]
		var b := Button.new()
		b.custom_minimum_size.y = 40
		b.text = L.t("%s · 쓰러진 곳에서 %dm") % [w["name"], roundi(w["distance"])] + (L.t(" · 마지막으로 잔 곳") if i == 0 else "")
		b.disabled = true
		b.pressed.connect(func() -> void:
			if p.stats.dead:
				p.respawn_after_death(int(w["id"])))
		_wake_box.add_child(b)
	var first := _wake_box.get_child(1) as Button
	get_tree().create_timer(Player.WAKE_GUARD).timeout.connect(func() -> void:
		if not is_instance_valid(first) or first.get_parent() != _wake_box:
			return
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
	_objective_label.text = L.wrap_words(_objective_label, text, OBJECTIVE_WIDTH)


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
	var g := ItemDB.get_gun(id)
	if not g.is_empty() and p != null:
		text += L.t("  %d/%d (예비 %d)") % [p.get_mag(id), int(g["magazine"]), p.inventory.count_item(str(g["ammo"]))]
		if p.is_reloading():
			text += L.t("  재장전 중")
	if p != null and not ItemDB.get_bow(id).is_empty():
		var arrow: String = p.current_arrow()
		text += L.t("  화살 없음") if arrow.is_empty() else "  %s x%d" % [ItemDB.get_display_name(arrow), p.inventory.count_item(arrow)]
		if p.usable_arrows().size() > 1:
			text += L.t("  (%s 바꾸기)") % InputSetup.first_key("reload")
	if p != null and not ItemDB.get_throwable(id).is_empty():
		text += "  x%d" % p.inventory.count_item(id)
	if p != null:
		var dur: Array = p.equipped_durability()
		if int(dur[0]) >= 0:
			text += L.t("  내구도 %d%%") % roundi(100.0 * int(dur[0]) / maxi(1, int(dur[1])))
	_equip_label.text = text


func show_notification(text: String) -> void:
	var l := _label(_notify_box, "Note", 17)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.text = L.wrap_words(l, text, NOTIFY_WIDTH)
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


## 화면 아래 조작 안내(바꾼 키 반영).
func refresh_help() -> void:
	var k := InputSetup.first_key
	var move := "%s%s%s%s" % [k.call("move_forward"), k.call("move_left"), k.call("move_back"), k.call("move_right")]
	var line := L.t("%s 이동 · %s 달리기 · %s 웅크리기 · %s 점프 · 좌클릭 공격 · 우클릭 겨누기 · %s 재장전 · %s 줍기/채집/뒤지기 · %s 설계도 · %s 망치 · %s 인벤토리 · %s 제작 · %s 지도 · %s 손전등 · %s/%s 저장·불러오기 · F3 정보 · Esc 메뉴") % [
		move, k.call("sprint"), k.call("crouch"), k.call("jump"), k.call("reload"), k.call("interact"), k.call("toggle_build"), k.call("toggle_hammer"),
		k.call("toggle_inventory"), k.call("toggle_crafting"), k.call("toggle_map"), k.call("toggle_light"), k.call("quick_save"), k.call("quick_load")]
	# 두 줄로 나눈다: 자동 줄바꿈은 한글 낱말 가운데를 자른다
	var parts := line.split(" · ")
	_help.text = line
	var half := 0
	for i in parts.size():
		half += parts[i].length() + 3
		if half >= line.length() / 2:
			_help.text = " · ".join(parts.slice(0, i + 1)) + "\n" + " · ".join(parts.slice(i + 1))
			break


func get_help_text() -> String:
	return _help.text


## 창 제목의 닫기 안내(바꾼 키 반영, 게임패드는 B).
func _refresh_panel_hints() -> void:
	var k := InputSetup.first_key
	var inv_t := _inv_panel.find_child("InventoryTitle", true, false) as Label
	if inv_t != null:
		inv_t.text = L.t("인벤토리  (%s·Esc 닫기 · 더블클릭/Enter 사용)") % k.call("toggle_inventory")
	var craft_t := _craft_panel.find_child("CraftingTitle", true, false) as Label
	if craft_t != null:
		craft_t.text = L.t("제작  (%s·Esc 닫기 · 더블클릭/Enter로 제작)") % k.call("toggle_crafting")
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
			if dur >= 0:  # 무기·도구: 칸에 남은 내구도(%)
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
		GameCommands.request_take_off(_player(), slot)
		_refresh_gear()


## 고른 칸의 이름·개수(아래 줄). 입는 것이면 막는 정도도 적는다.
func _refresh_inv_detail() -> void:
	var worn := gear_panel.selected_slot()
	if not worn.is_empty():
		var g: WornGear = (_player() as Player).gear if _player() is Player else null
		var id := g.worn_id(worn) if g != null else ""
		_inv_detail.text = "" if id.is_empty() else "%s\n%s" % [ItemDB.get_display_name(id) + L.t("  내구도 %d/%d") % [int(g.get_worn(worn)["dur"]), ItemDB.get_max_durability(id)], WornGear.describe(id)]
		return
	var sel := _inv_list.get_selected_items()
	var s: Variant = _last_inventory.get_slot(sel[0]) if not sel.is_empty() and _last_inventory != null else null
	_inv_detail.text = "%s  x%d" % [ItemDB.get_display_name(s["id"]), s["count"]] if s != null else ""
	if s != null:
		_inv_detail.text += "   " + L.t("[%s] 버리기") % InputSetup.key_text("drop_item")
		if s["id"] == GameCommands.STASH_NOTE:
			_inv_detail.text += "\n" + L.t("읽으면(더블클릭) 숨긴 물건의 자리가 지도에 표시됩니다")
	if s != null and s.has("dur"):
		_inv_detail.text += L.t("  내구도 %d/%d") % [int(s["dur"]), ItemDB.get_max_durability(s["id"])]
	if s != null and not ItemDB.get_wear(s["id"]).is_empty():
		_inv_detail.text += "\n" + WornGear.describe(s["id"])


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


## 제작 목록 아이콘 = 만들어지는 첫 아이템.
func _recipe_icon(recipe_id: String) -> Texture2D:
	var outs: Dictionary = CraftingDB.get_recipe(recipe_id).get("outputs", {})
	return ItemDB.get_icon(str(outs.keys()[0])) if not outs.is_empty() else null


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
	_fatigue_label.visible = st.is_tired()
	if _fatigue_label.visible:
		_fatigue_label.text = L.t("기진맥진! 침대에서 자세요") if st.is_exhausted() else L.t("피곤함 (침대에서 자세요)")
		_tint(_fatigue_label, Color("ff7f7f") if st.is_exhausted() else Color("c9b8ff"))


func get_condition_text() -> String:
	var parts: PackedStringArray = []
	for l: Label in [_fracture_label, _bleed_label, _infection_label, _fatigue_label]:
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
	_prompt.visible = not blocked and not menu_open
	_objective_label.visible = not blocked and not menu_open
	_equip_label.visible = not blocked and not menu_open
	hotbar.visible = not menu_open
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
		_refresh_fractures(st)
		var state := ""
		if st.is_hypothermic():
			state = L.t("  저체온! 체력 감소")
		elif st.is_cold():
			state = L.t("  추움")
		elif st.is_fevered():
			state = L.t("  발열")
		elif st.is_hot():
			state = L.t("  더움")
		_temp_label.visible = not state.is_empty() or inventory_open
		_temp_label.text = L.t("체온 %.1f°C%s") % [st.body_temp, state]
		_tint(_temp_label, Color("7fb3ff") if st.is_cold() else (Color("ff9f43") if st.is_hot() else Color.WHITE))
	_scope.show_for(pl as Player)
	_refresh_ride(pl as Player)
	_cross.visible = not _scope.visible
	if pl is Player:
		compass.look((pl as Player).get_aim_direction())
	if _help_left > 0.0:
		_help_left -= delta
	_help.visible = _help_left > 0.0 and not (_build_label.visible or _ride_label.visible or inventory_open or crafting_open or machine_open or map_open or menu_open)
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
			compass.set_marks(places.compass_marks(places.current_gen(), at) + (camps.compass_marks(at) if camps != null else []))
		_tint(_zone_label, Color("ff7a5c") if zone != null and zone.hostile_left > 0.0 else Color("9fe08a"))
		# 최종 목표 남은 시간·부품 수
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		if eg != null and eg.called and not eg.rescued:
			refresh_objective()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var raid_txt := rd.hud_text() if rd != null else ""
	_clock_label.text = L.t("%s · %s · 기온 %.0f°C%s%s") % [WorldTime.format_clock(), WorldTime.weather_name(), (pl as Player).local_temperature() if pl is Player else WorldTime.ambient_temperature(), L.t("  (밤)") if WorldTime.is_night() else "", raid_txt]
	if not debug_visible:
		return
	var p := pl as Node3D
	var pos := p.global_position if p != null else Vector3.ZERO
	var zs := get_tree().get_first_node_in_group("zombie_spawner")
	var area := ""
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		area = L.t("\n지역 %s · 청크 %d개") % [cm.gen.area_name(pos.x, pos.z) if cm.gen.cave_at(pos).is_empty() else L.t(cm.gen.cave_at(pos)["name"]), cm.chunks.size()]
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
