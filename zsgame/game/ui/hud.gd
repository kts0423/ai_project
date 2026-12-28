## 화면 UI: 조준점, 상호작용 안내, 알림, 인벤토리 창, 조작법, 디버그(FPS 등).
## 코드로 구성해 씬 파일 없이도 동작한다. 게임 로직은 없고 EventBus 신호만 받는다.
class_name Hud
extends CanvasLayer

const MACHINE_WIDTH := 600.0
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

var bag := HudBag.new(self)  ## 가방과 입은 것 창
var desk := HudDesk.new(self)  ## 기계·보관함·거래·식구 창
var vitals := HudVitals.new(self)  ## 오른쪽 아래 몸 상태
var death := HudDeath.new(self)  ## 쓰러졌을 때의 화면
var ride := HudRide.new(self)  ## 모는 동안의 글
var talk := HudTalk.new(self)  ## 함께 하는 동안의 채팅과 위치 표시
var crew := HudCrew.new(self)  ## 따라다니는 동료
var _prompt := InteractPrompt.new()
var notes := HudNotes.new()
var _focus := ""  # 바라보는 것의 글(단추 이름을 바꾸기 전)
var _dot := Panel.new()  # 붉은 점 조준기의 점
var canvas: Control
var captions := SoundCaptions.new()
var _debug: Label
var _help: Label
var _craft_panel := CraftPanel.new()
var _craft_list: ItemList = _craft_panel.recipes
var _research_list: TechTree = _craft_panel.research
var _mask_shown := -1.0
var _scope := ScopeView.new()
var _cross: ColorRect
var _vignette := ColorRect.new()
var compass := CompassBar.new()
var _help_left := HELP_SECONDS
var _sleep_fade: ColorRect
var _equip_label: Label
var hotbar: Hotbar
var _objective_box: PanelContainer
var _objective_lines: Array[Label] = []  # 장 이름, 할 일, 하는 법
var _objective_text := ""  # 줄을 나누기 전 목표 글
var _clock_label: Label
var _build_label: Label
var _damage_flash: ColorRect
var hit_direction: HitDirection
var _objective_refresh := 0.0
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
	EventBus.harvested.connect(vitals.gains.add)
	EventBus.inventory_changed.connect(_on_inventory_changed)
	EventBus.player_damaged.connect(_on_player_damaged)
	EventBus.player_died.connect(func() -> void: death.set_dead(true))
	EventBus.player_respawned.connect(func() -> void: death.set_dead(false))
	EventBus.equipped_changed.connect(_on_equipped_changed)
	EventBus.gear_changed.connect(func(_g: WornGear) -> void: bag.refresh_gear())
	EventBus.ammo_changed.connect(func(_id: String) -> void: refresh_equip_label())
	EventBus.objective_changed.connect(refresh_objective)
	# 엔딩 화면 뒤로 안내 글이 비치지 않게 숨겼다가, 계속하면 다시 보인다
	EventBus.rescue_arrived.connect(func(_stats: Dictionary) -> void: visible = false)
	EventBus.ui_blocking_changed.connect(func(blocking: bool) -> void:
		if not blocking:
			visible = true)
	EventBus.machine_opened.connect(desk.open_machine)
	EventBus.survivor_opened.connect(desk.open_shop)
	EventBus.settler_opened.connect(desk.open_settler)
	EventBus.game_loaded.connect(func(_slot: String, ok: bool) -> void:
		if ok:
			_help_left = 0.0)  # 이어서 하는 사람에게는 조작 안내를 되풀이하지 않는다
	EventBus.trunk_opened.connect(desk.open_trunk)
	EventBus.pack_opened.connect(desk.open_pack)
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
	canvas = root

	bag.outside.name = "OutsideDrop"
	bag.outside.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	bag.outside.visible = false
	root.add_child(bag.outside)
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
	place(cross, Vector2(0.5, 0.5), Rect2(-2, -2, 4, 4))
	cross.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(cross)
	_dot.name = "RedDot"
	var glow := StyleBoxFlat.new()
	glow.bg_color = Color(1.0, 0.16, 0.1)
	glow.set_corner_radius_all(3)
	glow.shadow_color = Color(1.0, 0.1, 0.05, 0.35)
	glow.shadow_size = 3
	_dot.add_theme_stylebox_override("panel", glow)
	place(_dot, Vector2(0.5, 0.5), Rect2(-2.5, -2.5, 5, 5))
	_dot.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_dot.visible = false
	root.add_child(_dot)

	_prompt.name = "Prompt"
	place(_prompt, Vector2(0.5, 0.5), Rect2(0, 0, 0, 0))
	root.add_child(_prompt)

	root.add_child(notes)

	hotbar = Hotbar.new()
	place(hotbar, Vector2(0.5, 1), Rect2(-220, -14 - Hotbar.CELL, 440, Hotbar.CELL))
	root.add_child(hotbar)
	place(compass, Vector2(0.5, 0), Rect2(-230, 14, 460, 30))
	root.add_child(compass)

	place(map_screen, Vector2(0.5, 0.5), MAP_RECT)
	map_screen.z_index = 5
	root.add_child(map_screen)

	_help = label(root, "Help", 13)
	_help.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_help.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	place(_help, Vector2(0.5, 1), Rect2(-440, -158, 880, 48))
	refresh_help()
	Settings.changed.connect(refresh_help)
	Settings.changed.connect(_refresh_panel_hints)

	_build_label = label(root, "Build", 16)
	_build_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	place(_build_label, Vector2(0.5, 1), Rect2(-350, -268, 700, 160))  # 오른쪽 아래 생존 수치와 겹치지 않게 폭 제한·줄바꿈
	_build_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_build_label.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_build_label.visible = false
	ride.ride_label = label(root, "Ride", 17)
	ride.ride_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	ride.ride_label.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	place(ride.ride_label, Vector2(0.5, 1), Rect2(-350, -230, 700, 100))
	ride.ride_label.visible = false
	root.add_child(ride.fish_bar)
	place(ride.fish_bar, Vector2(0.5, 1), Rect2(-300, -300, 600, 60))
	root.add_child(ride.flight_dial)
	place(ride.flight_dial, Vector2(0.5, 0.5), Rect2(-100, -90, 200, 180))

	_debug = label(root, "Debug", 15)
	_debug.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	place(_debug, Vector2(1, 0), Rect2(-516, 16, 500, 190))
	debug_visible = DevMode.enabled()
	_debug.visible = debug_visible

	bag.build_bag(root)

	place(_craft_panel, Vector2(0.5, 0.5), CRAFT_RECT)
	_craft_panel.tab_changed.connect(_fit_panels)
	root.add_child(_craft_panel)
	_craft_panel.craft_requested.connect(_on_craft)
	_craft_panel.research_requested.connect(_on_research)

	desk.build_desk(root)

	vitals.build_vitals(root)

	# 목표 칸(오른쪽 위): 장 이름, 할 일, 하는 법. 풍경 한가운데를 가리지 않고 밝은 하늘에서도 읽힌다
	_objective_box = PanelContainer.new()
	_objective_box.name = "Objective"
	_objective_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_objective_box.add_theme_stylebox_override("panel", UiTheme.strip(Color(0.04, 0.045, 0.05, 0.6), UiTheme.ACCENT, Vector2(14, 9)))
	place(_objective_box, Vector2(1, 0), Rect2(-OBJECTIVE_WIDTH - 16, 16, OBJECTIVE_WIDTH, 0))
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
	_equip_label = label(root, "Equipped", 16)
	place(_equip_label, Vector2(0.5, 1), Rect2(-240, -Hotbar.CELL - 42, 480, 24))  # 빠른 칸 바로 위
	_equip_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_equip_label.grow_horizontal = Control.GROW_DIRECTION_BOTH  # 글자가 길면(총 + 예비 탄 + 내구도) 양쪽으로
	_equip_label.text = L.t("장착: 맨손")

	_clock_label = label(root, "Clock", 14)
	_clock_label.modulate.a = 0.85
	_clock_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	place(_clock_label, Vector2(0.5, 0), Rect2(-250, 47, 500, 22))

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

	death.build_death(root)
	place(captions, Vector2(0, 1), Rect2(16, -330, 260, 160))
	place(crew, Vector2(0, 1), Rect2(16, -450, HudCrew.WIDTH, 110))
	root.add_child(crew)
	root.add_child(crew.menu)
	root.add_child(captions)
	root.add_child(talk)
	root.resized.connect(_fit_screen)
	for p: Control in [bag.inv_panel, bag.gear_panel, _craft_panel, desk.storage_panel, desk.shop_panel, desk.settler_panel, desk.mach_panel]:
		p.z_index = 5  # 글자를 크게 하면 창이 시계·나침반 자리까지 온다
	_fit_screen()


## 보스 이름과 체력 막대(위 가운데, 목표 안내 아래).
func _build_boss_bar(root: Control) -> void:
	_boss_box = VBoxContainer.new()
	_boss_box.name = "BossBar"
	_boss_box.add_theme_constant_override("separation", 2)
	_boss_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_boss_box.visible = false
	place(_boss_box, Vector2(0.5, 0), Rect2(-210, 84, 420, 44))
	root.add_child(_boss_box)
	_boss_label = label(_boss_box, "BossName", 18)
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
static func place(c: Control, anchor: Vector2, rect: Rect2) -> void:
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
	var w := canvas.size.x
	if w < 1.0:
		return
	var side := HudNotes.WIDTH + 24.0
	var strip := clampf(w - side * 2.0, 300.0, 460.0)
	place(compass, Vector2(0.5, 0), Rect2(-strip * 0.5, 14, strip, 30))
	compass.queue_redraw()
	var middle := w - (STACK_WIDTH + 22.0) * 2.0
	var half := minf(700.0, middle) * 0.5
	place(_build_label, Vector2(0.5, 1), Rect2(-half, -268, half * 2.0, 160))
	place(ride.ride_label, Vector2(0.5, 1), Rect2(-half, -230, half * 2.0, 100))
	half = minf(600.0, middle) * 0.5
	place(ride.fish_bar, Vector2(0.5, 1), Rect2(-half, -300, half * 2.0, 60))
	talk.custom_minimum_size.x = minf(HudTalk.WIDTH, w * 0.5 - 236.0 - 16.0)
	place(talk, Vector2(0, 1), Rect2(16, -160, talk.custom_minimum_size.x, 146))
	half = 440.0 if w >= 1200.0 else middle * 0.5
	place(_help, Vector2(0.5, 1), Rect2(-half, -190, half * 2.0, 80))
	refresh_help()
	_fit_panels()


## 가운데 창들을 화면 안에 넣는다: 목록이 있는 창은 높이·폭을 줄이고, 줄일 수 없는 지도와 나란한 가방 창은 통째로 작게 그린다.
func _fit_panels() -> void:
	var view := canvas.size
	if view.x < 1.0:
		return
	var all := Rect2(Vector2.ONE * EDGE, view - Vector2.ONE * EDGE * 2.0)
	var beside := all  # 가방은 먹고 마시며 생존 수치를 보므로 그 왼쪽까지만
	beside.size.x = view.x - STACK_WIDTH - 22.0 - EDGE
	_fit([bag.gear_panel, bag.inv_panel], [GEAR_RECT, BAG_RECT], beside, true)
	_fit([map_screen], [MAP_RECT], all, true)
	for pair: Array in [[_craft_panel, TREE_RECT if _craft_panel.on_research() else CRAFT_RECT], [desk.storage_panel, CRAFT_RECT],
			[desk.shop_panel, SHOP_RECT], [desk.settler_panel, SETTLER_RECT], [desk.mach_panel, MACHINE_RECT]]:
		_fit([pair[0]], [pair[1]], all, false)
	_clear_stack()
	notes.fit(_notes_area())


## 알림이 창의 제목·탭을 가리지 않게 들어갈 빈 곳.
func _notes_area() -> Rect2:
	var side: float = canvas.size.x * 0.5 + compass.offset_left - 32.0  # 나침반 왼쪽까지
	var free := Rect2(16.0, 16.0 if side > HudNotes.WIDTH - 16.0 else 76.0, HudNotes.WIDTH, INF)
	if not is_covered():
		return free
	if _craft_panel.visible and _craft_panel.on_research():  # 기술 나무는 화면을 거의 채운다: 갈래 단추 옆 제목 줄에 한 줄로
		return Rect2(236.0, 16.0, canvas.size.x - 236.0 - 320.0, 0.0)
	var box := Rect2(INF, INF, 0, 0)
	for c: Control in [bag.gear_panel, bag.inv_panel, map_screen, _craft_panel, desk.storage_panel, desk.shop_panel, desk.settler_panel, desk.mach_panel]:
		if c.visible:
			box.position = box.position.min(c.position)
	if box.position.x > 16.0 + 220.0:  # 창 왼쪽이 넉넉하면 그 안에서 쌓는다
		return Rect2(16.0, 16.0, minf(HudNotes.WIDTH, box.position.x - 24.0), INF)
	return Rect2(16.0, 12.0, maxf(HudNotes.WIDTH, side), box.position.y - 16.0)


## 창들(rects = 화면 가운데에서의 자리)을 area 안에. rigid = 크기를 못 줄이는 창.
func _fit(list: Array[Control], rects: Array[Rect2], area: Rect2, rigid: bool) -> void:
	var whole := rects[0]
	for r in rects:
		whole = whole.merge(r)
	var room := whole.size if rigid else whole.size.min(area.size)
	var s := minf(1.0, minf(area.size.x / room.x, area.size.y / room.y))
	var at := (canvas.size * 0.5 + whole.get_center() * s - room * s * 0.5).clamp(area.position, area.end - room * s)
	for i in list.size():
		list[i].scale = Vector2.ONE * s
		place(list[i], Vector2(0.5, 0.5), Rect2(at - canvas.size * 0.5 + (rects[i].position - whole.position) * s, rects[i].size if rigid else room))


## 넓은 창이 오른쪽 아래 생존 수치를 덮으면 그동안 수치를 감춘다(창 뒤로 비치지 않게).
func _clear_stack() -> void:
	var left := canvas.size.x - STACK_WIDTH - 14.0
	var hidden := false
	for c: Control in [_craft_panel, desk.storage_panel, map_screen, desk.shop_panel, desk.settler_panel, desk.mach_panel]:
		hidden = hidden or c.visible and c.position.x + c.size.x * c.scale.x > left
	vitals.stack.modulate.a = 0.0 if hidden else 1.0


## 창 바탕: 뒤의 풍경에 글이 묻히지 않는 짙은 색과 안쪽 여백.
static func panel_box() -> StyleBoxFlat:
	return UiTheme.box(UiTheme.PANEL, 4, Vector2(14, 12), UiTheme.EDGE, 1)


func _apply_vignette() -> void:
	_mask_shown = -1.0
	show_mask(0.0)


## 방독면을 쓰면 화면 둘레에 유리창 테가 보인다(가장자리 어둡게와 같은 그림이라 더 그리는 비용이 없다).
func show_mask(on: float) -> void:
	if on == _mask_shown:
		return
	_mask_shown = on
	var edge := bool(Settings.get_value("vignette"))
	_vignette.visible = edge or on > 0.0
	(_vignette.material as ShaderMaterial).set_shader_parameter("mask", on)
	(_vignette.material as ShaderMaterial).set_shader_parameter("strength", 0.26 if edge else 0.0)


static func label(parent: Node, n: String, font_size: int) -> Label:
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
	if InputSetup.note_device(event):
		_on_device_changed()
	if (inventory_open or crafting_open or machine_open or map_open) and event.is_action_pressed("toggle_inventory"):
		_unhandled_input(event)


## 키보드와 패드를 바꿔 잡으면 화면의 단추 이름도 바꾼다.
func _on_device_changed() -> void:
	refresh_help()
	_refresh_panel_hints()
	refresh_objective()
	refresh_equip_label()
	bag.refresh_hint()
	_on_focus_changed(_focus)
	if map_open:
		map_screen.refresh()


## 패드의 십자키는 창에서는 고르기, 건축 도구를 들었을 때는 건축이 먼저다.
func _pad_free(event: InputEvent) -> bool:
	var p := player() as Player
	return InputSetup.play_only_pad(event, is_covered() or (p != null and p.build.active))


func _unhandled_input(event: InputEvent) -> void:
	if not is_covered() and (talk.take(event) or ((_pad_free(event) or crew.menu.is_open()) and crew.take(event))):
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("quick_save"):
		SaveSystem.save_game("quicksave")
	elif event.is_action_pressed("quick_load"):
		SaveSystem.load_game("quicksave")
	elif machine_open and (event.is_action_pressed("interact") or event.is_action_pressed("release_mouse") or event.is_action_pressed("toggle_inventory") or event.is_action_pressed("ui_cancel")):
		if Engine.get_process_frames() != desk.mach_opened_frame:
			desk.close_machine()
		get_viewport().set_input_as_handled()
	elif (event.is_action_pressed("toggle_map") and _pad_free(event)) or (map_open and (event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse"))):
		set_map_open(not map_open)
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_inventory"):
		set_inventory_open(not inventory_open)
		get_viewport().set_input_as_handled()
	elif inventory_open and (event.is_action_pressed("drop_item") or (event is InputEventJoypadButton and event.is_action_pressed("interact"))):
		bag.drop_selected(event is InputEventWithModifiers and (event as InputEventWithModifiers).shift_pressed)
		get_viewport().set_input_as_handled()
	elif inventory_open and event.is_action_pressed("reload"):
		bag.ask_split()
		get_viewport().set_input_as_handled()
	elif inventory_open and bag.move_to_hotbar(event):
		get_viewport().set_input_as_handled()
	elif event.is_action_pressed("toggle_crafting") and InputSetup.play_only_pad(event, is_covered()):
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
			desk.close_machine()
		set_inventory_open(false)
		set_crafting_open(false)
	if map_open != open:
		Sfx.play_ui("ui_click")
	map_open = open
	if open:
		map_screen.open()
	else:
		map_screen.visible = false
	update_ui_blocking()


func set_inventory_open(open: bool) -> void:
	if open and map_open:
		set_map_open(false)
	if open and machine_open:
		desk.close_machine()
	if open and crafting_open:
		set_crafting_open(false)
	if inventory_open != open:
		Sfx.play_ui("ui_click")
	inventory_open = open
	bag.inv_panel.visible = open
	bag.gear_panel.visible = open
	bag.outside.visible = open
	hotbar.mouse_filter = Control.MOUSE_FILTER_STOP if open else Control.MOUSE_FILTER_IGNORE
	if open:
		bag.refresh_inventory()
		bag.refresh_gear()
		bag.inv_list.grab_focus()
	update_ui_blocking()


func set_crafting_open(open: bool, at_research := false) -> void:
	if open and map_open:
		set_map_open(false)
	if open and machine_open:
		desk.close_machine()
	if open and inventory_open:
		set_inventory_open(false)
	if crafting_open != open:
		Sfx.play_ui("ui_click")
	crafting_open = open
	_craft_panel.visible = false
	if open:
		_craft_panel.open(player() as Player, _bench(), at_research)
	update_ui_blocking()


## 화면 가운데를 덮는 창이 열려 있는가.
func is_covered() -> bool:
	return inventory_open or crafting_open or machine_open or map_open


func update_ui_blocking() -> void:
	var blocking := is_covered() or talk.typing
	_prompt.visible = not blocking
	_objective_box.visible = not blocking and not _objective_text.is_empty()  # 창과 겹치지 않게
	captions.visible = not blocking
	if not blocking:
		for c in canvas.get_children():
			if c is AmountBox:
				(c as AmountBox).close()
	_fit_panels()
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if is_covered() else Input.MOUSE_MODE_CAPTURED
	EventBus.ui_blocking_changed.emit(blocking)


func player() -> Node:
	return Players.me()


func _on_recipe_activated(index: int) -> void:
	_on_craft(str(_craft_list.get_item_metadata(index)), 1)


func _on_craft(recipe: String, times: int) -> void:
	if player() != null and not recipe.is_empty():
		GameCommands.craft.request_craft(player(), recipe, times)
		_refresh_crafting()


func _bench() -> StructurePiece:
	var p := player() as Player
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs.bench_near(p.global_position) if fs != null and p != null else null


func _refresh_crafting() -> void:
	_craft_panel.refresh(_bench())


func _on_research_activated(index: int) -> void:
	get_research_lines()
	_on_research(_craft_panel.research_ids[index])


func _on_research(id: String) -> void:
	var p := player()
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
	var p := player()
	if p != null:
		hotbar.refresh(p.inventory, p.equipped_id)


## 첫 목표(튜토리얼) 줄. 첫 목표를 다 하면 최종 목표(구조 요청) 줄로 바뀐다.
## 첫 목표 안내가 꺼진 예전 저장은 구조를 요청한 뒤에만(남은 시간) 보인다.
func refresh_objective() -> void:
	var p := player()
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
		bag.refresh_inventory()
	if crafting_open:
		_refresh_crafting()
	if machine_open:
		desk.refresh_machine()


func get_objective_text() -> String:
	return _objective_text


## "장착: 권총 8/12 (예비 20)" — 총이면 탄창/최대(인벤토리 탄약), 재장전 중이면 표시.
func refresh_equip_label() -> void:
	var p := player()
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
	_equip_label.text = InputSetup.device_words(text)


func show_notification(text: String) -> void:
	notes.add(InputSetup.device_words(text))


func get_prompt_text() -> String:
	return _prompt.text


func _on_focus_changed(prompt: String) -> void:
	_focus = prompt
	_prompt.text = InputSetup.device_words(prompt.replace("[E]", "[%s]" % InputSetup.first_key("interact")))


## 화면 아래 조작 안내(바꾼 키 반영).
func refresh_help() -> void:
	var k := InputSetup.first_key
	if InputSetup.on_pad:
		_help.text = L.t("%s 이동 · %s 시점 · %s 달리기 · %s 웅크리기 · %s 점프 · %s 공격·캐기 · %s 겨누기 · %s 재장전 · %s 줍기/뒤지기\n%s 설계도·망치 · %s 가방 · %s 제작 · %s 지도 · %s 동료 · %s 손전등 · LB/RB 빠른 칸 · Menu 저장·설정") % [
			L.t("왼쪽 스틱"), L.t("오른쪽 스틱"), k.call("sprint"), k.call("crouch"), k.call("jump"), k.call("attack"), k.call("build_menu"), k.call("reload"), k.call("interact"),
			k.call("toggle_build"), k.call("toggle_inventory"), k.call("toggle_crafting"), k.call("toggle_map"), k.call("crew"), k.call("toggle_light")]
		return
	var move := "%s%s%s%s" % [k.call("move_forward"), k.call("move_left"), k.call("move_back"), k.call("move_right")]
	var line := L.t("%s 이동 · %s 달리기 · %s 웅크리기 · %s 점프 · 좌클릭 공격·캐기 · 우클릭 겨누기 · %s 재장전 · %s 줍기/뒤지기 · %s 설계도 · %s 망치 · %s 인벤토리 · %s 제작 · %s 지도 · %s 손전등 · %s/%s 저장·불러오기 · F3 정보 · Esc 메뉴") % [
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
	var mh := desk.mach_panel.find_child("MachineHint", true, false) as Label
	if mh != null:
		mh.text = L.t("더블클릭/Enter: 실행 · %s/Esc: 닫기") % k.call("interact")


func _on_inventory_changed(inv: Inventory) -> void:
	bag.last_inventory = inv
	refresh_hotbar()
	refresh_equip_label()  # 예비 탄약 수
	refresh_objective()  # 모은 개수
	if inventory_open:
		bag.refresh_inventory()
	if crafting_open:
		_refresh_crafting()


func _process(delta: float) -> void:
	var pl := player()
	if machine_open:
		desk.watch_machine(delta, pl)
	var bm: BuildMode = pl.get("build") if pl != null else null
	var menu_open := bm != null and bm.menu_open() or crew.menu.is_open()
	_build_label.visible = bm != null and bm.active and not menu_open
	# 원형 메뉴는 화면 가운데를 다 쓴다: 겹치는 안내와 빠른 칸은 비켜 준다
	var blocked := is_covered()
	_prompt.visible = not blocked and not menu_open and not death.death_overlay.visible
	_objective_box.visible = not blocked and not menu_open and not death.death_overlay.visible and not _objective_text.is_empty()
	_objective_box.offset_top = 210.0 if debug_visible else 16.0
	_equip_label.visible = not blocked and not menu_open and not death.death_overlay.visible
	hotbar.visible = not menu_open and not death.death_overlay.visible
	if _build_label.visible:
		_build_label.text = InputSetup.device_words("\n".join(bm.status_lines()))
	if pl != null and pl.get("stats") != null:
		vitals.refresh_vitals(pl, pl.stats)
	_scope.show_for(pl as Player)
	ride.refresh_ride(pl as Player)
	ride.ride_label.text = InputSetup.device_words(ride.ride_label.text)
	crew.refresh(pl as Player, not blocked and not menu_open and not death.death_overlay.visible, delta)
	var clear := not _scope.visible and not blocked and not death.death_overlay.visible
	_dot.visible = clear and pl is Player and (pl as Player).aiming.shows_dot((pl as Player).arms.aim_spec())
	_cross.visible = clear and not _dot.visible
	_prompt.ring = _cross.visible
	if pl is Player:
		compass.look((pl as Player).get_aim_direction())
	if _help_left > 0.0:
		_help_left -= delta
	_help.visible = _help_left > 0.0 and not (death.death_overlay.visible or _build_label.visible or ride.ride_label.visible or inventory_open or crafting_open or machine_open or map_open or menu_open)
	_refresh_boss_bar(pl as Node3D)
	_objective_refresh -= delta
	if _objective_refresh <= 0.0:
		_objective_refresh = 0.5
		var zone := SafeZone.find(get_tree())
		vitals.zone_label.text = zone.hud_text() if zone != null else ""
		vitals.zone_label.visible = not vitals.zone_label.text.is_empty()
		var places := PlaceSystem.find(get_tree())
		if places != null and places.current_gen() != null and pl is Player:
			var here := (pl as Player).global_position
			var camps := OutpostSystem.find(get_tree())
			var at := Vector2(here.x, here.z)
			compass.set_marks(places.compass_marks(places.current_gen(), at) + MapScreen.event_marks(get_tree(), at) + talk.compass_marks(at) + crew.compass_marks(at) + (camps.compass_marks(at) if camps != null else []) + ([PlaceSystem._mark(at, (pl as Player).map_pin, MapScreen.PIN_GLYPH, MapScreen.PIN_COLOR)] if (pl as Player).has_map_pin() else []))
		vitals.tint(vitals.zone_label, Color("ff7a5c") if zone != null and zone.hostile_left > 0.0 else Color("9fe08a"))
		# 최종 목표 남은 시간·부품 수
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		if eg != null and eg.called and not eg.rescued:
			refresh_objective()
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var raid_txt := rd.hud_text() if rd != null else ""
	_clock_label.text = L.t("%s · %s · 기온 %.0f°C%s%s") % [WorldTime.format_clock(), WorldTime.weather_name(), (pl as Player).senses.local_temperature() if pl is Player else WorldTime.ambient_temperature(), L.t("  (밤)") if WorldTime.is_night() else "", raid_txt]
	if debug_visible:
		_refresh_debug(pl as Node3D)


## 개발용 글(왼쪽 위 F3).
func _refresh_debug(p: Node3D) -> void:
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
