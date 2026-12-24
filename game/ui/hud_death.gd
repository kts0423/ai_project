## 쓰러졌을 때의 화면: 까닭과 기록, 일어날 곳 고르기.
class_name HudDeath
extends RefCounted

var hud: Hud

var death_overlay: ColorRect
var _death_info := Label.new()  ## 쓰러진 까닭과 지금까지의 기록
var _wake_box := VBoxContainer.new()  ## 일어날 곳 고르기(잠자리가 여러 곳일 때)


func _init(h: Hud) -> void:
	hud = h


## 쓰러졌을 때 화면을 덮는 글과 일어날 곳.
func build_death(root: Control) -> void:
	death_overlay = ColorRect.new()
	death_overlay.name = "DeathOverlay"
	death_overlay.color = Color(0.07, 0.01, 0.01, 0.82)
	death_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	death_overlay.visible = false
	root.add_child(death_overlay)
	var dl := UiTheme.title("쓰러졌습니다", 44)
	Hud.place(dl, Vector2(0.5, 0.5), Rect2(-300, -190, 600, 60))
	death_overlay.add_child(dl)
	_death_info.add_theme_font_size_override("font_size", 18)
	Hud.place(_death_info, Vector2(0.5, 0.5), Rect2(-300, -122, 600, 80))
	death_overlay.add_child(_death_info)
	for l: Label in [dl, _death_info]:
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_wake_box.name = "WakePlaces"
	_wake_box.add_theme_constant_override("separation", 8)
	Hud.place(_wake_box, Vector2(0.5, 0.5), Rect2(-230, -20, 460, 240))
	death_overlay.add_child(_wake_box)


func is_death_screen_visible() -> bool:
	return death_overlay.visible


func set_dead(dead: bool) -> void:
	death_overlay.visible = dead
	_fill_wake_places(dead)
	hud.vitals.stack.visible = not dead
	if dead:
		var p := hud.player() as Player
		var eg := hud.get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		_death_info.text = (p.waking.death_cause() if p != null else "") + "\n" + L.t("%d일째") % WorldTime.day \
			+ (" · " + L.t("플레이 %s") % UiTheme.span(SaveSystem.play_sec) if SaveSystem.play_sec >= 60.0 else "") \
			+ (" · " + L.t("쓰러뜨린 좀비 %d") % eg.kills if eg != null else "")
		var bags := DeathBags.find(hud.get_tree())
		if bags != null and bags.drop_on_death:
			_death_info.text += "\n" + L.t("가방의 물건은 쓰러진 자리에 남았습니다. 지도에서 ◆를 찾으세요")
		hud.set_map_open(false)
		if hud.machine_open:
			hud.desk.close_machine()
		hud.set_inventory_open(false)
		hud.set_crafting_open(false)
		if DisplayServer.get_name() != "headless":
			Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	elif DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


## 잠자리가 두 곳 이상이면 어디서 일어날지 단추로 보인다. 첫 단추(마지막으로 잔 곳)는 R 키와 같다.
func _fill_wake_places(dead: bool) -> void:
	for n in _wake_box.get_children():
		_wake_box.remove_child(n)
		n.queue_free()
	var camps := OutpostSystem.find(hud.get_tree()) if hud.is_inside_tree() else null
	var p := hud.player() as Player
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
