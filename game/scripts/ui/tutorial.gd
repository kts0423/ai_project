extends CanvasLayer
## 첫 판 안내: 이동 → 자동 공격·경험치 → 강화 고르기 → 보스·별 조건.
## 플레이어가 실제로 해 보면 다음 단계로 넘어갑니다. 끝나거나 건너뛰면 다시 나오지 않습니다.

const UK := preload("res://scripts/ui/ui_kit.gd")
const BROWN := Color("6b4f3f")

var run
var step := 0
var t := 0.0
var moved := 0.0
var last_pos := Vector2.ZERO
var panel: PanelContainer
var label: Label
var hand: Hand
var done := false


class Hand extends Control:
	var t := 0.0
	var mode := "drag"

	func _process(delta: float) -> void:
		t += delta
		queue_redraw()

	func _draw() -> void:
		var c := size / 2.0
		if mode == "drag":
			var x := sin(t * 2.2) * 90.0
			var y := cos(t * 1.1) * 30.0
			draw_circle(c, 70.0, Color(1, 1, 1, 0.18), true, -1.0, true)
			draw_arc(c, 70.0, 0.0, TAU, 40, Color(1, 1, 1, 0.6), 3.0, true)
			draw_circle(c + Vector2(x, y) * 0.5, 30.0, Color(1, 1, 1, 0.75), true, -1.0, true)
			draw_circle(c + Vector2(x, y) * 0.5 + Vector2(14, 22), 16.0, Color("ffd9c2"), true, -1.0, true)
			draw_arc(c + Vector2(x, y) * 0.5 + Vector2(14, 22), 16.0, 0.0, TAU, 20, BROWN, 3.0, true)


func _ready() -> void:
	layer = 11
	process_mode = Node.PROCESS_MODE_ALWAYS
	var root := Control.new()
	root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.theme = GameData.ui_theme
	add_child(root)
	hand = Hand.new()
	hand.mouse_filter = Control.MOUSE_FILTER_IGNORE
	hand.anchor_left = 0.5
	hand.anchor_right = 0.5
	hand.anchor_top = 0.62
	hand.anchor_bottom = 0.62
	hand.offset_left = -120
	hand.offset_right = 120
	hand.offset_top = -90
	hand.offset_bottom = 90
	root.add_child(hand)
	panel = PanelContainer.new()
	panel.add_theme_stylebox_override("panel", UK.chunky(Color(1, 0.99, 0.95, 0.95), BROWN, 26, 8))
	panel.anchor_left = 0.0
	panel.anchor_right = 1.0
	panel.anchor_top = 1.0
	panel.anchor_bottom = 1.0
	panel.offset_left = 30
	panel.offset_right = -30
	panel.offset_top = -330
	panel.offset_bottom = -120
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(panel)
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 12)
	panel.add_child(hb)
	label = Label.new()
	label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	label.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	label.add_theme_font_size_override("font_size", 28)
	hb.add_child(label)
	var skip := Button.new()
	skip.text = "건너뛰기"
	skip.custom_minimum_size = Vector2(130, 64)
	skip.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	skip.focus_mode = Control.FOCUS_NONE
	skip.add_theme_font_size_override("font_size", 22)
	skip.pressed.connect(finish)
	hb.add_child(skip)
	_show(0)


func _show(s: int) -> void:
	step = s
	t = 0.0
	match s:
		0:
			label.text = "화면을 누른 채 끌거나 WASD·방향키로 말랑이를 움직여 봐요!"
			hand.visible = true
		1:
			label.text = "공격은 자동이에요! 파란 경험치 사탕을 모으면 레벨업. 위험하면 대시(Space·오른쪽 아래 버튼)로 피해요!"
			hand.visible = false
		2:
			label.text = "강화 카드를 하나 골라요 (1·2·3 키 / 터치). 스킬을 Lv.5까지 올리고 짝 패시브를 얻으면 '조합 진화'!"
		3:
			label.text = "3:00에 보스가 나와요. 보스를 잡고, 체력 50% 이상 + 조합 진화 1회면 별 3개!"
	panel.pivot_offset = Vector2(330, 100)
	panel.scale = Vector2(0.9, 0.9)
	create_tween().tween_property(panel, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK)
	Sound.play("click")


func _process(delta: float) -> void:
	if done or run == null:
		return
	t += delta
	# 강화 선택 화면 위에서는 패널을 위쪽으로 옮겨 카드를 가리지 않게
	var lv_open: bool = run.levelup.visible
	panel.offset_top = -1240 if lv_open else -330
	panel.offset_bottom = -1060 if lv_open else -120
	match step:
		0:
			var p: Vector2 = run.player.position
			moved += p.distance_to(last_pos)
			last_pos = p
			if moved > 350.0 and t > 1.0:
				_show(1)
		1:
			if lv_open:
				_show(2)
			elif run.level >= 2 and t > 1.0:
				_show(3)
		2:
			if not lv_open:
				_show(3)
		3:
			if t > 6.0:
				finish()


func finish() -> void:
	if done:
		return
	done = true
	GameData.tutorial_done = true
	GameData.save_game()
	var tw := create_tween()
	tw.tween_property(panel, "modulate:a", 0.0, 0.3)
	tw.tween_callback(queue_free)
