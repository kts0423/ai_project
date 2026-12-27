## 방 규칙을 고르는 칸들(방을 열 때와 연 뒤 모두). 바꾸면 바로 방장의 설정에 남고, 열린 방이면 손님에게도 간다.
class_name RuleBox
extends VBoxContainer

var foes := OptionButton.new()
var _ticks: Dictionary = {}  # 규칙 -> CheckBox


## opening = 방을 여는 창인가(연구를 따로 할지는 그때만 정한다).
func _init(opening: bool) -> void:
	add_theme_constant_override("separation", 6)
	foes.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	for t: String in RoomRules.FOES:
		foes.add_item("")
	foes.item_selected.connect(func(i: int) -> void: Net.set_rule("together_foes", i))
	add_child(RoomForm.row("적의 수", foes))
	if opening:
		_tick("own_tech", "연구와 설계도를 각자 익히기")
	_tick("guests_tear_down", "손님도 지은 것을 철거할 수 있게")
	_tick("friendly_fire", "서로의 공격에 다치기")
	refresh()


func _tick(rule: String, msgid: String) -> void:
	var c := CheckBox.new()
	L.set_text(c, msgid)
	c.toggled.connect(func(on: bool) -> void: Net.set_rule(rule, on))
	_ticks[rule] = c
	add_child(c)


## 언어가 바뀌었거나 설정이 바뀌었을 때.
func refresh() -> void:
	for i in RoomRules.FOES.size():
		foes.set_item_text(i, L.t(RoomRules.FOES[i]))
	foes.select(clampi(int(Settings.get_value("together_foes")), 0, 2))
	for rule: String in _ticks:
		(_ticks[rule] as CheckBox).set_pressed_no_signal(bool(Settings.get_value(rule)))
