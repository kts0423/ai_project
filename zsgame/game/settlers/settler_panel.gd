## 기지에 사는 생존자 창: 지금 상태, 맡길 일 고르기, 거래, 돌려보내기.
class_name SettlerPanel
extends PanelContainer

signal job_chosen(job: String)
signal trade_pressed
signal leave_pressed

const WIDTH := 640.0

var jobs: Dictionary = {}  # 일 → Button
var _title := Label.new()
var _state := Label.new()
var _needs := Label.new()
var _done := Label.new()
var _leave := Button.new()
var _sure := 0.0


func _init() -> void:
	name = "SettlerPanel"
	visible = false
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 7)
	add_child(vb)
	_title.add_theme_font_size_override("font_size", 22)
	vb.add_child(_title)
	for l: Label in [_state, _needs, _done]:
		l.add_theme_font_size_override("font_size", 16)
		l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		l.custom_minimum_size.x = WIDTH - 24.0
		vb.add_child(l)
	_state.add_theme_color_override("font_color", Color(1.0, 0.92, 0.6))
	var group := ButtonGroup.new()
	for id: String in SettlerDB.jobs():
		var b := Button.new()
		b.toggle_mode = true
		b.button_group = group
		b.alignment = HORIZONTAL_ALIGNMENT_LEFT
		b.custom_minimum_size.y = 50
		b.add_theme_font_size_override("font_size", 16)
		b.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		b.pressed.connect(func() -> void: job_chosen.emit(id))
		vb.add_child(b)
		jobs[id] = b
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	vb.add_child(row)
	var trade := Button.new()
	L.set_text(trade, "거래하기")
	trade.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	trade.custom_minimum_size.y = 40
	trade.pressed.connect(func() -> void: trade_pressed.emit())
	row.add_child(trade)
	_leave.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_leave.custom_minimum_size.y = 40
	_leave.pressed.connect(_on_leave)
	row.add_child(_leave)


func open(sys: SettlerSystem, s: Settler) -> void:
	_sure = 0.0
	visible = true
	refresh(sys, s)
	(jobs[s.job] as Button).grab_focus()


func refresh(sys: SettlerSystem, s: Settler) -> void:
	_title.text = s.full_name()
	_state.text = sys.status_text(s)
	var meals := SettlerJobs.meals_in(sys.stores_of(s))
	var hunger := L.t("배고픔 (일이 느려짐)") if s.is_hungry() else L.t("다음 끼니까지 %d시간") % ceili(s.fed / 60.0)
	_needs.text = L.t("체력 %d%% · %s · 보관함의 음식 %d끼 · 잠자리 아늑함 %d · 일하는 빠르기 %d%%") % [roundi(s.health / SettlerDB.num("health", "max") * 100.0), hunger, floori(meals), roundi(s.cozy), roundi(s.work_rate() * 100.0)]
	var text := SettlerSystem.tally_text(s)
	_done.text = L.t("오늘 한 일: %s") % (text if text != "" else L.t("아직 없음"))
	for id: String in jobs:
		var b: Button = jobs[id]
		var star := L.t(" ★ 잘하는 일") if SettlerDB.has_perk(s.role, id) else ""
		b.text = "%s%s\n%s" % [SettlerDB.job_name(id), star, L.t(str(SettlerDB.cfg()["jobs"][id]["desc"]))]
		b.set_pressed_no_signal(s.job == id)
	_leave.text = L.t("정말 돌려보내기 (한 번 더 누르기)") if _sure > 0.0 else L.t("마을로 돌려보내기")


func _process(delta: float) -> void:
	_sure = maxf(0.0, _sure - delta)


func _on_leave() -> void:
	if _sure > 0.0:
		leave_pressed.emit()
	else:
		_sure = 4.0
		_leave.text = L.t("정말 돌려보내기 (한 번 더 누르기)")
