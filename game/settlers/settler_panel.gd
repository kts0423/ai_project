## 기지에 사는 생존자 창: 지금 상태, 맡은 일(집안일·농사·전투 동료, 또는 한 가지만), 동료에게 명령, 거래, 돌려보내기.
class_name SettlerPanel
extends PanelContainer

signal job_chosen(job: String)
signal order_given(what: String)
signal pack_pressed
signal trade_pressed
signal leave_pressed

const WIDTH := 640.0
const INK := Color(0.93, 0.93, 0.9)

var jobs: Dictionary = {}  # 일 → Button
var orders: Dictionary = {}  # 명령("bag" = 짐 열기) → Button
var _title := Label.new()
var _state := Label.new()
var _needs := Label.new()
var _done := Label.new()
var _about := Label.new()
var _single := Label.new()
var _crew := GridContainer.new()
var _leave := Button.new()
var _sure := 0.0


func _init() -> void:
	name = "SettlerPanel"
	visible = false
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 9)
	add_child(vb)
	_title.add_theme_font_size_override("font_size", 22)
	vb.add_child(_title)
	for l: Label in [_state, _needs, _done]:
		_text(vb, l)
	_state.add_theme_color_override("font_color", Color(1.0, 0.92, 0.6))
	var group := ButtonGroup.new()
	var big := _row(vb)
	for id: String in SettlerDB.roles():
		var b := _job_button(big, id, group, 74, 17)
		b.icon = SettlerDB.job_icon(id)
		b.add_theme_constant_override("icon_max_width", 36)
	_text(vb, _single)
	_single.modulate = Color(1, 1, 1, 0.75)
	var small := _row(vb)
	for id: String in SettlerDB.jobs():
		if not jobs.has(id):
			_job_button(small, id, group, 36, 16)
	_text(vb, _about)
	_about.custom_minimum_size.y = 46
	_crew.columns = 3  # 글이 길어도 그림이 줄지 않게 두 줄로
	_crew.add_theme_constant_override("h_separation", 6)
	_crew.add_theme_constant_override("v_separation", 6)
	vb.add_child(_crew)
	for what: String in ["follow", "stay", "free", "quiet", "home", "bag"]:
		var b := Button.new()
		b.icon = SettlerDB.icon(HudCrew.ORDERS[what][0])
		b.add_theme_constant_override("icon_max_width", 24)
		b.add_theme_font_size_override("font_size", 14)
		b.custom_minimum_size.y = 38
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.pressed.connect(func() -> void:
			if what == "bag":
				pack_pressed.emit()
			else:
				order_given.emit(what))
		_crew.add_child(b)
		orders[what] = b
	var gap := Control.new()
	gap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vb.add_child(gap)
	var row := _row(vb)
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


static func _row(parent: Node) -> HBoxContainer:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 6)
	parent.add_child(h)
	return h


static func _text(parent: Node, l: Label) -> void:
	l.add_theme_font_size_override("font_size", 16)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.custom_minimum_size.x = WIDTH - 40.0
	parent.add_child(l)


func _job_button(parent: Node, id: String, group: ButtonGroup, tall: float, px: int) -> Button:
	var b := Button.new()
	b.toggle_mode = true
	b.button_group = group
	b.custom_minimum_size.y = tall
	b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b.add_theme_font_size_override("font_size", px)
	b.pressed.connect(func() -> void: job_chosen.emit(id))
	parent.add_child(b)
	jobs[id] = b
	return b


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
	_single.text = L.t("한 가지만 맡기기")
	for id: String in jobs:
		var b: Button = jobs[id]
		b.text = SettlerDB.job_name(id) + (" ★" if SettlerDB.has_perk(s.role, id) else "")
		b.tooltip_text = SettlerDB.job_desc(id) + (L.t(" ★ 잘하는 일") if SettlerDB.has_perk(s.role, id) else "")
		b.set_pressed_no_signal(s.job == id)
	_about.text = "%s: %s" % [SettlerDB.job_name(s.job), SettlerDB.job_desc(s.job)]
	_crew.visible = s.job == "escort"
	if _crew.visible:
		_refresh_crew(sys, s)
	_leave.text = L.t("정말 돌려보내기 (한 번 더 누르기)") if _sure > 0.0 else L.t("마을로 돌려보내기")


## 지금 따르는 명령은 눌린 것처럼, 할 수 없는 것은 흐리게.
func _refresh_crew(sys: SettlerSystem, s: Settler) -> void:
	var p := Players.me()
	for what: String in orders:
		var b: Button = orders[what]
		b.text = L.t(HudCrew.ORDERS[what][1])
		var now: bool = {"follow": s.order == "follow", "stay": s.order == "stay", "free": s.is_escorting() and not s.quiet, "quiet": s.is_escorting() and s.quiet, "home": s.order == "home", "bag": false}[what]
		var why := "" if what == "bag" or p == null else SettlerCrew.order_block(sys, s, p, what)
		b.disabled = now or why != ""
		b.tooltip_text = why if why != "" else L.t(HudCrew.ORDERS[what][2])


func _process(delta: float) -> void:
	_sure = maxf(0.0, _sure - delta)


func _on_leave() -> void:
	if _sure > 0.0:
		leave_pressed.emit()
	else:
		_sure = 4.0
		_leave.text = L.t("정말 돌려보내기 (한 번 더 누르기)")
