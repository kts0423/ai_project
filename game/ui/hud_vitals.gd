## 오른쪽 아래의 몸 상태: 막대와 상태 줄(출혈·골절·중독·감염·피로·체온 …).
class_name HudVitals
extends RefCounted

var hud: Hud

var _bars: Dictionary = {}
var _bleed_label: Label
var _infection_label: Label
var _toxin_label: Label
var _filter_label: Label
var _fatigue_label: Label
var _comfort_label: Label
var _meal_label: Label
var _fracture_label: Label
var stack: VBoxContainer
var gains: GainFeed
var _temp_label: Label
var zone_label: Label


func _init(h: Hud) -> void:
	hud = h


## 오른쪽 아래의 몸 상태.
func build_vitals(root: Control) -> void:
	# 오른쪽 아래: 위에서부터 얻은 물건, 몸 상태(있을 때만), 가는 줄(스태미나·휴식), 체력·물·음식
	stack = VBoxContainer.new()
	stack.name = "Bars"
	stack.alignment = BoxContainer.ALIGNMENT_END
	stack.add_theme_constant_override("separation", 3)
	stack.mouse_filter = Control.MOUSE_FILTER_IGNORE
	Hud.place(stack, Vector2(1, 1), Rect2(-Hud.STACK_WIDTH - 14, -434, Hud.STACK_WIDTH, 420))
	root.add_child(stack)
	gains = GainFeed.new()
	stack.add_child(gains)
	zone_label = _status("Zone")
	_temp_label = _status("BodyTemp")
	_fracture_label = _status("Fracture")
	_bleed_label = _status("Bleeding")
	L.set_text(_bleed_label, "출혈 중 (붕대 필요)")
	tint(_bleed_label, Color("ff4d4d"))
	_toxin_label = _status("Toxin")
	_filter_label = _status("Filter")
	_infection_label = _status("Infection")
	_fatigue_label = _status("Fatigue")
	_meal_label = _status("Meal")
	tint(_meal_label, Color("b6dc8a"))
	_comfort_label = _status("Comfort")
	tint(_comfort_label, Color("ffc98a"))
	for spec: Array in [["rest", Color("8e7cc3"), true], ["stamina", Color("e3c65b"), true], ["health", Color("7fa03c"), false], ["thirst", Color("3f86b5"), false], ["hunger", Color("bf6a35"), false]]:
		var bar := VitalBar.new(spec[0], spec[1], spec[2])
		stack.add_child(bar)
		_bars[spec[0]] = bar


## 몸 상태 한 줄(오른쪽 아래, 있을 때만 보임): 색 바탕에 글자. 색은 _tint로 정한다.
func _status(n: String) -> Label:
	var l := Hud.label(stack, n, 14)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.custom_minimum_size = Vector2(Hud.STACK_WIDTH, 0)
	l.add_theme_constant_override("outline_size", 0)
	var box := StyleBoxFlat.new()
	box.set_content_margin_all(4)
	box.content_margin_left = 9
	box.border_width_left = 4
	l.add_theme_stylebox_override("normal", box)
	tint(l, Color.WHITE)
	l.visible = false
	return l


## 상태 줄의 색: 어두운 바탕 + 왼쪽 색 띠.
func tint(l: Label, c: Color) -> void:
	var box := l.get_theme_stylebox("normal") as StyleBoxFlat
	if box.border_color == c:
		return  # 매 프레임 불려도 다시 그리지 않게
	box.border_color = c
	box.bg_color = Color(c.r * 0.34, c.g * 0.34, c.b * 0.34, 0.78)
	l.add_theme_color_override("font_color", c.lerp(Color.WHITE, 0.6))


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
	tint(_fracture_label, Color("ff7f7f") if bare else Color("e8d44d"))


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
		tint(_toxin_label, Color("ff4d4d") if st.is_badly_poisoned() else (Color("d6c93f") if st.is_poisoned() or st.toxic_dose > 0.01 else Color("a9b36a")))
	var worn := WornGear.is_filter(pl.gear.worn_id("face"))
	var left := pl.gear.filter_left()
	var low := left <= int(st.cfg["toxin"]["filter_warn_sec"])
	_filter_label.visible = worn and (bad or low or hud.inventory_open)
	if _filter_label.visible:
		_filter_label.text = L.t("방독면 필터 %d:%02d") % [left / 60, left % 60] if left > 0 else L.t("방독면 필터가 다 됨")
		tint(_filter_label, Color("ff7f7f") if low else Color("9fd0c0"))
	hud.show_mask(1.0 if worn else 0.0)


## 감염·피로 상태 줄(없으면 숨김).
func _refresh_conditions(st: SurvivalStats) -> void:
	_infection_label.visible = st.is_infected() or st.is_immune()
	if st.is_immune():
		_infection_label.text = L.t("백신 효과 %.1f일 남음") % maxf(0.1, st.immune_left / float(WorldTime.cfg["time"]["day_length_sec"]))
		tint(_infection_label, Color("7fd8e6"))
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
		tint(_infection_label, col)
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
		tint(_fatigue_label, Color("ff7f7f") if st.is_exhausted() else Color("c9b8ff"))


func get_condition_text() -> String:
	var parts: PackedStringArray = []
	for l: Label in [_fracture_label, _bleed_label, _toxin_label, _infection_label, _fatigue_label]:
		if l.visible:
			parts.append(l.text)
	return " | ".join(parts)


## 막대와 상태 줄을 새로 쓴다.
func refresh_vitals(pl: Node, st: SurvivalStats) -> void:
	_bars["health"].value = st.health
	_bars["hunger"].value = st.hunger
	_bars["thirst"].value = st.thirst
	_bars["stamina"].value = st.stamina
	_bars["rest"].value = st.max_of("fatigue") - st.fatigue
	_bars["stamina"].visible = st.stamina < st.max_of("stamina") - 0.5
	_bars["rest"].visible = st.is_tired() or hud.inventory_open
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
	_temp_label.visible = not state.is_empty() or hud.inventory_open
	_temp_label.text = L.t("체온 %.1f°C%s") % [st.body_temp, state]
	tint(_temp_label, Color("7fb3ff") if st.is_cold() else (Color("ff9f43") if st.is_hot() else Color.WHITE))
