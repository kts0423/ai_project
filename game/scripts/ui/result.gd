extends Control
## 한 판 결과 화면: 회전하는 햇살, 별 3개가 하나씩 쾅! 박히는 연출, 코인이 촤라락 올라가는 보상감.

signal retry_pressed
signal menu_pressed

const UK := preload("res://scripts/ui/ui_kit.gd")
const UD := preload("res://scripts/ui/ui_draw.gd")
const BROWN := Color("6b4f3f")
const U := preload("res://scripts/run/upgrades.gd")
const SI := preload("res://scripts/ui/skill_icons.gd")

var stats: Dictionary = {}
var coin_label: Label
var stars_ctl: BigStars
var confetti
var rank_label: Label


class BigStars extends Control:
	const UD := preload("res://scripts/ui/ui_draw.gd")
	const A := preload("res://scripts/run/fx_atlas.gd")
	var got: Array = [false, false, false]
	var shown: Array = [0.0, 0.0, 0.0]  # 0..1 등장 진행도
	var t := 0.0

	func _process(delta: float) -> void:
		t += delta
		queue_redraw()

	func _draw() -> void:
		var gap := 150.0
		var cx := size.x / 2.0
		for i in 3:
			var c := Vector2(cx + (i - 1) * gap, size.y / 2.0 + (0.0 if i == 1 else 18.0))
			var r := 62.0 if i == 1 else 50.0
			UD.draw_star(self, c, r, false)
			var k: float = shown[i]
			if got[i] and k > 0.0:
				var s := 1.0 + (1.0 - k) * 1.6
				var tex := A.texture()
				A.glow_at(self, tex, c, r * 2.2, Color(1, 0.9, 0.4, 0.5 * k))
				UD.draw_star(self, c, r * s, true)
				var tw := 0.5 + 0.5 * sin(t * 4.0 + i)
				A.quad(self, tex, A.STAR, c + Vector2(r * 0.55, -r * 0.6), Vector2(14 * tw, 0), Vector2(0, 14 * tw), Color(1, 1, 1, k))


func _ready() -> void:
	theme = GameData.ui_theme
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var victory: bool = stats.get("victory", false)
	var endless: bool = stats.get("mode", "normal") == "endless"
	var daily: bool = stats.get("mode", "normal") == "daily"
	var bg := ColorRect.new()
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	if victory:
		bg.material = UK.material(UK.SKY, {"top_col": Color("ffd98a"), "bottom_col": Color("fff3d6"), "glow_col": Color(1, 1, 0.92, 0.5)})
	else:
		bg.material = UK.material(UK.SKY, {"top_col": Color("b9c3e8"), "bottom_col": Color("ece6f4"), "glow_col": Color(1, 1, 1, 0.25)})
	add_child(bg)
	var rays := ColorRect.new()
	rays.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	rays.mouse_filter = Control.MOUSE_FILTER_IGNORE
	rays.material = UK.material(UK.SUNBURST, {"ray_col": Color(1, 1, 1, 0.55 if victory else 0.25), "center": Vector2(0.5, 0.24)})
	add_child(rays)

	var center := CenterContainer.new()
	center.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(center)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 14)
	center.add_child(box)

	var stage: int = stats.get("stage", 1)
	if daily:
		var dm: Dictionary = GameData.DAILY_MODS.get(stats.get("daily_mod", ""), {"name": "?"})
		var dl := UK.outlined_label("오늘의 도전 · %s · STAGE %d" % [dm["name"], stage], 30, Color.WHITE, BROWN, 10)
		dl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		box.add_child(dl)
	elif not endless:
		var sl := UK.outlined_label("STAGE %d · %s%s" % [stage, GameData.STAGE_NAMES[stage - 1], "  (어려움)" if stats.get("hard", false) else ""], 30, Color.WHITE, BROWN, 10)
		sl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		box.add_child(sl)

	var title := UK.outlined_label("", 84, Color("ffb627") if victory else Color("9aa5c8"), BROWN, 20)
	title.text = "모험 성공!" if victory else ("무한 모드 종료" if endless else "말랑이가 지쳤어요")
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title.add_theme_color_override("font_shadow_color", Color(0.3, 0.2, 0.1, 0.35))
	title.add_theme_constant_override("shadow_offset_y", 8)
	if victory:
		title.material = UK.shine(0.0, 0.7, 0.45)
	box.add_child(title)

	if not endless and not daily:
		stars_ctl = BigStars.new()
		stars_ctl.custom_minimum_size = Vector2(560, 160)
		stars_ctl.got = stats.get("stars", [false, false, false])
		box.add_child(stars_ctl)
		var sd := Label.new()
		var parts: Array[String] = []
		for i in 3:
			parts.append(("★ " if stars_ctl.got[i] else "☆ ") + GameData.STAR_DESC[i])
		sd.text = "   ".join(parts)
		sd.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		sd.add_theme_font_size_override("font_size", 20)
		sd.add_theme_color_override("font_color", Color("7a5f50"))
		box.add_child(sd)

	var card := PanelContainer.new()
	card.add_theme_stylebox_override("panel", UK.glass(0.85, 30))
	box.add_child(card)
	var cbox := VBoxContainer.new()
	cbox.add_theme_constant_override("separation", 6)
	card.add_child(cbox)
	var rec: Dictionary = stats.get("records", {})
	if endless:
		_stat_line(cbox, "생존 시간", GameData.format_time(stats.get("time", 0.0)), rec.get("endless_time", false))
		_stat_line(cbox, "처치한 보스", "%d마리" % stats.get("bosses", 0), rec.get("endless_bosses", false))
	else:
		_stat_line(cbox, "생존 시간", GameData.format_time(stats.get("time", 0.0)), rec.get("time", false))
	_stat_line(cbox, "도달 레벨", "Lv.%d" % stats.get("level", 1), rec.get("level", false))
	_stat_line(cbox, "처치 수", str(stats.get("kills", 0)), rec.get("kills", false))

	var bonus_text := "주운 코인 %d" % stats.get("coins_raw", 0)
	if victory:
		var fw: int = int(stats.get("first_win", 0))
		var dr: int = int(stats.get("daily_reward", 0))
		bonus_text += " + 클리어 보너스 %d" % (int(stats.get("bonus", 0)) - fw - dr)
		if fw > 0:
			bonus_text += "\n오늘 첫 클리어 보너스 +%d" % fw
		if dr > 0:
			bonus_text += "\n오늘의 도전 성공 보상 +%d" % dr
	elif endless and int(stats.get("bonus", 0)) > 0:
		bonus_text += " + 보스 보너스 %d" % stats.get("bonus", 0)
	if int(stats.get("new_stars", 0)) > 0:
		bonus_text += "\n새 별 %d개 → +%d코인" % [stats["new_stars"], stats["new_stars"] * GameData.STAR_REWARD]
	var bonus := Label.new()
	bonus.text = bonus_text
	bonus.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	bonus.add_theme_font_size_override("font_size", 24)
	bonus.add_theme_color_override("font_color", Color("9a8070"))
	cbox.add_child(bonus)
	_add_top_skills(cbox)
	var acc: Dictionary = stats.get("account", {})
	if not acc.is_empty():
		var al := Label.new()
		al.text = "계정 경험치 +%d" % acc["xp"]
		if int(acc["levels"]) > 0:
			al.text += "  ·  계정 레벨 업! Lv.%d (+%d코인)" % [acc["level"], acc["coins"]]
		if int(stats.get("best_streak", 0)) >= 10:
			al.text += "\n최고 콤보 %d" % stats["best_streak"]
		if int(stats.get("dodges", 0)) > 0:
			al.text += ("  ·  " if int(stats.get("best_streak", 0)) >= 10 else "\n") + "대시 회피 %d회" % stats["dodges"]
		al.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		al.add_theme_font_size_override("font_size", 21)
		al.add_theme_color_override("font_color", Color("3f8ac9") if int(acc["levels"]) == 0 else Color("e0912f"))
		cbox.add_child(al)
	var goal := _next_goal()
	if goal != "":
		var gl := Label.new()
		gl.text = "다음 목표: " + goal
		gl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		gl.custom_minimum_size.x = 520
		gl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		gl.add_theme_font_size_override("font_size", 22)
		gl.add_theme_color_override("font_color", Color("c2506f"))
		cbox.add_child(gl)

	if endless and Online.is_configured():
		rank_label = Label.new()
		rank_label.text = "온라인 랭킹 확인 중…"
		rank_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		rank_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		rank_label.custom_minimum_size.x = 520
		rank_label.add_theme_font_size_override("font_size", 24)
		rank_label.add_theme_color_override("font_color", Color("7a52b8"))
		cbox.add_child(rank_label)
		_report_rank.call_deferred()

	var ch := HBoxContainer.new()
	ch.alignment = BoxContainer.ALIGNMENT_CENTER
	ch.add_theme_constant_override("separation", 10)
	box.add_child(ch)
	ch.add_child(UK.Icon.new("coin", 64.0, true))
	coin_label = UK.outlined_label("+0", 60, Color("ffd34d"), BROWN, 14)
	ch.add_child(coin_label)

	if stats.get("hard_first", false):
		var hl := UK.outlined_label("어려움 첫 클리어! 보상 2배", 34, Color("ff5d73"), Color.WHITE, 10)
		hl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		box.add_child(hl)
	if stats.get("unlocked", false):
		var ul := UK.outlined_label("새 스테이지가 열렸어요!", 36, Color("ff6fa0"), Color.WHITE, 10)
		ul.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		ul.material = UK.shine(0.3, 0.6, 0.6)
		box.add_child(ul)
	var mdone := GameData.claimable_missions()
	var adone := GameData.claimable_achievements()
	if mdone > 0 or adone > 0:
		var parts: Array[String] = []
		if mdone > 0:
			parts.append("미션 보상 %d개" % mdone)
		if adone > 0:
			parts.append("업적 보상 %d개" % adone)
		var ml := Label.new()
		ml.text = "받을 수 있는 %s (메뉴에서 받기)" % " · ".join(parts)
		ml.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		ml.add_theme_font_size_override("font_size", 24)
		ml.add_theme_color_override("font_color", Color("3f8ac9"))
		box.add_child(ml)

	var retry := Button.new()
	retry.text = "다음 스테이지 (Enter)" if stats.get("unlocked", false) else "다시 도전 (Enter)"
	retry.custom_minimum_size = Vector2(480, 100)
	retry.add_theme_font_size_override("font_size", 38)
	UK.style_button(retry, Color("ff8fab"), BROWN, Color.WHITE, 30)
	retry.add_theme_color_override("font_outline_color", Color("c2506f"))
	retry.add_theme_constant_override("outline_size", 8)
	retry.material = UK.shine(0.2, 0.5, 0.3)
	retry.pressed.connect(func(): retry_pressed.emit())
	box.add_child(retry)
	var menu := Button.new()
	menu.text = "메인으로 (Esc)"
	menu.custom_minimum_size = Vector2(480, 90)
	menu.pressed.connect(func(): menu_pressed.emit())
	box.add_child(menu)

	confetti = UK.Confetti.new()
	confetti.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(confetti)

	# 등장 연출: 제목 쿵 → 별 하나씩 → 코인 카운트
	title.pivot_offset = Vector2(300, 50)
	title.resized.connect(func(): title.pivot_offset = title.size / 2.0)
	title.scale = Vector2(2.0, 2.0)
	title.modulate.a = 0.0
	var tw := create_tween()
	tw.tween_property(title, "modulate:a", 1.0, 0.12)
	tw.parallel().tween_property(title, "scale", Vector2.ONE, 0.35).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
	Sound.music("menu")
	if victory:
		tw.tween_callback(func(): Sound.play("win"))
		tw.tween_callback(func(): confetti.burst(Vector2(size.x / 2.0, size.y * 0.3), 70, 1000.0))
	if stars_ctl:
		for i in 3:
			tw.tween_interval(0.12)
			tw.tween_method(func(v): stars_ctl.shown[i] = v, 0.0, 1.0, 0.28).set_trans(Tween.TRANS_BACK).set_ease(Tween.EASE_OUT)
			if stars_ctl.got[i]:
				tw.tween_callback(func(): Sound.play("reward", 1.0 + 0.15 * i))
				tw.tween_callback(func(): confetti.burst(stars_ctl.global_position + Vector2(stars_ctl.size.x / 2.0 + (i - 1) * 150.0, 80), 16, 520.0))
	tw.tween_method(_set_coins, 0.0, float(stats.get("coins", 0)), 1.0).set_ease(Tween.EASE_OUT).set_trans(Tween.TRANS_CUBIC)
	tw.tween_callback(func():
		coin_label.pivot_offset = coin_label.size / 2.0
		coin_label.scale = Vector2(1.3, 1.3)
		create_tween().tween_property(coin_label, "scale", Vector2.ONE, 0.25).set_trans(Tween.TRANS_BACK))


## 무한 모드 기록을 온라인 랭킹에 올리고 결과를 한 줄로 보여줍니다.
func _report_rank() -> void:
	var r: Dictionary = await Online.report_endless(stats)
	if not is_instance_valid(rank_label):
		return
	match str(r.get("status", "")):
		"submitted":
			rank_label.text = "온라인 랭킹 %d위에 올랐어요!" % int(r.get("rank", 0)) if int(r.get("rank", 0)) > 0 else "온라인 랭킹에 기록을 올렸어요!"
			rank_label.add_theme_color_override("font_color", Color("e0912f"))
		"not_joined":
			rank_label.text = "메뉴의 무한 모드 랭킹(9)에서 게스트로 참여하면 이 기록이 랭킹에 올라가요"
		"queued":
			rank_label.text = "지금은 서버에 연결할 수 없어요. 다음에 접속하면 기록을 올릴게요"
		_:
			rank_label.visible = false


## 피해를 가장 많이 준 스킬 3개를 아이콘 + 비율로 보여줍니다.
func _add_top_skills(parent: VBoxContainer) -> void:
	var by: Dictionary = stats.get("dmg_by_src", {})
	var total := 0.0
	var ids: Array = []
	for k in by:
		if U.WEAPONS.has(k) and float(by[k]) > 0.0:
			total += float(by[k])
			ids.append(k)
	if ids.is_empty() or total <= 0.0:
		return
	ids.sort_custom(func(a, b): return float(by[a]) > float(by[b]))
	var row := HBoxContainer.new()
	row.alignment = BoxContainer.ALIGNMENT_CENTER
	row.add_theme_constant_override("separation", 14)
	parent.add_child(row)
	var cap := Label.new()
	cap.text = "활약"
	cap.add_theme_font_size_override("font_size", 22)
	cap.add_theme_color_override("font_color", Color("9a8070"))
	row.add_child(cap)
	for i in mini(3, ids.size()):
		var id: String = ids[i]
		var ib := SI.IconBox.new()
		ib.id = id
		ib.col = U.WEAPONS[id]["color"]
		ib.custom_minimum_size = Vector2(46, 46)
		row.add_child(ib)
		var l := Label.new()
		l.text = "%s %d%%" % [U.WEAPONS[id]["name"], int(round(float(by[id]) / total * 100.0))]
		l.add_theme_font_size_override("font_size", 20)
		l.add_theme_color_override("font_color", BROWN)
		row.add_child(l)


## 이번 결과를 보고 다음에 노릴 만한 목표 한 줄
func _next_goal() -> String:
	if stats.get("mode", "normal") == "endless":
		return "보스 %d마리 처치 (최고 %d마리)" % [int(stats.get("bosses", 0)) + 1, GameData.best_endless_bosses]
	var st: Array = stats.get("stars", [])
	var stage: int = stats.get("stage", 1)
	if stats.get("mode", "normal") == "daily" and stats.get("victory", false):
		return "내일은 새 규칙의 도전이 열려요"
	if not stats.get("victory", false):
		var bl: float = float(stats.get("boss_left", -1.0))
		if bl >= 0.0:
			return "보스 체력 %d%% 남았어요! 대시로 피하며 한 번 더" % ceili(bl * 100.0)
		if float(stats.get("time", 0.0)) < 170.0:
			return "상점에서 체력·공격력을 올리고 보스까지 버티기"
		return "대시(Space)로 보스 공격을 피하며 보스 처치하기"
	if st.size() >= 3 and not st[1]:
		return "체력 50% 이상 남기고 클리어 (회복·방패 강화 추천)"
	if st.size() >= 3 and not st[2]:
		return "스킬 최대 레벨 + 짝 패시브로 조합 진화하기"
	if not stats.get("hard", false) and not GameData.hard_clears.has(str(stage)):
		return "이 스테이지 어려움 모드 도전 (메뉴에서 H, 보상 2배)"
	if stage < GameData.STAGE_COUNT:
		return "스테이지 %d 별 3개 도전" % (stage + 1)
	return "무한 모드에서 최고 기록 세우기"


func _set_coins(v) -> void:
	coin_label.text = "+%d" % int(v)


func _stat_line(box: VBoxContainer, label: String, value: String, is_record: bool) -> void:
	var hb := HBoxContainer.new()
	hb.custom_minimum_size = Vector2(500, 0)
	box.add_child(hb)
	var l := Label.new()
	l.text = label
	l.add_theme_font_size_override("font_size", 32)
	l.add_theme_color_override("font_color", Color("8a6f60"))
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(l)
	var v := Label.new()
	v.text = value + ("  신기록!" if is_record else "")
	v.add_theme_font_size_override("font_size", 34)
	if is_record:
		v.add_theme_color_override("font_color", Color("ff6b81"))
	hb.add_child(v)


func handle_back() -> bool:
	menu_pressed.emit()
	return true


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ENTER or event.keycode == KEY_KP_ENTER:
			get_viewport().set_input_as_handled()
			retry_pressed.emit()
		elif event.keycode == KEY_ESCAPE:
			get_viewport().set_input_as_handled()
			menu_pressed.emit()
