## 일시정지 메뉴의 "함께 하기": 혼자면 지금 섬을 방으로 열고, 방에 있으면 주소·사람들·내보내기·방 닫기를 보인다.
class_name RoomPanel
extends PanelContainer

signal closed

var form := RoomForm.new()
var note := Label.new()
var open_button: Button
var close_button: Button
var people_box := VBoxContainer.new()
var book_box := VBoxContainer.new()  ## 왔다 간 사람들
var _book_part := VBoxContainer.new()
var _form_box := VBoxContainer.new()
var _room_box := VBoxContainer.new()
var _room_title := Label.new()
var _where := VBoxContainer.new()
var _router := Label.new()
var _rules := RuleBox.new(false)
var _rule_text := _soft("")
var _back: Button
var _dialogs: Control


func _init() -> void:
	name = "RoomPanel"
	visible = false
	custom_minimum_size.x = 560
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	add_child(vb)
	vb.add_child(UiTheme.title("함께 하기"))
	_form_box.add_theme_constant_override("separation", 10)
	vb.add_child(_form_box)
	_form_box.add_child(_soft("지금 하는 섬을 방으로 열면 다른 사람이 들어올 수 있습니다. 손님의 몸과 가방도 이 섬의 저장에 함께 남습니다."))
	_form_box.add_child(form)
	open_button = UiTheme.button("방 열기", _open_room, "PrimaryButton")
	_form_box.add_child(open_button)
	_room_box.add_theme_constant_override("separation", 10)
	vb.add_child(_room_box)
	_room_title.add_theme_font_size_override("font_size", 19)
	_room_title.add_theme_color_override("font_color", UiTheme.ACCENT)
	_room_box.add_child(_room_title)
	_where.add_theme_constant_override("separation", 4)
	_room_box.add_child(_where)
	_router.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_router.add_theme_font_size_override("font_size", 15)
	_router.add_theme_color_override("font_color", UiTheme.SOFT)
	_room_box.add_child(_router)
	_room_box.add_child(_rules)
	_rule_text.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	_room_box.add_child(_rule_text)
	people_box.add_theme_constant_override("separation", 4)
	_room_box.add_child(people_box)
	_book_part.add_theme_constant_override("separation", 4)
	_book_part.add_child(_soft("왔던 사람 (가방을 맡아 두고 있음)"))
	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.follow_focus = true
	scroll.custom_minimum_size.y = 92
	book_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	book_box.add_theme_constant_override("separation", 4)
	scroll.add_child(book_box)
	_book_part.add_child(scroll)
	vb.add_child(_book_part)
	note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	note.add_theme_color_override("font_color", UiTheme.BAD)
	vb.add_child(note)
	var foot := HBoxContainer.new()
	foot.add_theme_constant_override("separation", 10)
	vb.add_child(foot)
	close_button = UiTheme.button("방 닫기", _ask_close)
	foot.add_child(close_button)
	foot.add_child(UiTheme.button("연결 도움말", func() -> void: HelpBox.open(_dialogs)))
	_back = UiTheme.button("뒤로", close)
	foot.add_child(_back)
	Net.people_changed.connect(_refresh_if_shown)
	Net.room_changed.connect(_refresh_if_shown)


static func _soft(msgid: String) -> Label:
	var l := UiTheme.title(msgid, 15)
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.add_theme_color_override("font_color", UiTheme.SOFT)
	return l


func open(dialogs: Control) -> void:
	_dialogs = dialogs
	visible = true
	note.text = ""
	refresh()
	(open_button if _form_box.visible else _back).grab_focus()


func close() -> void:
	visible = false
	closed.emit()


func _refresh_if_shown() -> void:
	if visible:
		refresh()


func refresh() -> void:
	form.refresh()
	_form_box.visible = Net.role == NetSession.Role.SOLO
	_room_box.visible = not _form_box.visible
	close_button.visible = Net.is_host()
	note.visible = not note.text.is_empty()
	_list_book()
	if _form_box.visible:
		return
	_room_title.text = "%s  %d/%d" % [Net.room["name"], Net.people.size(), Net.room["max"]]
	_clear(_where)
	_where.visible = Net.is_host()
	_router.visible = Net.is_host()
	_rules.visible = Net.is_host()
	_rules.refresh()
	_rule_text.text = RoomRules.lines(Net.rules)[0] if Net.is_host() else " · ".join(RoomRules.lines(Net.rules))
	if Net.is_host():
		var port := int(Net.room["port"])
		for a in NetLink.home_addresses():
			_where.add_child(_address(L.t("같은 공유기"), NetLink.show_address(a, port)))
		for a in NetLink.vpn_addresses():
			_where.add_child(_address("VPN", NetLink.show_address(a, port)))
		if str(Net.router.get("address", "")) != "" and Net.router["state"] == "open":
			_where.add_child(_address(L.t("인터넷"), NetLink.show_address(Net.router["address"], port)))
		_router.text = router_text(Net.router, port)
		if Net.router.get("state", "") == "open" and not Net.room["lock"]:
			_router.text += "\n" + L.t("비밀번호가 없어 주소를 아는 사람은 누구나 들어올 수 있습니다")
	_clear(people_box)
	for s: int in _sorted(Net.people.keys()):
		people_box.add_child(_person(Net.people[s]))
	for w: Dictionary in Net.seats.waiting(Time.get_ticks_msec() / 1000.0):
		people_box.add_child(_waiting(w))


## 왔다 간 사람들: 다시 오지 않을 사람의 짐은 꺼낼 수 있다.
func _list_book() -> void:
	_clear(book_box)
	var gone := [] if Net.is_guest() else Net.book.absent(Net.people.values().map(func(p: NetPerson) -> String: return p.key) + Net.seats.waiting(0.0).map(func(w: Dictionary) -> String: return w["key"]))
	_book_part.visible = not gone.is_empty()
	for d: Dictionary in gone:
		var name_text := str(d["name"])
		book_box.add_child(_row(name_text, UiTheme.local_time(d["at"]), UiTheme.button("짐 꺼내기", func() -> void:
			ConfirmBox.ask(_dialogs, "이 사람의 짐을 꺼낼까요?", L.t("%s: 가방과 입은 것을 모두 꺼내 내 앞의 가방에 담습니다. 이 사람이 다시 오면 처음 온 사람처럼 빈손으로 시작합니다") % name_text, [["꺼내기", func() -> void: _empty_out(d["key"])]]))))


func _empty_out(key: String) -> void:
	if Players.me() != null and Net.book.empty_out(key, Players.me()) == 0:
		Players.me().tell(L.t("맡겨 둔 물건이 없었습니다"))
	refresh()
	_back.grab_focus()


## 연결이 끊겨 자리를 맡아 둔 사람.
func _waiting(w: Dictionary) -> Control:
	return _row(w["name"], L.t("돌아오기를 기다리는 중"), UiTheme.button("자리 비우기", func() -> void: Net.let_seat_go(w["key"])) if Net.is_host() else null)


static func _row(name_text: String, about: String, button: Button) -> Control:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	var l := Label.new()
	l.text = name_text
	l.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	l.clip_text = true
	hb.add_child(l)
	var a := Label.new()
	a.text = about
	a.add_theme_color_override("font_color", UiTheme.SOFT)
	hb.add_child(a)
	if button != null:
		hb.add_child(button)
	return hb


static func _sorted(a: Array) -> Array:
	a.sort()
	return a


static func _clear(box: Node) -> void:
	for n in box.get_children():
		box.remove_child(n)
		n.queue_free()


## 공유기를 연 결과를 사람이 할 일로.
static func router_text(r: Dictionary, port: int) -> String:
	match str(r.get("state", "")):
		"":
			return L.t("같은 공유기를 쓰는 사람은 시작 메뉴의 '함께 하기'에서 이 방이 저절로 보입니다")
		"asking":
			return L.t("공유기에 물어보는 중…")
		"open":
			return L.t("공유기를 열었습니다. 인터넷 주소를 알려 주면 멀리서도 들어올 수 있습니다. 방을 닫으면 도로 닫힙니다")
		"refused":
			return L.t("공유기가 거절했습니다. 멀리서 들어오려면 공유기 설정에서 UDP %d번을 이 컴퓨터로 보내야 합니다") % port
		"nested":
			return L.t("공유기 밖에 통신사의 공유기가 하나 더 있어 인터넷에서는 들어올 수 없습니다. 같은 공유기에서는 됩니다")
	return L.t("공유기가 자동 열기를 받지 않습니다. 멀리서 들어오려면 공유기 설정에서 UDP %d번을 이 컴퓨터로 보내야 합니다") % port


func _address(kind: String, address: String) -> Control:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	var l := Label.new()
	l.text = kind
	l.custom_minimum_size.x = 110
	l.add_theme_color_override("font_color", UiTheme.SOFT)
	hb.add_child(l)
	var a := Label.new()
	a.text = address
	a.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(a)
	hb.add_child(UiTheme.button("복사", func() -> void:
		DisplayServer.clipboard_set(address)))
	return hb


func _person(p: NetPerson) -> Control:
	var card := PanelContainer.new()
	card.add_theme_stylebox_override("panel", UiTheme.strip(UiTheme.CELL, p.color(), Vector2(12, 5)))
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	card.add_child(hb)
	var l := Label.new()
	l.text = p.name + (L.t(" (방장)") if p.seat == 0 else "") + (L.t(" (나)") if p.seat == Net.my_seat else "")
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(l)
	var state := Label.new()
	state.text = L.t("섬을 만드는 중") if not p.here else ("%d ms" % p.lag if p.lag >= 0 and p.seat != 0 else "")
	state.add_theme_color_override("font_color", UiTheme.SOFT)
	hb.add_child(state)
	if Net.is_host() and p.seat != 0:
		hb.add_child(UiTheme.button("내보내기", func() -> void:
			ConfirmBox.ask(_dialogs, "이 사람을 내보낼까요?", p.name, [["내보내기", func() -> void: Net.kick(p.seat)]])))
	else:
		hb.custom_minimum_size.y = 38
	return card


func _open_room() -> void:
	note.text = Net.open_room(form.want())
	refresh()
	(_back if note.text.is_empty() else open_button).grab_focus()


func _ask_close() -> void:
	ConfirmBox.ask(_dialogs, "방을 닫을까요?", L.t("함께 있는 사람들은 시작 메뉴로 나갑니다. 그 사람들의 가방은 이 섬에 남아 다음에 이어집니다."), [["방 닫기", func() -> void:
		Net.leave()
		refresh()
		_back.grab_focus()]])
