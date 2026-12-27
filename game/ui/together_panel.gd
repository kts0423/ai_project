## 시작 메뉴의 "함께 하기": 내 이름과 모습을 정하고, 방을 찾아 들어가거나 저장한 섬(또는 새 섬)을 방으로 연다.
class_name TogetherPanel
extends PanelContainer

signal closed
## slot = 열 저장("" = 새 섬), room = 방 정보. 월드가 열리면 방도 열린다.
signal host_requested(slot: String, room: Dictionary)

var name_edit := LineEdit.new()
var look := OptionButton.new()
var address_edit := LineEdit.new()
var password_edit := LineEdit.new()
var join_button: Button
var host_button: Button
var status := Label.new()
var room_buttons: Array[Button] = []
var form := RoomForm.new()
var island := OptionButton.new()
var dialogs: Control = null  ## 도움말이 덮을 화면
var _tabs: Array[Button] = []
var _pages: Array[Control] = []
var _found := VBoxContainer.new()
var _none := UiTheme.title("같은 공유기에서 연 방을 찾는 중…", 15)
var _slots: PackedStringArray = []
var _step := ""
var _shown := false


func _init() -> void:
	name = "TogetherPanel"
	visible = false
	custom_minimum_size.x = 620
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	add_child(vb)
	vb.add_child(UiTheme.title("함께 하기"))
	name_edit.max_length = NetWords.PERSON_NAME
	name_edit.text_changed.connect(func(t: String) -> void:
		Settings.values["person_name"] = NetWords.plain(t, NetWords.PERSON_NAME)
		form.refresh())
	look.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	for id: String in SurvivorDB.characters():
		look.add_item("")
	look.item_selected.connect(func(i: int) -> void: Settings.values["person_look"] = SurvivorDB.characters()[i])
	var who := HBoxContainer.new()
	who.add_theme_constant_override("separation", 20)
	who.add_child(RoomForm.row("내 이름", name_edit, 70))
	who.add_child(RoomForm.row("모습", look, 50))
	for c in who.get_children():
		(c as Control).size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vb.add_child(who)
	var tabs := HBoxContainer.new()
	vb.add_child(tabs)
	for t: String in ["방에 들어가기", "방 열기"]:
		var i := _tabs.size()
		var b := UiTheme.button(t, func() -> void: show_page(i), "TabButton")
		b.toggle_mode = true
		_tabs.append(b)
		tabs.add_child(b)
	for page: Control in [_join_page(), _host_page()]:
		_pages.append(page)
		page.custom_minimum_size.y = 300
		vb.add_child(page)
	var foot := HBoxContainer.new()
	foot.add_theme_constant_override("separation", 10)
	for b: Button in [UiTheme.button("뒤로", close), UiTheme.button("연결 도움말", func() -> void: HelpBox.open(dialogs if dialogs != null else self))]:
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		foot.add_child(b)
	vb.add_child(foot)
	Net.beacon.rooms_changed.connect(_list_rooms)
	Net.progressed.connect(_on_progress)
	Net.refused.connect(_on_refused)
	Net.back.changed.connect(_show_return)


func _join_page() -> Control:
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 10)
	var scroll := ScrollContainer.new()
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.follow_focus = true
	vb.add_child(scroll)
	_found.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_found.add_theme_constant_override("separation", 6)
	_none.add_theme_color_override("font_color", UiTheme.SOFT)
	_found.add_child(_none)
	scroll.add_child(_found)
	address_edit.placeholder_text = "192.168.0.5:%d" % NetLink.PORT
	address_edit.text_submitted.connect(func(_t: String) -> void: join())
	password_edit.max_length = RoomDoor.PASSWORD
	password_edit.text_submitted.connect(func(_t: String) -> void: join())
	vb.add_child(RoomForm.row("주소", address_edit))
	vb.add_child(RoomForm.row("비밀번호", password_edit))
	status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	status.custom_minimum_size.y = 44
	status.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	vb.add_child(status)
	join_button = UiTheme.button("들어가기", join, "PrimaryButton")
	vb.add_child(join_button)
	return vb


func _host_page() -> Control:
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 10)
	vb.add_child(RoomPanel._soft("고른 섬을 열고 바로 방을 만듭니다. 손님의 몸과 가방도 이 섬의 저장에 함께 남습니다."))
	island.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	island.clip_text = true
	vb.add_child(RoomForm.row("섬", island))
	vb.add_child(form)
	var gap := Control.new()
	gap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vb.add_child(gap)
	host_button = UiTheme.button("방 열고 시작", _host, "PrimaryButton")
	vb.add_child(host_button)
	return vb


func open() -> void:
	name_edit.text = str(Settings.get_value("person_name"))
	name_edit.placeholder_text = L.t("생존자")
	var looks := SurvivorDB.characters()
	for i in looks.size():
		look.set_item_text(i, L.t(str(SurvivorDB.character(looks[i])["name"])))
	look.select(maxi(0, looks.find(NetSession.my_look())))
	if address_edit.text.is_empty():
		address_edit.text = str(Settings.get_value("last_address"))
	_slots = PackedStringArray(Array(SaveSystem.slots()).filter(func(s: String) -> bool: return SaveSystem.info(s)["ok"]))
	island.clear()
	island.add_item(L.t("새 섬"))
	for s in _slots:
		island.add_item("%s · %s" % [SaveSystem.slot_name(s), SaveSystem.describe(s)])
	island.select(1 if not _slots.is_empty() else 0)
	form.refresh()
	_say("", false)
	_list_rooms()
	show_page(0)


func _host() -> void:
	Settings.save_file()
	host_requested.emit(_slots[island.selected - 1] if island.selected > 0 else "", form.want())


## 끊긴 방에 다시 들어가기.
func open_again(visit: Dictionary) -> void:
	open()
	address_edit.text = visit["address"]
	password_edit.text = visit["password"]
	join()


## 끊긴 방에 저절로 다시 이어 보는 동안의 화면.
func open_return() -> void:
	open()
	address_edit.text = Net.last_visit["address"]
	password_edit.text = Net.last_visit["password"]
	_show_return()


func _show_return() -> void:
	if not is_visible_in_tree():
		return
	_show_busy(Net.back.active or Net.busy)
	if Net.back.active:
		_say(Net.back.text(), false)


func _process(_delta: float) -> void:
	if Net.back.active and not Net.busy and is_visible_in_tree():
		_say(Net.back.text(), false)


func close() -> void:
	Settings.save_file()
	closed.emit()


func _notification(what: int) -> void:
	if what != NOTIFICATION_VISIBILITY_CHANGED or is_visible_in_tree() == _shown:
		return
	_shown = not _shown
	if _shown:
		return
	Net.beacon.stop_looking()
	if Net.welcome.is_empty():  # 들어가는 중에 창을 닫으면 그만둔다
		Net.back.stop()
		if Net.busy:
			Net.leave()


func show_page(i: int) -> void:
	for k in _pages.size():
		_pages[k].visible = k == i
		_tabs[k].set_pressed_no_signal(k == i)
	if i == 0:
		Net.beacon.look()
		(name_edit if name_edit.text.is_empty() else join_button).grab_focus()
	else:
		Net.beacon.stop_looking()
		host_button.grab_focus()


func _list_rooms() -> void:
	for b in room_buttons:
		b.queue_free()
	room_buttons.clear()
	_none.visible = Net.beacon.rooms.is_empty()
	for r: Dictionary in Net.beacon.rooms:
		var b := UiTheme.button("", func() -> void: _pick(r))
		b.text = "%s   %d/%d%s%s" % [r["name"], r["now"], r["max"], "   " + L.t("비밀번호 있음") if r["lock"] else "",
			"   v%s" % r["version"] if r["version"] != RoomDoor.version() else ""]
		b.alignment = HORIZONTAL_ALIGNMENT_LEFT
		b.disabled = r["now"] >= r["max"]
		_found.add_child(b)
		room_buttons.append(b)


func _pick(r: Dictionary) -> void:
	address_edit.text = r["address"]
	if r["lock"] and password_edit.text.is_empty():
		_say(RoomDoor.reason_text("locked"), false)
		password_edit.grab_focus()
	else:
		join()


## 들어간다. 들어가는 중이면 그만둔다.
func join() -> void:
	if Net.busy or Net.back.active:
		Net.back.stop()
		Net.leave()
		_say("", false)
		_show_busy(false)
		return
	Settings.set_value("last_address", address_edit.text.strip_edges(), true)
	_show_busy(true)
	Net.join(address_edit.text, password_edit.text)


func _show_busy(on: bool) -> void:
	L.set_text(join_button, "그만두기" if on else "들어가기")
	address_edit.editable = not on
	password_edit.editable = not on


func _on_progress(step: String, ratio: float) -> void:
	_step = step
	match step:
		"connect":
			_say(Net.back.text() if Net.back.active else L.t("방에 연결하는 중…"), false)
		"island":
			_say(L.t("섬의 상태를 받고 모양을 견주는 중… %d%%") % roundi(ratio * 100.0), false)
		"enter":
			_say(L.t("들어가는 중…"), false)


func _on_refused(why: String) -> void:
	if Net.back.active:
		return
	_show_busy(false)
	_say(NetHelp.why(why, address_edit.text, Net.host_version), true)
	if not is_visible_in_tree():
		return
	if why == "locked" or why == "password":
		password_edit.grab_focus()
	elif why == "address":
		address_edit.grab_focus()


func _say(text: String, bad: bool) -> void:
	status.text = text
	status.add_theme_color_override("font_color", UiTheme.BAD if bad else UiTheme.SOFT)
