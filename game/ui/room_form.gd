## 방을 열 때 정하는 것: 이름·사람 수·비밀번호·인터넷에서 들어올 수 있게 공유기 열기.
class_name RoomForm
extends VBoxContainer

var title_edit := LineEdit.new()
var password_edit := LineEdit.new()
var most := OptionButton.new()
var router := CheckBox.new()
var rules := RuleBox.new(true)


func _init() -> void:
	add_theme_constant_override("separation", 8)
	title_edit.max_length = NetWords.ROOM_NAME
	password_edit.max_length = RoomDoor.PASSWORD
	most.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	for n in range(2, NetSession.MOST_PEOPLE + 1):
		most.add_item("", n)
	most.select(most.item_count - 1)
	_row("방 이름", title_edit)
	_row("비밀번호", password_edit)
	_row("사람 수", most)
	L.set_text(router, "인터넷에서도 들어올 수 있게 공유기 열기")
	add_child(router)
	add_child(rules)
	refresh()


func _row(msgid: String, c: Control) -> void:
	add_child(row(msgid, c))


## 이름표와 칸 한 줄.
static func row(msgid: String, c: Control, wide := 110.0) -> HBoxContainer:
	var hb := HBoxContainer.new()
	hb.add_theme_constant_override("separation", 10)
	var l := UiTheme.title(msgid, 16)
	l.custom_minimum_size.x = wide
	hb.add_child(l)
	c.custom_minimum_size.y = 36
	c.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hb.add_child(c)
	return hb


## 언어가 바뀌었거나 이름을 바꿨을 때 빈칸의 안내 글을 다시 쓴다.
func refresh() -> void:
	title_edit.placeholder_text = L.t("%s의 섬") % NetSession.my_name()
	password_edit.placeholder_text = L.t("비워 두면 누구나")
	rules.refresh()
	for i in most.item_count:
		most.set_item_text(i, L.t("%d명까지") % most.get_item_id(i))


func want() -> Dictionary:
	return {"name": title_edit.text, "password": password_edit.text, "max": most.get_selected_id(), "router": router.button_pressed}
