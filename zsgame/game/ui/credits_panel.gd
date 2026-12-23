## 제작 정보: 쓴 엔진·글꼴·모델과 라이선스. 엔진이 요구하는 고지 원문은 엔진에서 읽어 보인다.
class_name CreditsPanel
extends PanelContainer

signal closed

const MIT := "res://assets/models/people/License.txt"
const OFL := "res://assets/thirdparty/fonts/noto_sans_kr/OFL.txt"

var _back: Button
var _text := RichTextLabel.new()


func _init() -> void:
	name = "CreditsPanel"
	visible = false
	custom_minimum_size = Vector2(760, 0)
	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	add_child(vb)
	vb.add_child(UiTheme.title("제작 정보"))
	_text.custom_minimum_size.y = 430
	_text.focus_mode = Control.FOCUS_ALL
	vb.add_child(_text)
	_back = UiTheme.button("뒤로", close)
	_back.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	vb.add_child(_back)


func open() -> void:
	visible = true
	_text.clear()
	_head(L.t("엔진"))
	_text.add_text("Godot Engine %s  ·  MIT\nhttps://godotengine.org\n\n" % Engine.get_version_info()["string"])
	_head(L.t("사람·동물 모델과 동작"))
	_text.add_text("Microsoft Rocketbox  ·  MIT\nhttps://github.com/microsoft/Microsoft-Rocketbox\n\nUniversal Animation Library, Zombie Apocalypse Kit (Quaternius)  ·  CC0 1.0\nhttps://quaternius.com\n\n")
	_head(L.t("땅·건물 겉면과 자연물·소품"))
	_text.add_text("Poly Haven  ·  CC0 1.0\nhttps://polyhaven.com\n\n")
	_head(L.t("글꼴"))
	_text.add_text("Noto Sans KR (Adobe, Google)  ·  SIL Open Font License 1.1\n\n")
	_head(L.t("음악과 효과음"))
	_text.add_text(L.t("모두 이 게임을 위해 직접 합성했습니다.") + "\n\n")
	_head(L.t("라이선스 원문"))
	for part: Array in [["Godot Engine", Engine.get_license_text()], ["Microsoft Rocketbox", FileAccess.get_file_as_string(MIT)], ["Noto Sans KR", FileAccess.get_file_as_string(OFL)]]:
		if not str(part[1]).is_empty():
			_text.add_text("— %s —\n%s\n\n" % part)
	_text.scroll_to_line(0)
	_back.grab_focus()


func _head(text: String) -> void:
	_text.push_color(UiTheme.ACCENT)
	_text.add_text(text + "\n")
	_text.pop()


func close() -> void:
	visible = false
	closed.emit()
