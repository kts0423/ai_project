## 낚시 안내: 낚싯대를 들면 화면 가운데 아래에 할 일, 감는 동안에는 줄의 팽팽함 막대를 보인다.
class_name FishingBar
extends VBoxContainer

const WIDTH := 260.0

var _text := Label.new()
var _bar := ProgressBar.new()
var _fill := StyleBoxFlat.new()


func _init() -> void:
	name = "FishingBar"
	visible = false
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	alignment = BoxContainer.ALIGNMENT_CENTER
	add_theme_constant_override("separation", 4)
	_text.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_text.add_theme_constant_override("outline_size", 4)
	_text.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.8))
	add_child(_text)
	_bar.max_value = 1.0
	_bar.show_percentage = false
	_bar.custom_minimum_size = Vector2(WIDTH, 10)
	_bar.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	_bar.add_theme_stylebox_override("fill", _fill)
	add_child(_bar)


func refresh(p: Player) -> void:
	var text := InputSetup.device_words(p.fishing.hint(p)) if p != null and not p.stats.dead else ""
	visible = not text.is_empty()
	if not visible:
		return
	_text.text = text
	var f := p.fishing
	_text.add_theme_color_override("font_color", Color(1.0, 0.85, 0.35) if f.state == Fishing.BITE else Color(1, 1, 1, 0.92))
	_bar.visible = f.state == Fishing.REEL
	_bar.value = f.tension
	_fill.bg_color = Color(0.45, 0.8, 0.5).lerp(Color(0.95, 0.25, 0.15), clampf((f.tension - 0.45) / 0.4, 0.0, 1.0))
