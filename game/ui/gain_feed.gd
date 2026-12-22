## 채집으로 얻은 것을 모아서 보여 준다: 같은 물건을 이어서 얻으면 한 줄의 숫자가 올라간다.
class_name GainFeed
extends VBoxContainer

const HOLD_SEC := 3.0
const FADE_SEC := 0.5
const MAX_LINES := 5
const COLOR_WEAK := Color("ffd27a")

var _lines: Dictionary = {}  # 아이템 id -> {row, label, count, left}


func _init() -> void:
	name = "GainFeed"
	alignment = BoxContainer.ALIGNMENT_END
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func add(item_id: String, n: int, weak: bool) -> void:
	if n <= 0:
		return
	if not _lines.has(item_id):
		if _lines.size() >= MAX_LINES:
			_drop(_lines.keys()[0])
		_lines[item_id] = _make_line(item_id)
	var e: Dictionary = _lines[item_id]
	e["count"] += n
	e["left"] = HOLD_SEC
	var l: Label = e["label"]
	l.text = "+%d  %s" % [e["count"], ItemDB.get_display_name(item_id)]
	l.add_theme_color_override("font_color", COLOR_WEAK if weak else Color.WHITE)
	(e["row"] as Control).modulate.a = 1.0
	move_child(e["row"], -1)


func _make_line(item_id: String) -> Dictionary:
	var row := HBoxContainer.new()
	row.alignment = BoxContainer.ALIGNMENT_END
	row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(row)
	var l := Label.new()
	l.add_theme_font_size_override("font_size", 18)
	l.add_theme_constant_override("outline_size", 5)
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.75))
	row.add_child(l)
	var icon := TextureRect.new()
	icon.texture = ItemDB.get_icon(item_id)
	icon.custom_minimum_size = Vector2(28, 28)
	icon.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	icon.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	row.add_child(icon)
	return {"row": row, "label": l, "count": 0, "left": HOLD_SEC}


func _process(delta: float) -> void:
	for id: String in _lines.keys():
		var e: Dictionary = _lines[id]
		e["left"] -= delta
		if e["left"] < 0.0:
			(e["row"] as Control).modulate.a = 1.0 + e["left"] / FADE_SEC
			if e["left"] <= -FADE_SEC:
				_drop(id)


func _drop(id: String) -> void:
	(_lines[id]["row"] as Node).queue_free()
	_lines.erase(id)


## 보이는 줄들(위에서 아래, 시험용).
func lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for id: String in _lines:
		out.append((_lines[id]["label"] as Label).text)
	return out
