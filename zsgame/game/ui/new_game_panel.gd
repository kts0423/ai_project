## 새 게임 화면: 섬 시드를 고르고(직접 적거나 무작위) 지도를 미리 본 뒤 시작한다.
class_name NewGamePanel
extends VBoxContainer

signal started(island_seed: int)
signal closed

const MAX_SEED := 99999999
const PREVIEW_PX := 340.0
## 숫자를 치는 동안에는 이만큼(초) 쉬었을 때만 미리보기를 다시 그린다(섬 계산이 0.5초 안팎이라 작업 스레드에서 함)
const TYPE_DELAY := 0.45

var seed_edit := LineEdit.new()
var view := MapView.new()
var _cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
var _seed := 0
var _preview_left := -1.0
var _shown := -1  # 미리보기에 그렸거나 그리고 있는 시드
var _start_button: Button


func _init() -> void:
	add_theme_constant_override("separation", 10)
	var title := Label.new()
	L.set_text(title, "새 게임: 섬 고르기")
	title.add_theme_font_size_override("font_size", 24)
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	add_child(title)
	view.show_towns = false  # 마을은 가 봐야 안다
	view.custom_minimum_size = Vector2(PREVIEW_PX, PREVIEW_PX)
	view.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	add_child(view)
	var row := HBoxContainer.new()
	row.alignment = BoxContainer.ALIGNMENT_CENTER
	row.add_theme_constant_override("separation", 8)
	add_child(row)
	var lb := Label.new()
	L.set_text(lb, "섬 시드")
	row.add_child(lb)
	seed_edit.custom_minimum_size = Vector2(130, 36)
	seed_edit.max_length = 8
	seed_edit.text_changed.connect(_on_text)
	seed_edit.text_submitted.connect(func(_t: String) -> void: _on_start())
	row.add_child(seed_edit)
	row.add_child(_button("무작위", _on_random, 110))
	var row2 := HBoxContainer.new()
	row2.alignment = BoxContainer.ALIGNMENT_CENTER
	row2.add_theme_constant_override("separation", 12)
	add_child(row2)
	_start_button = _button("시작", _on_start, 160)
	row2.add_child(_start_button)
	row2.add_child(_button("뒤로", func() -> void: closed.emit(), 160))
	_seed = int(_cfg["seed"])
	seed_edit.text = str(_seed)


func _button(msgid: String, cb: Callable, width: float) -> Button:
	var b := Button.new()
	L.set_text(b, msgid)
	b.custom_minimum_size = Vector2(width, 40)
	b.pressed.connect(func() -> void:
		Sfx.play_ui("ui_click")
		cb.call())
	return b


func open() -> void:
	visible = true
	_preview()
	_start_button.grab_focus()


func get_seed() -> int:
	return _seed


## 시드를 바꾸고 미리보기를 다시 그린다.
func set_seed(v: int) -> void:
	_seed = clampi(v, 0, MAX_SEED)
	if seed_edit.text != str(_seed):
		seed_edit.text = str(_seed)
	_preview()


func _preview() -> void:
	_preview_left = -1.0
	if _shown != _seed:
		_shown = _seed
		var cfg := _cfg
		var island_seed := _seed
		view.set_source(func() -> TerrainGen: return TerrainGen.new(cfg, {}, TerrainGen.LATEST_WORLD, island_seed))


func _process(delta: float) -> void:
	if _preview_left > 0.0:
		_preview_left -= delta
		if _preview_left <= 0.0:
			_preview()


## 숫자만 받는다. 비우면 기본 섬.
func _on_text(t: String) -> void:
	var digits := ""
	for ch in t:
		digits += ch if ch >= "0" and ch <= "9" else ""
	if digits != t:
		seed_edit.text = digits
		seed_edit.caret_column = digits.length()
	_seed = int(_cfg["seed"]) if digits.is_empty() else clampi(int(digits), 0, MAX_SEED)
	_preview_left = TYPE_DELAY


func _on_random() -> void:
	set_seed(randi_range(1, MAX_SEED))


func _on_start() -> void:
	started.emit(_seed)
