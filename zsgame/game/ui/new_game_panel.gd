## 새 게임 화면: 섬 시드를 고르고(직접 적거나 무작위) 지도를 미리 본 뒤 시작한다.
class_name NewGamePanel
extends PanelContainer

signal started(island_seed: int)
signal closed

const MAX_SEED := 99999999
const RULES: Array[String] = ["지니고 일어남", "쓰러진 자리에 떨어뜨림 (되찾을 수 있음)"]
const PREVIEW_PX := 480.0
## 숫자를 치는 동안에는 이만큼(초) 쉬었을 때만 미리보기를 다시 그린다(섬 계산이 0.5초 안팎이라 작업 스레드에서 함)
const TYPE_DELAY := 0.45

var seed_edit := LineEdit.new()
## 쓰러졌을 때 물건: 0 = 지니고 일어남, 1 = 쓰러진 자리에 떨어뜨림
var death_rule := OptionButton.new()
var view := MapView.new()
var _cfg: Dictionary = DataFiles.load_dict("res://data/world.json")["terrain"]
var _seed := 0
var _preview_left := -1.0
var _shown := -1  # 미리보기에 그렸거나 그리고 있는 시드
var _start_button: Button


func _init() -> void:
	var both := HBoxContainer.new()
	both.add_theme_constant_override("separation", 24)
	add_child(both)
	var box := VBoxContainer.new()
	box.custom_minimum_size.x = 330
	box.add_theme_constant_override("separation", 12)
	view.show_towns = false  # 마을은 가 봐야 안다
	view.custom_minimum_size = Vector2(PREVIEW_PX, PREVIEW_PX)
	view.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	both.add_child(view)
	both.add_child(box)
	box.add_child(UiTheme.title("새 게임"))
	var about := UiTheme.title("섬마다 산과 강, 마을과 동굴의 자리가 다릅니다. 숫자가 같으면 언제나 같은 섬입니다.\n\n첫날 아침, 남쪽 해안 가까이에서 시작합니다. 하던 게임의 저장은 그대로 남습니다.", 16)
	about.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	about.add_theme_color_override("font_color", UiTheme.SOFT)
	about.size_flags_vertical = Control.SIZE_EXPAND_FILL
	box.add_child(about)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	box.add_child(row)
	var lb := Label.new()
	L.set_text(lb, "섬 시드")
	row.add_child(lb)
	seed_edit.custom_minimum_size = Vector2(130, 36)
	seed_edit.max_length = 8
	seed_edit.text_changed.connect(_on_text)
	seed_edit.text_submitted.connect(func(_t: String) -> void: _on_start())
	row.add_child(seed_edit)
	row.add_child(_button("무작위", _on_random, 110))
	var rule := Label.new()
	L.set_text(rule, "쓰러졌을 때 가방의 물건")
	box.add_child(rule)
	death_rule.custom_minimum_size.y = 36
	death_rule.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
	for i in RULES.size():
		death_rule.add_item("", i)
	death_rule.item_selected.connect(func(_i: int) -> void: Sfx.play_ui("ui_click"))
	box.add_child(death_rule)
	var row2 := HBoxContainer.new()
	row2.add_theme_constant_override("separation", 12)
	box.add_child(row2)
	_start_button = _button("시작", _on_start, 159)
	_start_button.theme_type_variation = "PrimaryButton"
	row2.add_child(_start_button)
	row2.add_child(_button("뒤로", func() -> void: closed.emit(), 159))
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
	for i in RULES.size():  # 언어를 바꿨을 수 있다
		death_rule.set_item_text(i, L.t(RULES[i]))
	_preview()
	_start_button.grab_focus()


func drop_on_death() -> bool:
	return death_rule.selected == 1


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
