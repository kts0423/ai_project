extends Node
## 판과 판 사이에 유지되는 데이터(코인, 영구 강화, 기록)를 저장/불러오기 합니다.

const SAVE_PATH := "user://save.json"
const FONT_PATH := "res://assets/fonts/Jua-Regular.ttf"

var font: Font

const META_UPGRADES := {
	"hp": {"name": "튼튼한 몸", "desc": "시작 최대 체력 +15", "max": 10, "base_cost": 20},
	"power": {"name": "말랑 펀치", "desc": "공격력 +8%", "max": 10, "base_cost": 25},
	"speed": {"name": "총총 걸음", "desc": "이동 속도 +4%", "max": 5, "base_cost": 30},
	"greed": {"name": "반짝 주머니", "desc": "코인 획득량 +15%", "max": 10, "base_cost": 30},
	"magnet": {"name": "끌림 자석", "desc": "아이템 획득 범위 +12%", "max": 5, "base_cost": 20},
	"reroll": {"name": "다시 뽑기", "desc": "판마다 강화 다시 뽑기 +1회", "max": 3, "base_cost": 80},
}
const META_ORDER := ["hp", "power", "speed", "greed", "magnet", "reroll"]

var coins: int = 0
var meta_levels: Dictionary = {}
var best_time: float = 0.0
var best_level: int = 0
var best_kills: int = 0
var total_runs: int = 0
var clears: int = 0
var best_endless_time: float = 0.0
var best_endless_bosses: int = 0

var ui_theme: Theme


func _ready() -> void:
	# preload 대신 load: 첫 임포트 전에 스크립트가 컴파일돼도 오류가 나지 않게 합니다.
	font = load(FONT_PATH) as Font
	ui_theme = _build_theme()
	load_game()


func get_level(id: String) -> int:
	return int(meta_levels.get(id, 0))


func get_cost(id: String) -> int:
	var lv := get_level(id)
	return int(round(META_UPGRADES[id]["base_cost"] * pow(1.6, lv)))


func is_maxed(id: String) -> bool:
	return get_level(id) >= int(META_UPGRADES[id]["max"])


func can_buy(id: String) -> bool:
	return not is_maxed(id) and coins >= get_cost(id)


func buy(id: String) -> bool:
	if not can_buy(id):
		return false
	coins -= get_cost(id)
	meta_levels[id] = get_level(id) + 1
	save_game()
	return true


## 한 판 결과를 기록하고, 신기록 여부를 돌려줍니다.
func record_run(earned_coins: int, time: float, level: int, kills: int, cleared: bool,
		mode: String = "normal", bosses: int = 0) -> Dictionary:
	coins += earned_coins
	total_runs += 1
	if cleared:
		clears += 1
	var rec := {"time": time > best_time, "level": level > best_level, "kills": kills > best_kills}
	if mode == "endless":
		rec["endless_time"] = time > best_endless_time
		rec["endless_bosses"] = bosses > best_endless_bosses
		best_endless_time = max(best_endless_time, time)
		best_endless_bosses = max(best_endless_bosses, bosses)
	best_time = max(best_time, time)
	best_level = max(best_level, level)
	best_kills = max(best_kills, kills)
	save_game()
	return rec


func save_game() -> void:
	var data := {
		"coins": coins,
		"meta_levels": meta_levels,
		"best_time": best_time,
		"best_level": best_level,
		"best_kills": best_kills,
		"total_runs": total_runs,
		"clears": clears,
		"best_endless_time": best_endless_time,
		"best_endless_bosses": best_endless_bosses,
	}
	var f := FileAccess.open(SAVE_PATH, FileAccess.WRITE)
	if f == null:
		push_warning("저장 실패: %s" % FileAccess.get_open_error())
		return
	f.store_string(JSON.stringify(data))


func load_game() -> void:
	if not FileAccess.file_exists(SAVE_PATH):
		return
	var f := FileAccess.open(SAVE_PATH, FileAccess.READ)
	if f == null:
		return
	var parsed = JSON.parse_string(f.get_as_text())
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	coins = int(parsed.get("coins", 0))
	best_time = float(parsed.get("best_time", 0.0))
	best_level = int(parsed.get("best_level", 0))
	best_kills = int(parsed.get("best_kills", 0))
	total_runs = int(parsed.get("total_runs", 0))
	clears = int(parsed.get("clears", 0))
	best_endless_time = float(parsed.get("best_endless_time", 0.0))
	best_endless_bosses = int(parsed.get("best_endless_bosses", 0))
	meta_levels = {}
	var ml = parsed.get("meta_levels", {})
	if typeof(ml) == TYPE_DICTIONARY:
		for k in ml:
			if META_UPGRADES.has(k):
				meta_levels[k] = clampi(int(ml[k]), 0, int(META_UPGRADES[k]["max"]))


func reset_save() -> void:
	coins = 0
	meta_levels = {}
	best_time = 0.0
	best_level = 0
	best_kills = 0
	total_runs = 0
	clears = 0
	best_endless_time = 0.0
	best_endless_bosses = 0
	save_game()


func format_time(t: float) -> String:
	var s := int(t)
	return "%d:%02d" % [floori(s / 60.0), s % 60]


func _box(bg: Color, border: Color, radius: int = 22, bw: int = 4) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(bw)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = 18
	sb.content_margin_right = 18
	sb.content_margin_top = 10
	sb.content_margin_bottom = 10
	sb.anti_aliasing = true
	return sb


func _build_theme() -> Theme:
	var th := Theme.new()
	if font:
		th.default_font = font
	th.default_font_size = 30
	var brown := Color("6b4f3f")
	th.set_color("font_color", "Label", brown)
	th.set_color("font_color", "Button", brown)
	th.set_color("font_hover_color", "Button", brown)
	th.set_color("font_pressed_color", "Button", brown)
	th.set_color("font_focus_color", "Button", brown)
	th.set_color("font_disabled_color", "Button", Color(brown, 0.45))
	th.set_stylebox("normal", "Button", _box(Color("fff3d6"), brown))
	th.set_stylebox("hover", "Button", _box(Color("ffe8b0"), brown))
	th.set_stylebox("pressed", "Button", _box(Color("ffd780"), brown))
	th.set_stylebox("focus", "Button", _box(Color(0, 0, 0, 0), Color("ff9fb2"), 22, 4))
	th.set_stylebox("disabled", "Button", _box(Color("eee6da"), Color(brown, 0.4)))
	th.set_stylebox("panel", "PanelContainer", _box(Color("fffaf2"), brown, 28))
	return th
