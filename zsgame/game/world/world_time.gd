## 게임 시간·날씨 상태(전역). 조명·좀비·체온이 여기 값을 읽는다.
## 날씨는 data/world.json의 확률표(next)로 다음 상태를 고른다(마르코프 체인).
extends Node

signal hour_changed(hour: int)
signal weather_changed(weather_id: String)
signal day_started(day: int)

const PATH := "res://data/world.json"
const PERSIST_KEY := "world_time"

var cfg: Dictionary = {}
## 0~24 실수 시각
var hour := 8.0
var day := 1
var weather := "clear"
var weather_left := 300.0
## 시간 흐름 배율(테스트·디버그용). 0이면 멈춤.
var time_scale := 1.0
var rng := RandomNumberGenerator.new()

var _last_whole_hour := -1
## 바람 세기 0~1. 날씨가 바뀌면 서서히 따라간다.
var _wind := 0.3
const WIND_CHANGE_PER_SEC := 0.02


func _ready() -> void:
	add_to_group("persist")
	cfg = DataFiles.load_dict(PATH)
	reset()


func reset(seed_value: int = 0) -> void:
	rng.seed = seed_value if seed_value != 0 else randi()
	hour = float(cfg["time"]["start_hour"])
	day = 1
	_set_weather(str(cfg["weather"]["start"]), true)
	_last_whole_hour = int(hour)


func _physics_process(delta: float) -> void:
	advance(delta * time_scale)


## 실제 초 단위로 시간을 진행한다.
func advance(real_seconds: float) -> void:
	if real_seconds <= 0.0:
		return
	hour += real_seconds * 24.0 / float(cfg["time"]["day_length_sec"])
	while hour >= 24.0:
		hour -= 24.0
		day += 1
		day_started.emit(day)
	var whole := int(hour)
	if whole != _last_whole_hour:
		_last_whole_hour = whole
		hour_changed.emit(whole)
	_wind = move_toward(_wind, _wind_goal(), WIND_CHANGE_PER_SEC * real_seconds)
	weather_left -= real_seconds
	while weather_left <= 0.0:
		var carry := weather_left
		_set_weather(_pick_next_weather(), false)
		weather_left += carry


func set_hour(h: float) -> void:
	hour = fposmod(h, 24.0)
	_last_whole_hour = int(hour)
	hour_changed.emit(_last_whole_hour)


func is_night() -> bool:
	var ns := float(cfg["time"]["night_start_hour"])
	var ne := float(cfg["time"]["night_end_hour"])
	return hour >= ns or hour < ne


## 0(한낮) ~ 1(한밤) 사이의 어둠 정도. 해질녘·새벽에 부드럽게 바뀐다.
func darkness() -> float:
	# 정오 1, 자정 -1 인 코사인
	var c := cos((hour - 12.0) / 24.0 * TAU)
	return clampf(0.5 - c * 1.2, 0.0, 1.0)


func weather_cfg(id: String = "") -> Dictionary:
	return cfg["weather"]["states"].get(weather if id.is_empty() else id, {})


func weather_ids() -> PackedStringArray:
	return PackedStringArray(cfg["weather"]["states"].keys())


func weather_name() -> String:
	return L.t(str(weather_cfg().get("name", weather)))


func _wind_goal() -> float:
	return float(weather_cfg().get("wind", 0.3))


## 지금 바람 세기 0~1: 날씨마다의 세기에 돌풍이 얹힌다(시각으로 정해져서 저장·불러오기 뒤에도 같다).
func wind_strength() -> float:
	var t := day * 24.0 + hour
	return clampf(_wind * (1.0 + 0.22 * sin(t * 5.3) + 0.13 * sin(t * 13.7 + 1.0)), 0.0, 1.0)


## 바람이 부는 방향(수평). 하루에 걸쳐 천천히 돈다.
func wind_direction() -> Vector3:
	var a := (day * 24.0 + hour) * 0.11
	return Vector3(cos(a), 0, sin(a))


## 바깥 기온(°C): 낮·밤 기온을 어둠 정도로 섞고 날씨 보정.
func ambient_temperature() -> float:
	var t: Dictionary = cfg["temperature"]
	var base := lerpf(float(t["day_c"]), float(t["night_c"]), darkness())
	return base + float(weather_cfg().get("temp_offset_c", 0.0))


func is_wet() -> bool:
	return bool(weather_cfg().get("wet", false))


func zombie_sight_multiplier() -> float:
	return float(weather_cfg().get("zombie_sight", 1.0))


func zombie_hearing_multiplier() -> float:
	return float(weather_cfg().get("zombie_hearing", 1.0))


## 날씨를 바로 바꾼다(디버그·이벤트용).
func force_weather(id: String) -> bool:
	if not cfg["weather"]["states"].has(id):
		return false
	_set_weather(id, true)
	return true


func _set_weather(id: String, at_once: bool) -> void:
	var changed := id != weather
	weather = id
	if at_once:
		_wind = _wind_goal()
	var w := weather_cfg()
	weather_left = rng.randf_range(float(w.get("min_sec", 60)), float(w.get("max_sec", 120)))
	if changed:
		weather_changed.emit(weather)


func _pick_next_weather() -> String:
	var nxt: Dictionary = weather_cfg().get("next", {})
	var total := 0.0
	for k: String in nxt:
		total += float(nxt[k])
	if total <= 0.0:
		return weather
	var r := rng.randf() * total
	for k: String in nxt:
		r -= float(nxt[k])
		if r <= 0.0:
			return k
	return nxt.keys()[-1]


func format_clock() -> String:
	var h := int(hour)
	var m := int((hour - h) * 60.0)
	return L.t("%d일차 %02d:%02d") % [day, h, m]


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"hour": hour, "day": day, "weather": weather, "weather_left": weather_left, "wind": _wind}


func load_state(d: Dictionary) -> void:
	hour = fposmod(float(d.get("hour", hour)), 24.0)
	day = int(d.get("day", day))
	var w := str(d.get("weather", weather))
	if cfg["weather"]["states"].has(w):
		var changed := w != weather
		weather = w
		if changed:
			weather_changed.emit(weather)
	weather_left = float(d.get("weather_left", weather_left))
	_wind = clampf(float(d.get("wind", _wind_goal())), 0.0, 1.0)
	_last_whole_hour = int(hour)
