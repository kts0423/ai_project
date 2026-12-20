## 사용자 설정(autoload "Settings"): 음량·마우스/패드 감도·시점 흔들림·전체 화면·그림자·시야 거리·FPS 제한·키 배치.
## user://settings.cfg에 저장한다. 값을 바꾸면 apply()가 엔진·오디오에 반영하고 changed 신호로 게임 노드에 알린다.
extends Node

signal changed

const PATH := "user://settings.cfg"
const DEFAULTS := {
	"master_volume": 1.0,
	"sfx_volume": 1.0,
	"ambient_volume": 1.0,
	"ui_volume": 1.0,
	"mouse_sensitivity": 1.0,
	"stick_sensitivity": 1.0,
	"view_bob": true,
	"fullscreen": false,
	"shadows": true,
	"view_radius": 3,
	"max_fps": 0,
}
const VIEW_RADIUS_RANGE := Vector2i(2, 4)
const SENSITIVITY_RANGE := Vector2(0.25, 3.0)
const FPS_CHOICES := [0, 30, 60]
const VOLUME_BUSES := {"master_volume": "Master", "sfx_volume": "SFX", "ambient_volume": "Ambient", "ui_volume": "UI"}

var values: Dictionary = {}
## 사용자가 바꾼 키보드 키: 액션 -> 물리 키 코드(InputSetup.REBINDABLE만)
var key_overrides: Dictionary = {}
var path := PATH


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	values = DEFAULTS.duplicate()
	# 자동 테스트 중에는 사용자 설정 파일을 읽지도 쓰지도 않는다(결과가 PC마다 달라지지 않고, 시험이 실제 설정을 덮지 않게)
	if _running_tests():
		path = "user://settings_test_run.cfg"
	else:
		load_file()
	apply()


static func _running_tests() -> bool:
	for a in OS.get_cmdline_args():
		if str(a).contains("test_runner"):
			return true
	return false


func get_value(key: String) -> Variant:
	return values.get(key, DEFAULTS.get(key))


## 값 하나를 바꾸고 반영한다(범위 밖은 잘라 냄). save_now면 파일에도 쓴다.
func set_value(key: String, v: Variant, save_now := false) -> void:
	if not DEFAULTS.has(key):
		push_warning("Settings: 모르는 설정 %s" % key)
		return
	values[key] = _sanitize(key, v)
	apply()
	if save_now:
		save_file()


func _sanitize(key: String, v: Variant) -> Variant:
	match typeof(DEFAULTS[key]):
		TYPE_BOOL:
			return bool(v)
		TYPE_INT:
			if key == "view_radius":
				return clampi(int(v), VIEW_RADIUS_RANGE.x, VIEW_RADIUS_RANGE.y)
			if key == "max_fps":
				return int(v) if FPS_CHOICES.has(int(v)) else 0
			return int(v)
		TYPE_FLOAT:
			if key == "mouse_sensitivity" or key == "stick_sensitivity":
				return clampf(float(v), SENSITIVITY_RANGE.x, SENSITIVITY_RANGE.y)
			return clampf(float(v), 0.0, 1.0)
	return v


func reset_to_defaults() -> void:
	values = DEFAULTS.duplicate()
	apply()


## 키 하나를 바꾼다(키보드 물리 키 코드). 기본 키와 같으면 바꾼 기록을 지운다.
func set_key(action: String, keycode: int) -> bool:
	if not InputSetup.is_rebindable(action) or keycode == KEY_NONE or keycode == KEY_ESCAPE:
		return false
	var defaults: Array = InputSetup.DEFAULT_KEYS.get(action, [])
	if defaults.size() == 1 and int(defaults[0]) == keycode:
		key_overrides.erase(action)
	else:
		key_overrides[action] = keycode
	apply()
	return true


func reset_keys() -> void:
	key_overrides.clear()
	apply()


func apply() -> void:
	InputSetup.apply_bindings(key_overrides)
	for key: String in VOLUME_BUSES:
		Sfx.set_volume(VOLUME_BUSES[key], float(get_value(key)))
	Engine.max_fps = int(get_value("max_fps"))
	if DisplayServer.get_name() != "headless":
		var want := DisplayServer.WINDOW_MODE_FULLSCREEN if bool(get_value("fullscreen")) else DisplayServer.WINDOW_MODE_WINDOWED
		if DisplayServer.window_get_mode() != want and not (want == DisplayServer.WINDOW_MODE_WINDOWED and DisplayServer.window_get_mode() == DisplayServer.WINDOW_MODE_MAXIMIZED):
			DisplayServer.window_set_mode(want)
	changed.emit()


func save_file() -> Error:
	var cf := ConfigFile.new()
	for k: String in values:
		cf.set_value("settings", k, values[k])
	for a: String in key_overrides:
		cf.set_value("keys", a, key_overrides[a])
	return cf.save(path)


func load_file() -> Error:
	var cf := ConfigFile.new()
	var err := cf.load(path)
	if err != OK:
		return err
	for k: String in DEFAULTS:
		if cf.has_section_key("settings", k):
			values[k] = _sanitize(k, cf.get_value("settings", k))
	key_overrides.clear()
	if cf.has_section("keys"):
		for a: String in cf.get_section_keys("keys"):
			var code := int(cf.get_value("keys", a, 0))
			if InputSetup.is_rebindable(a) and code > 0 and code != KEY_ESCAPE:
				key_overrides[a] = code
	return OK
