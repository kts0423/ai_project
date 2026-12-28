## 사용자 설정(autoload "Settings"): 언어·음량(음악 포함)·마우스/패드 감도·시점 흔들림·시야각·비네트·창 모양과 크기·글자 크기·소리 자막·그림자·시야 거리·풀·FPS 제한·
## 3D 해상도 배율(FSR)·그래픽 품질 단계·키 배치.
## user://settings.cfg에 저장한다. 값을 바꾸면 apply()가 엔진·오디오에 반영하고 changed 신호로 게임 노드에 알린다.
extends Node

signal changed
## 화면 언어가 바뀜(TranslationServer 로캘이 이미 바뀐 뒤). 메뉴처럼 글자를 한 번만 만드는 화면은 다시 만든다.
signal language_changed

const PATH := "user://settings.cfg"
const DEFAULTS := {
	"language": "auto",
	"master_volume": 1.0,
	"sfx_volume": 1.0,
	"ambient_volume": 1.0,
	"music_volume": 0.7,
	"ui_volume": 1.0,
	"mouse_sensitivity": 1.0,
	"stick_sensitivity": 1.0,
	"invert_y": false,
	"invert_fly": false,
	"crouch_toggle": false,
	"view_bob": true,
	"fov": 75.0,
	"vignette": true,
	"window_mode": "window",
	"window_size": Vector2i(1280, 720),
	"ui_scale": 1.0,
	"captions": false,
	"vsync": true,
	"brightness": 1.0,
	"shadows": true,
	"view_radius": 3,
	"grass": 3,
	"effects": 2,
	"max_fps": 0,
	"render_scale": 1.0,
	"fsr": true,
	"person_name": "",
	"person_look": "",
	"guests_tear_down": true,
	"together_foes": 1,
	"friendly_fire": false,
	"own_tech": false,
	"last_address": "",
}
## 3D 해상도 배율 선택지(1.0 = 화면 해상도 그대로). 낮을수록 3D를 작게 그려 키운다(빠름, 흐림).
const RENDER_SCALES := [1.0, 0.85, 0.75, 0.6]
## 그래픽 품질 단계: 고르면 아래 값을 한꺼번에 바꾼다. 값이 어느 단계와도 다르면 "custom"(사용자 지정).
## 기본값은 "high"와 같다.
const QUALITY_PRESETS := {
	"low": {"shadows": false, "view_radius": 2, "grass": 1, "effects": 0, "render_scale": 0.75},
	"medium": {"shadows": true, "view_radius": 3, "grass": 2, "effects": 1, "render_scale": 0.85},
	"high": {"shadows": true, "view_radius": 3, "grass": 3, "effects": 2, "render_scale": 1.0},
}
## v0.49까지의 단계(풀 0~2, "effects" 없음). 그때 저장한 설정이 이 중 하나와 같으면 같은 이름의 새 단계로 옮긴다.
const OLD_PRESETS := {
	"low": {"shadows": false, "view_radius": 2, "grass": 0, "render_scale": 0.75},
	"medium": {"shadows": true, "view_radius": 3, "grass": 1, "render_scale": 0.85},
	"high": {"shadows": true, "view_radius": 3, "grass": 2, "render_scale": 1.0},
}
const QUALITY_CHOICES := ["low", "medium", "high", "custom"]
const VIEW_RADIUS_RANGE := Vector2i(2, 4)
const SENSITIVITY_RANGE := Vector2(0.25, 3.0)
## 세로 시야각(도)
const FOV_RANGE := Vector2(70.0, 90.0)
const BRIGHTNESS_RANGE := Vector2(0.7, 1.5)
## 창 모양: 창 / 테두리 없이 모니터를 채움(다른 창으로 바로 넘어감) / 화면을 혼자 쓰는 전체 화면
const WINDOW_MODES := ["window", "borderless", "fullscreen"]
## 고를 수 있는 창 크기. 모니터에 들어가는 것만 보인다(sizes_for).
const WINDOW_SIZES := [Vector2i(1024, 768), Vector2i(1280, 720), Vector2i(1280, 800), Vector2i(1366, 768), Vector2i(1600, 900), Vector2i(1680, 1050),
	Vector2i(1920, 1080), Vector2i(1920, 1200), Vector2i(2560, 1080), Vector2i(2560, 1440), Vector2i(3440, 1440), Vector2i(3840, 2160)]
const MIN_WINDOW := Vector2i(960, 540)
## 창 테두리와 제목 줄이 차지하는 자리(어림)
const WINDOW_FRAME := Vector2i(16, 40)
## 글자와 화면(HUD·창) 크기
const UI_SCALES := [0.9, 1.0, 1.15, 1.3]
const RESIZE_SETTLE_SEC := 0.6
const FPS_CHOICES := [0, 30, 60, 120, 144]
## "auto" = 시스템 언어가 한국어면 한국어, 아니면 영어
const LANGUAGES := ["auto", "ko", "en"]
const VOLUME_BUSES := {"master_volume": "Master", "sfx_volume": "SFX", "ambient_volume": "Ambient", "music_volume": "Music", "ui_volume": "UI"}

var values: Dictionary = {}
## 사용자가 바꾼 키보드 키: 액션 -> 물리 키 코드(InputSetup.REBINDABLE만)
var key_overrides: Dictionary = {}
## 제작 창에서 별표를 단 제작법
var favorites: PackedStringArray = []
var path := PATH
var _window_done: Array = []  # 마지막으로 맞춘 [창 모양, 창 크기]: 사용자가 끌어 바꾼 창을 다른 설정을 만질 때 되돌리지 않게
var _resize_wait: Timer
## 내장 그래픽 첫 실행 자동 품질을 이미 판단했는가(settings.cfg [meta] auto_quality). 한 번만 한다.
var auto_quality_checked := false
## 이번 실행에서 자동으로 "low"를 골랐는가(시작 메뉴 알림용)
var auto_quality_applied := false
## 명령줄 "-- --lang=ko|en"으로 정한 언어(캡처·점검용, 저장 안 함). "" = 설정값을 따름
var _cmd_lang := ""


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	values = DEFAULTS.duplicate()
	for a in OS.get_cmdline_user_args():
		if str(a).begins_with("--lang=") and LANGUAGES.has(str(a).substr(7)):
			_cmd_lang = str(a).substr(7)
	# 자동 테스트 중에는 사용자 설정 파일을 읽지도 쓰지도 않는다(결과가 PC마다 달라지지 않고, 시험이 실제 설정을 덮지 않게)
	if _running_tests():
		path = "user://settings_test_run.cfg"
	else:
		load_file()
		if OS.has_feature("template") and not OS.get_cmdline_user_args().has("--selfcheck") and not PerfRun.requested():
			_auto_quality(RenderingServer.get_video_adapter_type(), RenderingServer.get_video_adapter_name())
	apply()
	if DisplayServer.get_name() != "headless":
		get_window().min_size = MIN_WINDOW
		_resize_wait = Timer.new()
		_resize_wait.one_shot = true
		_resize_wait.wait_time = RESIZE_SETTLE_SEC
		_resize_wait.timeout.connect(_keep_dragged_size)
		add_child(_resize_wait)
		get_window().size_changed.connect(_resize_wait.start)


## 기본값으로 되돌리고, 앞으로 바꾸는 값이 사용자의 설정 파일에 쓰이지 않게 한다(성능 측정용).
func use_scratch_file() -> void:
	path = "user://settings_perf.cfg"
	values = DEFAULTS.duplicate()


static func _running_tests() -> bool:
	for a in OS.get_cmdline_args():
		if str(a).contains("test_runner"):
			return true
	return false


func get_value(key: String) -> Variant:
	if key == "quality":
		return quality()
	return values.get(key, DEFAULTS.get(key))


## 지금 값이 맞는 품질 단계 이름. 어느 단계와도 다르면 "custom".
func quality() -> String:
	for q: String in QUALITY_PRESETS:
		var same := true
		for k: String in QUALITY_PRESETS[q]:
			var want: Variant = QUALITY_PRESETS[q][k]
			var have: Variant = get_value(k)
			if not (is_equal_approx(float(have), float(want)) if typeof(want) == TYPE_FLOAT else have == want):
				same = false
				break
		if same:
			return q
	return "custom"


## 품질 단계 하나를 고른다(그 단계 값들을 한꺼번에). "custom"이나 모르는 이름은 아무것도 안 바꾼다.
func apply_quality(q: String) -> void:
	if not QUALITY_PRESETS.has(q):
		return
	for k: String in QUALITY_PRESETS[q]:
		values[k] = _sanitize(k, QUALITY_PRESETS[q][k])
	apply()


## 저사양(내장 그래픽·소프트웨어) GPU인가. Vulkan/D3D12는 종류를 알려 주고, OpenGL은 종류를 모를 수 있어 이름도 본다.
static func is_low_end_gpu(adapter_type: int, adapter_name: String) -> bool:
	if adapter_type == RenderingDevice.DEVICE_TYPE_INTEGRATED_GPU or adapter_type == RenderingDevice.DEVICE_TYPE_CPU:
		return true
	if adapter_type == RenderingDevice.DEVICE_TYPE_DISCRETE_GPU:
		return false
	var n := adapter_name.to_lower()
	return n.contains("intel") and not n.contains("arc")


## 처음 켤 때 고를 품질. 요즘 내장 그래픽은 "보통"으로 60프레임이 나온다(Iris Xe 실측: 1080p 보통 평균 68~96). 그 밖의 저사양은 "낮음".
static func start_quality(adapter_type: int, adapter_name: String) -> String:
	if not is_low_end_gpu(adapter_type, adapter_name):
		return "high"
	var n := adapter_name.to_lower()
	for strong: String in ["iris(r) xe", "iris xe", "arc", "680m", "760m", "780m", "880m", "890m"]:
		if n.contains(strong):
			return "medium"
	return "low"


## 처음 한 번: 저사양 GPU이고 그래픽 값을 아직 안 바꿨으면(기본 = "high") 맞는 단계로 시작한다. 결과는 파일에 남겨 다시 하지 않는다.
func _auto_quality(adapter_type: int, adapter_name: String) -> bool:
	if auto_quality_checked:
		return false
	auto_quality_checked = true
	auto_quality_applied = quality() == "high" and is_low_end_gpu(adapter_type, adapter_name)
	if auto_quality_applied:
		apply_quality(start_quality(adapter_type, adapter_name))
	save_file()
	return auto_quality_applied


## 값 하나를 바꾸고 반영한다(범위 밖은 잘라 냄). save_now면 파일에도 쓴다.
func set_value(key: String, v: Variant, save_now := false) -> void:
	if key == "quality":
		apply_quality(str(v))
		if save_now:
			save_file()
		return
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
			if key == "grass":
				return clampi(int(v), 0, Grass.MAX_LEVEL)
			if key == "effects":
				return clampi(int(v), 0, 2)
			if key == "max_fps":
				return int(v) if FPS_CHOICES.has(int(v)) else 0
			return int(v)
		TYPE_STRING:
			if key == "language":
				return str(v) if LANGUAGES.has(str(v)) else "auto"
			if key == "window_mode":
				return str(v) if WINDOW_MODES.has(str(v)) else "window"
			return str(v)
		TYPE_VECTOR2I:
			return (v as Vector2i).max(MIN_WINDOW) if typeof(v) == TYPE_VECTOR2I else DEFAULTS[key]
		TYPE_FLOAT:
			if key == "render_scale" or key == "ui_scale":
				var choices: Array = RENDER_SCALES if key == "render_scale" else UI_SCALES
				var best: float = choices[0]
				for c: float in choices:
					if absf(c - float(v)) < absf(best - float(v)):
						best = c
				return best
			if key == "mouse_sensitivity" or key == "stick_sensitivity":
				return clampf(float(v), SENSITIVITY_RANGE.x, SENSITIVITY_RANGE.y)
			if key == "fov":
				return clampf(roundf(float(v)), FOV_RANGE.x, FOV_RANGE.y)
			if key == "brightness":
				return clampf(float(v), BRIGHTNESS_RANGE.x, BRIGHTNESS_RANGE.y)
			return clampf(float(v), 0.0, 1.0)
	return v


func reset_to_defaults() -> void:
	values = DEFAULTS.duplicate()
	apply()


## 이 설정들만 기본값으로(설정 화면의 한 쪽).
func reset_some(keys: Array) -> void:
	for k: String in keys:
		if DEFAULTS.has(k):
			values[k] = DEFAULTS[k]
	apply()


## 키 하나를 바꾼다(키보드 물리 키 코드, 마우스 단추는 InputSetup.MOUSE_CODES의 음수). 기본 키와 같으면 바꾼 기록을 지운다.
func set_key(action: String, keycode: int) -> bool:
	if not InputSetup.is_rebindable(action) or not InputSetup.is_code(keycode):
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


## 실제로 쓸 로캘("ko"/"en"). 자동 시험 중 "auto"는 한국어(시험이 한국어 문구를 비교하므로).
func locale() -> String:
	var choice := _cmd_lang if not _cmd_lang.is_empty() else str(get_value("language"))
	return resolve_locale(choice, "ko" if _running_tests() else OS.get_locale_language())


static func resolve_locale(choice: String, os_language: String) -> String:
	if choice == "ko" or choice == "en":
		return choice
	return "ko" if os_language == "ko" else "en"


func apply() -> void:
	var loc := locale()
	var lang_changed := TranslationServer.get_locale() != loc
	if lang_changed:
		TranslationServer.set_locale(loc)
	InputSetup.apply_bindings(key_overrides)
	for key: String in VOLUME_BUSES:
		Sfx.set_volume(VOLUME_BUSES[key], float(get_value(key)))
	Engine.max_fps = int(get_value("max_fps"))
	_apply_render_scale(get_viewport())
	get_window().content_scale_factor = float(get_value("ui_scale"))
	if DisplayServer.get_name() != "headless":
		var sync := DisplayServer.VSYNC_ENABLED if bool(get_value("vsync")) else DisplayServer.VSYNC_DISABLED
		if DisplayServer.window_get_vsync_mode() != sync and not OS.get_cmdline_args().has("--disable-vsync"):
			DisplayServer.window_set_vsync_mode(sync)
		_apply_window()
	if lang_changed:
		language_changed.emit()
	changed.emit()


## 창 모양과 크기. 값이 바뀌었을 때만 손댄다.
func _apply_window() -> void:
	var mode := str(get_value("window_mode"))
	var size: Vector2i = get_value("window_size")
	if _window_done == [mode, size]:
		return
	var from_cmd := _window_done.is_empty() and _sized_by_command()
	_window_done = [mode, size]
	var win := get_window()  # DisplayServer로 바로 바꾸면 켜는 중에 이 노드가 프로젝트 기본 크기로 되돌린다
	if mode != "window":
		win.mode = Window.MODE_FULLSCREEN if mode == "borderless" else Window.MODE_EXCLUSIVE_FULLSCREEN
		return
	win.mode = Window.MODE_WINDOWED
	var usable := DisplayServer.screen_get_usable_rect(DisplayServer.window_get_current_screen())
	size = fit_size(size, usable.size)
	if from_cmd or win.size == size:
		return
	win.size = size
	var at := usable.position + (usable.size - size) / 2
	win.position = Vector2i(at.x, maxi(at.y, usable.position.y + WINDOW_FRAME.y))


## 이 자리(작업 표시줄을 뺀 모니터)에 테두리까지 들어가는 창 크기. 작은 모니터로 옮겨도 창 끝이 화면 밖에 남지 않게 한다.
static func fit_size(size: Vector2i, usable: Vector2i) -> Vector2i:
	return size.min(usable - WINDOW_FRAME).max(MIN_WINDOW)


## 설정에 보일 창 크기들: 모니터에 들어가는 것과, 끌어서 맞춘 지금 크기.
static func sizes_for(usable: Vector2i, now: Vector2i) -> Array[Vector2i]:
	var out: Array[Vector2i] = []
	for s: Vector2i in WINDOW_SIZES:
		if fit_size(s, usable) == s:
			out.append(s)
	if not out.has(now):
		out.append(now)
	out.sort()
	return out


func window_sizes() -> Array[Vector2i]:
	var now: Vector2i = get_value("window_size")
	if DisplayServer.get_name() == "headless":
		return sizes_for(Vector2i(1920, 1032), now)
	return sizes_for(DisplayServer.screen_get_usable_rect(DisplayServer.window_get_current_screen()).size, now)


## 창 모서리를 끌어 크기를 바꾸면 그 크기를 기억한다(다음에 켤 때 그대로).
func _keep_dragged_size() -> void:
	if str(get_value("window_mode")) != "window" or DisplayServer.window_get_mode() != DisplayServer.WINDOW_MODE_WINDOWED or _sized_by_command():
		return
	var now := DisplayServer.window_get_size()
	if now == get_value("window_size"):
		return
	values["window_size"] = now
	_window_done = ["window", now]
	changed.emit()
	save_file()


## 명령줄로 창 크기를 정한 실행(캡처·점검)에서는 그 크기를 지킨다.
static func _sized_by_command() -> bool:
	return OS.get_cmdline_args().has("--resolution")


func set_favorite(recipe: String, on: bool) -> void:
	var at := favorites.find(recipe)
	if on and at < 0:
		favorites.append(recipe)
	elif not on and at >= 0:
		favorites.remove_at(at)
	save_file()


## 3D 해상도 배율과 확대 방식. FSR 1.0은 Forward+에서만 되므로(Godot 문서) 다른 렌더러나 배율 1.0이면 단순(쌍선형) 확대.
func _apply_render_scale(vp: Viewport) -> void:
	if vp == null:
		return
	var s := float(get_value("render_scale"))
	vp.scaling_3d_scale = s
	vp.scaling_3d_mode = Viewport.SCALING_3D_MODE_FSR if uses_fsr() else Viewport.SCALING_3D_MODE_BILINEAR
	# 풀잎·나뭇잎의 계단 모양 가장자리를 다듬는다
	vp.screen_space_aa = [Viewport.SCREEN_SPACE_AA_DISABLED, Viewport.SCREEN_SPACE_AA_FXAA, Viewport.SCREEN_SPACE_AA_SMAA][int(get_value("effects"))]


## 지금 FSR 확대를 쓰는가(배율 < 1, FSR 켬, Forward+).
func uses_fsr() -> bool:
	return float(get_value("render_scale")) < 1.0 and bool(get_value("fsr")) \
		and RenderingServer.get_current_rendering_method() == "forward_plus"


func save_file() -> Error:
	var cf := ConfigFile.new()
	if auto_quality_checked:
		cf.set_value("meta", "auto_quality", true)
	for k: String in values:
		cf.set_value("settings", k, values[k])
	for a: String in key_overrides:
		cf.set_value("keys", a, key_overrides[a])
	if not favorites.is_empty():
		cf.set_value("craft", "favorites", favorites)
	return cf.save(path)


func load_file() -> Error:
	var cf := ConfigFile.new()
	var err := cf.load(path)
	if err != OK:
		return err
	for k: String in DEFAULTS:
		if cf.has_section_key("settings", k):
			values[k] = _sanitize(k, cf.get_value("settings", k))
	if bool(cf.get_value("settings", "fullscreen", false)) and not cf.has_section_key("settings", "window_mode"):
		values["window_mode"] = "borderless"  # v0.80까지의 "전체 화면"이 이것이었다
	favorites = PackedStringArray(cf.get_value("craft", "favorites", []))
	if cf.has_section("settings") and not cf.has_section_key("settings", "effects"):
		_upgrade_quality()
	auto_quality_checked = bool(cf.get_value("meta", "auto_quality", false))
	key_overrides.clear()
	if cf.has_section("keys"):
		for a: String in cf.get_section_keys("keys"):
			var code := int(cf.get_value("keys", a, 0))
			if InputSetup.is_rebindable(a) and InputSetup.is_code(code):
				key_overrides[a] = code
	return OK


## 예전 설정 파일을 새 품질 단계로 옮긴다. 직접 고른 값(사용자 지정)은 두고, 새 항목인 화면 효과만 그림자 설정에 맞춘다.
func _upgrade_quality() -> void:
	for q: String in OLD_PRESETS:
		var same := true
		for k: String in OLD_PRESETS[q]:
			same = same and is_equal_approx(float(values[k]), float(OLD_PRESETS[q][k]))
		if same:
			for k: String in QUALITY_PRESETS[q]:
				values[k] = QUALITY_PRESETS[q][k]
			return
	values["effects"] = 1 if bool(values["shadows"]) else 0
