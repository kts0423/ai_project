## 입력 액션을 코드에서 정의한다. 물리 키 기준이라 키보드 배열·한글 입력기 상태와 무관하다.
## 이 표가 기본값이고, 설정 화면에서 바꾼 키(Settings.key_overrides)가 덮어쓴다.
extends Node

const DEFAULT_KEYS := {
	"move_forward": [KEY_W],
	"move_back": [KEY_S],
	"move_left": [KEY_A],
	"move_right": [KEY_D],
	"jump": [KEY_SPACE],
	"sprint": [KEY_SHIFT],
	"crouch": [KEY_CTRL],
	"interact": [KEY_E],
	"toggle_inventory": [KEY_TAB, KEY_I],
	"quick_save": [KEY_F5],
	"quick_load": [KEY_F9],
	"release_mouse": [KEY_ESCAPE],
	"toggle_debug": [KEY_F3],
	"toggle_crafting": [KEY_C],
	"toggle_map": [KEY_M],
	"toggle_light": [KEY_F],
	"respawn": [KEY_R],
	"reload": [KEY_R],
	"drop_item": [KEY_Q],
	"toggle_build": [KEY_B],
	"toggle_hammer": [KEY_H],
	"rotate_piece": [KEY_R],
	"upgrade_piece": [KEY_U],
	"repair_piece": [KEY_G],
	"demolish_piece": [KEY_X],
	"hotbar_1": [KEY_1],
	"hotbar_2": [KEY_2],
	"hotbar_3": [KEY_3],
	"hotbar_4": [KEY_4],
	"hotbar_5": [KEY_5],
	"hotbar_6": [KEY_6],
	"build_category": [KEY_T],
	"debug_raid": [KEY_F7],
	"chat": [KEY_ENTER, KEY_KP_ENTER],
	"mark_spot": [KEY_Z],
	"crew": [KEY_V],
}

const DEFAULT_MOUSE := {
	"attack": [MOUSE_BUTTON_LEFT],
	"build_menu": [MOUSE_BUTTON_RIGHT],
	"build_next": [MOUSE_BUTTON_WHEEL_DOWN],
	"build_prev": [MOUSE_BUTTON_WHEEL_UP],
}

## 게임패드 기본 배치(Xbox 배치 기준 이름, 다른 패드는 같은 위치의 버튼).
## ["axis", 축, 방향] 또는 ["button", 버튼]. 메뉴 이동·선택·닫기는 Godot 기본 ui_* 액션(십자키·A·B)을 쓴다.
const DEFAULT_PAD := {
	"move_forward": [["axis", JOY_AXIS_LEFT_Y, -1.0]],
	"move_back": [["axis", JOY_AXIS_LEFT_Y, 1.0]],
	"move_left": [["axis", JOY_AXIS_LEFT_X, -1.0]],
	"move_right": [["axis", JOY_AXIS_LEFT_X, 1.0]],
	"look_left": [["axis", JOY_AXIS_RIGHT_X, -1.0]],
	"look_right": [["axis", JOY_AXIS_RIGHT_X, 1.0]],
	"look_up": [["axis", JOY_AXIS_RIGHT_Y, -1.0]],
	"look_down": [["axis", JOY_AXIS_RIGHT_Y, 1.0]],
	"attack": [["axis", JOY_AXIS_TRIGGER_RIGHT, 1.0]],
	"build_menu": [["axis", JOY_AXIS_TRIGGER_LEFT, 1.0]],
	"jump": [["button", JOY_BUTTON_A]],
	"respawn": [["button", JOY_BUTTON_A]],
	"sprint": [["button", JOY_BUTTON_LEFT_STICK]],
	"interact": [["button", JOY_BUTTON_X]],
	"reload": [["button", JOY_BUTTON_Y]],
	"upgrade_piece": [["button", JOY_BUTTON_Y]],
	"repair_piece": [["button", JOY_BUTTON_B]],
	"toggle_light": [["button", JOY_BUTTON_B]],  # 망치를 들었을 때는 수리가 먼저
	"demolish_piece": [["button", JOY_BUTTON_RIGHT_STICK]],
	"crouch_toggle": [["button", JOY_BUTTON_RIGHT_STICK]],  # 망치를 들었을 때는 철거가 먼저
	"toggle_inventory": [["button", JOY_BUTTON_BACK]],
	"release_mouse": [["button", JOY_BUTTON_START]],
	"toggle_crafting": [["button", JOY_BUTTON_DPAD_UP]],
	"toggle_build": [["button", JOY_BUTTON_DPAD_DOWN]],  # 설계도 → 망치 → 넣기(BuildMode.next_tool)
	"build_category": [["button", JOY_BUTTON_DPAD_LEFT]],
	"rotate_piece": [["button", JOY_BUTTON_DPAD_RIGHT]],
	"crew": [["button", JOY_BUTTON_DPAD_LEFT]],  # 설계도·망치를 들었을 때는 건축이 먼저(play_only_pad)
	"toggle_map": [["button", JOY_BUTTON_DPAD_RIGHT]],
	"build_prev": [["button", JOY_BUTTON_LEFT_SHOULDER]],
	"build_next": [["button", JOY_BUTTON_RIGHT_SHOULDER]],
}

## Godot 기본 메뉴 액션에 없는 게임패드 버튼(기본 키보드·십자키 배치는 그대로 두고 더한다).
const UI_PAD := {
	"ui_accept": [JOY_BUTTON_A],
	"ui_cancel": [JOY_BUTTON_B],
}

## 따로 단추를 두지 않고 다른 단추로 하는 패드 조작: 액션 -> 설정과 안내에 보일 이름.
const PAD_ELSEWHERE := {"toggle_hammer": "십자 아래 두 번", "drop_item": "가방에서 X", "quick_save": "Menu에서"}
## 패드를 쓰는 동안 안내 글의 마우스 말을 바꿔 보인다(한국어·영어 글 모두. 긴 말부터).
const PAD_WORDS := [
	["우클릭", "LT"], ["좌클릭", "RT"], ["휠", "LB·RB"], ["[마우스]", "[오른쪽 스틱]"], ["·Esc", "·B"], ["/Esc", "/B"], ["Esc", "Menu"],
	["[Right-click]", "[LT]"], ["[Left Click]", "[RT]"], ["[Left click]", "[RT]"], ["Right-click", "LT"], ["Left-click", "RT"], ["right-click", "LT"], ["left-click", "RT"],
	["Right click", "LT"], ["Left click", "RT"], ["right click", "LT"], ["left click", "RT"], ["Wheel", "LB/RB"], ["wheel", "LB/RB"], ["[Mouse]", "[Right stick]"],
]

## 마지막으로 만진 것이 게임패드인가. 화면의 단추 이름이 이것을 따른다(Hud._input이 적음).
static var on_pad := false

## 설정 화면에서 바꿀 수 있는 키보드 키(순서대로 표시). 바꾸면 그 액션의 기본 키(여러 개면 모두)를 대신한다.
const REBINDABLE := [
	["move_forward", "앞으로"], ["move_back", "뒤로"], ["move_left", "왼쪽"], ["move_right", "오른쪽"],
	["jump", "점프"], ["sprint", "달리기"], ["crouch", "웅크리기"], ["interact", "줍기·뒤지기·열기"], ["reload", "재장전·화살 바꾸기"],
	["drop_item", "버리기"],
	["toggle_inventory", "인벤토리"], ["toggle_crafting", "제작·연구"], ["toggle_build", "건축 설계도 들기"],
	["toggle_hammer", "건축 망치 들기"],
	["toggle_map", "지도"], ["toggle_light", "손전등 켜기·끄기"], ["crew", "동료: 짧게 따라와·기다려, 길게 명령"],
	["build_category", "설계도: 건축·살림·기계 목록"], ["rotate_piece", "건축: 회전"], ["upgrade_piece", "망치: 강화"],
	["repair_piece", "망치: 수리"], ["demolish_piece", "망치: 철거"], ["quick_save", "빠른 저장"], ["quick_load", "빠른 불러오기"],
	["chat", "함께 하기: 채팅"], ["mark_spot", "함께 하기: 위치 표시"],
]

## 키 대신 고를 수 있는 마우스 단추: 저장하는 수(음수) -> 이름. 왼쪽·오른쪽 클릭은 공격·겨누기로 고정.
const MOUSE_CODES := {-MOUSE_BUTTON_MIDDLE: "휠 클릭", -MOUSE_BUTTON_XBUTTON1: "마우스 뒤로", -MOUSE_BUTTON_XBUTTON2: "마우스 앞으로"}
## 게임패드 단추 이름(Xbox 배치)
const PAD_BUTTONS := {JOY_BUTTON_A: "A", JOY_BUTTON_B: "B", JOY_BUTTON_X: "X", JOY_BUTTON_Y: "Y", JOY_BUTTON_LEFT_SHOULDER: "LB", JOY_BUTTON_RIGHT_SHOULDER: "RB",
	JOY_BUTTON_LEFT_STICK: "L3", JOY_BUTTON_RIGHT_STICK: "R3", JOY_BUTTON_BACK: "View", JOY_BUTTON_START: "Menu",
	JOY_BUTTON_DPAD_UP: "십자 위", JOY_BUTTON_DPAD_DOWN: "십자 아래", JOY_BUTTON_DPAD_LEFT: "십자 왼쪽", JOY_BUTTON_DPAD_RIGHT: "십자 오른쪽"}
const PAD_AXES := {JOY_AXIS_LEFT_X: "왼쪽 스틱", JOY_AXIS_LEFT_Y: "왼쪽 스틱", JOY_AXIS_RIGHT_X: "오른쪽 스틱", JOY_AXIS_RIGHT_Y: "오른쪽 스틱", JOY_AXIS_TRIGGER_LEFT: "LT", JOY_AXIS_TRIGGER_RIGHT: "RT"}

## 스틱이 이만큼 기울어야 입력으로 본다
const DEADZONE := 0.25


func _init() -> void:
	apply_defaults()


static func apply_defaults() -> void:
	apply_bindings({})


static func is_rebindable(action: String) -> bool:
	for r: Array in REBINDABLE:
		if r[0] == action:
			return true
	return false


static func action_label(action: String) -> String:
	for r: Array in REBINDABLE:
		if r[0] == action:
			return L.t(str(r[1]))
	return action


## 기본 배치를 다시 깔고, overrides(액션 -> 물리 키 코드)로 키보드 키를 바꾼다. 게임패드·마우스 배치는 그대로.
static func apply_bindings(overrides: Dictionary) -> void:
	var actions := {}
	for d: Dictionary in [DEFAULT_KEYS, DEFAULT_MOUSE, DEFAULT_PAD]:
		for a: String in d:
			actions[a] = true
	for action: String in actions:
		if not InputMap.has_action(action):
			InputMap.add_action(action, DEADZONE)
		InputMap.action_set_deadzone(action, DEADZONE)
		InputMap.action_erase_events(action)
		var keys: Array = DEFAULT_KEYS.get(action, [])
		if overrides.has(action) and is_rebindable(action):
			keys = [int(overrides[action])]
		for key: int in keys:
			if key < 0:
				var side := InputEventMouseButton.new()
				side.button_index = -key as MouseButton
				InputMap.action_add_event(action, side)
				continue
			var ev := InputEventKey.new()
			ev.physical_keycode = key
			InputMap.action_add_event(action, ev)
		for button: int in DEFAULT_MOUSE.get(action, []):
			var mev := InputEventMouseButton.new()
			mev.button_index = button
			InputMap.action_add_event(action, mev)
		for p: Array in DEFAULT_PAD.get(action, []):
			if p[0] == "axis":
				var jm := InputEventJoypadMotion.new()
				jm.axis = p[1]
				jm.axis_value = p[2]
				InputMap.action_add_event(action, jm)
			else:
				var jb := InputEventJoypadButton.new()
				jb.button_index = p[1]
				InputMap.action_add_event(action, jb)


	for action: String in UI_PAD:
		for button: int in UI_PAD[action]:
			var has := false
			for ev in InputMap.action_get_events(action):
				has = has or (ev is InputEventJoypadButton and ev.button_index == button)
			if not has:
				var ub := InputEventJoypadButton.new()
				ub.button_index = button
				InputMap.action_add_event(action, ub)


## 키 설정에 쓸 수 있는 수인가(Esc는 메뉴 전용).
static func is_code(code: int) -> bool:
	return MOUSE_CODES.has(code) or (code > KEY_NONE and code != KEY_ESCAPE)


## 입력 사건의 키 코드(마우스 단추는 음수). 쓸 수 없는 것이면 0.
static func code_of(ev: InputEvent) -> int:
	if ev is InputEventKey:
		return (ev as InputEventKey).physical_keycode
	if ev is InputEventMouseButton and MOUSE_CODES.has(-(ev as InputEventMouseButton).button_index):
		return -(ev as InputEventMouseButton).button_index
	return 0


static func code_name(code: int) -> String:
	return L.t(MOUSE_CODES[code]) if code < 0 else OS.get_keycode_string(code)


## 이 액션에 걸린 키 코드들.
static func codes(action: String) -> Array[int]:
	var out: Array[int] = []
	if InputMap.has_action(action):
		for ev in InputMap.action_get_events(action):
			var c := code_of(ev)
			if c != 0:
				out.append(c)
	return out


## 지금 이 액션의 키 이름(여러 개면 " / "로). 없으면 "".
static func key_text(action: String) -> String:
	return " / ".join(codes(action).map(code_name))


## 이 액션의 게임패드 단추 이름. 없으면 "–".
static func pad_text(action: String) -> String:
	for p: Array in DEFAULT_PAD.get("crouch_toggle" if action == "crouch" else action, []):
		if p[0] == "axis" and not p[1] in [JOY_AXIS_TRIGGER_LEFT, JOY_AXIS_TRIGGER_RIGHT]:  # 스틱은 미는 쪽까지
			var across: bool = p[1] in [JOY_AXIS_LEFT_X, JOY_AXIS_RIGHT_X]
			return L.t(PAD_AXES[p[1]]) + (("←" if across else "↑") if p[2] < 0.0 else ("→" if across else "↓"))
		return L.t(PAD_AXES[p[1]] if p[0] == "axis" else PAD_BUTTONS[p[1]])
	return L.t(PAD_ELSEWHERE[action]) if PAD_ELSEWHERE.has(action) else "–"


## 마지막 입력이 패드인지 적는다. 바뀌었으면 true. 스틱이 살짝 흔들린 것과 가만히 둔 마우스는 세지 않는다.
static func note_device(event: InputEvent) -> bool:
	var pad := on_pad
	if event is InputEventJoypadButton or (event is InputEventJoypadMotion and absf((event as InputEventJoypadMotion).axis_value) > 0.5):
		pad = true
	elif event is InputEventKey or event is InputEventMouseButton or (event is InputEventMouseMotion and (event as InputEventMouseMotion).relative.length() > 2.0):
		pad = false
	if pad == on_pad:
		return false
	on_pad = pad
	return true


## 패드를 쓰는 동안에는 글 속의 마우스 말을 패드 단추로 바꾼다.
static func device_words(text: String) -> String:
	if not on_pad or L.is_abroad():
		return text
	for w: Array in PAD_WORDS:
		text = text.replace(w[0], w[1])
	return text


## 같은 십자키를 건축과 나눠 쓰는 패드 조작이 지금 통하는가: 창이 닫혀 있고 설계도·망치를 들지 않았을 때.
static func play_only_pad(event: InputEvent, busy: bool) -> bool:
	return not (event is InputEventJoypadButton and busy)


## 같은 키를 쓰는 다른 바꿀 수 있는 액션(겹침 경고용). 기본 배치에서 원래 겹치는 R(재장전·회전)은 제외.
static func conflicts(action: String, key: int) -> PackedStringArray:
	var out: PackedStringArray = []
	for r: Array in REBINDABLE:
		var other: String = r[0]
		if other == action or _shared_by_design(action, other):
			continue
		if codes(other).has(key):
			out.append(L.t(str(r[1])))
	return out


## 건축 모드 안·밖에서 따로 쓰여 같은 키여도 되는 짝(재장전은 건축 모드에서 꺼짐).
static func _shared_by_design(a: String, b: String) -> bool:
	var build_only := ["rotate_piece", "upgrade_piece", "repair_piece", "demolish_piece"]
	var play_only := ["reload"]
	return (build_only.has(a) and play_only.has(b)) or (build_only.has(b) and play_only.has(a))


## 지금 쓰는 장치의 단추 이름(안내 문구용). 패드에 없는 것은 첫 키보드 키, 그것도 없으면 "?".
static func first_key(action: String) -> String:
	if L.is_abroad():
		return "{%s}" % action
	if on_pad and pad_text(action) != "–":
		return pad_text(action)
	var c := codes(action)
	return code_name(c[0]) if not c.is_empty() else "?"


## 안내 문구의 {액션} 자리에 지금 키 이름을 넣는다(예: "{interact}" → "E").
static func fill_keys(text: String) -> String:
	if L.is_abroad():
		return text
	var out := text
	for a: String in DEFAULT_KEYS:
		if out.contains("{" + a + "}"):
			out = out.replace("{" + a + "}", first_key(a))
	return device_words(out)
