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
	"toggle_build": [["button", JOY_BUTTON_DPAD_DOWN]],
	"build_category": [["button", JOY_BUTTON_DPAD_LEFT]],
	"rotate_piece": [["button", JOY_BUTTON_DPAD_RIGHT]],
	"build_prev": [["button", JOY_BUTTON_LEFT_SHOULDER]],
	"build_next": [["button", JOY_BUTTON_RIGHT_SHOULDER]],
}

## Godot 기본 메뉴 액션에 없는 게임패드 버튼(기본 키보드·십자키 배치는 그대로 두고 더한다).
const UI_PAD := {
	"ui_accept": [JOY_BUTTON_A],
	"ui_cancel": [JOY_BUTTON_B],
}

## 설정 화면에서 바꿀 수 있는 키보드 키(순서대로 표시). 바꾸면 그 액션의 기본 키(여러 개면 모두)를 대신한다.
const REBINDABLE := [
	["move_forward", "앞으로"], ["move_back", "뒤로"], ["move_left", "왼쪽"], ["move_right", "오른쪽"],
	["jump", "점프"], ["sprint", "달리기"], ["crouch", "웅크리기"], ["interact", "줍기·채집·뒤지기·열기"], ["reload", "재장전·화살 바꾸기"],
	["drop_item", "버리기"],
	["toggle_inventory", "인벤토리"], ["toggle_crafting", "제작·연구"], ["toggle_build", "건축 설계도 들기"],
	["toggle_hammer", "건축 망치 들기"],
	["toggle_map", "지도"], ["toggle_light", "손전등 켜기·끄기"],
	["build_category", "설계도: 건축·살림·기계 목록"], ["rotate_piece", "건축: 회전"], ["upgrade_piece", "망치: 강화"],
	["repair_piece", "망치: 수리"], ["demolish_piece", "망치: 철거"], ["quick_save", "빠른 저장"], ["quick_load", "빠른 불러오기"],
]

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


## 지금 이 액션의 키보드 키 이름(여러 개면 " / "로). 없으면 "".
static func key_text(action: String) -> String:
	var names: PackedStringArray = []
	if InputMap.has_action(action):
		for ev in InputMap.action_get_events(action):
			if ev is InputEventKey:
				names.append(OS.get_keycode_string((ev as InputEventKey).physical_keycode))
	return " / ".join(names)


## 같은 키를 쓰는 다른 바꿀 수 있는 액션(겹침 경고용). 기본 배치에서 원래 겹치는 R(재장전·회전)은 제외.
static func conflicts(action: String, key: int) -> PackedStringArray:
	var out: PackedStringArray = []
	for r: Array in REBINDABLE:
		var other: String = r[0]
		if other == action or _shared_by_design(action, other):
			continue
		for ev in InputMap.action_get_events(other):
			if ev is InputEventKey and (ev as InputEventKey).physical_keycode == key:
				out.append(L.t(str(r[1])))
	return out


## 건축 모드 안·밖에서 따로 쓰여 같은 키여도 되는 짝(재장전은 건축 모드에서 꺼짐).
static func _shared_by_design(a: String, b: String) -> bool:
	var build_only := ["rotate_piece", "upgrade_piece", "repair_piece", "demolish_piece"]
	var play_only := ["reload"]
	return (build_only.has(a) and play_only.has(b)) or (build_only.has(b) and play_only.has(a))


## 첫 번째 키보드 키 이름(안내 문구용). 없으면 "?".
static func first_key(action: String) -> String:
	if InputMap.has_action(action):
		for ev in InputMap.action_get_events(action):
			if ev is InputEventKey:
				return OS.get_keycode_string((ev as InputEventKey).physical_keycode)
	return "?"


## 안내 문구의 {액션} 자리에 지금 키 이름을 넣는다(예: "{interact}" → "E").
static func fill_keys(text: String) -> String:
	if not text.contains("{"):
		return text
	var out := text
	for a: String in DEFAULT_KEYS:
		if out.contains("{" + a + "}"):
			out = out.replace("{" + a + "}", first_key(a))
	return out
