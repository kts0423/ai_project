## 입력 액션을 코드에서 정의한다. 물리 키 기준이라 키보드 배열·한글 입력기 상태와 무관하다.
## 나중에 키 설정 메뉴가 생기면 이 표를 기본값으로 쓰고 사용자 설정을 덮어쓴다.
extends Node

const DEFAULT_KEYS := {
	"move_forward": [KEY_W],
	"move_back": [KEY_S],
	"move_left": [KEY_A],
	"move_right": [KEY_D],
	"jump": [KEY_SPACE],
	"sprint": [KEY_SHIFT],
	"interact": [KEY_E],
	"toggle_inventory": [KEY_TAB, KEY_I],
	"quick_save": [KEY_F5],
	"quick_load": [KEY_F9],
	"release_mouse": [KEY_ESCAPE],
	"toggle_debug": [KEY_F3],
	"toggle_crafting": [KEY_C],
	"respawn": [KEY_R],
	"reload": [KEY_R],
	"toggle_build": [KEY_B],
	"rotate_piece": [KEY_R],
	"upgrade_piece": [KEY_U],
	"repair_piece": [KEY_G],
	"demolish_piece": [KEY_X],
	"build_slot_1": [KEY_1],
	"build_slot_2": [KEY_2],
	"build_slot_3": [KEY_3],
	"build_slot_4": [KEY_4],
	"build_slot_5": [KEY_5],
	"build_slot_6": [KEY_6],
	"build_slot_7": [KEY_7],
	"build_slot_8": [KEY_8],
	"build_slot_9": [KEY_9],
	"build_slot_10": [KEY_0],
	"build_category": [KEY_T],
	"debug_raid": [KEY_F7],
}

const DEFAULT_MOUSE := {
	"attack": [MOUSE_BUTTON_LEFT],
	"build_next": [MOUSE_BUTTON_WHEEL_DOWN],
	"build_prev": [MOUSE_BUTTON_WHEEL_UP],
}


func _init() -> void:
	apply_defaults()


static func apply_defaults() -> void:
	for action: String in DEFAULT_KEYS:
		if not InputMap.has_action(action):
			InputMap.add_action(action)
		InputMap.action_erase_events(action)
		for key: int in DEFAULT_KEYS[action]:
			var ev := InputEventKey.new()
			ev.physical_keycode = key
			InputMap.action_add_event(action, ev)
	for action: String in DEFAULT_MOUSE:
		if not InputMap.has_action(action):
			InputMap.add_action(action)
		InputMap.action_erase_events(action)
		for button: int in DEFAULT_MOUSE[action]:
			var mev := InputEventMouseButton.new()
			mev.button_index = button
			InputMap.action_add_event(action, mev)
