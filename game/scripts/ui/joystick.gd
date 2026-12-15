extends CanvasLayer
## 화면 아무 곳이나 누르고 끌면 생기는 가상 조이스틱.
## 데스크톱에서는 마우스 클릭-드래그가 터치로 변환되어 똑같이 동작합니다.

const RADIUS := 110.0
const TOP_DEADZONE := 170.0  # 상단 UI(일시정지 버튼 등) 영역은 조이스틱을 만들지 않음

var vector := Vector2.ZERO
var touch_index := -1
var origin := Vector2.ZERO
var knob := Vector2.ZERO
var pad: Node2D
var blockers: Array[Control] = []  # 이 영역의 터치는 조이스틱이 가져가지 않음 (대시 버튼 등)


class Pad extends Node2D:
	var js

	func _draw() -> void:
		if js.touch_index == -1:
			return
		draw_circle(js.origin, 110.0, Color(1, 1, 1, 0.22), true, -1.0, true)
		draw_arc(js.origin, 110.0, 0.0, TAU, 48, Color(0.42, 0.31, 0.25, 0.5), 4.0, true)
		draw_circle(js.knob, 46.0, Color(1, 0.98, 0.95, 0.85), true, -1.0, true)
		draw_arc(js.knob, 46.0, 0.0, TAU, 32, Color(0.42, 0.31, 0.25, 0.8), 4.0, true)


func _ready() -> void:
	layer = 4
	process_mode = Node.PROCESS_MODE_ALWAYS
	pad = Pad.new()
	pad.js = self
	add_child(pad)


func reset() -> void:
	touch_index = -1
	vector = Vector2.ZERO
	pad.queue_redraw()


func _input(event: InputEvent) -> void:
	if event is InputEventScreenTouch:
		if event.pressed and touch_index == -1:
			if get_tree().paused or event.position.y < TOP_DEADZONE + GameData.safe_margins(get_viewport())["top"]:
				return
			for b in blockers:
				if is_instance_valid(b) and b.is_visible_in_tree() and b.get_global_rect().has_point(event.position):
					return
			touch_index = event.index
			origin = event.position
			knob = origin
			vector = Vector2.ZERO
		elif not event.pressed and event.index == touch_index:
			reset()
	elif event is InputEventScreenDrag and event.index == touch_index:
		var d: Vector2 = event.position - origin
		if d.length() > RADIUS:
			# 손가락이 멀리 가면 조이스틱 중심도 따라옵니다.
			origin = event.position - d.normalized() * RADIUS
			d = event.position - origin
		knob = origin + d
		vector = d / RADIUS
	pad.queue_redraw()
