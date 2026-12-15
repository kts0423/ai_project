extends RefCounted
## 떨어진 아이템 하나의 데이터: 경험치 사탕, 코인, 하트, 자석, 보물상자.
## 성능을 위해 노드가 아니라 데이터로 두고, PickupLayer 가 화면 안의 것만 한 번에 그립니다.

var kind := "xp"
var value := 1
var position := Vector2.ZERO
var attracted := false
var pull_speed := 0.0
var dead := false
var visible := true
var phase := randf() * 6.0


func queue_redraw() -> void:
	pass  # 호환용: 그리기는 PickupLayer 가 매 프레임 합니다.


func xp_color() -> Color:
	if value >= 10:
		return Color("ff7eb6")
	if value >= 3:
		return Color("7ee081")
	return Color("6ec6ff")
