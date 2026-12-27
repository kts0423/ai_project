## 자식 창을 가운데에 놓는 칸. 글자를 크게 해서 화면에 다 들어가지 않는 창은 들어갈 만큼만 줄인다.
class_name FitBox
extends Container

const MARGIN := 8.0


func _notification(what: int) -> void:
	if what != NOTIFICATION_SORT_CHILDREN:
		return
	for c in get_children():
		if not c is Control or not (c as Control).visible or (c as Control).top_level:
			continue
		var want := (c as Control).get_combined_minimum_size()
		var room := (size - Vector2.ONE * MARGIN * 2.0).max(Vector2.ONE)
		var s := minf(1.0, minf(room.x / maxf(1.0, want.x), room.y / maxf(1.0, want.y)))
		fit_child_in_rect(c, Rect2((size - want * s) * 0.5, want))
		(c as Control).scale = Vector2.ONE * s  # 위의 함수가 배율을 1로 되돌리므로 그 뒤에
