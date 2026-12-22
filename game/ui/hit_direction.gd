## 총에 맞은 쪽을 알려 주는 붉은 호(화면 가운데 둘레). 몸을 돌리면 호도 따라 돈다.
class_name HitDirection
extends Control

const SHOW_SEC := 1.6
const RADIUS := 0.17  # 화면 높이 대비
const HALF_DEG := 20.0

var marks: Array = []  # [쏜 자리, 남은 시간]


func _ready() -> void:
	name = "HitDirection"
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	EventBus.player_shot_from.connect(show_from)
	set_process(false)


func show_from(pos: Vector3) -> void:
	for m: Array in marks:
		if (m[0] as Vector3).distance_to(pos) < 2.5:  # 같은 사람이 이어서 쏘면 하나로
			m[0] = pos
			m[1] = SHOW_SEC
			return
	marks.append([pos, SHOW_SEC])
	set_process(true)


func _process(delta: float) -> void:
	for m: Array in marks:
		m[1] -= delta
	marks = marks.filter(func(m: Array) -> bool: return m[1] > 0.0)
	set_process(not marks.is_empty())
	queue_redraw()


## 화면에서의 각도(0 = 위쪽 = 정면, 시계 방향).
static func angle_to(view: Transform3D, pos: Vector3) -> float:
	var local := view.affine_inverse() * pos
	return atan2(local.x, -local.z)


func _draw() -> void:
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	var flat := Transform3D(Basis(Vector3.UP, cam.global_rotation.y), cam.global_position)
	var r := size.y * RADIUS
	for m: Array in marks:
		var a := angle_to(flat, m[0]) - PI * 0.5
		var half := deg_to_rad(HALF_DEG)
		draw_arc(size * 0.5, r, a - half, a + half, 20, Color(0.9, 0.12, 0.08, clampf(m[1] / SHOW_SEC * 1.4, 0.0, 0.85)), size.y * 0.012, true)
