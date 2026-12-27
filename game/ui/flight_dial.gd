## 헬기를 모는 동안 화면 가운데의 옅은 자세계: 가로줄 = 수평선(기운 만큼 눕고 오르내림), 점 = 흘러가는 쪽과 빠르기, 오른쪽 눈금 = 오르내리는 속도.
class_name FlightDial
extends Control

const R := 74.0
const LINE := Color(0.92, 0.95, 0.96, 0.62)
const SOFT := Color(0.92, 0.95, 0.96, 0.26)
const WARN := Color(1.0, 0.42, 0.26, 0.9)
const SHADE := Color(0.0, 0.0, 0.0, 0.35)
const PITCH_PX := 118.0  # 1라디안 기울면 수평선이 움직이는 거리
const DRIFT_MS := 12.0  # 이 빠르기면 점이 테두리에 닿는다

var _heli: Heli
var _roll := 0.0
var _pitch := 0.0
var _drift := Vector2.ZERO  # 화면 기준(오른쪽, 아래)
var _climb := 0.0


func _init() -> void:
	name = "FlightDial"
	visible = false
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func refresh(p: Player) -> void:
	_heli = p.seat.driving as Heli if p != null and p.seat.is_piloting() and not p.stats.dead else null
	visible = _heli != null
	if not visible:
		return
	var b := _heli.global_transform.basis
	var ahead := Vector3(b.z.x, 0, b.z.z).normalized()
	var right := ahead.cross(Vector3.UP)
	_pitch = asin(clampf(b.z.y, -1.0, 1.0))
	_roll = asin(clampf(-b.x.y, -1.0, 1.0))
	var v := _heli.pace()
	_drift = (Vector2(v.dot(right), -v.dot(ahead)) / DRIFT_MS).limit_length(1.0)
	_climb = v.y
	queue_redraw()


func _draw() -> void:
	if _heli == null:
		return
	var c := size * 0.5
	draw_arc(c, R, 0.0, TAU, 48, SOFT, 1.5, true)
	# 기체(움직이지 않는 가운데 표시)
	for e: float in [-1.0, 1.0]:
		_stroke(c + Vector2(e * 26, 0), c + Vector2(e * 11, 0), LINE)
	# 수평선
	var off := clampf(_pitch * PITCH_PX, -R * 0.75, R * 0.75)
	var half := sqrt(maxf(R * R - off * off, 1.0)) - 5.0
	var turn := Transform2D(_roll, c)
	_stroke(turn * Vector2(-half, off), turn * Vector2(-34, off), LINE)
	_stroke(turn * Vector2(34, off), turn * Vector2(half, off), LINE)
	# 흘러가는 쪽
	var dot := c + _drift * R * 0.92
	draw_circle(dot, 5.0, SHADE)
	draw_circle(dot, 3.6, Color(0.55, 0.9, 1.0, 0.95) if _drift.length() < 0.95 else LINE)
	# 오르내림: 빨리 내려가면 붉게
	var x := c.x + R + 16.0
	_stroke(Vector2(x, c.y - 44), Vector2(x, c.y + 44), SOFT)
	var y := c.y - clampf(_climb / 8.0, -1.0, 1.0) * 44.0
	var bad := _climb < -4.0 and _heli.air().height < 14.0
	_stroke(Vector2(x - 5, y), Vector2(x + 5, y), WARN if bad else LINE, 3.0)


func _stroke(a: Vector2, b: Vector2, color: Color, wide := 2.0) -> void:
	draw_line(a, b, Color(SHADE, color.a * 0.5), wide + 2.0, true)
	draw_line(a, b, color, wide, true)
