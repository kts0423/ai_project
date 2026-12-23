## 시작 메뉴와 불러오는 화면의 배경: 게임 속 기지 그림이 아주 천천히 움직이고, 글이 놓이는 왼쪽과 아래는 어둡다.
class_name MenuBackdrop
extends Control

const PICTURE := "res://assets/ui/menu_base.jpg"
const DRIFT_SEC := 46.0
const ZOOM := 0.07

var _pic := TextureRect.new()
var _time := 0.0


func _init() -> void:
	name = "Backdrop"
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	clip_contents = true
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var base := ColorRect.new()
	base.color = Color(0.05, 0.055, 0.06)
	base.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	base.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(base)
	_pic.texture = load(PICTURE)
	_pic.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_pic.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
	_pic.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	_pic.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_pic)
	_shade(Vector2(0, 0), Vector2(0.75, 0), 0.9)
	_shade(Vector2(0, 1), Vector2(0, 0.7), 0.7)


func _shade(from: Vector2, to: Vector2, strength: float) -> void:
	var g := Gradient.new()
	g.colors = PackedColorArray([Color(0.02, 0.025, 0.03, strength), Color(0.02, 0.025, 0.03, 0.0)])
	var tex := GradientTexture2D.new()
	tex.gradient = g
	tex.fill_from = from
	tex.fill_to = to
	var r := TextureRect.new()
	r.texture = tex
	r.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	r.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	r.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(r)


func _process(delta: float) -> void:
	_time += delta
	var k := 0.5 - 0.5 * cos(_time / DRIFT_SEC * TAU)
	_pic.pivot_offset = size * Vector2(0.7, 0.45)
	_pic.scale = Vector2.ONE * (1.0 + ZOOM * k)
