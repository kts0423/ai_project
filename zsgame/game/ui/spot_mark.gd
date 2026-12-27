## 누군가 모두에게 표시한 자리: 벽 너머로도 보이는 이름과 거리. 잠시 뒤 사라진다.
class_name SpotMark
extends Node3D

const GROUP := "spot_marks"
const GLYPH := "◆"
const STAY_SEC := 15.0

var person := ""
var color := Color.WHITE
var left := STAY_SEC
var _label := Label3D.new()


func _init(p_person: String, p_color: Color) -> void:
	person = p_person
	color = p_color
	name = "SpotMark"
	add_to_group(GROUP)
	_label.modulate = p_color
	_label.font_size = 48
	_label.outline_size = 9
	_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	_label.fixed_size = true
	_label.no_depth_test = true
	_label.render_priority = 2
	_label.outline_render_priority = 1
	_label.pixel_size = 0.0011
	_label.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_label.position.y = 0.3
	add_child(_label)


func _process(delta: float) -> void:
	left -= delta
	if left <= 0.0:
		queue_free()
		return
	var me := Players.me()
	_label.text = "%s %dm\n%s" % [person, roundi(global_position.distance_to(me.global_position)) if me != null else 0, GLYPH]
	_label.modulate.a = clampf(left, 0.0, 1.0)


## 지도에 보일 표시들.
static func map_markers(tree: SceneTree) -> Array:
	return tree.get_nodes_in_group(GROUP).map(func(m: SpotMark) -> Dictionary:
		return {"pos": Vector2(m.global_position.x, m.global_position.z), "color": m.color, "size": 6.0, "glyph": GLYPH, "label": m.person})
