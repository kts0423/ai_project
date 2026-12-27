## 조준경을 들여다볼 때 화면을 덮는 그림과 숨 참기 안내.
class_name ScopeView
extends ColorRect

const SHADER := preload("res://game/ui/scope.gdshader")

var _hint: Label
var _mat := ShaderMaterial.new()


func _init() -> void:
	name = "Scope"
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	set_anchors_preset(Control.PRESET_FULL_RECT)
	_mat.shader = SHADER
	material = _mat
	visible = false


func _ready() -> void:
	_hint = Label.new()
	_hint.name = "Hint"
	_hint.set_anchors_preset(Control.PRESET_CENTER)
	_hint.position = Vector2(22, 150)
	_hint.size = Vector2(220, 24)
	_hint.add_theme_font_size_override("font_size", 15)
	_hint.add_theme_color_override("font_outline_color", Color.BLACK)
	_hint.add_theme_constant_override("outline_size", 4)
	add_child(_hint)
	resized.connect(_fit)
	_fit()


func _fit() -> void:
	_mat.set_shader_parameter("view_size", size)


func show_for(p: Player) -> void:
	visible = p != null and p.sight.is_scoped()
	if visible:
		_hint.text = L.t("숨을 참는 중") if p.aiming.steady else L.t("%s 숨 참기") % InputSetup.first_key("sprint")


func get_hint() -> String:
	return _hint.text
