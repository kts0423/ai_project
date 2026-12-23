## 화면 모양(UiTheme)을 assets/ui_theme.tres로 굽는다. 실행: godot --headless --path . res://tools/gen_ui_theme.tscn
extends Node


func _ready() -> void:
	print("ui_theme ", error_string(ResourceSaver.save(UiTheme.build(), "res://assets/ui_theme.tres")))
	get_tree().quit()
