extends Node
## 앱 아이콘·시작 화면 이미지를 코드 그림(말랑이)으로 만들어 art/ 에 저장합니다.
## 실행: xvfb-run -a godot --path . --rendering-driver opengl3 res://tests/make_icons.tscn
## (그림을 바꾸면 다시 실행해서 png 를 갱신하세요.)

const Shapes := preload("res://scripts/util/shapes.gd")


class Pic extends Node2D:
	var mode := "icon"   # icon / fg / bg / splash
	var sz := 192.0

	func _draw() -> void:
		var c := Vector2(sz, sz) / 2.0
		match mode:
			"icon":
				_bg(sz)
				Shapes.draw_mallang(self, c + Vector2(0, sz * 0.06), sz * 0.3, 0.0, Vector2.DOWN * 0.2, false, 0.0, false)
			"bg":
				_bg(sz)
			"fg":
				# 적응형 아이콘 앞면: 가운데 66% 안전 영역 안에 말랑이
				Shapes.draw_mallang(self, c + Vector2(0, sz * 0.05), sz * 0.2, 0.0, Vector2.DOWN * 0.2, false, 0.0, false)
			"splash":
				Shapes.draw_mallang(self, c + Vector2(0, -sz * 0.05), sz * 0.2, 0.0, Vector2.DOWN * 0.2, false, 0.0, false)
				var f: Font = GameData.font
				if f:
					var t := "말랑 대모험"
					var fs := int(sz * 0.1)
					var w := f.get_string_size(t, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x
					draw_string_outline(f, Vector2(c.x - w / 2.0, sz * 0.86), t, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, int(sz * 0.03), Color.WHITE)
					draw_string(f, Vector2(c.x - w / 2.0, sz * 0.86), t, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, Color("e0607e"))

	func _bg(s: float) -> void:
		var n := 24
		for i in n:
			var k := float(i) / n
			draw_rect(Rect2(0, s * k, s, s / n + 1.0), Color("bfe8ff").lerp(Color("ffe3ec"), k))
		for i in 6:
			draw_circle(Vector2(s * (0.15 + 0.14 * i), s * (0.2 + 0.1 * (i % 2))), s * 0.025, Color(1, 1, 1, 0.7))


var jobs := [["icon", 192, "icon_192.png"], ["fg", 432, "icon_fg_432.png"], ["bg", 432, "icon_bg_432.png"],
	["icon", 512, "icon_512.png"], ["splash", 512, "splash.png"]]
var vps: Array = []


func _ready() -> void:
	for j in jobs:
		var vp := SubViewport.new()
		vp.size = Vector2i(j[1], j[1])
		vp.transparent_bg = j[0] == "fg" or j[0] == "splash"
		vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		var p := Pic.new()
		p.mode = j[0]
		p.sz = j[1]
		vp.add_child(p)
		add_child(vp)
		vps.append([vp, j[2]])
	await RenderingServer.frame_post_draw
	await RenderingServer.frame_post_draw
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path("res://art"))
	for v in vps:
		var img: Image = v[0].get_texture().get_image()
		img.save_png(ProjectSettings.globalize_path("res://art/" + v[1]))
		print("saved ", v[1], " ", img.get_size())
	print("RESULT OK")
	get_tree().quit()
