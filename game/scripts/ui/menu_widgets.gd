extends RefCounted
## 메인 메뉴에서 쓰는 그림 위젯들 (마스코트, 별 줄, 강화 칸, 도감 카드). menu.gd에서 분리.


class Mascot extends Control:
	const S := preload("res://scripts/util/shapes.gd")
	const A := preload("res://scripts/run/fx_atlas.gd")
	var t := 0.0
	var hop := 0.0
	var skin: Dictionary = {}
	var locked := false

	func _process(delta: float) -> void:
		t += delta
		hop = maxf(0.0, hop - delta * 2.5)
		queue_redraw()

	func _draw() -> void:
		var c := size / 2.0 + Vector2(0, 20)
		var tex := A.texture()
		A.glow_at(self, tex, c + Vector2(0, 10), 190.0, Color(1, 1, 0.9, 0.55))
		for i in 6:
			var a := t * 0.6 + TAU * i / 6.0
			var p := c + Vector2(cos(a) * 140.0, sin(a) * 46.0 + 40.0)
			var tw := 0.5 + 0.5 * sin(t * 3.0 + i)
			A.quad(self, tex, A.STAR, p, Vector2(10 * tw + 4, 0), Vector2(0, 10 * tw + 4), Color(1, 1, 0.8, 0.9))
		var jump := -sin(hop * PI) * 50.0
		var look := Vector2(sin(t * 0.8), 0.2) * 0.8
		if locked:
			draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)
		S.draw_mallang(self, c + Vector2(0, jump), 72.0, t, look, hop > 0.0, 0.0, false, skin)
		if locked:
			# 잠긴 캐릭터: 반투명 회색 막 + 자물쇠
			A.glow_at(self, tex, c, 120.0, Color(0.35, 0.3, 0.3, 0.6))
			draw_rect(Rect2(c + Vector2(-22, -6), Vector2(44, 36)), Color("6b4f3f"))
			draw_arc(c + Vector2(0, -8), 16.0, PI, TAU, 16, Color("6b4f3f"), 7.0, true)
			draw_circle(c + Vector2(0, 10), 5.0, Color("ffd34d"), true, -1.0, true)


class StarsRow extends Control:
	const UD := preload("res://scripts/ui/ui_draw.gd")
	var stars := 0
	var r := 22.0

	func _draw() -> void:
		var gap := r * 2.4
		var x0 := size.x / 2.0 - gap
		for i in 3:
			var big := 1.15 if i == 1 else 1.0
			UD.draw_star(self, Vector2(x0 + gap * i, size.y / 2.0 - (4.0 if i == 1 else 0.0)), r * big, i < stars)


class LevelPips extends Control:
	var level := 0
	var max_level := 5

	func _draw() -> void:
		var w := minf(30.0, (size.x - 8.0) / float(max_level) - 4.0)
		for i in max_level:
			var r := Rect2(Vector2(i * (w + 4.0), 2), Vector2(w, size.y - 4.0))
			var sb := StyleBoxFlat.new()
			sb.set_corner_radius_all(5)
			sb.bg_color = Color("ffb84d") if i < level else Color("ece3d6")
			draw_style_box(sb, r)


class MobCard extends Control:
	const EA := preload("res://scripts/run/enemy_art.gd")
	const EN := preload("res://scripts/run/enemy.gd")
	var kind := "jelly"
	var seen := false

	func _ready() -> void:
		var art := EA.new()
		var r: float = EN.TYPES[kind]["r"]
		art.kind = kind
		art.radius = r
		art.color = EN.TYPES[kind]["color"]
		art.is_boss = EN.BOSSES.has(kind)
		art.baking = true
		art.set_process(false)
		art.position = Vector2(size.x / 2.0 if size.x > 0 else 70.0, 62)
		var sc := minf(1.0, 38.0 / r)
		art.scale = Vector2(sc, sc)
		if not seen:
			art.modulate = Color(0, 0, 0, 0.35)
		add_child(art)

	func _draw() -> void:
		var sb := StyleBoxFlat.new()
		sb.bg_color = Color("fffaf2") if seen else Color("e8e2da")
		sb.set_corner_radius_all(16)
		sb.border_color = Color("6b4f3f")
		sb.set_border_width_all(3)
		draw_style_box(sb, Rect2(Vector2.ZERO, size))
		var f: Font = GameData.font
		if f:
			var nm: String = EN.TYPES[kind]["name"] if seen else "???"
			var w := f.get_string_size(nm, HORIZONTAL_ALIGNMENT_LEFT, -1, 18).x
			draw_string(f, Vector2((size.x - w) / 2.0, size.y - 30), nm, HORIZONTAL_ALIGNMENT_LEFT, -1, 18, Color("6b4f3f"))
			if seen:
				var n := "처치 %d" % int(GameData.kills_by_kind.get(kind, 0))
				var w2 := f.get_string_size(n, HORIZONTAL_ALIGNMENT_LEFT, -1, 15).x
				draw_string(f, Vector2((size.x - w2) / 2.0, size.y - 10), n, HORIZONTAL_ALIGNMENT_LEFT, -1, 15, Color("9a8070"))


class EvoCard extends Control:
	const SI := preload("res://scripts/ui/skill_icons.gd")
	const U := preload("res://scripts/run/upgrades.gd")
	var id := "star"
	var seen := false

	func _draw() -> void:
		var w: Dictionary = U.WEAPONS[id]
		var c := Vector2(size.x / 2.0, 44)
		if seen:
			draw_circle(c, 40.0, Color(Color.from_hsv(fmod(id.hash() * 0.001, 1.0), 0.35, 1.0), 0.8), true, -1.0, true)
		SI.draw(self, id, c, 34.0, w["color"] if seen else Color("cfc6bb"))
		var f: Font = GameData.font
		if f:
			var nm: String = w["evo"] if seen else "???"
			var tw := f.get_string_size(nm, HORIZONTAL_ALIGNMENT_LEFT, -1, 17).x
			draw_string(f, Vector2((size.x - tw) / 2.0, size.y - 8), nm, HORIZONTAL_ALIGNMENT_LEFT, -1, 17, Color("6b4f3f"))


## 스테이지 카드 오른쪽의 작은 보스 얼굴 (아직 못 잡은 보스는 그림자)
class BossBadge extends Control:
	const EA := preload("res://scripts/run/enemy_art.gd")
	const EN := preload("res://scripts/run/enemy.gd")
	var art: Node2D

	func set_kind(kind: String, seen: bool) -> void:
		if art:
			art.queue_free()
		art = EA.new()
		var r: float = EN.TYPES[kind]["r"]
		art.kind = kind
		art.radius = r
		art.color = EN.TYPES[kind]["color"]
		art.is_boss = true
		art.baking = true
		art.set_process(false)
		art.position = size / 2.0 + Vector2(0, 2)
		var sc := 24.0 / r
		art.scale = Vector2(sc, sc)
		art.modulate = Color.WHITE if seen else Color(0, 0, 0, 0.4)
		add_child(art)
		tooltip_text = EN.TYPES[kind]["name"] if seen else "???"

	func _notification(what: int) -> void:
		if what == NOTIFICATION_RESIZED and art:
			art.position = size / 2.0 + Vector2(0, 2)

	func _draw() -> void:
		draw_circle(size / 2.0, minf(size.x, size.y) / 2.0, Color(1, 1, 1, 0.55), true, -1.0, true)
