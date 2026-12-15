extends Node2D
## 모든 탄환을 한 노드에서 그립니다. 잔상은 이펙트 아틀라스의 띠, 몸통은 구운 텍스처를 돌려서 찍습니다.
## 같은 텍스처끼리 이어서 그리므로 탄환 수가 늘어도 드로우콜은 거의 그대로입니다.

const A := preload("res://scripts/run/fx_atlas.gd")
const Projectile := preload("res://scripts/run/projectile.gd")

var run
var _groups := {}


func _process(_delta: float) -> void:
	queue_redraw()


func _draw() -> void:
	if run == null:
		return
	var half: Vector2 = get_viewport_rect().size * 0.5 + Vector2(80, 80)
	var cam: Vector2 = run.camera.position
	var minx := cam.x - half.x
	var maxx := cam.x + half.x
	var miny := cam.y - half.y
	var maxy := cam.y + half.y
	var atlas: Texture2D = A.texture()
	var art: Dictionary = GameData.proj_art
	for k in _groups:
		_groups[k].clear()
	var fallback: Array = []
	# 1) 잔상 (아틀라스 한 장)
	for p in run.projectiles:
		if p.dead:
			continue
		var pos: Vector2 = p.position
		if pos.x < minx or pos.x > maxx or pos.y < miny or pos.y > maxy:
			continue
		var tr: Array[Vector2] = p.trail
		var n := tr.size()
		if n >= 2:
			var w: float = p.radius * 1.1
			for i in n - 1:
				A.line(self, atlas, tr[i], tr[i + 1], w, Color(p.col, 0.4 * (1.0 - float(i) / float(n))))
		var tex = art.get(p.art_key())
		if tex != null:
			var hr: float = p.radius * (1.5 if p.kind == "boomerang" else 1.7)
			A.ellipse(self, atlas, pos, hr, hr, Color(p.col, 0.2 if p.kind == "boomerang" else 0.22))
		if tex == null:
			fallback.append(p)
		elif _groups.has(tex):
			_groups[tex].append(p)
		else:
			_groups[tex] = [p]
	# 2) 몸통: 텍스처별로 모아 회전한 사각형으로
	for tex in _groups:
		var list: Array = _groups[tex]
		if list.is_empty():
			continue
		var tw: float = tex.get_width() * 0.5
		for p in list:
			var k: float = tw * p.radius / Projectile.BAKE_R
			var ax := Vector2(cos(p.spin), sin(p.spin)) * k
			_quad(tex, p.position, ax, Vector2(-ax.y, ax.x))
	# 3) 텍스처가 없을 때(화면 없는 환경 등)
	for p in fallback:
		Projectile.draw_body(self, p.kind, p.position, p.radius, p.col, p.spin)


func _quad(tex: Texture2D, c: Vector2, ax: Vector2, ay: Vector2) -> void:
	draw_primitive(PackedVector2Array([c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay]),
		PackedColorArray([Color.WHITE, Color.WHITE, Color.WHITE, Color.WHITE]),
		PackedVector2Array([Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]), tex)
