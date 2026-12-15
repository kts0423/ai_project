extends Node2D
## 모든 잡몹을 한 노드에서 그립니다.
## 같은 그림(텍스처)끼리 모아서 연속으로 찍어야 GPU가 한 번에 묶어 그릴 수 있습니다(배칭).

const A := preload("res://scripts/run/fx_atlas.gd")
const HP_COL := Color("ff6b81")
const SHIELD_COL := Color("aebfd6")
const SHIELD_EDGE := Color("6b4f3f")

var run
var _groups := {}  # 텍스처 -> Array[enemy]


func _process(_delta: float) -> void:
	queue_redraw()


func _draw() -> void:
	if run == null:
		return
	var half: Vector2 = get_viewport_rect().size * 0.5 + Vector2(90, 90)
	var cam: Vector2 = run.camera.position
	var minx := cam.x - half.x
	var maxx := cam.x + half.x
	var miny := cam.y - half.y
	var maxy := cam.y + half.y
	for k in _groups:
		_groups[k].clear()
	var damaged: Array = []
	var knights: Array = []
	var affixed: Array = []
	var fallback: Array = []
	for e in run.enemies:
		if e.dead or e.is_boss:
			continue
		var p: Vector2 = e.position
		if p.x < minx or p.x > maxx or p.y < miny or p.y > maxy:
			continue
		var tex = e.texture()
		if tex == null:
			fallback.append(e)
		elif _groups.has(tex):
			_groups[tex].append(e)
		else:
			_groups[tex] = [e]
		if e.kind == "knight":
			knights.append(e)
		elif e.affix != "":
			affixed.append(e)
		if e.hp < e.max_hp or e.freeze_t > 0.0 or e.slow_t > 0.0 or (e.kind == "dasher" and e.telegraph > 0.0):
			damaged.append(e)
	# 1) 몸통: 텍스처별로 모아서
	for tex in _groups:
		var list: Array = _groups[tex]
		if list.is_empty():
			continue
		var ts: Vector2 = tex.get_size()
		for e in list:
			var sz: Vector2 = ts * e.visual_scale()
			var off := Vector2.ZERO
			if e.telegraph > 0.0:
				off = Vector2(randf_range(-2, 2), randf_range(-2, 2))
			var a: float = e.visual_alpha()
			var col := Color(1, 1, 1, a)
			if e.freeze_t > 0.0:
				col = Color(0.85, 0.95, 1.0, a)
			draw_texture_rect(tex, Rect2(e.position + off - sz / 2.0, sz), false, col)
	# 2) 텍스처가 아직 없을 때(굽기 전 / 화면 없는 환경): 단순한 원
	for e in fallback:
		draw_circle(e.position, e.radius, e.color)
	# 3) 체력바·빙결 표시는 마지막에 한꺼번에 (이펙트 아틀라스 한 장으로 묶임)
	var at: Texture2D = A.texture()
	# 방패 도토리의 방패: 항상 플레이어 쪽을 향함
	var pp: Vector2 = run.player.position
	for e in knights:
		var d: Vector2 = (pp - e.position).normalized()
		var c: Vector2 = e.position + d * e.radius * 0.95
		var ax: Vector2 = d.orthogonal() * e.radius * 0.75
		var ay: Vector2 = d * e.radius * 0.3
		A.quad(self, at, A.DOT, c, ax * 1.12, ay * 1.35, SHIELD_EDGE)
		A.quad(self, at, A.DOT, c, ax, ay, SHIELD_COL)
		A.quad(self, at, A.DOT, c - ax * 0.25 - ay * 0.2, ax * 0.25, ay * 0.35, Color(1, 1, 1, 0.6))
	for e in affixed:
		var k := 0.5 + 0.5 * sin(e.anim_t * 6.0)
		A.ring(self, at, e.position, e.radius * (1.12 + 0.05 * k), 4.0, Color(e.AFFIXES[e.affix]["col"], 0.55 + 0.35 * k))
	for e in damaged:
		var p: Vector2 = e.position
		var r: float = e.radius
		if e.freeze_t > 0.0:
			A.ellipse(self, at, p, r * 1.15, r * 1.15, Color(0.75, 0.93, 1.0, 0.45))
		elif e.slow_t > 0.0:
			A.ring(self, at, p, r * 1.05, 3.0, Color(0.6, 0.88, 1.0, 0.7))
		if e.kind == "dasher" and e.telegraph > 0.0:
			A.ring(self, at, p, r * 1.4, 3.0, Color(1, 0.4, 0.4, 0.8))
		if e.hp < e.max_hp:
			var w := r * 1.6
			var top := p + Vector2(-w / 2.0, -r - 12.0)
			A.quad(self, at, A.SQUARE, top + Vector2(w / 2.0, 2), Vector2(w / 2.0, 0), Vector2(0, 2), Color(0, 0, 0, 0.25))
			var fw := w * clampf(e.hp / e.max_hp, 0.0, 1.0)
			A.quad(self, at, A.SQUARE, top + Vector2(fw / 2.0, 2), Vector2(fw / 2.0, 0), Vector2(0, 2), HP_COL)
