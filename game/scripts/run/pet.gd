extends Node2D
## 펫: 말랑이를 졸졸 따라다니며 작은 도움을 줍니다. 상점(메뉴 → 펫)에서 코인으로 열고 하나를 데려갑니다.
## 모두 오리지널 디자인입니다.

const Shapes := preload("res://scripts/util/shapes.gd")

const PETS := {
	"starling": {"name": "꼬마 별", "cost": 400, "desc": "1.6초마다 가까운 적에게 별빛을 쏴요", "color": Color("ffe27a")},
	"puff": {"name": "솜사탕 구름", "cost": 600, "desc": "체력이 초당 0.8씩 회복돼요", "color": Color("ffc6e0")},
	"chick": {"name": "황금 병아리", "cost": 800, "desc": "코인 +15%, 줍기 범위 +15%", "color": Color("ffd34d")},
}
const ORDER := ["starling", "puff", "chick"]

var run
var id := "starling"
var t := 0.0
var fire_t := 1.0


## 판 시작 때 한 번: 패시브 효과 적용
func apply_passive(player) -> void:
	match id:
		"puff":
			player.regen += 0.8
		"chick":
			player.coin_mult += 0.15
			player.magnet *= 1.15


func _process(delta: float) -> void:
	t += delta
	if run == null or run.player == null:
		return
	var p = run.player
	# 말랑이 뒤쪽 위에서 둥실둥실 따라옴
	var goal: Vector2 = p.position + Vector2(-p.facing.x * 46.0, -58.0 + sin(t * 3.0) * 6.0)
	position = position.lerp(goal, minf(1.0, delta * 6.0))
	if id == "starling" and not run.finished and not p.dead:
		fire_t -= delta
		if fire_t <= 0.0:
			fire_t = 1.6
			_shoot()
	queue_redraw()


func _shoot() -> void:
	var best = null
	var bd := 360.0 * 360.0
	for e in run.enemies_in_radius(position, 360.0):
		var d: float = e.position.distance_squared_to(position)
		if d < bd:
			bd = d
			best = e
	if best == null:
		return
	run.dmg_src = "pet"
	var pr = run.spawn_projectile(position, (best.position - position).normalized() * 620.0, 14.0, 0)
	pr.col = Color("ffe27a")
	pr.radius = 9.0


func _draw() -> void:
	draw_pet(self, id, Vector2.ZERO, 16.0, t)


static func draw_pet(ci: CanvasItem, pid: String, c: Vector2, r: float, tt: float) -> void:
	var col: Color = PETS[pid]["color"]
	match pid:
		"starling":
			var pts := Shapes.star_pts(c, r * 1.25, r * 0.62, -PI / 2.0 + sin(tt * 2.0) * 0.15)
			ci.draw_colored_polygon(pts, col)
			pts.append(pts[0])
			ci.draw_polyline(pts, Shapes.OUTLINE, maxf(2.0, r * 0.13), true)
			Shapes.face(ci, c + Vector2(0, r * 0.1), r / 26.0, Vector2.ZERO, "happy")
		"puff":
			for o in [Vector2(-0.55, 0.1), Vector2(0.55, 0.1), Vector2(0, -0.3)]:
				Shapes.circle(ci, c + o * r, r * 0.62, col, Shapes.OUTLINE, maxf(2.0, r * 0.12))
			for o in [Vector2(-0.55, 0.1), Vector2(0.55, 0.1), Vector2(0, -0.3)]:
				Shapes.circle(ci, c + o * r, r * 0.52, col)
			Shapes.face(ci, c + Vector2(0, r * 0.05), r / 26.0, Vector2.ZERO, "happy")
		"chick":
			Shapes.circle(ci, c, r, col, Shapes.OUTLINE, maxf(2.0, r * 0.12))
			ci.draw_colored_polygon(PackedVector2Array([c + Vector2(-r * 0.15, r * 0.12), c + Vector2(r * 0.15, r * 0.12), c + Vector2(0, r * 0.35)]), Color("ff9f43"))
			for s in [-1.0, 1.0]:
				Shapes.circle(ci, c + Vector2(s * r * 0.35, -r * 0.1), r * 0.1, Shapes.EYE)
			ci.draw_line(c + Vector2(0, -r), c + Vector2(r * 0.2, -r * 1.3), Shapes.OUTLINE, maxf(2.0, r * 0.1), true)
