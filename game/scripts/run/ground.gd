extends Node2D
## 끝없이 이어지는 파스텔 풀밭.
## 성능: 풀밭 무늬는 PERIOD x PERIOD 칸마다 반복되게 만들고, 시작할 때 한 장의 타일 텍스처로 구워
## 반복(repeat) 그리기 한 번으로 화면 전체를 덮습니다. (구운 텍스처가 없으면 예전처럼 도형으로 그림)

const CELL := 150.0
const PERIOD := 8
const BG := Color("cfeec0")

var focus := Vector2.ZERO
var _drawn_at := Vector2(INF, INF)
var _had_tile := false


func _ready() -> void:
	texture_repeat = CanvasItem.TEXTURE_REPEAT_ENABLED


func _process(_delta: float) -> void:
	var has_tile := GameData.ground_tex != null
	if focus.distance_to(_drawn_at) > CELL or has_tile != _had_tile:
		_had_tile = has_tile
		_drawn_at = focus
		queue_redraw()


static func _hash(x: int, y: int) -> int:
	x = posmod(x, PERIOD)
	y = posmod(y, PERIOD)
	var h := (x * 73856093) ^ (y * 19349663)
	h = (h ^ (h >> 13)) * 1274126177
	return absi(h ^ (h >> 16))


## 칸 범위의 장식을 그립니다 (굽기·대체 그리기 공용)
static func draw_cells(ci: CanvasItem, x0: int, x1: int, y0: int, y1: int) -> void:
	for x in range(x0, x1 + 1):
		for y in range(y0, y1 + 1):
			var h := _hash(x, y)
			var base := Vector2(x, y) * CELL + Vector2(h % 97, (h >> 8) % 97) + Vector2(25, 25)
			var kind := (h >> 16) % 10
			if kind < 3:
				# 풀 한 줌
				var g := Color("a8d99a")
				ci.draw_line(base, base + Vector2(-6, -12), g, 3.0)
				ci.draw_line(base, base + Vector2(0, -15), g, 3.0)
				ci.draw_line(base, base + Vector2(6, -12), g, 3.0)
			elif kind < 5:
				# 작은 꽃
				var cols := [Color("ffd1dc"), Color("fff3a8"), Color("d9c8ff"), Color("ffffff")]
				var pc: Color = cols[(h >> 4) % cols.size()]
				for i in 5:
					var a := TAU * i / 5.0
					ci.draw_circle(base + Vector2(cos(a), sin(a)) * 6.0, 4.5, pc)
				ci.draw_circle(base, 3.5, Color("ffc94d"))
			elif kind == 5:
				ci.draw_circle(base, 10.0, Color(1, 1, 1, 0.18))


func _draw() -> void:
	var c := _drawn_at
	var half := get_viewport_rect().size * 0.5 + Vector2(CELL, CELL) * 2.5
	var tile: Texture2D = GameData.ground_tex
	if tile != null:
		var t := CELL * PERIOD
		var origin := Vector2(floorf((c.x - half.x) / t) * t, floorf((c.y - half.y) / t) * t)
		var end := c + half
		draw_texture_rect(tile, Rect2(origin, end - origin), true)
		return
	draw_rect(Rect2(c - half, half * 2.0), BG)
	draw_cells(self, int(floor((c.x - half.x) / CELL)), int(floor((c.x + half.x) / CELL)),
		int(floor((c.y - half.y) / CELL)), int(floor((c.y + half.y) / CELL)))
