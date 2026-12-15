extends Node2D
## 끝없이 이어지는 바닥. 스테이지마다 지형 테마(바이옴)가 바뀝니다.
## 성능: 무늬는 PERIOD x PERIOD 칸마다 반복되게 만들고, 시작할 때 바이옴별로 타일 텍스처 한 장씩 구워
## 반복(repeat) 그리기 한 번으로 화면 전체를 덮습니다. (구운 텍스처가 없으면 도형으로 그림)

const CELL := 150.0
const PERIOD := 8
const BG := Color("cfeec0")

## 바이옴: 바닥색, 장식 색, 분위기(비네트·떠다니는 입자) 설정
const BIOMES := [
	{
		"name": "말랑 풀밭", "bg": Color("cfeec0"), "bg2": Color("c2e6b1"), "grass": Color("a8d99a"),
		"flowers": [Color("ffd1dc"), Color("fff3a8"), Color("d9c8ff"), Color("ffffff")], "deco": "meadow",
		"vignette": Color(0.25, 0.42, 0.2, 0.32), "light": Color(1.0, 0.98, 0.8, 0.16), "ambient": "leaf",
		"ambient_col": Color("fff6b8"), "sky": [Color("bfe9ff"), Color("e8fbd8")],
	},
	{
		"name": "벚꽃 언덕", "bg": Color("f5dfe6"), "bg2": Color("efd1dc"), "grass": Color("d9b3c4"),
		"flowers": [Color("ffb7cf"), Color("ffffff"), Color("ffd6e5"), Color("ffc4dc")], "deco": "blossom",
		"vignette": Color(0.55, 0.25, 0.4, 0.3), "light": Color(1.0, 0.9, 0.95, 0.18), "ambient": "petal",
		"ambient_col": Color("ffc1d8"), "sky": [Color("ffd9e8"), Color("fff1e0")],
	},
	{
		"name": "노을 모래언덕", "bg": Color("f7e2b9"), "bg2": Color("f0d4a2"), "grass": Color("d8b77a"),
		"flowers": [Color("ff9f7a"), Color("ffd27a"), Color("ffffff"), Color("ffb38a")], "deco": "dune",
		"vignette": Color(0.6, 0.3, 0.15, 0.34), "light": Color(1.0, 0.85, 0.6, 0.2), "ambient": "dust",
		"ambient_col": Color("fff0c8"), "sky": [Color("ffb88a"), Color("ffe6b0")],
	},
	{
		"name": "별빛 숲", "bg": Color("3e4a7a"), "bg2": Color("374370"), "grass": Color("56649a"),
		"flowers": [Color("9ff0ff"), Color("d6b8ff"), Color("fff59a"), Color("8affc8")], "deco": "night",
		"vignette": Color(0.06, 0.05, 0.2, 0.55), "light": Color(0.7, 0.8, 1.0, 0.1), "ambient": "firefly",
		"ambient_col": Color("fff59a"), "sky": [Color("2a2f5e"), Color("5a4a8a")],
	},
]

var biome := 0
var focus := Vector2.ZERO
var _drawn_at := Vector2(INF, INF)
var _had_tile := false


func _ready() -> void:
	texture_repeat = CanvasItem.TEXTURE_REPEAT_ENABLED


func _process(_delta: float) -> void:
	var has_tile := GameData.ground_texture(biome) != null
	if focus.distance_to(_drawn_at) > CELL or has_tile != _had_tile:
		_had_tile = has_tile
		_drawn_at = focus
		queue_redraw()


func set_biome(b: int) -> void:
	biome = clampi(b, 0, BIOMES.size() - 1)
	_drawn_at = Vector2(INF, INF)
	RenderingServer.set_default_clear_color(BIOMES[biome]["bg"])


static func _hash(x: int, y: int) -> int:
	x = posmod(x, PERIOD)
	y = posmod(y, PERIOD)
	var h := (x * 73856093) ^ (y * 19349663)
	h = (h ^ (h >> 13)) * 1274126177
	return absi(h ^ (h >> 16))


static func _flower(ci: CanvasItem, base: Vector2, pc: Color, center: Color, s: float = 1.0) -> void:
	for i in 5:
		var a := TAU * i / 5.0
		ci.draw_circle(base + Vector2(cos(a), sin(a)) * 6.0 * s, 4.5 * s, pc)
	ci.draw_circle(base, 3.5 * s, center)


## 칸 범위의 장식을 그립니다 (굽기·대체 그리기 공용)
static func draw_cells(ci: CanvasItem, x0: int, x1: int, y0: int, y1: int, b: int = 0) -> void:
	var bd: Dictionary = BIOMES[b]
	var deco: String = bd["deco"]
	var g: Color = bd["grass"]
	var cols: Array = bd["flowers"]
	for x in range(x0, x1 + 1):
		for y in range(y0, y1 + 1):
			var h := _hash(x, y)
			var base := Vector2(x, y) * CELL + Vector2(h % 97, (h >> 8) % 97) + Vector2(25, 25)
			var kind := (h >> 16) % 10
			var pc: Color = cols[(h >> 4) % cols.size()]
			# 큰 얼룩 무늬: 바닥이 단조롭지 않게 옅은 색 덩어리
			if (h >> 20) % 3 == 0:
				ci.draw_circle(base + Vector2(30, 20), 46.0, bd["bg2"])
			match deco:
				"meadow":
					if kind < 3:
						for dx in [-6, 0, 6]:
							ci.draw_line(base, base + Vector2(dx, -15 + absi(dx)), g, 3.0)
					elif kind < 5:
						_flower(ci, base, pc, Color("ffc94d"))
					elif kind == 5:
						ci.draw_circle(base, 10.0, Color(1, 1, 1, 0.18))
					elif kind == 6:
						ci.draw_circle(base, 7.0, Color("b9b0a0"))
						ci.draw_circle(base + Vector2(-2, -2), 3.0, Color("d8d0c0"))
				"blossom":
					if kind < 4:
						# 떨어진 벚꽃잎
						for i in 3:
							var p := base + Vector2((h >> (i * 3)) % 40 - 20, (h >> (i * 5)) % 30 - 15)
							var xf := Transform2D(float((h >> i) % 6), p)
							ci.draw_colored_polygon(xf * PackedVector2Array([Vector2(-6, 0), Vector2(0, -3.5), Vector2(6, 0), Vector2(0, 3.5)]), pc)
					elif kind < 6:
						_flower(ci, base, pc, Color("ff8fb0"), 1.1)
					elif kind == 6:
						for dx in [-5, 0, 5]:
							ci.draw_line(base, base + Vector2(dx, -13 + absi(dx)), g, 3.0)
					elif kind == 7:
						ci.draw_circle(base, 12.0, Color(1, 1, 1, 0.22))
				"dune":
					if kind < 3:
						# 모래 물결
						for i in 3:
							var o := Vector2(0, i * 9)
							ci.draw_line(base + o + Vector2(-26, 0), base + o + Vector2(0, -4), g, 3.0)
							ci.draw_line(base + o + Vector2(0, -4), base + o + Vector2(26, 0), g, 3.0)
					elif kind < 5:
						# 조약돌
						ci.draw_circle(base, 8.0, Color("caa978"))
						ci.draw_circle(base + Vector2(-2, -3), 4.0, Color("e8cfa0"))
						ci.draw_circle(base + Vector2(14, 6), 5.0, Color("caa978"))
					elif kind == 5:
						# 작은 선인장
						var cc := Color("8fbf6a")
						ci.draw_line(base, base + Vector2(0, -26), cc, 9.0)
						ci.draw_line(base + Vector2(0, -12), base + Vector2(-9, -12), cc, 6.0)
						ci.draw_line(base + Vector2(-9, -12), base + Vector2(-9, -20), cc, 6.0)
						ci.draw_circle(base + Vector2(0, -27), 4.5, cc)
						ci.draw_circle(base + Vector2(0, -31), 3.0, Color("ff9fb2"))
					elif kind == 6:
						_flower(ci, base, pc, Color("fff3c4"), 0.8)
					elif kind == 7:
						# 조개 껍데기
						ci.draw_circle(base, 7.0, Color("fff0e0"))
						for i in 3:
							ci.draw_line(base + Vector2(0, 5), base + Vector2(-5 + i * 5, -5), Color("e8c8a8"), 1.5)
				"night":
					if kind < 2:
						# 빛나는 버섯
						ci.draw_circle(base + Vector2(0, -8), 18.0, Color(pc, 0.12))
						ci.draw_line(base, base + Vector2(0, -10), Color("e8e0ff"), 5.0)
						ci.draw_colored_polygon(Transform2D(0.0, base + Vector2(0, -12)) * PackedVector2Array(
							[Vector2(-10, 0), Vector2(-7, -6), Vector2(0, -9), Vector2(7, -6), Vector2(10, 0)]), pc)
						ci.draw_circle(base + Vector2(-3, -16), 1.8, Color(1, 1, 1, 0.8))
					elif kind < 4:
						for dx in [-6, 0, 6]:
							ci.draw_line(base, base + Vector2(dx, -15 + absi(dx)), g, 3.0)
					elif kind < 6:
						# 바닥에 비친 별
						ci.draw_circle(base, 6.0, Color(pc, 0.25))
						ci.draw_circle(base, 2.2, Color(1, 1, 1, 0.85))
					elif kind == 6:
						_flower(ci, base, Color(pc, 0.85), Color("ffffff"), 0.9)
					elif kind == 7:
						ci.draw_circle(base, 14.0, Color(1, 1, 1, 0.06))


func _draw() -> void:
	var c := _drawn_at
	var half := get_viewport_rect().size * 0.5 + Vector2(CELL, CELL) * 2.5
	var tile: Texture2D = GameData.ground_texture(biome)
	if tile != null:
		var t := CELL * PERIOD
		var origin := Vector2(floorf((c.x - half.x) / t) * t, floorf((c.y - half.y) / t) * t)
		var end := c + half
		draw_texture_rect(tile, Rect2(origin, end - origin), true)
		return
	draw_rect(Rect2(c - half, half * 2.0), BIOMES[biome]["bg"])
	draw_cells(self, int(floor((c.x - half.x) / CELL)), int(floor((c.x + half.x) / CELL)),
		int(floor((c.y - half.y) / CELL)), int(floor((c.y + half.y) / CELL)), biome)
