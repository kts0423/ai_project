extends RefCounted
## 이펙트용 텍스처 묶음(아틀라스)을 시작할 때 코드로 한 번 만듭니다. 이미지 파일은 없습니다.
## 모든 이펙트가 같은 텍스처 한 장을 쓰므로 GPU가 수백 개를 한 번에 묶어 그립니다.
##
## 512x512 배치
##   0행(64칸): GLOW 부드러운 빛 / DOT 꽉 찬 원 / STAR 4갈래 반짝이 / SQUARE 흰 사각 / LINE 가장자리가 부드러운 띠
##   1~2행(128칸): 링 두께 5단계 (반지름 대비 0.03, 0.06, 0.12, 0.24, 0.48)

const SIZE := 512
const GLOW := Rect2(0, 0, 64, 64)
const DOT := Rect2(64, 0, 64, 64)
const STAR := Rect2(128, 0, 64, 64)
const SQUARE := Rect2(200, 8, 48, 48)
const LINE := Rect2(256, 0, 64, 64)
const RING_T := [0.03, 0.06, 0.12, 0.24, 0.48]
const RING_CELL := 128.0
const RING_PAD := 3.0

static var _tex: Texture2D


static func texture() -> Texture2D:
	if _tex == null:
		_tex = ImageTexture.create_from_image(_build())
	return _tex


## 링 텍스처 칸: 두께 비율 t에 가장 가까운 단계
static func ring_index(t: float) -> int:
	var best := 0
	var bd := 1e9
	for i in RING_T.size():
		var d := absf(log(t / RING_T[i]))
		if d < bd:
			bd = d
			best = i
	return best


static func ring_rect(i: int) -> Rect2:
	return Rect2((i % 4) * RING_CELL, 128.0 + (i >> 2) * RING_CELL, RING_CELL, RING_CELL)


## 링 칸 안에서 띠 중심의 반지름(픽셀)
static func ring_center(i: int) -> float:
	return (RING_CELL * 0.5 - RING_PAD) / (1.0 + RING_T[i] * 0.5)


# ---------------------------------------------------------------- 아틀라스 그리기 도우미
# 전부 같은 텍스처 + 사각형/사각 프리미티브라서 GPU가 한 번에 묶어 그립니다.

## 축 정렬 사각형: 칸 region을 center 중심, 반지름 half 크기로
## 모든 아틀라스 그리기를 draw_primitive(사각형 4꼭짓점) 한 종류로 통일합니다.
## draw_texture_rect_region 과 draw_primitive 가 번갈아 나오면 GPU 묶음이 끊겨 드로우콜이 늘어납니다.
static func rect(ci: CanvasItem, tex: Texture2D, region: Rect2, center: Vector2, half: float, col: Color) -> void:
	quad(ci, tex, region, center, Vector2(half, 0), Vector2(0, half), col)


## 기존 '여러 겹 원' 후광과 같은 모양의 부드러운 빛
static func glow_at(ci: CanvasItem, tex: Texture2D, center: Vector2, r: float, col: Color) -> void:
	rect(ci, tex, GLOW, center, r, col)


## 반지름 rad, 두께 width 링
static func ring(ci: CanvasItem, tex: Texture2D, center: Vector2, rad: float, width: float, col: Color) -> void:
	var i := ring_index(width / rad)
	var half := rad / ring_center(i) * RING_CELL * 0.5
	rect(ci, tex, ring_rect(i), center, half, col)


## 회전한 사각형: ax, ay는 중심에서 각 축 방향 반 길이 벡터
static func quad(ci: CanvasItem, tex: Texture2D, region: Rect2, c: Vector2, ax: Vector2, ay: Vector2, col: Color) -> void:
	var u0 := region.position / float(SIZE)
	var u1 := region.end / float(SIZE)
	ci.draw_primitive(PackedVector2Array([c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay]),
		PackedColorArray([col, col, col, col]),
		PackedVector2Array([u0, Vector2(u1.x, u0.y), u1, Vector2(u0.x, u1.y)]), tex)


## 가장자리가 부드러운 굵은 선
static func line(ci: CanvasItem, tex: Texture2D, a: Vector2, b: Vector2, width: float, col: Color) -> void:
	var d := b - a
	var l := d.length()
	if l < 0.01:
		return
	var ax := d * 0.5
	var ay := Vector2(-d.y, d.x) / l * width * 0.5
	quad(ci, tex, LINE, (a + b) * 0.5, ax, ay, col)


## 타원 (rx, ry 반지름)
static func ellipse(ci: CanvasItem, tex: Texture2D, c: Vector2, rx: float, ry: float, col: Color) -> void:
	quad(ci, tex, DOT, c, Vector2(rx / 0.94, 0), Vector2(0, ry / 0.94), col)


## 테두리 있는 원: 바깥 테두리색 원 위에 안쪽 채움 원
static func disc(ci: CanvasItem, tex: Texture2D, c: Vector2, r: float, col: Color, outline: Color, width: float) -> void:
	ellipse(ci, tex, c, r + width * 0.5, r + width * 0.5, outline)
	ellipse(ci, tex, c, r - width * 0.5, r - width * 0.5, col)


## 꽉 찬 삼각형
static func tri(ci: CanvasItem, tex: Texture2D, a: Vector2, b: Vector2, c: Vector2, col: Color) -> void:
	var u := (SQUARE.position + SQUARE.size * 0.5) / float(SIZE)
	# 꼭짓점 4개(마지막 중복)로 보내 사각형(quad)들과 같은 묶음으로 그려지게 합니다.
	ci.draw_primitive(PackedVector2Array([a, b, c, c]), PackedColorArray([col, col, col, col]),
		PackedVector2Array([u, u, u, u]), tex)


static func polyline(ci: CanvasItem, tex: Texture2D, pts: PackedVector2Array, width: float, col: Color) -> void:
	for i in pts.size() - 1:
		line(ci, tex, pts[i], pts[i + 1], width, col)


static func _build() -> Image:
	var img := Image.create_empty(SIZE, SIZE, false, Image.FORMAT_RGBA8)
	img.fill(Color(1, 1, 1, 0))
	_cell(img, GLOW, 1, func(x: float, y: float, _s: float) -> float:
		var d := minf(1.0, sqrt(x * x + y * y))
		return 1.0 - pow(0.72, 4.0 * (1.0 - d)))
	_cell(img, DOT, 1, func(x: float, y: float, s: float) -> float:
		return clampf((0.94 - sqrt(x * x + y * y)) / s + 0.5, 0.0, 1.0))
	_cell(img, STAR, 4, func(x: float, y: float, _s: float) -> float:
		var ax := absf(x)
		var ay := absf(y)
		return 1.0 if (ax + ay / 0.22 <= 0.96) or (ay + ax / 0.22 <= 0.96) else 0.0)
	img.fill_rect(Rect2i(192, 0, 64, 64), Color(1, 1, 1, 1))
	_cell(img, LINE, 1, func(_x: float, y: float, _s: float) -> float:
		return clampf((1.0 - absf(y)) / 0.35, 0.0, 1.0))
	for i in RING_T.size():
		var t: float = RING_T[i]
		var rc := ring_center(i) / (RING_CELL * 0.5)
		var h := rc * t * 0.5
		_cell(img, ring_rect(i), 1, func(x: float, y: float, s: float) -> float:
			return clampf((h - absf(sqrt(x * x + y * y) - rc)) / s + 0.5, 0.0, 1.0))
	return img


## 칸 하나를 채웁니다. f(x, y, 픽셀크기)는 -1..1 좌표에서 0..1 알파. ss>1이면 ss x ss 슈퍼샘플.
static func _cell(img: Image, r: Rect2, ss: int, f: Callable) -> void:
	var w := int(r.size.x)
	var h := int(r.size.y)
	var ox := int(r.position.x)
	var oy := int(r.position.y)
	var s := 2.0 / w
	for py in h:
		for px in w:
			var a := 0.0
			for sy in ss:
				for sx in ss:
					var x := ((px + (sx + 0.5) / ss) / w) * 2.0 - 1.0
					var y := ((py + (sy + 0.5) / ss) / h) * 2.0 - 1.0
					a += f.call(x, y, s)
			img.set_pixel(ox + px, oy + py, Color(1, 1, 1, a / float(ss * ss)))
