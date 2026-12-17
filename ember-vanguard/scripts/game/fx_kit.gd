class_name FxKit
extends RefCounted
## 3회차: 발광 이펙트용 재료 (가산 혼합 머티리얼, 부드러운 광원 텍스처, 지역별 환경 입자).

static var _add: CanvasItemMaterial
static var _tex := {}


static func additive() -> CanvasItemMaterial:
	if _add == null:
		_add = CanvasItemMaterial.new()
		_add.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD
	return _add


## 방사형 광원 텍스처 (중앙 흰색 → 투명). falloff가 클수록 중심이 작다.
static func glow(size := 128, falloff := 1.0) -> Texture2D:
	var key := "glow_%d_%.2f" % [size, falloff]
	if _tex.has(key):
		return _tex[key]
	var g := Gradient.new()
	g.offsets = PackedFloat32Array([0.0, 0.25 / falloff, 0.6 / falloff, 1.0])
	g.colors = PackedColorArray([Color(1, 1, 1, 1), Color(1, 1, 1, 0.55), Color(1, 1, 1, 0.12), Color(1, 1, 1, 0)])
	var t := GradientTexture2D.new()
	t.gradient = g
	t.width = size
	t.height = size
	t.fill = GradientTexture2D.FILL_RADIAL
	t.fill_from = Vector2(0.5, 0.5)
	t.fill_to = Vector2(1.0, 0.5)
	_tex[key] = t
	return t


## 고리(충격파) 텍스처
static func ring(size := 128) -> Texture2D:
	var key := "ring_%d" % size
	if _tex.has(key):
		return _tex[key]
	var g := Gradient.new()
	g.offsets = PackedFloat32Array([0.0, 0.62, 0.78, 0.86, 1.0])
	g.colors = PackedColorArray([Color(1, 1, 1, 0), Color(1, 1, 1, 0), Color(1, 1, 1, 0.9), Color(1, 1, 1, 0.35), Color(1, 1, 1, 0)])
	var t := GradientTexture2D.new()
	t.gradient = g
	t.width = size
	t.height = size
	t.fill = GradientTexture2D.FILL_RADIAL
	t.fill_from = Vector2(0.5, 0.5)
	t.fill_to = Vector2(1.0, 0.5)
	_tex[key] = t
	return t


## 화면 가장자리 어둡게 (비네트)
static func vignette() -> Texture2D:
	if _tex.has("vig"):
		return _tex["vig"]
	var g := Gradient.new()
	g.offsets = PackedFloat32Array([0.0, 0.55, 1.0])
	g.colors = PackedColorArray([Color(0, 0, 0, 0), Color(0.02, 0, 0.06, 0.12), Color(0.02, 0, 0.06, 0.6)])
	var t := GradientTexture2D.new()
	t.gradient = g
	t.width = 256
	t.height = 256
	t.fill = GradientTexture2D.FILL_RADIAL
	t.fill_from = Vector2(0.5, 0.42)
	t.fill_to = Vector2(1.08, 0.42)
	_tex["vig"] = t
	return t


## 가로 띠 그라데이션 (컷인 배경용)
static func band(c1: Color, c2: Color) -> Texture2D:
	var key := "band_%s_%s" % [c1.to_html(), c2.to_html()]
	if _tex.has(key):
		return _tex[key]
	var g := Gradient.new()
	g.offsets = PackedFloat32Array([0.0, 0.15, 0.85, 1.0])
	g.colors = PackedColorArray([Color(c1, 0), c1, c2, Color(c2, 0)])
	var t := GradientTexture2D.new()
	t.gradient = g
	t.width = 256
	t.height = 8
	_tex[key] = t
	return t


static func _ramp(cols: Array) -> Gradient:
	var g := Gradient.new()
	var offs := PackedFloat32Array()
	for i in cols.size():
		offs.append(float(i) / (cols.size() - 1))
	g.offsets = offs
	g.colors = PackedColorArray(cols)
	return g


## 벡터 그래픽에 맞춘 부드러운 원형 입자 텍스처 (사각 도트 입자 대체)
static var _dot: Texture2D


static func dot() -> Texture2D:
	if _dot == null:
		var n := 32
		var img := Image.create(n, n, false, Image.FORMAT_RGBA8)
		for y in n:
			for x in n:
				var d := Vector2(x + 0.5 - n / 2.0, y + 0.5 - n / 2.0).length() / (n / 2.0)
				var a := clampf((1.0 - d) * 3.0, 0.0, 1.0)   # 가장자리만 부드럽게
				img.set_pixel(x, y, Color(1, 1, 1, a * (0.55 + 0.45 * clampf(1.0 - d * 1.2, 0, 1))))
		img.generate_mipmaps()
		_dot = ImageTexture.create_from_image(img)
	return _dot


## 입자에 텍스처를 붙이고 기존 픽셀 단위 크기를 텍스처 크기에 맞게 환산
static func _soft(p: CPUParticles2D, tex: Texture2D, size_mul: float) -> void:
	p.texture = tex
	var k := size_mul / float(tex.get_width())
	p.scale_amount_min *= k
	p.scale_amount_max *= k


## 지역별 환경 입자 (눈, 불씨, 꽃잎, 모래, 공허의 빛)
static func ambient(key: String, w: float, h: float) -> CPUParticles2D:
	var p := CPUParticles2D.new()
	p.emission_shape = CPUParticles2D.EMISSION_SHAPE_RECTANGLE
	p.local_coords = false
	p.preprocess = 6.0
	var add := true
	match key:
		"snow":
			p.amount = 90
			p.lifetime = 7.0
			p.position = Vector2(w / 2, -10)
			p.emission_rect_extents = Vector2(w / 2 + 60, 4)
			p.direction = Vector2(-0.3, 1)
			p.spread = 15
			p.gravity = Vector2(0, 8)
			p.initial_velocity_min = 40
			p.initial_velocity_max = 80
			p.scale_amount_min = 3
			p.scale_amount_max = 7
			p.color_ramp = _ramp([Color(1, 1, 1, 0), Color(1, 1, 1, 0.9), Color(1, 1, 1, 0.8), Color(1, 1, 1, 0)])
			add = false
		"volcano":
			p.amount = 70
			p.lifetime = 4.5
			p.position = Vector2(w / 2, h + 10)
			p.emission_rect_extents = Vector2(w / 2 + 40, 6)
			p.direction = Vector2(0.2, -1)
			p.spread = 20
			p.gravity = Vector2(0, -10)
			p.initial_velocity_min = 50
			p.initial_velocity_max = 120
			p.scale_amount_min = 3
			p.scale_amount_max = 6
			p.color_ramp = _ramp([Color(1, 0.9, 0.4, 0), Color(1, 0.75, 0.2, 1), Color(1, 0.35, 0.1, 0.8), Color(0.6, 0.1, 0.05, 0)])
		"desert":
			p.amount = 50
			p.lifetime = 5.0
			p.position = Vector2(w + 20, h * 0.55)
			p.emission_rect_extents = Vector2(10, h * 0.45)
			p.direction = Vector2(-1, 0.05)
			p.spread = 8
			p.gravity = Vector2.ZERO
			p.initial_velocity_min = 120
			p.initial_velocity_max = 220
			p.scale_amount_min = 2
			p.scale_amount_max = 4
			p.color_ramp = _ramp([Color(1, 0.9, 0.7, 0), Color(1, 0.92, 0.75, 0.55), Color(1, 0.9, 0.7, 0)])
			add = false
		"void", "raid":
			p.amount = 60
			p.lifetime = 6.0
			p.position = Vector2(w / 2, h / 2)
			p.emission_rect_extents = Vector2(w / 2, h / 2)
			p.direction = Vector2(0, -1)
			p.spread = 180
			p.gravity = Vector2(0, -6)
			p.initial_velocity_min = 6
			p.initial_velocity_max = 22
			p.scale_amount_min = 2
			p.scale_amount_max = 5
			var c := Color(1, 0.5, 0.85) if key == "raid" else Color(0.75, 0.55, 1)
			p.color_ramp = _ramp([Color(c, 0), Color(c, 0.9), Color(0.5, 0.9, 1, 0.6), Color(c, 0)])
		_:  # meadow: 반딧불 + 꽃잎
			p.amount = 40
			p.lifetime = 6.0
			p.position = Vector2(w / 2, h * 0.6)
			p.emission_rect_extents = Vector2(w / 2, h * 0.35)
			p.direction = Vector2(-1, -0.3)
			p.spread = 60
			p.gravity = Vector2(0, 4)
			p.initial_velocity_min = 10
			p.initial_velocity_max = 35
			p.scale_amount_min = 2
			p.scale_amount_max = 5
			p.color_ramp = _ramp([Color(1, 1, 0.7, 0), Color(1, 0.95, 0.6, 0.9), Color(1, 0.7, 0.85, 0.7), Color(1, 1, 1, 0)])
	_soft(p, dot(), 1.8)
	if add:
		p.material = additive()
	return p


## 등급 오라 입자 (전설 이상): 발밑에서 위로 피어오르는 빛 알갱이
static func rarity_sparkles(c: Color) -> CPUParticles2D:
	var p := CPUParticles2D.new()
	p.amount = 14
	p.lifetime = 1.4
	p.emission_shape = CPUParticles2D.EMISSION_SHAPE_RECTANGLE
	p.emission_rect_extents = Vector2(34, 4)
	p.direction = Vector2(0, -1)
	p.spread = 10
	p.gravity = Vector2.ZERO
	p.initial_velocity_min = 40
	p.initial_velocity_max = 90
	p.scale_amount_min = 3
	p.scale_amount_max = 5
	p.color_ramp = _ramp([Color(c, 0), Color(c.lightened(0.4), 1), Color(c, 0)])
	p.material = additive()
	_soft(p, Art.tex("fx_hit"), 3.2)
	return p


## 일회성 폭발 입자
static func burst(c: Color, amount := 24, speed := 260.0) -> CPUParticles2D:
	var p := CPUParticles2D.new()
	p.one_shot = true
	p.explosiveness = 1.0
	p.amount = amount
	p.lifetime = 0.7
	p.direction = Vector2(0, -1)
	p.spread = 180
	p.gravity = Vector2(0, 500)
	p.initial_velocity_min = speed * 0.4
	p.initial_velocity_max = speed
	p.damping_min = 80
	p.damping_max = 160
	p.scale_amount_min = 3
	p.scale_amount_max = 7
	p.color_ramp = _ramp([Color(1, 1, 1, 1), c, Color(c.darkened(0.3), 0)])
	p.material = additive()
	p.local_coords = false
	_soft(p, dot(), 2.0)
	return p
