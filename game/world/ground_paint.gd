## 땅의 색: 생물 군계·기후·물가·오염에 따라 정점 색을 고른다.
class_name GroundPaint
extends RefCounted

## 마른 평원에 섞이는 아직 푸른 풀밭 색
const MEADOW_GREEN := Color("686a46")
const CRACKED_EARTH := Color("7d6043")
const TOXIC_STAIN := Color(0.36, 0.38, 0.11)


## 길 위에 쌓인 것: 아스팔트 색 c에 눈 지대의 눈과 마른 땅의 모래를 얹는다(가장자리일수록 많이). side = 길 가운데에서 가장자리까지 0~1.
static func road_dust(gen: TerrainGen, x: float, z: float, c: Color, side: float) -> Color:
	if gen.climate_cfg.is_empty():
		return c
	var cl := gen.climate(x, z)
	if cl.x <= 0.0 and cl.y <= 0.0:
		return c
	var n := gen.detail_noise.get_noise_2d(x * 2.1 + 300.0, z * 2.1) * 0.35
	var a := clampf(0.34 + 0.5 * side * side + n, 0.0, 0.9)
	return c.lerp(Color(0.80, 0.92, 1.0), a * cl.x).lerp(Color(0.66, 0.53, 0.37), a * 0.8 * cl.y)


## 땅 색의 바탕. 섬은 바이옴 사이를 매끈하게 섞는다(바이옴 판정은 그대로 뚜렷하게 나뉨).
static func base_color(gen: TerrainGen, x: float, z: float) -> Color:
	var c := ground_point(gen, x, z)[0]
	c.a = 1.0
	return c


## 땅 한 점의 [바탕 색(a = 1 - 갈라진 마른 땅 비중), 사진 재질 비중(숲 바닥, 모래, 흙자갈, 눈)].
## 나머지 비중은 풀밭이고, 비탈의 바위는 셰이더가 정한다.
static func ground_point(gen: TerrainGen, x: float, z: float) -> Array[Color]:
	if gen.island == null:
		var b := gen.biome(x, z)
		return [gen.biome_colors[b], Color(1.0 if b == "forest" else 0.0, 0.0, 0.7 if b == "hills" else 0.0, 0.0)]
	var h := gen.island.coarse(x, z)
	var n := gen.biome_noise.get_noise_2d(x, z)
	var j := gen.detail_noise.get_noise_2d(x, z)
	var wood := TerrainGen.smooth01((n + j * 0.05 + 0.09) / 0.18)
	var shore := 1.0 - TerrainGen.smooth01((h - gen.island.sea - 1.9 + j * 0.8) / 1.1)
	# 평원은 마른 금빛 풀밭에 아직 푸른 자리가 섞인다
	var patch := TerrainGen.smooth01((gen.detail_noise.get_noise_2d(x * 0.31 + 900.0, z * 0.31) + 0.02) / 0.5)
	var meadow: Color = gen.biome_colors["plains"].lerp(MEADOW_GREEN, patch * 0.55)
	var c: Color = meadow.lerp(gen.biome_colors["forest"], wood)
	c = c.lerp(gen.biome_colors["beach"], shore)
	var mix := Color(wood * (1.0 - shore), shore, 0.0, 0.0)
	var line := float(gen.island.cfg["hills_line"]) + j * 5.0
	var high := 0.0
	var white := 0.0
	if h > line - 7.0:
		high = TerrainGen.smooth01((h - line + 7.0) / 12.0)
		white = TerrainGen.smooth01((h - float(gen.island.cfg["snow_line"]) - n * 14.0 + 4.0 + j * 6.0) / 8.0)
		c = c.lerp(gen.biome_colors["hills"], high)
		c = c.lerp(gen.biome_colors["snow"], white)
		mix = mix.lerp(Color(0.0, 0.0, 0.8, 0.0), high).lerp(Color(0.0, 0.0, 0.0, 1.0), white)
	if gen.climate_cfg.is_empty():
		return [c, mix]
	var cl := gen.climate(x, z)
	if cl.x > 0.0:
		var t := _cold_ground(gen, wood * (1.0 - high), shore, patch)
		c = c.lerp(t[0], cl.x)
		mix = mix.lerp(t[1], cl.x)
	elif cl.y > 0.0:
		var t := _dry_ground(gen, wood, shore, high, patch, j)
		c = c.lerp(t[0], cl.y)
		mix = mix.lerp(t[1], cl.y)
	var sick := gen.blight_at(x, z)
	if sick > 0.0:
		var t := _dead_ground(gen, shore, patch, j)
		c = c.lerp(t[0], sick)
		mix = mix.lerp(t[1], sick)
	return [c, mix]


## 오염된 땅: 풀이 말라 죽은 잿빛 흙에 누런 녹색 얼룩이 번지고, 군데군데 갈라져 있다.
static func _dead_ground(gen: TerrainGen, shore: float, patch: float, j: float) -> Array[Color]:
	var stain := TerrainGen.smooth01((patch + j * 0.2 - 0.35) / 0.3)
	var crack := TerrainGen.smooth01((0.18 - patch + j * 0.15) / 0.16) * 0.42
	var c: Color = gen.biome_colors["deadland"].lerp(TOXIC_STAIN, stain * 0.6)
	c.a = 1.0 - crack
	return [c.lerp(gen.biome_colors["beach"].lerp(TOXIC_STAIN, 0.4), shore), Color(0.6 * (1.0 - crack), 0.0, 0.3 * (1.0 - crack), 0.0).lerp(Color(0.0, 1.0, 0.0, 0.0), shore)]


## 눈 지대의 땅: 어디나 눈이 덮고, 침엽수 밑과 물가에서는 군데군데 녹아 바닥이 드러난다.
static func _cold_ground(gen: TerrainGen, wood: float, shore: float, patch: float) -> Array[Color]:
	var bare := wood * TerrainGen.smooth01((patch - 0.35) / 0.5) * 0.75
	var c: Color = gen.biome_colors["snowfield"].lerp(gen.biome_colors["taiga"], bare)
	var mix := Color(bare, 0.0, 0.0, 1.0 - bare)
	var beach := shore * 0.7
	return [c.lerp(gen.biome_colors["beach"], beach), mix.lerp(Color(0.0, 1.0, 0.0, 0.0), beach)]


## 마른 땅: 모래벌판 사이로 갈라진 땅이 드러나고, 덤불 지대는 누런 풀이 섞이며, 산은 붉은 자갈과 바위다.
static func _dry_ground(gen: TerrainGen, wood: float, shore: float, high: float, patch: float, j: float) -> Array[Color]:
	var crack := TerrainGen.smooth01((patch + j * 0.12 - 0.42) / 0.22)
	var sand: Color = gen.biome_colors["desert"]
	sand.a = 1.0 - crack
	var c := sand.lerp(Color(CRACKED_EARTH, 0.0), crack * 0.6)
	c.a = 1.0 - crack
	var mix := Color(0.0, 1.0 - crack, 0.0, 0.0)
	var brush: Color = gen.biome_colors["scrub"]
	brush.a = 1.0 - 0.6 * crack
	c = c.lerp(brush, wood)
	mix = mix.lerp(Color(0.0, 0.0, 0.35 * (1.0 - crack), 0.0), wood)
	c = c.lerp(gen.biome_colors["palm_beach"], shore)
	mix = mix.lerp(Color(0.0, 1.0, 0.0, 0.0), shore)
	var red: Color = gen.biome_colors["badlands"]
	red.a = 0.75
	return [c.lerp(red, high), mix.lerp(Color(0.0, 0.0, 0.7, 0.0), high)]
