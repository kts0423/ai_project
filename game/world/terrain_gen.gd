## 지형 생성 규칙(순수 계산, 스레드에서 호출 가능). 같은 시드면 항상 같은 지형이 나온다.
## 높이 = 자연 지형 → 도로 둘레를 도로 높이로 깎고 메움 → 건물 부지를 평평하게(도로 면은 건드리지 않음).
class_name TerrainGen
extends RefCounted

## 월드 생성 판. 1 = 도로·마을 없음(v0.14까지의 저장), 2 = 끝없는 땅과 격자 도로(v0.15~v0.34),
## 3 = 바다로 둘러싸인 섬: 산맥·강·일주 도로(v0.35~, IslandMap), 4 = 섬에 군사시설(v0.44~, FacilityGen), 5 = 발전소도(v0.45~),
## 6 = 연구시설도(v0.46~), 7 = 모든 시설을 잇는 지하철(v0.47~, MetroMap),
## 8 = 한 변 4.5km 지도의 큰 섬(v0.53~, data/world.json island_large), 9 = 안전 거점, 10 = 대도시, 11 = 산업단지,
## 12 = 시설 사이 빈 땅의 작은 볼거리와 길가 드럼통(v0.62~, PlaceGen).
## 13 = 앞바다의 작은 섬·포구·시추대, 14 = 동굴(v0.76~, CaveGen).
## 15 = 기후 지역(v0.87~): 북쪽 눈 지대, 동쪽이나 서쪽의 마른 땅, 나머지는 온화한 숲과 들(climate).
## 18 = 대형 시추대(v0.90~, RigShapes).
## 예전 저장은 저장된 판 그대로 연다(이미 지은 기지 밑의 땅이 바뀌지 않게).
const LATEST_WORLD := 18
## 마른 평원에 섞이는 아직 푸른 풀밭 색
const MEADOW_GREEN := Color("686a46")
const ROCK_TINT := Color("595048")
const CRACKED_EARTH := Color("7d6043")
const TOXIC_STAIN := Color(0.36, 0.38, 0.11)
const RIVER_BED := Color("8a8069")
const DEEP_BED := Color("4a5550")

var cfg: Dictionary
var seed_value: int
var chunk_size: float
var resolution: int
var world_version := LATEST_WORLD
## 도로망(월드 판 1이면 null)
var roads: RoadNet = null
## 섬 설계도(월드 판 3부터, 아니면 null)
var island: IslandMap = null
var _towns: Array = []  # 판 3: 섬의 모든 마을(처음 쓸 때 한 번 계산)
var _towns_ready := false
var _town_mutex := Mutex.new()
var _facilities: Array = []  # 판 4: 섬의 큰 시설(처음 쓸 때 한 번 계산)
var _facilities_ready := false
var _facility_mutex := Mutex.new()
var _places: Array = []  # 판 12: 작은 볼거리(처음 쓸 때 한 번 계산)
var _caves: Array = []  # 판 14: 볼거리 가운데 동굴
var _places_ready := false
var _place_mutex := Mutex.new()
var _metro: MetroMap = null  # 판 7: 지하철 노선(처음 쓸 때 한 번 계산)
var _metro_ready := false
var _metro_mutex := Mutex.new()
var _height_noise := FastNoiseLite.new()
var _road_noise := FastNoiseLite.new()  # 자연 지형의 큰 굴곡(앞 두 옥타브)만: 도로 높이
var _detail_noise := FastNoiseLite.new()
var _biome_noise := FastNoiseLite.new()
var _ridge_noise := FastNoiseLite.new()
var _biome_colors: Dictionary = {}
## 기후 지역 설정(판 15부터, 아니면 빈 사전)과 마른 땅이 있는 쪽(1 = 동쪽, -1 = 서쪽)
var _climate: Dictionary = {}
## 판 17: 오염 지대들(시설 자료의 "toxic"). 시설 자리를 정한 뒤에야 알 수 있어 처음 쓸 때 한 번 모은다.
var _toxic: Array[Dictionary] = []
var _toxic_ready := false
var dry_side := 1.0
## 건물 부지 설정(data/buildings.json)
var bcfg: Dictionary
## 여러 스레드가 읽으므로 캐시는 뮤텍스로 보호한다(계산은 잠금 밖에서).
var _site_cache: Dictionary = {}  # Vector2i -> 그 청크의 마을 밖 건물 부지
var _ctx_cache: Dictionary = {}  # Vector2i -> {roads, sites}(그 청크 높이에 영향을 주는 것들)
var _town_cache: Dictionary = {}  # Vector3i(axis, k, cell) -> 마을(없으면 {})
var _cache_mutex := Mutex.new()

## 4옥타브 FBM 값 = 앞 2옥타브 FBM 값 × 0.8 + 뒤 두 옥타브(FastNoiseLite 정규화 1/1.875 ÷ 1/1.5)
const ROAD_OCTAVE_SCALE := 0.8


## island_seed = 판 3 섬의 시드(-1이면 데이터의 기본 시드). 판 1·2는 언제나 기본 시드를 쓴다.
func _init(terrain_cfg: Dictionary, buildings_cfg: Dictionary = {}, world := LATEST_WORLD, island_seed := -1) -> void:
	cfg = terrain_cfg
	bcfg = buildings_cfg if not buildings_cfg.is_empty() else DataFiles.load_dict("res://data/buildings.json")
	seed_value = island_seed if island_seed >= 0 and world >= 3 else int(cfg["seed"])
	chunk_size = float(cfg["chunk_size"])
	resolution = int(cfg["resolution"])
	world_version = world
	_height_noise.seed = seed_value
	_height_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_height_noise.frequency = float(cfg["base_frequency"])
	_height_noise.fractal_octaves = 4
	_road_noise.seed = seed_value
	_road_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_road_noise.frequency = float(cfg["base_frequency"])
	_road_noise.fractal_octaves = 2
	_detail_noise.seed = seed_value + 1
	_detail_noise.frequency = float(cfg["detail_frequency"])
	_biome_noise.seed = seed_value + 2
	_biome_noise.frequency = 0.0025
	_ridge_noise.seed = seed_value + 3
	_ridge_noise.frequency = 0.002
	for b: String in cfg["biomes"]:
		_biome_colors[b] = Color.from_string(str(cfg["biomes"][b]["color"]), Color.GRAY)
	if world_version >= 3:
		island = IslandMap.shared(island_cfg(cfg, world_version), seed_value)
		roads = IslandRoads.new(cfg["roads"], island)
		var cc: Dictionary = cfg.get("climate", {})
		if world_version >= int(cc.get("since_world", 1 << 30)):
			_climate = cc
			dry_side = 1.0 if hash([seed_value, "dry_side"]) % 2 == 0 else -1.0
	elif world_version >= 2 and cfg.has("roads"):
		roads = RoadNet.new(cfg["roads"], seed_value)


## 이 월드 판의 섬 설정: 기본 섬(island) 위에 큰 섬(island_large)과 앞바다(island_sea)에서 달라지는 값만 덮어쓴다.
static func island_cfg(terrain_cfg: Dictionary, world: int) -> Dictionary:
	var out: Dictionary = terrain_cfg["island"]
	for part: String in ["island_large", "island_sea"]:
		var more: Dictionary = terrain_cfg.get(part, {})
		if more.is_empty() or world < int(more["since_world"]):
			continue
		out = out.duplicate(true)
		for k: String in more:
			if typeof(more[k]) == TYPE_DICTIONARY and out.has(k):
				(out[k] as Dictionary).merge(more[k], true)
			else:
				out[k] = more[k]
	return out


## 지면 높이(m).
func height(x: float, z: float) -> float:
	return _height_ctx(x, z, chunk_ctx(floori(x / chunk_size), floori(z / chunk_size)))


func _height_ctx(x: float, z: float, ctx: Dictionary) -> float:
	var near_roads: Array[Vector2i] = ctx["roads"]
	if island != null:
		return _island_height(x, z, island.rivers.near(x, z), island.roads.near(x, z) if not near_roads.is_empty() else [], ctx["sites"])
	var d := INF
	if not near_roads.is_empty():
		d = roads.nearest(near_roads, x, z)["d"]
	return _height_d(x, z, ctx, d)


## d = 가장 가까운 도로 중심까지 거리(미리 계산한 값, 도로가 없으면 INF).
func _height_d(x: float, z: float, ctx: Dictionary, d: float) -> float:
	var h := natural_height(x, z)
	var core := 0.0  # 1이면 도로 면: 건물 부지가 바꾸지 못함
	if d < INF:
		var inner := roads.half_width + roads.shoulder
		if d <= inner:
			h = road_height(x, z)
			core = 1.0
		elif d < inner + roads.falloff:
			h = lerpf(road_height(x, z), h, smooth01((d - inner) / roads.falloff))
			if d < inner + roads.protect:
				core = 1.0 - smooth01((d - inner) / roads.protect)
	return _apply_sites(ctx["sites"], x, z, h, core)


func _apply_sites(sites: Array, x: float, z: float, h: float, core: float) -> float:
	for s: Dictionary in sites:
		var rr: Rect2 = s["reach_rect"]  # 영향 범위 밖은 빠르게 건너뜀
		if x < rr.position.x or z < rr.position.y or x > rr.end.x or z > rr.end.y:
			continue
		h = _apply_site(s, x, z, h, core)
	return h


## 섬 지형 높이: 땅 모양 → 강 골짜기 → 도로(깎고 메움) → 강바닥은 다시 비움 → 건물 부지.
## near_rivers·near_roads = PathIndex.near 형식([[길 번호, 거리, t], …]).
func _island_height(x: float, z: float, near_rivers: Array, near_roads: Array, sites: Array) -> float:
	var h := _island_ground(x, z)
	if not near_rivers.is_empty():
		h = island.carve_rivers(h, near_rivers)
	var core := 0.0
	if not near_roads.is_empty():
		var d := INF
		for e: Array in near_roads:
			d = minf(d, e[1])
		var inner := roads.half_width + roads.shoulder
		if d < inner + roads.falloff:
			var rb := island.road_blend(near_roads)  # (길 높이, 땅이 받치는 정도: 다리는 0)
			var valley := h
			var fall := clampf(float(island.cfg["roads"]["falloff"][0]) + absf(rb.x - h) * 1.2, float(island.cfg["roads"]["falloff"][0]), roads.falloff)
			h = lerpf(h, rb.x, rb.y * (1.0 - smooth01((d - inner) / fall)))
			core = rb.y * (1.0 - smooth01((d - inner) / roads.protect))
			for e: Array in near_rivers:
				h = lerpf(h, minf(h, valley), island.river_core(island.rivers.lines[e[0]], e[1], e[2]))
	return _apply_sites(sites, x, z, h, core)


## 강·도로 없는 섬의 땅(잔물결 포함, 시작점은 평평하게).
func _island_ground(x: float, z: float) -> float:
	var h := island.shape(x, z)
	h += _detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"]) * clampf((h - island.sea) / 4.0, 0.25, 1.0)
	return _start_flat(x, z, h)


## 부지 하나를 적용: 여유 폭(m) 안은 부지 높이, 그 밖 falloff 폭에서 원래 높이로 이어진다.
func _apply_site(s: Dictionary, x: float, z: float, h: float, core: float) -> float:
	var d := _site_distance(s, x, z)
	var m: float = s["margin"] if s.has("margin") else float(bcfg["pad_margin"])
	var f: float = s["falloff"] if s.has("falloff") else float(bcfg["pad_falloff"])
	var out: float
	if d <= m:
		out = s["pad_h"]
	elif d >= m + f:
		return h
	else:
		out = lerpf(s["pad_h"], h, smooth01((d - m) / f))
	return lerpf(out, h, core)


static func smooth01(t: float) -> float:
	t = clampf(t, 0.0, 1.0)
	return t * t * (3.0 - 2.0 * t)


## 부지(회전한 사각형) 바깥까지의 수평 거리(안쪽이면 0).
func _site_distance(s: Dictionary, x: float, z: float) -> float:
	var c: Vector2 = s["center"]
	var cs: Vector2 = s["cs"]  # (cos yaw, sin yaw)
	var lh: Vector2 = s["lhalf"]
	var dx := x - c.x
	var dz := z - c.y
	# Basis(UP, yaw): 지역 X = (cos, -sin), 지역 Z = (sin, cos)
	var lx := dx * cs.x - dz * cs.y
	var lz := dx * cs.y + dz * cs.x
	var ex := maxf(absf(lx) - lh.x, 0.0)
	var ez := maxf(absf(lz) - lh.y, 0.0)
	return sqrt(ex * ex + ez * ez)


## 건물 부지를 고려하지 않은 원래 지형 높이.
func natural_height(x: float, z: float) -> float:
	if island != null:
		return island.carve_rivers(_island_ground(x, z), island.rivers.near(x, z))
	var hills := clampf(_ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3, 0.0, 1.0)
	var h := _height_noise.get_noise_2d(x, z) * float(cfg["height_amplitude"]) * (0.35 + hills)
	h += _detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"])
	return _start_flat(x, z, h)


## 도로 높이: 자연 지형에서 작은 굴곡(뒤 두 옥타브·잔물결)을 뺀 매끈한 면. 위치만의 함수라 교차로에서도 같다.
func road_height(x: float, z: float) -> float:
	if island != null:
		var near := island.roads.near(x, z)
		return island.road_blend(near).x if not near.is_empty() else natural_height(x, z)
	var hills := clampf(_ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3, 0.0, 1.0)
	var h := _road_noise.get_noise_2d(x, z) * ROAD_OCTAVE_SCALE * float(cfg["height_amplitude"]) * (0.35 + hills)
	return _start_flat(x, z, h)


## 도로 면의 법선(도로 높이 기울기).
func road_normal(x: float, z: float) -> Vector3:
	var e := 1.0
	var dx := (road_height(x + e, z) - road_height(x - e, z)) / (2.0 * e)
	var dz := (road_height(x, z + e) - road_height(x, z - e)) / (2.0 * e)
	return Vector3(-dx, 1.0, -dz).normalized()


func _start_flat(x: float, z: float, h: float) -> float:
	var d := Vector2(x, z).length()
	var flat_r := float(cfg["flat_radius"])
	var blend := float(cfg["flat_blend"])
	var t := clampf((d - flat_r) / blend, 0.0, 1.0)
	t = t * t * (3.0 - 2.0 * t)
	return lerpf(0.0, h, t)


func biome(x: float, z: float) -> String:
	if island != null:
		return "deadland" if blight_at(x, z) > 0.5 else _island_biome(x, z)
	var hills := _ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3
	if hills > 0.75:
		return "hills"
	return "forest" if _biome_noise.get_noise_2d(x, z) > 0.05 else "plains"


## 섬의 바이옴: 바닷가 → 평원·숲 → 산악 → 눈 덮인 봉우리(높이로 나누고 경계는 잡음으로 흔든다).
## 판 15부터는 여기에 기후 지역이 얹힌다: 같은 자리의 평원이 눈 지대에서는 설원, 마른 땅에서는 사막이 된다.
func _island_biome(x: float, z: float) -> String:
	var b := _plain_biome(x, z)
	if _climate.is_empty():
		return b
	var cl := climate(x, z)
	if cl.x > 0.5:
		return str(_climate["cold"]["biomes"][b])
	return str(_climate["dry"]["biomes"][b]) if cl.y > 0.5 else b


## 오염 지대를 뺀 바이옴. 마을과 시설 자리를 정할 때 쓴다(오염 지대는 그 자리들이 정해진 뒤에 생기므로).
func clean_biome(x: float, z: float) -> String:
	return _island_biome(x, z) if island != null else biome(x, z)


## 기후를 뺀 바이옴(판 14까지와 같은 값).
func _plain_biome(x: float, z: float) -> String:
	var h := island.coarse(x, z)
	if h < island.sea + 2.3:
		return "beach"
	var n := _biome_noise.get_noise_2d(x, z)
	if h > float(island.cfg["hills_line"]) + _detail_noise.get_noise_2d(x, z) * 5.0:
		return "snow" if h > float(island.cfg["snow_line"]) + n * 14.0 else "hills"
	return "forest" if n > 0.0 else "plains"


## 바이옴 b를 기후 지역이 없던 때의 다섯 갈래로 본 것(설원 → 평원, 침엽수림 → 숲 …). 지역과 상관없는 규칙이 쓴다.
func kin(b: String) -> String:
	return str(cfg["biomes"][b].get("like", b))


## 기후 (추운 정도, 마른 정도) 0~1. 북쪽이 눈 지대, dry_side 쪽 남쪽이 마른 땅이고 둘 사이에는 온화한 띠가 있다.
## 시작점 둘레는 언제나 (0, 0). 판 14까지는 어디나 (0, 0).
func climate(x: float, z: float) -> Vector2:
	if _climate.is_empty():
		return Vector2.ZERO
	var r := island.radius
	var wave := _biome_noise.get_noise_2d(x * 0.6 + 4000.0, z * 0.6)
	var ripple := _biome_noise.get_noise_2d(x * 3.0, z * 3.0 - 7000.0)
	var north := (island.center.y - z) / r + wave * 0.3 + ripple * 0.022
	var side := (x - island.center.x) * dry_side / r - wave * 0.13 + ripple * 0.022
	var c: Dictionary = _climate["cold"]
	var d: Dictionary = _climate["dry"]
	var cold := smooth01((north - float(c["line"])) / float(c["blend"]) + 0.5)
	var dry := smooth01((side - float(d["line"])) / float(d["blend"]) + 0.5) * smooth01((float(d["north_line"]) - north) / float(d["blend"]) + 0.5)
	return Vector2(cold, dry)


## 오염 지대들 [{id, name, center: Vector2, air, edge, land, land_edge}]. air = 공기가 나쁜 반지름, land = 땅이 병든 반지름, edge = 가장자리가 옅어지는 폭.
func toxic_zones() -> Array[Dictionary]:
	if _toxic_ready:
		return _toxic
	var all := facilities()
	_facility_mutex.lock()
	if not _toxic_ready:
		for f: Dictionary in all:
			if f["def"].has("toxic"):
				var t: Dictionary = f["def"]["toxic"]
				_toxic.append({"id": f["id"], "name": str(t["name"]), "center": FacilityGen.to_world(f, Vector2(t["at"][0], t["at"][1])),
					"air": float(t["air"][0]), "edge": float(t["air"][1]), "land": float(t["land"][0]), "land_edge": float(t["land"][1])})
		_toxic_ready = true
	_facility_mutex.unlock()
	return _toxic


## 공기가 독한 정도 0~1(정화탑이 도는지는 보지 않은 값. 지하인지는 부르는 쪽이 본다).
func toxic_at(x: float, z: float) -> float:
	return _zone_share(x, z, "air", "edge")


## 땅이 병든 정도 0~1: 공기보다 넓게 퍼져 있어, 숨이 막히기 전에 죽은 나무가 먼저 보인다.
func blight_at(x: float, z: float) -> float:
	return _zone_share(x, z, "land", "land_edge")


func _zone_share(x: float, z: float, key: String, edge: String) -> float:
	var out := 0.0
	for t: Dictionary in toxic_zones():
		var c: Vector2 = t["center"]
		var r: float = t[key]
		var d := Vector2(x - c.x, z - c.y).length()
		if d < r * 1.2:
			d += _biome_noise.get_noise_2d(x * 3.0 + 900.0, z * 3.0) * r * 0.2
			out = maxf(out, smooth01((r - d) / float(t[edge])))
	return out


func has_climate() -> bool:
	return not _climate.is_empty()


## 지도에 적을 지역 이름 [{name, pos}]: 그 지역에 드는 땅의 한가운데.
func zone_names() -> Array:
	var out: Array = []
	if _climate.is_empty():
		return out
	var sum := [Vector3.ZERO, Vector3.ZERO]
	var step := island.radius / 24.0
	for j in range(-24, 25):
		for i in range(-24, 25):
			var x := island.center.x + i * step
			var z := island.center.y + j * step
			if island.coarse(x, z) < island.sea + 1.0:
				continue
			var cl := climate(x, z)
			var k := 0 if cl.x > 0.5 else 1
			if cl[k] > 0.5:
				sum[k] += Vector3(x, 1.0, z)
	for k in 2:
		if sum[k].y > 0.0:
			out.append({"name": str(_climate["cold" if k == 0 else "dry"]["name"]), "pos": Vector2(sum[k].x, sum[k].z) / sum[k].y})
	return out


## 길 위에 쌓인 것: 아스팔트 색 c에 눈 지대의 눈과 마른 땅의 모래를 얹는다(가장자리일수록 많이). side = 길 가운데에서 가장자리까지 0~1.
func road_dust(x: float, z: float, c: Color, side: float) -> Color:
	if _climate.is_empty():
		return c
	var cl := climate(x, z)
	if cl.x <= 0.0 and cl.y <= 0.0:
		return c
	var n := _detail_noise.get_noise_2d(x * 2.1 + 300.0, z * 2.1) * 0.35
	var a := clampf(0.34 + 0.5 * side * side + n, 0.0, 0.9)
	return c.lerp(Color(0.80, 0.92, 1.0), a * cl.x).lerp(Color(0.66, 0.53, 0.37), a * 0.8 * cl.y)


## 땅 색의 바탕. 섬은 바이옴 사이를 매끈하게 섞는다(바이옴 판정은 그대로 뚜렷하게 나뉨).
func base_color(x: float, z: float) -> Color:
	var c := ground_point(x, z)[0]
	c.a = 1.0
	return c


## 땅 한 점의 [바탕 색(a = 1 - 갈라진 마른 땅 비중), 사진 재질 비중(숲 바닥, 모래, 흙자갈, 눈)].
## 나머지 비중은 풀밭이고, 비탈의 바위는 셰이더가 정한다.
func ground_point(x: float, z: float) -> Array[Color]:
	if island == null:
		var b := biome(x, z)
		return [_biome_colors[b], Color(1.0 if b == "forest" else 0.0, 0.0, 0.7 if b == "hills" else 0.0, 0.0)]
	var h := island.coarse(x, z)
	var n := _biome_noise.get_noise_2d(x, z)
	var j := _detail_noise.get_noise_2d(x, z)
	var wood := smooth01((n + j * 0.05 + 0.09) / 0.18)
	var shore := 1.0 - smooth01((h - island.sea - 1.9 + j * 0.8) / 1.1)
	# 평원은 마른 금빛 풀밭에 아직 푸른 자리가 섞인다
	var patch := smooth01((_detail_noise.get_noise_2d(x * 0.31 + 900.0, z * 0.31) + 0.02) / 0.5)
	var meadow: Color = _biome_colors["plains"].lerp(MEADOW_GREEN, patch * 0.55)
	var c: Color = meadow.lerp(_biome_colors["forest"], wood)
	c = c.lerp(_biome_colors["beach"], shore)
	var mix := Color(wood * (1.0 - shore), shore, 0.0, 0.0)
	var line := float(island.cfg["hills_line"]) + j * 5.0
	var high := 0.0
	var white := 0.0
	if h > line - 7.0:
		high = smooth01((h - line + 7.0) / 12.0)
		white = smooth01((h - float(island.cfg["snow_line"]) - n * 14.0 + 4.0 + j * 6.0) / 8.0)
		c = c.lerp(_biome_colors["hills"], high)
		c = c.lerp(_biome_colors["snow"], white)
		mix = mix.lerp(Color(0.0, 0.0, 0.8, 0.0), high).lerp(Color(0.0, 0.0, 0.0, 1.0), white)
	if _climate.is_empty():
		return [c, mix]
	var cl := climate(x, z)
	if cl.x > 0.0:
		var t := _cold_ground(wood * (1.0 - high), shore, patch)
		c = c.lerp(t[0], cl.x)
		mix = mix.lerp(t[1], cl.x)
	elif cl.y > 0.0:
		var t := _dry_ground(wood, shore, high, patch, j)
		c = c.lerp(t[0], cl.y)
		mix = mix.lerp(t[1], cl.y)
	var sick := blight_at(x, z)
	if sick > 0.0:
		var t := _dead_ground(shore, patch, j)
		c = c.lerp(t[0], sick)
		mix = mix.lerp(t[1], sick)
	return [c, mix]


## 오염된 땅: 풀이 말라 죽은 잿빛 흙에 누런 녹색 얼룩이 번지고, 군데군데 갈라져 있다.
func _dead_ground(shore: float, patch: float, j: float) -> Array[Color]:
	var stain := smooth01((patch + j * 0.2 - 0.35) / 0.3)
	var crack := smooth01((0.18 - patch + j * 0.15) / 0.16) * 0.42
	var c: Color = _biome_colors["deadland"].lerp(TOXIC_STAIN, stain * 0.6)
	c.a = 1.0 - crack
	return [c.lerp(_biome_colors["beach"].lerp(TOXIC_STAIN, 0.4), shore), Color(0.6 * (1.0 - crack), 0.0, 0.3 * (1.0 - crack), 0.0).lerp(Color(0.0, 1.0, 0.0, 0.0), shore)]


## 눈 지대의 땅: 어디나 눈이 덮고, 침엽수 밑과 물가에서는 군데군데 녹아 바닥이 드러난다.
func _cold_ground(wood: float, shore: float, patch: float) -> Array[Color]:
	var bare := wood * smooth01((patch - 0.35) / 0.5) * 0.75
	var c: Color = _biome_colors["snowfield"].lerp(_biome_colors["taiga"], bare)
	var mix := Color(bare, 0.0, 0.0, 1.0 - bare)
	var beach := shore * 0.7
	return [c.lerp(_biome_colors["beach"], beach), mix.lerp(Color(0.0, 1.0, 0.0, 0.0), beach)]


## 마른 땅: 모래벌판 사이로 갈라진 땅이 드러나고, 덤불 지대는 누런 풀이 섞이며, 산은 붉은 자갈과 바위다.
func _dry_ground(wood: float, shore: float, high: float, patch: float, j: float) -> Array[Color]:
	var crack := smooth01((patch + j * 0.12 - 0.42) / 0.22)
	var sand: Color = _biome_colors["desert"]
	sand.a = 1.0 - crack
	var c := sand.lerp(Color(CRACKED_EARTH, 0.0), crack * 0.6)
	c.a = 1.0 - crack
	var mix := Color(0.0, 1.0 - crack, 0.0, 0.0)
	var brush: Color = _biome_colors["scrub"]
	brush.a = 1.0 - 0.6 * crack
	c = c.lerp(brush, wood)
	mix = mix.lerp(Color(0.0, 0.0, 0.35 * (1.0 - crack), 0.0), wood)
	c = c.lerp(_biome_colors["palm_beach"], shore)
	mix = mix.lerp(Color(0.0, 1.0, 0.0, 0.0), shore)
	var red: Color = _biome_colors["badlands"]
	red.a = 0.75
	return [c.lerp(red, high), mix.lerp(Color(0.0, 0.0, 0.7, 0.0), high)]


func biome_name(id: String) -> String:
	return L.t(str(cfg["biomes"][id]["name"]))


## HUD에 보일 지역 이름: 시설 이름, 마을 안이면 "마을", 아니면 바이옴 이름.
func area_name(x: float, z: float) -> String:
	var f := facility_at(x, z)
	if not f.is_empty():
		return L.t(f["name"])
	var s := station_at(x, z)
	if not s.is_empty():
		return MetroMap.station_name(s)
	var p := place_at(x, z)
	if not p.is_empty():
		return L.t(p["name"])
	return L.t("마을") if in_town(x, z) else biome_name(biome(x, z))


## 경사(높이 변화량/거리). 0 = 평지.
func slope(x: float, z: float) -> float:
	var e := 1.0
	var dx := height(x + e, z) - height(x - e, z)
	var dz := height(x, z + e) - height(x, z - e)
	return Vector2(dx, dz).length() / (2.0 * e)


# ---------------------------------------------------------------- 물(월드 판 3)

const NO_WATER := -INF
## 이보다 깊은 물속은 좀비가 걸어 들어가지 않는다(길찾기에서 뺌, m)
const WADE_DEPTH := 0.9
## 눈 덮인 꼭대기가 해안보다 추운 정도(°C)
const MOUNTAIN_COLD_C := 15.0
## 이만큼(°C)보다 추운 곳에서는 비 대신 눈이 내린다
const SNOWFALL_C := 8.0


## 이 점의 수면 높이(강 또는 바다). 땅이 물 위로 나와 있어도 물가면 값이 있을 수 있으므로 깊이는 water_depth로 본다.
func water_level(x: float, z: float) -> float:
	if island == null:
		return NO_WATER
	return maxf(island.river_surface(x, z), island.sea if island.coarse(x, z) < island.sea + 8.0 else NO_WATER)


## 해안의 온화한 땅보다 추운 정도(°C 낮아지는 값, 섬만): 높은 산과 눈 지대. 둘이 겹치면 다 더하지는 않는다.
func cold_at(x: float, z: float) -> float:
	if island == null:
		return 0.0
	var high := smooth01((island.coarse(x, z) - 30.0) / 55.0) * MOUNTAIN_COLD_C
	if _climate.is_empty():
		return high
	var cl := climate(x, z)
	return high * (1.0 - 0.6 * cl.x) * (1.0 - 0.5 * cl.y) + float(_climate["cold"]["cold_c"]) * cl.x


## 마른 땅이라 온화한 곳보다 더운 정도(°C). dark = 어두운 정도(WorldTime.darkness): 낮에는 뜨겁고 밤에는 도리어 식는다.
func heat_at(x: float, z: float, dark: float) -> float:
	if _climate.is_empty():
		return 0.0
	var d: Dictionary = _climate["dry"]
	return climate(x, z).y * lerpf(float(d["day_heat_c"]), float(d["night_heat_c"]), dark)


## 비가 오는 날씨에 이곳에 내리는 것: "rain" 비 / "snow" 눈 / "dry" 마른 땅이라 내리지 않음(폭풍이면 모래바람).
func falls_as(x: float, z: float) -> String:
	if island == null:
		return "rain"
	if climate(x, z).y > 0.5:
		return "dry"
	return "snow" if cold_at(x, z) > SNOWFALL_C else "rain"


## 땅(강바닥·바닷속)에서 수면까지 깊이(m). 물이 없으면 0.
func water_depth(x: float, z: float) -> float:
	var w := water_level(x, z)
	return maxf(w - height(x, z), 0.0) if w > NO_WATER else 0.0


# ---------------------------------------------------------------- 캐시

func _cached(cache: Dictionary, key: Variant) -> Variant:
	_cache_mutex.lock()
	var v: Variant = cache.get(key)
	_cache_mutex.unlock()
	return v


func _store(cache: Dictionary, key: Variant, value: Variant) -> void:
	_cache_mutex.lock()
	if cache.size() > 8192:
		cache.clear()
	cache[key] = value
	_cache_mutex.unlock()


## 도로가 지형 높이에 영향을 주는 거리(도로 중심에서).
func road_reach() -> float:
	return roads.half_width + roads.shoulder + roads.falloff if roads != null else 0.0


## 격자 점마다 가장 가까운 도로까지 거리. X 도로 중심은 x(열)에만, Z 도로 중심은 z(행)에만 달려 있어
## 열·행마다 한 번씩만 계산한다(점마다 계산하면 청크 생성이 몇 배 느려짐).
func _grid_road_distances(near_roads: Array[Vector2i], origin: Vector3, cell: float, m: int, gw: int) -> PackedFloat64Array:
	var out := PackedFloat64Array()
	out.resize(gw * gw)
	out.fill(INF)
	for road in near_roads:
		var c := PackedFloat64Array()
		var inv := PackedFloat64Array()
		c.resize(gw)
		inv.resize(gw)
		for k in gw:
			var t := (origin.x if road.x == 0 else origin.z) + (k - m) * cell
			var sl := roads.slope_at(road, t)
			c[k] = roads.center(road, t)
			inv[k] = 1.0 / sqrt(1.0 + sl * sl)
		for j in gw:
			var z := origin.z + (j - m) * cell
			for i in gw:
				var x := origin.x + (i - m) * cell
				var d := absf(z - c[i]) * inv[i] if road.x == 0 else absf(x - c[j]) * inv[j]
				if d < out[j * gw + i]:
					out[j * gw + i] = d
	return out


## 섬 지형의 격자 값 {grid: 높이, clear: 풀이 자랄 수 있는지 재는 거리(도로 가운데 또는 물가에서), wet: 수면 높이}.
## 점마다 길 전체를 훑지 않고, 가까운 구간마다 둘레의 점만 갱신한다(값은 _height_ctx와 같다).
func _island_grid(origin: Vector3, cell: float, m: int, gw: int) -> Dictionary:
	var x0 := origin.x - m * cell
	var z0 := origin.z - m * cell
	var rect := Rect2(x0, z0, (gw - 1) * cell, (gw - 1) * cell)
	var near_rivers := _near_grid(island.rivers, rect, cell, gw)
	var near_roads := _near_grid(island.roads, rect, cell, gw, IslandMap.ROAD_BLEND_RANGE)
	var grid := PackedFloat32Array()
	var clear := PackedFloat64Array()
	var wet := PackedFloat32Array()
	grid.resize(gw * gw)
	clear.resize(gw * gw)
	wet.resize(gw * gw)
	var sea_here := island.coarse(rect.get_center().x, rect.get_center().y) < island.sea + 25.0
	var sites: Dictionary = {}  # 청크 -> 부지 목록(여유 칸은 이웃 청크의 부지를 쓴다)
	var none: Array = []
	for j in gw:
		var z := z0 + j * cell
		var cj := floori(z / chunk_size)
		for i in gw:
			var x := x0 + i * cell
			var ck := Vector2i(floori(x / chunk_size), cj)
			if not sites.has(ck):
				sites[ck] = chunk_ctx(ck.x, ck.y)["sites"]
			var k := j * gw + i
			var rv: Array = near_rivers.get(k, none)
			var rr: Array = near_roads.get(k, none)
			var h := _island_height(x, z, rv, rr, sites[ck])
			grid[k] = h
			var d := 999.0
			for e: Array in rr:
				d = minf(d, e[1])
			var w := NO_WATER
			for e: Array in rv:
				var l := island.rivers.lines[e[0]]
				var hw := l.value_at(l.half_w, e[2])
				if e[1] <= hw + 2.0:
					w = maxf(w, l.value_at(l.h, e[2]))
				d = minf(d, e[1] - hw - 1.2 + roads.half_width)
			if sea_here and h < island.sea + 0.6:
				w = maxf(w, island.sea)
			clear[k] = d
			wet[k] = w
	return {"grid": grid, "clear": clear, "wet": wet}


## 격자 점마다 가까운 길들 {점 번호: [[길 번호, 거리, t], …]}. PathIndex.near를 점마다 부른 것과 같은 값.
func _near_grid(index: PathIndex, rect: Rect2, cell: float, gw: int, limit := INF) -> Dictionary:
	var out: Dictionary = {}
	var reach := minf(index.reach, limit)
	var found := index.segments_in(rect.grow(reach))
	var order := found.keys()
	order.sort()
	for li: int in order:
		var pts := index.lines[li].pts
		var best := PackedFloat32Array()
		var best_t := PackedFloat32Array()
		best.resize(gw * gw)
		best.fill(reach * reach)
		best_t.resize(gw * gw)
		best_t.fill(-1.0)
		for s: int in found[li]:
			var a := pts[s]
			var b := pts[s + 1]
			var dx := b.x - a.x
			var dz := b.y - a.y
			var inv := 1.0 / (dx * dx + dz * dz)
			var i0 := maxi(ceili((minf(a.x, b.x) - reach - rect.position.x) / cell), 0)
			var i1 := mini(floori((maxf(a.x, b.x) + reach - rect.position.x) / cell), gw - 1)
			var j0 := maxi(ceili((minf(a.y, b.y) - reach - rect.position.y) / cell), 0)
			var j1 := mini(floori((maxf(a.y, b.y) + reach - rect.position.y) / cell), gw - 1)
			for j in range(j0, j1 + 1):
				var z := rect.position.y + j * cell
				var ez0 := (z - a.y) * dz
				for i in range(i0, i1 + 1):
					var x := rect.position.x + i * cell
					var u := clampf(((x - a.x) * dx + ez0) * inv, 0.0, 1.0)
					var ex := a.x + dx * u - x
					var ez := a.y + dz * u - z
					var d2 := ex * ex + ez * ez
					var k := j * gw + i
					if d2 < best[k]:
						best[k] = d2
						best_t[k] = (s + u) * PathLine.STEP
		for k in gw * gw:
			if best_t[k] >= 0.0:
				if not out.has(k):
					out[k] = []
				out[k].append([li, sqrt(best[k]), best_t[k]])
	return out


## 청크 높이에 영향을 주는 도로·부지 목록 {roads: Array[Vector2i], sites: Array}.
func chunk_ctx(cx: int, cz: int) -> Dictionary:
	var key := Vector2i(cx, cz)
	var cached: Variant = _cached(_ctx_cache, key)
	if cached != null:
		return cached
	var o := chunk_origin(cx, cz)
	var near_roads: Array[Vector2i] = []
	var sites: Array = []
	if roads != null:
		# 길찾기 여유 칸(청크 밖 NAV_MARGIN_CELLS칸)까지 영향을 주는 도로도 넣는다(build_chunk가 격자 전체에 이 목록을 씀)
		near_roads = roads.roads_near(o.x, o.z, o.x + chunk_size, o.z + chunk_size, road_reach() + NAV_MARGIN_CELLS * chunk_size / resolution + 1.0)
	var own := random_site(cx, cz)
	if not own.is_empty():
		sites.append(own)
	var rect := Rect2(o.x, o.z, chunk_size, chunk_size)
	for t: Dictionary in towns_near(rect):
		for lot: Dictionary in t["lots"]:
			if (lot["reach_rect"] as Rect2).intersects(rect):
				sites.append(lot)
	for f: Dictionary in facilities_near(rect) + places_near(rect):
		for s: Dictionary in f["sites"]:
			if (s["reach_rect"] as Rect2).intersects(rect):
				sites.append(s)
	sites.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return str(a["key"]) < str(b["key"]))
	var ctx := {"roads": near_roads, "sites": sites}
	_store(_ctx_cache, key, ctx)
	return ctx


# ---------------------------------------------------------------- 건물 부지

## 청크에 지을 건물 부지들(중심이 이 청크 안). 마을 밖 부지 하나 또는 마을 필지들.
## 부지 = {type, center(월드 XZ), lhalf(지역 반크기), cs(cos, sin), yaw, half(월드 축 반크기), pad_h, seed,
##         origin(청크 기준 위치), key, id_prefix(상자 저장 키 앞부분)}
func sites_for_chunk(cx: int, cz: int) -> Array:
	var out: Array = []
	var own := random_site(cx, cz)
	if not own.is_empty():
		out.append(own)
	var o := chunk_origin(cx, cz)
	for t: Dictionary in towns_near(Rect2(o.x, o.z, chunk_size, chunk_size)):
		for lot: Dictionary in t["lots"]:
			if not lot["yard"] and lot["cx"] == cx and lot["cz"] == cz:
				out.append(lot)
	return out


## 예전 방식(청크 하나에 부지 하나) 호환: 첫 부지 또는 {}.
func site_for_chunk(cx: int, cz: int) -> Dictionary:
	var s := sites_for_chunk(cx, cz)
	return s[0] if not s.is_empty() else {}


## 마을 밖 건물 부지(청크마다 0~1개, 영향 범위가 청크 안). 없으면 {}.
func random_site(cx: int, cz: int) -> Dictionary:
	var key := Vector2i(cx, cz)
	var cached: Variant = _cached(_site_cache, key)
	if cached != null:
		return cached
	var s := _compute_site(cx, cz)
	_store(_site_cache, key, s)
	return s


func _compute_site(cx: int, cz: int) -> Dictionary:
	if bcfg.is_empty():
		return {}
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, cx, cz, "site"])
	var origin := chunk_origin(cx, cz)
	var start: Dictionary = bcfg.get("start_site", {})
	var forced := not start.is_empty() and int(start["chunk"][0]) == cx and int(start["chunk"][1]) == cz
	var type := ""
	var b := biome(origin.x + chunk_size * 0.5, origin.z + chunk_size * 0.5)
	if forced:
		type = str(start["type"])
	else:
		var roll := rng.randf()
		if roll >= float(bcfg["chance_by_biome"].get(b, 0.0)):
			return {}
		type = pick_weighted(rng, bcfg["types_by_biome"].get(b, {}))
		if type.is_empty():
			return {}
	var tcfg: Dictionary = bcfg["types"][type]
	var quarter := int(start.get("yaw_quarter", 0)) if forced else rng.randi_range(0, 3)
	var lhalf := Vector2(float(tcfg["size"][0]), float(tcfg["size"][1])) * 0.5
	var half := lhalf if quarter % 2 == 0 else Vector2(lhalf.y, lhalf.x)
	var reach := float(bcfg["pad_margin"]) + float(bcfg["pad_falloff"]) + 1.0
	var center: Vector2
	if forced:
		center = Vector2(float(start["center"][0]), float(start["center"][1]))
	else:
		var lx := rng.randf_range(half.x + reach, chunk_size - half.x - reach)
		var lz := rng.randf_range(half.y + reach, chunk_size - half.y - reach)
		center = Vector2(origin.x + lx, origin.z + lz)
	# 너무 가파른 곳이면 짓지 않는다(깎는 높이가 커지면 절벽처럼 보임)
	var pad_h := natural_height(center.x, center.y)
	var lo := pad_h
	var hi := pad_h
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var hh := natural_height(center.x + sx * half.x, center.y + sz * half.y)
			lo = minf(lo, hh)
			hi = maxf(hi, hh)
	if not forced and hi - lo > float(bcfg["max_pad_range"]):
		return {}
	if island != null and not forced and (lo < island.sea + 1.5 or _river_near(Rect2(center - half, half * 2.0).grow(reach))):
		return {}
	var yaw := quarter * PI * 0.5
	var s := {
		"type": type, "cx": cx, "cz": cz,
		"center": center, "half": half, "lhalf": lhalf, "cs": Vector2(cos(yaw), sin(yaw)), "yaw": yaw,
		"pad_h": pad_h, "seed": rng.randi(),
		"origin": Vector3(center.x - origin.x, pad_h, center.y - origin.z),
		"key": "c%d_%d" % [cx, cz], "id_prefix": "c%d_%d_box" % [cx, cz],
		"reach_rect": Rect2(center - half, half * 2.0).grow(float(bcfg["pad_margin"]) + float(bcfg["pad_falloff"]) + 0.01),
	}
	# 도로·마을 자리에는 마을 밖 건물을 짓지 않는다(시작 집은 도로가 비껴가게 기준점을 잡았다)
	if roads != null and not forced:
		if not site_clear_of_roads(s, float(bcfg["pad_margin"])):
			return {}
		var area := Rect2(center - half, half * 2.0).grow(reach + float(bcfg["pad_falloff"]))
		for t: Dictionary in towns_near(area):
			if (t["bbox"] as Rect2).intersects(area):
				return {}
		if not facilities_near(area).is_empty() or not places_near(area).is_empty():
			return {}
	return s


## 물길이 사각형 안을 지나는지(가운데 선 기준 여유 12m).
func _river_near(rect: Rect2) -> bool:
	return not island.rivers.segments_in(rect.grow(12.0)).is_empty()


## 부지 사각형(여유 폭 포함)이 모든 도로의 보호 폭 밖인지(모서리·변 가운데·중심 9곳).
func site_clear_of_roads(s: Dictionary, margin: float) -> bool:
	var pts := rect_points(s, margin)
	var c: Vector2 = s["center"]
	var r := (s["half"] as Vector2).length() + margin
	var near_roads := roads.roads_near(c.x - r, c.y - r, c.x + r, c.y + r, roads.half_width + roads.shoulder + roads.protect + 1.0)
	var need := roads.half_width + roads.shoulder + roads.protect
	for p in pts:
		for road in near_roads:
			if roads.distance(road, p.x, p.y) < need - 0.01:
				return false
	return true


## 회전한 부지 사각형(margin만큼 넓힘)의 모서리 4·변 가운데 4·중심(월드 XZ).
func rect_points(s: Dictionary, margin: float) -> PackedVector2Array:
	var c: Vector2 = s["center"]
	var cs: Vector2 = s["cs"]
	var lh: Vector2 = s["lhalf"] + Vector2(margin, margin)
	var ax := Vector2(cs.x, -cs.y)  # 지역 X
	var az := Vector2(cs.y, cs.x)  # 지역 Z
	var out := PackedVector2Array()
	for i: float in [-1.0, 0.0, 1.0]:
		for j: float in [-1.0, 0.0, 1.0]:
			out.append(c + ax * (i * lh.x) + az * (j * lh.y))
	return out


static func pick_weighted(rng: RandomNumberGenerator, weights: Dictionary) -> String:
	var total := 0.0
	for t: String in weights:
		total += float(weights[t])
	if total <= 0.0:
		return ""
	var pick := rng.randf() * total
	for t: String in weights:
		pick -= float(weights[t])
		if pick <= 0.0:
			return t
	return str(weights.keys()[-1])


# ---------------------------------------------------------------- 마을

## rect(월드 XZ)와 겹치는 마을들(도로를 따라 칸마다 하나까지, TownGen이 계산).
func towns_near(rect: Rect2) -> Array:
	var out: Array = []
	if roads == null or not cfg["roads"].has("town"):
		return out
	if island != null:
		for t: Dictionary in all_towns():
			if (t["bbox"] as Rect2).intersects(rect):
				out.append(t)
		return out
	var tc: Dictionary = cfg["roads"]["town"]
	var cell := float(tc["cell"])
	var reach := float(tc["half_length"]) + 80.0
	for road in roads.roads_near(rect.position.x, rect.position.y, rect.end.x, rect.end.y, TownGen.TOWN_DEPTH):
		var t0 := (rect.position.x if road.x == 0 else rect.position.y) - reach
		var t1 := (rect.end.x if road.x == 0 else rect.end.y) + reach
		for c in range(floori(t0 / cell), floori(t1 / cell) + 1):
			var t := town(road, c)
			if not t.is_empty() and (t["bbox"] as Rect2).intersects(rect):
				out.append(t)
	return out


## 시작 집에서 가장 가까운 첫 마을(도로가 없는 판 1이면 {}).
func first_town() -> Dictionary:
	var f := roads.first_town() if roads != null else []
	return town(f[0], roads.town_cell(f[0], f[1])) if not f.is_empty() else {}


## 섬에서 마을과 마을 사이 최소 거리(m, 차지하는 사각형 사이)
const TOWN_GAP := 120.0


## 섬의 마을 전부(판 3). 처음 부를 때 한 번만 계산한다.
func all_towns() -> Array:
	_town_mutex.lock()
	if not _towns_ready:
		for li in island.roads.lines.size():
			var road := Vector2i(IslandRoads.AXIS, li)
			for c in (roads as IslandRoads).town_cell_count(road):
				var t := town(road, c)
				if not t.is_empty() and not _towns.any(func(o: Dictionary) -> bool: return (o["bbox"] as Rect2).grow(TOWN_GAP).intersects(t["bbox"])):
					_towns.append(t)
		_towns_ready = true
	_town_mutex.unlock()
	return _towns


## 섬의 큰 시설 전부(판 4부터). 처음 부를 때 한 번만 계산한다.
func facilities() -> Array:
	if island == null or world_version < 4:
		return []
	_facility_mutex.lock()
	if not _facilities_ready:
		_facilities = FacilityGen.compute_all(self, DataFiles.load_dict(FacilityGen.DATA_PATH))
		_facilities_ready = true
	_facility_mutex.unlock()
	return _facilities


## 작은 볼거리 전부(판 12부터, 형식은 시설과 같음). 처음 부를 때 한 번만 계산한다.
func places() -> Array:
	if island == null or world_version < 12:
		return []
	_place_mutex.lock()
	if not _places_ready:
		_places = PlaceGen.compute_all(self)
		_caves = _places.filter(CaveGen.is_cave)
		_places_ready = true
	_place_mutex.unlock()
	return _places


## 동굴 전부(판 14부터). 지하인지 묻는 일이 잦아 따로 모아 둔다.
func caves() -> Array:
	if world_version < 14 or places().is_empty():
		return []
	return _caves


## 이 점이 든 동굴(없으면 {}).
func cave_at(p: Vector3) -> Dictionary:
	return CaveGen.space_at(self, p).get("facility", {})


## rect(월드 XZ)에 땅 모양이 영향을 주는 볼거리들.
func places_near(rect: Rect2) -> Array:
	return places().filter(func(f: Dictionary) -> bool: return (f["reach_rect"] as Rect2).intersects(rect))


## 이 점이 들어 있는 볼거리(없으면 {}).
func place_at(x: float, z: float, grow := 0.0) -> Dictionary:
	for f: Dictionary in places():
		var p := FacilityGen.to_local(f, Vector2(x, z)).abs() - Vector2(grow, grow)
		if p.x <= f["lhalf"].x and p.y <= f["lhalf"].y:
			return f
	return {}


## 지하철 노선(판 7부터, 없으면 null). 처음 부를 때 한 번만 계산한다.
func metro() -> MetroMap:
	if world_version < 7 or island == null:
		return null
	_metro_mutex.lock()
	if not _metro_ready:
		_metro = MetroMap.compute(self)
		_metro_ready = true
	_metro_mutex.unlock()
	return _metro


## 지하철역 전부(시설과 같은 형식).
func metro_stations() -> Array:
	var m := metro()
	return m.stations if m != null else []


## rect에 걸친, 건물 조각이나 땅 구멍이 있는 곳들(시설 + 볼거리 + 지하철역).
func built_sites_near(rect: Rect2) -> Array:
	return facilities_near(rect) + places_near(rect) + metro_stations().filter(func(s: Dictionary) -> bool: return (s["reach_rect"] as Rect2).intersects(rect))


## id로 시설 또는 역 찾기(없으면 {}).
func built_site(id: String) -> Dictionary:
	for f: Dictionary in facilities() + metro_stations() + places():
		if f["id"] == id:
			return f
	return {}


## rect(월드 XZ)에 땅 모양이 영향을 주는 시설들.
func facilities_near(rect: Rect2) -> Array:
	return facilities().filter(func(f: Dictionary) -> bool: return (f["reach_rect"] as Rect2).intersects(rect))


## 다리 상판 위(또는 바로 위 허공)인가. 아래로 물이 흘러도 여기서는 물에 잠기지 않는다.
func on_bridge(p: Vector3) -> bool:
	var rn := roads as IslandRoads
	if rn == null:
		return false
	for r: Vector2i in rn.roads_near(p.x, p.z, p.x, p.z, rn.half_width + 0.5):
		var t := rn.t_at(r, p.x, p.z)
		if rn.is_bridge(r, t) and p.y > rn.line(r).height_at(t) - 1.0:
			return true
	return false


## 이 점이 들어 있는 시설(담장 안 땅). grow만큼 넓혀 볼 수 있다. 없으면 {}.
func facility_at(x: float, z: float, grow := 0.0) -> Dictionary:
	for f: Dictionary in facilities():
		var p := FacilityGen.to_local(f, Vector2(x, z)).abs() - Vector2(grow, grow)
		if p.x <= f["lhalf"].x and p.y <= f["lhalf"].y:
			return f
	return {}


## 이 점에 있는 지하철역 입구(없으면 {}).
func station_at(x: float, z: float, grow := 0.0) -> Dictionary:
	var half: Array = MetroMap.cfg()["station"]["half"]
	for s: Dictionary in metro_stations():
		var p := FacilityGen.to_local(s, Vector2(x, z)).abs()
		if p.x <= float(half[0]) + grow and p.y <= float(half[1]) + grow:
			return s
	return {}


## 지하철(역의 지하·터널·옆방) 안인지.
func in_metro(p: Vector3) -> bool:
	if metro() == null:
		return false
	var space := basement_at(p)
	return not space.is_empty() and (space.has("metro") or (space["facility"] as Dictionary).has("metro"))


## 이 점이 든 지하 공간(없으면 {}, 형식은 Underground.at). 지하에서는 땅 높이·수면이 뜻이 없다.
func basement_at(p: Vector3) -> Dictionary:
	return Underground.at(self, p)


## 도로 road의 cell번째 칸의 마을(없으면 {}).
func town(road: Vector2i, cell: int) -> Dictionary:
	var key := Vector3i(road.x, road.y, cell)
	var cached: Variant = _cached(_town_cache, key)
	if cached != null:
		return cached
	var t := TownGen.compute(self, road, cell)
	_store(_town_cache, key, t)
	return t


## 마을 안(필지가 있는 도로 구간, 도로에서 마을 깊이 안)인지.
func in_town(x: float, z: float) -> bool:
	for t: Dictionary in towns_near(Rect2(x, z, 0.0, 0.0)):
		var road: Vector2i = t["road"]
		var tt := roads.t_at(road, x, z)
		if tt >= float(t["t0"]) and tt <= float(t["t1"]) and roads.distance(road, x, z) <= TownGen.TOWN_DEPTH:
			return true
	return false


func chunk_origin(cx: int, cz: int) -> Vector3:
	return Vector3(cx * chunk_size, 0.0, cz * chunk_size)


func chunk_of_xz(p: Vector2) -> Vector2i:
	return Vector2i(floori(p.x / chunk_size), floori(p.y / chunk_size))


func chunk_of(pos: Vector3) -> Vector2i:
	return Vector2i(floori(pos.x / chunk_size), floori(pos.z / chunk_size))


# ---------------------------------------------------------------- 청크

## 청크 데이터 생성: 각진(flat-shaded) 메시용 삼각형 정점·색, 충돌 면, 자원·건물·도로·차량·소품.
## 모든 좌표는 청크 원점 기준 지역 좌표.
func build_chunk(cx: int, cz: int) -> Dictionary:
	var origin := chunk_origin(cx, cz)
	var n := resolution
	var cell := chunk_size / n
	var ctx := chunk_ctx(cx, cz)
	# 경계 여유(m칸)까지 포함한 높이 격자를 한 번만 계산해 메시와 길찾기 면에 같이 쓴다.
	var m := NAV_MARGIN_CELLS
	var gw := n + 2 * m + 1
	var grid := PackedFloat32Array()
	grid.resize(gw * gw)
	var near_roads: Array[Vector2i] = ctx["roads"]
	var rd := PackedFloat64Array()
	var wet := PackedFloat32Array()  # 판 3: 격자 점의 수면 높이(물이 없으면 -INF)
	if island != null:
		var ig := _island_grid(origin, cell, m, gw)
		grid = ig["grid"]
		rd = ig["clear"]
		wet = ig["wet"]
	elif not near_roads.is_empty():
		rd = _grid_road_distances(near_roads, origin, cell, m, gw)
	for j in (gw if island == null else 0):
		for i in gw:
			var x := origin.x + (i - m) * cell
			var z := origin.z + (j - m) * cell
			var inside := i >= m and i <= n + m and j >= m and j <= n + m
			var pctx := ctx if inside else chunk_ctx(floori(x / chunk_size), floori(z / chunk_size))
			grid[j * gw + i] = _height_d(x, z, pctx, rd[j * gw + i] if not rd.is_empty() else INF)
	var hs := PackedFloat32Array()
	hs.resize((n + 1) * (n + 1))
	for j in n + 1:
		for i in n + 1:
			hs[j * (n + 1) + i] = grid[(j + m) * gw + (i + m)]
	var skin := _ground_skin(ctx["sites"], origin, grid, gw, cell, m, wet)
	var pts: PackedVector3Array = skin["points"]
	var pn: PackedVector3Array = skin["normals"]
	var pc: PackedColorArray = skin["colors"]
	var pm: PackedColorArray = skin["mix"]
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var mix := PackedColorArray()
	verts.resize(n * n * 6)
	normals.resize(n * n * 6)
	colors.resize(n * n * 6)
	mix.resize(n * n * 6)
	var k := 0
	var steepest := 0.0  # 가장 가파른 삼각형의 기울기(높이 ÷ 거리)
	for j in n:
		for i in n:
			var p00 := j * (n + 1) + i
			var p11 := p00 + n + 2
			var ex := hs[p00 + 1] - hs[p00]
			var ez := hs[p11] - hs[p00 + 1]
			var fx := hs[p11] - hs[p11 - 1]
			var fz := hs[p11 - 1] - hs[p00]
			steepest = maxf(steepest, maxf(ex * ex + ez * ez, fx * fx + fz * fz))
			# Godot 앞면은 시계 방향. (p00, p10, p11)은 위에서 볼 때 시계 방향이다.
			for v: int in [p00, p00 + 1, p11, p00, p11, p00 + n + 1]:
				verts[k] = pts[v]
				normals[k] = pn[v]
				colors[k] = pc[v]
				mix[k] = pm[v]
				k += 1
	steepest = sqrt(steepest) / cell
	var shared := {"points": pts, "normals": pn, "colors": pc, "mix": pm, "n": n}
	var nav_faces := _nav_faces_from_grid(grid, gw, cell, m, wet)
	for f: Dictionary in built_sites_near(Rect2(origin.x - 6.0, origin.z - 6.0, chunk_size + 12.0, chunk_size + 12.0)):
		if not (f["under"] as Dictionary).is_empty():  # 지하로 내려가는 구멍
			var opened := Underground.cut(f, origin, verts, normals, colors, mix)
			verts = opened["verts"]
			normals = opened["normals"]
			colors = opened["colors"]
			mix = opened["mix"]
			shared = {}
			steepest = INF
			nav_faces = Underground.cut(f, origin, nav_faces)["verts"]
	var buildings: Array = []
	for s: Dictionary in sites_for_chunk(cx, cz):
		buildings.append(BuildingGen.build(s, bcfg["types"][s["type"]], str(s["id_prefix"]), climate(s["center"].x, s["center"].y).x > 0.5))
	var road := RoadMesh.build(self, cx, cz, ctx["roads"]) if roads != null else {}
	var extras := TownGen.chunk_extras(self, cx, cz) if roads != null else {"vehicles": [], "props": [], "survivors": []}
	var facility := FacilityGen.chunk_parts(self, cx, cz)
	buildings.append_array(facility["buildings"])
	extras["vehicles"].append_array(facility["vehicles"])
	extras["props"].append_array(facility["props"])
	extras["survivors"].append_array(facility["survivors"])
	var objects := _place_objects(cx, cz, ctx)
	if world_version >= 12:
		var busy := PackedVector2Array()
		for e: Dictionary in extras["vehicles"] + extras["props"]:
			busy.append(Vector2(e["xform"].origin.x, e["xform"].origin.z))
		for e: Dictionary in extras["survivors"]:
			busy.append(Vector2(e["pos"].x, e["pos"].z))
		for e: Transform3D in extras.get("pumps", []):
			busy.append(Vector2(e.origin.x, e.origin.z))
		objects.append_array(PlaceGen.chunk_objects(self, cx, cz, busy))
	return {
		"cx": cx, "cz": cz,
		"verts": verts, "normals": normals, "colors": colors, "mix": mix,
		"shared": shared,  # 같은 땅을 점을 나눠 쓰는 격자로(그리기용, 땅에 구멍이 났으면 빔)
		"steepest": steepest,
		"nav_faces": nav_faces,
		"nav_edge": _town_nav_edge(cx, cz) + facility["nav"],
		"objects": objects,
		"building": buildings[0] if not buildings.is_empty() else {},
		"buildings": buildings,
		"road": road,
		"vehicles": extras["vehicles"],
		"props": extras["props"],
		"survivors": extras["survivors"],
		"pumps": extras.get("pumps", []),
		"water": WaterMesh.build(self, cx, cz, hs) if island != null else {},
		# 풀은 플레이어 가까운 청크만 나중에 따로 만든다(ChunkManager 풀 작업) → 그때 쓸 높이·도로 거리 격자
		"grass_src": {"hs": hs, "rd": rd, "n": n, "cell": cell, "gw": gw, "m": m, "sites": ctx["sites"]},
	}


const NAV_MARGIN_CELLS := 3


## 이웃 청크가 맡은 마을 건물이 이 청크로 넘어온 벽(길찾기 면, 청크 기준). 없으면 경계에서 벽을 뚫는 길이 생긴다.
func _town_nav_edge(cx: int, cz: int) -> PackedVector3Array:
	var out := PackedVector3Array()
	if roads == null:
		return out
	var o := chunk_origin(cx, cz)
	var rect := Rect2(o.x, o.z, chunk_size, chunk_size).grow(FacilityGen.NAV_EDGE)
	for t: Dictionary in towns_near(rect):
		for lot: Dictionary in t["lots"]:
			if lot["yard"] or (lot["cx"] == cx and lot["cz"] == cz):
				continue
			var half: Vector2 = lot["half"]
			if Rect2((lot["center"] as Vector2) - half, half * 2.0).intersects(rect):
				var b := BuildingGen.build(lot, bcfg["types"][lot["type"]], str(lot["id_prefix"]))
				var c := (b["xform"] as Transform3D).translated(chunk_origin(lot["cx"], lot["cz"]) - o)
				out.append_array(c * (b["nav_faces"] as PackedVector3Array))
	return out


## 길찾기 굽기용 면: 청크보다 m칸 넓게 만들어 경계에서 길이 끊기지 않게 한다.
## wet(격자 점의 수면 높이)이 있으면 깊은 물속 면은 뺀다 → 좀비가 물속으로 걸어 들어가지 않는다.
func _nav_faces_from_grid(grid: PackedFloat32Array, gw: int, cell: float, m: int, wet := PackedFloat32Array()) -> PackedVector3Array:
	var faces := PackedVector3Array()
	faces.resize((gw - 1) * (gw - 1) * 6)
	var k := 0
	for j in gw - 1:
		for i in gw - 1:
			if not wet.is_empty():
				var deep := false
				for q: int in [j * gw + i, j * gw + i + 1, (j + 1) * gw + i, (j + 1) * gw + i + 1]:
					deep = deep or wet[q] - grid[q] > WADE_DEPTH
				if deep:
					continue
			var x0 := (i - m) * cell
			var z0 := (j - m) * cell
			var p00 := Vector3(x0, grid[j * gw + i], z0)
			var p10 := Vector3(x0 + cell, grid[j * gw + i + 1], z0)
			var p01 := Vector3(x0, grid[(j + 1) * gw + i], z0 + cell)
			var p11 := Vector3(x0 + cell, grid[(j + 1) * gw + i + 1], z0 + cell)
			faces[k] = p00
			faces[k + 1] = p10
			faces[k + 2] = p11
			faces[k + 3] = p00
			faces[k + 4] = p11
			faces[k + 5] = p01
			k += 6
	faces.resize(k)
	return faces


## 지면 격자 점((n+1)²)마다 위치·매끈한 법선·색·재질 비중. 이웃 청크와 같은 값이라 경계가 이어진다.
func _ground_skin(sites: Array, origin: Vector3, grid: PackedFloat32Array, gw: int, cell: float, m: int, wet: PackedFloat32Array) -> Dictionary:
	var n := gw - 2 * m - 1
	var points := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var mix := PackedColorArray()
	var total := (n + 1) * (n + 1)
	points.resize(total)
	normals.resize(total)
	colors.resize(total)
	mix.resize(total)
	var painted := sites.filter(func(s: Dictionary) -> bool: return s.has("ground"))
	for j in n + 1:
		for i in n + 1:
			var k := j * (n + 1) + i
			var g := (j + m) * gw + i + m
			var y := grid[g]
			var x := origin.x + i * cell
			var z := origin.z + j * cell
			points[k] = Vector3(i * cell, y, j * cell)
			var nrm := Vector3(grid[g - 1] - grid[g + 1], 2.0 * cell, grid[g - gw] - grid[g + gw]).normalized()
			normals[k] = nrm
			var gp := ground_point(x, z)
			var c := gp[0]
			var w := gp[1]
			if nrm.y < 0.8:
				c = c.lerp(Color(ROCK_TINT, c.a), 0.35)
			# 높이와 작은 잡음으로 약간의 명암
			var v := 1.0 + clampf(y / 40.0, -0.15, 0.15) + _detail_noise.get_noise_2d(x * 3.1, z * 3.1) * 0.09
			c = Color(c.r * v, c.g * v, c.b * v, c.a)
			if not wet.is_empty() and wet[g] != NO_WATER and y < wet[g] + 0.6:
				# 물가와 물 밑: 강은 자갈, 바다는 이미 칠해진 모래
				var under := clampf((wet[g] - y) / 4.0, 0.0, 1.0)
				var wetness := smooth01((wet[g] + 0.6 - y) / 0.5)
				if wet[g] > island.sea + 0.05:
					c = c.lerp(RIVER_BED, wetness)
					w = w.lerp(Color(0.0, 0.0, 1.0, 0.0), wetness)
				c = c.lerp(DEEP_BED, under * 0.7)
				if wet[g] > island.sea + 0.05:
					c.a = lerpf(c.a, 1.0, wetness)
			for s: Dictionary in painted:
				# 시설 땅은 다져진 자갈 색으로(풀이 나는 얼룩은 원래 색에 가깝게)
				var d := _site_distance(s, x, z)
				if d > 5.0:
					continue
				var fn := facility_noise(x, z)
				var a := (1.0 - smooth01(d / 5.0)) * clampf(0.92 - maxf(fn - FacilityGen.GRASS_NOISE + 0.06, 0.0) * 4.0, 0.25, 0.92)
				c = c.lerp(Color((s["ground"] as Color) * (1.0 + fn * 0.16), 1.0), a)
				w = w.lerp(Color(0.0, 0.0, 1.0, 0.0), a)
			colors[k] = c
			mix[k] = w
	return {"points": points, "normals": normals, "colors": colors, "mix": mix}


func facility_noise(x: float, z: float) -> float:
	return _detail_noise.get_noise_2d(x * 2.3 + 500.0, z * 2.3)


## 섬의 산은 가팔라서 바위·광맥은 이 기울기까지 놓는다
const ROCK_MAX_SLOPE := 0.85
## 광맥이 다른 자원과 떨어지는 최소 거리(m)
const ORE_SPACING := 2.6


## 마른 땅의 강가(오아시스)나 바닷가인지.
func _near_water(x: float, z: float) -> bool:
	return not island.rivers.near(x, z).is_empty() or island.coarse(x, z) < island.sea + 4.5


static func _near_any(objects: Array, at: Vector2, dist: float) -> bool:
	for o: Dictionary in objects:
		var p: Vector3 = o["pos"]
		if Vector2(p.x, p.z).distance_to(at) < dist:
			return true
	return false


## 바이옴 밀도에 따라 자원 배치. id는 청크 좌표와 순번으로 고정(저장 키).
## 건물 부지·도로 둘레는 비워 둔다.
func _place_objects(cx: int, cz: int, ctx: Dictionary) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, cx, cz])
	var origin := chunk_origin(cx, cz)
	var center_biome := biome(origin.x + chunk_size * 0.5, origin.z + chunk_size * 0.5)
	var dens: Dictionary = cfg["biomes"][center_biome]["density"]
	var out: Array = []
	var max_slope := float(cfg["max_slope_for_objects"])
	var near_roads: Array[Vector2i] = ctx["roads"]
	var road_clear := 0.0
	if roads != null:
		road_clear = roads.half_width + roads.shoulder + roads.falloff * 0.6
	var idx := 0
	# 새 종류는 맨 뒤에 더한다(앞쪽 난수 순서가 그대로라 예전 저장의 나무·바위 자리와 id가 바뀌지 않음)
	for kind: String in ["tree", "rock", "bush", "scrap", "iron", "sulfur", "tree_snow", "palm", "dead_tree", "cactus", "dry_bush"]:
		var ore := kind in ["iron", "sulfur"]
		var count := int(dens.get(kind, 0))
		if ore:  # 드문 것은 소수 밀도(0.3 = 청크 셋에 하나꼴)
			count += 1 if rng.randf() < fposmod(float(dens.get(kind, 0.0)), 1.0) else 0
		for t in count:
			var lx := rng.randf_range(1.0, chunk_size - 1.0)
			var lz := rng.randf_range(1.0, chunk_size - 1.0)
			var wx := origin.x + lx
			var wz := origin.z + lz
			idx += 1
			if Vector2(wx, wz).length() < float(cfg["flat_radius"]) * 0.6:
				continue  # 시작 지점 근처는 비워 둔다
			if slope(wx, wz) > (max_slope if island == null or not kind in ["rock", "iron", "sulfur"] else ROCK_MAX_SLOPE):
				continue
			if island != null and _height_ctx(wx, wz, ctx) < water_level(wx, wz) + 0.25:
				continue  # 물속·물가
			var blocked := false
			for s: Dictionary in ctx["sites"]:
				if _site_distance(s, wx, wz) < float(bcfg["pad_margin"]) + 2.0:
					blocked = true  # 건물·마당 주변은 비워 둔다
					break
			if blocked:
				continue
			if not near_roads.is_empty() and roads.nearest(near_roads, wx, wz)["d"] < road_clear:
				continue  # 도로와 길가 비탈
			# 섞인 바이옴 경계에서는 그 위치의 바이옴 밀도로 한 번 더 거른다
			var local_b := biome(wx, wz)
			if local_b != center_biome:
				var ld := float(cfg["biomes"][local_b]["density"].get(kind, 0))
				if rng.randf() * maxf(1.0, count) > ld:
					continue
			if kind == "palm" and local_b != "palm_beach" and not _near_water(wx, wz):
				continue  # 야자수는 바닷가와 강가에만
			if ore and _near_any(out, Vector2(lx, lz), ORE_SPACING):
				continue
			out.append({
				"id": "c%d_%d_%s%d" % [cx, cz, kind, idx],
				"kind": kind,
				"pos": Vector3(lx, _height_ctx(wx, wz, ctx) - 0.05, lz),
				"yaw": rng.randf() * TAU,
				"scale": rng.randf_range(0.85, 1.25),
			})
	return out
