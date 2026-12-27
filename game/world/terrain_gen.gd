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
const LATEST_WORLD := 19

var cfg: Dictionary
var seed_value: int
var chunk_size: float
var resolution: int
var world_version := LATEST_WORLD
## 도로망(월드 판 1이면 null)
var roads: RoadNet = null
## 섬 설계도(월드 판 3부터, 아니면 null)
var island: IslandMap = null
var _height_noise := FastNoiseLite.new()
var _road_noise := FastNoiseLite.new()  # 자연 지형의 큰 굴곡(앞 두 옥타브)만: 도로 높이
var detail_noise := FastNoiseLite.new()
var biome_noise := FastNoiseLite.new()
var _ridge_noise := FastNoiseLite.new()
## 기후 지역 설정(판 15부터, 아니면 빈 사전)과 마른 땅이 있는 쪽(1 = 동쪽, -1 = 서쪽)
var climate_cfg: Dictionary = {}
## 판 17: 오염 지대들(시설 자료의 "toxic"). 시설 자리를 정한 뒤에야 알 수 있어 처음 쓸 때 한 번 모은다.
var _toxic: Array[Dictionary] = []
var _toxic_ready := false
var _toxic_mutex := Mutex.new()
var dry_side := 1.0
var biome_colors: Dictionary = {}  # 생물 군계 -> 땅 색
var atlas := SiteMap.new(self)  ## 마을·시설·볼거리·건물 부지의 자리
## 건물 부지 설정(data/buildings.json)
var bcfg: Dictionary
var _ctx_cache: Dictionary = {}  # Vector2i -> {roads, sites}(그 청크 높이에 영향을 주는 것들)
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
	detail_noise.seed = seed_value + 1
	detail_noise.frequency = float(cfg["detail_frequency"])
	biome_noise.seed = seed_value + 2
	biome_noise.frequency = 0.0025
	_ridge_noise.seed = seed_value + 3
	_ridge_noise.frequency = 0.002
	for b: String in cfg["biomes"]:
		biome_colors[b] = Color.from_string(str(cfg["biomes"][b]["color"]), Color.GRAY)
	if world_version >= 3:
		island = IslandMap.shared(island_cfg(cfg, world_version), seed_value)
		roads = IslandRoads.new(cfg["roads"], island)
		var cc: Dictionary = cfg.get("climate", {})
		if world_version >= int(cc.get("since_world", 1 << 30)):
			climate_cfg = cc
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
	return height_ctx(x, z, chunk_ctx(floori(x / chunk_size), floori(z / chunk_size)))


func height_ctx(x: float, z: float, ctx: Dictionary) -> float:
	var near_roads: Array[Vector2i] = ctx["roads"]
	if island != null:
		return island_height(x, z, island.rivers.near(x, z), island.roads.near(x, z) if not near_roads.is_empty() else [], ctx["sites"])
	var d := INF
	if not near_roads.is_empty():
		d = roads.nearest(near_roads, x, z)["d"]
	return height_d(x, z, ctx, d)


## d = 가장 가까운 도로 중심까지 거리(미리 계산한 값, 도로가 없으면 INF).
func height_d(x: float, z: float, ctx: Dictionary, d: float) -> float:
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
func island_height(x: float, z: float, near_rivers: Array, near_roads: Array, sites: Array) -> float:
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
	h += detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"]) * clampf((h - island.sea) / 4.0, 0.25, 1.0)
	return _start_flat(x, z, h)


## 부지 하나를 적용: 여유 폭(m) 안은 부지 높이, 그 밖 falloff 폭에서 원래 높이로 이어진다.
func _apply_site(s: Dictionary, x: float, z: float, h: float, core: float) -> float:
	var d := site_distance(s, x, z)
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
func site_distance(s: Dictionary, x: float, z: float) -> float:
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
	h += detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"])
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
	return "forest" if biome_noise.get_noise_2d(x, z) > 0.05 else "plains"


## 섬의 바이옴: 바닷가 → 평원·숲 → 산악 → 눈 덮인 봉우리(높이로 나누고 경계는 잡음으로 흔든다).
## 판 15부터는 여기에 기후 지역이 얹힌다: 같은 자리의 평원이 눈 지대에서는 설원, 마른 땅에서는 사막이 된다.
func _island_biome(x: float, z: float) -> String:
	var b := _plain_biome(x, z)
	if climate_cfg.is_empty():
		return b
	var cl := climate(x, z)
	if cl.x > 0.5:
		return str(climate_cfg["cold"]["biomes"][b])
	return str(climate_cfg["dry"]["biomes"][b]) if cl.y > 0.5 else b


## 오염 지대를 뺀 바이옴. 마을과 시설 자리를 정할 때 쓴다(오염 지대는 그 자리들이 정해진 뒤에 생기므로).
func clean_biome(x: float, z: float) -> String:
	return _island_biome(x, z) if island != null else biome(x, z)


## 기후를 뺀 바이옴(판 14까지와 같은 값).
func _plain_biome(x: float, z: float) -> String:
	var h := island.coarse(x, z)
	if h < island.sea + 2.3:
		return "beach"
	var n := biome_noise.get_noise_2d(x, z)
	if h > float(island.cfg["hills_line"]) + detail_noise.get_noise_2d(x, z) * 5.0:
		return "snow" if h > float(island.cfg["snow_line"]) + n * 14.0 else "hills"
	return "forest" if n > 0.0 else "plains"


## 바이옴 b를 기후 지역이 없던 때의 다섯 갈래로 본 것(설원 → 평원, 침엽수림 → 숲 …). 지역과 상관없는 규칙이 쓴다.
func kin(b: String) -> String:
	return str(cfg["biomes"][b].get("like", b))


## 기후 (추운 정도, 마른 정도) 0~1. 북쪽이 눈 지대, dry_side 쪽 남쪽이 마른 땅이고 둘 사이에는 온화한 띠가 있다.
## 시작점 둘레는 언제나 (0, 0). 판 14까지는 어디나 (0, 0).
func climate(x: float, z: float) -> Vector2:
	if climate_cfg.is_empty():
		return Vector2.ZERO
	var r := island.radius
	var wave := biome_noise.get_noise_2d(x * 0.6 + 4000.0, z * 0.6)
	var ripple := biome_noise.get_noise_2d(x * 3.0, z * 3.0 - 7000.0)
	var north := (island.center.y - z) / r + wave * 0.3 + ripple * 0.022
	var side := (x - island.center.x) * dry_side / r - wave * 0.13 + ripple * 0.022
	var c: Dictionary = climate_cfg["cold"]
	var d: Dictionary = climate_cfg["dry"]
	var cold := smooth01((north - float(c["line"])) / float(c["blend"]) + 0.5)
	var dry := smooth01((side - float(d["line"])) / float(d["blend"]) + 0.5) * smooth01((float(d["north_line"]) - north) / float(d["blend"]) + 0.5)
	return Vector2(cold, dry)


## 오염 지대들 [{id, name, center: Vector2, air, edge, land, land_edge}]. air = 공기가 나쁜 반지름, land = 땅이 병든 반지름, edge = 가장자리가 옅어지는 폭.
func toxic_zones() -> Array[Dictionary]:
	if _toxic_ready:
		return _toxic
	var all := atlas.facilities()
	_toxic_mutex.lock()
	if not _toxic_ready:
		for f: Dictionary in all:
			if f["def"].has("toxic"):
				var t: Dictionary = f["def"]["toxic"]
				_toxic.append({"id": f["id"], "name": str(t["name"]), "center": FacilityGen.to_world(f, Vector2(t["at"][0], t["at"][1])),
					"air": float(t["air"][0]), "edge": float(t["air"][1]), "land": float(t["land"][0]), "land_edge": float(t["land"][1])})
		_toxic_ready = true
	_toxic_mutex.unlock()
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
			d += biome_noise.get_noise_2d(x * 3.0 + 900.0, z * 3.0) * r * 0.2
			out = maxf(out, smooth01((r - d) / float(t[edge])))
	return out


func has_climate() -> bool:
	return not climate_cfg.is_empty()


## 지도에 적을 지역 이름 [{name, pos}]: 그 지역에 드는 땅의 한가운데.
func zone_names() -> Array:
	var out: Array = []
	if climate_cfg.is_empty():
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
			out.append({"name": str(climate_cfg["cold" if k == 0 else "dry"]["name"]), "pos": Vector2(sum[k].x, sum[k].z) / sum[k].y})
	return out


func biome_name(id: String) -> String:
	return L.t(str(cfg["biomes"][id]["name"]))


## HUD에 보일 지역 이름: 시설 이름, 마을 안이면 "마을", 아니면 바이옴 이름.
func area_name(x: float, z: float) -> String:
	var f := atlas.facility_at(x, z)
	if not f.is_empty():
		return L.t(f["name"])
	var s := atlas.station_at(x, z)
	if not s.is_empty():
		return MetroMap.station_name(s)
	var p := atlas.place_at(x, z)
	if not p.is_empty():
		return L.t(p["name"])
	return L.t("마을") if atlas.in_town(x, z) else biome_name(biome(x, z))


## 경사(높이 변화량/거리). 0 = 평지.
func slope(x: float, z: float) -> float:
	var e := 1.0
	var dx := height(x + e, z) - height(x - e, z)
	var dz := height(x, z + e) - height(x, z - e)
	return Vector2(dx, dz).length() / (2.0 * e)


# ---------------------------------------------------------------- 물(월드 판 3)

const NO_WATER := -INF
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
	if climate_cfg.is_empty():
		return high
	var cl := climate(x, z)
	return high * (1.0 - 0.6 * cl.x) * (1.0 - 0.5 * cl.y) + float(climate_cfg["cold"]["cold_c"]) * cl.x


## 마른 땅이라 온화한 곳보다 더운 정도(°C). dark = 어두운 정도(WorldTime.darkness): 낮에는 뜨겁고 밤에는 도리어 식는다.
func heat_at(x: float, z: float, dark: float) -> float:
	if climate_cfg.is_empty():
		return 0.0
	var d: Dictionary = climate_cfg["dry"]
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

func recall(cache: Dictionary, key: Variant) -> Variant:
	_cache_mutex.lock()
	var v: Variant = cache.get(key)
	_cache_mutex.unlock()
	return v


func store(cache: Dictionary, key: Variant, value: Variant) -> void:
	_cache_mutex.lock()
	if cache.size() > 8192:
		cache.clear()
	cache[key] = value
	_cache_mutex.unlock()


## 도로가 지형 높이에 영향을 주는 거리(도로 중심에서).
func road_reach() -> float:
	return roads.half_width + roads.shoulder + roads.falloff if roads != null else 0.0


## 청크 높이에 영향을 주는 도로·부지 목록 {roads: Array[Vector2i], sites: Array}.
func chunk_ctx(cx: int, cz: int) -> Dictionary:
	var key := Vector2i(cx, cz)
	var cached: Variant = recall(_ctx_cache, key)
	if cached != null:
		return cached
	var o := chunk_origin(cx, cz)
	var near_roads: Array[Vector2i] = []
	var sites: Array = []
	if roads != null:
		# 길찾기 여유 칸(청크 밖 NAV_MARGIN_CELLS칸)까지 영향을 주는 도로도 넣는다(build_chunk가 격자 전체에 이 목록을 씀)
		near_roads = roads.roads_near(o.x, o.z, o.x + chunk_size, o.z + chunk_size, road_reach() + NAV_MARGIN_CELLS * chunk_size / resolution + 1.0)
	var own := atlas.random_site(cx, cz)
	if not own.is_empty():
		sites.append(own)
	var rect := Rect2(o.x, o.z, chunk_size, chunk_size)
	for t: Dictionary in atlas.towns_near(rect):
		for lot: Dictionary in t["lots"]:
			if (lot["reach_rect"] as Rect2).intersects(rect):
				sites.append(lot)
	for f: Dictionary in atlas.facilities_near(rect) + atlas.places_near(rect):
		for s: Dictionary in f["sites"]:
			if (s["reach_rect"] as Rect2).intersects(rect):
				sites.append(s)
	sites.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return str(a["key"]) < str(b["key"]))
	var ctx := {"roads": near_roads, "sites": sites}
	store(_ctx_cache, key, ctx)
	return ctx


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


func chunk_origin(cx: int, cz: int) -> Vector3:
	return Vector3(cx * chunk_size, 0.0, cz * chunk_size)


func chunk_of_xz(p: Vector2) -> Vector2i:
	return Vector2i(floori(p.x / chunk_size), floori(p.y / chunk_size))


func chunk_of(pos: Vector3) -> Vector2i:
	return Vector2i(floori(pos.x / chunk_size), floori(pos.z / chunk_size))


const NAV_MARGIN_CELLS := 3
