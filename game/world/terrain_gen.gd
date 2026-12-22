## 지형 생성 규칙(순수 계산, 스레드에서 호출 가능). 같은 시드면 항상 같은 지형이 나온다.
## 높이 = 자연 지형 → 도로 둘레를 도로 높이로 깎고 메움 → 건물 부지를 평평하게(도로 면은 건드리지 않음).
class_name TerrainGen
extends RefCounted

## 월드 생성 판. 1 = 도로·마을 없음(v0.14까지의 저장), 2 = 도로·마을·버려진 차량(v0.15~).
const LATEST_WORLD := 2

var cfg: Dictionary
var seed_value: int
var chunk_size: float
var resolution: int
var world_version := LATEST_WORLD
## 도로망(월드 판 1이면 null)
var roads: RoadNet = null
var _height_noise := FastNoiseLite.new()
var _road_noise := FastNoiseLite.new()  # 자연 지형의 큰 굴곡(앞 두 옥타브)만: 도로 높이
var _detail_noise := FastNoiseLite.new()
var _biome_noise := FastNoiseLite.new()
var _ridge_noise := FastNoiseLite.new()
var _biome_colors: Dictionary = {}
## 건물 부지 설정(data/buildings.json)
var bcfg: Dictionary
## 여러 스레드가 읽으므로 캐시는 뮤텍스로 보호한다(계산은 잠금 밖에서).
var _site_cache: Dictionary = {}  # Vector2i -> 그 청크의 마을 밖 건물 부지
var _ctx_cache: Dictionary = {}  # Vector2i -> {roads, sites}(그 청크 높이에 영향을 주는 것들)
var _town_cache: Dictionary = {}  # Vector3i(axis, k, cell) -> 마을(없으면 {})
var _cache_mutex := Mutex.new()

## 4옥타브 FBM 값 = 앞 2옥타브 FBM 값 × 0.8 + 뒤 두 옥타브(FastNoiseLite 정규화 1/1.875 ÷ 1/1.5)
const ROAD_OCTAVE_SCALE := 0.8


func _init(terrain_cfg: Dictionary, buildings_cfg: Dictionary = {}, world := LATEST_WORLD) -> void:
	cfg = terrain_cfg
	bcfg = buildings_cfg if not buildings_cfg.is_empty() else DataFiles.load_dict("res://data/buildings.json")
	seed_value = int(cfg["seed"])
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
	if world_version >= 2 and cfg.has("roads"):
		roads = RoadNet.new(cfg["roads"], seed_value)


## 지면 높이(m).
func height(x: float, z: float) -> float:
	return _height_ctx(x, z, chunk_ctx(floori(x / chunk_size), floori(z / chunk_size)))


func _height_ctx(x: float, z: float, ctx: Dictionary) -> float:
	var near_roads: Array[Vector2i] = ctx["roads"]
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
	for s: Dictionary in ctx["sites"]:
		var rr: Rect2 = s["reach_rect"]  # 영향 범위 밖은 빠르게 건너뜀
		if x < rr.position.x or z < rr.position.y or x > rr.end.x or z > rr.end.y:
			continue
		h = _apply_site(s, x, z, h, core)
	return h


## 부지 하나를 적용: 여유 폭(m) 안은 부지 높이, 그 밖 falloff 폭에서 원래 높이로 이어진다.
func _apply_site(s: Dictionary, x: float, z: float, h: float, core: float) -> float:
	var d := _site_distance(s, x, z)
	var m := float(bcfg["pad_margin"])
	var f := float(bcfg["pad_falloff"])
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
	var hills := clampf(_ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3, 0.0, 1.0)
	var h := _height_noise.get_noise_2d(x, z) * float(cfg["height_amplitude"]) * (0.35 + hills)
	h += _detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"])
	return _start_flat(x, z, h)


## 도로 높이: 자연 지형에서 작은 굴곡(뒤 두 옥타브·잔물결)을 뺀 매끈한 면. 위치만의 함수라 교차로에서도 같다.
func road_height(x: float, z: float) -> float:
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
	var hills := _ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3
	if hills > 0.75:
		return "hills"
	return "forest" if _biome_noise.get_noise_2d(x, z) > 0.05 else "plains"


func biome_name(id: String) -> String:
	return L.t(str(cfg["biomes"][id]["name"]))


## HUD에 보일 지역 이름: 마을 안이면 "마을", 아니면 바이옴 이름.
func area_name(x: float, z: float) -> String:
	return L.t("마을") if in_town(x, z) else biome_name(biome(x, z))


## 경사(높이 변화량/거리). 0 = 평지.
func slope(x: float, z: float) -> float:
	var e := 1.0
	var dx := height(x + e, z) - height(x - e, z)
	var dz := height(x, z + e) - height(x, z - e)
	return Vector2(dx, dz).length() / (2.0 * e)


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
	return s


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
		var tt := RoadNet.t_of(road, x, z)
		if tt >= float(t["t0"]) and tt <= float(t["t1"]) and roads.distance(road, x, z) <= TownGen.TOWN_DEPTH:
			return true
	return false


func chunk_origin(cx: int, cz: int) -> Vector3:
	return Vector3(cx * chunk_size, 0.0, cz * chunk_size)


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
	var rd := _grid_road_distances(near_roads, origin, cell, m, gw) if not near_roads.is_empty() else PackedFloat64Array()
	for j in gw:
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
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	verts.resize(n * n * 6)
	normals.resize(n * n * 6)
	colors.resize(n * n * 6)
	var k := 0
	for j in n:
		for i in n:
			var p00 := Vector3(i * cell, hs[j * (n + 1) + i], j * cell)
			var p10 := Vector3((i + 1) * cell, hs[j * (n + 1) + i + 1], j * cell)
			var p01 := Vector3(i * cell, hs[(j + 1) * (n + 1) + i], (j + 1) * cell)
			var p11 := Vector3((i + 1) * cell, hs[(j + 1) * (n + 1) + i + 1], (j + 1) * cell)
			for tri: Array in [[p00, p10, p11], [p00, p11, p01]]:
				var a: Vector3 = tri[0]
				var b: Vector3 = tri[1]
				var c: Vector3 = tri[2]
				# Godot 앞면은 시계 방향. (p00, p10, p11)은 위에서 볼 때 시계 방향이다.
				var nrm := (c - a).cross(b - a).normalized()
				var center := (a + b + c) / 3.0
				var col := _ground_color(origin.x + center.x, origin.z + center.z, center.y, nrm)
				for v: Vector3 in [a, b, c]:
					verts[k] = v
					normals[k] = nrm
					colors[k] = col
					k += 1
	var buildings: Array = []
	for s: Dictionary in sites_for_chunk(cx, cz):
		buildings.append(BuildingGen.build(s, bcfg["types"][s["type"]], str(s["id_prefix"])))
	var road := RoadMesh.build(self, cx, cz, ctx["roads"]) if roads != null else {}
	var extras := TownGen.chunk_extras(self, cx, cz) if roads != null else {"vehicles": [], "props": [], "survivors": []}
	return {
		"cx": cx, "cz": cz,
		"verts": verts, "normals": normals, "colors": colors,
		"nav_faces": _nav_faces_from_grid(grid, gw, cell, m),
		"objects": _place_objects(cx, cz, ctx),
		"building": buildings[0] if not buildings.is_empty() else {},
		"buildings": buildings,
		"road": road,
		"vehicles": extras["vehicles"],
		"props": extras["props"],
		"survivors": extras["survivors"],
		# 풀은 플레이어 가까운 청크만 나중에 따로 만든다(ChunkManager 풀 작업) → 그때 쓸 높이·도로 거리 격자
		"grass_src": {"hs": hs, "rd": rd, "n": n, "cell": cell, "gw": gw, "m": m, "sites": ctx["sites"]},
	}


const NAV_MARGIN_CELLS := 3


## 길찾기 굽기용 면: 청크보다 m칸 넓게 만들어 경계에서 길이 끊기지 않게 한다.
func _nav_faces_from_grid(grid: PackedFloat32Array, gw: int, cell: float, m: int) -> PackedVector3Array:
	var faces := PackedVector3Array()
	faces.resize((gw - 1) * (gw - 1) * 6)
	var k := 0
	for j in gw - 1:
		for i in gw - 1:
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
	return faces


func _ground_color(x: float, z: float, y: float, nrm: Vector3) -> Color:
	var c: Color = _biome_colors[biome(x, z)]
	if nrm.y < 0.8:
		c = c.lerp(Color("595048"), 0.6)
	# 높이와 작은 잡음으로 약간의 명암
	var v := 1.0 + clampf(y / 40.0, -0.15, 0.15) + _detail_noise.get_noise_2d(x * 3.1, z * 3.1) * 0.05
	return Color(c.r * v, c.g * v, c.b * v)


## 광맥이 다른 자원과 떨어지는 최소 거리(m)
const ORE_SPACING := 2.6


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
	for kind: String in ["tree", "rock", "bush", "scrap", "iron", "sulfur"]:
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
			if slope(wx, wz) > max_slope:
				continue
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
