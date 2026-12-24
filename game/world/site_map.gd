## 섬 위의 자리: 마을·시설·볼거리·동굴·지하철·마을 밖 건물 부지.
class_name SiteMap
extends RefCounted

## 지형이 이것을 가지고 있으므로 서로 붙잡고 있지 않게 약하게 잇는다(둘 다 참조 횟수로 치워진다)
var gen: TerrainGen:
	get:
		return _gen_ref.get_ref()
var _gen_ref: WeakRef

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
## 여러 스레드가 읽으므로 캐시는 뮤텍스로 보호한다(계산은 잠금 밖에서).
var _site_cache: Dictionary = {}  # Vector2i -> 그 청크의 마을 밖 건물 부지
var _town_cache: Dictionary = {}  # Vector3i(axis, k, cell) -> 마을(없으면 {})

## 섬에서 마을과 마을 사이 최소 거리(m, 차지하는 사각형 사이)
const TOWN_GAP := 120.0


func _init(g: TerrainGen) -> void:
	_gen_ref = weakref(g)


# ---------------------------------------------------------------- 건물 부지

## 청크에 지을 건물 부지들(중심이 이 청크 안). 마을 밖 부지 하나 또는 마을 필지들.
## 부지 = {type, center(월드 XZ), lhalf(지역 반크기), cs(cos, sin), yaw, half(월드 축 반크기), pad_h, seed,
##         origin(청크 기준 위치), key, id_prefix(상자 저장 키 앞부분)}
func sites_for_chunk(cx: int, cz: int) -> Array:
	var out: Array = []
	var own := random_site(cx, cz)
	if not own.is_empty():
		out.append(own)
	var o := gen.chunk_origin(cx, cz)
	for t: Dictionary in towns_near(Rect2(o.x, o.z, gen.chunk_size, gen.chunk_size)):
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
	var cached: Variant = gen.recall(_site_cache, key)
	if cached != null:
		return cached
	var s := _compute_site(cx, cz)
	gen.store(_site_cache, key, s)
	return s


func _compute_site(cx: int, cz: int) -> Dictionary:
	if gen.bcfg.is_empty():
		return {}
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([gen.seed_value, cx, cz, "site"])
	var origin := gen.chunk_origin(cx, cz)
	var start: Dictionary = gen.bcfg.get("start_site", {})
	var forced := not start.is_empty() and int(start["chunk"][0]) == cx and int(start["chunk"][1]) == cz
	var type := ""
	var b := gen.biome(origin.x + gen.chunk_size * 0.5, origin.z + gen.chunk_size * 0.5)
	if forced:
		type = str(start["type"])
	else:
		var roll := rng.randf()
		if roll >= float(gen.bcfg["chance_by_biome"].get(b, 0.0)):
			return {}
		type = TerrainGen.pick_weighted(rng, gen.bcfg["types_by_biome"].get(b, {}))
		if type.is_empty():
			return {}
	var tcfg: Dictionary = gen.bcfg["types"][type]
	var quarter := int(start.get("yaw_quarter", 0)) if forced else rng.randi_range(0, 3)
	var lhalf := Vector2(float(tcfg["size"][0]), float(tcfg["size"][1])) * 0.5
	var half := lhalf if quarter % 2 == 0 else Vector2(lhalf.y, lhalf.x)
	var reach := float(gen.bcfg["pad_margin"]) + float(gen.bcfg["pad_falloff"]) + 1.0
	var center: Vector2
	if forced:
		center = Vector2(float(start["center"][0]), float(start["center"][1]))
	else:
		var lx := rng.randf_range(half.x + reach, gen.chunk_size - half.x - reach)
		var lz := rng.randf_range(half.y + reach, gen.chunk_size - half.y - reach)
		center = Vector2(origin.x + lx, origin.z + lz)
	# 너무 가파른 곳이면 짓지 않는다(깎는 높이가 커지면 절벽처럼 보임)
	var pad_h := gen.natural_height(center.x, center.y)
	var lo := pad_h
	var hi := pad_h
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var hh := gen.natural_height(center.x + sx * half.x, center.y + sz * half.y)
			lo = minf(lo, hh)
			hi = maxf(hi, hh)
	if not forced and hi - lo > float(gen.bcfg["max_pad_range"]):
		return {}
	if gen.island != null and not forced and (lo < gen.island.sea + 1.5 or river_near(Rect2(center - half, half * 2.0).grow(reach))):
		return {}
	var yaw := quarter * PI * 0.5
	var s := {
		"type": type, "cx": cx, "cz": cz,
		"center": center, "half": half, "lhalf": lhalf, "cs": Vector2(cos(yaw), sin(yaw)), "yaw": yaw,
		"pad_h": pad_h, "seed": rng.randi(),
		"origin": Vector3(center.x - origin.x, pad_h, center.y - origin.z),
		"key": "c%d_%d" % [cx, cz], "id_prefix": "c%d_%d_box" % [cx, cz],
		"reach_rect": Rect2(center - half, half * 2.0).grow(float(gen.bcfg["pad_margin"]) + float(gen.bcfg["pad_falloff"]) + 0.01),
	}
	# 도로·마을 자리에는 마을 밖 건물을 짓지 않는다(시작 집은 도로가 비껴가게 기준점을 잡았다)
	if gen.roads != null and not forced:
		if not site_clear_of_roads(s, float(gen.bcfg["pad_margin"])):
			return {}
		var area := Rect2(center - half, half * 2.0).grow(reach + float(gen.bcfg["pad_falloff"]))
		for t: Dictionary in towns_near(area):
			if (t["bbox"] as Rect2).intersects(area):
				return {}
		if not facilities_near(area).is_empty() or not places_near(area).is_empty():
			return {}
	return s


## 물길이 사각형 안을 지나는지(가운데 선 기준 여유 12m).
func river_near(rect: Rect2) -> bool:
	return not gen.island.rivers.segments_in(rect.grow(12.0)).is_empty()


## 부지 사각형(여유 폭 포함)이 모든 도로의 보호 폭 밖인지(모서리·변 가운데·중심 9곳).
func site_clear_of_roads(s: Dictionary, margin: float) -> bool:
	var pts := rect_points(s, margin)
	var c: Vector2 = s["center"]
	var r := (s["half"] as Vector2).length() + margin
	var near_roads := gen.roads.roads_near(c.x - r, c.y - r, c.x + r, c.y + r, gen.roads.half_width + gen.roads.shoulder + gen.roads.protect + 1.0)
	var need := gen.roads.half_width + gen.roads.shoulder + gen.roads.protect
	for p in pts:
		for road in near_roads:
			if gen.roads.distance(road, p.x, p.y) < need - 0.01:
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


# ---------------------------------------------------------------- 마을

## rect(월드 XZ)와 겹치는 마을들(도로를 따라 칸마다 하나까지, TownGen이 계산).
func towns_near(rect: Rect2) -> Array:
	var out: Array = []
	if gen.roads == null or not gen.cfg["roads"].has("town"):
		return out
	if gen.island != null:
		for t: Dictionary in all_towns():
			if (t["bbox"] as Rect2).intersects(rect):
				out.append(t)
		return out
	var tc: Dictionary = gen.cfg["roads"]["town"]
	var cell := float(tc["cell"])
	var reach := float(tc["half_length"]) + 80.0
	for road in gen.roads.roads_near(rect.position.x, rect.position.y, rect.end.x, rect.end.y, TownGen.TOWN_DEPTH):
		var t0 := (rect.position.x if road.x == 0 else rect.position.y) - reach
		var t1 := (rect.end.x if road.x == 0 else rect.end.y) + reach
		for c in range(floori(t0 / cell), floori(t1 / cell) + 1):
			var t := town(road, c)
			if not t.is_empty() and (t["bbox"] as Rect2).intersects(rect):
				out.append(t)
	return out


## 시작 집에서 가장 가까운 첫 마을(도로가 없는 판 1이면 {}).
func first_town() -> Dictionary:
	var f := gen.roads.first_town() if gen.roads != null else []
	return town(f[0], gen.roads.town_cell(f[0], f[1])) if not f.is_empty() else {}


## 섬의 마을 전부(판 3). 처음 부를 때 한 번만 계산한다.
func all_towns() -> Array:
	_town_mutex.lock()
	if not _towns_ready:
		for li in gen.island.roads.lines.size():
			var road := Vector2i(IslandRoads.AXIS, li)
			for c in (gen.roads as IslandRoads).town_cell_count(road):
				var t := town(road, c)
				if not t.is_empty() and not _towns.any(func(o: Dictionary) -> bool: return (o["bbox"] as Rect2).grow(TOWN_GAP).intersects(t["bbox"])):
					_towns.append(t)
		_towns_ready = true
	_town_mutex.unlock()
	return _towns


## 섬의 큰 시설 전부(판 4부터). 처음 부를 때 한 번만 계산한다.
func facilities() -> Array:
	if gen.island == null or gen.world_version < 4:
		return []
	_facility_mutex.lock()
	if not _facilities_ready:
		_facilities = FacilityGen.compute_all(gen, DataFiles.load_dict(FacilityGen.DATA_PATH))
		_facilities_ready = true
	_facility_mutex.unlock()
	return _facilities


## 작은 볼거리 전부(판 12부터, 형식은 시설과 같음). 처음 부를 때 한 번만 계산한다.
func places() -> Array:
	if gen.island == null or gen.world_version < 12:
		return []
	_place_mutex.lock()
	if not _places_ready:
		_places = PlaceGen.compute_all(gen)
		_caves = _places.filter(CaveGen.is_cave)
		_places_ready = true
	_place_mutex.unlock()
	return _places


## 동굴 전부(판 14부터). 지하인지 묻는 일이 잦아 따로 모아 둔다.
func caves() -> Array:
	if gen.world_version < 14 or places().is_empty():
		return []
	return _caves


## 이 점이 든 동굴(없으면 {}).
func cave_at(p: Vector3) -> Dictionary:
	return CaveGen.space_at(gen, p).get("facility", {})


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
	if gen.world_version < 7 or gen.island == null:
		return null
	_metro_mutex.lock()
	if not _metro_ready:
		_metro = MetroMap.compute(gen)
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
	var rn := gen.roads as IslandRoads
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
	return Underground.at(gen, p)


## 도로 road의 cell번째 칸의 마을(없으면 {}).
func town(road: Vector2i, cell: int) -> Dictionary:
	var key := Vector3i(road.x, road.y, cell)
	var cached: Variant = gen.recall(_town_cache, key)
	if cached != null:
		return cached
	var t := TownGen.compute(gen, road, cell)
	gen.store(_town_cache, key, t)
	return t


## 마을 안(필지가 있는 도로 구간, 도로에서 마을 깊이 안)인지.
func in_town(x: float, z: float) -> bool:
	for t: Dictionary in towns_near(Rect2(x, z, 0.0, 0.0)):
		var road: Vector2i = t["road"]
		var tt := gen.roads.t_at(road, x, z)
		if tt >= float(t["t0"]) and tt <= float(t["t1"]) and gen.roads.distance(road, x, z) <= TownGen.TOWN_DEPTH:
			return true
	return false


func facility_noise(x: float, z: float) -> float:
	return gen.detail_noise.get_noise_2d(x * 2.3 + 500.0, z * 2.3)
