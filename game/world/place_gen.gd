## 작은 볼거리(주유소·농장·감시탑·등대·채석장 등)의 자리와 배치(순수 계산, 작업 스레드에서 호출). TerrainGen이 결과를 캐시한다.
## 큰 시설·마을에서 가장 먼 빈 땅부터 채운다: 후보를 여러 곳 뽑아 다른 볼거리와 가장 멀고 평평한 곳을 고른다. 같은 시드 = 같은 자리.
## 결과는 큰 시설(FacilityGen)과 같은 형식이라 건물·소품·차량·주둔 좀비를 같은 코드가 놓는다.
## 여기서는 height()를 부르지 않는다(height가 볼거리를 읽으므로). 자연 지형만 쓴다.
class_name PlaceGen
extends RefCounted

const DATA_PATH := "res://data/places.json"
const PREFIX := "p_"
## 이보다 멀리 떨어지면 더 좋은 자리로 치지 않는다(m)
const FAR_ENOUGH := 700.0
## 바다 위 볼거리가 지도 끝에서 떨어질 거리와 가장 가까운 땅에서 떨어질 거리(m)
const PIER_DEPTH := 0.9  # 선착장 끝의 물 깊이
const SEA_EDGE := 220.0
const SEA_OFF := [230.0, 620.0]

static var _cfg: Dictionary = {}
static var _lock := Mutex.new()


static func cfg() -> Dictionary:
	_lock.lock()
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(DATA_PATH)
	_lock.unlock()
	return _cfg


static func kinds() -> Dictionary:
	return cfg()["kinds"]


## 이 판보다 뒤에 더한 종류는 나머지를 다 놓은 다음에 놓는다(다른 볼거리의 자리가 안 바뀜).
const MIXED_UNTIL := 14


## 이 월드 판에 있는 종류(나중에 더한 종류는 제 "since" 판부터).
static func kinds_in(world: int) -> Array:
	return kinds().keys().filter(func(k: String) -> bool: return world >= int(kinds()[k].get("since", cfg()["since_world"])))


static func is_place(f: Dictionary) -> bool:
	return str(f.get("id", "")).begins_with(PREFIX)


## 이 월드의 작은 볼거리 전부.
static func compute_all(g: TerrainGen) -> Array:
	var out: Array = []
	if g.world_version < int(cfg()["since_world"]):
		return out
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, "places"])
	var gap: Dictionary = cfg()["gap"]
	# 이미 볼 것이 있는 곳 [가운데, 비워 둘 거리]
	var taken: Array = [[Vector2.ZERO, float(gap["start"])]]
	for f: Dictionary in g.atlas.facilities():
		taken.append([f["center"], float(gap["facility"]) + (f["lhalf"] as Vector2).length()])
	for t: Dictionary in g.atlas.all_towns():
		var box: Rect2 = t["bbox"]
		taken.append([box.get_center(), float(gap["town"]) + box.size.length() * 0.5])
	var land := _land_points(g)
	# 종류를 번갈아 하나씩 놓는다(한 종류가 좋은 자리를 다 차지하지 않게)
	var here := kinds_in(g.world_version)
	var added := func(kind: String) -> bool: return int(kinds()[kind].get("since", 0)) > MIXED_UNTIL
	for list: Array in [here.filter(func(kind: String) -> bool: return not added.call(kind)), here.filter(added)]:
		var most := 0
		for kind: String in list:
			most = maxi(most, int(kinds()[kind]["count"]))
		for n in most:
			for kind: String in list:
				var def: Dictionary = kinds()[kind]
				if n >= int(def["count"]):
					continue
				var spot := _find_spot(g, def, land, taken, rng)
				if spot.is_empty():
					continue
				out.append(_place(g, kind, def, spot, n))
				taken.append([spot["center"], float(gap["place"]) + float(def.get("reach", 0.0))])
	return out


## 후보로 쓸 섬의 칸들 {high, coast, land}: 월드 XZ.
static func _land_points(g: TerrainGen) -> Dictionary:
	var isl := g.island
	var out := {"high": PackedVector2Array(), "coast": PackedVector2Array(), "wild": PackedVector2Array(), "islet": PackedVector2Array(), "sea": PackedVector2Array()}
	for o: Dictionary in isl.islets:
		out["islet"].append(o["center"])
	for j in range(4, isl.n - 4, 2):
		for i in range(4, isl.n - 4, 2):
			var h: float = isl.land[j * isl.n + i]
			var p := isl.origin + Vector2(i, j) * isl.cell
			if h < isl.sea - 7.0 and not isl.islets.is_empty() and mini(mini(i, j), isl.n - 1 - maxi(i, j)) * isl.cell > SEA_EDGE:
				out["sea"].append(p)
			if h < isl.sea + 1.4 or not isl.islet_at(p.x, p.y).is_empty():
				continue
			out["wild"].append(p)
			if h < isl.sea + 9.0 and _sea_side(isl, p) != Vector2.ZERO:
				out["coast"].append(p)
			# 둘레(64m)보다 높은 자리
			var top := h > isl.sea + 9.0
			for d: Vector2i in [Vector2i(4, 0), Vector2i(-4, 0), Vector2i(0, 4), Vector2i(0, -4), Vector2i(3, 3), Vector2i(-3, 3), Vector2i(3, -3), Vector2i(-3, -3)]:
				top = top and isl.land[(j + d.y) * isl.n + i + d.x] < h
			if top:
				out["high"].append(p)
	return out


## 바다가 있는 쪽(없으면 0): 48m 안에서 가장 낮은 방향이 물속일 때.
static func _sea_side(isl: IslandMap, p: Vector2) -> Vector2:
	var low := isl.sea - 0.6
	var out := Vector2.ZERO
	for k in 8:
		var d := Vector2.RIGHT.rotated(TAU * k / 8.0)
		var h := isl.coarse(p.x + d.x * 40.0, p.y + d.y * 40.0)
		if h < low:
			low = h
			out = d
	return out


static func _find_spot(g: TerrainGen, def: Dictionary, land: Dictionary, taken: Array, rng: RandomNumberGenerator) -> Dictionary:
	var where: String = def["where"]
	var best := {}
	var best_score := -INF
	var reach := float(def.get("reach", 0.0))  # 땅속으로 뻗는 거리(동굴)
	for k in int(cfg()["tries"]) * (2 if g.world_version < 14 else 6):
		if k >= int(cfg()["tries"]) and not best.is_empty():
			break  # 자리가 안 나온 종류만 더 찾는다
		var spot := _road_spot(g, def, rng) if where == "road" else _open_spot(g, def, land[where], rng)
		if spot.is_empty():
			continue
		var room := INF
		for t: Array in taken:
			room = minf(room, (spot["center"] as Vector2).distance_to(t[0]) - float(t[1]) - reach)
		if room < 0.0 or room - 60.0 < best_score * 0.25 and room < best_score:
			continue
		var cut := _cut(g, spot, def)
		if cut < 0.0:
			continue
		var score := minf(room, FAR_ENOUGH) - cut * 22.0
		if score > best_score and _is_clear(g, spot, def):
			if def.has("cave"):
				spot["cave"] = CaveGen.compute(g, spot, def["cave"])
				if (spot["cave"] as Dictionary).is_empty():
					continue
			best_score = score
			best = spot
	return best


## 이 볼거리가 생기는 땅인가. 눈 지대와 마른 땅에서는 닮은 바이옴으로 본다("mild" = 온화한 땅에만).
static func _fits_biome(g: TerrainGen, def: Dictionary, c: Vector2) -> bool:
	var b := g.biome(c.x, c.y)
	return (def["biomes"] as Array).has(b if bool(def.get("mild", false)) else g.kin(b))


static func _open_spot(g: TerrainGen, def: Dictionary, points: PackedVector2Array, rng: RandomNumberGenerator) -> Dictionary:
	if points.is_empty():
		return {}
	var where: String = def["where"]
	var c := points[rng.randi() % points.size()]
	if where != "islet":
		c += Vector2(rng.randf_range(-12.0, 12.0), rng.randf_range(-12.0, 12.0))
	var yaw := rng.randf() * TAU
	if where == "sea":
		var off := g.island.from_shore(c)
		return {"center": c, "yaw": yaw, "pad_h": g.island.sea + float(def["pad"]["level"])} if off >= SEA_OFF[0] and off <= SEA_OFF[1] else {}
	if where == "islet":
		return {"center": c, "yaw": yaw, "pad_h": g.natural_height(c.x, c.y)}
	if def["where"] == "coast":  # 앞(+Z)이 바다
		var sea := _sea_side(g.island, c)
		if sea == Vector2.ZERO:
			return {}
		yaw = atan2(sea.x, sea.y)
		if def.has("pad"):  # 가운데를 물가에 맞춘다(뒤는 땅, 앞은 물)
			for k in 40:
				if g.island.coarse(c.x, c.y) < g.island.sea + 0.4:
					break
				c += sea * 1.5
			var tip := c + sea * float(def["half"][1])
			if g.island.coarse(tip.x, tip.y) > g.island.sea - PIER_DEPTH:
				return {}
			return {"center": c, "yaw": yaw, "pad_h": g.island.sea + float(def["pad"]["level"])}
	elif not _fits_biome(g, def, c):
		return {}
	if def.has("cave"):  # 입구는 내리막 쪽으로 연다(굴은 산속으로)
		var isl := g.island
		var fall := Vector2(isl.coarse(c.x - 24.0, c.y) - isl.coarse(c.x + 24.0, c.y), isl.coarse(c.x, c.y - 24.0) - isl.coarse(c.x, c.y + 24.0))
		if fall.length() > 1.5:
			yaw = atan2(fall.x, fall.y) + rng.randf_range(-0.3, 0.3)
	return {"center": c, "yaw": yaw, "pad_h": g.natural_height(c.x, c.y)}


static func _road_spot(g: TerrainGen, def: Dictionary, rng: RandomNumberGenerator) -> Dictionary:
	var rn := g.roads as IslandRoads
	var road := Vector2i(IslandRoads.AXIS, rng.randi() % g.island.roads.lines.size())
	var length := rn.line(road).length()
	var t := rng.randf_range(50.0, maxf(length - 50.0, 51.0))
	if t > length - 40.0 or rn.is_bridge(road, t) or rn.is_bridge(road, t - 30.0) or rn.is_bridge(road, t + 30.0):
		return {}
	var a := rn.point(road, t - 20.0)
	var b := rn.point(road, t + 20.0)
	if absf(g.road_height(b.x, b.y) - g.road_height(a.x, a.y)) > 2.4:
		return {}
	var p := rn.point(road, t)
	var out := rn.normal(road, t) * (1.0 if rng.randf() < 0.5 else -1.0)
	var c := p + out * (FacilityGen.road_edge(rn) + float(def["margin"]) + float(def["half"][1]) + 0.6)
	if not _fits_biome(g, def, c):
		return {}
	return {"center": c, "yaw": atan2(-out.x, -out.y), "pad_h": g.road_height(p.x, p.y), "road": road, "t": t}


## 땅을 고르는 네모(볼거리 기준). 보통은 전체이고, "pad"가 있으면 그 부분만(포구의 뭍, 시추대의 바다 밑).
static func pad_rect(def: Dictionary) -> Rect2:
	var pad: Dictionary = def.get("pad", {})
	var half: Array = pad.get("half", def["half"])
	var at: Array = pad.get("pos", [0.0, 0.0])
	return Rect2(float(at[0]) - float(half[0]), float(at[1]) - float(half[1]), float(half[0]) * 2.0, float(half[1]) * 2.0)


## 땅을 깎거나 메우는 정도(m). 너무 크거나 물가면 -1.
static func _cut(g: TerrainGen, spot: Dictionary, def: Dictionary) -> float:
	var pad := pad_rect(def)
	var worst := 0.0
	var lowest := g.island.sea + (0.7 if not def.has("pad") else -0.2)
	for j: float in [-1.0, 0.0, 1.0]:
		for i: float in [-1.0, -0.5, 0.0, 0.5, 1.0]:
			var q := FacilityGen.to_world(spot, pad.get_center() + Vector2(i, j) * pad.size * 0.5)
			var h := g.island.coarse(q.x, q.y)
			worst = maxf(worst, absf(h - float(spot["pad_h"])))
			if worst > float(def["max_cut"]) or (h < lowest and def["where"] != "sea"):
				return -1.0
	return worst


## 강과 도로에서 떨어져 있는지(길가 볼거리는 제 앞길만 빼고).
static func _is_clear(g: TerrainGen, spot: Dictionary, def: Dictionary) -> bool:
	var half := Vector2(float(def["half"][0]), float(def["half"][1])) + Vector2.ONE * float(def["margin"])
	if g.atlas.river_near(FacilityGen.bounds(spot, half).grow(6.0)):
		return false
	var need := FacilityGen.road_edge(g.roads) + (0.3 if spot.has("road") else 8.0)
	for j in 5:
		for i in 7:
			var q := FacilityGen.to_world(spot, Vector2((i / 3.0 - 1.0) * half.x, (j / 2.0 - 1.0) * half.y))
			for e: Array in g.island.roads.near(q.x, q.y):
				if e[1] < need:
					return false
	return true


static func _place(g: TerrainGen, kind: String, def: Dictionary, spot: Dictionary, n: int) -> Dictionary:
	var f := spot.duplicate()
	var lhalf := Vector2(float(def["half"][0]), float(def["half"][1]))
	f["id"] = "%s%s%d" % [PREFIX, kind, n]
	f["kind"] = kind
	f["name"] = str(def["name"])
	f["def"] = def
	f["lhalf"] = lhalf
	f["seed"] = hash([g.seed_value, kind, n, "place"])
	f["xform"] = Transform3D(Basis(Vector3.UP, f["yaw"]), Vector3(f["center"].x, f["pad_h"], f["center"].y))
	var pad := pad_rect(def)
	f["sites"] = [FacilityGen._pad(f, f["id"], pad.get_center(), pad.size * 0.5, float(def["margin"]), float(def["falloff"]))]
	if f.has("road"):  # 도로에서 들어오는 길
		f["sites"].append(FacilityGen._pad(f, f["id"] + "_way", Vector2(0, lhalf.y + float(def["margin"]) + 1.6), Vector2(lhalf.x - 3.0, 2.6), 0.5, 4.0))
	f["reach_rect"] = f["sites"][0]["reach_rect"]
	for s: Dictionary in f["sites"]:
		f["reach_rect"] = (f["reach_rect"] as Rect2).merge(s["reach_rect"])
		s["ground"] = Color.from_string(str(def["ground"]), Color.GRAY)
	var clear: Array[Rect2] = []
	for r: Rect2 in _clear_rects(f):  # 부지 가운데 기준
		clear.append(Rect2(r.position - pad.get_center(), r.size))
	f["sites"][0]["clear"] = clear
	f["under"] = {}
	if f.has("cave"):
		f["under"] = {"cave": true, "holes": [CaveGen.HOLE]}
		clear.append(Rect2(CaveGen.HOLE.get_center() - Vector2(7.0, 8.0), Vector2(14.0, 15.0)))
		f["residents"] = (f["cave"]["posts"] as Array).map(func(e: Array) -> Array: return [e[0], e[1].x, e[1].z, e[1].y])
	return f


## 풀이 자라지 않는 곳(건물 자리).
static func _clear_rects(f: Dictionary) -> Array[Rect2]:
	var out: Array[Rect2] = []
	for b: Dictionary in f["def"]["buildings"]:
		var half: Vector2 = FacilityGen.SIZES[b["type"]]
		out.append(Rect2(Vector2(b["pos"][0], b["pos"][1]) - half, half * 2.0).grow(0.4))
	return out


# ---------------------------------------------------------------- 청크에 놓는 자원

## 볼거리에 딸린 자원(광맥·감자 포기)과 길가 드럼통. 형식은 ChunkBuilder.place_objects와 같다(좌표는 청크 기준).
## busy = 이 청크에 서 있는 차량·소품·사람의 자리(청크 기준 Vector2).
static func chunk_objects(g: TerrainGen, cx: int, cz: int, busy: PackedVector2Array) -> Array:
	var out: Array = []
	if g.world_version < int(cfg()["since_world"]):
		return out
	var o := g.chunk_origin(cx, cz)
	var me := Vector2i(cx, cz)
	for f: Dictionary in g.atlas.places_near(Rect2(o.x, o.z, g.chunk_size, g.chunk_size)):
		var i := 0
		for e: Array in f["def"]["nodes"]:
			i += 1
			var w := FacilityGen.to_world(f, Vector2(e[1], e[2]))
			if g.chunk_of_xz(w) == me:
				out.append(_node("%s_%s%d" % [f["id"], e[0], i], e[0], Vector3(w.x - o.x, g.height(w.x, w.y) - 0.05, w.y - o.z), hash([f["seed"], i]), float(e[3])))
	for f: Dictionary in g.atlas.caves():
		for e: Array in CaveMesh.chunk_ores(g, f, me, o):
			var ore := _node(e[4], e[0], e[1], e[3], e[2])
			ore["roofed"] = true
			out.append(ore)
	out.append_array(_barrels(g, me, o, busy))
	return out


static func _node(id: String, kind: String, pos: Vector3, seed_v: int, size: float) -> Dictionary:
	return {"id": id, "kind": kind, "pos": pos, "yaw": float(posmod(seed_v, 628)) * 0.01, "scale": size}


static func _barrels(g: TerrainGen, me: Vector2i, o: Vector3, busy: PackedVector2Array) -> Array:
	var out: Array = []
	var bc: Dictionary = cfg()["barrels"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, me.x, me.y, "barrels"])
	if rng.randf() >= float(bc["chance"]):
		return out
	var rn := g.roads
	var mid := Vector2(o.x + rng.randf_range(6.0, g.chunk_size - 6.0), o.z + rng.randf_range(6.0, g.chunk_size - 6.0))
	var near := rn.roads_near(o.x, o.z, o.x + g.chunk_size, o.z + g.chunk_size, 0.0)
	if near.is_empty():
		return out
	var road: Vector2i = near[rng.randi() % near.size()]
	var t := rn.t_at(road, mid.x, mid.y)
	if t == INF:
		return out
	var side := 1.0 if rng.randf() < 0.5 else -1.0
	for k in rng.randi_range(int(bc["number"][0]), int(bc["number"][1])):
		var at := t + k * rng.randf_range(0.8, 1.3)
		var w := rn.point(road, at) + rn.normal(road, at) * side * (rn.half_width + 1.5 + rng.randf_range(0.0, 0.7))
		var local := Vector2(w.x - o.x, w.y - o.z)
		if g.chunk_of_xz(w) != me or (g.roads as IslandRoads).is_bridge(road, at) or g.atlas.in_town(w.x, w.y) or not g.atlas.facility_at(w.x, w.y, 14.0).is_empty():
			continue
		var clear_of_roads := g.island.roads.near(w.x, w.y).all(func(e: Array) -> bool: return e[1] > rn.half_width + 0.9)  # 갈림길에서 옆 도로 위
		var free := clear_of_roads and not g.atlas.facilities_near(Rect2(w, Vector2.ZERO).grow(1.0)).any(func(f: Dictionary) -> bool: return absf(FacilityGen.to_local(f, w).x) < float(f["driveway"]["half_width"]) + 1.0)
		for b in busy:
			free = free and b.distance_to(local) > float(bc["clear"])
		if free:
			out.append(_node("c%d_%d_barrel%d" % [me.x, me.y, k], "barrel", Vector3(local.x, g.height(w.x, w.y) - 0.03, local.y), rng.randi(), rng.randf_range(0.95, 1.05)))
	return out


# ---------------------------------------------------------------- 숨긴 물건

## 쪽지가 가리킬 자리(월드 XZ). 물가·길·마을·시설·가파른 곳을 피한다. 못 찾으면 INF.
static func stash_spot(g: TerrainGen, from: Vector2, seed_v: int) -> Vector2:
	return field_spot(g, from, seed_v, cfg()["stash"]["distance"])


## from에서 range_m[0]~[1](m) 떨어진 빈 들판 한 곳(보급품도 여기에 떨어진다).
static func field_spot(g: TerrainGen, from: Vector2, seed_v: int, range_m: Array) -> Vector2:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_v
	for k in 300:
		var p := from + Vector2.RIGHT.rotated(rng.randf() * TAU) * rng.randf_range(float(range_m[0]), float(range_m[1]))
		if g.height(p.x, p.y) < g.island.sea + 1.2 or not g.island.islet_at(p.x, p.y).is_empty() or g.water_depth(p.x, p.y) > 0.0 or g.slope(p.x, p.y) > 0.3:
			continue
		var box := Rect2(p, Vector2.ZERO)
		if g.atlas.river_near(box.grow(4.0)) or g.atlas.in_town(p.x, p.y) or not g.atlas.built_sites_near(box.grow(20.0)).is_empty() or not g.chunk_ctx(floori(p.x / g.chunk_size), floori(p.y / g.chunk_size))["sites"].is_empty():
			continue
		if not g.island.roads.near(p.x, p.y).is_empty():
			continue
		return p
	return Vector2.INF


## 데이터 점검(빈 배열이면 정상).
static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	for kind: String in kinds():
		var d: Dictionary = kinds()[kind]
		for b: Dictionary in d["buildings"]:
			if not FacilityGen.SIZES.has(b["type"]):
				out.append("%s: 크기를 모르는 건물 %s" % [kind, b["type"]])
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "v", Transform3D())["containers"]:
				if not LootDB.has_container(c["kind"]):
					out.append("%s: 없는 상자 %s" % [kind, c["kind"]])
		for e: Array in d["nodes"]:
			if HarvestDB.def(e[0]).is_empty():
				out.append("%s: 없는 자원 %s" % [kind, e[0]])
		for e: Array in d.get("cave", {}).get("fill", []):
			if e[0] == "ore" and HarvestDB.def(e[1]).is_empty() or e[0] == "box" and not LootDB.has_container(e[1]):
				out.append("%s: 없는 것 %s" % [kind, e[1]])
		for r: Array in d["residents"] + d.get("cave", {}).get("posts", []):
			if ZombieDB.get_type(r[0]).is_empty():
				out.append("%s: 없는 좀비 %s" % [kind, r[0]])
	return out
