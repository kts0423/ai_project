## 청크 하나의 모양을 만든다: 높이 격자·길찾기 면·땅 겉면·자원 배치. 작업 스레드에서 불린다.
class_name ChunkBuilder
extends RefCounted

const ROCK_TINT := Color("595048")
const RIVER_BED := Color("8a8069")
const DEEP_BED := Color("4a5550")
## 이보다 깊은 물속은 좀비가 걸어 들어가지 않는다(길찾기에서 뺌, m)
const WADE_DEPTH := 0.9
## 섬의 산은 가팔라서 바위·광맥은 이 기울기까지 놓는다
const ROCK_MAX_SLOPE := 0.85
## 광맥이 다른 자원과 떨어지는 최소 거리(m)
const ORE_SPACING := 2.6


## 격자 점마다 가장 가까운 도로까지 거리. X 도로 중심은 x(열)에만, Z 도로 중심은 z(행)에만 달려 있어
## 열·행마다 한 번씩만 계산한다(점마다 계산하면 청크 생성이 몇 배 느려짐).
static func _grid_road_distances(gen: TerrainGen, near_roads: Array[Vector2i], origin: Vector3, cell: float, m: int, gw: int) -> PackedFloat64Array:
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
			var sl := gen.roads.slope_at(road, t)
			c[k] = gen.roads.center(road, t)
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
static func _island_grid(gen: TerrainGen, origin: Vector3, cell: float, m: int, gw: int) -> Dictionary:
	var x0 := origin.x - m * cell
	var z0 := origin.z - m * cell
	var rect := Rect2(x0, z0, (gw - 1) * cell, (gw - 1) * cell)
	var near_rivers := _near_grid(gen, gen.island.rivers, rect, cell, gw)
	var near_roads := _near_grid(gen, gen.island.roads, rect, cell, gw, IslandMap.ROAD_BLEND_RANGE)
	var grid := PackedFloat32Array()
	var clear := PackedFloat64Array()
	var wet := PackedFloat32Array()
	grid.resize(gw * gw)
	clear.resize(gw * gw)
	wet.resize(gw * gw)
	var sea_here := gen.island.coarse(rect.get_center().x, rect.get_center().y) < gen.island.sea + 25.0
	var sites: Dictionary = {}  # 청크 -> 부지 목록(여유 칸은 이웃 청크의 부지를 쓴다)
	var none: Array = []
	for j in gw:
		var z := z0 + j * cell
		var cj := floori(z / gen.chunk_size)
		for i in gw:
			var x := x0 + i * cell
			var ck := Vector2i(floori(x / gen.chunk_size), cj)
			if not sites.has(ck):
				sites[ck] = gen.chunk_ctx(ck.x, ck.y)["sites"]
			var k := j * gw + i
			var rv: Array = near_rivers.get(k, none)
			var rr: Array = near_roads.get(k, none)
			var h := gen.island_height(x, z, rv, rr, sites[ck])
			grid[k] = h
			var d := 999.0
			for e: Array in rr:
				d = minf(d, e[1])
			var w := TerrainGen.NO_WATER
			for e: Array in rv:
				var l := gen.island.rivers.lines[e[0]]
				var hw := l.value_at(l.half_w, e[2])
				if e[1] <= hw + 2.0:
					w = maxf(w, l.value_at(l.h, e[2]))
				d = minf(d, e[1] - hw - 1.2 + gen.roads.half_width)
			if sea_here and h < gen.island.sea + 0.6:
				w = maxf(w, gen.island.sea)
			clear[k] = d
			wet[k] = w
	return {"grid": grid, "clear": clear, "wet": wet}


## 격자 점마다 가까운 길들 {점 번호: [[길 번호, 거리, t], …]}. PathIndex.near를 점마다 부른 것과 같은 값.
static func _near_grid(gen: TerrainGen, index: PathIndex, rect: Rect2, cell: float, gw: int, limit := INF) -> Dictionary:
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


# ---------------------------------------------------------------- 청크

## 청크 데이터 생성: 각진(flat-shaded) 메시용 삼각형 정점·색, 충돌 면, 자원·건물·도로·차량·소품.
## 모든 좌표는 청크 원점 기준 지역 좌표.
static func build_chunk(gen: TerrainGen, cx: int, cz: int) -> Dictionary:
	var origin := gen.chunk_origin(cx, cz)
	var n := gen.resolution
	var cell := gen.chunk_size / n
	var ctx := gen.chunk_ctx(cx, cz)
	# 경계 여유(m칸)까지 포함한 높이 격자를 한 번만 계산해 메시와 길찾기 면에 같이 쓴다.
	var m := TerrainGen.NAV_MARGIN_CELLS
	var gw := n + 2 * m + 1
	var grid := PackedFloat32Array()
	grid.resize(gw * gw)
	var near_roads: Array[Vector2i] = ctx["roads"]
	var rd := PackedFloat64Array()
	var wet := PackedFloat32Array()  # 판 3: 격자 점의 수면 높이(물이 없으면 -INF)
	if gen.island != null:
		var ig := _island_grid(gen, origin, cell, m, gw)
		grid = ig["grid"]
		rd = ig["clear"]
		wet = ig["wet"]
	elif not near_roads.is_empty():
		rd = _grid_road_distances(gen, near_roads, origin, cell, m, gw)
	for j in (gw if gen.island == null else 0):
		for i in gw:
			var x := origin.x + (i - m) * cell
			var z := origin.z + (j - m) * cell
			var inside := i >= m and i <= n + m and j >= m and j <= n + m
			var pctx := ctx if inside else gen.chunk_ctx(floori(x / gen.chunk_size), floori(z / gen.chunk_size))
			grid[j * gw + i] = gen.height_d(x, z, pctx, rd[j * gw + i] if not rd.is_empty() else INF)
	var hs := PackedFloat32Array()
	hs.resize((n + 1) * (n + 1))
	for j in n + 1:
		for i in n + 1:
			hs[j * (n + 1) + i] = grid[(j + m) * gw + (i + m)]
	var skin := _ground_skin(gen, ctx["sites"], origin, grid, gw, cell, m, wet)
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
	var nav_faces := _nav_faces_from_grid(gen, grid, gw, cell, m, wet)
	for f: Dictionary in gen.atlas.built_sites_near(Rect2(origin.x - 6.0, origin.z - 6.0, gen.chunk_size + 12.0, gen.chunk_size + 12.0)):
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
	for s: Dictionary in gen.atlas.sites_for_chunk(cx, cz):
		buildings.append(BuildingGen.build(s, gen.bcfg["types"][s["type"]], str(s["id_prefix"]), gen.climate(s["center"].x, s["center"].y).x > 0.5))
	var road := RoadMesh.build(gen, cx, cz, ctx["roads"]) if gen.roads != null else {}
	var extras := TownGen.chunk_extras(gen, cx, cz) if gen.roads != null else {"vehicles": [], "props": [], "survivors": []}
	var facility := FacilityGen.chunk_parts(gen, cx, cz)
	buildings.append_array(facility["buildings"])
	extras["vehicles"].append_array(facility["vehicles"])
	extras["props"].append_array(facility["props"])
	extras["survivors"].append_array(facility["survivors"])
	var objects := place_objects(gen, cx, cz, ctx)
	if gen.world_version >= 12:
		var busy := PackedVector2Array()
		for e: Dictionary in extras["vehicles"] + extras["props"]:
			busy.append(Vector2(e["xform"].origin.x, e["xform"].origin.z))
		for e: Dictionary in extras["survivors"]:
			busy.append(Vector2(e["pos"].x, e["pos"].z))
		for e: Transform3D in extras.get("pumps", []):
			busy.append(Vector2(e.origin.x, e.origin.z))
		objects.append_array(PlaceGen.chunk_objects(gen, cx, cz, busy))
	return {
		"cx": cx, "cz": cz,
		"verts": verts, "normals": normals, "colors": colors, "mix": mix,
		"shared": shared,  # 같은 땅을 점을 나눠 쓰는 격자로(그리기용, 땅에 구멍이 났으면 빔)
		"steepest": steepest,
		"nav_faces": nav_faces,
		"nav_edge": _town_nav_edge(gen, cx, cz) + facility["nav"],
		"objects": objects,
		"building": buildings[0] if not buildings.is_empty() else {},
		"buildings": buildings,
		"road": road,
		"vehicles": extras["vehicles"],
		"props": extras["props"],
		"survivors": extras["survivors"],
		"pumps": extras.get("pumps", []),
		"water": WaterMesh.build(gen, cx, cz, hs) if gen.island != null else {},
		# 풀은 플레이어 가까운 청크만 나중에 따로 만든다(ChunkManager 풀 작업) → 그때 쓸 높이·도로 거리 격자
		"grass_src": {"hs": hs, "rd": rd, "n": n, "cell": cell, "gw": gw, "m": m, "sites": ctx["sites"]},
	}


## 이웃 청크가 맡은 마을 건물이 이 청크로 넘어온 벽(길찾기 면, 청크 기준). 없으면 경계에서 벽을 뚫는 길이 생긴다.
static func _town_nav_edge(gen: TerrainGen, cx: int, cz: int) -> PackedVector3Array:
	var out := PackedVector3Array()
	if gen.roads == null:
		return out
	var o := gen.chunk_origin(cx, cz)
	var rect := Rect2(o.x, o.z, gen.chunk_size, gen.chunk_size).grow(FacilityGen.NAV_EDGE)
	for t: Dictionary in gen.atlas.towns_near(rect):
		for lot: Dictionary in t["lots"]:
			if lot["yard"] or (lot["cx"] == cx and lot["cz"] == cz):
				continue
			var half: Vector2 = lot["half"]
			if Rect2((lot["center"] as Vector2) - half, half * 2.0).intersects(rect):
				var b := BuildingGen.build(lot, gen.bcfg["types"][lot["type"]], str(lot["id_prefix"]))
				var c := (b["xform"] as Transform3D).translated(gen.chunk_origin(lot["cx"], lot["cz"]) - o)
				out.append_array(c * (b["nav_faces"] as PackedVector3Array))
	return out


## 길찾기 굽기용 면: 청크보다 m칸 넓게 만들어 경계에서 길이 끊기지 않게 한다.
## wet(격자 점의 수면 높이)이 있으면 깊은 물속 면은 뺀다 → 좀비가 물속으로 걸어 들어가지 않는다.
static func _nav_faces_from_grid(gen: TerrainGen, grid: PackedFloat32Array, gw: int, cell: float, m: int, wet := PackedFloat32Array()) -> PackedVector3Array:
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
static func _ground_skin(gen: TerrainGen, sites: Array, origin: Vector3, grid: PackedFloat32Array, gw: int, cell: float, m: int, wet: PackedFloat32Array) -> Dictionary:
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
			var gp := GroundPaint.ground_point(gen, x, z)
			var c := gp[0]
			var w := gp[1]
			if nrm.y < 0.8:
				c = c.lerp(Color(ROCK_TINT, c.a), 0.35)
			# 높이와 작은 잡음으로 약간의 명암
			var v := 1.0 + clampf(y / 40.0, -0.15, 0.15) + gen.detail_noise.get_noise_2d(x * 3.1, z * 3.1) * 0.09
			c = Color(c.r * v, c.g * v, c.b * v, c.a)
			if not wet.is_empty() and wet[g] != TerrainGen.NO_WATER and y < wet[g] + 0.6:
				# 물가와 물 밑: 강은 자갈, 바다는 이미 칠해진 모래
				var under := clampf((wet[g] - y) / 4.0, 0.0, 1.0)
				var wetness := TerrainGen.smooth01((wet[g] + 0.6 - y) / 0.5)
				if wet[g] > gen.island.sea + 0.05:
					c = c.lerp(RIVER_BED, wetness)
					w = w.lerp(Color(0.0, 0.0, 1.0, 0.0), wetness)
				c = c.lerp(DEEP_BED, under * 0.7)
				if wet[g] > gen.island.sea + 0.05:
					c.a = lerpf(c.a, 1.0, wetness)
			for s: Dictionary in painted:
				# 시설 땅은 다져진 자갈 색으로(풀이 나는 얼룩은 원래 색에 가깝게)
				var d := gen.site_distance(s, x, z)
				if d > 5.0:
					continue
				var fn := gen.atlas.facility_noise(x, z)
				var a := (1.0 - TerrainGen.smooth01(d / 5.0)) * clampf(0.92 - maxf(fn - FacilityGen.GRASS_NOISE + 0.06, 0.0) * 4.0, 0.25, 0.92)
				c = c.lerp(Color((s["ground"] as Color) * (1.0 + fn * 0.16), 1.0), a)
				w = w.lerp(Color(0.0, 0.0, 1.0, 0.0), a)
			colors[k] = c
			mix[k] = w
	return {"points": points, "normals": normals, "colors": colors, "mix": mix}


## 마른 땅의 강가(오아시스)나 바닷가인지.
static func near_water(gen: TerrainGen, x: float, z: float) -> bool:
	return not gen.island.rivers.near(x, z).is_empty() or gen.island.coarse(x, z) < gen.island.sea + 4.5


static func _near_any(objects: Array, at: Vector2, dist: float) -> bool:
	for o: Dictionary in objects:
		var p: Vector3 = o["pos"]
		if Vector2(p.x, p.z).distance_to(at) < dist:
			return true
	return false


## 바이옴 밀도에 따라 자원 배치. id는 청크 좌표와 순번으로 고정(저장 키).
## 건물 부지·도로 둘레는 비워 둔다.
static func place_objects(gen: TerrainGen, cx: int, cz: int, ctx: Dictionary) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([gen.seed_value, cx, cz])
	var origin := gen.chunk_origin(cx, cz)
	var center_biome := gen.biome(origin.x + gen.chunk_size * 0.5, origin.z + gen.chunk_size * 0.5)
	var dens: Dictionary = gen.cfg["biomes"][center_biome]["density"]
	var out: Array = []
	var max_slope := float(gen.cfg["max_slope_for_objects"])
	var near_roads: Array[Vector2i] = ctx["roads"]
	var road_clear := 0.0
	if gen.roads != null:
		road_clear = gen.roads.half_width + gen.roads.shoulder + gen.roads.falloff * 0.6
	var idx := 0
	# 새 종류는 맨 뒤에 더한다(앞쪽 난수 순서가 그대로라 예전 저장의 나무·바위 자리와 id가 바뀌지 않음)
	for kind: String in ["tree", "rock", "bush", "scrap", "iron", "sulfur", "tree_snow", "palm", "dead_tree", "cactus", "dry_bush"]:
		var ore := kind in ["iron", "sulfur"]
		var count := int(dens.get(kind, 0))
		if ore:  # 드문 것은 소수 밀도(0.3 = 청크 셋에 하나꼴)
			count += 1 if rng.randf() < fposmod(float(dens.get(kind, 0.0)), 1.0) else 0
		for t in count:
			var lx := rng.randf_range(1.0, gen.chunk_size - 1.0)
			var lz := rng.randf_range(1.0, gen.chunk_size - 1.0)
			var wx := origin.x + lx
			var wz := origin.z + lz
			idx += 1
			if Vector2(wx, wz).length() < float(gen.cfg["flat_radius"]) * 0.6:
				continue  # 시작 지점 근처는 비워 둔다
			if gen.slope(wx, wz) > (max_slope if gen.island == null or not kind in ["rock", "iron", "sulfur"] else ROCK_MAX_SLOPE):
				continue
			if gen.island != null and gen.height_ctx(wx, wz, ctx) < gen.water_level(wx, wz) + 0.25:
				continue  # 물속·물가
			var blocked := false
			for s: Dictionary in ctx["sites"]:
				if gen.site_distance(s, wx, wz) < float(gen.bcfg["pad_margin"]) + 2.0:
					blocked = true  # 건물·마당 주변은 비워 둔다
					break
			if blocked:
				continue
			if not near_roads.is_empty() and gen.roads.nearest(near_roads, wx, wz)["d"] < road_clear:
				continue  # 도로와 길가 비탈
			# 섞인 바이옴 경계에서는 그 위치의 바이옴 밀도로 한 번 더 거른다
			var local_b := gen.biome(wx, wz)
			if local_b != center_biome:
				var ld := float(gen.cfg["biomes"][local_b]["density"].get(kind, 0))
				if rng.randf() * maxf(1.0, count) > ld:
					continue
			if kind == "palm" and local_b != "palm_beach" and not near_water(gen, wx, wz):
				continue  # 야자수는 바닷가와 강가에만
			if ore and _near_any(out, Vector2(lx, lz), ORE_SPACING):
				continue
			out.append({
				"id": "c%d_%d_%s%d" % [cx, cz, kind, idx],
				"kind": kind,
				"pos": Vector3(lx, gen.height_ctx(wx, wz, ctx) - 0.05, lz),
				"yaw": rng.randf() * TAU,
				"scale": rng.randf_range(0.85, 1.25),
			})
	return out
