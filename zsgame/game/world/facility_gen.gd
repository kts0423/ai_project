## 큰 시설(군사시설 등)의 자리와 배치(순수 계산, 작업 스레드에서 호출). TerrainGen이 결과를 캐시한다.
## 자리: 섬 도로를 따라가며 도로 옆의 가장 평평한 땅을 고른다(강·바다·마을·다른 도로를 피함). 같은 시드 = 같은 자리.
## 시설 땅은 정문 앞 도로 높이로 평평하게 고르고, 도로에서 정문까지 진입로를 낸다.
## 여기서는 height()를 부르지 않는다(height가 시설을 읽으므로). 자연 지형·도로 높이만 쓴다.
class_name FacilityGen
extends RefCounted

const DATA_PATH := "res://data/facilities.json"
## 자리를 찾을 때 도로를 따라가는 간격(m)
const STEP := 20.0


## "마른 땅" 시설이 서는 가장 약한 마름
const DRY_MIN := 0.4


## 이 월드의 시설 전부. 종류마다 한 곳(자리가 없으면 조건을 늦춰 다시 찾는다).
static func compute_all(g: TerrainGen, defs: Dictionary) -> Array:
	var out: Array = []
	for kind: String in defs:
		if kind.begins_with("_") or g.world_version < int(defs[kind]["since_world"]):
			continue
		var def: Dictionary = defs[kind]
		var spot := {}
		for zoned: bool in ([true, false] if def["place"].has("zone") else [false]):  # 바라는 지역에 자리가 없으면 어디든
			for relax: float in [1.0, 1.5, 2.5]:
				spot = _find_spot(g, def, out, relax, zoned)
				if not spot.is_empty():
					break
			if not spot.is_empty():
				out.append(_facility(g, kind, def, spot))
				break
	return out


static func _find_spot(g: TerrainGen, def: Dictionary, others: Array, relax: float, zoned := false) -> Dictionary:
	var rn := g.roads as IslandRoads
	var pc: Dictionary = def["place"]
	var lhalf := Vector2(float(def["half"][0]), float(def["half"][1]))
	var m := float(def["margin"])
	var max_cut := float(pc["max_cut"]) * (minf(relax, 1.6) if zoned else relax)
	var max_grade := float(pc["max_grade"]) * relax
	var near := float(pc["start_dist"][0]) / relax
	var far := float(pc["start_dist"][1]) * relax * float(g.island.cfg["facility"][0])  # 큰 섬에서는 더 멀리까지
	var apart := maxf(float(pc.get("apart", g.island.cfg["facility"][1])) / relax, float(pc.get("apart_min", 200.0)))
	var front := road_edge(rn) + float(def["gap"]) + m + lhalf.y
	var best := {}
	var best_score := INF
	for li in g.island.roads.lines.size():
		var road := Vector2i(IslandRoads.AXIS, li)
		var length := rn.line(road).length()
		var t := STEP * 3.0
		while t < length - STEP * 3.0:
			var p := rn.point(road, t)
			var h := g.road_height(p.x, p.y)
			var a := rn.point(road, t - 40.0)
			var b := rn.point(road, t + 40.0)
			var grade := absf(g.road_height(b.x, b.y) - g.road_height(a.x, a.y)) / 80.0
			if grade <= max_grade and not rn.is_bridge(road, t) and not rn.is_bridge(road, t - 40.0) and not rn.is_bridge(road, t + 40.0):
				for side: float in [-1.0, 1.0]:
					var nrm := rn.normal(road, t) * side
					var center := p + nrm * front
					var d := center.length()
					if d < near or d > far:
						continue
					if h < g.island.sea + float(pc.get("min_level", 0.0)) or not _in_zone(g, center, str(pc.get("zone", "")), zoned):
						continue
					var spot := {"road": road, "t": t, "center": center, "yaw": atan2(-nrm.x, -nrm.y), "pad_h": h, "side": side}
					var cut := _ground_range(g, spot, lhalf + Vector2(m, m), h, max_cut)
					if cut < 0.0:
						continue
					var score := cut + grade * 60.0 + d * float(pc.get("near_weight", 0.0))
					if score < best_score and _is_clear(g, spot, lhalf + Vector2(m, m), pc, others, apart):
						best_score = score
						best = spot
			t += STEP
	return best


## 바라는 지역(zone)에 드는 자리인가: dry 마른 땅, mild 온화한 땅. 그 지역에 못 놓을 때(zoned 거짓)도 눈 지대는 피한다.
static func _in_zone(g: TerrainGen, p: Vector2, zone: String, zoned: bool) -> bool:
	if zone.is_empty():
		return true
	var cl := g.climate(p.x, p.y)
	if not zoned:
		return cl.x <= 0.5
	return cl.y >= DRY_MIN if zone == "dry" else maxf(cl.x, cl.y) < 0.2


## 도로 가운데에서 길가 보호 폭 끝까지(m): 이 안의 땅은 시설이 바꾸지 않는다.
static func road_edge(rn: RoadNet) -> float:
	return rn.half_width + rn.shoulder + rn.protect


## 땅을 깎거나 메우는 정도(가장 큰 값과 평균을 섞은 것). 너무 크거나 물가면 -1.
static func _ground_range(g: TerrainGen, spot: Dictionary, half: Vector2, h: float, limit: float) -> float:
	var worst := 0.0
	var sum := 0.0
	for j in 6:
		for i in 7:
			var q := to_world(spot, Vector2((i / 3.0 - 1.0) * half.x, (j / 2.5 - 1.0) * half.y))
			var c := g.island.coarse(q.x, q.y)
			var d := absf(c - h)
			if c < g.island.sea + 2.0 or d > limit:
				return -1.0
			worst = maxf(worst, d)
			sum += d
	return worst * 0.5 + sum / 42.0


## 강·마을·다른 시설·도로와 겹치지 않는지(비탈 폭까지).
static func _is_clear(g: TerrainGen, spot: Dictionary, half: Vector2, pc: Dictionary, others: Array, apart: float) -> bool:
	var rn := g.roads
	var box := bounds(spot, half)
	if g.atlas.river_near(box.grow(6.0)):
		return false
	for t: Dictionary in g.atlas.all_towns():
		if (t["bbox"] as Rect2).grow(float(pc["town_gap"])).intersects(box):
			return false
	for o: Dictionary in others:
		if (o["reach_rect"] as Rect2).grow(apart).intersects(box):
			return false
	# 둘레와 안쪽 점이 모든 도로(앞 도로의 굽은 곳 포함)에서 비탈 폭만큼 떨어져 있는지
	var need := road_edge(rn) + 11.0
	for j in 9:
		for i in 11:
			var q := to_world(spot, Vector2((i / 5.0 - 1.0) * half.x, (j / 4.0 - 1.0) * half.y))
			for e: Array in g.island.roads.near(q.x, q.y):
				if e[1] < need:
					return false
	return true


## 시설 기준 좌표(+Z = 정문 쪽)를 월드 XZ로.
static func to_world(f: Dictionary, p: Vector2) -> Vector2:
	var yaw: float = f["yaw"]
	var c := cos(yaw)
	var s := sin(yaw)
	return (f["center"] as Vector2) + Vector2(c, -s) * p.x + Vector2(s, c) * p.y


## 월드 XZ를 시설 기준 좌표로.
static func to_local(f: Dictionary, w: Vector2) -> Vector2:
	var d := w - (f["center"] as Vector2)
	var c := cos(f["yaw"])
	var s := sin(f["yaw"])
	return Vector2(d.x * c - d.y * s, d.x * s + d.y * c)


## 돌린 사각형을 감싸는 월드 사각형.
static func bounds(f: Dictionary, half: Vector2, at := Vector2.ZERO) -> Rect2:
	var c := absf(cos(f["yaw"]))
	var s := absf(sin(f["yaw"]))
	var h := Vector2(c * half.x + s * half.y, s * half.x + c * half.y)
	return Rect2(to_world(f, at) - h, h * 2.0)


## 땅을 고르는 사각형 하나(TerrainGen 부지 형식). at = 시설 기준 가운데.
static func _pad(f: Dictionary, key: String, at: Vector2, half: Vector2, margin: float, falloff: float) -> Dictionary:
	var box := bounds(f, half, at)
	return {
		"key": key, "center": to_world(f, at), "lhalf": half, "half": box.size * 0.5, "yaw": f["yaw"],
		"cs": Vector2(cos(f["yaw"]), sin(f["yaw"])), "pad_h": f["pad_h"], "margin": margin, "falloff": falloff,
		"reach_rect": box.grow(margin + falloff + 0.01), "facility": f["id"],
	}


static func _facility(g: TerrainGen, kind: String, def: Dictionary, spot: Dictionary) -> Dictionary:
	var f := spot.duplicate()
	var lhalf := Vector2(float(def["half"][0]), float(def["half"][1]))
	var m := float(def["margin"])
	f["id"] = "f_%s" % kind
	f["kind"] = kind
	f["name"] = str(def["name"])
	f["def"] = def
	f["lhalf"] = lhalf
	f["seed"] = hash([g.seed_value, kind, "facility"])
	f["xform"] = Transform3D(Basis(Vector3.UP, f["yaw"]), Vector3(f["center"].x, f["pad_h"], f["center"].y))
	# 진입로: 시설 앞 끝에서 도로 길가까지(도로 면은 바꾸지 못하므로 조금 겹쳐도 된다)
	var z0 := lhalf.y
	var z1 := lhalf.y + m + float(def["gap"]) + g.roads.protect + g.roads.shoulder
	f["driveway"] = {"z0": z0, "z1": z1, "half_width": float(def["driveway"])}
	f["sites"] = [
		_pad(f, f["id"] + "_pad", Vector2.ZERO, lhalf, m, float(def["falloff"])),
		_pad(f, f["id"] + "_way", Vector2(0, (z0 + z1) * 0.5), Vector2(float(def["driveway"]), (z1 - z0) * 0.5), 0.8, 6.0),
	]
	var n := 0
	for p: Dictionary in def.get("pits", []):  # 파낸 구덩이(뒤의 것이 앞의 것 안에 더 깊이)
		n += 1
		var r: Array = p["rect"]
		var pit := _pad(f, "%s_pit%d" % [f["id"], n], Vector2(r[0] + r[2], r[1] + r[3]) * 0.5, Vector2(r[2] - r[0], r[3] - r[1]) * 0.5, 0.0, float(p["falloff"]))
		pit["pad_h"] = float(f["pad_h"]) - float(p["depth"])
		pit["ground"] = Color.from_string(str(p["ground"]), Color.GRAY)
		f["sites"].append(pit)
	if g.world_version >= int(MetroMap.cfg()["since_world"]):  # 정문 앞 지하철역 입구 자리
		var at := MetroMap.stand_for(g, f)
		var sh: Array = MetroMap.cfg()["station"]["half"]
		f["station"] = MetroMap.make_station(g, f, at)
		f["sites"].append(_pad(f, f["id"] + "_metro", at, Vector2(sh[0], sh[1]), 1.0, 6.0))
	f["reach_rect"] = f["sites"][0]["reach_rect"]
	for s: Dictionary in f["sites"]:
		f["reach_rect"] = (f["reach_rect"] as Rect2).merge(s["reach_rect"])
	f["sites"][0]["ground"] = Color.from_string(str(def["ground"]), Color.GRAY)
	f["sites"][0]["clear"] = _clear_rects(f)
	f["under"] = Underground.summary(def)
	return f


## 풀이 자라지 않는 곳(건물·바닥판, 시설 기준 사각형).
static func _clear_rects(f: Dictionary) -> Array[Rect2]:
	var out: Array[Rect2] = []
	if f["def"].has("streets"):  # 도시: 풀밭으로 비워 둔 곳만 빼고 모두 포장
		var h: Vector2 = f["lhalf"]
		var parts: Array = [Rect2(-h, h * 2.0)]
		for l in FacilityYard.lawn_rects(f):
			var next: Array = []
			for r: Rect2 in parts:
				next.append_array(CityShapes.minus(r, l))
			parts = next
		out.append_array(parts)
	for p: Dictionary in f["def"]["paving"]:
		var r: Array = p["rect"]
		out.append(Rect2(r[0], r[1], r[2] - r[0], r[3] - r[1]).grow(0.3))
	for b: Dictionary in f["def"]["buildings"]:
		var half: Vector2 = SIZES.get(b["type"], Vector2(2, 2))
		if absf(fposmod(float(b["yaw_deg"]), 180.0) - 90.0) < 1.0:
			half = Vector2(half.y, half.x)
		out.append(Rect2(Vector2(b["pos"][0], b["pos"][1]) - half, half * 2.0).grow(0.5))
	return out


## 건물이 차지하는 반크기(m, 풀 비우기·이웃 청크 길찾기·시험용)
const SIZES := {
	"gas_shop": Vector2(5.9, 3.9), "gas_canopy": Vector2(9.8, 4.8), "farm_barn": Vector2(9.4, 4.7), "farm_field": Vector2(7.2, 6.2), "fire_tower": Vector2(4.6, 3.2), "lighthouse": Vector2(3.2, 3.2), "keeper_hut": Vector2(3.4, 3.0),
	"quarry_works": Vector2(8.4, 4.2), "quarry_face": Vector2(7.6, 3.4), "crash_front": Vector2(8.2, 8.0), "crash_tail": Vector2(6.8, 4.8), "camp_site": Vector2(5.8, 5.0), "shipwreck": Vector2(9.8, 5.6), "relay_hut": Vector2(3.5, 2.9),
	"boat_house": Vector2(4.3, 3.6), "fish_pier": Vector2(1.6, 10.1), "smuggler_hut": Vector2(3.8, 3.2), "smuggler_cargo": Vector2(3.4, 2.4), "castaway_camp": Vector2(5.4, 5.2), "sea_rig": Vector2(14.3, 11.8), "sea_platform": Vector2(22.0, 19.0),
	"secure_guard": Vector2(3.6, 3.2), "secure_admin": Vector2(3.6, 3.2), "secure_control": Vector2(3.6, 3.2), "guardhouse": Vector2(2.0, 1.9), "barracks": Vector2(9.4, 4.5), "armory": Vector2(5.8, 4.3), "command": Vector2(6.8, 5.8),
	"motor_pool": Vector2(9.4, 5.8), "med_tent": Vector2(3.8, 3.8), "generator": Vector2(2.8, 2.2), "radio_mast": Vector2(1.3, 1.3), "tower": Vector2(2.2, 2.2),
	"turbine_hall": Vector2(13.4, 6.9), "boiler_house": Vector2(6.7, 6.7), "chimney": Vector2(3.0, 3.0), "cooling_tower": Vector2(10.4, 10.4), "coal_yard": Vector2(9.0, 12.0),
	"control_room": Vector2(6.1, 4.6), "substation": Vector2(9.0, 5.8), "fuel_tanks": Vector2(3.6, 6.9), "workshop": Vector2(5.9, 4.1), "pylon": Vector2(2.1, 2.1),
	"lab_main": Vector2(13.8, 8.6), "greenhouse": Vector2(6.2, 3.7), "kennel": Vector2(6.3, 4.3), "dish": Vector2(4.4, 4.4), "vent_stack": Vector2(1.6, 1.6), "lab_store": Vector2(5.4, 3.9),
	"metro_entrance": Vector2(7.9, 2.6), "market": Vector2(10.6, 5.2), "vending_hall": Vector2(7.6, 2.8),
	"apartment": Vector2(12.4, 8.0), "office": Vector2(12.4, 11.0), "hospital": Vector2(15.4, 11.0), "police": Vector2(9.4, 8.0), "mall": Vector2(18.4, 14.0),
	"bank": Vector2(10.9, 11.4), "garage": Vector2(15.2, 12.2), "market_hall": Vector2(9.4, 7.9), "construction": Vector2(9.2, 7.7), "tower_crane": Vector2(2.3, 2.3),
	"foundry": Vector2(14.4, 8.4), "blast_furnace": Vector2(11.6, 8.9), "warehouse": Vector2(13.4, 8.6), "silos": Vector2(14.2, 3.2), "tank_farm": Vector2(18.6, 7.8),
	"container_yard": Vector2(15.6, 13.2), "rail_yard": Vector2(33.4, 3.6), "plant_office": Vector2(9.4, 6.6), "recycle_shed": Vector2(5.9, 4.4), "recycle_stand": Vector2(3.0, 2.2),
	"excavator": Vector2(41.2, 42.4), "ore_hopper": Vector2(5.2, 4.2), "crusher": Vector2(17.0, 21.6), "haul_truck": Vector2(5.6, 3.2), "spoil_row": Vector2(9.2, 3.2), "mine_office": Vector2(13.6, 3.8),
	"reactor_hall": Vector2(15.4, 9.5), "scrubber": Vector2(8.6, 7.2), "leak_sphere": Vector2(11.0, 7.0), "distill": Vector2(6.8, 4.4), "pipe_rack": Vector2(12.2, 1.8), "sludge_pit": Vector2(7.8, 5.2),
	"heli_pad": Vector2(7.6, 7.2), "heli_pad_big": Vector2(10.4, 10.0), "decon_post": Vector2(2.6, 3.6), "chem_drums": Vector2(2.0, 2.0), "hazard_sign": Vector2(1.2, 0.4),
	"tower_a": Vector2(9.4, 11.3), "tower_b": Vector2(7.9, 9.8), "tower_c": Vector2(12.4, 8.3), "fountain": Vector2(7.4, 7.4), "bus_stop": Vector2(2.2, 1.0),
}


## 시설 땅에 풀이 날 수 있는 곳인지(바닥판·건물 밖, 얼룩덜룩하게).
static func grass_grows(site: Dictionary, wx: float, wz: float, noise: float) -> bool:
	if noise < GRASS_NOISE:
		return false
	var p := to_local(site, Vector2(wx, wz))
	for r: Rect2 in site["clear"]:
		if r.has_point(p):
			return false
	return true


const GRASS_NOISE := 0.08


# ---------------------------------------------------------------- 청크에 놓기

## 청크 하나에 놓일 시설 부분. 좌표는 청크 기준.
## {buildings: [건물(가운데가 이 청크)], nav: 이웃 청크 것이 넘어온 벽의 길찾기 면, vehicles, props}
static func chunk_parts(g: TerrainGen, cx: int, cz: int) -> Dictionary:
	var out := {"buildings": [], "nav": PackedVector3Array(), "vehicles": [], "props": [], "survivors": []}
	var o := g.chunk_origin(cx, cz)
	var rect := Rect2(o.x, o.z, g.chunk_size, g.chunk_size)
	var me := Vector2i(cx, cz)
	for f: Dictionary in g.atlas.built_sites_near(rect) + g.atlas.caves().filter(func(c: Dictionary) -> bool: return not (c["reach_rect"] as Rect2).intersects(rect)):
		var to_chunk := Transform3D(Basis(), -o) * (f["xform"] as Transform3D)
		var i := 0
		for b: Dictionary in f["def"]["buildings"]:
			i += 1
			var at := Vector2(b["pos"][0], b["pos"][1])
			var mine := g.chunk_of_xz(to_world(f, at)) == me
			var size: Vector2 = SIZES[b["type"]]
			if not mine and not bounds(f, Vector2.ONE * size.length(), at).intersects(rect.grow(NAV_EDGE)):
				continue
			var xf := to_chunk * Transform3D(Basis(Vector3.UP, deg_to_rad(float(b["yaw_deg"]))), Vector3(at.x, stand_y(b), at.y))
			var data := FacilityShapes.build_shared(b["type"], hash([f["seed"], i]), "%s_b%d_" % [f["id"], i], xf)
			data["far"] = b.get("far", false)
			if not b.get("devices", true):  # 다른 시설의 건물을 빌려 쓰며 장치는 뺄 때
				data["nodes"] = data["nodes"].filter(func(n: Dictionary) -> bool: return n["kind"] != "device")
			if f["def"].get("safe", false):  # 거점 물건은 뒤지지 않는다
				data["containers"] = []
			for n: Dictionary in data["nodes"]:
				n["facility"] = f["id"]
				n["key"] = "%s_n%d" % [f["id"], i]
			if mine:
				out["buildings"].append(data)
			else:
				_add_near(out["nav"], xf * (data["nav_faces"] as PackedVector3Array), g.chunk_size)
		_underground_parts(g, f, me, rect, to_chunk, out)
		if not f.has("metro") and not PlaceGen.is_place(f):
			_loose_parts(g, f, me, to_chunk, out)
		i = 0
		for v: Array in f["def"]["vehicles"]:
			i += 1
			var w := to_world(f, Vector2(v[1], v[2]))
			if g.chunk_of_xz(w) == me:
				out["vehicles"].append({"id": "%s_v%d" % [f["id"], i], "kind": v[0], "seed": hash([f["seed"], "v", i]), "xform": _stand(g, f, w, float(v[3]), o)})
		for p: Array in f["def"]["props"]:
			var w := to_world(f, Vector2(p[1], p[2]))
			if g.chunk_of_xz(w) == me:
				out["props"].append({"model": p[0], "xform": _stand(g, f, w, float(p[3]), o), "lit": f["def"].get("safe", false)})
		for v: Array in f["def"].get("vendors", []):  # [역할, 모델, x, z, 방향]
			var w := to_world(f, Vector2(v[2], v[3]))
			if g.chunk_of_xz(w) == me:
				var yaw := float(f["yaw"]) + deg_to_rad(float(v[4]))
				out["survivors"].append({"key": "%s_%s" % [f["id"], v[0]], "seed": hash([f["seed"], v[0]]), "face": Vector2(sin(yaw), cos(yaw)), "pos": _stand(g, f, w, 0.0, o).origin, "role": v[0], "character": v[1]})
	MetroShapes.chunk_parts(g, me, rect, out)
	return out


## 지하층: 층마다 가운데가 든 청크 하나가 만들고, 걸친 이웃 청크에는 그 둘레의 길찾기 면만 넘긴다.
static func _underground_parts(g: TerrainGen, f: Dictionary, me: Vector2i, rect: Rect2, to_chunk: Transform3D, out: Dictionary) -> void:
	if (f["under"] as Dictionary).is_empty():
		return
	if CaveGen.is_cave(f):
		CaveMesh.chunk_parts(g, f, me, rect, to_chunk, out)
		return
	var levels: Array = f["under"]["levels"]
	for i in levels.size():
		var r: Rect2 = levels[i]["rect"]
		var mine := g.chunk_of_xz(to_world(f, r.get_center())) == me
		if not mine and not bounds(f, r.size * 0.5, r.get_center()).intersects(rect.grow(NAV_EDGE)):
			continue
		var data := Underground.build_level(f["def"], i, hash([f["seed"], "under", i]), "%s_u%d_" % [f["id"], i], to_chunk)
		for n: Dictionary in data["nodes"]:
			n["facility"] = f["id"]
			n["key"] = "%s_u%d" % [f["id"], i]
		if mine:
			out["buildings"].append(data)
			continue
		_add_near(out["nav"], to_chunk * (data["nav_faces"] as PackedVector3Array), g.chunk_size)


## 이 청크 둘레에 걸치는 삼각형만 더한다(좌표는 청크 기준).
static func _add_near(to: PackedVector3Array, faces: PackedVector3Array, side: float) -> void:
	var lo := -NAV_EDGE
	var hi := side + NAV_EDGE
	for k in range(0, faces.size(), 3):
		var a := faces[k]
		var b := faces[k + 1]
		var c := faces[k + 2]
		if (a.x < lo and b.x < lo and c.x < lo) or (a.x > hi and b.x > hi and c.x > hi) or (a.z < lo and b.z < lo and c.z < lo) or (a.z > hi and b.z > hi and c.z > hi):
			continue
		to.append(a)
		to.append(b)
		to.append(c)


## 건물이 선 높이(시설 땅 기준). 구덩이 바닥에 선 굴착기처럼 "y"를 적은 것만 0이 아니다.
static func stand_y(b: Dictionary) -> float:
	return float(b.get("y", 0.0))


## 멀리서도 보이는 높은 건물("far": true)들 [{chunk, data, xform(월드)}]. 청크가 내려가 있을 때 먼 풍경이 대신 그린다.
static func landmarks(g: TerrainGen) -> Array:
	var out := []
	for f: Dictionary in g.atlas.facilities() + g.atlas.places():
		var i := 0
		for b: Dictionary in f["def"]["buildings"]:
			i += 1
			if not b.get("far", false):
				continue
			var at := Vector2(b["pos"][0], b["pos"][1])
			var xf := (f["xform"] as Transform3D) * Transform3D(Basis(Vector3.UP, deg_to_rad(float(b["yaw_deg"]))), Vector3(at.x, stand_y(b), at.y))
			var data := FacilityShapes.build_shared(b["type"], hash([f["seed"], i]), "%s_b%d_" % [f["id"], i], xf)
			for n: Dictionary in data["nodes"]:
				n["facility"] = f["id"]
				n["key"] = "%s_n%d" % [f["id"], i]
			out.append({"chunk": g.chunk_of_xz(to_world(f, at)), "data": data, "xform": xf})
	return out


## 청크 밖으로 이만큼 넓혀 이웃의 벽도 길찾기 원본에 넣는다(굽기 여유 1m + 에이전트 반지름)
const NAV_EDGE := 1.6


static func _stand(g: TerrainGen, f: Dictionary, w: Vector2, yaw_deg: float, o: Vector3) -> Transform3D:
	return Transform3D(Basis(Vector3.UP, float(f["yaw"]) + deg_to_rad(yaw_deg)), Vector3(w.x - o.x, g.height(w.x, w.y), w.y - o.z))


## 담장·바닥판·모래주머니·깃대처럼 시설 전체에 걸친 것: 조각마다 가운데가 든 청크가 맡고, 청크마다 하나의 "건물"로 합친다.
static func _loose_parts(g: TerrainGen, f: Dictionary, me: Vector2i, to_chunk: Transform3D, out: Dictionary) -> void:
	var s := FacilityShapes.new()
	var edge := FacilityShapes.new()  # 이웃 청크가 맡지만 이 청크 길찾기에 걸리는 것
	var o := g.chunk_origin(me.x, me.y)
	var near := Rect2(o.x, o.z, g.chunk_size, g.chunk_size).grow(NAV_EDGE + 2.2)
	var pick := func(x: float, z: float) -> FacilityShapes:
		var w := to_world(f, Vector2(x, z))
		if g.chunk_of_xz(w) == me:
			return s
		return edge if near.has_point(w) else null
	FacilityYard.fence(f, pick)
	FacilityYard.paving(f, pick)
	FacilityYard.streets(f, pick)
	FacilityYard.apron(g, f, pick)
	FacilityYard.yard_items(f, pick)
	if not s.boxes.is_empty() or not s.tris.is_empty():
		out["buildings"].append(s.finish("yard", to_chunk))
	for b: Dictionary in edge.boxes:
		if b["nav"]:
			out["nav"].append_array(to_chunk * BuildingGen.box_tris(b["size"], b["xform"]))
