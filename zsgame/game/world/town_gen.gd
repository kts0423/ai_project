## 마을·길가 차량·소품 배치(순수 계산, 작업 스레드에서 호출). TerrainGen이 결과를 캐시한다.
## 마을 = 도로를 따라 [t0, t1] 구간, 양쪽에 필지(건물 또는 마당)가 도로를 보고 늘어선다.
## 여기서는 height()를 부르지 않는다(height가 마을을 읽으므로 되부르면 끝없이 돈다).
## 도로 자연 높이(road_height)·자연 지형(natural_height)·바이옴만 쓴다. 단 chunk_extras는 청크를 만들 때라 height를 써도 된다.
class_name TownGen
extends RefCounted

## 마을이 도로 중심에서 뻗는 최대 거리(m): 도로 반폭 + 길가 + 앞마당 + 가장 깊은 건물 + 비탈
const TOWN_DEPTH := 40.0
## 길가 차량을 고르는 도로 구간 길이(m)
const RURAL_SEGMENT := 64.0
const VEHICLE_KINDS := ["car_sports", "car_pickup", "car_truck"]


## 도로 road의 cell번째 칸 마을. 없으면 {}.
static func compute(g: TerrainGen, road: Vector2i, cell: int) -> Dictionary:
	var rn := g.roads
	var tc: Dictionary = g.cfg["roads"]["town"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, road.x, road.y, cell, "town"])
	var cell_len := float(tc["cell"])
	var half_len := float(tc["half_length"])
	var first := rn.first_town()
	var forced: bool = not first.is_empty() and first[0] == road and rn.town_cell(road, first[1]) == cell
	var t_c: float
	if forced:
		t_c = first[1]
	else:
		if rng.randf() >= rn.town_chance():
			return {}
		t_c = cell * cell_len + rng.randf_range(half_len + 30.0, cell_len - half_len - 30.0)
	var c := rn.point(road, t_c)
	if not forced:
		if not (g.kin(g.clean_biome(c.x, c.y)) in tc["biomes"]):
			return {}
		# 마을 구간 도로가 너무 가파르면 만들지 않는다
		var prev := g.road_height(rn.point(road, t_c - half_len).x, rn.point(road, t_c - half_len).y)
		var t := t_c - half_len + 10.0
		while t <= t_c + half_len + 0.01:
			var p := rn.point(road, t)
			var h := g.road_height(p.x, p.y)
			if absf(h - prev) / 10.0 > float(tc["max_grade"]):
				return {}
			if rn.is_bridge(road, t):
				return {}
			prev = h
			t += 10.0
	var town := {
		"id": "t%d_%d_%d" % [road.x, road.y, cell],
		"road": road, "t0": t_c - half_len, "t1": t_c + half_len,
		"seed": rng.randi(),
	}
	town["lots"] = _lots(g, town, tc)
	town["vehicles"] = _town_vehicles(g, town, tc)
	town["props"] = _town_props(g, town, tc)
	town["survivor"] = _survivor(town, tc, forced)
	town["pump"] = _pump(town)
	# 마을이 차지하는 영역(필지 영향 범위 + 도로 구간)
	var box := Rect2(c, Vector2.ZERO)
	var tt: float = town["t0"] - 12.0
	while tt <= float(town["t1"]) + 12.01:
		var p := rn.point(road, tt)
		box = box.expand(p - Vector2(TOWN_DEPTH, TOWN_DEPTH)).expand(p + Vector2(TOWN_DEPTH, TOWN_DEPTH))
		tt += 8.0
	for lot: Dictionary in town["lots"]:
		box = box.merge(lot["reach_rect"])
	town["bbox"] = box
	return town


## 마을 생존자 자리: 건물 필지 하나의 앞마당(문 옆, 평평한 바닥 위). 따로 정한 난수만 써서 다른 배치는 그대로.
## {key, pos(월드 XZ), face(도로 쪽 방향), seed, lot} 또는 {}.
static func _survivor(town: Dictionary, tc: Dictionary, forced: bool) -> Dictionary:
	var sc: Dictionary = tc.get("survivor", {})
	if sc.is_empty():
		return {}
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([town["seed"], "survivor"])
	if not forced and rng.randf() >= float(sc.get("chance", 0.0)):
		return {}
	var types: Array = sc.get("lot_types", [])
	var cands: Array = []
	for lot: Dictionary in town["lots"]:
		if types.has(lot["type"]):
			cands.append(lot)
	if cands.is_empty():
		return {}
	var lot: Dictionary = cands[rng.randi() % cands.size()]
	var lh: Vector2 = lot["lhalf"]
	var lx := minf(1.8, lh.x * 0.5) * (1.0 if rng.randf() < 0.5 else -1.0)
	var pos := lot_to_world(lot, lx, lh.y + 1.0)
	var face := lot_to_world(lot, lx, lh.y + 2.0) - pos
	return {"key": "%s_s" % town["id"], "pos": pos, "face": face, "seed": rng.randi(), "lot": lot["key"]}


## 손 펌프 자리: 생존자가 있는 필지면 문을 사이에 둔 반대쪽, 없으면 첫 건물 필지의 앞마당. {pos, yaw} 또는 {}.
static func _pump(town: Dictionary) -> Dictionary:
	var s: Dictionary = town["survivor"]
	for lot: Dictionary in town["lots"]:
		if lot["type"] == "yard" or not s.is_empty() and lot["key"] != s["lot"]:
			continue
		var lh: Vector2 = lot["lhalf"]
		var lx := minf(2.2, lh.x * 0.6)
		if not s.is_empty() and lot_to_world(lot, lx, lh.y + 1.0).distance_to(s["pos"]) < lot_to_world(lot, -lx, lh.y + 1.0).distance_to(s["pos"]):
			lx = -lx
		var pos := lot_to_world(lot, lx, lh.y + 0.9)
		var face := lot_to_world(lot, lx, lh.y + 1.9) - pos
		return {"pos": pos, "yaw": atan2(face.x, face.y)}
	return {}


## 필지: 양쪽에 도로를 보고 늘어선다. 이웃 필지의 평평한 바닥(여유 폭 포함) 사이는 비탈 폭 이상 띄운다
## (그래야 한 필지의 비탈이 다른 필지 바닥을 기울이지 않는다).
static func _lots(g: TerrainGen, town: Dictionary, tc: Dictionary) -> Array:
	var rn := g.roads
	var road: Vector2i = town["road"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([town["seed"], "lots"])
	var m := float(g.bcfg["pad_margin"])
	var f := float(g.bcfg["pad_falloff"])
	var gap := float(tc["lot_gap"])
	var setback := float(tc["setback"])
	var weights: Dictionary = tc["lot_types"]
	var yard_size: Array = tc["yard_size"]
	var out: Array = []
	var idx := 0
	var towers := 0
	for side: float in [-1.0, 1.0]:
		var t: float = float(town["t0"]) + rng.randf_range(0.0, 6.0)
		while true:
			var type := TerrainGen.pick_weighted(rng, weights)
			var yard := type == "yard"
			var size := Vector2(float(yard_size[0]), float(yard_size[1])) if yard \
				else Vector2(float(g.bcfg["types"][type]["size"][0]), float(g.bcfg["types"][type]["size"][1]))
			var t_mid := t + size.x * 0.5 + m
			if t_mid + size.x * 0.5 + m > float(town["t1"]):
				break
			idx += 1
			var lot := _make_lot(g, town, type, side, t_mid, size, idx, setback)
			if not lot.is_empty():
				lot["props"] = _lot_props(lot, rng, towers == 0)
				if yard and towers == 0 and _has_model(lot["props"], "water_tower"):
					towers += 1
				out.append(lot)
			t = t_mid + size.x * 0.5 + m + f + gap
	return out


static func _has_model(props: Array, model: String) -> bool:
	for p: Dictionary in props:
		if p["model"] == model:
			return true
	return false


static func _make_lot(g: TerrainGen, town: Dictionary, type: String, side: float, t: float, size: Vector2, idx: int, setback: float) -> Dictionary:
	var rn := g.roads
	var road: Vector2i = town["road"]
	var m := float(g.bcfg["pad_margin"])
	var f := float(g.bcfg["pad_falloff"])
	var p := rn.point(road, t)
	var nrm := rn.normal(road, t)
	# 앞(+Z, 문)이 도로를 본다. 평평한 바닥(여유 폭 포함) 앞 끝 = 도로 보호 폭 + 앞마당(setback)
	var front := rn.half_width + rn.shoulder + rn.protect + setback
	var center := p + nrm * side * (front + m + size.y * 0.5)
	var to_road := -nrm * side
	var yaw := atan2(to_road.x, to_road.y)
	var cs := Vector2(cos(yaw), sin(yaw))
	var lhalf := size * 0.5
	var half := Vector2(absf(cs.x) * lhalf.x + absf(cs.y) * lhalf.y, absf(cs.y) * lhalf.x + absf(cs.x) * lhalf.y)
	var id := "%s_l%d" % [town["id"], idx]
	var lot := {
		"type": type, "yard": type == "yard", "center": center, "yaw": yaw, "cs": cs, "lhalf": lhalf, "half": half,
		"side": side, "t": t, "front": front + m + size.y * 0.5, "road_hw": rn.half_width, "key": id, "id_prefix": id + "_box",
		"seed": hash([town["seed"], idx]),
	}
	if not g.atlas.site_clear_of_roads(lot, m):
		return {}
	if g.island != null and g.atlas.river_near(Rect2(center - half, half * 2.0).grow(m + f)):
		return {}
	var pad_h := g.road_height(center.x, center.y)
	for q in g.atlas.rect_points(lot, 0.0):
		if absf(g.natural_height(q.x, q.y) - pad_h) > float(g.bcfg["max_pad_range"]) + 1.0:
			return {}  # 자연 지형과 너무 달라 절벽처럼 깎이는 자리
	var cx := floori(center.x / g.chunk_size)
	var cz := floori(center.y / g.chunk_size)
	lot["pad_h"] = pad_h
	lot["cx"] = cx
	lot["cz"] = cz
	lot["origin"] = Vector3(center.x - cx * g.chunk_size, pad_h, center.y - cz * g.chunk_size)
	lot["reach_rect"] = Rect2(center - half, half * 2.0).grow(m + f + 0.01)
	return lot


## 필지 기준(지역: +Z = 도로 쪽, 중심 원점) 좌표를 월드 XZ로.
static func lot_to_world(lot: Dictionary, lx: float, lz: float) -> Vector2:
	var c: Vector2 = lot["center"]
	var cs: Vector2 = lot["cs"]
	return c + Vector2(cs.x, -cs.y) * lx + Vector2(cs.y, cs.x) * lz


static func _prop(lot: Dictionary, model: String, lx: float, lz: float, local_yaw: float) -> Dictionary:
	return {"model": model, "pos": lot_to_world(lot, lx, lz), "yaw": float(lot["yaw"]) + local_yaw}


## 필지 소품: 앞 길가 소화전·쓰레기봉투, 차고 옆 타이어·드럼통, 마당의 컨테이너·팔레트·급수탑.
static func _lot_props(lot: Dictionary, rng: RandomNumberGenerator, allow_tower: bool) -> Array:
	var out: Array = []
	var lh: Vector2 = lot["lhalf"]
	var front: float = lot["front"]  # 필지 중심에서 도로 중심까지
	var hw: float = lot["road_hw"]
	var curb := front - hw - 1.6  # 도로 가장자리에서 1.6m(길가 안쪽, 평평한 도로 높이)
	if rng.randf() < 0.3:
		out.append(_prop(lot, "hydrant", (lh.x + 0.6) * (1.0 if rng.randf() < 0.5 else -1.0), curb, rng.randf_range(-0.3, 0.3)))
	if rng.randf() < 0.55:
		var sx := lh.x - 1.0 if rng.randf() < 0.5 else -lh.x + 1.0
		for i in rng.randi_range(1, 3):
			out.append(_prop(lot, "trash_bag" if rng.randf() < 0.6 else "trash_bags", sx + rng.randf_range(-0.8, 0.8), front - hw - 3.6 + rng.randf_range(-0.4, 0.4), rng.randf() * TAU))
	match str(lot["type"]):
		"garage":
			var sx := lh.x + 0.75 if rng.randf() < 0.5 else -lh.x - 0.75
			out.append(_prop(lot, "wheels_stack", sx, -lh.y * 0.4, rng.randf() * TAU))
			if rng.randf() < 0.6:
				out.append(_prop(lot, "barrel", sx, lh.y * 0.3, rng.randf() * TAU))
		"yard":
			var tower := allow_tower and rng.randf() < 0.7
			var cont := "container_green" if rng.randf() < 0.5 else "container_red"
			out.append(_prop(lot, cont, 2.0 if tower else rng.randf_range(-1.5, 1.5), -lh.y + 1.6, rng.randf_range(-0.08, 0.08)))
			if tower:
				out.append(_prop(lot, "water_tower", -lh.x + 1.8, 1.2, rng.randf() * TAU))
			for i in rng.randi_range(2, 4):
				out.append(_prop(lot, "pallet" if rng.randf() < 0.6 else "pallet_broken", rng.randf_range(-lh.x + 1.0, lh.x - 1.0), rng.randf_range(0.6, lh.y - 0.6), rng.randf() * TAU))
			if rng.randf() < 0.7:
				out.append(_prop(lot, "wheels_stack", rng.randf_range(-lh.x + 1.0, lh.x - 1.0), lh.y - 0.5, rng.randf() * TAU))
			for i in rng.randi_range(0, 2):
				out.append(_prop(lot, "barrel", rng.randf_range(-lh.x + 0.8, lh.x - 0.8), rng.randf_range(-0.5, 1.5), rng.randf() * TAU))
			if rng.randf() < 0.5:
				out.append(_prop(lot, "pipes", lh.x - 1.0, rng.randf_range(-1.0, 2.0), PI * 0.5 + rng.randf_range(-0.2, 0.2)))
			for i in rng.randi_range(0, 3):
				out.append(_prop(lot, "cinder_block", rng.randf_range(-lh.x + 0.5, lh.x - 0.5), rng.randf_range(-0.5, lh.y - 0.4), rng.randf() * TAU))
	return out


static func _yaw_toward(dir: Vector2) -> float:
	return atan2(dir.x, dir.y)


## 다른 도로(교차로)에서 충분히 떨어졌는지.
static func _clear_of_other_roads(g: TerrainGen, road: Vector2i, pos: Vector2, need: float) -> bool:
	for r in g.roads.roads_near(pos.x, pos.y, pos.x, pos.y, need + 2.0):
		if r != road and g.roads.distance(r, pos.x, pos.y) < need:
			return false
	return true


## 마을 소품: 가로등(양쪽 번갈아), 양 끝 마을 표지판과 바리케이드, 필지 소품.
static func _town_props(g: TerrainGen, town: Dictionary, tc: Dictionary) -> Array:
	var rn := g.roads
	var road: Vector2i = town["road"]
	var hw := rn.half_width
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([town["seed"], "props"])
	var out: Array = []
	var spacing := float(tc["light_spacing"])
	var t: float = float(town["t0"]) + 6.0
	var side := 1.0
	while t <= float(town["t1"]) - 4.0:
		var nrm := rn.normal(road, t)
		var pos := rn.point(road, t) + nrm * side * (hw + 1.0)
		if _clear_of_other_roads(g, road, pos, hw + rn.shoulder + 1.0):
			out.append({"model": "street_light", "pos": pos, "yaw": _yaw_toward(-nrm * side)})
		side = -side
		t += spacing * 0.5
	# 마을 입구 표지판(들어오는 쪽에서 보이게, 팔이 도로 위로)과 한쪽 차로 바리케이드
	for e: Array in [[float(town["t0"]) - 6.0, 1.0, 1.0], [float(town["t1"]) + 6.0, -1.0, -1.0]]:
		var te: float = e[0]
		var s: float = e[1]
		var nrm := rn.normal(road, te)
		var pos := rn.point(road, te) + nrm * s * (hw + 1.4)
		if _clear_of_other_roads(g, road, pos, hw + rn.shoulder + 2.0):
			var away := nrm * s
			out.append({"model": "town_sign", "pos": pos, "yaw": atan2(-away.y, away.x)})
		if rng.randf() < 0.5:
			var tb := te + 9.0 * float(e[2])
			var nb := rn.normal(road, tb)
			var lane := 1.0 if rng.randf() < 0.5 else -1.0
			if _clear_of_other_roads(g, road, rn.point(road, tb), hw + 6.0):
				for i in 2:
					var p := rn.point(road, tb) + nb * lane * (hw * 0.5 + (i - 0.5) * 1.7)
					out.append({"model": "barrier" if i == 0 else "barrier_low", "pos": p, "yaw": atan2(-nb.y, nb.x) + rng.randf_range(-0.15, 0.15), "road": road})
	for lot: Dictionary in town["lots"]:
		out.append_array(lot["props"])
	for v: Dictionary in town["vehicles"]:
		out.append_array(v["props"])
	return out


## 차량 하나(도로 위). crashed면 길가 쪽으로 비스듬히. 다른 도로(교차로)와 가까우면 {}.
static func _vehicle(g: TerrainGen, road: Vector2i, t: float, rng: RandomNumberGenerator, id: String, kinds: Dictionary) -> Dictionary:
	var rn := g.roads
	var hw := rn.half_width
	var lane := 1.0 if rng.randf() < 0.5 else -1.0
	var crashed := rng.randf() < 0.3
	var lateral := lane * (hw + 0.3 if crashed else hw * 0.5 + rng.randf_range(-0.3, 0.3))
	var jitter := rng.randf_range(-0.55, 0.55) if crashed else rng.randf_range(-0.18, 0.18)
	var kind := TerrainGen.pick_weighted(rng, kinds)
	var tan := rn.tangent(road, t) * (-lane)  # 오른쪽 통행: +쪽 차로는 t가 줄어드는 방향
	var pos := rn.point(road, t) + rn.normal(road, t) * lateral
	var yaw := _yaw_toward(tan) + jitter
	var cones: Array = []
	if rng.randf() < 0.35:
		var back := Vector2(sin(yaw), cos(yaw)) * -3.6
		var right := Vector2(cos(yaw), -sin(yaw))
		for i in rng.randi_range(2, 3):
			cones.append({"model": "cone" if rng.randf() < 0.5 else "cone_striped", "pos": pos + back + right * rng.randf_range(-1.2, 1.2), "yaw": rng.randf() * TAU, "road": road})
	if not _clear_of_other_roads(g, road, pos, hw + 8.0):
		return {}
	return {"id": id, "kind": kind, "pos": pos, "yaw": yaw, "seed": rng.randi(), "road": road, "props": cones}


static func _town_vehicles(g: TerrainGen, town: Dictionary, tc: Dictionary) -> Array:
	var vcfg: Dictionary = g.cfg["roads"]["vehicles"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([town["seed"], "vehicles"])
	var length := float(town["t1"]) - float(town["t0"])
	var n := int(round(length / 100.0 * float(vcfg["town_per_100m"]) * rng.randf_range(0.7, 1.3)))
	var out: Array = []
	for i in n:
		var t := rng.randf_range(float(town["t0"]) + 8.0, float(town["t1"]) - 8.0)
		var v := _vehicle(g, town["road"], t, rng, "%s_v%d" % [town["id"], i], vcfg["kinds"])
		if v.is_empty() or _too_close(v, out):
			continue
		out.append(v)
	return out


static func _too_close(v: Dictionary, others: Array) -> bool:
	for o: Dictionary in others:
		if (o["pos"] as Vector2).distance_to(v["pos"]) < 7.5:
			return true
	return false


## 마을 밖 길가 차량: 도로 구간(64m)마다 확률로 한 대.
static func rural_vehicle(g: TerrainGen, road: Vector2i, seg: int) -> Dictionary:
	var vcfg: Dictionary = g.cfg["roads"]["vehicles"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([g.seed_value, road.x, road.y, seg, "car"])
	if rng.randf() >= float(vcfg["rural_chance"]):
		return {}
	var t := seg * RURAL_SEGMENT + rng.randf_range(4.0, RURAL_SEGMENT - 4.0)
	var tw := g.atlas.town(road, g.roads.town_cell(road, t))
	if not tw.is_empty() and t > float(tw["t0"]) - 30.0 and t < float(tw["t1"]) + 30.0:
		return {}  # 마을 안 차량은 마을이 정한다
	for f: Dictionary in g.atlas.facilities() + g.atlas.places():
		if f.get("road") == road and absf(t - float(f["t"])) < 16.0:
			return {}  # 시설 진입로 앞은 비운다
	return _vehicle(g, road, t, rng, "v%d_%d_%d" % [road.x, road.y, seg], vcfg["kinds"])


## 청크에 놓일 차량·소품(중심이 이 청크 안인 것). 좌표는 청크 기준, 높이는 지형·도로 면에 맞춘다.
## vehicles: [{id, kind, xform, seed}], props: [{model, xform}]
static func chunk_extras(g: TerrainGen, cx: int, cz: int) -> Dictionary:
	var o := g.chunk_origin(cx, cz)
	var rect := Rect2(o.x, o.z, g.chunk_size, g.chunk_size)
	var me := Vector2i(cx, cz)
	var vehicles: Array = []
	var props: Array = []
	var world_props: Array = []
	var survivors: Array = []
	var pumps: Array = []
	for t: Dictionary in g.atlas.towns_near(rect):
		for v: Dictionary in t["vehicles"]:
			if _owner(g, v["pos"]) == me:
				vehicles.append(_place_vehicle(g, v, o))
		world_props.append_array(t["props"])
		var s: Dictionary = t.get("survivor", {})
		if not s.is_empty() and _owner(g, s["pos"]) == me:
			var sp: Vector2 = s["pos"]
			survivors.append({"key": s["key"], "seed": s["seed"], "face": s["face"], "pos": Vector3(sp.x - o.x, g.height(sp.x, sp.y), sp.y - o.z)})
		var w: Dictionary = t.get("pump", {})
		if not w.is_empty() and _owner(g, w["pos"]) == me:
			var wp: Vector2 = w["pos"]
			pumps.append(Transform3D(Basis(Vector3.UP, float(w["yaw"])), Vector3(wp.x - o.x, g.height(wp.x, wp.y), wp.y - o.z)))
	var rn := g.roads
	for road in rn.roads_near(rect.position.x, rect.position.y, rect.end.x, rect.end.y, rn.half_width + 4.0):
		for s in rn.steps_in(road, rect.grow(8.0), RURAL_SEGMENT):
			var v := rural_vehicle(g, road, s)
			if v.is_empty():
				continue
			if _owner(g, v["pos"]) == me:
				vehicles.append(_place_vehicle(g, v, o))
			world_props.append_array(v["props"])
	for p: Dictionary in world_props:
		if _owner(g, p["pos"]) == me:
			props.append(_place_prop(g, p, o))
	return {"vehicles": vehicles, "props": props, "survivors": survivors, "pumps": pumps}


static func _owner(g: TerrainGen, pos: Vector2) -> Vector2i:
	return Vector2i(floori(pos.x / g.chunk_size), floori(pos.y / g.chunk_size))


## 아스팔트 위인지(그 도로의 띄운 높이만큼 올린다).
static func _surface_y(g: TerrainGen, pos: Vector2) -> float:
	var y := g.height(pos.x, pos.y)
	var rn := g.roads
	var best := 0.0
	for r in rn.roads_near(pos.x, pos.y, pos.x, pos.y, rn.half_width + 1.0):
		if rn.distance(r, pos.x, pos.y) <= rn.half_width:
			if rn.is_bridge(r, rn.t_at(r, pos.x, pos.y)):
				y = maxf(y, g.road_height(pos.x, pos.y))
			best = maxf(best, rn.lift(r))
	return y + best


static func _place_vehicle(g: TerrainGen, v: Dictionary, o: Vector3) -> Dictionary:
	var pos: Vector2 = v["pos"]
	var y := _surface_y(g, pos)
	var n := g.road_normal(pos.x, pos.y)
	var yaw: float = v["yaw"]
	var fwd := Vector3(sin(yaw), 0.0, cos(yaw))
	var z := (fwd - n * fwd.dot(n)).normalized()
	var x := n.cross(z)
	return {"id": v["id"], "kind": v["kind"], "seed": v["seed"], "xform": Transform3D(Basis(x, n, z), Vector3(pos.x - o.x, y, pos.y - o.z))}


static func _place_prop(g: TerrainGen, p: Dictionary, o: Vector3) -> Dictionary:
	var pos: Vector2 = p["pos"]
	return {"model": p["model"], "xform": Transform3D(Basis(Vector3.UP, float(p["yaw"])), Vector3(pos.x - o.x, _surface_y(g, pos), pos.y - o.z))}
