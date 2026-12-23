## 월드 판 3의 도로망: 섬 일주 도로와 산길(IslandMap이 정한 꺾은선)을 격자 도로망(RoadNet)과 같은 방법으로 쓰게 한다.
## 도로 하나 = Vector2i(2, 길 번호), t = 길을 따라간 거리(m).
class_name IslandRoads
extends RoadNet

const AXIS := 2

var map: IslandMap


func _init(road_cfg: Dictionary, island: IslandMap) -> void:
	super(road_cfg, island.seed_value)
	map = island
	falloff = float(island.cfg["roads"]["falloff"][1])


func line(road: Vector2i) -> PathLine:
	return map.roads.lines[road.y]


func point(road: Vector2i, t: float) -> Vector2:
	return line(road).point(t)


func tangent(road: Vector2i, t: float) -> Vector2:
	return line(road).tangent(t)


## 진행 방향의 오른쪽(+쪽).
func normal(road: Vector2i, t: float) -> Vector2:
	return line(road).tangent(t).orthogonal() * -1.0


func t_at(road: Vector2i, x: float, z: float) -> float:
	for e: Array in map.roads.near(x, z, road.y):
		return e[2]
	return INF


## 가운데 선에서 떨어진 거리(48m 밖이면 INF).
func distance(road: Vector2i, x: float, z: float) -> float:
	for e: Array in map.roads.near(x, z, road.y):
		return e[1]
	return INF


func roads_near(x0: float, z0: float, x1: float, z1: float, pad: float) -> Array[Vector2i]:
	var out: Array[Vector2i] = []
	if x0 == x1 and z0 == z1 and pad < map.roads.reach:
		for e: Array in map.roads.near(x0, z0):
			if e[1] <= pad:
				out.append(Vector2i(AXIS, e[0]))
		return out
	var found := map.roads.segments_in(Rect2(x0, z0, x1 - x0, z1 - z0).grow(pad))
	for li: int in found:
		out.append(Vector2i(AXIS, li))
	return out


func nearest(roads: Array[Vector2i], x: float, z: float) -> Dictionary:
	var best := INF
	var best_road := Vector2i(-1, 0)
	for e: Array in map.roads.near(x, z):
		var road := Vector2i(AXIS, e[0])
		if e[1] < best and roads.has(road):
			best = e[1]
			best_road = road
	return {"road": best_road, "d": best}


func steps_in(road: Vector2i, rect: Rect2, step: float) -> PackedInt32Array:
	var out := PackedInt32Array()
	var found := map.roads.segments_in(rect)
	if not found.has(road.y):
		return out
	var last := floori(line(road).length() / step + 0.001)
	var prev := -1
	for s: int in found[road.y]:
		for i in range(floori(s * PathLine.STEP / step), ceili((s + 1) * PathLine.STEP / step)):
			if i > prev and i < last:
				out.append(i)
				prev = i
	return out


## 도로를 띄우는 높이: 길마다 조금씩 달리해 갈림길에서 두 띠가 깜박이지 않게.
func lift(road: Vector2i) -> float:
	return float(cfg["lift"]) + 0.02 * (road.y % 3)


func is_bridge(road: Vector2i, t: float) -> bool:
	var l := line(road)
	return l.ground[mini(int(l.wrap_t(t) / PathLine.STEP), l.ground.size() - 2)] < 0.999


# ---------------------------------------------------------------- 마을 칸

func town_cell_count(road: Vector2i) -> int:
	return floori(line(road).length() / float(cfg["town"]["cell"]))


func town_cell(road: Vector2i, t: float) -> int:
	return mini(floori(t / float(cfg["town"]["cell"])), town_cell_count(road) - 1)


func town_chance() -> float:
	return float(map.cfg["roads"]["town_chance"])


## 첫 마을 자리 [도로, t]: 시작 집 뒤 도로에서 동쪽으로 first.t m(판 2와 같은 곳).
func first_town() -> Array:
	var road := Vector2i(AXIS, 0)
	return [road, t_at(road, float(cfg["town"]["first"]["t"]), float(map.cfg["roads"]["start_z"]))]
