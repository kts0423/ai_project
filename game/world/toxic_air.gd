## 독한 공기: 오염 지대(TerrainGen.toxic_at)와 터진 독가스 구름(GasCloud)을 합친, 그 자리 공기의 독한 정도.
## 정화탑이 도는 동안(FacilitySystem) 지대의 공기는 맑고, 지하(역·굴·지하층)에는 스며들지 않는다.
class_name ToxicAir
extends RefCounted

const RISES := 25.0  # 땅에서 이 높이 위로는 옅어진다(m)


## p의 공기 0~1(가스 구름 속에서는 1을 넘기도 한다). gen이 없으면 구름만 본다.
static func at(tree: SceneTree, gen: TerrainGen, p: Vector3) -> float:
	return zone_at(tree, gen, p) + GasCloud.strength_at(tree, p)


static func zone_at(tree: SceneTree, gen: TerrainGen, p: Vector3) -> float:
	if gen == null:
		return 0.0
	var t := gen.toxic_at(p.x, p.z)
	if t <= 0.0 or not gen.atlas.basement_at(p).is_empty():
		return 0.0
	return t * (1.0 - cleaned(tree, gen, p)) * (1.0 - smoothstep(RISES, RISES + 20.0, p.y - gen.height(p.x, p.z)))


## 정화된 정도: 그 지대의 정화탑이 돌고 있으면 1.
static func cleaned(tree: SceneTree, gen: TerrainGen, p: Vector3) -> float:
	var sys := FacilitySystem.find(tree)
	if sys == null:
		return 0.0
	var best := {}
	var near := INF
	for z: Dictionary in gen.toxic_zones():
		var d := (z["center"] as Vector2).distance_squared_to(Vector2(p.x, p.z))
		if d < near:
			near = d
			best = z
	return 1.0 if not best.is_empty() and sys.power(best["id"]) == FacilitySystem.POWER_ON else 0.0
