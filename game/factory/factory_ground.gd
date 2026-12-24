## 기계가 선 자리: 지붕·비·눈·바람, 가까운 나무·광맥·길·강.
class_name FactoryGround
extends RefCounted

var fs: FactorySystem

## 풍력: 이 거리 안에서 옆이 막힌 만큼 바람을 덜 받고, 높은 곳일수록 더 받는다
const WIND_CLEAR := 8.0
const WIND_RAYS := 8
const WIND_LOW := 0.8
const WIND_HIGH := 1.4
const WIND_HIGH_Y := 90.0
var sky_left := 0.0


func _init(f: FactorySystem) -> void:
	fs = f


## 빗물 받이·텃밭마다 위로 광선을 쏴서 지붕(바닥·건물·바위 등)에 가렸는지 정한다. 풍력 발전기의 자리와 자동문 장치 곁의 문도 함께 살핀다.
func update_cover() -> void:
	if not fs.is_inside_tree():
		return
	var space := fs.get_world_3d().direct_space_state
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		if bool(m.def.get("wind", false)):
			m.site = _wind_site(m, space)
			continue
		if m.def.has("trees"):
			_update_tree_site(m, space)
			continue
		if m.def.has("vein"):
			_update_vein_site(m, space)
			continue
		if m.def.has("grid"):
			m.site = 1.0 if _road_near(m.pos, float(m.def["grid"]["range"])) else 0.0
			continue
		if m.def.has("river"):
			m.site = 1.0 if _river_near(m.pos, float(m.def["river"]["range"])) else 0.0
			continue
		if m.def.has("door_opener"):
			fs.doors[id] = fs.doors_near(m)
			m.wanted = not (fs.doors[id] as Array).is_empty()
			continue
		if not (m.def.has("rain") or m.def.has("garden")):
			continue
		var p := fs.machine_piece(id)
		if p == null or not p.is_inside_tree():
			continue
		var from := p.global_position + Vector3.UP * (MachineDB.size_of(m.type).y + 0.05)
		var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * FactorySystem.SKY_RAY, FactorySystem.SKY_MASK, [p.get_rid()])
		m.covered = not space.intersect_ray(q).is_empty()
		m.rain_share = _rain_share(m.pos)
		if m.def.has("garden"):
			m.chilly = _is_snowy(m.pos)


## 비가 올 때 이 자리에 떨어지는 몫: 눈 지대는 눈이라 절반만 모이고, 마른 땅에는 내리지 않는다.
func _rain_share(pos: Vector3) -> float:
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null:
		return 1.0
	return float({"snow": 0.5, "dry": 0.0}.get(cm.gen.falls_as(pos.x, pos.z), 1.0))


## 눈 덮인 곳인가(바깥 텃밭이 더디게 자란다).
func _is_snowy(pos: Vector3) -> bool:
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm != null and cm.gen != null and (cm.gen.biome(pos.x, pos.z) == "snow" or cm.gen.climate(pos.x, pos.z).x > 0.5)


## 풍력 발전기가 놓인 자리의 바람: 높을수록 세고, 바람개비 높이에서 둘레가 막힌 만큼 약하다. 위가 막히면 거의 돌지 않는다.
func _wind_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> float:
	var p := fs.machine_piece(m.id)
	if p == null or not p.is_inside_tree():
		return 1.0
	var hub := p.global_position + Vector3.UP * PowerLook.HUB_HEIGHT
	var open := 0
	for i in WIND_RAYS:
		var dir := Vector3.RIGHT.rotated(Vector3.UP, TAU * i / WIND_RAYS)
		if space.intersect_ray(PhysicsRayQueryParameters3D.create(hub, hub + dir * WIND_CLEAR, FactorySystem.SKY_MASK, [p.get_rid()])).is_empty():
			open += 1
	var high := lerpf(WIND_LOW, WIND_HIGH, clampf(p.global_position.y / WIND_HIGH_Y, 0.0, 1.0))
	if not space.intersect_ray(PhysicsRayQueryParameters3D.create(hub, hub + Vector3.UP * FactorySystem.SKY_RAY, FactorySystem.SKY_MASK, [p.get_rid()])).is_empty():
		return 0.1
	return high * lerpf(0.3, 1.0, float(open) / WIND_RAYS)


## 자동 벌목기: 둘레에 서 있는 나무 수(full그루면 가장 빠름). 지형이 내려가 있는 동안에는 마지막으로 센 값을 그대로 쓴다.
func _update_tree_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> void:
	var r := float(m.def["trees"]["range"])
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		for corner: Vector3 in [Vector3(-r, 0, -r), Vector3(r, 0, -r), Vector3(-r, 0, r), Vector3(r, 0, r)]:
			if cm.chunk_at(m.pos + corner) == null:
				return
	var q := PhysicsShapeQueryParameters3D.new()
	var zone := CylinderShape3D.new()
	zone.radius = r
	zone.height = 24.0
	q.shape = zone
	q.transform = Transform3D(Basis.IDENTITY, m.pos)
	q.collision_mask = 2
	var trees := 0
	for hit in space.intersect_shape(q, 160):
		var node := hit["collider"] as ResourceNode
		if node != null and HarvestDB.gives_wood(node.kind) and node.remaining > 0:
			trees += 1
	m.site = clampf(float(trees) / float(m.def["trees"]["full"]), 0.0, 1.0)


## 광맥 채굴기: 둘레에서 가장 가까운 광맥의 광석을 캔다(광맥을 손으로 다 캐도 깊은 곳은 남아 있다). 지형이 내려가 있으면 마지막 값을 쓴다.
func _update_vein_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> void:
	var r := float(m.def["vein"]["range"])
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if m.vein != "" and cm != null and cm.chunk_at(m.pos) == null:
		return
	var q := PhysicsShapeQueryParameters3D.new()
	var zone := CylinderShape3D.new()
	zone.radius = r
	zone.height = 12.0
	q.shape = zone
	q.transform = Transform3D(Basis.IDENTITY, m.pos)
	q.collision_mask = 2
	var near := INF
	var found := ""
	for hit in space.intersect_shape(q, 64):
		var node := hit["collider"] as ResourceNode
		if node == null or not m.def["vein"]["kinds"].has(node.kind):
			continue
		var d := node.global_position.distance_to(m.pos)
		if d < near:
			near = d
			found = str(m.def["vein"]["kinds"][node.kind])
	if not found.is_empty():  # 한 번 뚫은 자리는 광맥이 다시 자라는 동안에도 계속 캔다
		m.vein = found
	m.site = 1.0 if m.vein != "" else 0.0


## 도로 가운데까지 reach(m) 안인지(전력 인입함).
func _road_near(pos: Vector3, reach: float) -> bool:
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null or cm.gen.roads == null:
		return false
	var rn := cm.gen.roads
	for road in rn.roads_near(pos.x, pos.z, pos.x, pos.z, reach + 20.0):
		if rn.distance(road, pos.x, pos.z) <= reach:
			return true
	return false


## 이 둘레에 물이 흐르는 강이 있는가(바닷물은 못 쓴다).
func _river_near(pos: Vector3, reach: float) -> bool:
	var cm := fs.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null or cm.gen.island == null:
		return false
	for ring: float in [0.0, 0.5, 1.0]:
		for i in 12:
			var p := pos + Vector3.RIGHT.rotated(Vector3.UP, TAU * i / 12.0) * reach * ring
			var w := cm.gen.island.river_surface(p.x, p.z)
			if w > pos.y - 6.0 and cm.gen.height(p.x, p.z) < w - 0.1:
				return true
	return false
