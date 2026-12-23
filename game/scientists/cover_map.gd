## 엄폐 자리 지도: 격자 칸마다 걸을 수 있는 자리 하나를 잡고, 여덟 방향으로 무엇이 가려 주는지 재어 둔다.
## 시설마다 손으로 찍지 않고 실제 벽·차·모래주머니·지하 방에서 재므로, 새 시설을 더해도 고칠 것이 없다.
## 재는 일은 한 프레임에 CELLS_PER_FRAME칸씩 나눠 하고(끊김 방지), 결과는 계속 들고 있는다.
## 움직이는 배 위(deck)에서는 칸을 배 기준 좌표로 적어 두고, 광선을 쏠 때와 답을 줄 때만 월드 좌표로 바꾼다.
class_name CoverMap
extends RefCounted

const CELL := 1.5
const LEVEL := 3.0  # 층 구분 높이
const DIRS := 8
const LOW := 0.75  # 숙인 몸을 가리는 높이
const HIGH := 1.5  # 선 눈높이
const REACH := 1.25  # 이 안에 막는 것이 있어야 엄폐로 친다
const LEANS := [0.9, 1.45, 2.0]  # 모퉁이에서 옆으로 나가 쏘는 거리(가까운 것부터)
const CELLS_PER_FRAME := 10
const MAX_CELLS := 9000
const CHECK_BEST := 6  # 점수가 좋은 이만큼만 실제로 가려지는지 광선으로 확인한다
const MASK := Creature.LAYER_WORLD | Creature.LAYER_STRUCTURE

var tree: SceneTree
var cells: Dictionary = {}  # Vector3i -> {} (쓸 수 없음) 또는 {pos, low, high(방향 비트)}
## 이 지도가 붙은 배(없으면 땅)
var deck: CargoShip = null
var _queue: Array[Vector3i] = []
var _queued: Dictionary = {}
var _queue_y: Dictionary = {}


func _init(p_tree: SceneTree, p_deck: CargoShip = null) -> void:
	tree = p_tree
	deck = p_deck


func to_grid(p: Vector3) -> Vector3:
	return p if deck == null else deck.global_transform.affine_inverse() * p


func to_world(p: Vector3) -> Vector3:
	return p if deck == null else deck.global_transform * p


func _covered(space: PhysicsDirectSpaceState3D, a: Vector3, b: Vector3) -> bool:
	return AreaHit.is_covered(space, to_world(a), to_world(b))


## p 둘레 r칸 안의 숨을 자리들(월드 좌표).
func spots_around(p: Vector3, r: int) -> Array[Vector3]:
	var out: Array[Vector3] = []
	var c := key_of(to_grid(p))
	for dz in range(-r, r + 1):
		for dx in range(-r, r + 1):
			var cell: Dictionary = cells.get(Vector3i(c.x + dx, c.y, c.z + dz), {})
			if not cell.is_empty():
				out.append(to_world(cell["pos"]))
	return out


static func key_of(p: Vector3) -> Vector3i:
	return Vector3i(floori(p.x / CELL), roundi(p.y / LEVEL), floori(p.z / CELL))


static func octant(dir: Vector3) -> int:
	return posmod(roundi(atan2(dir.z, dir.x) / (TAU / DIRS)), DIRS)


static func direction(i: int) -> Vector3:
	var a := i * TAU / DIRS
	return Vector3(cos(a), 0, sin(a))


## center 둘레를 재어 두라고 줄 세운다(이미 잰 칸은 건너뜀, 가까운 칸부터).
func request(center: Vector3, radius: float) -> void:
	if cells.size() > MAX_CELLS:
		cells.clear()
	center = to_grid(center)
	var c := key_of(center)
	var n := ceili(radius / CELL)
	var fresh: Array[Vector3i] = []
	for dz in range(-n, n + 1):
		for dx in range(-n, n + 1):
			if dx * dx + dz * dz > n * n:
				continue
			var k := Vector3i(c.x + dx, c.y, c.z + dz)
			if cells.has(k) or _queued.has(k):
				continue
			_queued[k] = true
			_queue_y[k] = center.y
			fresh.append(k)
	fresh.sort_custom(func(a: Vector3i, b: Vector3i) -> bool: return (a - c).length_squared() < (b - c).length_squared())
	_queue.append_array(fresh)


func pending() -> int:
	return _queue.size()


## 한 프레임 몫을 잰다.
func step(space: PhysicsDirectSpaceState3D, budget := CELLS_PER_FRAME) -> void:
	var n := mini(budget, _queue.size())
	for i in n:
		var k := _queue[i]
		# 아직 길찾기가 준비되지 않은 칸은 적어 두지 않는다. 적으면 준비된 뒤에도 못 쓰는 칸으로 남는다.
		if is_ready_at(Vector3((k.x + 0.5) * CELL, _queue_y[k], (k.z + 0.5) * CELL)):
			cells[k] = _measure(space, k, _queue_y[k])
		_queued.erase(k)
		_queue_y.erase(k)
	_queue = _queue.slice(n)


## 건축물이 바뀐 곳의 칸을 잊는다(크기 0이면 모두).
func forget(area: Rect2) -> void:
	if area.size == Vector2.ZERO:
		cells.clear()
		return
	var a := area.grow(REACH + CELL)
	for k: Vector3i in cells.keys():
		if a.has_point(Vector2((k.x + 0.5) * CELL, (k.z + 0.5) * CELL)):
			cells.erase(k)


## want가 있는 청크의 길찾기를 물을 수 있는지(청크가 없는 시험장은 늘 참).
func is_ready_at(want: Vector3) -> bool:
	if deck != null:
		return deck.is_nav_ready()
	var cm := tree.get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null:
		return true
	var chunk := cm.chunk_at(want)
	return chunk != null and chunk.is_nav_synced()


func _measure(space: PhysicsDirectSpaceState3D, k: Vector3i, y: float) -> Dictionary:
	var want := Vector3((k.x + 0.5) * CELL, y, (k.z + 0.5) * CELL)
	var on_nav: Variant = _snap(want, 0.9, 2.2)
	if on_nav == null:
		return {}
	var p: Vector3 = on_nav
	var floor_hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(to_world(p + Vector3.UP * 0.6), to_world(p + Vector3.DOWN * 1.6), MASK))
	if floor_hit.is_empty():
		return {}
	p = to_grid(floor_hit["position"])
	var low := 0
	var high := 0
	for i in DIRS:
		var d := direction(i) * REACH
		if _covered(space, p + Vector3.UP * LOW, p + Vector3.UP * LOW + d):
			low |= 1 << i
			if _covered(space, p + Vector3.UP * HIGH, p + Vector3.UP * HIGH + d * 1.15):
				high |= 1 << i
	return {"pos": p, "low": low, "high": high} if low != 0 else {}


## want 바로 곁의 걸을 수 있는 자리. 없으면 null.
func snap(want: Vector3, side := 0.9, height := 2.2) -> Variant:
	var p: Variant = _snap(to_grid(want), side, height)
	return null if p == null else to_world(p)


func _snap(want: Vector3, side: float, height: float) -> Variant:
	var cm := tree.get_first_node_in_group("chunk_manager") as ChunkManager
	var p := Vector3.INF
	if deck != null:
		if not deck.is_nav_ready():
			return null
		p = NavigationServer3D.map_get_closest_point(deck.nav_map, want)
	elif cm != null:
		var chunk := cm.chunk_at(want)
		if chunk == null or not chunk.is_nav_synced():
			return null
		p = NavigationServer3D.region_get_closest_point(chunk.nav_region.get_rid(), want)
	else:
		p = NavigationServer3D.map_get_closest_point(tree.root.world_3d.navigation_map, want)
	if Vector2(p.x - want.x, p.z - want.z).length() > side or absf(p.y - want.y) > height:
		return null
	return p


## threat(노리는 쪽의 눈)에게서 가려지면서 내다보고 쏠 수 있는 자리를 고른다.
## opts: radius 찾는 반경, keep [가깝게, 멀게] 싸울 거리, avoid 비켜야 할 자리들, from_dir·min_deg 이 방향(threat에서 본 동료 쪽)과 벌릴 각도.
## 결과 {pos, peek(쏠 때 서는 자리), low(그 자리에서 일어나면 됨)}, 없으면 {}.
func find(space: PhysicsDirectSpaceState3D, me: Vector3, threat: Vector3, opts: Dictionary, rng: RandomNumberGenerator) -> Dictionary:
	me = to_grid(me)
	threat = to_grid(threat)
	var c := key_of(me)
	var radius := float(opts.get("radius", 15.0))
	var n := ceili(radius / CELL)
	var keep: Array = opts.get("keep", [8.0, 24.0])
	var avoid: Array = (opts.get("avoid", []) as Array).map(to_grid)
	var from_dir: Vector3 = opts.get("from_dir", Vector3.ZERO)
	if deck != null:
		from_dir = deck.global_basis.inverse() * from_dir
	var min_deg := float(opts.get("min_deg", 0.0))
	var best: Array = []  # [점수, 칸]
	for dz in range(-n, n + 1):
		for dx in range(-n, n + 1):
			var cell: Dictionary = cells.get(Vector3i(c.x + dx, c.y, c.z + dz), {})
			if cell.is_empty():
				continue
			var p: Vector3 = cell["pos"]
			var to := threat - p
			to.y = 0.0
			var i := octant(to)
			if not int(cell["low"]) & (1 << i):
				continue
			var dist := to.length()
			var score := me.distance_to(p) + rng.randf() * 2.0
			if dist < float(keep[0]):
				score += (float(keep[0]) - dist) * 3.0
			elif dist > float(keep[1]):
				score += (dist - float(keep[1])) * 1.2
			if min_deg > 0.0 and from_dir != Vector3.ZERO:
				score += maxf(0.0, min_deg - rad_to_deg((-to).angle_to(from_dir))) * 0.35
			var crowded := false
			for a: Vector3 in avoid:
				crowded = crowded or a.distance_squared_to(p) < 5.0
			if not crowded:
				best.append([score, cell, i])
	best.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	for e: Array in best.slice(0, CHECK_BEST):
		var spot := check_spot(space, e[1], threat, int(e[2]))
		if not spot.is_empty():
			spot["pos"] = to_world(spot["pos"])
			spot["peek"] = to_world(spot["peek"])
			return spot
	return {}


## 이 칸이 정말 threat에게서 가려지고, 내다볼 수 있는지 광선으로 확인한다(좌표는 모두 칸 기준).
func check_spot(space: PhysicsDirectSpaceState3D, cell: Dictionary, threat: Vector3, i: int) -> Dictionary:
	var p: Vector3 = cell["pos"]
	if not _covered(space, threat, p + Vector3.UP * LOW):
		return {}
	if not int(cell["high"]) & (1 << i) and not _covered(space, threat, p + Vector3.UP * HIGH):
		return {"pos": p, "peek": p, "low": true}
	if not _covered(space, threat, p + Vector3.UP * HIGH):
		return {}
	var side := direction(i).cross(Vector3.UP)
	for lean: float in LEANS:
		for s: float in [1.0, -1.0]:
			var q := p + side * s * lean
			if _covered(space, threat, q + Vector3.UP * HIGH) or _covered(space, p + Vector3.UP, q + Vector3.UP + side * s * 0.3):
				continue
			if _covered(space, q + Vector3.UP, q + Vector3.DOWN * 0.7):  # 디딜 바닥이 있음
				return {"pos": p, "peek": q, "low": false}
	return {}
