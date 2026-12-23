## 테스트용 장면 조립 도우미.
class_name TestHelpers
extends RefCounted

const PLAYER_SCENE := "res://game/player/player.tscn"
const PICKUP_SCENE := "res://game/world/pickup.tscn"


static func make_box_body(size: Vector3, pos: Vector3, layer := 1) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.collision_layer = layer
	body.collision_mask = 0
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	body.add_child(shape)
	body.position = pos
	return body


## 60x60 바닥만 있는 시험장. 플레이어는 장치 입력을 끈 상태로 넣는다.
static func make_arena(parent: Node) -> Dictionary:
	var root := Node3D.new()
	root.name = "Arena"
	parent.add_child(root)
	root.add_child(make_box_body(Vector3(60, 1, 60), Vector3(0, -0.5, 0)))
	var player: Player = load(PLAYER_SCENE).instantiate()
	player.use_device_input = false
	player.position = Vector3(0, 0.3, 0)
	root.add_child(player)
	return {"root": root, "player": player}


## 좀비가 다른 층의 목표를 쫓을 때와 같은 한도로 찾은 길.
static func floor_path(map: RID, from: Vector3, to: Vector3) -> PackedVector3Array:
	var q := NavigationPathQueryParameters3D.new()
	q.map = map
	q.start_position = from
	q.target_position = to
	q.path_search_max_polygons = PathFollower.SEARCH_FLOORS
	var r := NavigationPathQueryResult3D.new()
	NavigationServer3D.query_path(q, r)
	return r.path


static func make_pickup(parent: Node, pid: String, item: String, qty: int, pos: Vector3) -> Pickup:
	var p: Pickup = load(PICKUP_SCENE).instantiate()
	p.pickup_id = pid
	p.item_id = item
	p.quantity = qty
	p.position = pos
	parent.add_child(p)
	return p


## 길찾기 메시가 있는 시험장. extra_bodies는 굽기 전에 추가할 장애물.
static func make_nav_arena(parent: Node, extra_bodies: Array = [], size := 60.0) -> Dictionary:
	var root := Node3D.new()
	root.name = "NavArena"
	parent.add_child(root)
	var region := NavigationRegion3D.new()
	var nm := NavigationMesh.new()
	nm.geometry_parsed_geometry_type = NavigationMesh.PARSED_GEOMETRY_STATIC_COLLIDERS
	nm.geometry_collision_mask = 1
	nm.agent_radius = 0.5
	region.navigation_mesh = nm
	root.add_child(region)
	region.add_child(make_box_body(Vector3(size, 1, size), Vector3(0, -0.5, 0)))
	for b: Node in extra_bodies:
		region.add_child(b)
	region.bake_navigation_mesh(false)
	var player: Player = load(PLAYER_SCENE).instantiate()
	player.use_device_input = false
	player.position = Vector3(0, 0.3, 0)
	root.add_child(player)
	var spawner := ZombieSpawner.new()
	spawner.enabled = false
	spawner.rng_seed = 12345
	root.add_child(spawner)
	return {"root": root, "player": player, "region": region, "spawner": spawner}
