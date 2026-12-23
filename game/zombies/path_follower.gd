## 길 따라가기(좀비 한 마리분). 길 계산은 PathJobs가 작업 스레드에서 하고, 여기서는 받은 길을 따라간다.
## NavigationAgent3D는 목표를 정할 때마다 그 자리에서(메인 스레드) 길을 새로 찾아, 여러 마리가 같은 프레임에
## 판단하면 한 프레임이 30ms까지 늘었다. 그래서 (1) 목표가 거의 그대로면 다시 찾지 않고 (2) 찾는 일은 나눠서 맡긴다.
## 새 길이 올 때까지(보통 2프레임)는 갖고 있던 길을 계속 따라간다.
class_name PathFollower
extends RefCounted

const WAYPOINT_DISTANCE := 0.35  # 옆으로 이만큼 가까워지면 다음 점으로. 크면 모퉁이를 질러가다 문틀 옆 벽에 걸린다
## 높이 차이는 이만큼까지 같은 자리로 본다. 길 점은 바닥보다 0.5m쯤 위에 있고 턱 앞에서는 더 벌어져서(0.86m),
## 거리를 높이까지 재면 턱 아래에 선 좀비가 점을 영영 못 지난다. 한 층(3m)보다는 작아야 한다.
const WAYPOINT_HEIGHT := 1.5
const START_SLACK := 0.8  # 길의 첫 점은 이만큼 떨어져 있어도 지난 것으로 본다
const TARGET_DISTANCE := 0.8  # 목표에 이만큼 가까우면 도착
const MAX_OFF_PATH := 5.0  # 길에서 이만큼 벗어나면 다시 찾는다
const CHECK_SEC := 0.25  # 길이 아직 쓸 만한지(지도 변경·벗어남) 확인하는 간격
const RETRY_SEC := 1.0  # 길이 끝났거나 막혔는데 목표가 그대로면 이만큼 지나서 다시 찾는다(막힌 기지 둘레에서 되풀이하지 않게)
const MAP_CHANGE_SEC := 0.5  # 지도가 바뀌어도(청크 스트리밍·건축) 이보다 자주 다시 찾지 않는다
const STUCK_SEC := 1.0  # 이만큼 제자리면 지금 자리에서 다시 찾는다
const STUCK_DISTANCE := 0.2
## 목표가 이만큼 움직이면 다시 찾는다: 멀수록 너그럽게(거리의 8%, 0.3~4m)
const RETARGET_RATIO := 0.08
const RETARGET_MIN := 0.3
const RETARGET_MAX := 4.0

var body: Node3D
## 움직이는 배 위에 있으면 그 배: 길은 배의 길찾기 지도에서 배 기준 좌표로 찾고, 받은 길은 배와 함께 옮긴다(carry)
var deck: CargoShip = null
var target := Vector3.ZERO
var path := PackedVector3Array()
var index := 0
## 길 점을 지난 것으로 볼 거리. 좁은 계단을 오르내리는 사람은 더 작게 잡아 모퉁이를 질러가지 않는다
var waypoint_distance := WAYPOINT_DISTANCE
## 도착했거나, 길이 끝났는데 목표에는 갈 수 없음
var finished := false
## PathJobs 대기열에 들어 있음
var queued := false
## 작업 스레드가 계산 중
var in_flight := false

var _has_target := false
var _requested_target := Vector3.ZERO
var _reaches_target := false
var _age := 0.0
var _check_left := CHECK_SEC
var _map_iteration := 0
var _moved_from := Vector3.INF
var _stuck_for := 0.0
var _generation := 0
var _sent_generation := -1
## 길 하나를 찾을 때 살펴볼 다각형 수: 보통은 엔진 기본값, 목표가 다른 층이면(지하실로 돌아 내려가는 길) 더 넓게.
## 한도에 걸리면 목표 바로 위 같은 엉뚱한 곳에서 길이 끝난다.
const SEARCH := 4096
const SEARCH_FLOORS := 12000
const FLOOR_GAP := 3.0
var _query := NavigationPathQueryParameters3D.new()
var _result := NavigationPathQueryResult3D.new()


func _init(p_body: Node3D) -> void:
	body = p_body


## 갈 곳을 정한다. 지금 길로 충분하면(목표가 거의 그대로) 새로 찾지 않는다.
func set_target(p: Vector3) -> void:
	target = p
	if _has_target and (not finished or _age < RETRY_SEC) and _requested_target.distance_to(p) <= retarget_tolerance(body.global_position.distance_to(p)):
		return
	_has_target = true
	finished = false
	_request()


static func retarget_tolerance(distance: float) -> float:
	return clampf(distance * RETARGET_RATIO, RETARGET_MIN, RETARGET_MAX)


## 배와 함께 옮긴다(d = 이번 프레임에 배가 움직인 변환).
func carry(d: Transform3D) -> void:
	path = d * path
	target = d * target
	_requested_target = d * _requested_target
	if _moved_from != Vector3.INF:
		_moved_from = d * _moved_from


## 길과 요청을 버린다(풀로 돌아가거나 다시 쓸 때). 계산 중이던 결과도 받지 않는다.
func reset() -> void:
	_generation += 1
	_has_target = false
	finished = false
	path = PackedVector3Array()
	index = 0
	_age = 0.0
	_stuck_for = 0.0


func has_path() -> bool:
	return not path.is_empty()


## 받은 길이 목표까지 이어지지 않는가(닫힌 문·벽).
func falls_short() -> bool:
	return not path.is_empty() and not queued and not in_flight and not _reaches_target


## 지금 길을 따라 끝까지 남은 거리(계단처럼 돌아가는 길은 곧은 거리로는 나아가는지 알 수 없다).
func remaining(origin: Vector3) -> float:
	if path.is_empty():
		return INF
	var sum := origin.distance_to(path[index])
	for i in range(index, path.size() - 1):
		sum += path[i].distance_to(path[i + 1])
	return sum


## 이번 프레임에 향할 점. 아직 길이 없으면 제자리(부르는 쪽이 목표로 곧장 간다).
func next_position(origin: Vector3, delta: float) -> Vector3:
	_age += delta
	_check_left -= delta
	if _check_left <= 0.0:
		_check_left = CHECK_SEC
		if _has_target and not finished and _is_stale(origin):
			_request()
	if path.is_empty():
		return origin
	var last := path.size() - 1
	# 첫 점은 떠난 자리를 길찾기 바닥에 맞춘 것이라 벽이나 턱에 붙어 있으면 닿지 못한다. 대강 지나면 된다
	while index < last and (_reached(origin, path[index]) or index == 0 and origin.distance_to(path[0]) < START_SLACK):
		index += 1
	if not finished:
		if origin.distance_to(target) < TARGET_DISTANCE:
			finished = true
		elif index == last and not _reaches_target and _reached(origin, path[last]):
			finished = true
	return path[index]


func _reached(origin: Vector3, point: Vector3) -> bool:
	var d := point - origin
	return absf(d.y) < WAYPOINT_HEIGHT and d.x * d.x + d.z * d.z < waypoint_distance * waypoint_distance


## CHECK_SEC마다 한 번 부른다.
func _is_stale(origin: Vector3) -> bool:
	if origin.distance_to(_moved_from) > STUCK_DISTANCE:
		_moved_from = origin
		_stuck_for = 0.0
	else:
		_stuck_for += CHECK_SEC
	if queued or in_flight:
		return false
	if path.is_empty():
		return true
	if _stuck_for >= STUCK_SEC:
		_stuck_for = 0.0
		return true
	if _age >= MAP_CHANGE_SEC and NavigationServer3D.map_get_iteration_id(_query.map) != _map_iteration:
		return true
	return index > 0 and Geometry3D.get_closest_point_to_segment(origin, path[index - 1], path[index]).distance_to(origin) >= MAX_OFF_PATH


func _request() -> void:
	_requested_target = target
	PathJobs.request(self)


## 작업 스레드로 보내기 직전(메인 스레드): 지금 위치에서 찾도록 채운다. 보낼 필요가 없어졌으면 false.
func prepare() -> bool:
	if not _has_target or not is_instance_valid(body) or not body.is_inside_tree():
		return false
	in_flight = true
	_sent_generation = _generation
	_requested_target = target
	var local := Transform3D() if deck == null else deck.global_transform.affine_inverse()
	_query.map = body.get_world_3d().navigation_map if deck == null else deck.nav_map
	_query.start_position = local * body.global_position
	_query.target_position = local * target
	_query.path_search_max_polygons = SEARCH_FLOORS if absf(target.y - body.global_position.y) > FLOOR_GAP else SEARCH
	_map_iteration = NavigationServer3D.map_get_iteration_id(_query.map)
	return true


## 작업 스레드에서 부른다. 이 개체의 _query·_result 말고는 건드리지 않는다.
func run_query() -> void:
	NavigationServer3D.query_path(_query, _result)


## 결과 받기(메인 스레드).
func apply_result() -> void:
	in_flight = false
	if _sent_generation != _generation or not is_instance_valid(body) or not body.is_inside_tree():
		return
	_age = 0.0
	path = _result.path
	index = 0
	finished = false
	if path.is_empty():
		return
	_reaches_target = path[-1].distance_to(_query.target_position) < TARGET_DISTANCE
	if deck != null:
		path = deck.global_transform * path
	# 첫 점은 찾기 시작할 때 서 있던 자리다. 그사이 걸어온 만큼 지난 점은 건너뛴다(뒤로 돌아가지 않게).
	var origin := body.global_position
	while index < path.size() - 1:
		var near := Geometry3D.get_closest_point_to_segment(origin, path[index], path[index + 1])
		if near == path[index] or not _reached(origin, near):
			break
		index += 1
