## 손님이 월드에 설 자리: 처음 온 사람은 방장 곁, 다시 온 사람은 떠났던 자리.
## 그 사이에 타고 있던 배가 떠났거나 그 자리에 벽이 섰으면 방장 곁에 세운다.
class_name GuestPlace
extends RefCounted

const WANDERED := 20.0  # 처음 온 사람이 섬을 만드는 동안 방장이 이만큼(m) 멀어졌으면 다시 곁으로
const BOAT_NEAR := 10.0
const DEEP := 1.3
const ALOFT := 8.0  # 발밑에 이만큼(m) 아무것도 없으면 하늘(날던 헬기에서 끊긴 사람)


## 떠난 자리에 대해 함께 적어 둘 것: 움직이는 바닥(배·열차) 위의 자리, 배를 타고(또는 곁에 두고) 물 위에 있었는지.
static func note(body: Player) -> Dictionary:
	var out := {}
	var base := MovingFloor.under(body)
	var xf: Variant = MovingFloor.spot(body.get_tree(), base) if base != MovingFloor.NONE else null
	if xf != null:
		var on := (xf as Transform3D).affine_inverse() * body.global_position
		out["floor"] = [base, on.x, on.y, on.z]
	# 끊겨 막 배에서 내려진 사람도 배 곁의 물에 있다
	if base == MovingFloor.SHIP or body.seat.driving != null and VehicleDB.is_boat(body.seat.driving.kind) or _in_deep(body) and _has_boat(body):
		out["afloat"] = true
	return out


## 들어올 때: 움직이는 바닥 위에 있던 사람은 바닥이 간 곳으로.
static func bring(body: Player, was: Dictionary) -> void:
	var on: Variant = was.get("floor")
	if on is Array and (on as Array).size() == 4:
		var xf: Variant = MovingFloor.spot(body.get_tree(), int(on[0]))
		if xf != null:
			body.global_position = (xf as Transform3D) * Vector3(on[1], on[2], on[3])


## 손님의 섬이 다 만들어졌을 때(그 자리의 땅도 준비됨): 설 수 없는 자리면 방장 곁으로. 옮겼으면 true.
static func settle(body: Player, host: Player, was: Dictionary, fresh: bool) -> bool:
	if fresh:
		if body.global_position.distance_to(host.global_position) < WANDERED:
			return false
	elif not _is_stuck(body) and not (was.has("afloat") and _is_adrift(body)):
		return false
	body.global_position = beside(host)
	return true


## 타고 있던 배 없이 깊은 물에 떠 있는가.
static func _is_adrift(body: Player) -> bool:
	return MovingFloor.under(body) == MovingFloor.NONE and _in_deep(body) and not _has_boat(body)


static func _in_deep(body: Player) -> bool:
	var at := body.global_position
	var g := body.water.gen_of(body)
	return g != null and g.water_depth(at.x, at.z) >= DEEP and at.y <= g.water_level(at.x, at.z) + 0.6 and g.atlas.basement_at(at).is_empty()


static func _has_boat(body: Player) -> bool:
	var at := body.global_position
	var sys := VehicleSystem.find(body.get_tree())
	return sys != null and sys.all().any(func(v: Vehicle) -> bool: return VehicleDB.is_boat(v.kind) and v.global_position.distance_to(at) < BOAT_NEAR)


static func _is_stuck(body: Player) -> bool:
	return not _fits(body, body.global_position) or _is_aloft(body)


static func _is_aloft(body: Player) -> bool:
	var at := body.global_position
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 0.3, at + Vector3.DOWN * ALOFT, GuestBody.WALLS)
	return body.get_world_3d().direct_space_state.intersect_ray(q).is_empty() and not _in_deep(body)


static func _fits(who: Player, at: Vector3) -> bool:
	var shape := CapsuleShape3D.new()
	shape.radius = 0.35
	shape.height = Player.STAND_HEIGHT - 0.1
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = shape
	q.collision_mask = GuestBody.WALLS
	q.exclude = who.own_rids()
	q.transform.origin = at + Vector3.UP * (Player.STAND_HEIGHT * 0.5 + 0.1)
	return who.get_world_3d().direct_space_state.intersect_shape(q, 1).is_empty()


## who 곁의 빈 자리. 탈것이나 물 위처럼 설 곳이 없으면 일어날 곳(침대).
static func beside(who: Player) -> Vector3:
	var space := who.get_world_3d().direct_space_state
	if not who.seat.is_mounted() and not who.water.swimming and not who.stats.dead:
		for i in 12:
			var side := Vector3.FORWARD.rotated(Vector3.UP, who.rotation.y + PI * 0.5 + TAU * i / 12.0) * (1.6 if i < 8 else 2.6)
			var from := who.global_position + side + Vector3.UP * 1.0
			if not space.intersect_ray(PhysicsRayQueryParameters3D.create(who.global_position + Vector3.UP, from, GuestBody.WALLS)).is_empty():
				continue
			var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(from, from + Vector3.DOWN * 2.2, GuestBody.WALLS))
			if hit.is_empty() or (hit["normal"] as Vector3).y < 0.7:
				continue
			if _fits(who, hit["position"]):
				return hit["position"] + Vector3.UP * 0.02
	return who.waking.wake_point()
