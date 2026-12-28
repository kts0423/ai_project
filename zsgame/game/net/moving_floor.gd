## 움직이는 바닥(화물선, 지하철 열차). 그 위에 선 사람의 자리는 바닥을 기준으로 주고받는다:
## 두 컴퓨터의 배가 조금 다른 곳에 있어도 사람은 같은 갑판 자리에 선다.
class_name MovingFloor
extends RefCounted

enum {NONE, SHIP, TRAIN}


## p가 딛고 있는(타고 있는) 바닥.
static func under(p: Player) -> int:
	if not p.is_inside_tree() or p.seat.driving != null or p.seat.mount != null:
		return NONE
	var sea := SeaSystem.find(p.get_tree())
	if sea != null and sea.ship != null and sea.ship.has_aboard(p):
		return SHIP
	var metro := MetroSystem.find(p.get_tree())
	return TRAIN if metro != null and metro.map != null and metro.train.is_inside(p.global_position) else NONE


## 바닥의 지금 자리. 이 월드에 없으면 null.
static func spot(tree: SceneTree, floor_id: int) -> Variant:
	match floor_id:
		NONE:
			return Transform3D.IDENTITY
		SHIP:
			var sea := SeaSystem.find(tree)
			return sea.ship.global_transform if sea != null and sea.ship != null else null
		TRAIN:
			var metro := MetroSystem.find(tree)
			return metro.train.global_transform if metro != null and metro.map != null else null
	return null


## at에 있는 것을 싣고 가는 바닥의 빠르기. 가만히 있는 땅이면 0.
static func pace_at(tree: SceneTree, at: Vector3) -> Vector3:
	var sea := SeaSystem.find(tree)
	if sea != null and sea.ship != null and sea.ship.holds(at):
		return sea.ship.speed
	var metro := MetroSystem.find(tree)
	if metro != null and metro.map != null and metro.train.is_inside(at):
		return metro.train.global_basis * Vector3.FORWARD * metro.v
	return Vector3.ZERO


## 바닥이 향한 쪽(라디안).
static func yaw_of(xf: Transform3D) -> float:
	return atan2(xf.basis.z.x, xf.basis.z.z)
