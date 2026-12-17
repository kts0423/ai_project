## 게임 상태를 바꾸는 요청의 단일 입구.
## 지금은 로컬에서 바로 실행하지만, 멀티플레이 때는 서버가 같은 검증을 거쳐 실행한다(서버 권한 구조).
extends Node

const MAX_INTERACT_DISTANCE := 3.5


## 줍기 요청. 실제로 주운 개수를 돌려준다(0 = 거부 또는 가득 참).
func request_pickup(player: Node, pickup: Node) -> int:
	if not is_instance_valid(player) or not is_instance_valid(pickup):
		return 0
	if not pickup.can_interact():
		return 0
	var eye: Vector3 = player.get_eye_position()
	if eye.distance_to(pickup.global_position) > MAX_INTERACT_DISTANCE:
		return 0
	var id: String = pickup.item_id
	if not ItemDB.has_item(id):
		return 0
	var qty: int = pickup.quantity
	var leftover: int = player.inventory.add_item(id, qty)
	var picked := qty - leftover
	if picked <= 0:
		EventBus.notification.emit("인벤토리가 가득 찼습니다")
		return 0
	pickup.set_remaining(leftover)
	EventBus.item_picked_up.emit(id, picked)
	EventBus.notification.emit("%s x%d 획득" % [ItemDB.get_display_name(id), picked])
	EventBus.noise_emitted.emit(pickup.global_position, 2.0)
	return picked
