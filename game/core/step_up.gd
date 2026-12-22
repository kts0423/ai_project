## 낮은 턱(토대 가장자리·계단 한 칸) 오르기. 플레이어와 좀비가 같이 쓴다.
## 길찾기 메시의 agent_max_climb(0.5m)보다 조금 낮게 올라야 길찾기가 "갈 수 있다"고 한 곳을 실제로 간다.
class_name StepUp
extends RefCounted


## 앞이 낮은 턱으로 막혀 있으면 그 위로 올라선다. 올라섰으면 true.
## 순서: 앞으로 막히는지 → 턱 높이만큼 올려도 막히는지 → 올린 채 앞으로 간 뒤 아래로 내려 디딜 곳 찾기.
## force = 경사면에 닿았어도 시도한다(계단 칸 모서리에 걸쳐 앞 칸에 끼었을 때: 닿은 면은 바닥처럼 보이지만 못 움직임).
static func try(body: CharacterBody3D, motion: Vector3, height: float, forward: float, force := false) -> bool:
	if motion.length() < 0.0001:
		return false
	var xf := body.global_transform
	var block := KinematicCollision3D.new()
	if not body.test_move(xf, motion, block):
		return false
	# 걸을 수 있는 경사면에 닿은 것이면 턱이 아니다(경사는 move_and_slide가 처리)
	if not force and block.get_normal().y >= cos(body.floor_max_angle) - 0.01:
		return false
	var up := Vector3.UP * height
	if body.test_move(xf, up):
		return false
	var raised := xf.translated(up)
	# 캡슐 밑면이 둥글어서 턱 모서리에 걸치지 않도록 최소 forward만큼 앞으로 옮겨 디딘다.
	# 계단(칸 깊이 0.3m)은 forward만큼 가면 다음 칸 앞면에 닿을 수 있다 → 그때는 조금 짧게(0.6배) 다시 본다.
	var dir := motion.normalized()
	var tries: Array[Vector3] = [dir * maxf(motion.length(), forward), dir * forward * 0.6]
	# 비스듬히 다가가면 앞으로 가도 턱 위로는 조금밖에 못 올라가 옆으로 미끄러진다 → 턱을 곧장 바라보는 쪽으로도 본다.
	var face := Vector3(-block.get_normal().x, 0.0, -block.get_normal().z).normalized()
	var facing := face.dot(dir)
	if facing > 0.2 and facing < 0.97:
		tries.append(face * forward)
		tries.append(face * forward * 0.6)
	for fwd in tries:
		if body.test_move(raised, fwd):
			continue
		var ahead := raised.translated(fwd)
		var col := KinematicCollision3D.new()
		if not body.test_move(ahead, -up, col):
			continue
		if col.get_normal().y < cos(body.floor_max_angle):
			continue
		var landing := ahead.origin + col.get_travel()
		if landing.y - xf.origin.y < 0.02:
			continue
		body.global_position = landing
		return true
	return false
