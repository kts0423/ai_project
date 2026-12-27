## 한 지점에서 퍼지는 피해(폭발·내려치기·산성 침·돌). 가운데에서 멀수록 약해진다.
class_name AreaHit
extends RefCounted

const LAYER_WORLD := 1
const LAYER_STRUCTURE := 16
const MAX_PIECES := 32
const PLAYER_CENTER := 0.9  # 플레이어 몸 가운데 높이
## 건축물은 원점이 아니라 면에 맞으므로 거리를 이만큼 너그럽게 본다
const PIECE_MARGIN := 1.5


## 가운데 1.0 → 가장자리 0.4.
static func falloff(d: float, r: float) -> float:
	return clampf(1.0 - d / maxf(r, 0.01) * 0.6, 0.4, 1.0)


## 반경 안의 건축물에 피해를 준다. 맞은 건축물 수.
static func damage_structures(space: PhysicsDirectSpaceState3D, center: Vector3, radius: float, amount: float) -> int:
	if amount <= 0.0:
		return 0
	var params := PhysicsShapeQueryParameters3D.new()
	var sphere := SphereShape3D.new()
	sphere.radius = radius
	params.shape = sphere
	params.transform = Transform3D(Basis(), center)
	params.collision_mask = LAYER_STRUCTURE
	var pieces: Array[StructurePiece] = []
	for h: Dictionary in space.intersect_shape(params, MAX_PIECES):
		var piece := h.get("collider") as StructurePiece
		if piece != null and not pieces.has(piece):
			pieces.append(piece)
	for piece in pieces:
		if is_instance_valid(piece) and piece.is_inside_tree():  # 앞 조각이 무너지면서 함께 사라졌을 수 있다
			piece.apply_damage(amount * falloff(center.distance_to(piece.closest_point(center) if piece.is_outer() else piece.global_position + Vector3.UP), radius + PIECE_MARGIN), center)
	return pieces.size()


## 플레이어가 반경 안에 있고 벽에 가리지 않았으면 피해를 준다(플레이어 몸 가운데 기준).
static func damage_player(p: Node3D, center: Vector3, radius: float, amount: float, hit := "", bleed := false, infect := false) -> bool:
	if p == null or not p.has_method("apply_damage"):
		return false
	var body := p.global_position + Vector3.UP * PLAYER_CENTER
	var d := center.distance_to(body)
	if d > radius or is_covered(p.get_world_3d().direct_space_state, center, body):
		return false
	p.apply_damage(amount * falloff(d, radius), bleed, infect, hit)
	return true


## 두 점 사이에 땅·건물·건축물이 있는가.
static func is_covered(space: PhysicsDirectSpaceState3D, from: Vector3, to: Vector3) -> bool:
	return not space.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, LAYER_WORLD | LAYER_STRUCTURE)).is_empty()
