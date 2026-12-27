## 큰 시설의 보안 창고(secure_guard, secure_admin, secure_control): 창 없는 콘크리트 방 하나. 카드로 여는 두 쪽 미닫이문(SecureDoor)만 드나드는 곳이다.
## 건물 기준: 앞면(문)이 +Z. 문은 비스듬히 놓여도 길찾기가 되게 너비 2.4m.
class_name SecureShapes
extends RefCounted

const W := 6.8
const D := 6.0
const H := 3.0
const DOOR_W := 2.4
const DOOR_H := 2.2
const TIERS := {"secure_guard": "guard", "secure_admin": "admin", "secure_control": "control"}


static func build(type: String, s: FacilityShapes) -> bool:
	if not TIERS.has(type):
		return false
	var tier: String = TIERS[type]
	var t := FacilityShapes.T
	var band := Color.from_string(str(ExtraSites.cfg()["secure"][tier]["color"]), Color.ORANGE)
	var grey := Color(0.3, 0.31, 0.32)
	s.slab_floor(W - 0.3, D - 0.3)
	var half := DOOR_W * 0.5
	s.wall(Vector3(0, 0, D * 0.5 - t * 0.5), true, W, H, [[-half, half, 0.0, DOOR_H]], FacilityShapes.CONCRETE)
	s.wall(Vector3(0, 0, -D * 0.5 + t * 0.5), true, W, H, [], FacilityShapes.CONCRETE)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (W * 0.5 - t * 0.5), 0, 0), false, D - 2.0 * t, H, [], FacilityShapes.CONCRETE)
		s.deco(Vector3(0.04, 0.2, D + 0.04), Vector3(e * (W * 0.5 + 0.01), 2.55, 0), band)
	s.door_trim(Vector3(0, 0, D * 0.5 - t * 0.5), Vector3(0, 0, 1), DOOR_W, DOOR_H, grey)
	s.base_band(W, D, DOOR_W)
	# 지붕: 낮은 턱이 둘린 판과 환기구
	s.box(Vector3(W + 0.3, 0.2, D + 0.3), Vector3(0, H + 0.1, 0), FacilityShapes.CONCRETE)
	s.deco(Vector3(W + 0.36, 0.14, D + 0.36), Vector3(0, H + 0.02, 0), grey)
	s.box(Vector3(0.9, 0.5, 0.9), Vector3(1.7, H + 0.45, -1.2), FacilityShapes.STEEL)
	s.deco(Vector3(0.74, 0.3, 0.04), Vector3(1.7, H + 0.45, -0.74), grey.darkened(0.5))
	for x: float in [-half - 0.75, half + 0.75]:  # 문 양옆 등급 띠
		s.deco(Vector3(0.9, 0.2, 0.04), Vector3(x, 2.55, D * 0.5 + 0.01), band)
	s.deco(Vector3(DOOR_W + 0.24, 0.2, 0.04), Vector3(0, 2.55, D * 0.5 + 0.01), band)
	s.nodes.append({"kind": "secure_door", "tier": tier, "pos": Vector3(0, 0, D * 0.5 - t - 0.11), "yaw": 0.0})
	s.nodes.append({"kind": "lamp", "pos": Vector3(0, H - 0.08, 0), "yaw": 0.0, "mode": "always", "range": 6.5, "color": Color(0.9, 0.96, 1.0)})
	var back := -D * 0.5 + t
	match tier:
		"guard":
			s.loot("secure_case_1", 0.0, back + 0.4)
			s.loot("army_locker", -2.2, back + 0.3)
			s.loot("ammo_crate", 2.2, back + 0.45, 4.0)
			s.loot("parts_crate", -2.6, 0.6, 90.0)
		"admin":
			s.loot("secure_case_2", 0.0, back + 0.4)
			s.loot("weapon_rack", -2.1, back + 0.3)
			s.loot("med_crate", 2.3, back + 0.45, -4.0)
			s.loot("parts_crate", -2.6, 0.7, 90.0)
			s.loot("ammo_crate", 2.7, 0.5, -90.0)
		"control":
			s.loot("secure_case_3", -0.8, back + 0.4)
			s.loot("secure_case_3", 0.8, back + 0.4)
			s.loot("weapon_rack", -2.4, back + 0.3)
			s.loot("med_crate", 2.5, back + 0.45, 6.0)
			s.loot("ammo_crate", 2.7, 0.4, -90.0)
			s.loot("army_locker", -2.95, 0.6, 90.0)
	s.deco(Vector3(0.9, 0.05, 0.5), Vector3(2.55, 0.03, 1.7), FacilityShapes.OLIVE_DARK)
	return true
