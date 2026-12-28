## 헬기장의 모양(순수 계산, FacilityShapes가 부름): 착륙장 바닥(작은 것·큰 것)과 바람 자루, 연료 보관대.
## 형식과 기본 조각은 FacilityShapes, 둥근 모양은 PlantShapes.
class_name HeliportShapes
extends RefCounted

const D := FacilityShapes.DETAIL
const TOP := 0.02  # 바닥 윗면. 땅과 거의 같아 걸리지 않는다
const PAINT := Color(0.74, 0.60, 0.17)
const WHITE := Color(0.76, 0.75, 0.70)
const SOCK := Color(0.72, 0.28, 0.12)


## 모르는 종류면 false.
static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"heli_pad": _pad(s, 6.6)
		"heli_pad_big": _pad(s, 9.4)
		_: return false
	return true


## r = 바닥의 반크기. 원과 H, 닳은 자국, 모서리의 바람 자루와 연료 보관대.
static func _pad(s: FacilityShapes, r: float) -> void:
	s.box(Vector3(r * 2.0, 0.34, r * 2.0), Vector3(0, TOP - 0.17, 0), FacilityShapes.CONCRETE)
	var flat := Transform3D(Basis(), Vector3(0, TOP, 0))
	PlantShapes.lathe(s, flat, [Vector2(r * 0.80, 0.0), Vector2(r * 0.80, 0.012), Vector2(r * 0.87, 0.012), Vector2(r * 0.87, 0.0)], 28, PAINT)
	var h := r * 0.34
	for e: float in [-1.0, 1.0]:
		s.deco(Vector3(r * 0.13, 0.02, h * 2.0), Vector3(e * h * 0.66, TOP + 0.004, 0), WHITE)
	s.deco(Vector3(h * 1.32, 0.02, r * 0.13), Vector3(0, TOP + 0.003, 0), WHITE)
	for k in 7:  # 기름과 그을음
		var a := s.rng.randf() * TAU
		var out := s.rng.randf_range(0.1, 0.8) * r
		var wide := s.rng.randf_range(0.2, 0.6)
		PlantShapes.lathe(s, Transform3D(Basis(), Vector3(cos(a) * out, TOP, sin(a) * out)), [Vector2(wide, 0.0), Vector2(wide * 0.9, 0.006), Vector2(0.0, 0.006)], 9, Color(0.30, 0.29, 0.27))
	for k in 8:  # 가장자리의 등(꺼져 있음)
		var a := TAU * (k + 0.5) / 8.0
		PlantShapes.drum(s, Transform3D(Basis(), Vector3(cos(a) * r * 0.97, TOP, sin(a) * r * 0.97)), 0.1, 0.12, 8, FacilityShapes.DARK if k % 3 else SOCK)
	_windsock(s, Vector3(-r - 0.9, 0, -r - 0.5))
	s.loot("fuel_crate", r + 0.8, -r + 1.0, -90.0)


## 바람 자루: 장대 끝에서 비스듬히 늘어진 줄무늬 천.
static func _windsock(s: FacilityShapes, at: Vector3) -> void:
	PlantShapes.pipe(s, at, at + Vector3(0, 5.2, 0), 0.06, FacilityShapes.FRAMECOL.lightened(0.3), 8)
	PlaceShapes._solid(s, Vector3(0.18, 5.2, 0.18), at + Vector3(0, 2.6, 0))
	var from := at + Vector3(0, 5.0, 0)
	var dir := Vector3(0.86, -0.32, 0.4).normalized()
	for k in 5:
		PlantShapes.pipe(s, from + dir * (0.12 + k * 0.4), from + dir * (0.12 + (k + 1) * 0.4), 0.26 - k * 0.032, SOCK if k % 2 == 0 else WHITE, 10)
	s.nodes.append({"kind": "lamp", "pos": at + Vector3(0.5, 4.2, 0.5), "mode": "always", "range": 11.0, "color": "#ffd9a0"})
