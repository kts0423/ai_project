## 발밑이 무엇인지로 발소리를 고른다. 걸음마다 한 번만 물으므로 광선 하나로 충분하다.
class_name Footing
extends RefCounted

const REACH := 0.6
const MASK := 1 | 2 | 16
const BY_TIER := {"twig": "step_wood", "wood": "step_wood", "stone": "step", "metal": "step_metal", "steel": "step_metal", "machine": "step_metal"}
## 나무 바닥인 건물. 나머지 건물은 콘크리트로 친다.
const WOODEN := ["house", "shed", "ruin", "farm_barn", "fire_tower", "keeper_hut", "camp_site", "boat_house", "fish_pier", "smuggler_hut", "castaway_camp"]
const METAL := ["sea_rig", "sea_platform", "cargo_ship", "container_yard", "tower_crane", "crash_front", "crash_tail", "shipwreck"]


## 발소리 id(data/sfx.json).
static func sound(p: Player) -> String:
	if p.water.depth > 0.12:
		return "wade"
	var from := p.global_position + Vector3.UP * 0.3
	var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.DOWN * (REACH + 0.3), MASK, [p.get_rid()])
	var hit := p.get_world_3d().direct_space_state.intersect_ray(q)
	if hit.is_empty():
		return "step"
	return of(hit["collider"], p.water.gen_of(p), p.global_position)


## 다른 사람의 모습(PersonView)처럼 몸이 없는 것의 발밑.
static func under(node: Node3D) -> String:
	var g := (node.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager).gen
	var at := node.global_position
	if at.y < g.water_level(at.x, at.z) - 0.12:
		return "wade"
	var from := at + Vector3.UP * 0.3
	var hit := node.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, from + Vector3.DOWN * (REACH + 0.3), MASK))
	return of(hit["collider"], g, at) if not hit.is_empty() else "step"


static func of(body: Node, g: TerrainGen, at: Vector3) -> String:
	if body is StructurePiece:
		return BY_TIER.get((body as StructurePiece).tier, "step")
	if body is Vehicle or body is MetroTrainPart:
		return "step_metal"
	if body is ResourceNode:
		return "step_stone"
	var kind := str(body.get_parent().get_meta("building_type", "")) if body.get_parent() != null else ""
	if kind.begins_with("cave"):
		return "step_stone"
	if kind in WOODEN:
		return "step_wood"
	if kind in METAL:
		return "step_metal"
	if body.name == &"GroundBody" and g != null:
		return on_ground(g, at.x, at.z)
	return "step"


## 땅의 재질(보이는 사진 재질과 같은 비중)로 고른다.
static func on_ground(g: TerrainGen, x: float, z: float) -> String:
	var mix: Color = GroundPaint.ground_point(g, x, z)[1]  # 숲 바닥, 모래, 흙자갈, 눈
	if mix.a > 0.5:
		return "step_snow"
	if mix.g > 0.5:
		return "step_sand"
	return "step_stone" if mix.b > 0.45 else "step_grass"
