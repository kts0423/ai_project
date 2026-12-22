## 밤에 밝은 자리인가: 켜진 전등, 타는 모닥불, 실제 빛을 내는 가로등, 전기가 들어온 시설 천장등 곁. 밤에만 다니는 좀비가 싫어한다.
class_name LightMap
extends RefCounted

const LAMP_REACH := 0.75  # 전등이 밝히는 거리 가운데 이만큼 안쪽만 밝은 것으로 친다
const STREET_REACH := 7.0


static func is_lit(tree: SceneTree, pos: Vector3) -> bool:
	var fs := tree.get_first_node_in_group("factory_system") as FactorySystem
	if fs != null and fs.is_lit(pos):
		return true
	var sl := tree.get_first_node_in_group(StreetLights.MANAGER_GROUP) as StreetLights
	if sl != null and sl.is_lit(pos, STREET_REACH):
		return true
	return FacilityLamp.is_lit(tree, pos)
