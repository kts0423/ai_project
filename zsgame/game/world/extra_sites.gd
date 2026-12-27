## 잠깐 생겼다 사라지는 장소(시설 사건, 보급품이 떨어진 곳). 시설과 같은 형식의 사전으로 알려 주면
## 주둔 좀비(FacilitySystem)와 무장 과학자(ScientistSystem)가 그 자리를 지킨다.
## 장소를 내는 노드는 GROUP에 들어 있고 extra_sites() -> Array를 가진다.
class_name ExtraSites
extends RefCounted

const GROUP := "extra_sites"
const DATA_PATH := "res://data/world_events.json"

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(DATA_PATH)
	return _cfg


static func all(tree: SceneTree) -> Array:
	var out: Array = []
	for n in tree.get_nodes_in_group(GROUP):
		out.append_array(n.extra_sites())
	return out


## at 둘레에 지키는 이를 둥글게 세운 장소. guards = 과학자 종류들, residents = 좀비 종류들.
static func make(id: String, title: String, at: Vector3, guards: Array, residents: Array, seed_v: int) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_v
	var turn := rng.randf() * TAU
	var posts: Array = []
	for i in guards.size():
		var p := Vector2.RIGHT.rotated(turn + TAU * i / guards.size()) * rng.randf_range(4.5, 7.0)
		posts.append({"type": guards[i], "at": [p.x, p.y], "yaw": rad_to_deg(atan2(p.x, p.y)) + 180.0})
	var crowd: Array = []
	for i in residents.size():
		var p := Vector2.RIGHT.rotated(turn + TAU * (i + 0.5) / residents.size()) * rng.randf_range(6.0, 14.0)
		crowd.append([residents[i], p.x, p.y])
	return {
		"id": id, "kind": "event", "name": title, "center": Vector2(at.x, at.z), "lhalf": Vector2(14.0, 14.0), "yaw": 0.0, "pad_h": at.y,
		"def": {"guards": posts, "residents": crowd}, "xform": Transform3D(Basis(), at),
	}


## 장소가 사라졌다: 쓰러진 자리 기록과 분대를 지운다(같은 이름이 다시 쓰이지 않아도 저장이 불어나지 않게).
static func forget(tree: SceneTree, id: String) -> void:
	var fs := FacilitySystem.find(tree)
	if fs != null:
		fs.forget(id)
	var sc := ScientistSystem.find(tree)
	if sc != null:
		sc.forget(id)
