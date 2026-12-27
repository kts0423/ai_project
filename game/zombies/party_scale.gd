## 함께 있는 사람 수에 맞춘 적의 양(data/raids.json together). 혼자면 언제나 1배.
## 방장은 설정 together_foes로 그대로 두거나(0) 더 많이(2) 나오게 할 수 있다.
class_name PartyScale
extends RefCounted

const REACH := 120.0  # 이 안에 모인 사람들은 한 무리로 친다
const STRENGTH := [0.0, 1.0, 1.6]  # together_foes마다 늘어나는 몫의 배율

static var _per_person: Dictionary = {}


## what = wave(습격 웨이브), boss(보스 체력), horde(떠도는 무리), wander(떠도는 좀비), garrison(시설 좀비).
static func of(what: String, people: int) -> float:
	if _per_person.is_empty():
		_per_person = DataFiles.load_dict(RaidDirector.PATH)["together"]
	return 1.0 + float(_per_person[what]) * maxi(0, people - 1) * float(STRENGTH[clampi(int(Settings.get_value("together_foes")), 0, 2)])


## at 둘레에 모인 사람 수(쓰러져 있어도 곧 일어나므로 센다). 적어도 1.
static func near(at: Vector3, reach := REACH) -> int:
	return maxi(1, Players.all().filter(func(p: Player) -> bool: return not p.unnoticed and p.global_position.distance_to(at) <= reach).size())
