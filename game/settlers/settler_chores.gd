## 집안일 담당이 할 일: 여러 일 가운데 급한 것부터 스스로 고른다(채우기·요리·운반·수리는 SettlerJobs의 것 그대로).
## 여기에만 있는 일: 바닥에 떨어진 물건 줍기, 보관함 정리, 비질.
class_name SettlerChores
extends RefCounted

## 다 해 두었거나 저절로 풀릴 까닭들. 이 밖의 까닭(재료·땔감이 모자람)은 할 일이 없을 때 화면에 보인다
const FINE := ["", "옮길 것이 없음", "고칠 곳이 없음", "공격이 멎기를 기다림", "익힐 재료가 없음", "불 위의 음식을 기다림"]
const PICKS_AT_ONCE := 4
const PICK_GAP := 9.0  # 한 번에 이어서 주울 물건들 사이의 거리
const SWEPT_RANGE := 6.0


static func plan(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var order: Array[Callable] = [_feed, _haul, _repair, _cook, _pick, _tidy, _sweep]
	if SettlerJobs.meals_in(stores) < SettlerDB.num("chores", "meals_low") * sys.people.size():
		order.erase(_cook)
		order.insert(1, _cook)
	var lack := ""
	for work in order:
		s.note = ""
		var out: Array = work.call(sys, s, stores)
		if not out.is_empty():
			s.note = ""
			return out
		if lack == "" and not FINE.has(s.note):
			lack = s.note
	s.note = lack if lack != "" else "집안일을 다 해 둠"
	return []


static func _feed(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	return SettlerJobs.feed(sys, s, stores)


static func _haul(sys: SettlerSystem, s: Settler, _stores: Array[FactorySim.Machine]) -> Array:
	return SettlerJobs.carry_out(sys, s)


static func _repair(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	return SettlerJobs._repair(sys, s, stores)


## 불 앞을 지키지 않고 다른 일을 하다가 다 익으면 꺼내러 온다.
static func _cook(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var out := SettlerJobs._cook(sys, s, stores)
	if out.size() > 1 and out[-2].has("recipe"):
		out.pop_back()
	if s.note == "가까운 불이나 조리기가 없음":
		s.note = ""
	return out


# ---------------------------------------------------------------- 바닥 물건 줍기

## 집 둘레에 떨어진 지 얼마 지난 물건들. 방금 내려놓은 것은 주인이 다시 주울 수 있게 잠깐 둔다.
static func _pick(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var root := sys.get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root == null:
		return []
	var left := int(SettlerDB.cfg()["carry_max"])
	var out: Array = []
	var from := s.pos
	var lying := sys.lying_near(root, s.home, SettlerDB.num("chores", "pick_radius"))
	while out.size() < PICKS_AT_ONCE and left > 0 and not lying.is_empty():
		lying.sort_custom(func(a: Pickup, b: Pickup) -> bool: return a.global_position.distance_squared_to(from) < b.global_position.distance_squared_to(from))
		var p: Pickup = lying.pop_front()
		if not out.is_empty() and p.global_position.distance_to(from) > PICK_GAP:
			break
		var claim := "f" + p.pickup_id
		if sys.is_claimed(s, claim) or not SettlerJobs._places(stores, p.item_id).any(func(m: FactorySim.Machine) -> bool: return sys.sim().room_for(m, p.item_id) > 0) or not sys.can_stand_by(p.global_position):
			continue
		out.append({"at": p.global_position, "reach": 1.2, "act": "low", "sec": SettlerDB.num("chores", "pick_sec"), "do": "pick", "thing": p.pickup_id, "claim": claim})
		from = p.global_position
		left -= p.quantity
	return out


static func finish_pick(sys: SettlerSystem, s: Settler, st: Dictionary) -> bool:
	var root := sys.get_tree().get_first_node_in_group("dynamic_pickups_root")
	var p: Pickup = root.find(str(st["thing"])) if root != null else null
	if p == null:
		return true  # 그사이 누가 주웠다: 다음 것으로
	var n := mini(p.quantity, int(SettlerDB.cfg()["carry_max"]) - FactorySim._total(s.carry))
	if n <= 0:
		return false
	s.add_carry(p.item_id, n, [p.durability] if p.durability > 0 else [])
	s.count_done("pick", n)
	p.set_remaining(p.quantity - n)
	return true


# ---------------------------------------------------------------- 보관함 정리

## 제자리가 아닌 물건을 더 알맞은 보관함으로 한 번 옮긴다(StorageNet.tidy와 같은 규칙).
static func _tidy(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	for from in stores:
		if sys.is_claimed(s, "m%d" % from.id):
			continue
		var by_goal := {}
		for item: String in from.inputs:
			var to := better_place(sys.sim(), stores, from, item)
			if to != null:
				if not by_goal.has(to):
					by_goal[to] = {}
				by_goal[to][item] = int(from.inputs[item])
		if by_goal.is_empty():
			continue
		var to: FactorySim.Machine = by_goal.keys()[0]
		var left := mini(int(SettlerDB.num("chores", "tidy_n")), sys.sim().room_for(to, ""))
		var items := {}
		for item: String in by_goal[to]:
			var n := mini(left, int(by_goal[to][item]))
			if n > 0:
				items[item] = n
				left -= n
		var sec := SettlerDB.num("chores", "tidy_sec")
		var take := sys.machine_step(from.id)
		take.merge({"act": "busy", "sec": sec, "do": "take", "items": items, "claim": "m%d" % from.id})
		var put := sys.machine_step(to.id)
		put.merge({"act": "busy", "sec": sec, "do": "put", "to": to.id, "tidy": true})
		return [take, put]
	return []


## from에 든 item의 더 알맞은 자리. 지금 있는 곳이 가장 알맞거나 옮길 곳이 가득 찼으면 null.
static func better_place(sim: FactorySim, stores: Array[FactorySim.Machine], from: FactorySim.Machine, item: String) -> FactorySim.Machine:
	var goals := StorageNet.places_for(stores, item)
	if goals.is_empty():
		goals = stores.filter(func(m: FactorySim.Machine) -> bool: return m.keeps.is_empty())
	for to in goals:
		if to == from:
			return null
		if sim.room_for(to, item) > 0:
			return to
	return null


# ---------------------------------------------------------------- 비질

## 하루에 한 번 침대 둘레를 쓴다. 쓸고 나면 하루 동안 그 둘레가 더 아늑하다(SettlerSystem.swept_at).
static func _sweep(sys: SettlerSystem, s: Settler, _stores: Array[FactorySim.Machine]) -> Array:
	if sys.swept_at(s.home) > 0.0 or sys.is_claimed(s, "sweep"):
		return []
	var out: Array = []
	for at in sys.floor_spots(s, int(SettlerDB.num("chores", "sweep_spots"))):
		out.append({"at": at, "reach": 0.5, "act": "sweep", "tool": "broom", "sec": SettlerDB.num("chores", "sweep_sec"), "do": "", "claim": "sweep"})
	if not out.is_empty():
		out[-1]["do"] = "sweep"
	return out
