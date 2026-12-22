## 둘레 보관함들을 하나의 창고처럼 다루는 규칙: 어디에 넣을지 정하기, 가방 나눠 넣기, 흩어진 물건 모으기.
## 장면 노드 없이 FactorySim의 보관함(capacity가 있는 기계)만 다룬다.
class_name StorageNet
extends RefCounted

## 한 창고로 보는 거리(m)
const RADIUS := 16.0


static func is_store(m: FactorySim.Machine) -> bool:
	return m != null and m.def.has("capacity") and not m.def.has("caretaker")


## pos 둘레의 보관함들(가까운 것부터).
static func near(sim: FactorySim, pos: Vector3) -> Array[FactorySim.Machine]:
	var out: Array[FactorySim.Machine] = []
	for m: FactorySim.Machine in sim.machines.values():
		if is_store(m) and m.pos.distance_to(pos) <= RADIUS:
			out.append(m)
	out.sort_custom(func(a: FactorySim.Machine, b: FactorySim.Machine) -> bool:
		var da := a.pos.distance_squared_to(pos)
		var db := b.pos.distance_squared_to(pos)
		return da < db if not is_equal_approx(da, db) else a.id < b.id)
	return out


## 이 보관함이 이 물건의 제자리인 정도: 3 갈래를 맡고 이미 있음, 2 갈래를 맡음, 1 갈래를 안 정했고 이미 있음, 0 아님.
static func fit(m: FactorySim.Machine, item: String) -> int:
	var has := int(m.inputs.get(item, 0)) > 0
	if m.keeps.has(ItemGroups.of(item)):
		return 3 if has else 2
	return 1 if m.keeps.is_empty() and has else 0


## 이 물건을 넣을 보관함들(알맞은 것부터). 제자리가 없으면 빈 목록.
static func places_for(stores: Array[FactorySim.Machine], item: String) -> Array[FactorySim.Machine]:
	var out: Array[FactorySim.Machine] = stores.filter(func(m: FactorySim.Machine) -> bool: return fit(m, item) > 0)
	out.sort_custom(func(a: FactorySim.Machine, b: FactorySim.Machine) -> bool:
		var fa := fit(a, item)
		var fb := fit(b, item)
		if fa != fb:
			return fa > fb
		var na := int(a.inputs.get(item, 0))
		var nb := int(b.inputs.get(item, 0))
		return na > nb if na != nb else a.id < b.id)
	return out


## 가방의 물건을 제자리로 나눠 넣는다(빠른 칸에 있는 종류는 남김). {kinds: 넣은 종류 수, stores: 쓴 보관함 수, left: 제자리가 없거나 가득 차 남은 종류 수}
static func put_away(sim: FactorySim, stores: Array[FactorySim.Machine], inv: Inventory) -> Dictionary:
	var used := {}
	var kinds := 0
	var left := 0
	if stores.is_empty():
		return {"kinds": 0, "stores": 0, "left": 0}
	for item in sim.bag_items_for(stores[0], inv):
		var moved := 0
		for m in places_for(stores, item):
			var have := inv.count_item(item)
			var n := sim.insert(m, item, have, inv.peek_wear(item, have))
			if n > 0:
				inv.remove_item(item, n)
				used[m.id] = true
				moved += n
		kinds += int(moved > 0)
		left += int(inv.count_item(item) > 0)
	return {"kinds": kinds, "stores": used.size(), "left": left}


## 보관함끼리 정리: 갈래를 맡은 보관함으로 옮기고, 맡은 곳이 없으면 가장 많이 든 곳에 모은다. 옮긴 물건 수.
## 다른 갈래를 맡은 보관함에 남은 것은 갈래를 정하지 않은 보관함으로 뺀다.
static func tidy(sim: FactorySim, stores: Array[FactorySim.Machine]) -> int:
	var moved := 0
	var items := {}
	for m in stores:
		items.merge(m.inputs)
	for item: String in ItemGroups.sorted(items.keys()):
		var goals := places_for(stores, item)
		if goals.is_empty() or fit(goals[0], item) == 0:
			goals = stores.filter(func(m: FactorySim.Machine) -> bool: return m.keeps.is_empty())
		for from in stores:
			if not from.inputs.has(item):
				continue
			for to in goals:
				if to == from:
					break  # 여기까지 왔으면 더 알맞은 곳은 가득 찼다
				moved += _move(sim, from, to, item)
	return moved


static func _move(sim: FactorySim, from: FactorySim.Machine, to: FactorySim.Machine, item: String) -> int:
	var n := mini(int(from.inputs.get(item, 0)), sim.room_for(to, item))
	if n <= 0:
		return 0
	n = sim.take(from, item, n)
	return sim.insert(to, item, n, sim.last_taken_wear)


## 모든 보관함의 물건 합계.
static func totals(stores: Array[FactorySim.Machine]) -> Dictionary:
	var out := {}
	for m in stores:
		FactorySim._merge(out, m.inputs)
	return out
