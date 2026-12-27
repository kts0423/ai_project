## 컨베이어 위의 물건 흐름과 분류기가 보낼 곳 고르기.
class_name BeltFlow
extends RefCounted

static func run_link(sim: FactorySim, l: FactorySim.Link, dt: float) -> void:
	var src: FactorySim.Machine = sim.machines.get(l.from_id)
	var dst: FactorySim.Machine = sim.machines.get(l.to_id)
	if src == null or dst == null:
		return
	var step := sim.speed * dt
	for i in l.items.size():
		var cur := float(l.items[i][1])
		var limit := l.length if i == 0 else float(l.items[i - 1][1]) - sim.spacing
		l.items[i][1] = maxf(cur, minf(cur + step, limit))
	while not l.items.is_empty() and float(l.items[0][1]) >= l.length - 0.0001:
		var e0: Array = l.items[0]
		if sim.insert(dst, str(e0[0]), 1, [e0[2]] if e0.size() > 2 else []) == 1:
			l.items.pop_front()
		else:
			break
	if l.items.is_empty() or float(l.items[-1][1]) >= sim.spacing:
		if src.limited:
			_update_held(l, dst)
		var item := _pick_offer(sim, src, dst, l)
		if not item.is_empty() and src.def.has("sorter"):
			if _other_turn(sim, src, l, item):
				item = ""
			else:
				src.last_out[item] = l.id
		if not item.is_empty():
			FactorySim._sub(sim.offer_of(src), item, 1)
			var w := sim.pop_wear(src, item)
			sim.trim_wear(src, item)
			l.items.append([item, 0.0, w] if w > 0 else [item, 0.0])


## 분류기에서 나가는 컨베이어: 도착한 곳에 든 것과 가는 길에 있는 것을 세어, 최대에 닿으면 멈추고 최소로 줄면 다시 보낸다.
static func _update_held(l: FactorySim.Link, dst: FactorySim.Machine) -> void:
	for item: String in l.picks:
		var most := int(l.picks[item][1])
		if most <= 0:
			continue
		var n := int(dst.inputs.get(item, 0)) + int(dst.outputs.get(item, 0)) + _on_belt(l, item)
		if n >= most:
			l.held[item] = true
		elif n <= int(l.picks[item][0]):
			l.held.erase(item)


static func _on_belt(l: FactorySim.Link, item: String) -> int:
	var n := 0
	for e: Array in l.items:
		n += int(e[0] == item)
	return n


## 분류기에서 이 컨베이어가 지금 이 아이템을 보내는가. 맡은 곳이 모두 최대까지 찼으면 나머지 쪽이 가져간다.
static func _sends(sim: FactorySim, src: FactorySim.Machine, l: FactorySim.Link, item: String) -> bool:
	if not l.picks.is_empty():
		return l.picks.has(item) and not l.held.has(item)
	if not src.filters.has(item):
		return true
	if not src.limited.has(item):
		return false
	for o: FactorySim.Link in sim.links.values():
		if o.from_id == src.id and o.picks.has(item) and not o.held.has(item):
			return false
	return true


## 지난번에 이 컨베이어가 가져갔고, 같은 것을 맡은 다른 컨베이어가 지금 받을 수 있으면 양보한다.
static func _other_turn(sim: FactorySim, src: FactorySim.Machine, l: FactorySim.Link, item: String) -> bool:
	if int(src.last_out.get(item, 0)) != l.id:
		return false
	for o: FactorySim.Link in sim.links.values():
		if o.from_id != l.from_id or o.id == l.id or not _sends(sim, src, o, item):
			continue
		if (o.items.is_empty() or float(o.items[-1][1]) >= sim.spacing) and sim.accepts(sim.machines[o.to_id], item):
			return true
	return false


## 출발 기계에서 도착 기계가 받는 것 하나를 고른다(이름순, 결정적).
## 분류기로 보낼 때는 분류기에 자리가 있는 것만 싣는다(갈 곳이 찬 물건이 컨베이어를 막아 다른 물건까지 세우지 않게).
static func _pick_offer(sim: FactorySim, src: FactorySim.Machine, dst: FactorySim.Machine, l: FactorySim.Link) -> String:
	var sorts := src.def.has("sorter")
	if sorts and (not src.on or src.power <= 0.0):
		return ""  # 전기가 없으면 분류기는 멈춘다
	var offer := sim.offer_of(src)
	if offer.is_empty():
		return ""
	var to_sorter := dst.def.has("sorter")
	var keys := offer.keys()
	keys.sort()
	for k: String in keys:
		if sorts and not _sends(sim, src, l, k):
			continue
		if to_sorter and sim.room_for(dst, k) <= _on_belt(l, k):
			continue
		if int(offer[k]) > 0 and sim.accepts(dst, k):
			return k
	return ""
