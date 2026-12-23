## 기지 관리함: 넣어 둔 재료로 둘레의 부서진 건축물을 하나씩 천천히 고친다.
## 비용은 망치로 고칠 때와 같고, 나머지(소수)는 재료별로 쌓아 두었다가 1이 되면 뺀다. 맞고 있는 것은 고치지 않는다.
class_name Caretaker
extends RefCounted

const TICK := 1.0


## dt초 동안의 일. since_hit(piece_id) = 마지막으로 맞은 뒤 지난 초.
static func run(m: FactorySim.Machine, dt: float, bs: BuildingSystem, since_hit: Callable) -> void:
	if not m.enabled:
		m.status = "off"
		return
	m.progress += dt
	if m.progress < TICK:
		return
	var budget := m.progress * float(m.def["caretaker"]["rate"])  # 이번에 고칠 수 있는 내구도 비율의 합
	m.progress = 0.0
	var hurt := damaged(m, bs)
	m.status = "watching" if hurt.is_empty() else "waiting_calm"
	for p in hurt:
		if since_hit.call(p.piece_id) < float(m.def["caretaker"]["quiet"]):
			continue
		var done := _repair(m, p, budget)
		if done > 0.0:
			m.status = "repairing"
			budget -= done
			if budget <= 0.0001:
				return
		elif m.status != "repairing":
			m.status = "no_material"


## 고칠 곳. 많이 부서진 것부터.
static func damaged(m: FactorySim.Machine, bs: BuildingSystem) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	var r := float(m.def["caretaker"]["radius"])
	for id: int in bs.pieces:
		var p: StructurePiece = bs.pieces[id]
		if p.hp > 0.0 and p.hp < p.max_hp() - 0.01 and p.global_position.distance_to(m.pos) <= r:
			out.append(p)
	out.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return a.hp / a.max_hp() < b.hp / b.max_hp())
	return out


## 재료가 있으면 최대 share(내구도 비율)만큼 고친다. 고친 비율.
static func _repair(m: FactorySim.Machine, p: StructurePiece, share: float) -> float:
	share = minf(share, 1.0 - p.hp / p.max_hp())
	var cost := StructureDB.cost(p.type, p.tier)
	var debt := {}
	for item: String in cost:
		debt[item] = float(m.debt.get(item, 0.0)) + float(cost[item]) * StructureDB.repair_cost_ratio * share
		if floori(debt[item]) > int(m.inputs.get(item, 0)) or int(m.inputs.get(item, 0)) <= 0:
			return 0.0
	for item: String in debt:
		var pay := floori(debt[item])
		m.debt[item] = debt[item] - pay
		if pay > 0:
			m.inputs[item] = int(m.inputs[item]) - pay
			if int(m.inputs[item]) <= 0:
				m.inputs.erase(item)
	p.repair_by(p.max_hp() * share)
	return share


## 지금 고칠 곳을 모두 고치는 데 더 필요한 재료(넣어 둔 것을 뺀 수).
static func missing(m: FactorySim.Machine, bs: BuildingSystem) -> Dictionary:
	var need := {}
	for p in damaged(m, bs):
		var cost := StructureDB.cost(p.type, p.tier)
		for item: String in cost:
			need[item] = float(need.get(item, 0.0)) + float(cost[item]) * StructureDB.repair_cost_ratio * (1.0 - p.hp / p.max_hp())
	var out := {}
	for item: String in need:
		var n := ceili(need[item] - 0.001) - int(m.inputs.get(item, 0))
		if n > 0:
			out[item] = n
	return out
