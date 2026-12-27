## 전기 조절 장치의 규칙: 스위치·타이머·배터리 계기가 맡은 기계를 켜고 끄고, 전력 분배기가 전기를 나누는 순서를 정한다.
## 장치는 같은 전력망에 있는 기계 가운데 고른 것만 맡는다. 여러 장치가 한 기계를 맡으면 모두 켜 두어야 돈다.
## 장면 노드 없이 숫자만 다룬다(FactorySim이 전력을 나누기 바로 전에 부른다).
class_name PowerControl
extends RefCounted

const RANKS := 3
const DEFAULT_RANK := 2


static func kind(m: FactorySim.Machine) -> String:
	return str(m.def["control"]["kind"]) if m != null and m.def.has("control") else ""


## 장치가 맡을 수 있는 기계: 전기를 쓰는 것과 연료로 전기를 만드는 것.
static func can_hold(m: FactorySim.Machine) -> bool:
	return m.def.has("power_in") or (m.def.has("power_out") and m.def.has("fuel"))


## 이 장치와 같은 전력망에서 맡을 수 있는(분배기면 순위를 정할 수 있는) 기계. 가까운 것부터.
static func reachable(sim: FactorySim, c: FactorySim.Machine) -> Array[FactorySim.Machine]:
	var out: Array[FactorySim.Machine] = []
	var net := sim.network_of(c)
	if net == null:
		return out
	for id in net.members:
		var m: FactorySim.Machine = sim.machines[id]
		if m.def.has("power_in") if c.def.has("splitter") else can_hold(m):
			out.append(m)
	out.sort_custom(func(a: FactorySim.Machine, b: FactorySim.Machine) -> bool:
		var da := a.pos.distance_squared_to(c.pos)
		var db := b.pos.distance_squared_to(c.pos)
		return a.id < b.id if is_equal_approx(da, db) else da < db)
	return out


## 이 기계를 맡은 장치들(같은 전력망에 있는 것만).
static func holders(sim: FactorySim, m: FactorySim.Machine) -> Array[FactorySim.Machine]:
	var out: Array[FactorySim.Machine] = []
	var net := sim.network_of(m)
	if net != null:
		for c: FactorySim.Machine in net.controls:
			if c.targets.has(m.id):
				out.append(c)
	return out


static func set_targets(sim: FactorySim, c: FactorySim.Machine, ids: Array, on: bool) -> bool:
	if kind(c).is_empty() or ids.is_empty():
		return false
	var net := sim.network_of(c)
	for id: int in ids:
		var m := sim.get_machine(id)
		if m == null or m.network != net.id or not can_hold(m):
			return false
	for id: int in ids:
		if on:
			c.targets[id] = true
		else:
			c.targets.erase(id)
	return true


## 고를 수 있는 값: 타이머는 시각(0~23), 배터리 계기는 모은 양(0~100%, 10씩).
static func marks_of(c: FactorySim.Machine) -> PackedInt32Array:
	return PackedInt32Array(range(0, 24)) if kind(c) == "timer" else PackedInt32Array(range(0, 101, 10)) if kind(c) == "gauge" else PackedInt32Array()


## 켜는 때(양)나 끄는 때(양)를 정한다. 둘이 같을 수는 없다.
static func set_mark(c: FactorySim.Machine, turns_on: bool, value: int) -> bool:
	if not marks_of(c).has(value) or value == (c.mark_off if turns_on else c.mark_on):
		return false
	if turns_on:
		c.mark_on = value
	else:
		c.mark_off = value
	return true


static func set_rank(sim: FactorySim, c: FactorySim.Machine, ids: Array, rank: int) -> bool:
	if not c.def.has("splitter") or ids.is_empty() or rank < 1 or rank > RANKS:
		return false
	var net := sim.network_of(c)
	for id: int in ids:
		var m := sim.get_machine(id)
		if m == null or m.network != net.id or not m.def.has("power_in"):
			return false
	for id: int in ids:
		sim.machines[id].rank = rank
	return true


## 타이머: 지금이 켜 둘 때인가. 켜는 때가 끄는 때보다 늦으면 자정을 넘긴다.
static func in_hours(hour: float, from: int, to: int) -> bool:
	return hour >= from and hour < to if from < to else hour >= from or hour < to


## 배터리 계기: 켜는 양이 끄는 양보다 크면 넉넉할 때 켜고(전기 많이 쓰는 기계), 작으면 모자랄 때 켠다(발전기).
## 두 양 사이에서는 지금 상태를 그대로 둔다.
static func by_charge(was: bool, percent: float, on_at: int, off_at: int) -> bool:
	const SLACK := 0.05
	if on_at > off_at:
		return true if percent >= on_at - SLACK else (false if percent <= off_at + SLACK else was)
	return true if percent <= on_at + SLACK else (false if percent >= off_at - SLACK else was)


## 전력망에 모아 둔 전기(%). 배터리가 없으면 -1.
static func stored_percent(sim: FactorySim, net: FactorySim.Network) -> float:
	var have := 0.0
	var room := 0.0
	for id in net.batteries:
		var b: FactorySim.Machine = sim.machines[id]
		if b.on:
			have += b.charge
			room += float(b.def["battery"]["capacity"])
	return 100.0 * have / room if room > 0.0 else -1.0


## 장치마다 지금 켜 둘지 정하고, 꺼 둔 장치가 맡은 기계를 멈춘다(cut).
static func update(sim: FactorySim) -> void:
	for id in sim.cut_ids:
		var m: FactorySim.Machine = sim.machines.get(id)
		if m != null:
			m.cut = false
			m.topped = false
	sim.cut_ids.clear()
	for net: FactorySim.Network in sim.ruled:
		for c: FactorySim.Machine in net.controls:
			_decide(sim, net, c)
			for id: int in c.targets:
				var m: FactorySim.Machine = sim.machines.get(id)
				if m == null or m.network != net.id:
					continue
				if not c.feeding:
					m.cut = true
					sim.cut_ids.append(id)
				elif m.def.has("fuel") and kind(c) == "gauge":
					m.topped = true
					sim.cut_ids.append(id)
		net.ranked = false
		var closed := {}
		for s: FactorySim.Machine in net.splitters:
			if s.enabled:
				net.ranked = true
				closed.merge(s.closed_rows)
		if not closed.is_empty():
			for id in net.members:
				var m: FactorySim.Machine = sim.machines[id]
				if closed.has(m.rank) and m.def.has("power_in"):
					m.cut = true
					sim.cut_ids.append(id)


static func _decide(sim: FactorySim, net: FactorySim.Network, c: FactorySim.Machine) -> void:
	var state := ""
	match kind(c):
		"switch":
			c.feeding = c.enabled
		"timer":
			c.feeding = c.enabled and in_hours(sim.hour, c.mark_on, c.mark_off)
		"gauge":
			var percent := stored_percent(sim, net)
			if percent < 0.0:
				state = "no_battery"
			c.feeding = c.enabled and by_charge(c.feeding, maxf(0.0, percent), c.mark_on, c.mark_off)
	if not c.enabled and kind(c) != "switch":
		state = "off"
	elif c.targets.is_empty():
		state = "no_targets"
	elif state.is_empty():
		state = "feeding" if c.feeding else "holding"
	c.status = state


# --- 저장 ---

static func save_to(m: FactorySim.Machine, d: Dictionary) -> void:
	if m.rank != DEFAULT_RANK:
		d["rank"] = m.rank
	if m.def.has("control"):
		d["targets"] = m.targets.keys()
		d["marks"] = [m.mark_on, m.mark_off]
		d["feeding"] = m.feeding
	if not m.closed_rows.is_empty():
		d["closed_rows"] = m.closed_rows.keys()


static func load_from(m: FactorySim.Machine, d: Dictionary) -> void:
	m.rank = clampi(int(d.get("rank", DEFAULT_RANK)), 1, RANKS)
	m.targets = {}
	m.closed_rows = {}
	if m.def.has("control"):
		if d.get("targets") is Array:
			for id: Variant in d["targets"]:
				m.targets[int(id)] = true
		var marks: Variant = d.get("marks")
		if marks is Array and marks.size() == 2 and marks_of(m).has(int(marks[0])) and marks_of(m).has(int(marks[1])) and int(marks[0]) != int(marks[1]):
			m.mark_on = int(marks[0])
			m.mark_off = int(marks[1])
		m.feeding = bool(d.get("feeding", false))
	if m.def.has("splitter") and d.get("closed_rows") is Array:
		for r: Variant in d["closed_rows"]:
			if int(r) >= 1 and int(r) <= RANKS:
				m.closed_rows[int(r)] = true
