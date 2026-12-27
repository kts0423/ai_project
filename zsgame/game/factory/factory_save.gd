## 기계와 컨베이어의 저장 형식. 예전 판의 저장도 여기서 읽는다.
class_name FactorySave
extends RefCounted

# --- 저장 ---

static func machine_state(sim: FactorySim, m: FactorySim.Machine) -> Dictionary:
	var d := {
		"enabled": m.enabled, "inputs": m.inputs.duplicate(), "outputs": m.outputs.duplicate(),
		"fuel_left": m.fuel_left, "progress": m.progress, "recipe": m.recipe, "job": m.job, "cycles": m.cycles,
	}
	PowerControl.save_to(m, d)
	Garden.save_to(m, d)
	if m.def.has("battery"):
		d["charge"] = snappedf(m.charge, 0.1)
	if FactorySim.needs_site(m):
		d["site"] = snappedf(m.site, 0.001)
	if not m.vein.is_empty():
		d["vein"] = m.vein
	if not m.seen.is_empty():
		d["seen"] = m.seen.keys()
	if not m.debt.is_empty():
		d["debt"] = m.debt.duplicate()
	if not m.keeps.is_empty():
		d["keeps"] = m.keeps.keys()
	for item: String in m.wear.keys():
		sim.trim_wear(m, item)
	if not m.wear.is_empty():
		d["wear"] = m.wear.duplicate(true)
	return d


static func apply_machine_state(sim: FactorySim, m: FactorySim.Machine, d: Dictionary) -> void:
	m.enabled = bool(d.get("enabled", true))
	m.inputs = _clean_items(d.get("inputs", {}))
	m.outputs = _clean_items(d.get("outputs", {}))
	m.fuel_left = maxf(0.0, float(d.get("fuel_left", 0.0)))
	m.progress = maxf(0.0, float(d.get("progress", 0.0)))
	m.cycles = maxi(0, int(d.get("cycles", 0)))
	PowerControl.load_from(m, d)
	if m.def.has("battery"):
		m.charge = clampf(float(d.get("charge", 0.0)), 0.0, float(m.def["battery"]["capacity"]))
	if FactorySim.needs_site(m):
		m.site = clampf(float(d.get("site", 0.0)), 0.0, 1.0)
	if m.def.has("vein"):
		m.vein = str(d.get("vein", "")) if (m.def["vein"]["kinds"] as Dictionary).values().has(str(d.get("vein", ""))) else ""
		m.site = 1.0 if not m.vein.is_empty() else 0.0
	m.seen = {}
	if m.def.has("sorter") and d.get("seen") is Array:
		for item: Variant in d["seen"]:
			if ItemDB.has_item(str(item)):
				m.seen[str(item)] = true
	m.keeps = {}
	if StorageNet.is_store(m) and d.get("keeps") is Array:
		for g: Variant in d["keeps"]:
			if ItemGroups.IDS.has(g):
				m.keeps[str(g)] = true
	m.debt = {}
	var debt: Variant = d.get("debt")
	if debt is Dictionary:
		for item: String in debt:
			m.debt[item] = clampf(float(debt[item]), 0.0, 1.0)
	var r := str(d.get("recipe", m.recipe))
	if MachineDB.recipes_for(m.type).has(r):
		m.recipe = r
	m.job = bool(d.get("job", false)) and (not m.recipe.is_empty() or m.def.has("compost"))
	Garden.load_from(m, d)
	m.wear = {}
	var wv: Variant = d.get("wear", {})
	if typeof(wv) == TYPE_DICTIONARY:
		for item: Variant in wv:
			var mx := ItemDB.get_max_durability(str(item))
			if mx <= 0 or typeof(wv[item]) != TYPE_ARRAY:
				continue
			var arr: Array = []
			for w: Variant in wv[item]:
				if int(w) > 0:
					arr.append(mini(int(w), mx))
			if not arr.is_empty():
				m.wear[str(item)] = arr
				sim.trim_wear(m, str(item))


static func _clean_items(v: Variant) -> Dictionary:
	var out := {}
	if typeof(v) != TYPE_DICTIONARY:
		return out
	for k: Variant in v:
		var n := int(v[k])
		if n > 0 and ItemDB.has_item(str(k)):
			out[str(k)] = n
	return out


static func link_state(l: FactorySim.Link) -> Dictionary:
	var items: Array = []
	for e: Array in l.items:
		items.append([e[0], snappedf(float(e[1]), 0.001)] + ([int(e[2])] if e.size() > 2 else []))
	var d := {"id": l.id, "from": l.from_id, "to": l.to_id, "items": items}
	if not l.picks.is_empty():
		d["picks"] = l.picks.duplicate(true)
	if not l.held.is_empty():
		d["held"] = l.held.keys()
	return d


## 저장된 분류 설정을 되살린다. v0.83까지는 맡은 아이템 하나("filter")뿐이었다.
static func apply_link_picks(sim: FactorySim, l: FactorySim.Link, d: Dictionary) -> void:
	var picks: Variant = d.get("picks", {d["filter"]: [0, 0]} if not str(d.get("filter", "")).is_empty() else {})
	if picks is Dictionary:
		for item: Variant in picks:
			if sim.set_pick(l, str(item)) and picks[item] is Array and picks[item].size() == 2:
				sim.set_limit(l, str(item), int(picks[item][0]), int(picks[item][1]))
	if d.get("held") is Array:
		for item: Variant in d["held"]:
			if l.picks.has(item) and int(l.picks[item][1]) > 0:
				l.held[str(item)] = true


## 저장된 컨베이어 위 물건을 되살린다(없는 아이템·잘못된 위치는 버림).
static func apply_link_items(sim: FactorySim, l: FactorySim.Link, items: Variant) -> void:
	l.items = []
	if typeof(items) != TYPE_ARRAY:
		return
	var last := INF
	for e: Variant in items:
		if typeof(e) != TYPE_ARRAY or e.size() < 2 or e.size() > 3 or not ItemDB.has_item(str(e[0])):
			continue
		var p := clampf(float(e[1]), 0.0, l.length)
		p = minf(p, last - sim.spacing) if last != INF else p
		if p < 0.0:
			continue
		var w := mini(int(e[2]), ItemDB.get_max_durability(str(e[0]))) if e.size() == 3 else 0
		l.items.append([str(e[0]), p, w] if w > 0 else [str(e[0]), p])
		last = p
