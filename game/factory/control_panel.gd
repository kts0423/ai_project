## 전기 조절 장치(스위치·타이머·배터리 계기·전력 분배기)와 자원 분류기의 기계 창 내용.
## 첫 화면은 panel(), 값을 고르는 목록은 "sub" 이름으로 여는 sub()가 만든다. "a/b"에서 돌아가면 "a".
class_name ControlPanel
extends RefCounted

const LIMITS := [5, 10, 20, 50, 100, 200, 500]
const FILLED := "●"
const SOME := "◐"
const EMPTY := "○"


static func has_panel(m: FactorySim.Machine) -> bool:
	return m.def.has("control") or m.def.has("splitter") or m.def.has("sorter")


## 첫 화면에 줄과 할 일을 더한다.
static func panel(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	if m.def.has("control"):
		_control(sim, m, lines, actions)
	elif m.def.has("splitter"):
		_splitter(sim, m, lines, actions)
	elif m.def.has("sorter"):
		_sorter(sim, m, lines, actions)


## 장치에 맡겨졌거나 순위가 정해진 기계의 창에 붙는 줄.
static func about(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray) -> void:
	for c in PowerControl.holders(sim, m):
		lines.append(L.t("맡은 장치: %s (%s)") % [_where(m, c), FactorySim.status_text(c.status)])
	var net := sim.network_of(m)
	if net != null and net.ranked and m.def.has("power_in"):
		lines.append(L.t("전기 받는 순서: %d순위%s") % [m.rank, L.t(" · 분배기에서 꺼 둠") if _row_closed(net, m.rank) else ""])


## 고르는 목록. 첫 줄(돌아가기)은 창이 붙인다.
static func sub(sim: FactorySim, m: FactorySim.Machine, key: String) -> Array:
	var part := key.split("/")
	match part[0]:
		"targets", "ranks":
			return _machine_rows(sim, m, part[0], part.size() > 1)
		"on", "off":
			return _mark_rows(m, part[0] == "on")
	if part[0].begins_with("link:"):
		var l: FactorySim.Link = sim.links.get(int(part[0].trim_prefix("link:")))
		if l == null or l.from_id != m.id:
			return []
		if part.size() == 3:
			return _limit_rows(l, part[2], part[1] == "most")
		return _pick_rows(sim, m, l)
	return []


static func _open(label: String, key: String) -> Dictionary:
	return {"label": label + " ▸", "kind": "sub", "sub": key}


# ---------------------------------------------------------------- 스위치·타이머·배터리 계기

static func _control(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	var kind := PowerControl.kind(m)
	match kind:
		"timer":
			lines.append(L.t("%s에 켜고 %s에 끕니다 · 지금 %s") % [mark_text(kind, m.mark_on), mark_text(kind, m.mark_off), "%02d:%02d" % [int(sim.hour), int(fposmod(sim.hour, 1.0) * 60.0)]])
		"gauge":
			if m.mark_on > m.mark_off:
				lines.append(L.t("모은 전기가 %s 이상이면 켜고 %s까지 줄면 끕니다(전기를 많이 쓰는 기계에 알맞음)") % [mark_text(kind, m.mark_on), mark_text(kind, m.mark_off)])
			else:
				lines.append(L.t("모은 전기가 %s까지 줄면 켜고 %s까지 차면 끕니다(발전기에 알맞음, 맡긴 발전기는 배터리도 채움)") % [mark_text(kind, m.mark_on), mark_text(kind, m.mark_off)])
	var held := PowerControl.reachable(sim, m).filter(func(t: FactorySim.Machine) -> bool: return m.targets.has(t.id))
	lines.append(L.t("맡은 기계: %s") % (_kinds_text(held) if not held.is_empty() else L.t("없음. 같은 전력망의 기계를 맡기세요")))
	actions.append(_open(L.t("맡길 기계 고르기"), "targets"))
	if kind != "switch":
		actions.append(_open(L.t("켜는 때: %s") % mark_text(kind, m.mark_on), "on"))
		actions.append(_open(L.t("끄는 때: %s") % mark_text(kind, m.mark_off), "off"))


static func mark_text(kind: String, value: int) -> String:
	return L.t("%d시") % value if kind == "timer" else "%d%%" % value


static func _mark_rows(m: FactorySim.Machine, turns_on: bool) -> Array:
	var out: Array = []
	var now := m.mark_on if turns_on else m.mark_off
	for v in PowerControl.marks_of(m):
		if v != (m.mark_off if turns_on else m.mark_on):
			out.append({"label": "%s %s" % [FILLED if v == now else EMPTY, mark_text(PowerControl.kind(m), v)], "kind": "mark", "turns_on": turns_on, "value": v})
	return out


# ---------------------------------------------------------------- 기계 고르기(맡기기·순위)

static func _machine_rows(sim: FactorySim, m: FactorySim.Machine, what: String, each: bool) -> Array:
	var all := PowerControl.reachable(sim, m)
	if all.is_empty():
		return [{"label": L.t("같은 전력망에 고를 기계가 없습니다. 가까이 놓거나 전선주로 이으세요"), "kind": ""}]
	var out: Array = []
	if each:
		for t in all:
			out.append(_machine_row(m, what, [t], _where(m, t)))
		return out
	var groups := {}
	for t in all:
		if not groups.has(t.type):
			groups[t.type] = []
		groups[t.type].append(t)
	for type: String in groups:
		var list: Array = groups[type]
		out.append(_machine_row(m, what, list, L.t("%s %d대") % [MachineDB.machine_name(type), list.size()]))
	if all.size() > groups.size():
		out.append(_open(L.t("하나씩 고르기(방향과 거리)"), what + "/each"))
	return out


static func _machine_row(m: FactorySim.Machine, what: String, list: Array, title: String) -> Dictionary:
	var ids: Array = list.map(func(t: FactorySim.Machine) -> int: return t.id)
	if what == "targets":
		var n := ids.filter(func(id: int) -> bool: return m.targets.has(id)).size()
		var mark := EMPTY if n == 0 else (FILLED if n == ids.size() else SOME)
		var label := "%s %s" % [mark, title] + (L.t(" · %d대 맡김") % n if n > 0 and n < ids.size() else "")
		return {"label": label, "kind": "target", "ids": ids, "on": n < ids.size()}
	var ranks := {}
	for t: FactorySim.Machine in list:
		ranks[t.rank] = true
	var now: int = ranks.keys()[0]
	var next := now % PowerControl.RANKS + 1 if ranks.size() == 1 else 1
	var state := L.t("%d순위") % now if ranks.size() == 1 else L.t("섞여 있음")
	return {"label": L.t("%s · %s → %d순위로") % [title, state, next], "kind": "rank", "ids": ids, "rank": next}


static func _where(from: FactorySim.Machine, to: FactorySim.Machine) -> String:
	return L.t("%s쪽 %dm %s") % [GuardSystem.compass(to.pos - from.pos), maxi(1, roundi(from.pos.distance_to(to.pos))), MachineDB.machine_name(to.type)]


static func _kinds_text(list: Array) -> String:
	var n := {}
	for t: FactorySim.Machine in list:
		n[t.type] = int(n.get(t.type, 0)) + 1
	var parts: PackedStringArray = []
	for type: String in n:
		parts.append("%s %d" % [MachineDB.machine_name(type), n[type]])
	return ", ".join(parts)


# ---------------------------------------------------------------- 전력 분배기

static func _row_closed(net: FactorySim.Network, rank: int) -> bool:
	return net.splitters.any(func(s: FactorySim.Machine) -> bool: return s.enabled and s.closed_rows.has(rank))


static func _splitter(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	lines.append(L.t("전기가 모자라면 1순위부터 채우고 뒤 순위를 줄입니다. 따로 정하지 않은 기계는 2순위"))
	var net := sim.network_of(m)
	for r in range(1, PowerControl.RANKS + 1):
		var list := PowerControl.reachable(sim, m).filter(func(t: FactorySim.Machine) -> bool: return t.rank == r)
		var state := L.t("꺼 둠") if _row_closed(net, r) else (L.t("필요 %dW 중 %d%% 받음") % [roundi(net.rank_demand[r - 1]), roundi(net.rank_share[r - 1] * 100.0)] if m.enabled and net.rank_demand[r - 1] > 0.0 else L.t("쓰는 전기 없음"))
		lines.append("%s: %s · %s" % [L.t("%d순위") % r, _kinds_text(list) if not list.is_empty() else "-", state])
	actions.append(_open(L.t("기계마다 순위 정하기"), "ranks"))
	for r in range(1, PowerControl.RANKS + 1):
		actions.append({"label": (L.t("%d순위 다시 켜기") if m.closed_rows.has(r) else L.t("%d순위 모두 끄기")) % r, "kind": "row", "row": r})


# ---------------------------------------------------------------- 자원 분류기

static func _links_from(sim: FactorySim, m: FactorySim.Machine) -> Array:
	var ids := sim.links.keys()
	ids.sort()
	return ids.map(func(id: int) -> FactorySim.Link: return sim.links[id]).filter(func(l: FactorySim.Link) -> bool: return l.from_id == m.id)


static func _sorter(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	var out := _links_from(sim, m)
	for l: FactorySim.Link in out:
		var where := _link_where(sim, m, l)
		lines.append("%s ← %s" % [where, picks_text(l)])
		actions.append(_open(L.t("%s: 보낼 것 고르기") % where, "link:%d" % l.id))
	if out.is_empty():
		lines.append(L.t("컨베이어로 들어온 것을 나가는 컨베이어마다 정한 아이템만 보냅니다. 나가는 컨베이어를 이어 주세요"))
	elif sim.filter_choices(m).is_empty():
		lines.append(L.t("물건이 한 번 지나가면 컨베이어마다 맡길 아이템을 고를 수 있습니다"))


static func _link_where(sim: FactorySim, m: FactorySim.Machine, l: FactorySim.Link) -> String:
	var to: FactorySim.Machine = sim.machines[l.to_id]
	return L.t("%s쪽 %dm %s") % [GuardSystem.compass(to.pos - m.pos), roundi(l.length), MachineDB.machine_name(to.type)]


static func picks_text(l: FactorySim.Link) -> String:
	if l.picks.is_empty():
		return L.t("나머지 모두")
	var parts: PackedStringArray = []
	for item: String in l.picks:
		parts.append(ItemDB.get_display_name(item) + (L.t("(최대 %d%s)") % [int(l.picks[item][1]), L.t(", 참") if l.held.has(item) else ""] if int(l.picks[item][1]) > 0 else ""))
	return ", ".join(parts)


static func _pick_rows(sim: FactorySim, m: FactorySim.Machine, l: FactorySim.Link) -> Array:
	var out: Array = [{"label": "%s %s" % [FILLED if l.picks.is_empty() else EMPTY, L.t("나머지 모두")], "kind": "pick", "link": l.id, "pick": "", "on": true}]
	for item in sim.filter_choices(m):
		var has := l.picks.has(item)
		out.append({"label": "%s %s" % [FILLED if has else EMPTY, ItemDB.get_display_name(item)], "kind": "pick", "link": l.id, "pick": item, "on": not has, "item": item})
		if not has:
			continue
		var least := int(l.picks[item][0])
		var most := int(l.picks[item][1])
		out.append(_open("      " + L.t("최대: %s") % (L.t("%d개까지 채움") % most if most > 0 else L.t("제한 없음")), "link:%d/most/%s" % [l.id, item]))
		if most > 0:
			out.append(_open("      " + L.t("최소: %s") % _least_text(least, most), "link:%d/least/%s" % [l.id, item]))
	return out


static func _least_text(least: int, most: int) -> String:
	return L.t("하나라도 줄면 다시 채움") if least == most - 1 else L.t("%d개로 줄면 다시 채움") % least


static func _limit_rows(l: FactorySim.Link, item: String, for_most: bool) -> Array:
	var out: Array = []
	if not l.picks.has(item):
		return out
	var least := int(l.picks[item][0])
	var most := int(l.picks[item][1])
	if for_most:
		for v: int in [0] + LIMITS:
			out.append({"label": "%s %s" % [FILLED if v == most else EMPTY, L.t("%d개까지 채움") % v if v > 0 else L.t("제한 없음")], "kind": "limit", "link": l.id, "pick": item, "least": maxi(0, v - 1), "most": v})
		return out
	var seen := {}
	for v: int in [most - 1, most * 3 / 4, most / 2, most / 4, 0]:
		if not seen.has(v):
			seen[v] = true
			out.append({"label": "%s %s" % [FILLED if v == least else EMPTY, _least_text(v, most)], "kind": "limit", "link": l.id, "pick": item, "least": v, "most": most})
	return out
