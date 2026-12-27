## 기계 창에 보일 글과 고를 수 있는 일.
class_name FactoryPanel
extends RefCounted

var fs: FactorySystem

const RECIPE_ROWS := 3  # 제작법이 이보다 많으면 기계 창에 바로 늘어놓지 않는다


func _init(f: FactorySystem) -> void:
	fs = f


# --- 기계 창(HUD) ---

func short_status(id: int) -> String:
	var m: FactorySim.Machine = fs.sim.machines.get(id)
	if m == null:
		return ""
	if m.def.has("outpost"):
		var os := OutpostSystem.find(fs.get_tree()) if fs.is_inside_tree() else null
		return os.info_text(fs.machine_piece(id)) if os != null else ""
	if m.def.has("service"):
		return L.t("곁에 선 탈것 %d") % ServiceBay.cars_near(fs.machine_piece(id)).size()
	if m.def.has("caretaker"):
		return FactorySim.status_text(m.status)
	if m.def.has("capacity"):
		var held := L.t("물건 %d/%d") % [FactorySim._total(m.inputs), int(m.def["capacity"])]
		return held if m.keeps.is_empty() else "%s · %s" % [ItemGroups.names_text(m.keeps), held]
	if m.def.has("battery"):
		return "%d%% · %s" % [roundi(fs.sim.charge_ratio(m) * 100.0), FactorySim.status_text(m.status)]
	return FactorySim.status_text(m.status)


## 기계 창 내용: {title, lines, actions:[{label, kind, item, recipe}]}
## tech를 주면 잠긴 제작법은 바꾸기 순환에서 건너뛴다.
func panel_info(id: int, inv: Inventory, tech: TechState = null) -> Dictionary:
	var m: FactorySim.Machine = fs.sim.machines.get(id)
	if m == null:
		return {}
	var lines: PackedStringArray = []
	var actions: Array = []
	var title := MachineDB.machine_name(m.type)
	if m.def.has("service"):
		ServiceBay.panel(fs, m, lines, actions)
		return {"title": title, "lines": lines, "actions": actions}
	if m.def.has("outpost"):
		var os := OutpostSystem.find(fs.get_tree()) if fs.is_inside_tree() else null
		if os != null:
			lines.append("%s: %s" % [os.name_of(fs.machine_piece(id)), os.info_text(fs.machine_piece(id))])
		lines.append(L.t("지도와 나침반에 표시되고, 하루에 하나씩 %dm 안의 모르는 볼거리를 알아냅니다") % int(m.def["outpost"]["scout"]))
		lines.append(L.t("%dm 안에 침대나 야영 천막을 두면 쓰러졌을 때 여기서 일어날 수 있습니다") % int(m.def["outpost"]["radius"]))
		return {"title": title, "lines": lines, "actions": actions}
	if not m.def.has("capacity") and m.type != "power_pole":
		var st := FactorySim.status_text(m.status)
		if m.def.has("produce") or m.job or m.status == "collecting":
			var total := fs.sim.cycle_total(m)
			if total > 0.0:
				st += L.t(" · 진행 %d%%") % roundi(clampf(m.progress / total, 0.0, 1.0) * 100.0)
		lines.append(L.t("상태: %s") % st)
	var net := fs.sim.network_of(m)
	if net != null:
		lines.append(L.t("전력망: 공급 %dW / 사용 %dW%s") % [roundi(net.supply), roundi(net.demand), "" if net.satisfaction >= 0.999 else L.t(" (부족 %d%%)") % roundi((1.0 - net.satisfaction) * 100.0)])
		if net.capacity > 0.0:
			lines.append(_storage_text(net))
	if bool(m.def.get("wind", false)):
		lines.append(L.t("발전량: 지금 %dW (최대 %dW) · 바람 %d%%") % [roundi(PowerGrid.free_output(fs.sim, m, 0.0, fs.wind_now())) if m.enabled else 0, int(m.def["power_out"]), roundi(fs.wind_now() * 100.0)])
		lines.append(L.t("이 자리: 바람 %d%% 받음 · 높고 둘레가 트일수록 좋음") % roundi(m.site * 100.0))
	elif m.def.has("grid"):
		lines.append(L.t("도로에서 %dm 안에 있어야 하고, 발전소가 도는 동안 %dW를 냅니다") % [int(m.def["grid"]["range"]), int(m.def["power_out"])])
		var fs := FacilitySystem.find(fs.get_tree()) if fs.is_inside_tree() else null
		var left := fs.grid_days_left() if fs != null else 0.0
		lines.append(L.t("발전소: 앞으로 %d일 %d시간 가동") % [int(left), int(fposmod(left, 1.0) * 24.0)] if left > 0.0 else L.t("발전소: 멈춤. 지도에 표시된 발전소를 돌리세요"))
	elif m.def.has("power_out"):
		lines.append(L.t("발전량: %dW%s") % [int(m.def["power_out"]), L.t(" (햇빛에 따라)") if bool(m.def.get("solar", false)) else ""])
	if m.def.has("battery"):
		lines.append(L.t("이 배터리: %d%% 참 · 한꺼번에 최대 %dW") % [roundi(fs.sim.charge_ratio(m) * 100.0), int(m.def["battery"]["rate"])])
		lines.append(L.t("햇빛과 바람에서 쓰고 남은 전기만 모읍니다"))
	if m.def.has("door_opener"):
		lines.append(L.t("맡은 문: %d개(%.1fm 안) · 전기가 끊기면 손으로 여닫습니다") % [(fs.doors.get(id, []) as Array).size(), float(m.def["door_opener"]["reach"])])
	if m.def.has("sensor"):
		lines.append(L.t("둘레 %dm 안의 좀비를 벽 너머로도 느낍니다. 같은 전력망의 경보기와 전기 울타리에 알립니다") % int(m.def["sensor"]["range"]))
	if m.def.has("fence"):
		lines.append(L.t("닿은 좀비에게 %.1f초마다 피해 %d, 잠깐 멈춤 · 사람은 다치지 않습니다") % [float(m.def["fence"]["every"]), int(m.def["fence"]["damage"])])
		lines.append(L.t("같은 전력망에 센서가 있으면 좀비가 가까울 때만 켜져 전기를 아낍니다"))
	if m.def.has("alarm"):
		lines.append(L.t("센서가 좀비를 느끼면 방향과 수를 알리고 울립니다 · 소리는 %dm까지 좀비도 듣습니다") % int(m.def["alarm"]["noise"]))
	if m.def.has("light"):
		lines.append(L.t("어두워지면 저절로 켜집니다 · 밝히는 거리 %dm") % int(m.def["light"]["range"]))
	if m.def.has("power_in"):
		lines.append(L.t("필요 전력: %dW") % int(m.def["power_in"]))
	if m.def.has("fuel"):
		var fuels: PackedStringArray = []
		var burn := m.fuel_left
		for f: String in m.def["fuel"]:
			fuels.append(L.t("%s(%d초)") % [ItemDB.get_display_name(f), int(m.def["fuel"][f])])
			burn += float(m.inputs.get(f, 0)) * float(m.def["fuel"][f])
		lines.append(L.t("연료: %s · 넣은 연료로 %s 더 탐") % [", ".join(fuels), _clock(burn)])
	if m.def.has("warmth_radius"):
		lines.append(L.t("온기: 불이 타는 동안 반경 %dm 안에서 +%d°C") % [int(m.def["warmth_radius"]), int(m.def.get("warmth_c", 0))])
	if m.def.has("trees"):
		var full := int(m.def["trees"]["full"])
		var count := roundi(m.site * full)
		lines.append(L.t("둘레 %dm 안의 나무: %s그루 · %d그루부터 가장 빠름") % [int(m.def["trees"]["range"]), str(count) + ("+" if count >= full else ""), full])
		if count > 0:
			lines.append(L.t("%s %d개에 %.1f초 · 나무는 베어 없어지지 않습니다") % [ItemDB.get_display_name("wood"), int(m.def["produce"]["wood"]), float(m.def["cycle"]) / m.site])
	elif m.def.has("river"):
		lines.append(L.t("강에서 %dm 안에 놓아야 합니다 · %d초마다 %s") % [int(m.def["river"]["range"]), int(m.def["cycle"]), _items_text(m.def["produce"])])
	elif m.def.has("vein"):
		if m.vein.is_empty():
			lines.append(L.t("철이나 유황 광맥에서 %dm 안에 놓아야 합니다") % int(m.def["vein"]["range"]))
		else:
			lines.append(L.t("채굴: %d초마다 %s · 광맥은 줄어들지 않습니다") % [int(m.def["cycle"]), _items_text(FactorySim.yield_of(m))])
	elif m.def.has("produce"):
		lines.append(L.t("채굴: %d초마다 %s, %d번마다 %s") % [int(m.def["cycle"]), _items_text(m.def["produce"]), int(m.def.get("bonus_every", 0)), _items_text(m.def.get("bonus", {}))])
	if m.def.has("station"):
		var r := CraftingDB.get_recipe(m.recipe)
		lines.append(L.t("제작법: %s ← %s (%d초)") % [CraftingDB.get_display_name(m.recipe), CraftingDB.describe_inputs(m.recipe), int(CraftingDB.recipe_time(m.recipe))])
		if not r.is_empty():
			var others := recipe_actions(id, inv, tech)
			if others.size() > RECIPE_ROWS:  # 많으면 따로 목록을 연다
				actions.append({"label": L.t("제작법 고르기 ▸ (%d가지)") % others.size(), "kind": "sub", "sub": "recipes"})
			else:
				actions.append_array(others)
	if m.def.has("ammo"):
		lines.append(L.t("사거리 %dm · 한 발 피해 %d · 탄약 1개/발") % [int(m.def.get("range", 0)), int(m.def.get("damage", 0))])
	if m.def.has("rain"):
		var r: Dictionary = m.def["rain"]
		lines.append(L.t("비가 오는 동안 %d초마다 %s 1개(폭풍 때 더 빨리) · 최대 %d개") % [int(r.get("sec_per_item", 0)), ItemDB.get_display_name(str(r.get("item", ""))), int(m.def.get("buffer", 0))])
		lines.append(L.t("지붕·바닥 아래에서는 비를 받지 못합니다. 빗물은 모닥불에 끓여 마시세요"))
	Garden.panel(fs.sim, m, lines, actions)
	if bool(m.def.get("radio", false)):
		var eg := fs.get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		if eg != null:
			lines.append_array(eg.radio_lines(m.status == "listening"))
			var act := eg.radio_action(m.status == "listening")
			if not act.is_empty():
				actions.append(act)
	var ins := 0
	var outs := 0
	for l: FactorySim.Link in fs.sim.links.values():
		if l.to_id == id:
			ins += 1
		if l.from_id == id:
			outs += 1
	if ins + outs > 0:
		lines.append(L.t("컨베이어: 들어옴 %d · 나감 %d") % [ins, outs])
	if m.def.has("caretaker") and fs.bs != null:
		var hurt := Caretaker.damaged(m, fs.bs)
		lines.append(L.t("상태: %s") % FactorySim.status_text(m.status))
		lines.append(L.t("둘레 %dm 안에서 고칠 곳: %d") % [int(m.def["caretaker"]["radius"]), hurt.size()])
		var lack := Caretaker.missing(m, fs.bs)
		if not lack.is_empty():
			lines.append(L.t("더 필요한 재료: %s") % _items_text(lack))
	if ControlPanel.has_panel(m):
		ControlPanel.panel(fs.sim, m, lines, actions)
	ControlPanel.about(fs.sim, m, lines)
	if m.def.has("capacity"):
		lines.append(L.t("보관: %d/%d") % [FactorySim._total(m.inputs), int(m.def["capacity"])])
	else:
		if not m.inputs.is_empty():
			lines.append(L.t("입력: %s") % _items_text(m.inputs))
		if not m.outputs.is_empty():
			lines.append(L.t("출력: %s") % _items_text(m.outputs))
	# 꺼내기
	for d: Dictionary in [m.outputs, m.inputs]:
		var keys := d.keys()
		keys.sort()
		for item: String in keys:
			actions.append({"label": L.t("꺼내기 ◀ %s x%d") % [ItemDB.get_display_name(item), int(d[item])], "kind": "take", "item": item})
	# 넣기(가진 것 중 받는 것)
	if inv != null:
		var bag := fs.sim.bag_items_for(m, inv) if m.def.has("capacity") else PackedStringArray()
		if bag.size() > 1 and fs.sim.room_for(m, bag[0]) > 0:
			actions.push_front({"label": L.t("모두 넣기 ▶ 빠른 칸 물건만 남김 (%d종)") % bag.size(), "kind": "insert_all"})
		var seen := {}
		for i in inv.slot_count:
			var s: Variant = inv.get_slot(i)
			if s == null:
				continue
			var item := str(s["id"])
			if seen.has(item):
				continue
			seen[item] = true
			if fs.sim.accepts(m, item) and fs.sim.room_for(m, item) > 0:
				actions.append({"label": L.t("넣기 ▶ %s (가진 것 %d)") % [ItemDB.get_display_name(item), inv.count_item(item)], "kind": "insert", "item": item})
	if m.type != "power_pole" and (not m.def.has("capacity") or m.def.has("caretaker")):
		var turn := {"label": L.t("끄기") if m.enabled else L.t("켜기"), "kind": "toggle"}
		if m.def.has("control"):
			actions.push_front(turn)
		else:
			actions.append(turn)
	return {"title": title, "lines": lines, "actions": actions}


## 기계 창에서 연 목록(제작법, 맡길 기계, 시각, 분류기에서 보낼 것 …). 첫 줄은 돌아가기.
func sub_actions(id: int, key: String, inv: Inventory, tech: TechState = null) -> Array:
	var out: Array = [{"label": L.t("◂ 돌아가기"), "kind": "sub", "sub": key.get_slice("/", 0) if key.contains("/") else ""}]
	if key == "recipes":
		out.append_array(recipe_actions(id, inv, tech))
	elif fs.sim.machines.has(id):
		out.append_array(ControlPanel.sub(fs.sim, fs.sim.machines[id], key))
	return out


## 이 기계에서 고를 수 있는(연구한) 다른 제작법 줄. 가진 재료로 바로 되는 것이 위.
func recipe_actions(id: int, inv: Inventory, tech: TechState = null) -> Array:
	var m: FactorySim.Machine = fs.sim.machines.get(id)
	var ready: Array = []
	var rest: Array = []
	if m == null:
		return ready
	for rid in MachineDB.recipes_for(m.type):
		if rid == m.recipe or (tech != null and not tech.is_unlocked("recipes", rid)):
			continue
		var out: Dictionary = CraftingDB.get_recipe(rid).get("outputs", {})
		var a := {"label": L.t("제작법 바꾸기 → %s  ←  %s") % [CraftingDB.get_display_name(rid), CraftingDB.describe_inputs(rid)], "kind": "recipe", "recipe": rid, "item": str(out.keys()[0]) if not out.is_empty() else ""}
		(ready if inv != null and CraftingDB.has_inputs(inv, rid) else rest).append(a)
	return ready + rest


## 전력망의 배터리: 모은 정도와, 지금대로면 얼마나 버티는지(또는 언제 가득 차는지).
static func _storage_text(net: FactorySim.Network) -> String:
	var text := L.t("모아 둔 전기: %d%%") % roundi(100.0 * net.stored / net.capacity)
	if net.flow < -0.5:
		text += L.t(" · 지금대로면 %s 버팀") % _clock(net.stored / -net.flow)
	elif net.flow > 0.5:
		text += L.t(" · %s 뒤 가득") % _clock((net.capacity - net.stored) / net.flow)
	return text


## 초 → "m:ss"
static func _clock(sec: float) -> String:
	var s := maxi(0, ceili(sec))
	return "%d:%02d" % [s / 60, s % 60]


static func _items_text(d: Dictionary) -> String:
	var parts: PackedStringArray = []
	var keys := d.keys()
	keys.sort()
	for k: String in keys:
		parts.append("%s %d" % [ItemDB.get_display_name(k), int(d[k])])
	return ", ".join(parts) if not parts.is_empty() else "-"
