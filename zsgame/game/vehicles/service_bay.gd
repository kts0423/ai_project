## 탈것 정비대: 곁에 선 차와 배를 둘레 보관함의 재료로 손보고 짐을 제자리로 내린다.
## 켜 두면(Machine.enabled) 타고 돌아와 내릴 때 저절로 한다. 그때 짐칸의 연료는 다음 길에 쓰도록 남긴다.
class_name ServiceBay
extends RefCounted


static func reach_of(bay: StructurePiece) -> float:
	return float(MachineDB.get_def(bay.type)["service"]["reach"])


## 이 정비대가 손보는 차와 배(가까운 것부터). 타고 있는 것은 뺀다.
static func cars_near(bay: StructurePiece) -> Array[Vehicle]:
	var out: Array[Vehicle] = []
	var sys := VehicleSystem.find(bay.get_tree()) if bay.is_inside_tree() else null
	if sys == null:
		return out
	var at := bay.global_position + Vector3.UP
	for v in sys.all():
		if not v.is_driven() and v.closest_point(at).distance_to(at) <= reach_of(bay):
			out.append(v)
	out.sort_custom(func(a: Vehicle, b: Vehicle) -> bool: return a.global_position.distance_squared_to(at) < b.global_position.distance_squared_to(at))
	return out


## 켜 둔 정비대 가운데 이 차를 맡는 가장 가까운 것. 없으면 null.
static func bay_for(fs: FactorySystem, car: Vehicle) -> StructurePiece:
	var best: StructurePiece = null
	var best_d := INF
	for m: FactorySim.Machine in fs.sim.machines.values():
		if not m.def.has("service") or not m.enabled:
			continue
		var bay := fs.machine_piece(m.id)
		if bay == null:
			continue
		var at := bay.global_position + Vector3.UP
		var d := car.closest_point(at).distance_to(at)
		if d <= reach_of(bay) and d < best_d:
			best = bay
			best_d = d
	return best


static func count_in(stores: Array[FactorySim.Machine], item: String) -> int:
	var n := 0
	for m in stores:
		n += int(m.inputs.get(item, 0))
	return n


## 보관함의 부품·연료·철판으로 손본다. 쓴 것 {아이템: 수}.
static func service(sim: FactorySim, stores: Array[FactorySim.Machine], car: Vehicle) -> Dictionary:
	var used := car.service(func(item: String) -> int: return count_in(stores, item))
	for item: String in used:
		var left := int(used[item])
		for m in stores:
			if left > 0 and m.inputs.has(item):
				left -= sim.take(m, item, mini(left, int(m.inputs[item])))
	return used


## 짐칸의 짐을 보관함으로 내린다: 제자리부터, 없으면 갈래를 정하지 않은 보관함. {moved, stores, left}
static func unload(sim: FactorySim, stores: Array[FactorySim.Machine], car: Vehicle, keep_fuel := false) -> Dictionary:
	var moved := 0
	var used := {}
	var kept := 0
	for item: String in ItemGroups.sorted(car.trunk().inputs.keys()):
		if keep_fuel and item == VehicleDB.fuel_item():
			kept = int(car.hold.inputs[item])
			continue
		var goals := StorageNet.places_for(stores, item)
		for m in stores:
			if m.keeps.is_empty() and not goals.has(m):
				goals.append(m)
		for m in goals:
			var n := StorageNet.move(sim, car.hold, m, item)
			if n > 0:
				moved += n
				used[m.id] = true
	car.refresh_look()
	return {"moved": moved, "stores": used.size(), "left": car.cargo_count() - kept}


## 다 갖춘 탈것인데 아직 손볼 곳이 있는가(연료나 차체).
static func needs_work(car: Vehicle) -> bool:
	return not car.is_complete() or car.hp < car.max_hp() or car.fuel < float(car.def["tank"]) - 1.0


static func used_text(used: Dictionary) -> String:
	var names: PackedStringArray = []
	for item: String in used:
		names.append("%s x%d" % [ItemDB.get_display_name(item), int(used[item])])
	return ", ".join(names)


## 한 줄 상태: "연료 12/30 · 차체 80% · 짐 35"
static func state_text(car: Vehicle) -> String:
	if not car.is_complete():
		return L.t("모자란 부품: %s") % VehicleDB.missing_text(car.kind, car.parts)
	var out: PackedStringArray = []
	if int(car.def["tank"]) > 0:
		out.append(L.t("연료 %d/%d") % [ceili(car.fuel), int(car.def["tank"])])
	out.append((L.t("선체 %d%%") if car is Boat else L.t("차체 %d%%")) % car.hp_percent())
	out.append(L.t("짐 %d/%d") % [car.cargo_count(), int(car.def["capacity"])])
	return " · ".join(out)


## 정비대 창의 줄과 단추(FactoryPanel.panel_info가 붙인다).
static func panel(fs: FactorySystem, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	var bay := fs.machine_piece(m.id)
	if bay == null:
		return
	var stores := StorageNet.near(fs.sim, m.pos)
	lines.append(L.t("%dm 안에 세운 차와 배를 %dm 안 보관함의 재료로 손보고, 짐을 보관함으로 내립니다") % [int(reach_of(bay)), int(StorageNet.RADIUS)])
	if stores.is_empty():
		lines.append(L.t("가까운 보관함이 없습니다"))
	else:
		var have: PackedStringArray = []
		for item: String in [VehicleDB.fuel_item(), VehicleDB.plate_item(), "wood"]:
			have.append("%s %d" % [ItemDB.get_display_name(item), count_in(stores, item)])
		lines.append(L.t("보관함 %d곳: %s") % [stores.size(), " · ".join(have)])
	lines.append(L.t("타고 돌아와 내리면: %s") % (L.t("저절로 손보고 짐 내리기(짐칸의 연료는 남김)") if m.enabled else L.t("그대로 두기")))
	var cars := cars_near(bay)
	if cars.is_empty():
		lines.append(L.t("곁에 세운 차나 배가 없습니다"))
	for car in cars:
		lines.append("%s: %s" % [car.display_name(), state_text(car)])
		if needs_work(car):
			actions.append({"label": L.t("%s 손보기 (보관함의 재료로)") % car.display_name(), "kind": "service", "car": car})
		if car.cargo_count() > 0:
			actions.append({"label": L.t("%s 짐 %d개 내리기") % [car.display_name(), car.cargo_count()], "kind": "unload_car", "car": car})
	actions.append({"label": L.t("돌아오면 저절로 손보기: 끄기") if m.enabled else L.t("돌아오면 저절로 손보기: 켜기"), "kind": "toggle"})
