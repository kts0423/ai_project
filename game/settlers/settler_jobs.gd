## 기지에 사는 생존자가 할 일을 정하는 규칙(plan)과 걸음 하나를 마쳤을 때 일어나는 일(finish).
## 걸음 {at: 갈 곳, reach: 이만큼 가까우면 도착, act: 동작, tool: 손에 들 것, sec: 걸리는 시간, do: 마치면 할 일, claim: 둘이 함께 잡지 않을 이름}.
## 물건은 언제나 보관함·기계·손(carry) 가운데 한 곳에만 있다: 가져온 것은 손에 들렸다가 내려놓을 때 들어간다.
class_name SettlerJobs
extends RefCounted

const REFUEL_SEC := 60.0  # 꺼진 불을 다시 피울 때 넣는 땔감(타는 시간)
const WALK_SPARE := 30.0  # 재료를 가지러 다녀오는 동안 타 버릴 몫


## 다음에 할 걸음들. 없으면 빈 목록(까닭은 s.note).
static func plan(sys: SettlerSystem, s: Settler) -> Array:
	s.note = ""
	var stores := sys.stores_of(s)
	if not s.carry.is_empty():
		return _deliver(sys, s, stores)
	if s.is_hungry():
		var meal := _meal(sys, s, stores)
		if not meal.is_empty():
			return meal
		s.note = "보관함에 먹을 것이 없음"
		if s.is_starving():
			return []
	if is_bedtime(s.job):
		return [sys.bed_step(s)]
	if s.weary:
		s.note = "다쳐서 쉬는 중"
		return []
	if stores.is_empty():
		s.note = "침대 가까이에 보관함이 없음"
		return []
	var out: Array = []
	match s.job:
		"farm":
			out = _farm(sys, s, stores)
		"cook":
			out = _cook(sys, s, stores)
		"haul":
			out = _haul(sys, s, stores)
		"repair":
			out = _repair(sys, s, stores)
		"gather":
			out = _gather(sys, s, stores)
		"guard":
			out = _guard(sys, s, stores)
		"chores":
			out = SettlerChores.plan(sys, s, stores)
		"escort":
			out = SettlerCrew.restock(sys, s, stores)
	return out


static func is_bedtime(job: String) -> bool:
	var c: Dictionary = SettlerDB.cfg()["sleep"]
	var pre := "guard_" if job == "guard" else ""
	var from := float(c[pre + "from"])
	var to := float(c[pre + "to"])
	return WorldTime.hour >= from and WorldTime.hour < to if from < to else WorldTime.hour >= from or WorldTime.hour < to


# ---------------------------------------------------------------- 보관함

static func stock(stores: Array[FactorySim.Machine], item: String) -> int:
	var n := 0
	for m in stores:
		n += int(m.inputs.get(item, 0))
	return n


## 보관함에서 want {아이템: 개수}를 꺼내 오는 걸음들(보관함 하나에 한 걸음). 모자라면 있는 만큼.
static func _fetch(sys: SettlerSystem, stores: Array[FactorySim.Machine], want: Dictionary) -> Array:
	var by_store := {}
	for item: String in want:
		var left := int(want[item])
		for m in stores:
			var n := mini(left, int(m.inputs.get(item, 0)))
			if n > 0:
				if not by_store.has(m.id):
					by_store[m.id] = {}
				by_store[m.id][item] = n
				left -= n
	var out: Array = []
	for id: int in by_store:
		var st := sys.machine_step(id)
		st.merge({"act": "busy", "sec": 1.5, "do": "take", "items": by_store[id]})
		out.append(st)
	return out


static func _deliver(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var goal := _store_for(sys, stores, s.carry)
	if goal == null:
		s.note = "보관함이 가득 참" if not stores.is_empty() else "침대 가까이에 보관함이 없음"
		return []
	var st := sys.machine_step(goal.id)
	st.merge({"act": "busy", "sec": 1.5, "do": "store"})
	return [st]


## 든 것을 넣을 보관함: 맡은 갈래 → 이미 든 곳 → 갈래를 안 정한 곳 → 아무 데나.
static func _store_for(sys: SettlerSystem, stores: Array[FactorySim.Machine], items: Dictionary) -> FactorySim.Machine:
	for item: String in items:
		for m in _places(stores, item):
			if sys.sim().room_for(m, item) > 0:
				return m
	return null


static func _places(stores: Array[FactorySim.Machine], item: String) -> Array[FactorySim.Machine]:
	var out := StorageNet.places_for(stores, item)
	for free: bool in [true, false]:
		for m in stores:
			if m.keeps.is_empty() == free and not out.has(m):
				out.append(m)
	return out


# ---------------------------------------------------------------- 끼니

## 한 끼로 먹을 것 {아이템: 개수}. 먹는 순서대로 points를 채울 때까지. 모자라면 있는 만큼.
static func meal_items(stores: Array[FactorySim.Machine]) -> Dictionary:
	var c: Dictionary = SettlerDB.cfg()["meal"]
	var need := float(c["points"])
	var out := {}
	for item: String in c["eats"]:
		var each := SettlerDB.food_points(item)
		var have := stock(stores, item) - int(c["keep"].get(item, 0))
		var n := mini(have, ceili(need / each))
		if n > 0:
			out[item] = n
			need -= n * each
		if need <= 0.0:
			break
	return out


## 보관함에 있는 끼니 수(어림).
static func meals_in(stores: Array[FactorySim.Machine]) -> float:
	var c: Dictionary = SettlerDB.cfg()["meal"]
	var sum := 0.0
	for item: String in c["eats"]:
		sum += maxi(0, stock(stores, item) - int(c["keep"].get(item, 0))) * SettlerDB.food_points(item)
	return sum / float(c["points"])


static func _meal(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var food := meal_items(stores)
	if food.is_empty():
		return []
	var out := _fetch(sys, stores, food)
	var spot := sys.rest_step(s)
	spot.merge({"act": "idle", "sec": SettlerDB.num("meal", "sec"), "fixed": true, "do": "eat"}, true)
	out.append(spot)
	return out


# ---------------------------------------------------------------- 농사

static func _farm(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var c: Dictionary = SettlerDB.cfg()["farm"]
	var gardens := 0
	var lack := ""
	for m in sys.machines_near(s):
		var kind := ""
		for k: String in ["garden", "rain", "compost", "sprinkler"]:
			if m.def.has(k):
				kind = k
		if kind.is_empty() or sys.is_claimed(s, "m%d" % m.id):
			continue
		var st := sys.machine_step(m.id)
		st.merge({"act": "low", "sec": float(c["sec"]), "claim": "m%d" % m.id})
		if not m.outputs.is_empty():
			st.merge({"do": "take", "items": m.outputs.duplicate(), "made": true})
			return [st]
		var want := {}
		gardens += int(kind == "garden")
		if not m.enabled:
			continue
		match kind:
			"garden":
				var short := _garden_needs(m, c, stores, want)
				if not short.is_empty():
					lack = short
				if short == "심을 씨앗이 없음":
					continue
			"sprinkler":
				if not sys.has_link_in(m.id) and FactorySim._total(m.inputs) < 2 and not m.serves.is_empty():
					_want_water(c, stores, want, int(c["tank_n"]))
			"compost":
				if not m.job and m.inputs.is_empty() and stock(stores, CropDB.fertilizer()) < int(c["compost_over"]):
					for id: String in CropDB.ids():
						var item := str(CropDB.get_crop(id)["item"])
						if stock(stores, item) >= int(c["compost_over"]):
							want[item] = int(c["compost_n"])
							break
		if want.is_empty():
			continue
		if want.keys().all(func(item: String) -> bool: return item in c["waters"]):  # 물만 주러 가면 물뿌리개로
			st.merge({"act": "water", "tool": "watering_can"}, true)
		var out := _fetch(sys, stores, want)
		st.merge({"do": "put", "to": m.id})
		out.append(st)
		return out
	s.note = lack if lack != "" else ("가까운 텃밭이 없음" if gardens == 0 else "작물이 자라기를 기다림")
	return []


## 텃밭 하나에 가져다줄 것을 want에 적는다. 모자란 것이 있으면 까닭.
static func _garden_needs(m: FactorySim.Machine, c: Dictionary, stores: Array[FactorySim.Machine], want: Dictionary) -> String:
	var lack := ""
	var keeps_seed := m.job and str(CropDB.get_crop(m.crop)["seed"]) != str(CropDB.get_crop(m.crop)["item"])
	if Garden.next_crop(m).is_empty() and not keeps_seed:
		var id := crop_to_sow(stores)
		if not id.is_empty():
			var crop := CropDB.get_crop(id)
			want[crop["seed"]] = Garden.beds(m) * (int(c["seed_to"]) if crop["seed"] == crop["item"] else 1)
		elif not m.job:
			return "심을 씨앗이 없음"
	var food := CropDB.fertilizer()
	if not m.fed and int(m.inputs.get(food, 0)) < Garden.beds(m) and stock(stores, food) >= Garden.beds(m):
		want[food] = Garden.beds(m) - int(m.inputs.get(food, 0))
	var water_in := 0
	for w: String in m.def["garden"]["water"]:
		water_in += int(m.inputs.get(w, 0))
	if water_in == 0 and m.fuel_left < float(c["water_below"]):
		if not _want_water(c, stores, want, int(c["water_n"])) and m.fuel_left <= 0.0:
			lack = "텃밭에 줄 물이 없음"
	return lack


static func _want_water(c: Dictionary, stores: Array[FactorySim.Machine], want: Dictionary, n: int) -> bool:
	for w: String in c["waters"]:
		if stock(stores, w) > 0:
			want[w] = n
			return true
	return false


## 새로 심을 작물: 씨앗이 있는 것 가운데 거둔 것이 가장 적은 것. 없으면 "".
static func crop_to_sow(stores: Array[FactorySim.Machine]) -> String:
	var best := ""
	var least := INF
	for id: String in CropDB.ids():
		var c := CropDB.get_crop(id)
		if stock(stores, str(c["seed"])) > 0 and stock(stores, str(c["item"])) < least:
			least = stock(stores, str(c["item"]))
			best = id
	return best


# ---------------------------------------------------------------- 요리

static func _cook(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var c: Dictionary = SettlerDB.cfg()["cook"]
	var sim := sys.sim()
	var found := 0
	var lack := "익힐 재료가 없음"
	for m in sys.machines_near(s):
		if not str(m.def.get("station", "")) in c["stations"] or not m.enabled or sys.is_claimed(s, "m%d" % m.id) or sys.has_link_in(m.id):
			continue
		found += 1
		var st := sys.machine_step(m.id)
		st.merge({"act": "busy", "sec": float(c["sec"]), "claim": "m%d" % m.id})
		if not m.outputs.is_empty():
			st.merge({"do": "take", "items": m.outputs.duplicate(), "made": true})
			return [st]
		if m.job or _has_food_in(sim, m):
			if sim.is_burner(m) and _burn_time(m) <= 0.0:  # 익다 말고 불이 꺼졌다
				var more := _fuel_for(m, stores, REFUEL_SEC)
				if more.is_empty():
					lack = "땔감이 없음"
					continue
				var bring := _fetch(sys, stores, more)
				st.merge({"do": "put", "to": m.id})
				bring.append(st)
				return bring
			lack = "불 위의 음식을 기다림"
			continue
		var burner := sim.is_burner(m)
		if not burner:
			var net := sim.network_of(m)
			if net == null or net.supply <= 0.0:
				lack = "조리기에 전기가 없음"
				continue
		for r: Dictionary in c["recipes"]:
			var recipe := CraftingDB.get_recipe(str(r["id"]))
			if not sys.knows("recipes", str(r["id"])) or not MachineDB.recipes_for(m.type).has(str(r["id"])) or stock(stores, str(recipe["outputs"].keys()[0])) >= int(r["enough"]):
				continue
			var each := float(CraftingDB.recipe_time(str(r["id"]))) / float(m.def.get("craft_speed", 1.0))
			var n := mini(int(c["batch"]), maxi(1, int(float(c["sec_max"]) / each)))
			for item: String in recipe["inputs"]:
				n = mini(n, (stock(stores, item) - int(r.get("spare", {}).get(item, r["keep"]))) / int(recipe["inputs"][item]))
			if n <= 0:
				continue
			var need := n * each
			var want := {}
			for item: String in recipe["inputs"]:
				want[item] = n * int(recipe["inputs"][item])
			if burner:
				var fuel := _fuel_for(m, stores, need + WALK_SPARE)
				if fuel.is_empty() and _burn_time(m) < need:
					lack = "땔감이 없음"
					continue
				for f: String in fuel:
					want[f] = int(want.get(f, 0)) + int(fuel[f])
			var out := _fetch(sys, stores, want)
			st.merge({"do": "put", "to": m.id, "recipe": str(r["id"])})
			out.append(st)
			var watch := sys.machine_step(m.id)
			watch.merge({"act": "busy", "sec": need + 1.0, "fixed": true, "claim": "m%d" % m.id, "do": "take", "made": true})
			out.append(watch)
			return out
	s.note = lack if found > 0 else "가까운 불이나 조리기가 없음"
	return []


static func _has_food_in(sim: FactorySim, m: FactorySim.Machine) -> bool:
	for item: String in m.inputs:
		if not (sim.is_burner(m) and (m.def["fuel"] as Dictionary).has(item)):
			return true
	return false


static func _burn_time(m: FactorySim.Machine) -> float:
	var t := m.fuel_left
	for f: String in m.def["fuel"]:
		t += int(m.inputs.get(f, 0)) * float(m.def["fuel"][f])
	return t


## need초를 태우는 데 더 넣을 땔감 {아이템: 개수}. 이미 넉넉하거나 구할 수 없으면 {}.
static func _fuel_for(m: FactorySim.Machine, stores: Array[FactorySim.Machine], need: float) -> Dictionary:
	var short := need - _burn_time(m)
	if short <= 0.0:
		return {}
	for f: String in m.def["fuel"]:
		var n := ceili(short / float(m.def["fuel"][f]))
		if stock(stores, f) >= n:
			return {f: n}
	return {}


# ---------------------------------------------------------------- 운반

static func _haul(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var out := feed(sys, s, stores)
	if out.is_empty():
		var lack := s.note
		out = carry_out(sys, s)
		if out.is_empty() and lack != "":
			s.note = lack
	return out


## 발전기 땔감과 포탑 탄약 채우기.
static func feed(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var c: Dictionary = SettlerDB.cfg()["haul"]
	var sim := sys.sim()
	var lack := ""
	for m in sys.machines_near(s):  # 멈추면 안 되는 것부터
		if not c["feed"].has(m.type) or not m.enabled or sys.is_claimed(s, "m%d" % m.id) or sys.has_link_in(m.id):
			continue
		var f: Dictionary = c["feed"][m.type]
		var item := str(f["item"])
		var have := int(m.inputs.get(item, 0))
		if have >= int(f["below"]):
			continue
		if stock(stores, item) == 0:
			lack = "넣어 줄 땔감이나 탄약이 없음"
			continue
		var out := _fetch(sys, stores, {item: mini(int(f["n"]), sim.room_for(m, item))})
		var st := sys.machine_step(m.id)
		st.merge({"act": "busy", "sec": float(c["sec"]), "do": "put", "to": m.id, "claim": "m%d" % m.id})
		out.append(st)
		return out
	s.note = lack
	return []


## 기계가 만든 것 옮기기: 가장 많이 쌓인 기계부터.
static func carry_out(sys: SettlerSystem, s: Settler) -> Array:
	var c: Dictionary = SettlerDB.cfg()["haul"]
	var best: FactorySim.Machine = null
	var most := int(c["at_least"]) - 1
	for m in sys.machines_near(s):
		if StorageNet.is_store(m) or m.def.has("caretaker") or m.def.has("sorter") or m.def.has("garden") or m.def.has("compost") or str(m.def.get("station", "")) in SettlerDB.cfg()["cook"]["stations"]:
			continue
		if sys.is_claimed(s, "m%d" % m.id) or sys.has_link_out(m.id):
			continue
		var n := FactorySim._total(m.outputs)
		if n > most:
			most = n
			best = m
	if best == null:
		s.note = "옮길 것이 없음"
		return []
	var take := sys.machine_step(best.id)
	take.merge({"act": "busy", "sec": float(c["sec"]), "do": "take", "items": best.outputs.duplicate(), "made": true, "claim": "m%d" % best.id})
	return [take]


# ---------------------------------------------------------------- 수리

static func _repair(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var c: Dictionary = SettlerDB.cfg()["repair"]
	var hurt := sys.damaged_near(s)
	s.note = "고칠 곳이 없음" if hurt.is_empty() else "공격이 멎기를 기다림"
	for p in hurt:
		if sys.is_claimed(s, "p%d" % p.piece_id) or sys.since_hit(p.piece_id) < float(c["quiet"]):
			continue
		var bill := repair_bill(s, p)
		var short := PackedStringArray()
		for item: String in bill:
			if stock(stores, item) < int(bill[item]):
				short.append(ItemDB.get_display_name(item))
		if not short.is_empty():
			s.note = L.t("재료 부족: %s") % ", ".join(short)
			continue
		s.note = ""
		var out := _fetch(sys, stores, bill)
		var missing := 1.0 - p.hp / p.max_hp()
		out.append({"at": p.global_position, "reach": 2.4, "high": true, "act": "hammer", "tool": "hammer", "sec": float(c["sec"]) + float(c["sec_full"]) * missing, "do": "repair", "piece": p.piece_id, "claim": "p%d" % p.piece_id})
		return out
	return []


## 이 부품을 다 고치는 데 지금 낼 재료(망치로 고칠 때와 같은 값, 1보다 작은 몫은 다음으로 미룬다).
static func repair_bill(s: Settler, p: StructurePiece) -> Dictionary:
	var out := {}
	var cost := StructureDB.cost(p.type, p.tier)
	for item: String in cost:
		var n := floori(float(s.debt.get(item, 0.0)) + float(cost[item]) * StructureDB.repair_cost_ratio * (1.0 - p.hp / p.max_hp()) + 0.0001)
		if n > 0:
			out[item] = n
	return out


static func _finish_repair(sys: SettlerSystem, s: Settler, p: StructurePiece) -> void:
	if p == null or p.hp >= p.max_hp():
		return
	var bill := repair_bill(s, p)
	for item: String in bill:
		if int(s.carry.get(item, 0)) < int(bill[item]):
			return  # 그사이 더 부서졌거나 재료를 못 찾음: 다시 정한다
	var cost := StructureDB.cost(p.type, p.tier)
	for item: String in cost:
		s.debt[item] = clampf(float(s.debt.get(item, 0.0)) + float(cost[item]) * StructureDB.repair_cost_ratio * (1.0 - p.hp / p.max_hp()) - int(bill.get(item, 0)), 0.0, 1.0)
	for item: String in bill:
		s.drop_carry(item, int(bill[item]))
	p.repair_by(p.max_hp())
	s.count_done("repair", 1)
	if s.body != null:
		Net.world.sound("build_place", p.global_position)


# ---------------------------------------------------------------- 채집

static func _gather(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var kinds: Dictionary = SettlerDB.cfg()["gather"]["kinds"]
	var best := ""
	var least := 1.0
	var spots := 0
	for k: String in kinds:
		if sys.spots_near(s, k).is_empty():
			continue
		spots += 1
		var share := float(stock(stores, str(kinds[k]["item"]))) / float(kinds[k]["enough"])
		if share < least:
			least = share
			best = k
	if best == "":
		s.note = "가까운 나무나 바위가 없음" if spots == 0 else "넉넉히 모아 둠"
		return []
	var g: Dictionary = kinds[best]
	var at := sys.pick_spot(s, best)
	return [{"at": at, "reach": 1.9, "act": str(g["act"]), "tool": str(g["tool"]), "sec": float(g["sec"]), "do": "gather", "kind": best}]


# ---------------------------------------------------------------- 보초

static func _guard(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	var c: Dictionary = SettlerDB.cfg()["guard"]
	if s.rounds < int(c["reload_below"]):
		if stock(stores, str(c["ammo"])) > 0:
			var out := _fetch(sys, stores, {str(c["ammo"]): int(c["load"]) - s.rounds})
			out[-1]["do"] = "load"
			return out
		if s.rounds == 0:
			s.note = "권총탄이 없어 맨손으로 지킴"
	var st := {"at": sys.guard_spot(s), "reach": 1.2, "act": "idle", "sec": float(c["stay"]), "fixed": true, "do": ""}
	return [st]


# ---------------------------------------------------------------- 걸음을 마침

## 걸음 하나의 결과. false면 나머지 걸음도 버리고 다시 정한다.
static func finish(sys: SettlerSystem, s: Settler, st: Dictionary) -> bool:
	var sim := sys.sim()
	match str(st.get("do", "")):
		"take":
			var m := sim.get_machine(int(st["machine"]))
			if m == null:
				return false
			var made: bool = st.get("made", false)
			var items: Dictionary = st["items"] if st.has("items") else m.outputs.duplicate()
			var room := int(SettlerDB.cfg()["carry_max"]) - FactorySim._total(s.carry)
			var got_any := false
			for item: String in items:
				var n := mini(int(items[item]), room)
				if made:
					n = mini(n, int(m.outputs.get(item, 0)))  # 재료로 넣어 둔 것은 꺼내지 않는다
				n = sim.take(m, item, n)
				s.add_carry(item, n, sim.last_taken_wear)
				room -= n
				got_any = got_any or n > 0
				if made:
					s.count_done(item, n)
			return got_any
		"load":
			var box := sim.get_machine(int(st["machine"]))
			if box == null:
				return false
			for item: String in st["items"]:
				s.rounds += sim.take(box, item, int(st["items"][item]))
			if s.body != null:
				Net.world.sound("reload", s.pos + Vector3.UP)
		"store":
			var moved := 0
			for item: String in s.carry.keys():
				for m in _places(sys.stores_of(s), item):
					var n := sim.insert(m, item, int(s.carry.get(item, 0)), s.worn.get(item, []))
					if n > 0:
						s.drop_carry(item, n)
						moved += n
			return moved > 0
		"put":
			var m := sim.get_machine(int(st["to"]))
			if m == null:
				return false
			if st.has("recipe") and m.recipe != str(st["recipe"]) and not (m.job or _has_food_in(sim, m)):
				sim.set_recipe(m, str(st["recipe"]))
			var put := 0
			for item: String in s.carry.keys():
				var n := sim.insert(m, item, int(s.carry[item]), s.worn.get(item, []))
				s.drop_carry(item, n)
				put += n
			if st.get("tidy", false):
				s.count_done("tidy", put)
			return put > 0
		"eat":
			var points := 0.0
			for item: String in s.carry.keys():
				if SettlerDB.food_points(item) > 0.0:
					points += SettlerDB.food_points(item) * int(s.carry[item])
					s.carry.erase(item)
			var c: Dictionary = SettlerDB.cfg()["meal"]
			s.fed = maxf(0.0, s.fed) + float(c["every"]) * minf(1.0, points / float(c["points"]))
			return points > 0.0
		"repair":
			_finish_repair(sys, s, sys.piece(int(st["piece"])))
		"gather":
			var g: Dictionary = SettlerDB.cfg()["gather"]["kinds"][st["kind"]]
			s.add_carry(str(g["item"]), int(g["n"]))
			s.count_done(str(g["item"]), int(g["n"]))
		"pick":
			return SettlerChores.finish_pick(sys, s, st)
		"sweep":
			sys.mark_swept(s.home)
			s.count_done("sweep", 1)
		"pack":
			SettlerCrew.finish_restock(s)
	return true
