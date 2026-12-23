## 농사 계산: 텃밭·재배 상자(심기·물기·빛·거름·거두기), 식물 전등, 물뿌리개, 거름통.
## FactorySim이 기계마다 부른다. 장면은 다루지 않는다(가려졌는지·추운 곳인지는 FactorySystem이 적는다).
class_name Garden
extends RefCounted

const SPRAY_SEC := 8.0  # 물뿌리개가 한 번 도는 시간
const SPRAY_BELOW := 20.0  # 물기가 이만큼(초) 남으면 뿌린다
const REACH_UP := 3.0  # 전등·물뿌리개와 텃밭의 높이 차이 한도
const LOW_POWER := 0.5


# ---------------------------------------------------------------- 텃밭

static func beds(m: FactorySim.Machine) -> int:
	return int(m.def["garden"].get("beds", 1))


## 다음에 심을 작물: 골라 둔 것 → 방금 거둔 것 → 씨앗이 있는 첫 작물. 없으면 "".
static func next_crop(m: FactorySim.Machine) -> String:
	for id: String in [m.recipe, m.crop] + CropDB.ids():
		if CropDB.has(id) and int(m.inputs.get(str(CropDB.get_crop(id)["seed"]), 0)) > 0:
			return id
	return ""


## 지금 자라는 빠르기(바깥의 낮 = 1). 식물 전등 아래는 어디서든 같다.
static func rate(m: FactorySim.Machine) -> float:
	var base := CropDB.rate("shade") if m.covered else (CropDB.rate("cold") if m.chilly else 1.0)
	return maxf(base, m.lit)


static func grow_sec(m: FactorySim.Machine) -> float:
	return float(CropDB.get_crop(m.crop).get("grow_sec", 0.0))


static func ripeness(m: FactorySim.Machine) -> float:
	return clampf(m.progress / maxf(1.0, grow_sec(m)), 0.0, 1.0) if m.job else 0.0


## 거두는 양.
static func harvest_of(id: String, sown: int, fed: bool) -> int:
	return roundi(float(CropDB.get_crop(id)["yield"]) * sown * (float(CropDB.cfg()["fertilizer"]["yield"]) if fed else 1.0))


static func is_growing(m: FactorySim.Machine) -> bool:
	return m.on and m.job


## 물기(fuel_left 칸에 초로 저장)가 있는 동안만 자라고, 다 마르면 넣어 둔 물을 하나 붓는다. 자라는 중이 아니면 물을 쓰지 않는다.
static func run(m: FactorySim.Machine, dt: float, rain: float) -> void:
	var g: Dictionary = m.def["garden"]
	var water_max := float(g["water_max"])
	if rain > 0.0 and not m.covered:
		m.fuel_left = water_max
	if not m.on:
		m.status = "off"
		return
	if not m.job and not _sow(m):
		return
	_fertilize(m)
	if m.fuel_left <= 0.0:
		for w: String in g["water"]:
			if int(m.inputs.get(w, 0)) > 0:
				FactorySim._sub(m.inputs, w, 1)
				m.fuel_left = minf(water_max, float(g["water"][w]))
				break
	if m.fuel_left <= 0.0:
		m.status = "thirsty"
		return
	var speed := rate(m)
	m.status = "growing" if speed >= 1.0 else ("dim" if m.covered else "chilly")
	var step := minf(dt, m.fuel_left)
	m.fuel_left -= step
	m.progress += step * speed
	if m.progress >= grow_sec(m):
		_reap(m)


static func _sow(m: FactorySim.Machine) -> bool:
	var id := next_crop(m)
	if id.is_empty():
		m.status = "output_full" if FactorySim._total(m.outputs) >= int(m.def["buffer"]) else "no_seed"
		return false
	var c := CropDB.get_crop(id)
	var n := mini(beds(m), int(m.inputs[c["seed"]]))
	if int(m.outputs.get(c["item"], 0)) + harvest_of(id, n, false) > int(m.def["buffer"]):
		m.status = "output_full"
		return false
	FactorySim._sub(m.inputs, str(c["seed"]), n)
	m.crop = id
	m.sown = n
	m.fed = false
	m.job = true
	m.progress = 0.0
	return true


## 거름은 심은 자리마다 하나씩, 자라는 동안 아무 때나 한 번.
static func _fertilize(m: FactorySim.Machine) -> void:
	var item := CropDB.fertilizer()
	if not m.fed and int(m.inputs.get(item, 0)) >= m.sown:
		FactorySim._sub(m.inputs, item, m.sown)
		m.fed = true


static func _reap(m: FactorySim.Machine) -> void:
	var c := CropDB.get_crop(m.crop)
	var item := str(c["item"])
	m.outputs[item] = int(m.outputs.get(item, 0)) + harvest_of(m.crop, m.sown, m.fed)
	if str(c["seed"]) != item:
		m.inputs[c["seed"]] = int(m.inputs.get(c["seed"], 0)) + m.sown
	m.job = false
	m.fed = false
	m.progress = 0.0


static func accepts(m: FactorySim.Machine, item: String) -> bool:
	return not CropDB.of_seed(item).is_empty() or item == CropDB.fertilizer() or (m.def["garden"]["water"] as Dictionary).has(item)


## 손으로 넣을 때 나는 소리("" = 없음).
static func insert_sound(m: FactorySim.Machine, item: String) -> String:
	if m.def.has("garden"):
		return "pour_water" if (m.def["garden"]["water"] as Dictionary).has(item) else "dig_soil"
	if m.def.has("sprinkler"):
		return "pour_water"
	if m.def.has("compost"):
		return "dig_soil"
	if str(m.def.get("station", "")) == "kitchen" and not (m.def.get("fuel", {}) as Dictionary).has(item):
		return "stir_pot" if _all_in(m) else "chop"
	return ""


## 요리 한 번 할 재료가 다 들어갔는가.
static func _all_in(m: FactorySim.Machine) -> bool:
	var need: Dictionary = CraftingDB.get_recipe(m.recipe).get("inputs", {})
	return need.keys().all(func(item: String) -> bool: return int(m.inputs.get(item, 0)) >= int(need[item]))


static func save_to(m: FactorySim.Machine, d: Dictionary) -> void:
	if m.def.has("garden"):
		d.merge({"crop": m.crop, "sown": m.sown, "fed": m.fed}, true)


## v0.84까지는 감자 하나뿐이라 작물이 적혀 있지 않다.
static func load_from(m: FactorySim.Machine, d: Dictionary) -> void:
	if not m.def.has("garden"):
		return
	m.crop = str(d.get("crop", "potato"))
	if not CropDB.has(m.crop):
		m.crop = "potato"
	m.recipe = str(d.get("recipe", "")) if CropDB.has(str(d.get("recipe", ""))) else ""
	m.sown = clampi(int(d.get("sown", 1)), 1, beds(m))
	m.fed = bool(d.get("fed", false))
	m.job = bool(d.get("job", false))


# ---------------------------------------------------------------- 식물 전등과 물뿌리개

## 전등·물뿌리개마다 닿는 텃밭을 찾아 둔다(기계가 놓이거나 없어졌을 때만).
static func link(sim: FactorySim) -> void:
	sim.farm_tools.clear()
	var gardens: Array[FactorySim.Machine] = []
	for m: FactorySim.Machine in sim.machines.values():
		if m.def.has("garden"):
			gardens.append(m)
			m.lit = 0.0
	for m: FactorySim.Machine in sim.machines.values():
		var spec: Dictionary = m.def.get("grow_light", m.def.get("sprinkler", {}))
		if spec.is_empty():
			continue
		m.serves.clear()
		for g in gardens:
			if Vector2(g.pos.x - m.pos.x, g.pos.z - m.pos.z).length() <= float(spec["range"]) and absf(g.pos.y - m.pos.y) <= REACH_UP:
				m.serves.append(g)
		sim.farm_tools.append(m)


## 전력을 나누기 전: 지금 일이 있는 전등·물뿌리개만 전기를 쓴다.
static func before_power(sim: FactorySim) -> void:
	for m in sim.farm_tools:
		if m.def.has("grow_light"):
			m.wanted = m.serves.any(is_growing)
		else:
			m.wanted = m.progress > 0.0 or (not _water_in(m).is_empty() and m.serves.any(_is_dry))


## 전력을 나눈 뒤: 전등 빛과 물을 텃밭에 준다.
static func after_power(sim: FactorySim, dt: float) -> void:
	for m in sim.farm_tools:
		for g in m.serves:
			g.lit = 0.0
	for m in sim.farm_tools:
		if m.def.has("sprinkler"):
			_spray(m, dt)
			continue
		m.status = "off" if not m.on else ("no_garden" if m.serves.is_empty() else ("idle" if not m.wanted else FactorySim.power_status(m)))
		if m.on and m.wanted:
			for g in m.serves:
				g.lit = maxf(g.lit, float(m.def["grow_light"]["rate"]) * m.power)


static func _is_dry(g: FactorySim.Machine) -> bool:
	return is_growing(g) and g.fuel_left < SPRAY_BELOW


static func _water_in(m: FactorySim.Machine) -> String:
	for item: String in m.def["accept_items"]:
		if int(m.inputs.get(item, 0)) > 0:
			return item
	return ""


static func _spray(m: FactorySim.Machine, dt: float) -> void:
	if not m.on:
		m.status = "off"
	elif m.serves.is_empty():
		m.status = "no_garden"
	elif not m.wanted:
		m.status = "no_water" if _water_in(m).is_empty() else "idle"
	elif m.power < LOW_POWER:
		m.status = "no_power" if m.power <= 0.0 else "low_power"
	else:
		m.status = "spraying"
		if m.progress <= 0.0:
			for g in m.serves:
				var item := _water_in(m)
				if item.is_empty():
					break
				if _is_dry(g):
					FactorySim._sub(m.inputs, item, 1)
					g.fuel_left = minf(float(g.def["garden"]["water_max"]), g.fuel_left + float(g.def["garden"]["water"][item]) * float(CropDB.cfg()["thrift"]))
			m.progress = SPRAY_SEC
		m.progress = maxf(0.0, m.progress - dt)


# ---------------------------------------------------------------- 거름통

## 넣은 것을 삭혀 거름으로 만든다. 모인 양(fuel_left 칸)이 need에 닿을 때마다 하나.
static func run_compost(m: FactorySim.Machine, dt: float) -> void:
	var c: Dictionary = m.def["compost"]
	var out := str(c["item"])
	if not m.on:
		m.status = "off"
		return
	if not m.job:
		if int(m.outputs.get(out, 0)) >= int(m.def["buffer"]):
			m.status = "output_full"
			return
		if _compost_points(m) < float(c["need"]):
			m.status = "no_input"
			return
		for item: String in c["points"]:
			while m.fuel_left < float(c["need"]) and int(m.inputs.get(item, 0)) > 0:
				FactorySim._sub(m.inputs, item, 1)
				m.fuel_left += float(c["points"][item])
		m.fuel_left -= float(c["need"])
		m.job = true
		m.progress = 0.0
	m.status = "rotting"
	m.progress += dt
	if m.progress >= float(c["sec"]):
		m.outputs[out] = int(m.outputs.get(out, 0)) + 1
		m.job = false
		m.progress = 0.0


static func _compost_points(m: FactorySim.Machine) -> float:
	var sum := m.fuel_left
	for item: String in m.def["compost"]["points"]:
		sum += int(m.inputs.get(item, 0)) * float(m.def["compost"]["points"][item])
	return sum


# ---------------------------------------------------------------- 기계 창

static func panel(sim: FactorySim, m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	if m.def.has("garden"):
		_garden_panel(m, lines, actions)
	elif m.def.has("grow_light"):
		lines.append(L.t("둘레 %sm 안의 텃밭 %d곳을 비춤 · 지붕 아래나 추운 곳에서도 %s배로 자람") % [_num(m.def["grow_light"]["range"]), m.serves.size(), _num(m.def["grow_light"]["rate"])])
		lines.append(L.t("자라는 작물이 있을 때만 전기를 씀"))
	elif m.def.has("sprinkler"):
		lines.append(L.t("둘레 %sm 안의 텃밭 %d곳이 마르면 저절로 물을 뿌림") % [_num(m.def["sprinkler"]["range"]), m.serves.size()])
		lines.append(L.t("빗물이나 강물을 넣어 두세요(컨베이어로도 됨). 손으로 줄 때보다 물이 %s배 오래감") % _num(CropDB.cfg()["thrift"]))
	elif m.def.has("compost"):
		var c: Dictionary = m.def["compost"]
		var names: PackedStringArray = []
		for item: String in c["points"]:
			names.append(ItemDB.get_display_name(item))
		lines.append(L.t("%s → %s 뒤 %s 1개") % [", ".join(names), FactorySystem._clock(float(c["sec"])), ItemDB.get_display_name(str(c["item"]))])
		lines.append(L.t("다음 거름까지 모인 양: %d/%d") % [mini(int(_compost_points(m)), int(c["need"])), int(c["need"])])


static func _garden_panel(m: FactorySim.Machine, lines: PackedStringArray, actions: Array) -> void:
	var id := m.crop if m.job else next_crop(m)
	if id.is_empty():
		var seeds: PackedStringArray = []
		for k: String in CropDB.ids():
			seeds.append(ItemDB.get_display_name(str(CropDB.get_crop(k)["seed"])))
		lines.append(L.t("심을 수 있는 것: %s") % ", ".join(seeds))
	else:
		var c := CropDB.get_crop(id)
		var n := m.sown if m.job else mini(beds(m), int(m.inputs[c["seed"]]))
		lines.append(L.t("%s %d개를 심으면 %s 뒤 %s %d개") % [ItemDB.get_display_name(str(c["seed"])), n, FactorySystem._clock(float(c["grow_sec"])), CropDB.crop_name(id), harvest_of(id, n, m.fed)])
		if m.job:
			lines.append(L.t("거름: %s") % (L.t("줌(거두는 양 %s배)") % _num(CropDB.cfg()["fertilizer"]["yield"]) if m.fed else L.t("안 줌(%d개 넣으면 거두는 양 %s배)") % [m.sown, _num(CropDB.cfg()["fertilizer"]["yield"])]))
	var waters: PackedStringArray = []
	var each := 0.0
	for w: String in m.def["garden"]["water"]:
		waters.append(ItemDB.get_display_name(w))
		each = float(m.def["garden"]["water"][w])
	lines.append(L.t("물기 %s 남음 · 물이 있어야 자람 (%s 중 1개 = %s, 비를 맞으면 가득)") % [FactorySystem._clock(m.fuel_left), ", ".join(waters), FactorySystem._clock(each)])
	if m.lit > 0.0:
		lines.append(L.t("식물 전등 빛으로 자람: 빠르기 %s배") % _num(rate(m)))
	elif m.covered:
		lines.append(L.t("지붕 아래라 비를 맞지 않고 빛이 모자랍니다: 빠르기 %s배. 식물 전등을 가까이 두세요") % _num(rate(m)))
	elif m.chilly:
		lines.append(L.t("추운 산이라 더디게 자랍니다: 빠르기 %s배. 식물 전등을 가까이 두세요") % _num(rate(m)))
	var kinds := 0
	for k: String in CropDB.ids():
		kinds += int(int(m.inputs.get(str(CropDB.get_crop(k)["seed"]), 0)) > 0)
	if kinds > 1:
		for k: String in CropDB.ids():
			if k != next_crop(m) and int(m.inputs.get(str(CropDB.get_crop(k)["seed"]), 0)) > 0:
				actions.append({"label": L.t("다음에 심기 → %s") % CropDB.crop_name(k), "kind": "recipe", "recipe": k, "item": str(CropDB.get_crop(k)["item"])})


static func _num(v: Variant) -> String:
	return String.num(float(v), 2)
