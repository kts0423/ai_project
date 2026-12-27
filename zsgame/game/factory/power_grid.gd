## 전력망: 전선으로 이어진 묶음을 만들고, 한 번 계산할 때마다 전기를 나눠 준다.
class_name PowerGrid
extends RefCounted

## 전력 연결: 두 기계 사이 거리가 둘 중 긴 연결 거리 이하이면 이어진다(전선주 12m, 기계끼리 3.5m).
static func rebuild_networks(sim: FactorySim) -> void:
	sim.networks.clear()
	sim.ruled.clear()
	sim.power_edges.clear()
	var ids: Array[int] = []
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		m.network = -1
		for t: int in m.targets.keys():
			if not sim.machines.has(t):
				m.targets.erase(t)
		if sim.is_power_node(m):
			ids.append(id)
	ids.sort()
	var parent := {}
	var n := ids.size()
	var pos := PackedVector3Array()
	var rng := PackedFloat32Array()
	pos.resize(n)
	rng.resize(n)
	var max_r := 0.0
	for i in n:
		var m: FactorySim.Machine = sim.machines[ids[i]]
		parent[ids[i]] = ids[i]
		pos[i] = m.pos
		rng[i] = MachineDB.link_range(m.type)
		max_r = maxf(max_r, rng[i])
	# 가장 긴 연결 거리 크기의 칸으로 나눠 이웃 칸만 비교한다
	var cell := maxf(max_r, 1.0)
	var grid := {}
	for i in n:
		var k := Vector2i(floori(pos[i].x / cell), floori(pos[i].z / cell))
		if not grid.has(k):
			grid[k] = PackedInt32Array()
		grid[k].append(i)
	for i in n:
		var k := Vector2i(floori(pos[i].x / cell), floori(pos[i].z / cell))
		for dx in range(-1, 2):
			for dz in range(-1, 2):
				var bucket: Variant = grid.get(k + Vector2i(dx, dz))
				if bucket == null:
					continue
				for j: int in bucket:
					if j <= i:
						continue
					var r := maxf(rng[i], rng[j])
					if pos[i].distance_squared_to(pos[j]) <= r * r:
						sim.power_edges.append([ids[i], ids[j]])
						var pa := _find(parent, ids[i])
						var pb := _find(parent, ids[j])
						if pa != pb:
							parent[maxi(pa, pb)] = mini(pa, pb)
	var by_root := {}
	for id in ids:
		var root := _find(parent, id)
		if not by_root.has(root):
			var net_new := FactorySim.Network.new()
			net_new.id = sim.networks.size()
			sim.networks.append(net_new)
			by_root[root] = net_new
		var net: FactorySim.Network = by_root[root]
		net.members.append(id)
		var member: FactorySim.Machine = sim.machines[id]
		member.network = net.id
		if member.def.has("battery"):
			net.batteries.append(id)
		elif member.def.has("control"):
			net.controls.append(member)
			if not sim.ruled.has(net):
				sim.ruled.append(net)
		elif member.def.has("splitter"):
			net.splitters.append(member)
			if not sim.ruled.has(net):
				sim.ruled.append(net)
	Garden.link(sim)
	sim.topology_dirty = false


static func _find(parent: Dictionary, x: int) -> int:
	while parent[x] != x:
		parent[x] = parent[parent[x]]
		x = parent[x]
	return x


static func _has_fuel(m: FactorySim.Machine) -> bool:
	for f: String in m.def.get("fuel", {}):
		if int(m.inputs.get(f, 0)) > 0:
			return true
	return false


static func _wants_power(sim: FactorySim, m: FactorySim.Machine) -> bool:
	if not m.on or float(m.def.get("power_in", 0.0)) <= 0.0:
		return false
	if m.def.has("light") or m.def.has("fence") or m.def.has("alarm") or m.def.has("grow_light") or m.def.has("sprinkler"):
		return m.wanted
	if m.def.has("ammo"):
		return true
	if m.def.has("produce"):
		return sim.produce_room(m) and (m.site > 0.0 or not FactorySim.needs_site(m))
	if m.def.has("station"):
		return m.job or sim.can_start(m)
	return true


## 태양광·풍력·전력 인입함이 지금 내는 전기(W).
static func free_output(sim: FactorySim, m: FactorySim.Machine, solar: float, wind: float) -> float:
	var out := float(m.def.get("power_out", 0.0))
	if bool(m.def.get("solar", false)):
		return out * clampf(solar, 0.0, 1.0)
	if bool(m.def.get("wind", false)):
		return out * clampf(wind * m.site, 0.0, 1.0)
	if m.def.has("grid"):
		return out if sim.grid_on and m.site > 0.0 else 0.0
	return out


## 전기를 쓰는 순서: 햇빛·바람 → 계기가 켠 발전기 → 배터리 → 그 밖의 연료.
## 배터리에는 햇빛·바람과 계기가 켠 발전기의 남는 몫만 모은다. 모자라면 고르게 줄이고, 분배기가 있으면 앞 순위부터 채운다.
static func update_power(sim: FactorySim, dt: float, solar: float, wind: float) -> void:
	for net: FactorySim.Network in sim.networks:
		var free_supply := 0.0
		var topped_supply := 0.0
		var fuel_supply := 0.0
		var battery_supply := 0.0
		var demand := 0.0
		var batteries: Array[FactorySim.Machine] = []
		net.capacity = 0.0
		net.stored = 0.0
		var ranked := net.ranked
		if ranked:
			net.rank_demand.fill(0.0)
		for id in net.members:
			var m: FactorySim.Machine = sim.machines[id]
			if not m.on:
				continue
			if m.def.has("battery"):
				batteries.append(m)
				battery_supply += _discharge_room(m, dt)
			elif m.def.has("fuel"):
				if m.fuel_left > 0.0 or _has_fuel(m):
					if m.topped:
						topped_supply += float(m.def.get("power_out", 0.0))
					else:
						fuel_supply += float(m.def.get("power_out", 0.0))
			else:
				free_supply += free_output(sim, m, solar, wind)
			if _wants_power(sim, m):
				var need := float(m.def["power_in"])
				demand += need
				if ranked:
					net.rank_demand[m.rank - 1] += need
		var steady := free_supply + topped_supply
		net.supply = steady + battery_supply + fuel_supply
		net.demand = demand
		net.satisfaction = 1.0 if demand <= 0.0 else clampf(net.supply / demand, 0.0, 1.0)
		var share := net.satisfaction if net.supply > 0.0 else 0.0
		if ranked:
			var left := net.supply
			for r in PowerControl.RANKS:
				var want := net.rank_demand[r]
				net.rank_share[r] = clampf(left / want, 0.0, 1.0) if want > 0.0 else (1.0 if left > 0.0 else 0.0)
				left = maxf(0.0, left - want)
		var from_battery := clampf(demand - steady, 0.0, battery_supply)
		var stored := _charge(batteries, maxf(0.0, steady - demand), dt)
		net.flow = stored - from_battery
		for b in batteries:
			var give := _discharge_room(b, dt) * from_battery / battery_supply if from_battery > 0.0 else 0.0
			b.charge = maxf(0.0, b.charge - give * dt)
			net.stored += b.charge
			net.capacity += float(b.def["battery"]["capacity"])
			if give > 0.0:
				b.status = "discharging"
		var topped_load := clampf((demand + stored - free_supply) / topped_supply, 0.0, 1.0) if topped_supply > 0.0 else 0.0
		var fuel_load := 0.0
		if fuel_supply > 0.0:
			fuel_load = clampf((demand - steady - from_battery) / fuel_supply, 0.0, 1.0)
		for id in net.members:
			var m: FactorySim.Machine = sim.machines[id]
			if float(m.def.get("power_in", 0.0)) > 0.0:
				m.power = 0.0 if m.cut else (net.rank_share[m.rank - 1] if ranked else share)
			if m.def.has("fuel") and m.on:
				var load_now := topped_load if m.topped else fuel_load
				sim.burn(m, dt * load_now)
				m.status = "no_fuel" if (m.fuel_left <= 0.0 and not _has_fuel(m)) else ("working" if load_now > 0.0 else "idle")
			elif bool(m.def.get("solar", false)):
				m.status = "off" if not m.on else ("working" if solar > 0.01 else "night")
			elif bool(m.def.get("wind", false)):
				m.status = "off" if not m.on else ("working" if wind * m.site > 0.05 else "calm")
			elif m.def.has("grid"):
				m.status = "off" if not m.on else ("no_road" if m.site <= 0.0 else ("working" if sim.grid_on else "no_grid"))
			elif m.def.has("splitter"):
				m.status = "off" if not m.on else ("short" if net.satisfaction < 0.999 else "sharing")
			elif m.def.has("fuel") or (m.def.has("battery") and not m.on):
				m.status = "off"


## 배터리가 이번에 내보낼 수 있는 전력(W).
static func _discharge_room(m: FactorySim.Machine, dt: float) -> float:
	return minf(float(m.def["battery"]["rate"]), m.charge / dt)


## 남는 전력(W)을 배터리들에 고르게 나눠 담는다. 실제로 담은 전력(W). 상태도 정한다.
static func _charge(batteries: Array[FactorySim.Machine], surplus: float, dt: float) -> float:
	var room := 0.0
	for b in batteries:
		room += _charge_room(b, dt)
	var into := minf(surplus, room)
	for b in batteries:
		var share := into * _charge_room(b, dt) / room if into > 0.0 else 0.0
		b.charge += share * dt
		if share > 0.0:
			b.status = "charging"
		else:
			b.status = "full" if b.charge >= float(b.def["battery"]["capacity"]) - 0.01 else ("empty" if b.charge <= 0.01 else "idle")
	return into


static func _charge_room(m: FactorySim.Machine, dt: float) -> float:
	return clampf((float(m.def["battery"]["capacity"]) - m.charge) / dt, 0.0, float(m.def["battery"]["rate"]))
