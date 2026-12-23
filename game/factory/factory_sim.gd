## 자동화 계산 핵심: 전력망, 연료, 채굴·제작, 컨베이어 운반.
## 장면 노드 없이 숫자만 다룬다(자동 테스트, 나중에 C++로 옮기기 쉬움).
## 기계 종류별 값은 MachineDB, 제작법은 CraftingDB에서 읽는다.
class_name FactorySim
extends RefCounted

const DEFAULT_BUFFER := 50

## 상태 코드 → 화면 문구
const STATUS_TEXT := {
	"off": "꺼짐", "working": "작동 중", "idle": "대기", "no_power": "전력 없음", "low_power": "전력 부족",
	"no_input": "재료 대기", "output_full": "출력 가득", "no_fuel": "연료 없음", "no_ammo": "탄약 없음",
	"ready": "경계 중", "night": "햇빛 없음", "listening": "수신 대기",
	"collecting": "빗물 모으는 중", "waiting_rain": "비 기다림", "covered": "지붕에 가려 비를 못 받음",
	"charging": "충전 중", "discharging": "전기 내보내는 중", "full": "가득 참", "empty": "방전됨",
	"calm": "바람이 약함", "watching": "살피는 중", "no_door": "가까운 문 없음", "standby": "어두워지면 켜짐",
	"detected": "좀비 감지", "live": "전기 흐름", "armed": "센서 대기", "ringing": "경보 울림", "no_sensor": "센서 없음",
	"no_tree": "가까운 나무 없음", "no_river": "가까운 강 없음", "no_ore": "가까운 광맥 없음",
	"no_road": "가까운 도로 없음", "no_grid": "전기 안 들어옴",
	"repairing": "고치는 중", "no_material": "재료 부족", "waiting_calm": "공격이 멎기를 기다림",
	"cut": "장치가 꺼 둠", "feeding": "켜 둠", "holding": "꺼 둠", "no_targets": "맡긴 기계 없음", "no_battery": "배터리 없음",
	"sharing": "순서대로 나눔", "short": "모자라서 뒤 순위를 줄임", "growing": "자라는 중", "thirsty": "물 부족", "no_seed": "씨감자 없음", "": "",
}


class Machine:
	var id := 0
	var type := ""
	var def: Dictionary = {}
	var pos := Vector3.ZERO
	## 사람이 켜 두었는가. 실제로 도는지는 on(장치가 꺼 두었으면 enabled여도 멈춘다)
	var enabled := true:
		set(v):
			enabled = v
			on = v and not cut
	## 스위치·타이머·계기·분배기가 꺼 두었는가(PowerControl이 매번 다시 정함)
	var cut := false:
		set(v):
			cut = v
			on = enabled and not v
	var on := true  # 읽는 곳이 훨씬 많아 바뀔 때 적어 둔다
	## 계기가 켠 발전기: 배터리까지 채운다
	var topped := false
	## 전력 분배기가 있을 때 전기를 받는 순서 1~3
	var rank := PowerControl.DEFAULT_RANK
	## 조절 장치: 맡은 기계 id -> true, 켜는·끄는 때(시각 또는 %), 지금 켜 두는 중인가
	var targets: Dictionary = {}
	var mark_on := 0
	var mark_off := 0
	var feeding := false
	## 전력 분배기: 통째로 꺼 둔 순위 -> true
	var closed_rows: Dictionary = {}
	## 들어온 재료(보관함은 내용물 전체)
	var inputs: Dictionary = {}
	## 만들어진 것
	var outputs: Dictionary = {}
	## 발전기: 지금 타는 연료의 남은 초
	var fuel_left := 0.0
	## 채굴·제작 진행(초)
	var progress := 0.0
	var recipe := ""
	## 제작 중(재료를 이미 넣었음)
	var job := false
	## 채굴 횟수(덤 계산)
	var cycles := 0
	var network := -1
	## 이번 계산의 전력 충족률 0~1
	var power := 0.0
	var status := ""
	## 위가 막혀 비를 맞지 않음(빗물 받이·텃밭, FactorySystem이 광선으로 정함)
	var covered := false
	## 배터리: 모아 둔 전기(와트·초)
	var charge := 0.0
	## 자리의 좋고 나쁨(FactorySystem이 정함). 풍력: 바람을 받는 정도(높으면 1보다 크고 막히면 작다). 벌목기: 둘레 나무 0~1. 양수기: 강이 가까우면 1
	var site := 1.0
	## 광맥 채굴기: 캐는 광석(아직 광맥을 못 찾았으면 "")
	var vein := ""
	## 전등: 지금 켜야 하는가(어두움). 자동문 장치: 가까운 문이 있는가. FactorySystem이 정함
	var wanted := true
	## 경보기: 같은 전력망에 센서가 있는가(GuardSystem이 정함)
	var linked := false
	## 자원 분류기: 지나간 적 있는 아이템(고를 목록), 나가는 컨베이어가 맡은 아이템
	var seen: Dictionary = {}
	var filters: Dictionary = {}
	## 자원 분류기: 최대를 정해 둔 아이템 -> true(맡은 곳이 다 차면 나머지 쪽으로 흘린다)
	var limited: Dictionary = {}
	## 자원 분류기: 아이템 -> 마지막으로 가져간 컨베이어(같은 것을 맡은 곳끼리 번갈아 보냄)
	var last_out: Dictionary = {}
	## 기지 관리함: 재료별로 아직 빼지 않은 소수 몫
	var debt: Dictionary = {}
	## 보관함: 정리할 때 여기에 모을 갈래(ItemGroups) -> true. 비었으면 정하지 않음
	var keeps: Dictionary = {}
	## 내구도 있는 물건(무기·도구)의 내구도: 아이템 -> [내구도, ...]. 기록이 없는 것은 새것.
	var wear: Dictionary = {}


class Link:
	var id := 0
	var from_id := 0
	var to_id := 0
	var length := 1.0
	## 자원 분류기에서 나갈 때 맡은 아이템 -> [최소, 최대](최대 0 = 제한 없음). 비었으면 다른 컨베이어가 맡지 않은 나머지 모두
	var picks: Dictionary = {}
	## 도착한 곳이 최대까지 차서, 최소로 줄 때까지 보내지 않는 아이템 -> true
	var held: Dictionary = {}
	## [[아이템, 출발점부터 거리], ...] 0번이 도착에 가장 가깝다
	var items: Array = []


class Network:
	var id := 0
	var members: Array[int] = []
	var supply := 0.0
	var demand := 0.0
	var satisfaction := 0.0
	## 배터리: 모은 전기와 최대(와트·초), 흐름(+ 충전, - 방전, W)
	var stored := 0.0
	var capacity := 0.0
	var flow := 0.0
	var batteries: Array[int] = []
	var controls: Array[Machine] = []
	var splitters: Array[Machine] = []
	## 켜진 분배기가 있어 순위대로 나누는가. 아래 두 값은 그때만 맞다
	var ranked := false
	var rank_demand := PackedFloat32Array([0, 0, 0])
	var rank_share := PackedFloat32Array([1, 1, 1])


var machines: Dictionary = {}  # id -> Machine
var links: Dictionary = {}  # id -> Link
var networks: Array = []  # Network
## 조절 장치나 분배기가 있는 전력망만(대부분은 없다)
var ruled: Array[Network] = []
## 전선으로 그릴 연결 [a_id, b_id]
var power_edges: Array = []
var next_link_id := 1
var speed := 1.5
var spacing := 0.5
var _topology_dirty := true
## 지금 시각(0~24, 타이머). FactorySystem이 적는다.
var hour := 12.0
## 지난번에 장치가 손댄 기계(다음 계산 때 먼저 되돌린다)
var cut_ids: Array[int] = []


func _init() -> void:
	speed = float(MachineDB.conveyor.get("speed", 1.5))
	spacing = float(MachineDB.conveyor.get("spacing", 0.5))


# --- 기계 추가·제거 ---

func add_machine(id: int, type: String, pos: Vector3) -> Machine:
	var m := Machine.new()
	m.id = id
	m.type = type
	m.def = MachineDB.get_def(type)
	m.pos = pos
	if needs_site(m):
		m.site = 0.0
	var rs := MachineDB.recipes_for(type)
	m.recipe = rs[0] if not rs.is_empty() else ""
	if m.def.has("control"):
		m.mark_on = int(m.def["control"].get("on", 0))
		m.mark_off = int(m.def["control"].get("off", 0))
	machines[id] = m
	_topology_dirty = true
	return m


## 기계를 없앤다. 안에 있던 것과 붙어 있던 컨베이어 위 물건을 합쳐 돌려준다.
## 결과 {"contents": {아이템: 개수}, "links": [없어진 컨베이어 id]}
func remove_machine(id: int) -> Dictionary:
	var out := {"contents": {}, "links": []}
	var m: Machine = machines.get(id)
	if m == null:
		last_removed_wear = {}
		return out
	var wear_acc := {}
	for item: String in m.wear.keys():
		_trim_wear(m, item)
	_merge_wear(wear_acc, m.wear)
	_merge(out["contents"], m.inputs)
	_merge(out["contents"], m.outputs)
	if m.job:
		_merge(out["contents"], CraftingDB.get_recipe(m.recipe).get("inputs", {}))
	for lid: int in links.keys():
		var l: Link = links[lid]
		if l.from_id == id or l.to_id == id:
			_merge(out["contents"], remove_link(lid))
			_merge_wear(wear_acc, last_removed_wear)
			out["links"].append(lid)
	machines.erase(id)
	last_removed_wear = wear_acc
	_topology_dirty = true
	return out


## 마지막 remove_machine·remove_link로 나온 물건 중 닳은 무기·도구의 내구도(아이템 -> [내구도, ...]).
var last_removed_wear: Dictionary = {}


static func _merge_wear(into: Dictionary, add: Dictionary) -> void:
	for k: String in add:
		if not into.has(k):
			into[k] = []
		into[k].append_array(add[k])


static func _merge(into: Dictionary, add: Dictionary) -> void:
	for k: String in add:
		into[k] = int(into.get(k, 0)) + int(add[k])


func get_machine(id: int) -> Machine:
	return machines.get(id)


# --- 역할 ---

## 둘레에 나무·강·광맥이 있어야 일하는 기계(벌목기·양수기·광맥 채굴기).
static func needs_site(m: Machine) -> bool:
	return m.def.has("trees") or m.def.has("river") or m.def.has("vein")


## 채굴 한 번에 나오는 것. 광맥 채굴기는 곁의 광맥에 따라 다르다.
static func yield_of(m: Machine) -> Dictionary:
	if m.def.has("vein"):
		return {m.vein: 1} if not m.vein.is_empty() else {}
	return m.def.get("produce", {})


func is_power_node(m: Machine) -> bool:
	return m.def.has("power_in") or m.def.has("power_out") or m.def.has("link_range") or m.def.has("battery") or m.def.has("control") or m.def.has("splitter")


## 컨베이어로 꺼내 갈 수 있는 기계(채굴기·제작기·보관함).
func can_offer(m: Machine) -> bool:
	return m.def.has("produce") or m.def.has("station") or m.def.has("capacity") or m.def.has("rain") or m.def.has("garden") or m.def.has("sorter")


## 컨베이어로 넣을 수 있는 기계(보관함·발전기·포탑·제작기·텃밭).
func can_receive(m: Machine) -> bool:
	return m.def.has("sorter") or m.def.has("capacity") or m.def.has("fuel") or m.def.has("ammo") or m.def.has("station") or m.def.has("garden")


## 이 기계가 이 아이템을 받는가(공간과 무관).
func accepts(m: Machine, item: String) -> bool:
	if m.def.has("accept_items"):
		return (m.def["accept_items"] as Array).has(item)
	if m.def.has("capacity") or m.def.has("sorter"):
		return true
	if m.def.has("fuel") and (m.def["fuel"] as Dictionary).has(item):
		return true
	if is_burner(m):
		return CraftingDB.get_recipe(m.recipe).get("inputs", {}).has(item)  # 모닥불: 연료 + 조리 재료
	if m.def.has("fuel"):
		return false
	if m.def.has("ammo"):
		return item == str(m.def["ammo"])
	if m.def.has("station"):
		return CraftingDB.get_recipe(m.recipe).get("inputs", {}).has(item)
	if m.def.has("garden"):
		var g: Dictionary = m.def["garden"]
		return item == str(g.get("seed", "")) or (g.get("water", {}) as Dictionary).has(item)
	return false


## 한꺼번에 넣을 가방 물건 종류: 빠른 칸에 있는 종류와 받지 않는 것은 뺀다.
func bag_items_for(m: Machine, inv: Inventory) -> PackedStringArray:
	var out: PackedStringArray = []
	for i in range(Inventory.HOTBAR_SLOTS, inv.slots.size()):
		var s: Variant = inv.get_slot(i)
		if s != null and not out.has(s["id"]) and accepts(m, s["id"]) and inv.first_slot_of(s["id"]) >= Inventory.HOTBAR_SLOTS:
			out.append(s["id"])
	return out


func room_for(m: Machine, item: String) -> int:
	if m.def.has("capacity"):
		return maxi(0, int(m.def["capacity"]) - _total(m.inputs))
	return maxi(0, int(m.def.get("buffer", DEFAULT_BUFFER)) - int(m.inputs.get(item, 0)))


static func _total(d: Dictionary) -> int:
	var n := 0
	for k: String in d:
		n += int(d[k])
	return n


## 넣는다(받는 것만, 공간만큼). 실제로 넣은 개수. wear = 넣는 물건들의 내구도(무기·도구, 앞에서부터).
func insert(m: Machine, item: String, n: int, wear: Array = []) -> int:
	if n <= 0 or not ItemDB.has_item(item):
		return 0
	if not accepts(m, item):
		return 0
	var k := mini(n, room_for(m, item))
	if k > 0:
		_trim_wear(m, item)
		m.inputs[item] = int(m.inputs.get(item, 0)) + k
		if m.def.has("sorter"):
			m.seen[item] = true
		if ItemDB.has_durability(item):
			for i in mini(k, wear.size()):
				if int(wear[i]) > 0:
					if not m.wear.has(item):
						m.wear[item] = []
					m.wear[item].append(int(wear[i]))
	return k


## 꺼낼 수 있는 것(보관함은 내용물, 나머지는 출력).
func offer_of(m: Machine) -> Dictionary:
	return m.inputs if m.def.has("capacity") or m.def.has("sorter") else m.outputs


## 마지막 take로 꺼낸 물건들의 내구도(기록이 있는 것만). 플레이어 인벤토리에 그대로 넣는다.
var last_taken_wear: Array = []


## 기계 안의 물건을 뺀다(입력·출력 어느 쪽이든). 실제로 뺀 개수. 닳은 물건부터 꺼낸다(last_taken_wear).
func take(m: Machine, item: String, n: int) -> int:
	last_taken_wear = []
	_trim_wear(m, item)
	var got := 0
	for d: Dictionary in [m.outputs, m.inputs]:
		if got >= n:
			break
		var have := int(d.get(item, 0))
		var k := mini(have, n - got)
		if k > 0:
			_sub(d, item, k)
			got += k
	for i in got:
		var w := _pop_wear(m, item)
		if w < 0:
			break
		last_taken_wear.append(w)
	_trim_wear(m, item)
	return got


## 내구도 기록 하나를 꺼낸다(없으면 -1).
func _pop_wear(m: Machine, item: String) -> int:
	var arr: Array = m.wear.get(item, [])
	if arr.is_empty():
		return -1
	var w := int(arr.pop_back())
	if arr.is_empty():
		m.wear.erase(item)
	return w


## 제작 재료로 쓰여 줄어든 물건의 내구도 기록을 개수에 맞춰 버린다(오래된 것부터).
func _trim_wear(m: Machine, item: String) -> void:
	if not m.wear.has(item):
		return
	var arr: Array = m.wear[item]
	var have := int(m.inputs.get(item, 0)) + int(m.outputs.get(item, 0))
	while arr.size() > have:
		arr.pop_front()
	if arr.is_empty():
		m.wear.erase(item)


static func _sub(d: Dictionary, item: String, n: int) -> void:
	var left := int(d.get(item, 0)) - n
	if left > 0:
		d[item] = left
	else:
		d.erase(item)


func set_recipe(m: Machine, recipe_id: String) -> bool:
	if not MachineDB.recipes_for(m.type).has(recipe_id):
		return false
	if m.job:
		# 진행 중이던 재료는 입력으로 되돌린다
		_merge(m.inputs, CraftingDB.get_recipe(m.recipe).get("inputs", {}))
		m.job = false
	m.recipe = recipe_id
	m.progress = 0.0
	return true


# --- 컨베이어 ---

## 연결할 수 없으면 이유, 되면 빈 문자열.
func link_problem(from_id: int, to_id: int) -> String:
	var a: Machine = machines.get(from_id)
	var b: Machine = machines.get(to_id)
	if a == null or b == null:
		return L.t("기계에만 연결할 수 있습니다")
	if from_id == to_id:
		return L.t("같은 기계입니다")
	if not can_offer(a):
		return L.t("%s에서는 꺼낼 것이 없습니다") % MachineDB.machine_name(a.type)
	if not can_receive(b):
		return L.t("%s에는 넣을 수 없습니다") % MachineDB.machine_name(b.type)
	for l: Link in links.values():
		if l.from_id == from_id and l.to_id == to_id:
			return L.t("이미 연결되어 있습니다")
	return ""


func add_link(from_id: int, to_id: int, length: float, p_id := 0) -> int:
	var l := Link.new()
	l.id = p_id if p_id > 0 else next_link_id
	next_link_id = maxi(next_link_id, l.id + 1)
	l.from_id = from_id
	l.to_id = to_id
	l.length = maxf(0.1, length)
	links[l.id] = l
	return l.id


## 컨베이어를 없애고 그 위에 있던 물건을 돌려준다.
func remove_link(id: int) -> Dictionary:
	var out := {}
	var l: Link = links.get(id)
	if l == null:
		last_removed_wear = {}
		return out
	last_removed_wear = {}
	for e: Array in l.items:
		out[e[0]] = int(out.get(e[0], 0)) + 1
		if e.size() > 2:
			_merge_wear(last_removed_wear, {e[0]: [int(e[2])]})
	links.erase(id)
	_update_filters(l.from_id)
	return out


## 자원 분류기에서 나가는 컨베이어에 아이템을 맡기거나 뺀다. item이 ""이면 모두 빼서 나머지를 보내게 한다.
func set_pick(l: Link, item: String, on := true) -> bool:
	var src: Machine = machines.get(l.from_id)
	if src == null or not src.def.has("sorter") or not (item.is_empty() or ItemDB.has_item(item)):
		return false
	if item.is_empty():
		l.picks.clear()
	elif not on:
		l.picks.erase(item)
	elif not l.picks.has(item):
		l.picks[item] = [0, 0]
	_update_filters(l.from_id)
	return true


## 맡은 아이템을 도착한 곳에 most개까지만 채우고, least개로 줄면 다시 채운다(most 0 = 제한 없음).
func set_limit(l: Link, item: String, least: int, most: int) -> bool:
	if not l.picks.has(item) or most < 0 or least < 0 or (least >= most and most > 0):
		return false
	l.picks[item] = [least if most > 0 else 0, most]
	_update_filters(l.from_id)
	return true


func _update_filters(from_id: int) -> void:
	var src: Machine = machines.get(from_id)
	if src == null or not src.def.has("sorter"):
		return
	src.filters = {}
	src.limited = {}
	for l: Link in links.values():
		if l.from_id != from_id:
			continue
		for item: String in l.picks:
			src.filters[item] = true
			if int(l.picks[item][1]) > 0:
				src.limited[item] = true
		for item: String in l.held.keys():
			if not l.picks.has(item) or int(l.picks[item][1]) <= 0:
				l.held.erase(item)


## 분류기에서 이 컨베이어로 고를 수 있는 것: 지나간 적 있거나 들어 있거나 이미 맡긴 아이템.
func filter_choices(m: Machine) -> PackedStringArray:
	var all := m.seen.duplicate()
	all.merge(m.inputs)
	all.merge(m.filters)
	var keys := PackedStringArray(all.keys())
	keys.sort()
	return keys


# --- 전력망 ---

func mark_topology_dirty() -> void:
	_topology_dirty = true


## 전력 연결: 두 기계 사이 거리가 둘 중 긴 연결 거리 이하이면 이어진다(전선주 12m, 기계끼리 3.5m).
func rebuild_networks() -> void:
	networks.clear()
	ruled.clear()
	power_edges.clear()
	var ids: Array[int] = []
	for id: int in machines:
		var m: Machine = machines[id]
		m.network = -1
		for t: int in m.targets.keys():
			if not machines.has(t):
				m.targets.erase(t)
		if is_power_node(m):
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
		var m: Machine = machines[ids[i]]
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
						power_edges.append([ids[i], ids[j]])
						var pa := _find(parent, ids[i])
						var pb := _find(parent, ids[j])
						if pa != pb:
							parent[maxi(pa, pb)] = mini(pa, pb)
	var by_root := {}
	for id in ids:
		var root := _find(parent, id)
		if not by_root.has(root):
			var net_new := Network.new()
			net_new.id = networks.size()
			networks.append(net_new)
			by_root[root] = net_new
		var net: Network = by_root[root]
		net.members.append(id)
		var member: Machine = machines[id]
		member.network = net.id
		if member.def.has("battery"):
			net.batteries.append(id)
		elif member.def.has("control"):
			net.controls.append(member)
			if not ruled.has(net):
				ruled.append(net)
		elif member.def.has("splitter"):
			net.splitters.append(member)
			if not ruled.has(net):
				ruled.append(net)
	_topology_dirty = false


static func _find(parent: Dictionary, x: int) -> int:
	while parent[x] != x:
		parent[x] = parent[parent[x]]
		x = parent[x]
	return x


func network_of(m: Machine) -> Network:
	if _topology_dirty:
		rebuild_networks()
	return networks[m.network] if m.network >= 0 and m.network < networks.size() else null


# --- 계산 한 번 ---

## dt초 진행. solar = 햇빛 세기(0~1), rain = 비 세기(0 = 안 옴, 비 1, 폭풍 1.6), wind = 바람 세기(0~1).
func tick(dt: float, solar := 1.0, rain := 0.0, wind := 0.0) -> void:
	if dt <= 0.0:
		return
	if _topology_dirty:
		rebuild_networks()
	if not ruled.is_empty() or not cut_ids.is_empty():
		PowerControl.update(self)
	_update_power(dt, solar, wind)
	for m: Machine in machines.values():
		_run_machine(m, dt, solar, rain)
	for id in cut_ids:
		if machines[id].cut and machines[id].enabled:
			machines[id].status = "cut"
	for l: Link in links.values():
		_run_link(l, dt)


func _has_fuel(m: Machine) -> bool:
	for f: String in m.def.get("fuel", {}):
		if int(m.inputs.get(f, 0)) > 0:
			return true
	return false


func _wants_power(m: Machine) -> bool:
	if not m.on or float(m.def.get("power_in", 0.0)) <= 0.0:
		return false
	if m.def.has("light") or m.def.has("fence") or m.def.has("alarm"):
		return m.wanted
	if m.def.has("ammo"):
		return true
	if m.def.has("produce"):
		return _produce_room(m) and (m.site > 0.0 or not needs_site(m))
	if m.def.has("station"):
		return m.job or _can_start(m)
	return true


## 섬 전력망에 전기가 들어오는지(발전소가 도는지). FactorySystem이 적는다.
var grid_on := false


## 태양광·풍력·전력 인입함이 지금 내는 전기(W).
func free_output(m: Machine, solar: float, wind: float) -> float:
	var out := float(m.def.get("power_out", 0.0))
	if bool(m.def.get("solar", false)):
		return out * clampf(solar, 0.0, 1.0)
	if bool(m.def.get("wind", false)):
		return out * clampf(wind * m.site, 0.0, 1.0)
	if m.def.has("grid"):
		return out if grid_on and m.site > 0.0 else 0.0
	return out


## 전기를 쓰는 순서: 햇빛·바람 → 계기가 켠 발전기 → 배터리 → 그 밖의 연료.
## 배터리에는 햇빛·바람과 계기가 켠 발전기의 남는 몫만 모은다. 모자라면 고르게 줄이고, 분배기가 있으면 앞 순위부터 채운다.
func _update_power(dt: float, solar: float, wind: float) -> void:
	for net: Network in networks:
		var free_supply := 0.0
		var topped_supply := 0.0
		var fuel_supply := 0.0
		var battery_supply := 0.0
		var demand := 0.0
		var batteries: Array[Machine] = []
		net.capacity = 0.0
		net.stored = 0.0
		var ranked := net.ranked
		if ranked:
			net.rank_demand.fill(0.0)
		for id in net.members:
			var m: Machine = machines[id]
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
				free_supply += free_output(m, solar, wind)
			if _wants_power(m):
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
			var m: Machine = machines[id]
			if float(m.def.get("power_in", 0.0)) > 0.0:
				m.power = 0.0 if m.cut else (net.rank_share[m.rank - 1] if ranked else share)
			if m.def.has("fuel") and m.on:
				var load_now := topped_load if m.topped else fuel_load
				_burn(m, dt * load_now)
				m.status = "no_fuel" if (m.fuel_left <= 0.0 and not _has_fuel(m)) else ("working" if load_now > 0.0 else "idle")
			elif bool(m.def.get("solar", false)):
				m.status = "off" if not m.on else ("working" if solar > 0.01 else "night")
			elif bool(m.def.get("wind", false)):
				m.status = "off" if not m.on else ("working" if wind * m.site > 0.05 else "calm")
			elif m.def.has("grid"):
				m.status = "off" if not m.on else ("no_road" if m.site <= 0.0 else ("working" if grid_on else "no_grid"))
			elif m.def.has("splitter"):
				m.status = "off" if not m.on else ("short" if net.satisfaction < 0.999 else "sharing")
			elif m.def.has("fuel") or (m.def.has("battery") and not m.on):
				m.status = "off"


## 배터리가 이번에 내보낼 수 있는 전력(W).
static func _discharge_room(m: Machine, dt: float) -> float:
	return minf(float(m.def["battery"]["rate"]), m.charge / dt)


## 남는 전력(W)을 배터리들에 고르게 나눠 담는다. 실제로 담은 전력(W). 상태도 정한다.
func _charge(batteries: Array[Machine], surplus: float, dt: float) -> float:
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


static func _charge_room(m: Machine, dt: float) -> float:
	return clampf((float(m.def["battery"]["capacity"]) - m.charge) / dt, 0.0, float(m.def["battery"]["rate"]))


func charge_ratio(m: Machine) -> float:
	return clampf(m.charge / float(m.def["battery"]["capacity"]), 0.0, 1.0) if m.def.has("battery") else 0.0


func _burn(m: Machine, amount: float) -> void:
	var left := amount
	var guard := 0
	while left > 0.0 and guard < 100:
		guard += 1
		if m.fuel_left <= 0.0:
			var picked := ""
			for f: String in m.def["fuel"]:
				if int(m.inputs.get(f, 0)) > 0:
					picked = f
					break
			if picked.is_empty():
				m.fuel_left = 0.0
				return
			_sub(m.inputs, picked, 1)
			m.fuel_left += float(m.def["fuel"][picked])
		var use := minf(m.fuel_left, left)
		m.fuel_left -= use
		left -= use


func _produce_room(m: Machine) -> bool:
	var cap := int(m.def.get("buffer", DEFAULT_BUFFER))
	var made := yield_of(m)
	for item: String in made:
		if int(m.outputs.get(item, 0)) + int(made[item]) > cap:
			return false
	return true


func _can_start(m: Machine) -> bool:
	var r := CraftingDB.get_recipe(m.recipe)
	if r.is_empty():
		return false
	for item: String in r["inputs"]:
		if int(m.inputs.get(item, 0)) < int(r["inputs"][item]):
			return false
	var cap := int(m.def.get("buffer", DEFAULT_BUFFER))
	for item: String in r["outputs"]:
		if int(m.outputs.get(item, 0)) + int(r["outputs"][item]) > maxi(cap, int(r["outputs"][item])):
			return false
	return true


## 전기 없이 연료를 태워 일하는 기계(모닥불): 제작소이면서 연료를 받고, 전기를 만들지 않는다.
func is_burner(m: Machine) -> bool:
	return m.def.has("station") and m.def.has("fuel") and not m.def.has("power_out")


## 지금 불이 붙어 있는가(모닥불의 온기·불빛).
func is_burning(m: Machine) -> bool:
	return is_burner(m) and m.on and m.fuel_left > 0.0


## 모닥불: 켜져 있고 연료가 있으면 계속 탄다(조리하지 않아도). 타는 동안만 조리가 진행된다.
func _run_burner(m: Machine, dt: float) -> void:
	if m.on:
		_burn(m, dt)
	m.power = 1.0 if (m.on and m.fuel_left > 0.0) else 0.0
	_run_crafter(m, dt)
	if m.on and m.power <= 0.0 and m.status in ["no_power", "no_input"]:
		m.status = "no_fuel"


func _run_machine(m: Machine, dt: float, _solar: float, rain := 0.0) -> void:
	if is_burner(m):
		_run_burner(m, dt)
	elif m.def.has("rain"):
		_run_collector(m, dt, rain)
	elif m.def.has("garden"):
		_run_garden(m, dt, rain)
	elif m.def.has("produce"):
		_run_drill(m, dt)
	elif m.def.has("station"):
		_run_crafter(m, dt)
	elif m.def.has("ammo"):
		if not m.on:
			m.status = "off"
		elif int(m.inputs.get(str(m.def["ammo"]), 0)) <= 0:
			m.status = "no_ammo"
		elif m.power < float(m.def.get("min_power", 0.5)):
			m.status = "no_power"
		else:
			m.status = "ready"
	elif m.def.has("sorter"):
		m.status = "off" if not m.on else _power_status(m)
	elif m.def.has("sensor"):
		m.status = _guard_status(m, "detected" if m.wanted else "watching")
	elif m.def.has("fence"):
		m.status = _guard_status(m, "live") if m.wanted or not m.on else "armed"
	elif m.def.has("alarm"):
		m.status = _guard_status(m, "ringing") if m.wanted or not m.on else ("armed" if m.linked else "no_sensor")
	elif m.def.has("light"):
		if not m.def.has("power_in"):  # 촛불
			m.power = 1.0
		m.status = "off" if not m.on else ("standby" if not m.wanted else _power_status(m))
	elif m.def.has("door_opener"):
		if not m.on:
			m.status = "off"
		elif m.power < float(m.def.get("min_power", 0.5)):
			m.status = "no_power"
		else:
			m.status = "watching" if m.wanted else "no_door"
	elif bool(m.def.get("radio", false)):
		# 무전기: 전기가 min_power 이상이면 송수신 가능(구조 요청은 Endgame이 처리)
		if not m.on:
			m.status = "off"
		elif m.power <= 0.0:
			m.status = "no_power"
		elif m.power < float(m.def.get("min_power", 0.9)):
			m.status = "low_power"
		else:
			m.status = "listening"


## 한 번에 걸리는 시간(진행률 표시용): 채굴 주기, 빗물 한 개, 텃밭 자람, 제작법 시간.
func cycle_total(m: Machine) -> float:
	if m.def.has("produce"):
		return float(m.def.get("cycle", 0.0))
	if m.def.has("rain"):
		return float(m.def["rain"].get("sec_per_item", 0.0))
	if m.def.has("garden"):
		return float(m.def["garden"].get("grow_sec", 0.0))
	return CraftingDB.recipe_time(m.recipe)


## 빗물 받이: 지붕 없이 비를 맞는 동안 비 세기만큼 모아 sec_per_item초마다 빗물 1개(전기 필요 없음).
func _run_collector(m: Machine, dt: float, rain: float) -> void:
	var r: Dictionary = m.def["rain"]
	var item := str(r.get("item", ""))
	var cap := int(m.def.get("buffer", DEFAULT_BUFFER))
	if not m.on:
		m.status = "off"
	elif int(m.outputs.get(item, 0)) >= cap:
		m.status = "output_full"
	elif m.covered:
		m.status = "covered"
	elif rain <= 0.0:
		m.status = "waiting_rain"
	else:
		m.status = "collecting"
		var per := maxf(1.0, float(r.get("sec_per_item", 40.0)))
		m.progress += dt * rain
		while m.progress >= per and int(m.outputs.get(item, 0)) < cap:
			m.progress -= per
			m.outputs[item] = int(m.outputs.get(item, 0)) + 1
		if int(m.outputs.get(item, 0)) >= cap:
			m.progress = 0.0


## 텃밭에 남은 물기(초). 물기 있는 동안만 자란다.
func garden_water_left(m: Machine) -> float:
	return m.fuel_left if m.def.has("garden") else 0.0


## 텃밭: 씨(감자) seed_count개를 심어 grow_sec초 자라면 yield개를 거둔다(출력 칸).
## 물기(fuel_left 칸에 초로 저장)가 있는 동안만 자라고, 다 마르면 넣어 둔 물을 하나 붓는다.
## 지붕 없이 비를 맞으면 물기가 가득 찬다. 자라는 중이 아니면 물을 쓰지 않는다.
func _run_garden(m: Machine, dt: float, rain: float) -> void:
	var g: Dictionary = m.def["garden"]
	var seed_item := str(g.get("seed", ""))
	var yield_n := int(g.get("yield", 1))
	var water_max := float(g.get("water_max", 0.0))
	if rain > 0.0 and not m.covered:
		m.fuel_left = water_max
	if not m.on:
		m.status = "off"
		return
	if not m.job:
		if int(m.outputs.get(seed_item, 0)) + yield_n > int(m.def.get("buffer", DEFAULT_BUFFER)):
			m.status = "output_full"
			return
		var need := int(g.get("seed_count", 1))
		if int(m.inputs.get(seed_item, 0)) < need:
			m.status = "no_seed"
			return
		_sub(m.inputs, seed_item, need)
		m.job = true
		m.progress = 0.0
	if m.fuel_left <= 0.0:
		for w: String in g.get("water", {}):
			if int(m.inputs.get(w, 0)) > 0:
				_sub(m.inputs, w, 1)
				m.fuel_left = minf(water_max, float(g["water"][w]))
				break
	if m.fuel_left <= 0.0:
		m.status = "thirsty"
		return
	m.status = "growing"
	var step := minf(dt, m.fuel_left)
	m.fuel_left -= step
	m.progress += step
	if m.progress >= float(g.get("grow_sec", 1.0)):
		m.outputs[seed_item] = int(m.outputs.get(seed_item, 0)) + yield_n
		m.job = false
		m.progress = 0.0


func _power_status(m: Machine) -> String:
	if m.power <= 0.0:
		return "no_power"
	return "working" if m.power >= 0.999 else "low_power"


func _guard_status(m: Machine, on: String) -> String:
	if not m.on:
		return "off"
	return on if m.power >= float(m.def.get("min_power", 0.5)) else "no_power"


func _run_drill(m: Machine, dt: float) -> void:
	if not m.on:
		m.status = "off"
		return
	if not _produce_room(m):
		m.status = "output_full"
		return
	if needs_site(m) and m.site <= 0.0:
		m.status = "no_tree" if m.def.has("trees") else ("no_ore" if m.def.has("vein") else "no_river")
		return
	m.status = _power_status(m)
	if m.power <= 0.0:
		return
	var cycle := float(m.def["cycle"])
	m.progress += dt * m.power * (m.site if needs_site(m) else 1.0)
	while m.progress >= cycle and _produce_room(m):
		m.progress -= cycle
		_merge(m.outputs, yield_of(m))
		m.cycles += 1
		var every := int(m.def.get("bonus_every", 0))
		if every > 0 and m.cycles % every == 0:
			_merge(m.outputs, m.def.get("bonus", {}))
	if not _produce_room(m):
		m.progress = minf(m.progress, cycle)


func _run_crafter(m: Machine, dt: float) -> void:
	if not m.on:
		m.status = "off"
		return
	if not m.job:
		if not _can_start(m):
			var r := CraftingDB.get_recipe(m.recipe)
			var full := false
			for item: String in r.get("outputs", {}):
				if int(m.outputs.get(item, 0)) + int(r["outputs"][item]) > maxi(int(m.def.get("buffer", DEFAULT_BUFFER)), int(r["outputs"][item])):
					full = true
			m.status = "output_full" if full else "no_input"
			return
		if m.power <= 0.0:
			m.status = "no_power"
			return
		var r := CraftingDB.get_recipe(m.recipe)
		for item: String in r["inputs"]:
			_sub(m.inputs, item, int(r["inputs"][item]))
		m.job = true
		m.progress = 0.0
	m.status = _power_status(m)
	if m.power <= 0.0:
		return
	m.progress += dt * m.power * float(m.def.get("craft_speed", 1.0))
	var t := CraftingDB.recipe_time(m.recipe)
	if m.progress >= t:
		_merge(m.outputs, CraftingDB.get_recipe(m.recipe)["outputs"])
		m.job = false
		m.progress = 0.0


func _run_link(l: Link, dt: float) -> void:
	var src: Machine = machines.get(l.from_id)
	var dst: Machine = machines.get(l.to_id)
	if src == null or dst == null:
		return
	var step := speed * dt
	for i in l.items.size():
		var cur := float(l.items[i][1])
		var limit := l.length if i == 0 else float(l.items[i - 1][1]) - spacing
		l.items[i][1] = maxf(cur, minf(cur + step, limit))
	while not l.items.is_empty() and float(l.items[0][1]) >= l.length - 0.0001:
		var e0: Array = l.items[0]
		if insert(dst, str(e0[0]), 1, [e0[2]] if e0.size() > 2 else []) == 1:
			l.items.pop_front()
		else:
			break
	if l.items.is_empty() or float(l.items[-1][1]) >= spacing:
		if src.limited:
			_update_held(l, dst)
		var item := _pick_offer(src, dst, l)
		if not item.is_empty() and src.def.has("sorter"):
			if _other_turn(src, l, item):
				item = ""
			else:
				src.last_out[item] = l.id
		if not item.is_empty():
			_sub(offer_of(src), item, 1)
			var w := _pop_wear(src, item)
			_trim_wear(src, item)
			l.items.append([item, 0.0, w] if w > 0 else [item, 0.0])


## 분류기에서 나가는 컨베이어: 도착한 곳에 든 것과 가는 길에 있는 것을 세어, 최대에 닿으면 멈추고 최소로 줄면 다시 보낸다.
func _update_held(l: Link, dst: Machine) -> void:
	for item: String in l.picks:
		var most := int(l.picks[item][1])
		if most <= 0:
			continue
		var n := int(dst.inputs.get(item, 0)) + int(dst.outputs.get(item, 0)) + _on_belt(l, item)
		if n >= most:
			l.held[item] = true
		elif n <= int(l.picks[item][0]):
			l.held.erase(item)


static func _on_belt(l: Link, item: String) -> int:
	var n := 0
	for e: Array in l.items:
		n += int(e[0] == item)
	return n


## 분류기에서 이 컨베이어가 지금 이 아이템을 보내는가. 맡은 곳이 모두 최대까지 찼으면 나머지 쪽이 가져간다.
func _sends(src: Machine, l: Link, item: String) -> bool:
	if not l.picks.is_empty():
		return l.picks.has(item) and not l.held.has(item)
	if not src.filters.has(item):
		return true
	if not src.limited.has(item):
		return false
	for o: Link in links.values():
		if o.from_id == src.id and o.picks.has(item) and not o.held.has(item):
			return false
	return true


## 지난번에 이 컨베이어가 가져갔고, 같은 것을 맡은 다른 컨베이어가 지금 받을 수 있으면 양보한다.
func _other_turn(src: Machine, l: Link, item: String) -> bool:
	if int(src.last_out.get(item, 0)) != l.id:
		return false
	for o: Link in links.values():
		if o.from_id != l.from_id or o.id == l.id or not _sends(src, o, item):
			continue
		if (o.items.is_empty() or float(o.items[-1][1]) >= spacing) and accepts(machines[o.to_id], item):
			return true
	return false


## 출발 기계에서 도착 기계가 받는 것 하나를 고른다(이름순, 결정적).
## 분류기로 보낼 때는 분류기에 자리가 있는 것만 싣는다(갈 곳이 찬 물건이 컨베이어를 막아 다른 물건까지 세우지 않게).
func _pick_offer(src: Machine, dst: Machine, l: Link) -> String:
	var sorts := src.def.has("sorter")
	if sorts and (not src.on or src.power <= 0.0):
		return ""  # 전기가 없으면 분류기는 멈춘다
	var offer := offer_of(src)
	if offer.is_empty():
		return ""
	var to_sorter := dst.def.has("sorter")
	var keys := offer.keys()
	keys.sort()
	for k: String in keys:
		if sorts and not _sends(src, l, k):
			continue
		if to_sorter and room_for(dst, k) <= _on_belt(l, k):
			continue
		if int(offer[k]) > 0 and accepts(dst, k):
			return k
	return ""


# --- 포탑 ---

func turret_ready(m: Machine) -> bool:
	return m != null and m.def.has("ammo") and m.status == "ready"


## 한 발 쏠 때 탄약 1개를 쓴다.
func turret_consume(m: Machine) -> bool:
	if not turret_ready(m) or int(m.inputs.get(str(m.def["ammo"]), 0)) <= 0:
		return false
	_sub(m.inputs, str(m.def["ammo"]), 1)
	return true


## 전력이 모자라면 느리게 쏜다.
func turret_interval(m: Machine) -> float:
	return float(m.def.get("interval", 0.5)) / maxf(m.power, 0.05)


# --- 저장 ---

func machine_state(m: Machine) -> Dictionary:
	var d := {
		"enabled": m.enabled, "inputs": m.inputs.duplicate(), "outputs": m.outputs.duplicate(),
		"fuel_left": m.fuel_left, "progress": m.progress, "recipe": m.recipe, "job": m.job, "cycles": m.cycles,
	}
	PowerControl.save_to(m, d)
	if m.def.has("battery"):
		d["charge"] = snappedf(m.charge, 0.1)
	if needs_site(m):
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
		_trim_wear(m, item)
	if not m.wear.is_empty():
		d["wear"] = m.wear.duplicate(true)
	return d


func apply_machine_state(m: Machine, d: Dictionary) -> void:
	m.enabled = bool(d.get("enabled", true))
	m.inputs = _clean_items(d.get("inputs", {}))
	m.outputs = _clean_items(d.get("outputs", {}))
	m.fuel_left = maxf(0.0, float(d.get("fuel_left", 0.0)))
	m.progress = maxf(0.0, float(d.get("progress", 0.0)))
	m.cycles = maxi(0, int(d.get("cycles", 0)))
	PowerControl.load_from(m, d)
	if m.def.has("battery"):
		m.charge = clampf(float(d.get("charge", 0.0)), 0.0, float(m.def["battery"]["capacity"]))
	if needs_site(m):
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
	m.job = bool(d.get("job", false)) and (not m.recipe.is_empty() or m.def.has("garden"))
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
				_trim_wear(m, str(item))


static func _clean_items(v: Variant) -> Dictionary:
	var out := {}
	if typeof(v) != TYPE_DICTIONARY:
		return out
	for k: Variant in v:
		var n := int(v[k])
		if n > 0 and ItemDB.has_item(str(k)):
			out[str(k)] = n
	return out


func link_state(l: Link) -> Dictionary:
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
func apply_link_picks(l: Link, d: Dictionary) -> void:
	var picks: Variant = d.get("picks", {d["filter"]: [0, 0]} if not str(d.get("filter", "")).is_empty() else {})
	if picks is Dictionary:
		for item: Variant in picks:
			if set_pick(l, str(item)) and picks[item] is Array and picks[item].size() == 2:
				set_limit(l, str(item), int(picks[item][0]), int(picks[item][1]))
	if d.get("held") is Array:
		for item: Variant in d["held"]:
			if l.picks.has(item) and int(l.picks[item][1]) > 0:
				l.held[str(item)] = true


## 저장된 컨베이어 위 물건을 되살린다(없는 아이템·잘못된 위치는 버림).
func apply_link_items(l: Link, items: Variant) -> void:
	l.items = []
	if typeof(items) != TYPE_ARRAY:
		return
	var last := INF
	for e: Variant in items:
		if typeof(e) != TYPE_ARRAY or e.size() < 2 or e.size() > 3 or not ItemDB.has_item(str(e[0])):
			continue
		var p := clampf(float(e[1]), 0.0, l.length)
		p = minf(p, last - spacing) if last != INF else p
		if p < 0.0:
			continue
		var w := mini(int(e[2]), ItemDB.get_max_durability(str(e[0]))) if e.size() == 3 else 0
		l.items.append([str(e[0]), p, w] if w > 0 else [str(e[0]), p])
		last = p


static func status_text(code: String) -> String:
	return L.t(str(STATUS_TEXT.get(code, code)))
