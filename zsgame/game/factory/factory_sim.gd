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
	"sharing": "순서대로 나눔", "short": "모자라서 뒤 순위를 줄임", "growing": "자라는 중", "thirsty": "물 부족", "no_seed": "씨앗 없음",
	"dim": "빛이 모자라 더디게 자람", "chilly": "추워서 더디게 자람", "spraying": "물 뿌리는 중", "no_water": "물 없음", "no_garden": "닿는 텃밭 없음", "rotting": "삭히는 중", "": "",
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
	var rain_share := 1.0  # 비가 이 자리에 내리는 몫(눈 지대는 눈이라 절반, 마른 땅은 0)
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
	## 텃밭: 심은 작물, 심은 자리 수, 거름을 주었는가, 추운 산인가(FactorySystem이 정함), 식물 전등 빛(자라는 빠르기). 다음에 심을 작물은 recipe
	var crop := ""
	var sown := 0
	var fed := false
	var chilly := false
	var lit := 0.0
	## 식물 전등·물뿌리개: 닿는 텃밭(Garden.link)
	var serves: Array[Machine] = []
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
## 식물 전등과 물뿌리개
var farm_tools: Array[Machine] = []
## 전선으로 그릴 연결 [a_id, b_id]
var power_edges: Array = []
var next_link_id := 1
var speed := 1.5
var spacing := 0.5
var topology_dirty := true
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
	topology_dirty = true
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
		trim_wear(m, item)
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
	topology_dirty = true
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
	return m.def.has("produce") or m.def.has("station") or m.def.has("capacity") or m.def.has("rain") or m.def.has("garden") or m.def.has("compost") or m.def.has("sorter")


## 컨베이어로 넣을 수 있는 기계(보관함·발전기·포탑·제작기·텃밭).
func can_receive(m: Machine) -> bool:
	return m.def.has("sorter") or m.def.has("capacity") or m.def.has("fuel") or m.def.has("ammo") or m.def.has("station") or m.def.has("garden") or m.def.has("compost") or m.def.has("sprinkler")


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
		return Garden.accepts(m, item)
	if m.def.has("compost"):
		return (m.def["compost"]["points"] as Dictionary).has(item)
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
		trim_wear(m, item)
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
	trim_wear(m, item)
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
		var w := pop_wear(m, item)
		if w < 0:
			break
		last_taken_wear.append(w)
	trim_wear(m, item)
	return got


## 내구도 기록 하나를 꺼낸다(없으면 -1).
func pop_wear(m: Machine, item: String) -> int:
	var arr: Array = m.wear.get(item, [])
	if arr.is_empty():
		return -1
	var w := int(arr.pop_back())
	if arr.is_empty():
		m.wear.erase(item)
	return w


## 제작 재료로 쓰여 줄어든 물건의 내구도 기록을 개수에 맞춰 버린다(오래된 것부터).
func trim_wear(m: Machine, item: String) -> void:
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
	if m.def.has("garden"):  # 다음에 심을 작물
		if CropDB.has(recipe_id):
			m.recipe = recipe_id
		return CropDB.has(recipe_id)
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
	topology_dirty = true


func network_of(m: Machine) -> Network:
	if topology_dirty:
		PowerGrid.rebuild_networks(self)
	return networks[m.network] if m.network >= 0 and m.network < networks.size() else null


# --- 계산 한 번 ---

## dt초 진행. solar = 햇빛 세기(0~1), rain = 비 세기(0 = 안 옴, 비 1, 폭풍 1.6), wind = 바람 세기(0~1).
func tick(dt: float, solar := 1.0, rain := 0.0, wind := 0.0) -> void:
	if dt <= 0.0:
		return
	if topology_dirty:
		PowerGrid.rebuild_networks(self)
	if not ruled.is_empty() or not cut_ids.is_empty():
		PowerControl.update(self)
	Garden.before_power(self)
	PowerGrid.update_power(self, dt, solar, wind)
	Garden.after_power(self, dt)
	for m: Machine in machines.values():
		_run_machine(m, dt, solar, rain)
	for id in cut_ids:
		if machines[id].cut and machines[id].enabled:
			machines[id].status = "cut"
	for l: Link in links.values():
		BeltFlow.run_link(self, l, dt)


## 섬 전력망에 전기가 들어오는지(발전소가 도는지). FactorySystem이 적는다.
var grid_on := false


func charge_ratio(m: Machine) -> float:
	return clampf(m.charge / float(m.def["battery"]["capacity"]), 0.0, 1.0) if m.def.has("battery") else 0.0


func burn(m: Machine, amount: float) -> void:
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


func produce_room(m: Machine) -> bool:
	var cap := int(m.def.get("buffer", DEFAULT_BUFFER))
	var made := yield_of(m)
	for item: String in made:
		if int(m.outputs.get(item, 0)) + int(made[item]) > cap:
			return false
	return true


func can_start(m: Machine) -> bool:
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
		burn(m, dt)
	m.power = 1.0 if (m.on and m.fuel_left > 0.0) else 0.0
	_run_crafter(m, dt)
	if m.on and m.power <= 0.0 and m.status in ["no_power", "no_input"]:
		m.status = "no_fuel"


func _run_machine(m: Machine, dt: float, _solar: float, rain := 0.0) -> void:
	if is_burner(m):
		_run_burner(m, dt)
	elif m.def.has("rain"):
		_run_collector(m, dt, rain * m.rain_share)
	elif m.def.has("garden"):
		Garden.run(m, dt, rain * m.rain_share)
	elif m.def.has("compost"):
		Garden.run_compost(m, dt)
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
		m.status = "off" if not m.on else power_status(m)
	elif m.def.has("sensor"):
		m.status = _guard_status(m, "detected" if m.wanted else "watching")
	elif m.def.has("fence"):
		m.status = _guard_status(m, "live") if m.wanted or not m.on else "armed"
	elif m.def.has("alarm"):
		m.status = _guard_status(m, "ringing") if m.wanted or not m.on else ("armed" if m.linked else "no_sensor")
	elif m.def.has("light"):
		if not m.def.has("power_in"):  # 촛불
			m.power = 1.0
		m.status = "off" if not m.on else ("standby" if not m.wanted else power_status(m))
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
		return Garden.grow_sec(m)
	if m.def.has("compost"):
		return float(m.def["compost"]["sec"])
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


static func power_status(m: Machine) -> String:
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
	if not produce_room(m):
		m.status = "output_full"
		return
	if needs_site(m) and m.site <= 0.0:
		m.status = "no_tree" if m.def.has("trees") else ("no_ore" if m.def.has("vein") else "no_river")
		return
	m.status = power_status(m)
	if m.power <= 0.0:
		return
	var cycle := float(m.def["cycle"])
	m.progress += dt * m.power * (m.site if needs_site(m) else 1.0)
	while m.progress >= cycle and produce_room(m):
		m.progress -= cycle
		_merge(m.outputs, yield_of(m))
		m.cycles += 1
		var every := int(m.def.get("bonus_every", 0))
		if every > 0 and m.cycles % every == 0:
			_merge(m.outputs, m.def.get("bonus", {}))
	if not produce_room(m):
		m.progress = minf(m.progress, cycle)


func _run_crafter(m: Machine, dt: float) -> void:
	if not m.on:
		m.status = "off"
		return
	if not m.job:
		if not can_start(m):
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
	m.status = power_status(m)
	if m.power <= 0.0:
		return
	m.progress += dt * m.power * float(m.def.get("craft_speed", 1.0))
	var t := CraftingDB.recipe_time(m.recipe)
	if m.progress >= t:
		_merge(m.outputs, CraftingDB.get_recipe(m.recipe)["outputs"])
		m.job = false
		m.progress = 0.0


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


static func status_text(code: String) -> String:
	return L.t(str(STATUS_TEXT.get(code, code)))
