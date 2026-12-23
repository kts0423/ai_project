## 건축 부품 정의(data/structures.json): 이름·종류(class)·등급별 재료와 내구도·메뉴 순서.
## 모양과 연결 지점은 PieceShapes, 겉모습은 PieceLook.
extends Node

const DEFAULT_PATH := "res://data/structures.json"
const G := PieceShapes.G
const H := PieceShapes.H
const DOOR_W := PieceShapes.DOOR_W
## 등급을 따로 정하지 않고 바로 놓을 때(도구·시험) 쓰는 등급. 플레이어가 놓는 것은 항상 첫 등급.
const DEFAULT_TIER := "wood"
const CONVEYOR := "conveyor"

var pieces: Dictionary = {}
var tiers: Dictionary = {}
var tier_order: Array = []
var menu: Array = []
## 기계 메뉴(자동화). "conveyor"는 부품이 아니라 기계 사이 연결 도구.
var machine_menu: Array = []
## 기계 가운데 살림살이(작업대·보관함·침대·조리·물·텃밭·가구). 설계도에서 따로 보여 준다.
var home_menu: Array = []
## 외곽 담·대문·철조망과 간판·액자.
var outer_menu: Array = []
var refund_ratio := 0.5
var repair_cost_ratio := 0.5
var load_errors: PackedStringArray = []


func _ready() -> void:
	if pieces.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(d: Dictionary) -> bool:
	pieces.clear()
	tiers.clear()
	load_errors = []
	tier_order = d.get("tier_order", [])
	refund_ratio = float(d.get("refund_ratio", 0.5))
	repair_cost_ratio = float(d.get("repair_cost_ratio", 0.5))
	for t: String in d.get("tiers", {}):
		var td: Dictionary = d["tiers"][t]
		tiers[t] = {"name": str(td.get("name", t)), "hp_mult": float(td.get("hp_mult", 1.0)), "color": Color.from_string(str(td.get("color", "#888888")), Color.GRAY), "surface": str(td.get("surface", "")), "trim": str(td.get("trim", td.get("surface", "")))}
	for t: Variant in tier_order:
		if not tiers.has(t):
			load_errors.append("tier_order에 정의 없는 등급 %s" % t)
	for id: String in d.get("pieces", {}):
		var p: Dictionary = d["pieces"][id]
		var cost: Dictionary = p.get("cost", {})
		var ok := not cost.is_empty() and float(p.get("base_hp", 0)) > 0.0
		if str(p.get("class", "")) == "machine" and not MachineDB.has_machine(id):
			load_errors.append("%s: machines.json에 정의 없음" % id)
			ok = false
		for t: String in cost:
			if not tiers.has(t):
				load_errors.append("%s: 없는 등급 %s" % [id, t])
				ok = false
			for item: String in cost[t]:
				if not ItemDB.has_item(item) or int(cost[t][item]) <= 0:
					load_errors.append("%s: 잘못된 재료 %s" % [id, item])
					ok = false
		if not ok:
			load_errors.append("잘못된 부품: %s" % id)
			continue
		pieces[id] = p
	menu = []
	for id: Variant in d.get("menu", []):
		if pieces.has(id):
			menu.append(id)
	outer_menu = d.get("outer_menu", []).filter(func(id: Variant) -> bool: return pieces.has(id))
	machine_menu = []
	for id: Variant in d.get("machine_menu", []):
		if pieces.has(id) or (id == CONVEYOR and not MachineDB.conveyor.is_empty()):
			machine_menu.append(id)
	home_menu = []
	for id: Variant in d.get("home_menu", []):
		if machine_menu.has(id):
			home_menu.append(id)
		else:
			load_errors.append("home_menu: 기계 메뉴에 없는 %s" % id)
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


## 설계도의 네 목록: 건축 부품, 살림, 나머지 기계, 외곽과 간판.
func menus() -> Array:
	return [menu, home_menu, machine_menu.filter(func(id: String) -> bool: return not home_menu.has(id)), outer_menu]


func has_piece(type: String) -> bool:
	return pieces.has(type)


func piece_name(type: String) -> String:
	if type == CONVEYOR:
		return L.t(str(MachineDB.conveyor.get("name", "컨베이어")))
	if piece_class(type) == "machine":
		return MachineDB.machine_name(type)
	return L.t(str(pieces.get(type, {}).get("name", type)))


## 원형 메뉴에 보이는 한 줄 설명.
func piece_desc(type: String) -> String:
	if type == CONVEYOR:
		return L.t(str(MachineDB.conveyor.get("desc", "")))
	var d: Dictionary = MachineDB.get_def(type) if piece_class(type) == "machine" else pieces.get(type, {})
	var text := L.t(str(d["desc"])) if d.has("desc") else ""
	return text + (L.t(" · 아늑함 +%d") % int(d["comfort"]) if d.has("comfort") else "")


func piece_class(type: String) -> String:
	return str(pieces.get(type, {}).get("class", ""))


func piece_def(type: String) -> Dictionary:
	return pieces.get(type, {})


func tier_name(tier: String) -> String:
	return L.t(str(tiers.get(tier, {}).get("name", tier)))


func tier_color(tier: String) -> Color:
	return tiers.get(tier, {}).get("color", Color.GRAY)


## 등급의 텍스처 표면 이름(data/materials.json). 없으면 "".
func tier_surface(tier: String) -> String:
	return str(tiers.get(tier, {}).get("surface", ""))


## 테두리·장식 표면 이름.
func tier_trim(tier: String) -> String:
	return str(tiers.get(tier, {}).get("trim", ""))


## 이 부품이 가질 수 있는 등급(낮은 것부터).
func tiers_for(type: String) -> Array:
	var out: Array = []
	var cost: Dictionary = pieces.get(type, {}).get("cost", {})
	for t: Variant in tier_order:
		if cost.has(t):
			out.append(t)
	return out


func first_tier(type: String) -> String:
	var ts := tiers_for(type)
	return ts[0] if not ts.is_empty() else ""


func default_tier(type: String) -> String:
	return DEFAULT_TIER if tiers_for(type).has(DEFAULT_TIER) else first_tier(type)


## 지금보다 높은 등급들(낮은 것부터). 망치 메뉴는 이 가운데 아무 등급이나 바로 고를 수 있다.
func higher_tiers(type: String, tier: String) -> Array:
	var ts := tiers_for(type)
	return ts.slice(ts.find(tier) + 1)


func next_tier(type: String, tier: String) -> String:
	var ts := tiers_for(type)
	var i := ts.find(tier)
	return ts[i + 1] if i >= 0 and i + 1 < ts.size() else ""


func cost(type: String, tier: String) -> Dictionary:
	var c: Dictionary = pieces.get(type, {}).get("cost", {}).get(tier, {})
	var out := {}
	for k: String in c:
		out[k] = int(c[k])
	return out


func max_hp(type: String, tier: String) -> float:
	return float(pieces.get(type, {}).get("base_hp", 100)) * float(tiers.get(tier, {}).get("hp_mult", 1.0))


static func cost_text(c: Dictionary) -> String:
	var parts: PackedStringArray = []
	for k: String in c:
		parts.append("%s %d" % [ItemDB.get_display_name(k), int(c[k])])
	return ", ".join(parts)


## 부품의 충돌 덩어리들(PieceShapes.solids 형식).
func solids(type: String, depth := 1.0, sides := 0, tier := "wood") -> Array:
	return machine_solids(type) if piece_class(type) == "machine" else PieceShapes.solids(type, depth, sides, tier)


## 기계 충돌 상자(기준점 = 바닥 가운데).
func machine_solids(type: String) -> Array:
	var sz := MachineDB.size_of(type)
	if type == "solar_panel":
		return [PieceShapes.box(Vector3(0.25, sz.y - 0.15, 0.25), Vector3(0, (sz.y - 0.15) * 0.5, 0)),
			PieceShapes.box(Vector3(sz.x, 0.12, sz.z), Vector3(0, sz.y - 0.06, 0))]
	if type == "grow_lamp":  # 텃밭 위에 걸치는 두 기둥과 갓
		return [PieceShapes.box(Vector3(0.08, sz.y, 0.12), Vector3(-1.6, sz.y * 0.5, 0)), PieceShapes.box(Vector3(0.08, sz.y, 0.12), Vector3(1.6, sz.y * 0.5, 0)),
			PieceShapes.box(Vector3(3.2, 0.26, 0.42), Vector3(0, sz.y - 0.13, 0))]
	return [PieceShapes.box(sz, Vector3(0, sz.y * 0.5, 0))]


## 겹침 검사용 덩어리(이웃 부품과 맞닿는 면은 피하도록 조금 줄임).
func query_solids(type: String) -> Array:
	if piece_class(type) == "machine":
		# 아래 0.45m는 비움(바닥·완만한 경사와 닿지 않게)
		var sz := MachineDB.size_of(type)
		if bool(MachineDB.get_def(type).get("flat", false)):  # 까는 것: 바닥에 바로 붙은 얇은 판
			return [PieceShapes.box(Vector3(sz.x - 0.1, 0.02, sz.z - 0.1), Vector3(0, 0.02, 0))]
		if type == "grow_lamp":  # 기둥은 벽에 바짝 붙여도 된다
			return [PieceShapes.box(Vector3(2.8, 0.2, 0.36), Vector3(0, sz.y - 0.13, 0))]
		var h := maxf(sz.y - 0.5, 0.2)
		return [PieceShapes.box(Vector3(maxf(sz.x - 0.1, 0.2), h, maxf(sz.z - 0.1, 0.2)), Vector3(0, 0.45 + h * 0.5, 0))]
	return PieceShapes.query_solids(type, piece_class(type))


## type 부품에 child 부품을 붙일 수 있는 자리들(PieceShapes.sockets 형식).
func sockets(type: String, child: String) -> Array:
	return PieceShapes.sockets(type, piece_class(type), child, piece_class(child))


## 지형(또는 건물이 아닌 바닥) 위에 자유롭게 놓을 수 있는 부품.
func is_free_placeable(type: String) -> bool:
	return piece_class(type) in ["foundation", "spikes", "machine", "outer"]


## 다른 부품의 지지 없이 서는 부품(땅에 박힘).
func is_grounded(type: String) -> bool:
	return piece_class(type) in ["foundation", "spikes", "outer"]
