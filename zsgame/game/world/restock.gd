## 상자 다시 채움(열린 월드의 "Restock" 노드, 저장됨. 설정 data/world_events.json restock).
## - 큰 시설·지하철역·볼거리마다 "몇 번째로 찬 물건인가"(round)를 센다. 처음 뒤진 때부터 며칠이 지나고 플레이어가 멀리 있으면 하나 올린다.
## - 상자는 자기가 뒤져진 round만 저장한다(LootContainer.round_no). 장소의 round가 더 크면 다시 찬 것으로 본다 → 올라오지 않은 상자를 건드릴 필요가 없다.
## - 다시 찰 때 보안 창고와 버티기로 연 곳도 도로 잠긴다. 마을 집과 차는 다시 차지 않는다.
class_name Restock
extends Node

const PERSIST_KEY := "restock"
const GROUP := "restock"
const TICK := 2.0
const FRESH_COLOR := Color(0.55, 1.0, 0.6)

## 상자보다 먼저 불러온다
var persist_order := -20
## 장소 id -> {round, since(처음 뒤진 때, 일 단위. 아직 아니면 -1), open: {보안 창고 등급: true}}
var sites: Dictionary = {}
var _left := 0.0

static var _id_form: RegEx


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")


static func find(tree: SceneTree) -> Restock:
	return tree.get_first_node_in_group(GROUP) as Restock


static func cfg() -> Dictionary:
	return ExtraSites.cfg()["restock"]


## 상자 이름에서 장소 id. 다시 차지 않는 상자(마을 집, 차, 화물)는 "".
static func site_of(box_id: String) -> String:
	if _id_form == null:
		_id_form = RegEx.create_from_string("^([fpm]_[a-z0-9_]+?)_(?:[bu]\\d+_\\d+|box\\d+|\\d+)$")
	var m := _id_form.search(box_id)
	return m.get_string(1) if m != null else ""


static func rule(site: String) -> Dictionary:
	return cfg()["sites"].get(site.left(1), {})


func round_of(site: String) -> int:
	return int(sites.get(site, {}).get("round", 0))


func _site(site: String) -> Dictionary:
	return sites.get_or_add(site, {"round": 0, "since": -1.0, "open": {}})


## 이번에 찬 물건을 처음 건드렸다: 다음에 다시 찰 때까지 날을 센다.
func note_touched(site: String) -> void:
	if not site.is_empty() and float(_site(site)["since"]) < 0.0:
		_site(site)["since"] = FacilitySystem.now_days()


## round_no번째에 뒤진 상자가 그 뒤에 다시 찼는가. 늘 들어 있는 물건이 있는 상자는 꼭 찬다.
func is_refilled(box_id: String, kind: String, round_no: int) -> bool:
	var site := site_of(box_id)
	var now := round_of(site) if not site.is_empty() else 0
	if now <= round_no:
		return false
	if LootDB.has_always(kind):
		return true
	var roll := float(posmod(hash([box_id, now]), 10000)) / 10000.0
	return roll < float(rule(site).get("share", 1.0))


func _physics_process(delta: float) -> void:
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var spots := Players.spots()
	if spots.is_empty():
		return
	for site: String in sites:
		var since := float(sites[site]["since"])
		if since >= 0.0 and FacilitySystem.now_days() - since >= float(rule(site).get("days", INF)) and not _is_near(site, spots):
			refill(site)


## 누군가의 가까이에 이 장소의 상자가 있는가(눈앞에서 다시 차지 않게).
func _is_near(site: String, spots: PackedVector3Array) -> bool:
	for lc: LootContainer in get_tree().get_nodes_in_group("loot_containers"):
		if site_of(lc.node_id) == site and Players.gap(spots, lc.global_position) < float(cfg()["away"]):
			return true
	return false


func refill(site: String) -> void:
	var s := _site(site)
	s["round"] = int(s["round"]) + 1
	s["since"] = -1.0
	s["open"] = {}
	for lc: LootContainer in get_tree().get_nodes_in_group("loot_containers"):
		if site_of(lc.node_id) == site:
			lc.apply_restock()
	if not site.begins_with("f_"):
		return
	var fs := FacilitySystem.find(get_tree())
	if fs != null:
		fs.lock_again(site)
		var title := fs.name_of(site)
		if not title.is_empty():
			Players.tell_all(func(_p: Player) -> String: return L.t("무전: %s에 물자가 다시 들어왔습니다") % L.t(title))
	EventBus.vault_changed.emit(site)


## 다시 찬 뒤로 아직 손대지 않은 곳인가(지도 표시).
func is_fresh(site: String) -> bool:
	return round_of(site) > 0 and float(sites[site]["since"]) < 0.0


## 지도 표시: 다시 찬 큰 시설과, 찾은 적 있는 볼거리.
func map_markers(gen: TerrainGen, known: Dictionary) -> Array:
	var out: Array = []
	for f: Dictionary in gen.atlas.facilities() + gen.atlas.places().filter(func(p: Dictionary) -> bool: return known.get(p["id"], 0) == PlaceSystem.FOUND):
		if is_fresh(f["id"]):
			out.append({"pos": f["center"], "color": FRESH_COLOR, "size": 6.0, "glyph": "+"})
	return out


# ---------------------------------------------------------------- 보안 창고

func is_vault_open(site: String, tier: String) -> bool:
	return bool(sites.get(site, {}).get("open", {}).get(tier, false))


func open_vault(site: String, tier: String) -> void:
	_site(site)["open"][tier] = true
	note_touched(site)
	EventBus.vault_changed.emit(site)


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"sites": sites.duplicate(true)}


## 다시 차는 규칙이 생기기 전의 저장: 이미 뒤진 상자가 올라올 때 그 장소의 날을 세기 시작한다(LootContainer.load_state).
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	sites.clear()
	var s: Variant = d.get("sites")
	if s is Dictionary:
		for site: String in s:
			_read(site, s[site])
	EventBus.vault_changed.emit("")


func _read(site: String, d: Variant) -> void:
	if not d is Dictionary or rule(site).is_empty():
		return
	var e := _site(site)
	e["round"] = maxi(int(d.get("round", 0)), 0)
	e["since"] = float(d.get("since", -1.0))
	if d.get("open") is Dictionary:
		for tier: String in d["open"]:
			e["open"][tier] = bool(d["open"][tier])


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	return sites


func follow(site: String, d: Variant, _at: float) -> void:
	sites.erase(site)
	_read(site, d)
	EventBus.vault_changed.emit(site)
