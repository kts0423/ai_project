## 전진 기지(열린 월드의 "Outposts" 노드, 저장됨): 깃발을 세운 곳의 이름, 지도·나침반 표시, 둘레 정찰, 쓰러진 뒤 일어날 곳 고르기.
## - 깃발을 세우면 가까운 모르는 볼거리 하나를, 그 뒤로는 하루에 하나씩 알아내 지도에 "?"로 남긴다.
## - 잠자리(침대·천막)가 둘 이상 떨어져 있으면 쓰러졌을 때 어디서 일어날지 고를 수 있다.
class_name OutpostSystem
extends Node

const PERSIST_KEY := "outposts"
const GROUP := "outpost_system"
const FLAG := "outpost_flag"
const TICK := 2.0
const COLOR := Color(1.0, 0.62, 0.35)
const GLYPH := "▲"
## 이보다 가까우면 나침반에 표시하지 않는다(m)
const COMPASS_NEAR := 40.0
## 이 안의 잠자리는 한곳으로 본다(m)
const BED_GROUP := 40.0
const WAKE_MAX := 4
## 멈춘 기계로 알려 주는 상태
const STOPPED := ["no_power", "no_fuel", "no_input", "output_full", "no_ammo"]

## 깃발의 건축물 번호 -> 마지막으로 정찰한 날
var scouted: Dictionary = {}
var _left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")


static func find(tree: SceneTree) -> OutpostSystem:
	return tree.get_first_node_in_group(GROUP) as OutpostSystem


func _buildings() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


## 세운 차례대로.
func flags() -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	var bs := _buildings()
	if bs != null:
		for p: StructurePiece in bs.pieces.values():
			if p.type == FLAG:
				out.append(p)
	out.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return a.piece_id < b.piece_id)
	return out


func radius() -> float:
	return float(MachineDB.get_def(FLAG)["outpost"]["radius"])


## 지도 칸 이름을 붙인 이름("전진 기지 K7"). 지도가 없는 월드면 세운 차례.
func name_of(flag: StructurePiece) -> String:
	var cell := _cell(flag.global_position)
	return L.t("전진 기지 %s") % (cell if not cell.is_empty() else str(flags().find(flag) + 1))


func _cell(at: Vector3) -> String:
	var g := _gen()
	return MapView.cell_of(g, Vector2(at.x, at.z)) if g != null and g.island != null else ""


## 깃발 둘레의 살림: {beds, held, capacity, stopped(멈춘 기계 수)}
func info(flag: StructurePiece) -> Dictionary:
	var out := {"beds": 0, "held": 0, "capacity": 0, "stopped": 0}
	var fs := _factory()
	if fs == null:
		return out
	for m: FactorySim.Machine in fs.sim.machines.values():
		if m.pos.distance_to(flag.global_position) > radius():
			continue
		out["beds"] += int(m.def.has("bed"))
		if StorageNet.is_store(m):
			out["held"] += FactorySim._total(m.inputs)
			out["capacity"] += int(m.def["capacity"])
		elif m.enabled and STOPPED.has(m.status) and not _is_idle(m):
			out["stopped"] += 1
	return out


## 아무것도 넣지 않은 모닥불·화로는 멈춘 것이 아니라 안 쓰는 것이다.
static func _is_idle(m: FactorySim.Machine) -> bool:
	return m.def.has("station") and m.inputs.is_empty() and m.outputs.is_empty()


## "잠자리 · 보관 120/300 · 멈춘 기계 1"
func info_text(flag: StructurePiece) -> String:
	var d := info(flag)
	var out: PackedStringArray = [L.t("잠자리 있음") if d["beds"] > 0 else L.t("잠자리 없음")]
	if d["capacity"] > 0:
		out.append(L.t("보관 %d/%d") % [d["held"], d["capacity"]])
	if d["stopped"] > 0:
		out.append(L.t("멈춘 기계 %d") % d["stopped"])
	return " · ".join(out)


# ---------------------------------------------------------------- 정찰

func _physics_process(delta: float) -> void:
	_left -= delta
	if _left <= 0.0 and not Net.is_guest():
		_left = TICK
		update()


func update() -> void:
	var places := PlaceSystem.find(get_tree())
	var gen := _gen()
	var alive := {}
	for f in flags():
		alive[f.piece_id] = true
		if int(scouted.get(f.piece_id, -1)) >= WorldTime.day:
			continue
		scouted[f.piece_id] = WorldTime.day
		if places == null or gen == null or gen.atlas.places().is_empty():
			continue
		var found := places.reveal_near(gen, f.global_position, float(MachineDB.get_def(FLAG)["outpost"]["scout"]))
		if not found.is_empty():
			Players.tell_all(func(_p: Player) -> String: return L.t("%s: 가까운 볼거리 하나를 알아내 지도에 표시했습니다") % name_of(f))
	for id: int in scouted.keys():
		if not alive.has(id):
			scouted.erase(id)


# ---------------------------------------------------------------- 지도와 나침반

func map_markers() -> Array:
	var out: Array = []
	for f in flags():
		out.append({"pos": Vector2(f.global_position.x, f.global_position.z), "color": COLOR, "size": 7.0, "glyph": GLYPH, "label": name_of(f)})
	return out


func compass_marks(from: Vector2) -> Array:
	var out: Array = []
	for f in flags():
		var at := Vector2(f.global_position.x, f.global_position.z)
		if from.distance_to(at) > COMPASS_NEAR:
			out.append(PlaceSystem._mark(from, at, GLYPH, COLOR))
	return out


## 지도 창 아래에 적는 전진 기지들의 살림. 없으면 "".
func map_text() -> String:
	var out: PackedStringArray = []
	for f in flags():
		out.append("%s: %s" % [name_of(f), info_text(f)])
	return "\n".join(out)


# ---------------------------------------------------------------- 일어날 곳

## 쓰러진 뒤 고를 수 있는 잠자리들 [{id(건축물 번호), name, distance}]. 첫째가 마지막으로 잔 곳, 나머지는 가까운 차례.
## 가까이 모인 잠자리는 한곳으로 친다.
func wake_places(player: Player) -> Array:
	var bs := _buildings()
	var home := player.waking.home_bed_piece()
	if bs == null or home == null:
		return []
	var taken := {}
	var settlers := SettlerSystem.find(get_tree())
	for s: Settler in settlers.people if settlers != null else []:
		taken[s.bed_id] = true
	var here := player.global_position
	var beds: Array = bs.pieces.values().filter(func(p: StructurePiece) -> bool: return p.is_bed() and p != home and not taken.has(p.piece_id))
	beds.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return a.global_position.distance_squared_to(here) < b.global_position.distance_squared_to(here))
	var picked: Array = [home]
	for b: StructurePiece in beds:
		if picked.size() < WAKE_MAX and not picked.any(func(p: StructurePiece) -> bool: return p.global_position.distance_to(b.global_position) < BED_GROUP):
			picked.append(b)
	return picked.map(func(p: StructurePiece) -> Dictionary: return {"id": p.piece_id, "name": _bed_name(p), "distance": p.global_position.distance_to(here)})


func _bed_name(bed: StructurePiece) -> String:
	for f in flags():
		if f.global_position.distance_to(bed.global_position) <= radius():
			return name_of(f)
	var cell := _cell(bed.global_position)
	var what := MachineDB.machine_name(bed.type) if bed.is_camp() else L.t("기지")
	return "%s %s" % [what, cell] if not cell.is_empty() else what


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var d := {}
	for id: int in scouted:
		d[str(id)] = scouted[id]
	return {"scouted": d}


func reset_state() -> void:
	scouted.clear()


func load_state(d: Dictionary) -> void:
	scouted.clear()
	var s: Variant = d.get("scouted", {})
	if s is Dictionary:
		for id: String in s:
			scouted[int(id)] = int(s[id])
