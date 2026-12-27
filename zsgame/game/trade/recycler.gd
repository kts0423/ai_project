## 재활용기: E로 창을 열어 가진 물건을 골라 재료로 뜯는다. 시끄러워서 둘레의 좀비가 듣는다. 앞면은 +Z.
## 거래 창(ShopPanel)을 상점과 함께 쓴다: 내는 것 = 물건 하나, 받는 것 = 되찾는 재료(RecycleDB). 저장할 상태는 없다.
class_name Recycler
extends StaticBody3D

const SIZE := Vector3(1.9, 1.7, 1.2)
const YELLOW := Color(0.62, 0.47, 0.13)

## 되찾는 비율을 정하는 자리(recycle.json rates)
var place := "plant"
## 안전 거점의 것은 적대 상태면 멈춘다
var outpost := false
var _list: Array = []  # 창을 연 동안의 줄 [{give, get}]
var _drum: Node3D
var _spin := 0.0


func setup(spec: Dictionary) -> void:
	place = str(spec.get("rate", "plant"))
	outpost = place == "outpost"


func _ready() -> void:
	name = "Recycler"
	add_to_group("no_build")
	add_to_group(NetAsks.SITE_PARTS)
	collision_layer = 1 | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)
	_build_look()
	set_process(false)


func get_interaction_prompt() -> String:
	return L.t("[E] 사용: %s") % L.t("재활용기")


func interact(player: Node) -> void:
	GameCommands.people.request_talk(player, self)


## 창을 열 때: 가진 것 가운데 뜯을 수 있는 것을 줄로 세운다(닫을 때까지 줄은 그대로).
func open_for(inv: Inventory) -> void:
	_list = []
	for s: Variant in inv.slots:
		if s == null or _list.any(func(o: Dictionary) -> bool: return o["give"].has(s["id"])):
			continue
		var got := RecycleDB.yields(s["id"], place)
		if not got.is_empty():
			_list.append({"give": {s["id"]: 1}, "get": got})


func offers() -> Array:
	return _list


func trade(inv: Inventory, i: int) -> String:
	return recycle(inv, item_at(i))


## 창의 i번째 줄에서 내는 물건. 없으면 "".
func item_at(i: int) -> String:
	return _list[i]["give"].keys()[0] if i >= 0 and i < _list.size() else ""


## 가방의 item 하나를 뜯는다. 결과 문구("" = 성공).
func recycle(inv: Inventory, item: String) -> String:
	var got := RecycleDB.yields(item, place) if not item.is_empty() else {}
	if got.is_empty():
		return L.t("없는 교환")
	if inv.count_item(item) <= 0:
		return L.t("재료 부족")
	var before := inv.to_dict()
	inv.remove_item(item, 1)
	for m: String in got:
		if inv.add_item(m, int(got[m])) > 0:
			inv.from_dict(before)
			return L.t("가방이 가득 참")
	_spin = 1.6
	set_process(true)
	if is_inside_tree():
		Net.world.sound("recycler", global_position + Vector3.UP)
		if not outpost:
			EventBus.noise_emitted.emit(global_position, float(RecycleDB.cfg()["noise"]))
	return ""


func panel_info(inv: Inventory) -> Dictionary:
	var rows: Array = []
	for o: Dictionary in _list:
		var n := inv.count_item(o["give"].keys()[0]) if inv != null else 0
		rows.append({"give": o["give"], "get": o["get"], "left": n, "ok": n > 0, "why": "" if n > 0 else L.t("재료 부족"), "stock_text": L.t("%d개 있음") % n})
	var note := L.t("물건을 뜯어 든 재료의 %d%%를 되찾습니다. 소리가 큽니다") % roundi(RecycleDB.rate(place) * 100.0)
	if rows.is_empty():
		note += "\n" + L.t("뜯을 만한 물건이 없습니다")
	return {"title": L.t("재활용기"), "note": note, "actions": rows, "hint": "클릭/Enter: 하나 뜯기 · Shift와 함께: 5개"}


func _process(delta: float) -> void:
	_spin -= delta
	_drum.rotate_x(delta * 9.0)
	if _spin <= 0.0:
		set_process(false)


func _build_look() -> void:
	var paint := SurfaceMaterials.coated("paint", YELLOW, 0.2, 0.6)
	var steel := SurfaceMaterials.coated("paint", Color(0.4, 0.41, 0.41), 0.5, 0.5)
	var dark := SurfaceMaterials.coated("paint", Color(0.1, 0.1, 0.11), 0.2, 0.7)
	for e: Array in [
		[Vector3(1.9, 0.9, 1.1), Vector3(0, 0.57, 0), paint], [Vector3(1.94, 0.12, 1.16), Vector3(0, 0.06, 0), dark],
		[Vector3(1.94, 0.06, 1.14), Vector3(0, 1.03, 0), steel],
		[Vector3(0.62, 0.42, 0.03), Vector3(-0.52, 0.5, 0.56), dark], [Vector3(0.62, 0.42, 0.03), Vector3(0.24, 0.5, 0.56), dark],
		[Vector3(0.26, 0.5, 0.05), Vector3(0.78, 0.62, 0.56), steel],
		[Vector3(0.1, 0.5, 1.0), Vector3(-0.9, 1.3, 0), steel], [Vector3(0.1, 0.5, 1.0), Vector3(0.9, 1.3, 0), steel],
	]:
		add_child(FacilityNodes.box_mesh(e[0], e[1], e[2]))
	for z: float in [-1.0, 1.0]:  # 비스듬한 투입구
		add_child(FacilityNodes.box_mesh(Vector3(1.9, 0.62, 0.05), Vector3(0, 1.32, z * 0.5), paint, Basis(Vector3.RIGHT, z * 0.42)))
	add_child(FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.05), Vector3(0.78, 0.76, 0.58), FacilityNodes.lamp_material(Color(0.95, 0.2, 0.1), 1.2)))
	add_child(FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.05), Vector3(0.78, 0.6, 0.58), FacilityNodes.lamp_material(Color(0.2, 0.9, 0.3), 1.2)))
	_drum = Node3D.new()
	_drum.position = Vector3(0, 1.12, 0)
	add_child(_drum)
	for k in 7:  # 이빨 달린 분쇄 축
		var b := Basis(Vector3.RIGHT, k * 0.9)
		_drum.add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.44, 0.14), Vector3(-0.72 + k * 0.24, 0, 0), dark, b))
		_drum.add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.14, 0.44), Vector3(-0.72 + k * 0.24, 0, 0), dark, b))
