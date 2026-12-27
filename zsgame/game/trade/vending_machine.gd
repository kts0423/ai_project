## 안전 거점의 자판기: E로 거래 창을 연다. 유리 안에 파는 물건이 아이콘으로 보이고, 위 간판이 늘 켜져 있다.
## 남은 수량은 상인과 같은 저장소(SurvivorRegistry)에 둔다. 앞면은 +Z.
class_name VendingMachine
extends StaticBody3D

const GROUP := "vending_machines"
const SIZE := Vector3(1.3, 2.1, 0.86)
const VIEW := 70.0
const COLUMNS := 3
const DARK := Color(0.1, 0.11, 0.12)
## 간판·아이콘 앞으로 띄우는 거리(겹친 면이 깜빡이지 않게)
const EPS := 0.004

var shop := ""
var key := ""
## 적대 상태면 멈추는 거점 기계
var outpost := true
var counter := TradeCounter.new()
var state: Dictionary:
	get: return counter.state

var _sign: Label3D
static var _icon_mats: Dictionary = {}


func setup(spec: Dictionary) -> void:
	shop = str(spec["shop"])
	key = "%s_%s" % [spec.get("key", "vending"), shop]


func _ready() -> void:
	name = "Vending_%s" % shop
	add_to_group(GROUP)
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)
	_build_look()
	Settings.language_changed.connect(_retitle)
	reload_state()


func reload_state() -> void:
	counter.attach(key, offers(), get_tree().get_first_node_in_group(SurvivorRegistry.GROUP) as SurvivorRegistry)


func offers() -> Array:
	return ShopDB.get_shop(shop).get("offers", [])


func display_name() -> String:
	return L.t(str(ShopDB.get_shop(shop).get("name", shop)))


func get_interaction_prompt() -> String:
	return L.t("[E] 사용: %s") % display_name()


func interact(player: Node) -> void:
	GameCommands.people.request_talk(player, self)


func on_talk(_who: Player = null) -> void:
	counter.restock_if_new_day()


func stock_left(i: int) -> int:
	return counter.left(i)


func trade(inv: Inventory, i: int) -> String:
	var why := counter.trade(inv, i)
	if why == "":
		Net.world.sound("vend_drop", global_position + Vector3.UP * 0.5)
	return why


func panel_info(inv: Inventory) -> Dictionary:
	counter.restock_if_new_day()
	return {"title": display_name(), "note": "", "actions": counter.rows(inv)}


func on_attacked_by(who: Player) -> void:
	var z := SafeZone.find(get_tree())
	if outpost and z != null:
		z.offend(who)


# ---------------------------------------------------------------- 모습

func _build_look() -> void:
	var color := Color.from_string(str(ShopDB.get_shop(shop).get("color", "#808080")), Color.GRAY)
	var paint := SurfaceMaterials.coated("paint", color.lerp(Color(0.32, 0.32, 0.31), 0.45).darkened(0.25), 0.2, 0.55)
	var steel := SurfaceMaterials.coated("paint", Color(0.42, 0.44, 0.45), 0.5, 0.5)
	var dark := SurfaceMaterials.coated("paint", DARK, 0.1, 0.7)
	var w := SIZE.x
	var h := SIZE.y
	var zf := SIZE.z * 0.5
	# 몸통: 진열창 자리를 비우려고 뒤판과 테두리로 나눈다
	var win := Rect2(-w * 0.5 + 0.08, 0.72, 0.84, 1.02)  # 진열창(x, y, 너비, 높이)
	_part(Vector3(w, h - 0.12, SIZE.z - 0.2), Vector3(0, h * 0.5 + 0.06, -0.1), paint)
	_part(Vector3(w, 0.12, SIZE.z - 0.08), Vector3(0, 0.06, -0.02), dark)
	_part(Vector3(w, win.position.y - 0.12, 0.2), Vector3(0, (win.position.y + 0.12) * 0.5, zf - 0.1), paint)
	_part(Vector3(w, h - win.end.y, 0.2), Vector3(0, (h + win.end.y) * 0.5, zf - 0.1), paint)
	_part(Vector3(0.08, win.size.y, 0.2), Vector3(win.position.x - 0.04, win.get_center().y, zf - 0.1), paint)
	var side := w * 0.5 - win.end.x
	_part(Vector3(side, win.size.y, 0.2), Vector3(win.end.x + side * 0.5, win.get_center().y, zf - 0.1), paint)
	# 진열창 안: 어두운 뒤판, 선반, 물건 아이콘, 유리
	var back := zf - 0.2 + EPS
	_part(Vector3(win.size.x, win.size.y, 0.004), Vector3(win.get_center().x, win.get_center().y, back), _glow(Color(0.17, 0.19, 0.21), 0.35))
	var list := offers()
	var lines := ceili(list.size() / float(COLUMNS))
	var cell := Vector2(win.size.x / COLUMNS, win.size.y / lines)
	var px := minf(cell.x, cell.y - 0.06) * 0.86
	for i in list.size():
		var at := Vector2(win.position.x + (i % COLUMNS + 0.5) * cell.x, win.end.y - (i / COLUMNS + 0.5) * cell.y)
		var item := str((list[i]["get"] as Dictionary).keys()[0])
		var q := MeshInstance3D.new()
		var quad := QuadMesh.new()
		quad.size = Vector2(px, px)
		q.mesh = quad
		q.material_override = _icon_material(item)
		q.position = Vector3(at.x, at.y + 0.02, zf - 0.1)
		_add(q, 26.0)
	for r in lines:
		_part(Vector3(win.size.x, 0.02, 0.17), Vector3(win.get_center().x, win.end.y - (r + 1) * cell.y + 0.012, zf - 0.1), steel, 26.0)
	var glass := MeshInstance3D.new()
	var gm := QuadMesh.new()
	gm.size = win.size
	glass.mesh = gm
	glass.material_override = _glass()
	glass.position = Vector3(win.get_center().x, win.get_center().y, zf - 0.02)
	_add(glass, 26.0)
	# 오른쪽: 화면, 번호판, 고철 넣는 곳
	var x := win.end.x + side * 0.5
	_part(Vector3(0.24, 0.12, 0.02), Vector3(x, 1.6, zf + 0.01), _glow(Color(0.35, 0.75, 0.5), 1.2), 26.0)
	_part(Vector3(0.22, 0.27, 0.02), Vector3(x, 1.34, zf + 0.01), dark, 26.0)
	for i in 9:
		_part(Vector3(0.045, 0.045, 0.012), Vector3(x + (i % 3 - 1) * 0.065, 1.41 - (i / 3) * 0.07, zf + 0.026), steel, 14.0)
	_part(Vector3(0.24, 0.16, 0.05), Vector3(x, 0.98, zf + 0.02), steel, 26.0)
	_part(Vector3(0.16, 0.035, 0.056), Vector3(x, 1.0, zf + 0.022), dark, 26.0)
	# 꺼내는 곳
	_part(Vector3(0.84, 0.26, 0.03), Vector3(win.get_center().x, 0.42, zf + 0.012), steel)
	_part(Vector3(0.76, 0.18, 0.036), Vector3(win.get_center().x, 0.42, zf + 0.014), dark)
	# 위 간판
	_part(Vector3(w - 0.1, 0.24, 0.05), Vector3(0, h - 0.16, zf + 0.02), _glow(color.darkened(0.35), 0.7))
	_sign = Label3D.new()
	_sign.font_size = 64
	_sign.pixel_size = 0.17 / 64.0
	_sign.outline_size = 10
	_sign.modulate = Color(1, 0.98, 0.9)
	_sign.outline_modulate = Color(0, 0, 0, 0.55)
	_sign.double_sided = false
	_sign.position = Vector3(0, h - 0.16, zf + 0.05)
	_sign.visibility_range_end = 40.0
	add_child(_sign)
	_retitle()


func _retitle() -> void:
	_sign.text = L.t(str(ShopDB.get_shop(shop).get("sign", "")))


func _part(size: Vector3, pos: Vector3, mat: Material, view := VIEW) -> void:
	_add(FacilityNodes.box_mesh(size, pos, mat), view)


func _add(mi: MeshInstance3D, view: float) -> void:
	mi.visibility_range_end = view
	if view < VIEW:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


static func _glow(c: Color, energy: float) -> StandardMaterial3D:
	return FacilityNodes.lamp_material(c, energy)


static func _icon_material(item: String) -> StandardMaterial3D:
	if not _icon_mats.has(item):
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.4
		m.albedo_texture = ItemDB.get_icon(item)
		m.albedo_color = Color(0.8, 0.8, 0.8)
		_icon_mats[item] = m
	return _icon_mats[item]


static var _glass_mat: StandardMaterial3D


static func _glass() -> StandardMaterial3D:
	if _glass_mat == null:
		_glass_mat = StandardMaterial3D.new()
		_glass_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		_glass_mat.albedo_color = Color(0.7, 0.82, 0.85, 0.1)
		_glass_mat.roughness = 0.08
		_glass_mat.metallic_specular = 0.7
	return _glass_mat
