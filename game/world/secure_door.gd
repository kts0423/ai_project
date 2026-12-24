## 보안 창고의 두 쪽 미닫이문과 카드 단말기. 등급에 맞는 카드 한 장을 쓰면 열리고, 그 시설의 물자가 다시 찰 때(Restock) 도로 잠긴다.
## 시설의 보안 장치가 멈춘 동안(SiteEvents blackout)에는 카드 없이 열리고, 안쪽에서는 언제나 그냥 열린다.
class_name SecureDoor
extends StaticBody3D

const GROUP := "secure_doors"
const OPEN_SEC := 1.6
const LEAF := 1.18
const HEIGHT := 2.17
const SLIDE := 1.17
const READER_X := 1.72
## 문 앞에 누가 있으면 닫지 않는 거리
const HOLD := 7.0

var facility := ""
var tier := "guard"
var open := 0.0
## 안에서 열었다: 나갈 때까지 열어 둔다
var _let_out := false
var _left: MeshInstance3D
var _right: MeshInstance3D
var _lamp: MeshInstance3D
var _shape := CollisionShape3D.new()
var _check := 0.0

static var _bands: Dictionary = {}


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	tier = str(spec.get("tier", tier))


static func tier_cfg(t: String) -> Dictionary:
	return ExtraSites.cfg()["secure"][t]


func _ready() -> void:
	name = "SecureDoor"
	add_to_group(GROUP)
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 0
	var b := BoxShape3D.new()
	b.size = Vector3(LEAF * 2.0 + 0.1, HEIGHT, 0.18)
	_shape.shape = b
	_shape.position.y = HEIGHT * 0.5
	add_child(_shape)
	_left = _leaf(-1.0)
	_right = _leaf(1.0)
	var out_z := 0.11 + FacilityShapes.T
	var reader := MeshInstance3D.new()
	reader.mesh = load(ModelLibrary.MESH_PATH % "drop/card_reader")
	reader.position = Vector3(READER_X, 0.0, out_z)
	reader.visibility_range_end = 60.0
	_paint(reader)
	add_child(reader)
	var rs := CollisionShape3D.new()
	var rb := BoxShape3D.new()
	rb.size = Vector3(0.4, 0.9, 0.2)
	rs.shape = rb
	rs.position = Vector3(READER_X, 1.35, out_z + 0.06)
	add_child(rs)
	_lamp = FacilityNodes.box_mesh(Vector3(0.05, 0.05, 0.03), Vector3(READER_X + 0.075, 1.5, out_z + 0.085), null)
	add_child(_lamp)
	EventBus.vault_changed.connect(_on_changed)
	open = 1.0 if is_unlocked() else 0.0
	set_physics_process(open > 0.0)
	_apply()


func _leaf(side: float) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	m.mesh = load(ModelLibrary.MESH_PATH % "drop/card_door_leaf")
	m.position.x = side * LEAF * 0.5
	m.visibility_range_end = 90.0
	_paint(m)
	add_child(m)
	return m


## 등급 띠의 색을 이 문의 것으로 바꾼다.
func _paint(m: MeshInstance3D) -> void:
	for i in m.mesh.get_surface_count():
		var mat := m.mesh.surface_get_material(i)
		if mat != null and mat.resource_path.ends_with("tier.tres"):
			if not _bands.has(tier):
				var c: StandardMaterial3D = mat.duplicate()
				c.albedo_color = Color.from_string(str(tier_cfg(tier)["color"]), Color.ORANGE)
				_bands[tier] = c
			m.set_surface_override_material(i, _bands[tier])


## 카드로 열었거나, 보안 장치가 멈췄거나, 안에서 열었는가.
func is_unlocked() -> bool:
	if _let_out:
		return true
	if not is_inside_tree():
		return false
	var rs := Restock.find(get_tree())
	if rs != null and rs.is_vault_open(facility, tier):
		return true
	var ev := SiteEvents.find(get_tree())
	return ev != null and ev.is_blackout(facility)


func _on_changed(id: String) -> void:
	if id != facility and not id.is_empty():
		return
	if is_unlocked() and open <= 0.0 and is_inside_tree():
		Sfx.play("secure_door", global_position + Vector3.UP * 1.2)
	set_physics_process(true)


func let_out() -> void:
	_let_out = true
	_on_changed(facility)


func _physics_process(delta: float) -> void:
	var want := is_unlocked()
	if want:
		open = minf(open + delta / OPEN_SEC, 1.0)
		if _let_out and open >= 1.0:
			_check -= delta
			if _check <= 0.0:
				_check = 1.0
				_let_out = _player_near()
		elif open >= 1.0:
			set_physics_process(false)
	elif open >= 1.0 and _player_near():
		return
	else:
		if open >= 1.0:
			Sfx.play("secure_door", global_position + Vector3.UP * 1.2)
		open = maxf(open - delta / OPEN_SEC, 0.0)
		if open <= 0.0:
			set_physics_process(false)
	_apply()


func _player_near() -> bool:
	var pl := get_tree().get_first_node_in_group("player") as Node3D
	return pl != null and pl.global_position.distance_to(global_position) < HOLD


func _apply() -> void:
	var slide := smoothstep(0.0, 1.0, open) * SLIDE
	_left.position.x = -LEAF * 0.5 - slide
	_right.position.x = LEAF * 0.5 + slide
	_shape.disabled = open > 0.6
	_lamp.material_override = FacilityNodes.lamp_material(Color(0.2, 1.0, 0.3) if is_unlocked() else Color(1.0, 0.15, 0.1), 2.5)


func is_open() -> bool:
	return open >= 1.0


## 안쪽(방)에 서 있는가. 문의 앞면이 +Z.
func is_inside(p: Vector3) -> bool:
	return (global_transform.affine_inverse() * p).z < 0.0


func can_interact() -> bool:
	return not is_unlocked()


func card() -> String:
	return str(tier_cfg(tier)["item"])


func get_interaction_prompt() -> String:
	var pl := get_tree().get_first_node_in_group("player") as Player
	if pl != null and is_inside(pl.get_eye_position()):
		return L.t("[E] 안에서 문 열기")
	return L.t("[E] %s 열기 (%s 1장)") % [L.t(str(tier_cfg(tier)["name"])), ItemDB.get_display_name(card())]


func interact(player: Node) -> void:
	GameCommands.sites.request_open_vault(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	return global_transform * Vector3(clampf(local.x, -LEAF, READER_X), clampf(local.y, 0.0, HEIGHT), clampf(local.z, -0.1, 0.4))
