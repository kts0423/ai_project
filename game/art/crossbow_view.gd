## 손에 든 석궁: 활대가 놓임·반쯤·걸림 세 모양으로 바뀌고, 장전하면 홈에 볼트가 놓인다.
## 좌표: 원점 = 오른손이 쥐는 곳, -Z = 볼트가 나가는 쪽(tools/art/build_gunparts.gd).
class_name CrossbowView
extends Node3D

const DIR := "res://assets/models/gunparts/"
const BOLT_AT := Vector3(0, 0.071, -0.038)  # 걸린 시위 앞, 홈 위
## 재장전 진행도: 왼손이 시위를 잡아 당기고(ViewModel.RELOAD_LEFT의 mag), 주머니에서 볼트를 꺼내 놓는다
const PULL_AT := 0.17
const CAUGHT_AT := 0.26
const BOLT_ON_AT := 0.76

var state := -1  # 0 놓음, 1 반, 2 걸림
var bolt := ""
var _bow: MeshInstance3D
var _bolt_node := Node3D.new()


func _init() -> void:
	_add(self, load(DIR + "crossbow_body.res"))
	_bow = _add(self, load(DIR + "crossbow_bow_0.res"))
	_bolt_node.position = BOLT_AT
	add_child(_bolt_node)
	show_state(0, "")


## k = 활대 모양, id = 홈에 놓인 볼트(""이면 없음).
func show_state(k: int, id: String) -> void:
	if k != state:
		state = k
		_bow.mesh = load(DIR + "crossbow_bow_%d.res" % k)
		_dress(_bow)
	if id == bolt:
		return
	bolt = id
	for c in _bolt_node.get_children():
		c.free()
	for part: Dictionary in ModelLibrary.held_parts(id) if not id.is_empty() else []:
		_add(_bolt_node, part["mesh"])


## 장전된 볼트와 재장전 진행도(음수 = 재장전 아님)에 맞는 모습. next = 지금 넣고 있는 볼트.
func follow(loaded: String, reload: float, next: String) -> void:
	if reload < 0.0:
		show_state(0 if loaded.is_empty() else 2, loaded)
	else:
		show_state(0 if reload < PULL_AT else 1 if reload < CAUGHT_AT else 2, next if reload >= BOLT_ON_AT else "")


static func _add(parent: Node3D, mesh: Mesh) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.layers = ViewModel.NEAR_LAYER
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_dress(mi)
	parent.add_child(mi)
	return mi


static func _dress(mi: MeshInstance3D) -> void:
	for i in mi.mesh.get_surface_count():
		mi.set_surface_override_material(i, ModelLibrary.view_material(mi.mesh.surface_get_material(i)))
