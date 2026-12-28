## 손에 든 석궁: 시위를 당기는 만큼 활대가 휘고, 장전하면 홈에 볼트가 놓인다.
## 좌표: 원점 = 오른손이 쥐는 곳, -Z = 볼트가 나가는 쪽(tools/art/build_gunparts.gd).
class_name CrossbowView
extends Node3D

const DIR := "res://assets/models/gunparts/"
const STEPS := 8  # 활대가 휘는 단계(crossbow_bow_0 = 놓음 … 8 = 걸쇠에 걸림)
const BOLT_AT := Vector3(0, 0.071, -0.038)  # 걸린 시위 앞, 홈 위
## 재장전 진행도: 왼손이 시위를 잡아 당기고, 주머니에서 볼트를 꺼내 놓는다(GunHands.WAYS의 string과 맞춘 때)
const PULL_FROM := 0.13
const CAUGHT_AT := 0.3
const BOLT_IN_HAND := 0.47

var pulled := -1.0  ## 시위를 당긴 정도 0~1
var bolt := ""
var _step := -1
var _bow: MeshInstance3D
var _bolt_node := Node3D.new()


func _init() -> void:
	_add(self, load(DIR + "crossbow_body.res"))
	_bow = _add(self, load(DIR + "crossbow_bow_0.res"))
	add_child(_bolt_node)
	show_state(0.0, "")
	place_bolt(Transform3D.IDENTITY)


## k = 시위를 당긴 정도, id = 홈에 놓이거나 손에 들린 볼트(""이면 없음).
func show_state(k: float, id: String) -> void:
	pulled = k
	if roundi(k * STEPS) != _step:
		_step = roundi(k * STEPS)
		_bow.mesh = load(DIR + "crossbow_bow_%d.res" % _step)
		_dress(_bow)
	if id == bolt:
		return
	bolt = id
	for c in _bolt_node.get_children():
		c.free()
	for part: Dictionary in ModelLibrary.held_parts(id) if not id.is_empty() else []:
		_add(_bolt_node, part["mesh"])


## 볼트가 홈에서 떨어진 만큼(손에 들고 올 때). 제자리면 IDENTITY.
func place_bolt(away: Transform3D) -> void:
	_bolt_node.transform = away * Transform3D(Basis.IDENTITY, BOLT_AT)


## 장전된 볼트와 재장전 진행도(음수 = 재장전 아님)에 맞는 모습. next = 지금 넣고 있는 볼트.
func follow(loaded: String, reload: float, next: String) -> void:
	if reload < 0.0:
		show_state(0.0 if loaded.is_empty() else 1.0, loaded)
	else:
		show_state(smoothstep(PULL_FROM, CAUGHT_AT, reload), next if reload >= BOLT_IN_HAND else "")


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
