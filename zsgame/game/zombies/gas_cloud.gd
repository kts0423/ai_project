## 오염체가 쓰러진 자리에 퍼지는 독가스 구름. 잠깐 떠 있다가 옅어진다. 짧게 끝나므로 저장하지 않는다.
class_name GasCloud
extends Node3D

const GROUP := "gas_cloud"
const MAX := 6
const FADE_SEC := 2.5
const TINT := Color(0.52, 0.57, 0.14, 0.34)

var radius := 3.5
var strength := 1.5
var left := 8.0


## spec = data/zombies.json special {radius, seconds, strength}. 너무 많으면 가장 먼저 걷힐 것을 없앤다.
static func release(parent: Node, at: Vector3, spec: Dictionary) -> GasCloud:
	var all := parent.get_tree().get_nodes_in_group(GROUP)
	if all.size() >= MAX:
		all.sort_custom(func(a: GasCloud, b: GasCloud) -> bool: return a.left < b.left)
		all[0].free()
	var c := GasCloud.new()
	c.radius = float(spec.get("radius", 3.5))
	c.left = float(spec.get("seconds", 8.0))
	c.strength = float(spec.get("strength", 1.5))
	parent.add_child(c)
	c.global_position = at + Vector3.UP * 0.9
	return c


## p에 닿는 구름 가운데 가장 짙은 것(겹쳐도 더하지 않는다).
static func strength_at(tree: SceneTree, p: Vector3) -> float:
	var out := 0.0
	for c: GasCloud in tree.get_nodes_in_group(GROUP):
		out = maxf(out, c.density(p))
	return out


func density(p: Vector3) -> float:
	var to := p - global_position
	if absf(to.y) > 3.0:
		return 0.0
	return strength * clampf((radius - Vector2(to.x, to.z).length()) / (radius * 0.35), 0.0, 1.0) * clampf(left / FADE_SEC, 0.0, 1.0)


func _ready() -> void:
	add_to_group(GROUP)
	top_level = true
	var p := CPUParticles3D.new()
	p.amount = 22
	p.lifetime = 3.2
	p.explosiveness = 0.35
	p.preprocess = 0.15
	p.emission_shape = CPUParticles3D.EMISSION_SHAPE_SPHERE
	p.emission_sphere_radius = radius * 0.45
	p.direction = Vector3.UP
	p.spread = 180.0
	p.initial_velocity_min = radius * 0.12
	p.initial_velocity_max = radius * 0.3
	p.gravity = Vector3(0, -0.05, 0)
	p.scale_amount_min = radius * 0.5
	p.scale_amount_max = radius * 0.95
	var fade := Gradient.new()
	fade.set_color(0, Color(TINT, 0.0))
	fade.add_point(0.18, TINT)
	fade.set_color(fade.get_point_count() - 1, Color(TINT, 0.0))
	p.color_ramp = fade
	p.mesh = Fx.puff_mesh(1.0)
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.name = "Puffs"
	add_child(p)


func _physics_process(delta: float) -> void:
	left -= delta
	if left <= FADE_SEC:
		(get_node("Puffs") as CPUParticles3D).emitting = false
	if left <= 0.0:
		queue_free()
