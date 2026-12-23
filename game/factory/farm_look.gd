## 농사 시설과 부엌의 겉모습(재배 상자·거름통·물뿌리개·식물 전등·조리대·걸이 냄비). 몸통은 구운 모델이고 움직이거나 바뀌는 조각만 따로 둔다.
## 자리는 tools/art/build_farm.gd를 따른다. 앞 = -Z. 작물은 CropField가 한꺼번에 그린다.
class_name FarmLook
extends PowerLook

const MODELS := "res://assets/models/farm/%s.res"
const TYPES := ["planter_long", "compost_bin", "sprinkler", "grow_lamp", "kitchen_counter", "pot_tripod"]
const BODY_RANGE := 90.0
const SMALL_RANGE := 40.0
const HEAD_AT := Vector3(0, 1.32, 0)
const POT_AT := {"kitchen_counter": Vector3(-0.45, 0.94, 0.02), "pot_tripod": Vector3(0, 0.52, 0)}
const TUBE_COLOR := Color(1.0, 0.62, 0.92)
const TUBE_ENERGY := 3.0
const HEAD_SPIN := 7.0  # 물을 뿌리는 동안 도는 빠르기(rad/s)

## 재배 상자의 흙(StructurePiece가 젖은 정도를 맞춘다)
var soil: MeshInstance3D
var tubes: MeshInstance3D
var head: MeshInstance3D
var mist: CPUParticles3D
var soup: MeshInstance3D
var _bright := -1

static var _tube_mats: Array[StandardMaterial3D] = []


static func create(type: String) -> FarmLook:
	var look := FarmLook.new()
	look.name = "PowerLook"
	look.kind = type
	look._mesh(type, Vector3.ZERO, BODY_RANGE)
	match type:
		"planter_long":
			look.soil = look._mesh("planter_soil", Vector3.ZERO, BODY_RANGE)
			look.soil.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		"sprinkler":
			look.head = look._mesh("sprinkler_head", HEAD_AT, SMALL_RANGE)
			look._build_mist()
		"grow_lamp":
			look._build_tubes()
		"kitchen_counter", "pot_tripod":
			look._mesh("cook_pot", POT_AT[type], SMALL_RANGE)
			look.soup = look._mesh("pot_soup", POT_AT[type], SMALL_RANGE)
			look.soup.visible = false
	return look


func _mesh(id: String, at: Vector3, reach: float) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = load(MODELS % id)
	mi.position = at
	mi.visibility_range_end = reach
	if reach == SMALL_RANGE:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


func _build_tubes() -> void:
	tubes = _mesh("grow_tubes", Vector3.ZERO, BODY_RANGE)
	tubes.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	glow = OmniLight3D.new()
	glow.light_color = TUBE_COLOR
	glow.omni_attenuation = 1.2
	glow.shadow_enabled = false
	glow.position = Vector3(0, 2.05, 0)
	glow.visible = false
	add_child(glow)
	set_light(0.0, false, 1.0, 0.0)


## 관 재질: 꺼짐, 흐림, 밝음 세 가지를 함께 쓴다.
static func _tube_mat(level: int) -> StandardMaterial3D:
	if _tube_mats.is_empty():
		var base := load("res://assets/materials/tier.tres") as StandardMaterial3D
		for i in 3:
			var m: StandardMaterial3D = base.duplicate()
			m.albedo_color = TUBE_COLOR if i > 0 else Color(0.8, 0.78, 0.8)
			if i > 0:
				m.emission_enabled = true
				m.emission = TUBE_COLOR
				m.emission_energy_multiplier = TUBE_ENERGY * 0.5 * i
			_tube_mats.append(m)
	return _tube_mats[level]


func set_light(power: float, real: bool, reach: float, energy: float) -> void:
	if tubes == null:
		return
	lit = power > 0.05
	var level := 0 if not lit else (2 if power > 0.6 else 1)
	if level != _bright:
		_bright = level
		tubes.material_override = _tube_mat(level)
	glow.visible = lit and real
	glow.omni_range = reach
	glow.light_energy = energy * power


func set_soil(wet: bool) -> void:
	soil.material_override = CropField.wet_soil() if wet else null


func set_cooking(on: bool) -> void:
	soup.visible = on


func set_spray(on: bool) -> void:
	spin_goal = HEAD_SPIN if on else 0.0
	mist.emitting = on
	set_process(true)


func _process(delta: float) -> void:
	if head == null:
		super(delta)
		return
	spin = move_toward(spin, spin_goal, HEAD_SPIN * 1.5 * delta)
	head.rotation.y = wrapf(head.rotation.y + spin * delta, -PI, PI)
	if spin <= 0.0 and spin_goal <= 0.0:
		set_process(false)


## 물방울: 꼭지에서 둘레로 포물선을 그리며 떨어진다.
func _build_mist() -> void:
	mist = CPUParticles3D.new()
	mist.name = "Mist"
	mist.emitting = false
	mist.amount = 70
	mist.lifetime = 1.0
	mist.position = HEAD_AT + Vector3(0, 0.05, 0)
	mist.direction = Vector3.UP
	mist.spread = 62.0
	mist.gravity = Vector3(0, -6.5, 0)
	mist.initial_velocity_min = 2.6
	mist.initial_velocity_max = 4.6
	mist.particle_flag_align_y = true
	mist.scale_amount_min = 0.7
	mist.scale_amount_max = 1.3
	mist.color = Color(0.78, 0.88, 0.95, 0.55)
	mist.visibility_range_end = SMALL_RANGE
	mist.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var drop := BoxMesh.new()
	drop.size = Vector3(0.012, 0.09, 0.012)
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = true
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.disable_fog = true
	drop.material = m
	mist.mesh = drop
	add_child(mist)
