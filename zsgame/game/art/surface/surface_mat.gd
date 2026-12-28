## 벽·바닥·기계·도로 겉면 재질. 색과 그림만 정하면 얼룩·흘러내린 자국·금·잔무늬와 자리마다 다른 거칠기가 함께 나온다
## (game/art/surface/surface.gdshaderinc). 같은 재질을 여럿이 나눠 쓰므로 고칠 때는 copy()로 떠서 고친다.
class_name SurfaceMat
extends ShaderMaterial

const WEAR := preload("res://assets/textures/surface/wear.png")
const PLAIN := preload("res://game/art/surface/surface.gdshader")
const TINTED := preload("res://game/art/surface/surface_tinted.gdshader")
const ROAD := preload("res://game/art/surface/surface_road.gdshader")
const PALETTE := preload("res://game/art/surface/surface_palette.gdshader")
const HELD := preload("res://game/art/surface/surface_held.gdshader")
const HELD_TINTED := preload("res://game/art/surface/surface_held_tinted.gdshader")
## 겉면마다 낡은 모습: 얼룩, 흘러내린 자국, 금, 잔무늬, 매끈함의 차이(shine), 반사(gloss), 때의 색
const PLAIN_WEAR := {"stain": 0.3, "runs": 0.0, "cracks": 0.0, "grain": 0.35, "shine": 0.25, "gloss": 0.35, "dirt": Color("6e6353")}

@export var albedo_texture: Texture2D:
	set(v):
		albedo_texture = v
		set_shader_parameter("photo", v)
@export var normal_texture: Texture2D:
	set(v):
		normal_texture = v
		set_shader_parameter("bump", v)
		_push_relief()
@export var normal_enabled := true:
	set(v):
		normal_enabled = v
		_push_relief()
@export var albedo_color := Color.WHITE:
	set(v):
		albedo_color = v
		set_shader_parameter("tint", v)
@export var metallic := 0.0:
	set(v):
		metallic = v
		set_shader_parameter("metal", v)
@export var roughness := 0.9:
	set(v):
		roughness = v
		set_shader_parameter("rough", v)
## 사진 한 장의 크기(m)
@export var meters := 2.0:
	set(v):
		meters = maxf(v, 0.01)
		set_shader_parameter("tiles", 1.0 / meters)
@export var wear: Dictionary = {}:
	set(v):
		wear = v
		_push_wear()
## 색을 한 칸씩 모아 둔 그림(PALETTE 셰이더만)
var palette: Texture2D:
	set(v):
		palette = v
		set_shader_parameter("palette", v)


func _init() -> void:
	shader = PLAIN
	set_shader_parameter("wear_map", WEAR)
	set_wear({})
	_push_relief()


func _push_relief() -> void:
	set_shader_parameter("relief", 1.0 if normal_enabled and normal_texture != null else 0.0)


## 적지 않은 값은 보통값(PLAIN_WEAR)으로.
func set_wear(v: Dictionary) -> void:
	wear = v


func _push_wear() -> void:
	for k: String in PLAIN_WEAR:
		var x: Variant = wear.get(k, PLAIN_WEAR[k])
		set_shader_parameter(k, Color.from_string(x, Color.GRAY) if x is String else x)


func copy() -> SurfaceMat:
	var m := SurfaceMat.new()
	m.shader = shader
	m.albedo_texture = albedo_texture
	m.normal_texture = normal_texture
	m.normal_enabled = normal_enabled
	m.albedo_color = albedo_color
	m.metallic = metallic
	m.roughness = roughness
	m.meters = meters
	m.set_wear(wear)
	if palette != null:
		m.palette = palette
	return m


func uses_vertex_color() -> bool:
	return shader in [TINTED, ROAD, HELD_TINTED]


func is_held() -> bool:
	return shader in [HELD, HELD_TINTED]


## 손에 든 것으로 그리는 복사본: 벽에 파묻히지 않고, 손의 시야각을 따른다.
func held() -> SurfaceMat:
	var m := copy()
	m.shader = HELD_TINTED if uses_vertex_color() else HELD
	m.set_shader_parameter("hand_fov", ViewModel.FOV)
	return m


## 나란히 놓인 같은 부품의 얼룩이 되풀이되지 않게, 놓인 자리에 따라 얼룩을 어긋나게 한다.
static func scatter(g: GeometryInstance3D, place: Vector3) -> void:
	var h := hash(Vector3i((place * 4.0).round()))
	g.set_instance_shader_parameter("shift", Vector3(h % 97, (h / 97) % 89, (h / 8633) % 83) * 0.37)
