## 1인칭 팔 모델(tools/art/hands)과 입은 것: 살·장갑·걷은 소매·긴 소매를 켜고 끄고 재질을 입힌다.
## 모델은 오른팔 하나이고 왼팔은 좌우를 뒤집어 쓴다. 뼈의 축은 tools/art/hands/build_arm.py에 적혀 있다.
class_name ArmMesh
extends RefCounted

const MODEL := preload("res://assets/models/player_arms/arm.glb")
const SKIN := preload("res://game/art/skin.gdshader")
const GARMENT := preload("res://game/art/garment.gdshader")
const SKIN_MAP := preload("res://assets/textures/hands/arm.webp")
const SKIN_BUMP := preload("res://assets/textures/hands/arm_nor.png")
const PORES := preload("res://assets/textures/hands/skin_nor.png")
const CLOTH := preload("res://assets/textures/hands/cloth.jpg")
const CLOTH_BUMP := preload("res://assets/textures/hands/cloth_nor.jpg")
const LEATHER := preload("res://assets/textures/hands/leather.jpg")
const LEATHER_BUMP := preload("res://assets/textures/hands/leather_nor.jpg")
const SLEEVE_MAP := preload("res://assets/textures/hands/sleeve.webp")
const SLEEVE_BUMP := preload("res://assets/textures/hands/sleeve_nor.png")
const GLOVE_MAP := preload("res://assets/textures/hands/glove.webp")
const GLOVE_BUMP := preload("res://assets/textures/hands/glove_nor.png")
const SKIN_SHADE := preload("res://assets/textures/hands/palm_shade.png")
const GLOVE_SHADE := preload("res://assets/textures/hands/glove_shade.png")
const ROLLED_SLEEVE := Color(0.36, 0.34, 0.26)

static var _mats: Dictionary = {}  # 소매 재질: "색/가까이" -> Material


## 새 팔(뼈대와 그 아래의 메시들). near = 손만의 시야각으로 그린다(1인칭 화면), 아니면 세상과 같게(핸들을 쥔 손).
static func make(near: bool) -> Skeleton3D:
	var root := MODEL.instantiate()
	var skel: Skeleton3D = root.find_children("*", "Skeleton3D", true, false)[0]
	skel.get_parent().remove_child(skel)
	skel.owner = null
	for n in skel.find_children("*", "", true, false):
		n.owner = null
	root.free()
	for part: MeshInstance3D in parts(skel):
		part.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		part.layers = ViewModel.NEAR_LAYER
		part.custom_aabb = AABB(Vector3(-1, -1.2, -1.4), Vector3(2, 2, 2))
	for name: String in ["Palm", "Fore"]:
		var skin := _material(SKIN, near)
		skin.set_shader_parameter("skin_map", SKIN_MAP)
		skin.set_shader_parameter("bump_map", SKIN_BUMP)
		skin.set_shader_parameter("pore_map", PORES)
		part(skel, name).material_override = skin
	_shaded(part(skel, "Palm").material_override, SKIN_SHADE)
	var glove := _garment(near, GLOVE_MAP, GLOVE_BUMP, LEATHER, LEATHER_BUMP, Vector2(3.6, 4.8))
	glove.set_shader_parameter("rough", 0.72)
	glove.set_shader_parameter("gloss", 0.4)
	_shaded(glove, GLOVE_SHADE)
	part(skel, "Glove").material_override = glove
	part(skel, "Cuff").material_override = glove
	return skel


static func parts(skel: Skeleton3D) -> Array[Node]:
	return skel.find_children("*", "MeshInstance3D", true, false)


static func part(skel: Skeleton3D, name: String) -> MeshInstance3D:
	return skel.get_node(name)


## look = 입은 것의 색: glove(손을 덮는 장갑), sleeve(손목까지 내려오는 소매). 비면 맨손에 걷은 소매.
static func dress(skel: Skeleton3D, look: Dictionary, near: bool) -> void:
	var gloved := look.has("glove")
	var sleeved := look.has("sleeve")
	part(skel, "Palm").visible = not gloved
	part(skel, "Glove").visible = gloved
	part(skel, "Cuff").visible = gloved and not sleeved  # 긴 소매를 입으면 장갑의 목은 소매 속에 든다
	part(skel, "Fore").visible = not sleeved
	part(skel, "Rolled").visible = not sleeved
	part(skel, "Sleeve").visible = sleeved
	if gloved:
		(part(skel, "Glove").material_override as ShaderMaterial).set_shader_parameter("dye", look["glove"])
	part(skel, "Sleeve" if sleeved else "Rolled").material_override = _sleeve(look.get("sleeve", ROLLED_SLEEVE), near)


static func _sleeve(color: Color, near: bool) -> ShaderMaterial:
	var key := "%s/%s" % [color.to_html(), near]
	if not _mats.has(key):
		var m := _garment(near, SLEEVE_MAP, SLEEVE_BUMP, CLOTH, CLOTH_BUMP, Vector2(3, 6))
		m.set_shader_parameter("dye", color)
		_mats[key] = m
	return _mats[key]


static func _garment(near: bool, form: Texture2D, form_bump: Texture2D, weave: Texture2D, weave_bump: Texture2D, tiles: Vector2) -> ShaderMaterial:
	var m := _material(GARMENT, near)
	m.set_shader_parameter("form_map", form)
	m.set_shader_parameter("form_bump", form_bump)
	m.set_shader_parameter("weave_map", weave)
	m.set_shader_parameter("weave_bump", weave_bump)
	m.set_shader_parameter("tiles", tiles)
	return m


## 쥔 모양마다 구운 그늘(손가락 사이, 물건에 닿은 곳). 어느 모양인지는 ArmRig가 shade_rows로 알린다.
static func _shaded(m: ShaderMaterial, map: Texture2D) -> void:
	m.set_shader_parameter("shade_map", map)
	m.set_shader_parameter("shade_count", float(HandPose.data()["_shades"]))


static func _material(shader: Shader, near: bool) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = shader
	m.set_shader_parameter("hand_fov", ViewModel.FOV if near else 0.0)
	return m
