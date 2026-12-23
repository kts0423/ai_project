## 가로등 밤 불빛. 해가 지면(WorldTime.darkness) 켜지고 새벽에 꺼진다.
## - 전구 갓 발광: 모든 가로등(청크 MultiMesh, 공유 재질 하나라 비용이 거의 없음).
## - 실제 빛(SpotLight3D): 카메라에서 가까운 가로등 MAX_LIGHTS개만(내장 그래픽 성능 보호). 멀어지면 서서히 사라진다.
## 가로등마다 위치로 정해지는 상태: 고장(꺼짐) / 켜짐 / 깜빡임. 같은 자리 가로등은 항상 같은 상태.
## 청크(TerrainChunk)가 lamps에 가로등을 적고 GROUP에 들어가면, 이 노드가 그 목록을 읽는다.
class_name StreetLights
extends Node3D

const GROUP := "lamp_chunks"
enum { BROKEN, ON, FLICKER }
const BROKEN_CHANCE := 0.22
const FLICKER_CHANCE := 0.15
## 실제 빛 개수(모바일 렌더러는 물체 하나에 스포트라이트 8개까지라 모닥불·총구 불빛 자리를 남김)
const MAX_LIGHTS := 6
const PICK_INTERVAL := 0.25
## 이 거리(m) 안의 가로등만 실제 빛 후보. 빛은 FADE_BEGIN부터 FADE_LENGTH에 걸쳐 사라져 바꿔 달 때 튀지 않는다.
const LIGHT_RADIUS := 60.0
const FADE_BEGIN := 38.0
const FADE_LENGTH := 18.0
const MANAGER_GROUP := "street_light_manager"
const LIGHT_RANGE := 18.0
const LIGHT_ANGLE := 58.0
const LIGHT_ENERGY := 10.0
const LIGHT_COLOR := Color(1.0, 0.8, 0.56)
const LIGHT_OFFSET := Vector3(0.0, -0.08, 0.0)
## darkness가 x에서 0, y에서 1(해 질 녘 17:40쯤 켜지기 시작해 18:20쯤 다 켜짐)
const ON_DARK := Vector2(0.3, 0.6)
const GLOW_SHADER := preload("res://game/world/street_light_glow.gdshader")

static var _glow_mats: Dictionary = {}  # 팔레트 텍스처 id -> ShaderMaterial

## 시험용: 카메라 대신 이 위치(Vector3)를 기준으로 가까운 가로등을 고른다.
var focus_override: Variant = null
## 실제 빛을 켤 가로등 수(MAX_LIGHTS 이하, 성능 설정·시험용)
var max_active := MAX_LIGHTS
var lights: Array[SpotLight3D] = []
## 지금 켜진 정도(0 낮 ~ 1 밤)
var on := 0.0
var _assigned: Array = []  # 빛 번호 -> 가로등 dict 또는 null
var _pick_left := 0.0
var _time := 0.0
var _night_set := -1.0


func _ready() -> void:
	add_to_group(MANAGER_GROUP)
	_warm_up()
	for i in MAX_LIGHTS:
		var l := SpotLight3D.new()
		l.name = "LampLight%d" % i
		l.top_level = true
		l.light_color = LIGHT_COLOR
		l.spot_range = LIGHT_RANGE
		l.spot_angle = LIGHT_ANGLE
		l.shadow_enabled = false
		l.distance_fade_enabled = true
		l.distance_fade_begin = FADE_BEGIN
		l.distance_fade_length = FADE_LENGTH
		l.rotation = Vector3(-PI * 0.5, 0.0, 0.0)  # -Z(빛 방향)를 아래로
		l.visible = false
		add_child(l)
		lights.append(l)
		_assigned.append(null)


func _process(delta: float) -> void:
	step(delta)


## 발광 셰이더 첫 준비(컴파일)는 렌더러에 따라 수백 ms 걸린다(lavapipe에서 약 0.6초). 마을 청크가 처음 올라오는
## 게임 도중이 아니라 월드를 불러올 때 하도록, 실제 가로등과 같은 메시·재질로 보이지 않는 인스턴스 하나를 만들어 둔다.
func _warm_up() -> void:
	var lamp := ModelLibrary.prop_lamp("street_light")
	if lamp.is_empty():
		return
	var part: Dictionary = ModelLibrary.prop_parts("street_light")[lamp["part"]]
	prepare_mesh(part["mesh"], part.get("material"), lamp["surface"])
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_custom_data = true
	mm.mesh = part["mesh"]
	mm.instance_count = 1
	mm.set_instance_transform(0, Transform3D(Basis.IDENTITY, Vector3(0.0, -500.0, 0.0)))
	var mmi := MultiMeshInstance3D.new()
	mmi.name = "WarmUp"
	mmi.multimesh = mm
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mmi)


## 한 프레임 진행(시험에서 직접 부를 수 있음).
func step(delta: float) -> void:
	_time = fmod(_time + delta, 3600.0)
	on = on_factor(WorldTime.darkness())
	if absf(on - _night_set) > 0.0005:
		_night_set = on
		for m: ShaderMaterial in _glow_mats.values():
			m.set_shader_parameter("night", on)
	var chunks := get_tree().get_nodes_in_group(GROUP)
	if on > 0.0:
		_update_flicker(chunks)
	_pick_left -= delta
	if _pick_left <= 0.0:
		_pick_left = PICK_INTERVAL
		var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
		_apply_grid(chunks, sys != null and sys.grid_on())
		_pick(chunks)
	_apply()


## 바로 다시 고르기(시험·순간이동 뒤).
func refresh() -> void:
	_pick_left = 0.0
	step(0.0)


func _focus() -> Variant:
	if focus_override is Vector3:
		return focus_override
	var cam := get_viewport().get_camera_3d() if is_inside_tree() else null
	return cam.global_position if cam != null else null


## 발전소가 돌면 꺼졌거나 깜빡이던 가로등도 모두 켜지고, 멈추면 원래대로 돌아간다.
func _apply_grid(chunks: Array, grid: bool) -> void:
	for c: Node in chunks:
		for lamp: Dictionary in (c as TerrainChunk).lamps:
			var own: int = lamp.get("own_state", lamp["state"])
			var want := ON if grid else own
			if lamp["state"] == want:
				continue
			lamp["own_state"] = own
			lamp["state"] = want
			lamp["value"] = 0.0 if want == BROKEN else 1.0
			(lamp["mmi"] as MultiMeshInstance3D).multimesh.set_instance_custom_data(lamp["index"], custom_data(lamp))


func _update_flicker(chunks: Array) -> void:
	for c: Node in chunks:
		for lamp: Dictionary in (c as TerrainChunk).lamps:
			if lamp["state"] != FLICKER:
				continue
			var v := flicker(_time, lamp["seed"])
			if v != lamp["value"]:
				lamp["value"] = v
				(lamp["mmi"] as MultiMeshInstance3D).multimesh.set_instance_custom_data(lamp["index"], custom_data(lamp))


func _pick(chunks: Array) -> void:
	var want: Dictionary = {}  # key -> 가로등(가까운 순)
	var focus: Variant = _focus()
	if on > 0.0 and focus is Vector3:
		var cand: Array = []
		for c: Node in chunks:
			var ch := c as TerrainChunk
			for lamp: Dictionary in ch.lamps:
				if lamp["state"] == BROKEN:
					continue
				var w := ch.to_global(lamp["local"])
				var d2 := w.distance_squared_to(focus)
				if d2 <= LIGHT_RADIUS * LIGHT_RADIUS:
					lamp["world"] = w
					cand.append([d2, lamp])
		cand.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
		for i in mini(mini(max_active, lights.size()), cand.size()):
			want[cand[i][1]["key"]] = cand[i][1]
	# 이미 맡고 있는 가로등은 같은 빛이 계속 맡는다(빛이 이리저리 옮겨 다니지 않게).
	var free: Array[int] = []
	for i in lights.size():
		var a: Variant = _assigned[i]
		if a != null and want.has(a["key"]):
			_assigned[i] = want[a["key"]]
			want.erase(a["key"])
		else:
			_assigned[i] = null
			free.append(i)
	var rest: Array = want.values()
	for j in mini(free.size(), rest.size()):
		_assigned[free[j]] = rest[j]
	for i in lights.size():
		if _assigned[i] != null:
			lights[i].global_position = (_assigned[i]["world"] as Vector3) + LIGHT_OFFSET


func _apply() -> void:
	for i in lights.size():
		var lamp: Variant = _assigned[i]
		var l := lights[i]
		var e := 0.0 if lamp == null else LIGHT_ENERGY * on * float(lamp["value"])
		l.light_energy = e
		l.visible = e > 0.001


## 실제로 빛나는 가로등 아래(reach m 안)인가.
func is_lit(pos: Vector3, reach: float) -> bool:
	for lamp: Dictionary in lit_lamps():
		var at: Vector3 = lamp["world"]
		if Vector2(at.x - pos.x, at.z - pos.z).length() <= reach and at.y > pos.y - 1.0 and at.y < pos.y + 10.0:
			return true
	return false


## 지금 실제 빛이 맡은 가로등들.
func lit_lamps() -> Array:
	var out: Array = []
	for i in lights.size():
		if _assigned[i] != null and lights[i].visible:
			out.append(_assigned[i])
	return out


## darkness(0~1) → 켜진 정도(0~1).
static func on_factor(dark: float) -> float:
	return smoothstep(ON_DARK.x, ON_DARK.y, dark)


## 월드 위치의 가로등 상태 {key, state, seed, value}. 위치만으로 정해진다(월드 생성 난수에 영향 없음).
static func lamp_info(world: Vector3) -> Dictionary:
	var key := Vector2i(roundi(world.x * 2.0), roundi(world.z * 2.0))
	var n := posmod(key.x * 73856093 + key.y * 19349663, 2147483647)
	var r := hash01(n)
	var state := ON
	if r < BROKEN_CHANCE:
		state = BROKEN
	elif r < BROKEN_CHANCE + FLICKER_CHANCE:
		state = FLICKER
	return {"key": key, "state": state, "seed": hash01(posmod(n + 1013, 2147483647)), "value": 0.0 if state == BROKEN else 1.0}


## MultiMesh 사용자 값: r = 밝기, g = 고장 여부(셰이더 street_light_glow).
static func custom_data(lamp: Dictionary) -> Color:
	return Color(float(lamp["value"]), 1.0 if lamp["state"] == BROKEN else 0.0, 0.0, 0.0)


## 깜빡이는 가로등의 밝기(0~1). 몇 초씩 멀쩡하다가 잠깐씩 지직거린다.
static func flicker(t: float, seed: float) -> float:
	var s := int(seed * 100000.0)
	if hash01(posmod(floori(t * 0.7) * 7919 + s, 2147483647)) > 0.45:
		return 1.0
	var r := hash01(posmod(floori(t * 14.0) * 104729 + s * 3, 2147483647))
	if r < 0.35:
		return 0.04
	if r < 0.55:
		return 0.5
	return 1.0


## 0 이상 정수 → 0~1(곱셈이 64비트 정수를 넘지 않게 31비트 안에서 섞는다).
static func hash01(n: int) -> float:
	var x := n & 0x7FFFFFFF
	x = ((x >> 16) ^ x) * 0x45d9f3b & 0x7FFFFFFF
	x = ((x >> 16) ^ x) * 0x45d9f3b & 0x7FFFFFFF
	x = (x >> 16) ^ x
	return float(x) / float(0x7FFFFFFF)


## 가로등 메시를 준비: 전구 갓 면 = 발광 재질, 나머지 면 = 원래 소품 재질. 메시는 가로등끼리 공유하므로 한 번만.
## (MultiMesh 재질 덮어쓰기는 면 전체에 걸리므로 면별 재질을 메시에 둔다. 메시 자료는 읽지 않아 GPU 대기 없음.)
static func prepare_mesh(mesh: Mesh, base: Material, surface: int) -> void:
	if mesh.has_meta("lamp_surface"):
		return
	mesh.set_meta("lamp_surface", surface)
	for s in mesh.get_surface_count():
		mesh.surface_set_material(s, glow_material(base) if s == surface else base)


## 전구 갓 재질(팔레트 텍스처마다 하나 공유).
static func glow_material(base: Material) -> ShaderMaterial:
	var tex: Texture2D = (base as StandardMaterial3D).albedo_texture if base is StandardMaterial3D else null
	var k := tex.get_instance_id() if tex != null else 0
	if not _glow_mats.has(k):
		var m := ShaderMaterial.new()
		m.shader = GLOW_SHADER
		if tex != null:
			m.set_shader_parameter("albedo_tex", tex)
		m.set_shader_parameter("night", 0.0)
		_glow_mats[k] = m
	return _glow_mats[k]
