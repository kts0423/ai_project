## 전력 기계의 겉모습(풍력 발전기·배터리·전등·자동문 장치·전기 울타리·센서·경보기·분류기·벌목기·양수기·정수기). StructurePiece에 붙고, FactorySystem이 상태가 바뀔 때 show_state로 알린다.
## 모양은 모두 단순 도형으로 만든다. 충돌은 data/machines.json의 size 상자.
class_name PowerLook
extends Node3D

const KINDS := ["lantern", "wind_turbine", "battery", "light", "door_opener", "electric_fence", "sensor", "alarm", "sorter", "logger", "pump", "purifier", "grid_box"]
const HUB_HEIGHT := 6.7
const BLADE_LENGTH := 2.5
const BLADES := 3
## 바람이 가장 셀 때 1초에 도는 각(라디안)
const FULL_SPIN := 5.2
const SPIN_UP := 0.6  # 1초에 이만큼 빨라지거나 느려짐
const GAUGE_CELLS := 5
const STEEL := Color(0.62, 0.66, 0.69)
const DARK := Color(0.17, 0.18, 0.19)
const WOOD := Color(0.42, 0.31, 0.2)
const WARM := Color(1.0, 0.86, 0.62)

var kind := ""
## 풍력: 도는 부분과 바람을 보는 머리
var rotor: Node3D
var nacelle: Node3D
var spin := 0.0
var spin_goal := 0.0
## 배터리: 충전된 만큼 켜지는 칸
var gauge: Array[MeshInstance3D] = []
var gauge_on := 0
## 전등: 실제 빛(가까운 몇 개만 켠다)과 빛나는 갓
var bulb: MeshInstance3D
var glow: OmniLight3D
var lit := false
## 자동문 장치: 사람을 보는 눈
var eye: MeshInstance3D
## 전기 울타리: 전기가 흐를 때 빛나는 애자. 경보기: 번쩍이는 붉은 등
var insulators: Array[MeshInstance3D] = []
var beacon: MeshInstance3D
var beacon_light: OmniLight3D
var live := false

static var _mats: Dictionary = {}


static func make(type: String, size: Vector3) -> PowerLook:
	if ControlLook.BODY.has(type):
		return ControlLook.create(type)
	if FarmLook.TYPES.has(type):
		return FarmLook.create(type)
	if not KINDS.has(type):
		return null
	var look := PowerLook.new()
	look.name = "PowerLook"
	look.kind = type
	match type:
		"wind_turbine": look._build_turbine()
		"battery": look._build_battery(size)
		"grid_box": look._build_grid_box(size)
		"light": look._build_light(size)
		"lantern": look._build_lantern(size)
		"door_opener": look._build_opener(size)
		"electric_fence": look._build_fence(size)
		"sensor": look._build_sensor(size)
		"alarm": look._build_alarm(size)
		"sorter": look._build_sorter(size)
		"logger": look._build_logger(size)
		"pump": look._build_pump()
		"purifier": look._build_purifier(size)
	return look


## 엔진은 _process가 있으면 트리에 들어올 때 저절로 켠다. 도는 날개가 있을 때만 필요하다.
func _ready() -> void:
	set_process(rotor != null)


static func _mat(c: Color, glow_energy := 0.0) -> StandardMaterial3D:
	if glow_energy <= 0.0:
		return SurfaceMaterials.coated("timber" if c == WOOD else "paint", c, 0.3 if c == STEEL else 0.0, 0.6)
	var key := "%s|%.1f" % [c.to_html(), glow_energy]
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.6
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = glow_energy
		_mats[key] = m
	return _mats[key]


func _part(mesh: Mesh, at: Transform3D, color: Color, parent: Node3D = null) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.transform = at
	mi.material_override = _mat(color)
	(parent if parent != null else self).add_child(mi)
	return mi


static func _box(x: float, y: float, z: float) -> BoxMesh:
	var b := BoxMesh.new()
	b.size = Vector3(x, y, z)
	return b


static func _rod(top: float, bottom: float, height: float, sides := 12) -> CylinderMesh:
	var c := CylinderMesh.new()
	c.top_radius = top
	c.bottom_radius = bottom
	c.height = height
	c.radial_segments = sides
	c.rings = 1
	return c


static func _at(x: float, y: float, z: float, basis_ := Basis.IDENTITY) -> Transform3D:
	return Transform3D(basis_, Vector3(x, y, z))


# ---------------------------------------------------------------- 풍력 발전기

func _build_turbine() -> void:
	_part(_box(1.0, 0.24, 1.0), _at(0, 0.12, 0), DARK)
	_part(_rod(0.1, 0.2, HUB_HEIGHT - 0.2), _at(0, HUB_HEIGHT * 0.5, 0), STEEL)
	for a in 4:  # 밑동 버팀
		var turn := Basis(Vector3.UP, a * PI * 0.5)
		_part(_box(0.05, 0.9, 0.05), Transform3D(turn * Basis(Vector3.RIGHT, 0.5), turn * Vector3(0, 0.55, 0.36)), STEEL)
	nacelle = Node3D.new()
	nacelle.position.y = HUB_HEIGHT
	add_child(nacelle)
	_part(_box(0.32, 0.34, 0.86), _at(0, 0, 0.16), STEEL, nacelle)
	_part(_box(0.03, 0.44, 0.5), _at(0, 0.1, 0.8), Color(0.72, 0.29, 0.2), nacelle)  # 꼬리 날개
	rotor = Node3D.new()
	rotor.position.z = -0.4
	nacelle.add_child(rotor)
	var cone := _rod(0.02, 0.17, 0.3)
	_part(cone, Transform3D(Basis(Vector3.RIGHT, -PI * 0.5), Vector3(0, 0, -0.1)), DARK, rotor)
	var blade := _blade_mesh()
	for i in BLADES:
		_part(blade, Transform3D(Basis(Vector3.BACK, TAU * i / BLADES), Vector3.ZERO), Color(0.86, 0.87, 0.85), rotor)


## 뿌리는 넓고 끝은 좁으며 살짝 비틀린 날개 하나(+Y로 뻗음). 모든 풍력 발전기가 함께 쓴다.
static func _blade_mesh() -> ArrayMesh:
	if _mats.has("blade"):
		return _mats["blade"]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_smooth_group(-1)
	var rings: Array = []
	for i in 5:
		var k := i / 4.0
		var chord := lerpf(0.52, 0.16, k) if i > 0 else 0.16
		var twist := Basis(Vector3.UP, lerpf(0.6, 0.12, k))
		var y := lerpf(0.1, BLADE_LENGTH, k)
		var ring: Array[Vector3] = []
		for c: Vector2 in [Vector2(-0.35, 0.0), Vector2(0.0, -0.09), Vector2(0.65, 0.0), Vector2(0.0, 0.09)]:
			ring.append(twist * Vector3(c.x * chord, 0, c.y * chord) + Vector3.UP * y)
		rings.append(ring)
	for i in 4:
		for j in 4:
			var a: Vector3 = rings[i][j]
			var b: Vector3 = rings[i][(j + 1) % 4]
			var c: Vector3 = rings[i + 1][(j + 1) % 4]
			var d: Vector3 = rings[i + 1][j]
			for v: Vector3 in [a, c, b, a, d, c]:
				st.add_vertex(v)
	for v: int in [0, 2, 1, 0, 3, 2]:
		st.add_vertex(rings[4][v])
	st.generate_normals()
	_mats["blade"] = st.commit()
	return _mats["blade"]


## 바람이 부는 쪽(world)을 보고, strength(0~1)만큼 돈다.
func set_wind(strength: float, toward: Vector3) -> void:
	if rotor == null:
		return
	spin_goal = strength * FULL_SPIN
	if toward.length_squared() > 0.001:
		# 로터(-Z)가 바람이 불어오는 쪽을 본다
		nacelle.global_basis = Basis.looking_at(-toward.normalized(), Vector3.UP)
	if absf(spin - spin_goal) > 0.01 or spin > 0.01:
		set_process(true)


func _process(delta: float) -> void:
	spin = move_toward(spin, spin_goal, SPIN_UP * FULL_SPIN * 0.3 * delta)
	rotor.rotate_z(spin * delta)
	if spin <= 0.01 and spin_goal <= 0.01:
		set_process(false)


# ---------------------------------------------------------------- 배터리

func _build_battery(sz: Vector3) -> void:
	for x: float in [-0.3, 0.0, 0.3]:  # 전지 세 개가 든 상자
		_part(_box(0.27, sz.y * 0.72, sz.z * 0.8), _at(x * sz.x, sz.y * 0.5, 0), Color(0.24, 0.27, 0.31))
		_part(_rod(0.035, 0.035, 0.08, 8), _at(x * sz.x, sz.y + 0.02, sz.z * 0.2), Color(0.72, 0.5, 0.25))
	_part(_box(sz.x * 0.86, 0.04, 0.05), _at(0, sz.y + 0.05, sz.z * 0.2), Color(0.72, 0.5, 0.25))
	_part(_box(sz.x * 0.5, 0.2, 0.03), _at(0, sz.y * 0.55, -sz.z * 0.5 - 0.015), DARK)
	for i in GAUGE_CELLS:
		var cell := _part(_box(sz.x * 0.075, 0.13, 0.02), _at((i - 2) * sz.x * 0.092, sz.y * 0.55, -sz.z * 0.5 - 0.035), DARK)
		cell.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		gauge.append(cell)
	gauge_on = -1
	set_charge(0.0)


## 전력 인입함: 땅속 전선이 들어오는 회색 함, 위의 애자 셋, 앞의 전기 표시등.
func _build_grid_box(sz: Vector3) -> void:
	var body := Color(0.47, 0.5, 0.43)
	_part(_box(sz.x, 0.12, sz.z), _at(0, 0.06, 0), DARK)
	_part(_box(sz.x * 0.94, sz.y - 0.42, sz.z * 0.86), _at(0, sz.y * 0.5 - 0.09, 0), body)
	_part(_box(sz.x, 0.07, sz.z), _at(0, sz.y - 0.28, 0), body.darkened(0.25))
	for x: float in [-0.23, 0.23]:
		_part(_box(sz.x * 0.44, sz.y - 0.6, 0.03), _at(x * sz.x, sz.y * 0.48, -sz.z * 0.43 - 0.012), body.lightened(0.1))
		_part(_rod(0.05, 0.05, 0.5, 8), _at(x * sz.x * 1.4, 0.2, sz.z * 0.5 + 0.02), DARK)
	_part(_box(0.2, 0.18, 0.02), _at(-0.23 * sz.x, sz.y * 0.66, -sz.z * 0.43 - 0.035), Color(0.85, 0.69, 0.17))
	_part(_box(0.03, 0.18, 0.03), _at(0.03, sz.y * 0.46, -sz.z * 0.43 - 0.04), STEEL)
	for x: float in [-0.3, 0.0, 0.3]:
		_part(_rod(0.055, 0.075, 0.2, 8), _at(x * sz.x, sz.y - 0.14, 0), Color(0.46, 0.31, 0.22))
		_part(_rod(0.02, 0.02, 0.1, 6), _at(x * sz.x, sz.y - 0.02, 0), Color(0.72, 0.5, 0.25))
	eye = _part(_box(0.09, 0.09, 0.03), _at(0.23 * sz.x, sz.y * 0.7, -sz.z * 0.43 - 0.035), DARK)


## 충전된 비율만큼 칸을 켠다. 조금이라도 있으면 첫 칸은 켜지고, 가득 차야 다섯 칸.
func set_charge(ratio: float) -> void:
	var on := 0 if ratio <= 0.001 else clampi(1 + floori(ratio * (GAUGE_CELLS - 1) + 0.02), 1, GAUGE_CELLS)
	if on == gauge_on:
		return
	gauge_on = on
	var c := Color(0.95, 0.3, 0.2) if on == 1 else (Color(0.95, 0.75, 0.25) if on == 2 else Color(0.35, 0.9, 0.45))
	for i in gauge.size():
		gauge[i].material_override = _mat(c, 1.4) if i < on else _mat(Color(0.1, 0.11, 0.12))


# ---------------------------------------------------------------- 전등

func _build_light(sz: Vector3) -> void:
	_part(_rod(0.16, 0.2, 0.08), _at(0, 0.04, 0), DARK)
	_part(_rod(0.04, 0.05, sz.y - 0.2), _at(0, sz.y * 0.5, 0), STEEL)
	_part(_rod(0.08, 0.3, 0.18), _at(0, sz.y - 0.02, 0), DARK)
	var b := SphereMesh.new()
	b.radius = 0.13
	b.height = 0.26
	b.radial_segments = 12
	b.rings = 6
	bulb = _part(b, _at(0, sz.y - 0.14, 0), Color(0.75, 0.74, 0.7))
	bulb.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	glow = OmniLight3D.new()
	glow.position.y = sz.y - 0.24
	glow.light_color = WARM
	glow.light_energy = 0.0
	glow.shadow_enabled = false
	glow.visible = false
	add_child(glow)


## 촛대: 세 발 받침과 가지 셋, 굵은 초. 가운데 불꽃이 bulb다.
func _build_lantern(sz: Vector3) -> void:
	var iron := Color(0.13, 0.12, 0.11)
	for a in 3:
		var turn := Basis(Vector3.UP, a * TAU / 3.0)
		_part(_box(0.035, 0.035, 0.24), Transform3D(turn * Basis(Vector3.RIGHT, 0.35), turn * Vector3(0, 0.05, 0.11)), iron)
	_part(_rod(0.018, 0.022, sz.y - 0.35), _at(0, 0.08 + (sz.y - 0.35) * 0.5, 0), iron)
	_part(_box(0.34, 0.025, 0.025), _at(0, sz.y - 0.34, 0), iron)
	for x: float in [-0.16, 0.0, 0.16]:
		var y := sz.y - (0.3 if x != 0.0 else 0.25)
		_part(_rod(0.05, 0.03, 0.03), _at(x, y - 0.01, 0), iron)
		_part(_rod(0.026, 0.028, 0.16), _at(x, y + 0.08, 0), Color(0.88, 0.83, 0.7))
	var flames := SurfaceTool.new()
	flames.begin(Mesh.PRIMITIVE_TRIANGLES)
	for x: float in [-0.16, 0.0, 0.16]:
		var f := SphereMesh.new()
		f.radius = 0.016
		f.height = 0.06
		f.radial_segments = 8
		f.rings = 4
		flames.append_from(f, 0, _at(x, (0.03 if x == 0.0 else -0.02), 0))
	bulb = _part(flames.commit(), _at(0, sz.y - 0.06, 0), Color(0.3, 0.27, 0.22))
	bulb.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	glow = OmniLight3D.new()
	glow.position.y = sz.y + 0.05
	glow.light_color = Color(1.0, 0.72, 0.4)
	glow.light_energy = 0.0
	glow.shadow_enabled = false
	glow.visible = false
	add_child(glow)


## power 0~1 = 받은 전기(모자라면 어둡다). real = 실제 빛까지 켤지(멀리 있는 것은 갓만 빛난다).
func set_light(power: float, real: bool, reach: float, energy: float) -> void:
	lit = power > 0.05
	bulb.material_override = _mat(WARM, 3.0 if power > 0.6 else 1.2) if lit else _mat(Color(0.75, 0.74, 0.7))
	glow.visible = lit and real
	glow.omni_range = reach
	glow.light_energy = energy * power


# ---------------------------------------------------------------- 자동문 장치

func _build_opener(sz: Vector3) -> void:
	_part(_box(0.2, 0.05, 0.2), _at(0, 0.025, 0), DARK)
	_part(_box(0.07, sz.y - 0.24, 0.07), _at(0, (sz.y - 0.2) * 0.5, 0), STEEL)
	_part(_box(sz.x, 0.24, sz.z), _at(0, sz.y - 0.12, 0), Color(0.83, 0.62, 0.2))
	var lens := SphereMesh.new()
	lens.radius = 0.075
	lens.height = 0.15
	lens.radial_segments = 10
	lens.rings = 5
	eye = _part(lens, _at(0, sz.y - 0.12, -sz.z * 0.5), DARK)
	eye.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


## 눈 색: 꺼짐 검정, 살피는 중 파랑, 문을 연 동안 초록.
func set_eye(working: bool, sees: bool) -> void:
	eye.material_override = _mat(DARK) if not working else _mat(Color(0.3, 0.9, 0.4) if sees else Color(0.3, 0.6, 1.0), 2.0)


# ---------------------------------------------------------------- 전기 울타리

func _build_fence(sz: Vector3) -> void:
	var post := WOOD
	var tip := SphereMesh.new()
	tip.radius = 0.045
	tip.height = 0.09
	tip.radial_segments = 8
	tip.rings = 4
	for x: float in [-1.0, 0.0, 1.0]:
		var at := x * (sz.x * 0.5 - 0.06)
		_part(_box(0.1, sz.y, 0.1), _at(at, sz.y * 0.5, 0), post)
		for i in 4:
			var knob := _part(tip, _at(at, 0.3 + i * (sz.y - 0.45) / 3.0, -0.07), Color(0.86, 0.84, 0.78))
			knob.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			insulators.append(knob)
	var along := Basis(Vector3.BACK, PI * 0.5)
	for i in 4:
		_part(_rod(0.009, 0.009, sz.x, 5), _at(0, 0.3 + i * (sz.y - 0.45) / 3.0, -0.1, along), STEEL)
	var sign_at := Vector3(sz.x * 0.25, sz.y * 0.62, -0.115)
	_part(_box(0.3, 0.24, 0.012), Transform3D(Basis(), sign_at), Color(0.93, 0.76, 0.13))
	for e: Array in [[Vector3(0.02, 0.045, -0.01), 0.45], [Vector3(-0.02, -0.045, -0.01), 0.45], [Vector3(0, 0, -0.01), -0.9]]:  # 번개 표시
		_part(_box(0.022, 0.1, 0.006), Transform3D(Basis(Vector3.BACK, -float(e[1])), sign_at + (e[0] as Vector3)), DARK)


func set_live(on: bool) -> void:
	if on == live:
		return
	live = on
	for k in insulators:
		k.material_override = _mat(Color(0.45, 0.75, 1.0), 2.2) if on else _mat(Color(0.86, 0.84, 0.78))


# ---------------------------------------------------------------- 감지 센서

func _build_sensor(sz: Vector3) -> void:
	for a in 3:  # 세 다리
		var turn := Basis(Vector3.UP, a * TAU / 3.0)
		_part(_box(0.04, 0.62, 0.04), Transform3D(turn * Basis(Vector3.RIGHT, 0.45), turn * Vector3(0, 0.28, 0.13)), DARK)
	_part(_rod(0.035, 0.035, sz.y - 0.65), _at(0, 0.5 + (sz.y - 0.65) * 0.5, 0), STEEL)
	_part(_rod(0.13, 0.15, 0.2), _at(0, sz.y - 0.16, 0), Color(0.36, 0.42, 0.36))
	var dome := SphereMesh.new()
	dome.radius = 0.12
	dome.height = 0.12
	dome.is_hemisphere = true
	dome.radial_segments = 14
	dome.rings = 5
	eye = _part(dome, _at(0, sz.y - 0.06, 0), DARK)
	eye.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_part(_rod(0.006, 0.01, 0.4, 5), _at(0.1, sz.y + 0.05, 0.05), STEEL)


# ---------------------------------------------------------------- 경보기

func _build_alarm(sz: Vector3) -> void:
	_part(_box(0.34, 0.06, 0.34), _at(0, 0.03, 0), DARK)
	_part(_rod(0.045, 0.06, sz.y - 0.3), _at(0, (sz.y - 0.3) * 0.5, 0), STEEL)
	for side: float in [-1.0, 1.0]:  # 나팔 둘
		var horn := _rod(0.17, 0.045, 0.3, 14)
		_part(horn, _at(side * 0.2, sz.y - 0.48, 0, Basis(Vector3.BACK, -side * PI * 0.5)), Color(0.78, 0.76, 0.7))
	_part(_box(0.2, 0.2, 0.2), _at(0, sz.y - 0.42, 0), Color(0.5, 0.16, 0.13))
	beacon = _part(_rod(0.075, 0.09, 0.17), _at(0, sz.y - 0.16, 0), Color(0.45, 0.1, 0.08))
	beacon.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_part(_rod(0.06, 0.1, 0.04), _at(0, sz.y - 0.05, 0), DARK)
	beacon_light = OmniLight3D.new()
	beacon_light.position.y = sz.y - 0.1
	beacon_light.light_color = Color(1.0, 0.2, 0.12)
	beacon_light.omni_range = 9.0
	beacon_light.light_energy = 2.5
	beacon_light.visible = false
	add_child(beacon_light)


## 울리는 동안 부를 때마다 켜짐과 꺼짐을 바꾼다(번쩍임). 소리가 멎은 사이에는 켜 둔다.
func set_beacon(ringing: bool, sounding: bool) -> void:
	var on := ringing and (not sounding or not beacon_light.visible)
	beacon_light.visible = on
	beacon.material_override = _mat(Color(1.0, 0.18, 0.1), 3.0) if on else _mat(Color(0.45, 0.1, 0.08))


# ---------------------------------------------------------------- 자원 분류기

func _build_sorter(sz: Vector3) -> void:
	var body := Color(0.33, 0.45, 0.52)
	_part(_box(sz.x, 0.16, sz.z), _at(0, 0.08, 0), DARK)
	_part(_box(sz.x * 0.72, sz.y - 0.3, sz.z * 0.72), _at(0, 0.16 + (sz.y - 0.3) * 0.5, 0), body)
	_part(_box(sz.x * 0.8, 0.1, sz.z * 0.8), _at(0, sz.y - 0.12, 0), body.darkened(0.35))
	_part(_rod(0.3, 0.16, 0.16, 4), _at(0, sz.y - 0.01, 0, Basis(Vector3.UP, PI * 0.25)), STEEL)  # 위 깔때기
	var marks := [Color(0.86, 0.55, 0.2), Color(0.35, 0.7, 0.4), Color(0.3, 0.55, 0.9), Color(0.8, 0.78, 0.35)]
	for i in 4:  # 네 방향 출구: 색 띠와 어두운 입구
		var turn := Basis(Vector3.UP, i * PI * 0.5)
		_part(_box(0.5, 0.34, 0.06), Transform3D(turn, turn * Vector3(0, 0.55, -sz.z * 0.36 - 0.02)), STEEL)
		_part(_box(0.4, 0.24, 0.06), Transform3D(turn, turn * Vector3(0, 0.55, -sz.z * 0.36 - 0.035)), DARK)
		_part(_box(0.5, 0.06, 0.07), Transform3D(turn, turn * Vector3(0, 0.77, -sz.z * 0.36 - 0.02)), marks[i])


# ---------------------------------------------------------------- 자동 벌목기

func _build_logger(sz: Vector3) -> void:
	var paint := Color(0.78, 0.45, 0.16)
	_part(_box(sz.x, 0.2, sz.z), _at(0, 0.1, 0), DARK)
	_part(_box(0.74, 0.7, 0.62), _at(0.12, 0.55, 0.22), paint)
	_part(_box(0.5, 0.3, 0.04), _at(0.12, 0.6, 0.55), DARK)
	_part(_rod(0.09, 0.12, sz.y - 0.4), _at(-0.36, 0.2 + (sz.y - 0.4) * 0.5, 0), STEEL)
	_part(_box(0.14, 0.14, 1.0), _at(-0.36, sz.y - 0.22, -0.32), paint)  # 톱을 든 팔
	_part(_box(0.05, 0.05, 0.9), Transform3D(Basis(Vector3.RIGHT, 0.7), Vector3(-0.36, sz.y - 0.52, -0.3)), STEEL)
	rotor = Node3D.new()
	rotor.position = Vector3(-0.36, sz.y - 0.36, -0.82)
	add_child(rotor)
	var flat := Basis(Vector3.RIGHT, PI * 0.5)
	_part(_rod(0.36, 0.36, 0.025, 24), _at(0, 0, 0, flat), Color(0.75, 0.77, 0.78), rotor)
	_part(_rod(0.07, 0.07, 0.1, 10), _at(0, 0, 0, flat), DARK, rotor)
	for i in 14:  # 톱니
		var turn := Basis(Vector3.BACK, TAU * i / 14.0)
		_part(_box(0.05, 0.07, 0.02), Transform3D(turn * Basis(Vector3.BACK, 0.5), turn * Vector3(0, 0.37, 0)), STEEL, rotor)
	for i in 5:  # 쌓인 통나무
		var row := i / 3
		_part(_rod(0.09, 0.09, 0.9, 9), _at(0.42 - (i % 3) * 0.19 - row * 0.1, 0.29 + row * 0.16, -0.24, Basis(Vector3.RIGHT, PI * 0.5)), WOOD)


## 일하는 동안 톱날이 돈다.
func set_saw(on: bool) -> void:
	spin_goal = FULL_SPIN * 2.0 if on else 0.0
	if on or spin > 0.01:
		set_process(true)


# ---------------------------------------------------------------- 양수기

func _build_pump() -> void:
	var blue := Color(0.22, 0.42, 0.56)
	_part(_box(1.1, 0.14, 1.1), _at(0, 0.07, 0), DARK)
	_part(_rod(0.26, 0.26, 0.62, 16), _at(0.18, 0.5, 0.12), blue)
	_part(_rod(0.16, 0.26, 0.14, 16), _at(0.18, 0.88, 0.12), blue.lightened(0.15))
	_part(_rod(0.17, 0.17, 0.44, 12), _at(-0.28, 0.42, 0.12, Basis(Vector3.BACK, PI * 0.5)), Color(0.4, 0.43, 0.45))  # 전동기
	_part(_rod(0.075, 0.075, 0.52, 12), _at(0.18, 0.42, -0.34, Basis(Vector3.RIGHT, PI * 0.5)), STEEL)  # 물을 빠는 관
	_part(_rod(0.075, 0.075, 0.4, 12), _at(0.18, 0.24, -0.58), STEEL)
	_part(_rod(0.11, 0.11, 0.05, 12), _at(0.18, 0.42, -0.5, Basis(Vector3.RIGHT, PI * 0.5)), DARK)
	_part(_rod(0.05, 0.05, 0.24, 10), _at(0.18, 1.04, 0.12), STEEL)
	var wheel := TorusMesh.new()
	wheel.inner_radius = 0.09
	wheel.outer_radius = 0.13
	wheel.rings = 14
	wheel.ring_segments = 6
	_part(wheel, _at(0.18, 1.16, 0.12), Color(0.75, 0.2, 0.15))


# ---------------------------------------------------------------- 정수기

func _build_purifier(sz: Vector3) -> void:
	_part(_box(sz.x, 0.16, sz.z), _at(0, 0.08, 0), DARK)
	var tank := Color(0.72, 0.77, 0.79)
	var waters := [Color(0.36, 0.42, 0.28), Color(0.13, 0.13, 0.14), Color(0.35, 0.68, 0.9)]  # 흐린 물 → 숯 → 맑은 물
	for i in 3:
		var x := (i - 1) * 0.37
		_part(_rod(0.16, 0.16, 1.1, 14), _at(x, 0.72, 0.06), tank)
		_part(_box(0.1, 0.72, 0.03), _at(x, 0.72, -0.1), waters[i])  # 들여다보는 창
		_part(_rod(0.17, 0.17, 0.05, 14), _at(x, 1.29, 0.06), STEEL)
		_part(_rod(0.035, 0.035, 0.16, 8), _at(x, 1.38, 0.06), STEEL)
	_part(_rod(0.035, 0.035, 0.74, 8), _at(0, 1.46, 0.06, Basis(Vector3.BACK, PI * 0.5)), STEEL)
	_part(_box(0.05, sz.y - 0.2, 0.05), _at(-sz.x * 0.5 + 0.05, sz.y * 0.5, 0.36), STEEL)
	_part(_box(0.05, sz.y - 0.2, 0.05), _at(sz.x * 0.5 - 0.05, sz.y * 0.5, 0.36), STEEL)
	_part(_box(sz.x, 0.3, 0.05), _at(0, sz.y - 0.2, 0.36), Color(0.3, 0.48, 0.58))
