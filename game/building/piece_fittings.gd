## 건축물에 달린 것의 겉모습: 기계 몸체·간판·등·보관함·침대·텃밭·화로·불.
class_name PieceFittings
extends RefCounted

var piece: StructurePiece

var _model_parts: Array[MeshInstance3D] = []
# --- 기계 모양(보이기만 함) ---

static var _plain_mats: Dictionary = {}

## 보관함 앞면 글씨의 자리: [높이 비율, 앞으로 띄우는 거리(m)]
const SIGN_AT := {"storage": [0.55, 0.012], "storage_big": [0.9, 0.012], "shelf": [0.97, 0.0]}
const SIGN_VIEW := 14.0
var board: Label3D
static var _frames: Dictionary = {}  # 크기 -> 메시

const SOIL_DRY := Color(0.47, 0.35, 0.23)
const SOIL_WET := Color(0.22, 0.15, 0.1)


func _init(o: StructurePiece) -> void:
	piece = o


## 무늬 없는 색 재질(흙·잎·불빛).
static func _flat_mat(c: Color, emissive := false) -> StandardMaterial3D:
	var key := "%s|%s" % [c.to_html(), emissive]
	if not _plain_mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.8
		if emissive:
			m.emission_enabled = true
			m.emission = c
			m.emission_energy_multiplier = 1.5
		_plain_mats[key] = m
	return _plain_mats[key]


## 기계에 덧붙이는 조각. coat = 겉면(SurfaceMaterials.COATS, 빈 글이면 무늬 없는 색).
func _detail(mesh: Mesh, xf: Transform3D, c: Color, parent: Node3D = null, coat := "paint") -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.transform = xf
	mi.material_override = _flat_mat(c) if coat.is_empty() else SurfaceMaterials.coated(coat, c)
	(parent if parent != null else piece).add_child(mi)
	return mi


func _paint_with(part: MeshInstance3D, coat: String, base: Color, dark := 0.0) -> void:
	piece._paint_part = part
	piece._paint_coat = coat
	piece._paint_base = base
	piece._paint_dark = dark


func build_machine_visual() -> void:
	var sz := MachineDB.size_of(piece.type)
	var dark := Color(0.16, 0.16, 0.17)
	var metal := Color(0.42, 0.45, 0.48)
	var parts := ModelLibrary.machine_parts(piece.type)
	if not parts.is_empty():
		# 모델이 있는 기계(작업대·모닥불): 상자 대신 모델(충돌은 상자 그대로)
		for mi in piece._meshes:
			mi.visible = false
		for p: Dictionary in parts:
			var mi := MeshInstance3D.new()
			mi.mesh = p["mesh"]
			mi.transform = p["xform"]
			mi.material_override = p.get("material")
			piece.add_child(mi)
			_model_parts.append(mi)
		if MachineDB.bench_level(piece.type) > 1:
			HomeLook.grow_bench(piece, sz, MachineDB.bench_level(piece.type))
		elif piece.type == "campfire":
			_build_fire(Vector3(0, sz.y * 0.6, 0), Vector3(0, sz.y + 0.5, 0))
		elif piece.type == "rain_collector":
			_build_collector(sz)
		return
	if HomeLook.build(piece, piece.type, sz):
		for mi in piece._meshes:
			mi.visible = false
		if piece.type == "fireplace":
			_build_fire(Vector3(0, 0.3, -0.16), Vector3(0, 0.6, -0.75))
			piece.fire_particles.emission_sphere_radius = 0.2
		return
	piece.power_look = PowerLook.make(piece.type, sz)
	if piece.power_look != null:
		for mi in piece._meshes:
			mi.visible = false
		piece.add_child(piece.power_look)
		if piece.type == "pot_tripod":
			for p: Dictionary in ModelLibrary.machine_parts("campfire"):
				_detail(p["mesh"], p["xform"], Color.WHITE).material_override = p.get("material")
			_build_fire(Vector3(0, 0.27, 0), Vector3(0, 0.95, 0))
		if piece.grounded and not piece.type in ["grow_lamp", "pot_tripod"]:
			var base := BoxMesh.new()
			base.size = Vector3(maxf(sz.x, 0.24) + 0.04, 0.6, maxf(sz.z, 0.24) + 0.04)
			_detail(base, Transform3D(Basis(), Vector3(0, -0.29, 0)), dark)
		return
	if piece.grounded:
		# 땅에 놓인 기계: 경사진 곳에서 바닥 틈이 보이지 않게 받침을 땅속까지
		var foot := BoxMesh.new()
		foot.size = Vector3(sz.x * 0.96, 0.7, sz.z * 0.96)
		_detail(foot, Transform3D(Basis(), Vector3(0, -0.3, 0)), dark)
	if piece.type in ["generator", "drill", "smelter", "assembler"]:
		_detail(_frame_mesh(sz), Transform3D.IDENTITY, Color(0.2, 0.21, 0.21))
	match piece.type:
		"generator":
			var pipe := CylinderMesh.new()
			pipe.radial_segments = 10
			pipe.rings = 1
			pipe.top_radius = 0.09
			pipe.bottom_radius = 0.09
			pipe.height = 0.7
			_detail(pipe, Transform3D(Basis(), Vector3(sz.x * 0.3, sz.y + 0.35, 0)), dark)
			var grill := BoxMesh.new()
			grill.size = Vector3(sz.x * 0.5, sz.y * 0.4, 0.04)
			_detail(grill, Transform3D(Basis(), Vector3(-sz.x * 0.15, sz.y * 0.5, sz.z * 0.5 + 0.02)), dark)
		"solar_panel":
			var cells := BoxMesh.new()
			cells.size = Vector3(sz.x * 0.94, 0.02, sz.z * 0.94)
			_detail(cells, Transform3D(Basis(), Vector3(0, sz.y + 0.005, 0)), Color(0.08, 0.13, 0.25), null, "")
		"power_pole":
			var bar := BoxMesh.new()
			bar.size = Vector3(1.2, 0.12, 0.12)
			_detail(bar, Transform3D(Basis(), Vector3(0, sz.y - 0.3, 0)), Color(0.35, 0.26, 0.17), null, "timber")
			var ins := CylinderMesh.new()
			ins.radial_segments = 10
			ins.rings = 1
			ins.top_radius = 0.05
			ins.bottom_radius = 0.07
			ins.height = 0.16
			for x: float in [-0.5, 0.5]:
				_detail(ins, Transform3D(Basis(), Vector3(x, sz.y - 0.16, 0)), Color(0.75, 0.75, 0.7))
		"drill":
			var bit := CylinderMesh.new()
			bit.radial_segments = 10
			bit.rings = 1
			bit.top_radius = 0.22
			bit.bottom_radius = 0.04
			bit.height = 0.9
			_detail(bit, Transform3D(Basis(), Vector3(0, -0.2, 0)), metal)
			var tower := BoxMesh.new()
			tower.size = Vector3(0.35, 1.0, 0.35)
			_detail(tower, Transform3D(Basis(), Vector3(0, sz.y + 0.5, 0)), Color(0.55, 0.44, 0.15))
		"furnace":
			_build_furnace(sz)
		"smelter":
			var chim := CylinderMesh.new()
			chim.radial_segments = 10
			chim.rings = 1
			chim.top_radius = 0.16
			chim.bottom_radius = 0.22
			chim.height = 1.0
			_detail(chim, Transform3D(Basis(), Vector3(-sz.x * 0.25, sz.y + 0.5, -sz.z * 0.25)), Color(0.35, 0.3, 0.27))
			var mouth := BoxMesh.new()
			mouth.size = Vector3(0.6, 0.45, 0.04)
			_detail(mouth, Transform3D(Basis(), Vector3(0, 0.6, sz.z * 0.5 + 0.02)), Color(0.9, 0.45, 0.1), null, "")
		"assembler":
			var top := BoxMesh.new()
			top.size = Vector3(sz.x * 0.6, 0.4, sz.z * 0.6)
			_detail(top, Transform3D(Basis(), Vector3(0, sz.y + 0.2, 0)), metal)
		"radio":
			# 무전기: 앞면(-Z, 지을 때 플레이어 쪽) 계기판, 뒤쪽 안테나 기둥과 꼭대기 붉은 등
			var panel := BoxMesh.new()
			panel.size = Vector3(sz.x * 0.8, sz.y * 0.45, 0.04)
			_detail(panel, Transform3D(Basis(), Vector3(0, sz.y * 0.6, -sz.z * 0.5 - 0.02)), Color(0.12, 0.16, 0.14))
			var dial := CylinderMesh.new()
			dial.radial_segments = 10
			dial.rings = 1
			dial.top_radius = 0.07
			dial.bottom_radius = 0.07
			dial.height = 0.05
			for x: float in [-0.25, 0.0, 0.25]:
				_detail(dial, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x, sz.y * 0.6, -sz.z * 0.5 - 0.05)), Color(0.75, 0.72, 0.6))
			var mast := CylinderMesh.new()
			mast.radial_segments = 8
			mast.rings = 1
			mast.top_radius = 0.025
			mast.bottom_radius = 0.05
			mast.height = 2.6
			_detail(mast, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 1.3, sz.z * 0.3)), metal)
			var bar := BoxMesh.new()
			bar.size = Vector3(0.7, 0.04, 0.04)
			_detail(bar, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 2.0, sz.z * 0.3)), metal)
			var beacon := SphereMesh.new()
			beacon.radial_segments = 8
			beacon.rings = 4
			beacon.radius = 0.07
			beacon.height = 0.14
			var bmi := _detail(beacon, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 2.65, sz.z * 0.3)), Color(1.0, 0.2, 0.15))
			bmi.material_override = _flat_mat(Color(1.0, 0.2, 0.15), true)
			bmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		"garden":
			_build_garden(sz)
		"bed":
			_build_bed(sz)
		"storage":
			var lid := BoxMesh.new()
			lid.size = Vector3(sz.x + 0.04, 0.08, sz.z + 0.04)
			_paint_with(_detail(lid, Transform3D(Basis(), Vector3(0, sz.y - 0.1, 0)), Color(0.35, 0.25, 0.15), null, "timber"), "timber", Color(0.35, 0.25, 0.15), 0.4)
		"caretaker":
			_build_cabinet(sz)
		"turret":
			piece.turret_head = Node3D.new()
			piece.turret_head.name = "Head"
			piece.turret_head.position = Vector3(0, sz.y + 0.2, 0)
			piece.add_child(piece.turret_head)
			var hb := BoxMesh.new()
			hb.size = Vector3(0.55, 0.38, 0.6)
			_detail(hb, Transform3D.IDENTITY, Color(0.3, 0.33, 0.36), piece.turret_head)
			var barrel := CylinderMesh.new()
			barrel.radial_segments = 10
			barrel.rings = 1
			barrel.top_radius = 0.05
			barrel.bottom_radius = 0.06
			barrel.height = 0.8
			_detail(barrel, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.03, -0.65)), dark, piece.turret_head)
			var flash := SphereMesh.new()
			flash.radial_segments = 8
			flash.rings = 4
			flash.radius = 0.14
			flash.height = 0.28
			piece.muzzle_flash = MeshInstance3D.new()
			piece.muzzle_flash.mesh = flash
			piece.muzzle_flash.position = Vector3(0, 0.03, -1.1)
			piece.muzzle_flash.material_override = _flat_mat(Color(1.0, 0.8, 0.3), true)
			piece.muzzle_flash.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			piece.muzzle_flash.visible = false
			piece.turret_head.add_child(piece.muzzle_flash)
	if piece.type != "power_pole" and piece.type != "bed":
		var top_y := sz.y + 0.07 if piece.type != "turret" else sz.y * 0.6
		var at := Vector3(sz.x * 0.35, top_y, sz.z * 0.5 + 0.03) if piece.type != "solar_panel" else Vector3(0.0, 0.6, 0.16)
		if piece.type == "furnace":
			at = Vector3(0.0, 0.73, -0.71)  # 아궁이 위
		add_lamp(at)


## 앞면(-Z)에 글씨를 적는다. 빈 글이면 지운다.
func set_sign(text: String) -> void:
	if text.is_empty():
		if board != null:
			board.queue_free()
			board = null
		return
	if board == null:
		var sz := MachineDB.size_of(piece.type)
		var at: Array = SIGN_AT.get(piece.type, [0.6, 0.03])
		board = Label3D.new()
		board.name = "Sign"
		board.font_size = 48
		board.pixel_size = 0.13 / 48.0
		board.outline_size = 12
		board.modulate = Color(0.96, 0.93, 0.84)
		board.outline_modulate = Color(0.08, 0.07, 0.06, 0.85)
		board.double_sided = false
		board.shaded = true
		board.position = Vector3(0, sz.y * float(at[0]), -sz.z * 0.5 - float(at[1]))
		board.rotation.y = PI
		board.visibility_range_end = SIGN_VIEW
		piece.add_child(board)
	board.text = text


## 상태등을 단다.
func add_lamp(at: Vector3) -> void:
	var lm := BoxMesh.new()
	lm.size = Vector3(0.14, 0.14, 0.06)
	piece.lamp = MeshInstance3D.new()
	piece.lamp.mesh = lm
	piece.lamp.position = at
	piece.lamp.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	piece.add_child(piece.lamp)
	set_lamp(Color(0.3, 0.3, 0.3))


## 큰 기계의 철제 틀: 모서리 기둥과 가로대, 옆면 가운데 보강대와 볼트, 뒷면 환기 살.
static func _frame_mesh(sz: Vector3) -> ArrayMesh:
	if _frames.has(sz):
		return _frames[sz]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var put := func(size: Vector3, at: Vector3) -> void:
		var b := BoxMesh.new()
		b.size = size
		st.append_from(b, 0, Transform3D(Basis(), at))
	var h := sz * 0.5
	const BAR := 0.08
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			put.call(Vector3(BAR, sz.y + 0.04, BAR), Vector3(x * h.x, h.y, z * h.z))
	for y: float in [0.04, sz.y - 0.01]:
		for s: float in [-1.0, 1.0]:
			put.call(Vector3(sz.x, BAR, BAR), Vector3(0, y, s * h.z))
			put.call(Vector3(BAR, BAR, sz.z), Vector3(s * h.x, y, 0))
	for s: float in [-1.0, 1.0]:
		put.call(Vector3(0.03, 0.06, sz.z), Vector3(s * (h.x + 0.012), sz.y * 0.55, 0))
		for i in 5:
			put.call(Vector3(0.025, 0.025, 0.025), Vector3(s * (h.x + 0.035), sz.y * 0.55, (i / 4.0 - 0.5) * sz.z * 0.86))
	for i in 6:
		put.call(Vector3(sz.x * 0.5, 0.025, 0.05), Vector3(0, sz.y * (0.3 + i * 0.075), -h.z - 0.015))
	st.index()
	_frames[sz] = st.commit()
	return _frames[sz]


## 기지 관리함: 문 두 짝 달린 장, 위에 얹은 선반과 앞에 걸린 망치.
func _build_cabinet(sz: Vector3) -> void:
	var wood := Color(0.52, 0.38, 0.23)
	var steel := Color(0.55, 0.6, 0.63)
	for x: float in [-1.0, 1.0]:
		var leaf := BoxMesh.new()
		leaf.size = Vector3(sz.x * 0.46, sz.y * 0.8, 0.04)
		_detail(leaf, Transform3D(Basis(), Vector3(x * sz.x * 0.24, sz.y * 0.5, -sz.z * 0.5 - 0.02)), wood, null, "timber")
		var knob := BoxMesh.new()
		knob.size = Vector3(0.03, 0.16, 0.04)
		_detail(knob, Transform3D(Basis(), Vector3(x * 0.05, sz.y * 0.5, -sz.z * 0.5 - 0.05)), steel)
	var top := BoxMesh.new()
	top.size = Vector3(sz.x + 0.1, 0.06, sz.z + 0.1)
	_detail(top, Transform3D(Basis(), Vector3(0, sz.y + 0.03, 0)), wood.darkened(0.3), null, "timber")
	var tilt := Basis(Vector3.BACK, 0.6)
	var at := Vector3(-sz.x * 0.24, sz.y * 0.68, -sz.z * 0.5 - 0.06)
	var handle := BoxMesh.new()
	handle.size = Vector3(0.035, 0.34, 0.03)
	_detail(handle, Transform3D(tilt, at), Color(0.72, 0.55, 0.33), null, "timber")
	var head := BoxMesh.new()
	head.size = Vector3(0.18, 0.07, 0.05)
	_detail(head, Transform3D(tilt, at + tilt * Vector3(0, 0.17, 0)), steel)
	for i in 3:  # 위에 쌓아 둔 판자
		var plank := BoxMesh.new()
		plank.size = Vector3(sz.x * 0.8, 0.05, 0.14)
		_detail(plank, Transform3D(Basis(Vector3.UP, 0.05 * (i - 1)), Vector3(0, sz.y + 0.085 + i * 0.05, 0.02 * i)), Color(0.66, 0.5, 0.31), null, "timber")


## 침대: 나무 틀(기본 상자) 위에 매트리스·베개·담요, 머리 쪽(+Z) 머리판.
func _build_bed(sz: Vector3) -> void:
	var mat := BoxMesh.new()
	mat.size = Vector3(sz.x * 0.9, 0.16, sz.z * 0.92)
	_detail(mat, Transform3D(Basis(), Vector3(0, sz.y + 0.08, 0)), Color(0.86, 0.84, 0.78), null, "cloth")
	var blanket := BoxMesh.new()
	blanket.size = Vector3(sz.x * 0.94, 0.06, sz.z * 0.55)
	_paint_with(_detail(blanket, Transform3D(Basis(), Vector3(0, sz.y + 0.18, -sz.z * 0.2)), Color(0.36, 0.42, 0.3), null, "cloth"), "cloth", Color(0.36, 0.42, 0.3))
	var pillow := BoxMesh.new()
	pillow.size = Vector3(sz.x * 0.6, 0.1, 0.32)
	_detail(pillow, Transform3D(Basis(), Vector3(0, sz.y + 0.21, sz.z * 0.36)), Color(0.93, 0.92, 0.88), null, "cloth")
	var head := BoxMesh.new()
	head.size = Vector3(sz.x, 0.55, 0.08)
	_detail(head, Transform3D(Basis(), Vector3(0, sz.y + 0.2, sz.z * 0.5 - 0.04)), Color(0.36, 0.25, 0.15), null, "timber")


## 텃밭: 나무 테두리 + 흙. 작물은 CropField가 그린다.
func _build_garden(sz: Vector3) -> void:
	var rim := BoxMesh.new()
	rim.size = Vector3(sz.x, 0.1, 0.1)
	var rim_c := Color(0.36, 0.25, 0.15)
	for zs: float in [-1.0, 1.0]:
		_detail(rim, Transform3D(Basis(), Vector3(0, sz.y + 0.03, zs * (sz.z * 0.5 - 0.05))), rim_c, null, "timber")
		_detail(rim, Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(zs * (sz.x * 0.5 - 0.05), sz.y + 0.03, 0)), rim_c, null, "timber")
	var soil := BoxMesh.new()
	soil.size = Vector3(sz.x - 0.2, 0.04, sz.z - 0.2)
	piece.garden_soil = _detail(soil, Transform3D(Basis(), Vector3(0, sz.y + 0.005, 0)), SOIL_DRY, null, "")
	piece.garden_soil.name = "Soil"
	set_soil(false)


## 텃밭·재배 상자의 흙이 젖었는가.
func set_soil(wet: bool) -> void:
	if piece.garden_soil != null:
		piece.garden_soil.material_override = _flat_mat(SOIL_WET if wet else SOIL_DRY)
	elif piece.power_look is FarmLook and (piece.power_look as FarmLook).soil != null:
		(piece.power_look as FarmLook).set_soil(wet)


## 빗물 받이: 통 위 깔때기와 수면, 앞쪽(-Z) 눈금.
func _build_collector(sz: Vector3) -> void:
	var funnel := CylinderMesh.new()
	funnel.radial_segments = 12
	funnel.rings = 1
	funnel.top_radius = 0.48
	funnel.bottom_radius = 0.26
	funnel.height = 0.22
	funnel.cap_top = false
	funnel.cap_bottom = false
	var fmi := _detail(funnel, Transform3D(Basis(), Vector3(0, sz.y + 0.1, 0)), Color(0.33, 0.37, 0.4))
	var fm := StandardMaterial3D.new()
	fm.albedo_color = Color(0.33, 0.37, 0.4)
	fm.roughness = 0.6
	fm.metallic = 0.4
	fm.cull_mode = BaseMaterial3D.CULL_DISABLED
	fmi.material_override = fm
	var water := CylinderMesh.new()
	water.radial_segments = 12
	water.rings = 1
	water.top_radius = 0.3
	water.bottom_radius = 0.3
	water.height = 0.02
	_detail(water, Transform3D(Basis(), Vector3(0, sz.y + 0.02, 0)), Color(0.18, 0.27, 0.32), null, "")
	var back := BoxMesh.new()
	back.size = Vector3(0.1, 0.72, 0.02)
	_detail(back, Transform3D(Basis(), Vector3(0, sz.y * 0.5, -sz.z * 0.5 + 0.01)), Color(0.12, 0.12, 0.12))
	piece.collector_gauge = Node3D.new()
	piece.collector_gauge.name = "Gauge"
	piece.collector_gauge.position = Vector3(0, sz.y * 0.5 - 0.34, -sz.z * 0.5 - 0.005)
	piece.add_child(piece.collector_gauge)
	var fill := BoxMesh.new()
	fill.size = Vector3(0.06, 0.68, 0.02)
	var gmi := _detail(fill, Transform3D(Basis(), Vector3(0, 0.34, 0)), Color(0.25, 0.6, 0.95), piece.collector_gauge)
	gmi.material_override = _flat_mat(Color(0.25, 0.6, 0.95), true)
	set_collector_fill(0.0)


## 빗물 받이가 찬 정도(0~1)를 앞쪽 눈금 높이로.
func set_collector_fill(fill: float) -> void:
	if piece.collector_gauge == null:
		return
	var f := clampf(fill, 0.0, 1.0)
	piece.collector_gauge.visible = f > 0.0
	piece.collector_gauge.scale = Vector3(1, maxf(0.02, f), 1)


## 돌 화로: 아래가 넓은 팔각 돌 몸통, 앞(-Z) 아궁이, 테두리와 굴뚝. 충돌은 상자 그대로.
func _build_furnace(sz: Vector3) -> void:
	for mi in piece._meshes:
		mi.visible = false
	var stone := SurfaceMaterials.get_material("stone_wall", 0.12)
	var trim := SurfaceMaterials.get_material("stone_trim", 0.2)
	var turn := Basis(Vector3.UP, PI / 8.0)
	# [윗반지름, 밑반지름, 높이, 가운데 높이, 재질]
	for r: Array in [[0.74, 0.76, 0.5, -0.03, trim], [0.5, 0.72, 0.95, 0.68, stone], [0.56, 0.56, 0.12, 1.2, trim], [0.2, 0.34, 0.45, 1.46, stone]]:
		var ring := CylinderMesh.new()
		ring.radial_segments = 8
		ring.rings = 1
		ring.top_radius = r[0]
		ring.bottom_radius = r[1]
		ring.height = r[2]
		_detail(ring, Transform3D(turn, Vector3(0, r[3], 0)), Color.WHITE).material_override = r[4]
	var frame := BoxMesh.new()
	frame.size = Vector3(0.66, 0.56, 0.16)
	_detail(frame, Transform3D(Basis(), Vector3(0, 0.5, -0.62)), Color.WHITE).material_override = trim
	var hole := BoxMesh.new()
	hole.size = Vector3(0.44, 0.36, 0.02)
	_detail(hole, Transform3D(Basis(), Vector3(0, 0.46, -0.705)), Color(0.05, 0.045, 0.04))
	_build_fire(Vector3(0, 0.36, -0.74), Vector3(0, 0.6, -1.0))
	piece.fire_particles.emission_sphere_radius = 0.11
	piece.fire_particles.scale_amount_max = 1.0


## 불꽃과 불빛. flame_at = 불꽃 자리, light_at = 빛 자리(부품 기준).
func _build_fire(flame_at: Vector3, light_at: Vector3) -> void:
	piece.fire_light = OmniLight3D.new()
	piece.fire_light.name = "FireLight"
	piece.fire_light.light_color = Color(1.0, 0.6, 0.25)
	piece.fire_light.light_energy = 1.6
	piece.fire_light.omni_range = 7.0
	piece.fire_light.shadow_enabled = false
	piece.fire_light.position = light_at
	piece.fire_light.visible = false
	piece.add_child(piece.fire_light)
	piece.fire_particles = CPUParticles3D.new()
	piece.fire_particles.name = "Flames"
	piece.fire_particles.amount = 24
	piece.fire_particles.lifetime = 0.6
	piece.fire_particles.direction = Vector3.UP
	piece.fire_particles.spread = 10.0
	piece.fire_particles.gravity = Vector3(0, 1.0, 0)
	piece.fire_particles.initial_velocity_min = 0.3
	piece.fire_particles.initial_velocity_max = 0.6
	piece.fire_particles.emission_shape = CPUParticles3D.EMISSION_SHAPE_SPHERE
	piece.fire_particles.emission_sphere_radius = 0.16
	piece.fire_particles.scale_amount_min = 0.8
	piece.fire_particles.scale_amount_max = 1.4
	var taper := Curve.new()  # 위로 갈수록 작아지는 불꽃
	taper.add_point(Vector2(0.0, 1.0))
	taper.add_point(Vector2(1.0, 0.25))
	piece.fire_particles.scale_amount_curve = taper
	var ramp := Gradient.new()
	ramp.set_color(0, Color(1.0, 0.85, 0.35, 1.0))
	ramp.set_color(1, Color(0.9, 0.2, 0.05, 0.0))
	piece.fire_particles.color_ramp = ramp
	var fm := BoxMesh.new()
	fm.size = Vector3(0.12, 0.12, 0.12)
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	mat.vertex_color_is_srgb = true  # 색 띠는 sRGB 값(없으면 하얗게 바래 보임)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.disable_fog = true
	fm.material = mat
	piece.fire_particles.mesh = fm
	piece.fire_particles.position = flame_at
	piece.fire_particles.emitting = false
	piece.fire_particles.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	piece.add_child(piece.fire_particles)


func set_fire(on: bool) -> void:
	if piece.fire_light != null:
		piece.fire_light.visible = on
		piece.fire_particles.emitting = on


func is_fire_on() -> bool:
	return piece.fire_light != null and piece.fire_light.visible


## 상태등 색(초록 작동, 노랑 대기, 빨강 전력·연료 없음, 회색 꺼짐).
func set_lamp(c: Color) -> void:
	if piece.lamp != null:
		piece.lamp.material_override = _flat_mat(c, true)
