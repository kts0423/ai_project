## 손에 드는 물건 모델을 만든다(개발용): Poly Haven(CC0) 스캔 모델은 줄이고 방향을 맞추고, 나머지는 단순한 부품에 사진 재질을 입혀 조립한다.
## 실행: godot --headless --path . -s res://tools/art/build_held.gd -- <원본 폴더> [id …]
## 결과: assets/models/held/<id>.res. 좌표: 원점 = 오른손이 쥔 곳, -Z = 앞(날·총구), +Y = 위(총의 가늠쇠 쪽).
extends "res://tools/art/scan_tool.gd"

const OUT := "res://assets/models/held/"
const TEX := "res://assets/textures/held/"
## 스캔 모델의 축 → 손 물건의 축
const TOOL_AXES := Basis(Vector3(-1, 0, 0), Vector3(0, 0, -1), Vector3(0, -1, 0))  # 자루 +Y → 앞, 날 +Z → 아래
const PICK_AXES := Basis(Vector3(0, -1, 0), Vector3(0, 0, -1), Vector3(1, 0, 0))  # 자루 +Y → 앞, 날 ±X → 위아래
const GUN_AXES := Basis(Vector3(0, 0, -1), Vector3(0, 1, 0), Vector3(1, 0, 0))  # 총구 +X → 앞

func _init() -> void:
	var args := OS.get_cmdline_user_args()
	src = args[0]
	tex_dir = TEX
	DirAccess.make_dir_recursive_absolute(OUT)
	var jobs := {
		"rifle": _rifle.bind(false), "sniper_rifle": _rifle.bind(true), "pistol": _pistol, "shotgun": _shotgun, "smg": _smg,
		"iron_axe": _tool.bind("wooden_axe", "axe_a", TOOL_AXES, 0.17, 0.92, 2600), "fire_axe": _fire_axe,
		"iron_pickaxe": _tool.bind("picke_dirty_01", "pickaxe", PICK_AXES, 0.36, 0.72, 2600),
		"hammer": _tool.bind("cross_pein_hammer", "hammer", PICK_AXES, 0.075, 1.0, 1600),
		"knife": _tool.bind("machete", "machete", TOOL_AXES, 0.115, 0.52, 1600),
		"barbed_bat": _bat.bind(true), "saw_bat": _bat.bind(false), "spear": _spear, "wood_club": _club, "pipe": _pipe,
		"stone_axe": _stone_axe, "stone_pickaxe": _stone_pickaxe, "pipe_bomb": _bomb,
	}
	for id: String in jobs:
		if args.size() > 1 and not args.has(id):
			continue
		var mesh: ArrayMesh = jobs[id].call()
		var tris := 0
		for s in mesh.get_surface_count():
			tris += mesh.surface_get_array_index_len(s) / 3
		ResourceSaver.save(mesh, OUT + id + ".res", ResourceSaver.FLAG_COMPRESS)
		print("%s: 면 %d, 삼각형 %d, 상자 %s ~ %s" % [id, mesh.get_surface_count(), tris, mesh.get_aabb().position.snappedf(0.001), mesh.get_aabb().end.snappedf(0.001)])
	quit()


# ---------------------------------------------------------------- 재질

func _steel(tint := Color(0.62, 0.64, 0.68)) -> StandardMaterial3D:
	return _mat("steel", Color(tint.r * 2.1, tint.g * 2.1, tint.b * 2.1), 0.46, 0.45)


func _rusty(tint := Color(0.75, 0.72, 0.70)) -> StandardMaterial3D:
	return _mat("rust", tint, 0.62, 0.3)


func _wood(tint := Color(0.86, 0.66, 0.46)) -> StandardMaterial3D:
	return _mat("raw_wood", tint, 0.85)


func _stock() -> StandardMaterial3D:
	return _mat("stock_wood", Color(1.15, 1.0, 0.85), 0.55)


func _wrap(tint := Color(0.42, 0.36, 0.28)) -> StandardMaterial3D:
	var key := "wrap%s" % tint
	if not mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_texture = load("res://assets/textures/hands/cloth.jpg")
		m.albedo_color = tint * 1.6
		m.normal_enabled = true
		m.normal_texture = load("res://assets/textures/hands/cloth_nor.jpg")
		m.roughness = 0.95
		mats[key] = m
	return mats[key]


# ---------------------------------------------------------------- 스캔 모델

## 삼각형을 limit개 아래로 줄이고 변환해 넣는다.
func _add_scan(mesh: ArrayMesh, entry: Array, xf: Transform3D, limit: int, mat: Material, color_of := Callable()) -> void:
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, entry[0])
	im.generate_lods(60.0, 60.0, [])
	var a := im.get_surface_arrays(0)
	var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX]
	for l in im.get_surface_lod_count(0):
		if ix.size() / 3 <= limit:
			break
		ix = im.get_surface_lod_indices(0, l)
	var full := xf * (entry[1] as Transform3D)
	var nb := full.basis.inverse().transposed()
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in ix:
		var p := full * (a[Mesh.ARRAY_VERTEX] as PackedVector3Array)[i]
		st.set_normal((nb * (a[Mesh.ARRAY_NORMAL] as PackedVector3Array)[i]).normalized())
		st.set_uv((a[Mesh.ARRAY_TEX_UV] as PackedVector2Array)[i])
		if color_of.is_valid():
			st.set_color(color_of.call(p))
		st.add_vertex(p)
	st.index()
	st.generate_tangents()
	st.commit(mesh)
	mesh.surface_set_material(mesh.get_surface_count() - 1, mat)


## 자루 끝에서 grip(m, 원본 크기)만큼 올라간 곳의 자루 가운데가 원점에 오는 변환.
func _grip_xform(entry: Array, axes: Basis, grip: float, scale: float) -> Transform3D:
	var v: PackedVector3Array = (entry[1] as Transform3D) * (entry[0][Mesh.ARRAY_VERTEX] as PackedVector3Array)
	var low := INF
	for p in v:
		low = minf(low, p.y)
	var box := AABB()
	var first := true
	for p in v:
		if absf(p.y - low - grip) < 0.03:
			box = AABB(p, Vector3.ZERO) if first else box.expand(p)
			first = false
	var c := box.get_center()
	return Transform3D(axes * Basis.from_scale(Vector3.ONE * scale), Vector3.ZERO) * Transform3D(Basis(), -Vector3(c.x, low + grip, c.z))


func _tool(asset: String, tex: String, axes: Basis, grip: float, scale: float, limit: int) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var entry: Array = _nodes(asset).values()[0]
	_add_scan(mesh, entry, _grip_xform(entry, axes, grip, scale), limit, _mat(tex))
	return mesh


## 소방 도끼: 같은 도끼에 머리만 붉은 칠.
func _fire_axe() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var entry: Array = _nodes("wooden_axe_02").values()[0]
	var xf := _grip_xform(entry, TOOL_AXES, 0.22, 1.05)
	var paint := func(p: Vector3) -> Color:
		if p.z > -0.375:
			return Color(0.34, 0.34, 0.34)
		return Color(1.0, 0.085, 0.06) if p.y > -0.115 else Color(0.62, 0.62, 0.64)
	_add_scan(mesh, entry, xf, 2400, _mat("axe_b", Color(3.0, 3.0, 3.0), 1.0, 0.0, true), paint)
	return mesh


func _rifle(scoped: bool) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var nodes := _nodes("bolt_action_rifle_7_62")
	var xf := Transform3D(GUN_AXES, Vector3.ZERO) * Transform3D(Basis(), Vector3(0.352, 0.038, 0.0))
	var gun := {"rifle": _mat("rifle"), "scope": _mat("scope")}
	for n: String in nodes:
		var part := n.trim_prefix("bolt_action_rifle_7_62")
		if part.contains("bullet") or (part in ["_scope", "_wrap"] and not scoped):
			continue
		var limit: int = {"": 5200, "_scope": 2600, "_wrap": 1200}.get(part, 900)
		_add_scan(mesh, nodes[n], xf, limit, gun["scope" if part in ["_scope", "_wrap"] else "rifle"])
	return _merged(mesh)


func _pistol() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var nodes := _nodes("service_pistol")
	var xf := Transform3D(GUN_AXES, Vector3.ZERO) * Transform3D(Basis(), Vector3(0.024, -0.004, 0.0))
	for part: String in ["pistol_a", "slide_a", "hammer_a", "trigger_a"]:
		_add_scan(mesh, nodes["service_pistol_" + part], xf, 3600, _mat("pistol"))
	return _merged(mesh)


## 야구 방망이에 가시철사를 감거나 톱날을 박는다.
func _bat(barbed: bool) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var entry: Array = _nodes("baseball_bat").values()[0]
	_add_scan(mesh, entry, _grip_xform(entry, TOOL_AXES, 0.20, 0.9), 1400, _mat("bat"))
	var k := Kit.new()
	if barbed:
		var pts := PackedVector3Array()
		for i in 113:
			var t := i / 112.0
			var a := t * TAU * 7.0 + 0.35 * sin(t * 31.0)
			var z := lerpf(-0.30, -0.60, t) + 0.010 * sin(t * 47.0)
			var r := lerpf(0.0275, 0.0315, t)
			pts.append(Vector3(cos(a) * r, sin(a) * r, z))
			if i % 4 == 2:
				for s: float in [-1.0, 1.0]:
					var out := Vector3(cos(a + s * 0.35), sin(a + s * 0.35), 0.35 * s).normalized()
					k.cone(_steel(), Vector3(cos(a) * r, sin(a) * r, z), out, 0.0016, 0.017)
		k.wire(_steel(Color(0.7, 0.6, 0.52)), pts, 0.0013, 4)
	else:
		for side: float in [0.0, 1.0]:  # 둥근 톱날 두 장
			var c := Vector3(0, 0, -0.40 - side * 0.125)
			k.plate(_rusty(Color(0.95, 0.9, 0.86)), _saw_blade(0.066, 22), Transform3D(Basis(), c), 0.0026)
			k.lathe(_steel(), c + Vector3(-0.034, 0, 0), c + Vector3(0.034, 0, 0), [[0.0, 0.009], [0.1, 0.011], [0.9, 0.011], [1.0, 0.009]], 8)
	k.commit_to(mesh)
	return mesh


func _saw_blade(r: float, teeth: int) -> PackedVector2Array:
	var out := PackedVector2Array()
	for i in teeth:
		var a := TAU * i / teeth
		out.append(Vector2(cos(a), sin(a)) * r * 0.84)
		out.append(Vector2(cos(a + 0.05), sin(a + 0.05)) * r)
	return out


# ---------------------------------------------------------------- 조립한 물건

func _spear() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var k := Kit.new()
	k.limb(_wood(), Vector3(0, 0, 0.40), Vector3(0, 0, -0.56), 0.0145, 0.0125, 0.003, 11, 26)
	k.wraps(_wrap(), Vector3(0, 0, -0.47), Vector3(0, 0, -0.565), 0.0155, 7, 0.0042)
	k.wraps(_wrap(Color(0.30, 0.22, 0.15)), Vector3(0, 0, 0.055), Vector3(0, 0, -0.055), 0.0145, 11, 0.0038)
	k.commit_to(mesh)
	# 날: 큰 칼의 날 부분을 떼어 묶은 모양
	var entry: Array = _nodes("machete").values()[0]
	var xf := Transform3D(TOOL_AXES * Basis.from_scale(Vector3(1.3, 0.62, 0.72)), Vector3.ZERO)
	var v: PackedVector3Array = xf * (entry[0][Mesh.ARRAY_VERTEX] as PackedVector3Array)
	var box := AABB(v[0], Vector3.ZERO)
	for p in v:
		box = box.expand(p)
	xf.origin = Vector3(-box.get_center().x, -box.get_center().y - 0.001, -0.76 - box.position.z)
	_add_scan(mesh, _cut(entry, xf, -0.485), xf, 900, _mat("machete"))
	return mesh


## 변환한 뒤 z가 limit보다 앞쪽인 삼각형만 남긴다.
func _cut(entry: Array, xf: Transform3D, limit: float) -> Array:
	var a: Array = (entry[0] as Array).duplicate()
	var v: PackedVector3Array = xf * (a[Mesh.ARRAY_VERTEX] as PackedVector3Array)
	var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX]
	var keep := PackedInt32Array()
	for t in range(0, ix.size(), 3):
		if v[ix[t]].z < limit and v[ix[t + 1]].z < limit and v[ix[t + 2]].z < limit:
			keep.append_array([ix[t], ix[t + 1], ix[t + 2]])
	a[Mesh.ARRAY_INDEX] = keep
	return [a, entry[1]]


func _club() -> ArrayMesh:
	var k := Kit.new()
	k.limb(_wood(Color(0.72, 0.52, 0.34)), Vector3(0, 0, 0.11), Vector3(0, 0, -0.46), 0.0170, 0.0400, 0.0055, 29, 24)
	k.wraps(_wrap(), Vector3(0, 0, 0.075), Vector3(0, 0, -0.065), 0.0190, 13, 0.0044)
	for i in 7:  # 박은 못
		var a := i * 2.4
		var d := Vector3(cos(a), sin(a), 0.0)
		k.cone(_steel(), d * 0.030 + Vector3(0, 0, -0.33 - 0.016 * i), d, 0.0022, 0.034)
	return k.commit_to(ArrayMesh.new())


func _pipe() -> ArrayMesh:
	var k := Kit.new()
	k.pipe(_rusty(), Vector3(0, 0, 0.12), Vector3(0, 0, -0.56), 0.0165, 0.0030, 14)
	k.pipe(_steel(Color(0.5, 0.48, 0.46)), Vector3(0, 0, -0.44), Vector3(0, 0, -0.51), 0.0225, 0.005, 14)
	k.pipe(_steel(Color(0.5, 0.48, 0.46)), Vector3(0, 0, -0.505), Vector3(0, 0, -0.52), 0.0255, 0.007, 6)
	k.pipe(_rusty(), Vector3(0, 0, 0.12), Vector3(0, 0, 0.102), 0.0195, 0.005, 8)
	k.wraps(_wrap(), Vector3(0, 0, 0.070), Vector3(0, 0, -0.070), 0.0170, 13, 0.0044)
	return k.commit_to(ArrayMesh.new())


func _stone_axe() -> ArrayMesh:
	var k := Kit.new()
	k.limb(_wood(), Vector3(0, 0, 0.12), Vector3(0, 0.004, -0.42), 0.0165, 0.0150, 0.0035, 5, 20)
	k.rock(0, Transform3D(Basis.from_euler(Vector3(0.12, 0, 0)) * Basis.from_scale(Vector3(0.030, 0.160, 0.036)), Vector3(0, -0.122, -0.345)))
	k.lash(_wrap(), Vector3(0, 0.002, -0.345), 0.021, 0.030)
	return k.commit_to(ArrayMesh.new())


func _stone_pickaxe() -> ArrayMesh:
	var k := Kit.new()
	k.limb(_wood(), Vector3(0, 0, 0.14), Vector3(0, 0.0, -0.44), 0.0170, 0.0155, 0.0035, 8, 20)
	for s: float in [-1.0, 1.0]:  # 위아래로 뻗은 뾰족한 돌
		k.spike(Vector3(0, 0.012 * s, -0.375), Vector3(0, s, 0.22).normalized(), 0.205, 0.027, 0.020)
	k.lash(_wrap(), Vector3(0, 0, -0.375), 0.022, 0.026)
	return k.commit_to(ArrayMesh.new())


func _bomb() -> ArrayMesh:
	var k := Kit.new()
	k.pipe(_rusty(), Vector3(0, 0, 0.078), Vector3(0, 0, -0.078), 0.0235, 0.003, 14)
	for s: float in [-1.0, 1.0]:
		k.lathe(_steel(Color(0.5, 0.48, 0.46)), Vector3(0, 0, 0.066 * s), Vector3(0, 0, 0.094 * s), [[0.0, 0.0285], [0.12, 0.0300], [0.85, 0.0300], [1.0, 0.0260]], 6)
	k.wraps(_wrap(Color(0.42, 0.13, 0.09)), Vector3(0, 0, 0.034), Vector3(0, 0, -0.030), 0.0240, 5, 0.0075)
	k.wire(_wrap(Color(0.6, 0.55, 0.42)), PackedVector3Array([Vector3(0, 0.012, -0.088), Vector3(0, 0.020, -0.105), Vector3(0.006, 0.034, -0.116), Vector3(0.004, 0.052, -0.118)]), 0.0024, 5)
	return k.commit_to(ArrayMesh.new())


## 직접 만든 펌프식 산탄총: 수도관 총열과 탄창관, 철판 몸통, 깎은 나무 개머리판과 펌프 손잡이.
func _shotgun() -> ArrayMesh:
	var k := Kit.new()
	var barrel := Vector3(0, 0.082, 0)
	var tube := Vector3(0, 0.046, 0)
	k.pipe(_steel(), barrel + Vector3(0, 0, -0.18), barrel + Vector3(0, 0, -0.66), 0.0135, 0.0028, 16)
	k.pipe(_rusty(), barrel + Vector3(0, 0, -0.600), barrel + Vector3(0, 0, -0.655), 0.0158, 0.003, 16)
	k.pipe(_steel(Color(0.55, 0.55, 0.57)), tube + Vector3(0, 0, -0.18), tube + Vector3(0, 0, -0.545), 0.0130, 0.013, 14)
	k.lathe(_rusty(), tube + Vector3(0, 0, -0.535), tube + Vector3(0, 0, -0.565), [[0.0, 0.0150], [0.5, 0.0150], [1.0, 0.0115]], 10)
	k.box(_steel(Color(0.56, 0.57, 0.6)), Vector3(0, 0.064, -0.115), Vector3(0.036, 0.064, 0.190), 0.006)
	k.box(_steel(Color(0.36, 0.36, 0.38)), Vector3(0.0170, 0.076, -0.125), Vector3(0.003, 0.022, 0.070), 0.001)  # 탄피 나오는 곳
	k.box(_steel(Color(0.5, 0.5, 0.52)), Vector3(0, 0.064, -0.525), Vector3(0.016, 0.064, 0.014), 0.002)  # 총열과 관을 묶은 띠
	k.pipe(_steel(Color(0.5, 0.5, 0.52)), barrel + Vector3(0, 0, -0.515), barrel + Vector3(0, 0, -0.535), 0.0165, 0.004, 14)
	k.pipe(_steel(Color(0.5, 0.5, 0.52)), tube + Vector3(0, 0, -0.515), tube + Vector3(0, 0, -0.535), 0.0160, 0.004, 14)
	var grooves: Array = [[0.0, 0.0195], [0.05, 0.0225]]
	for i in 7:
		grooves.append_array([[0.12 + i * 0.12, 0.0225], [0.14 + i * 0.12, 0.0203], [0.17 + i * 0.12, 0.0203], [0.19 + i * 0.12, 0.0225]])
	grooves.append_array([[0.95, 0.0225], [1.0, 0.0195]])
	k.lathe(_stock(), tube + Vector3(0, 0, -0.245), tube + Vector3(0, 0, -0.405), grooves, 18)
	k.cone(_steel(Color(0.8, 0.7, 0.4)), barrel + Vector3(0, 0.0130, -0.640), Vector3.UP, 0.0030, 0.007)
	k.stock(_stock(), [[-0.028, 0.064, 0.0205, 0.062], [-0.012, 0.058, 0.0215, 0.058], [0.012, 0.038, 0.0215, 0.052], [0.036, 0.020, 0.0205, 0.047],
			[0.066, 0.012, 0.0200, 0.048], [0.110, 0.014, 0.0205, 0.058], [0.170, 0.012, 0.0215, 0.074], [0.250, 0.006, 0.0220, 0.092], [0.330, -0.002, 0.0215, 0.106]])
	k.box(_wrap(Color(0.16, 0.14, 0.13)), Vector3(0, -0.002, 0.342), Vector3(0.040, 0.112, 0.016), 0.004)
	k.guard(_steel(Color(0.5, 0.5, 0.52)), Vector3(0, 0.034, -0.062), 0.034, 0.024)
	return k.commit_to(ArrayMesh.new())


## 직접 만든 기관단총: 각관 몸통, 곧은 탄창, 천을 감은 손잡이, 철사 개머리판.
func _smg() -> ArrayMesh:
	var k := Kit.new()
	k.box(_steel(Color(0.56, 0.57, 0.6)), Vector3(0, 0.070, -0.060), Vector3(0.036, 0.046, 0.270), 0.004)
	k.box(_rusty(Color(0.8, 0.78, 0.76)), Vector3(0, 0.0945, -0.060), Vector3(0.020, 0.006, 0.250), 0.0015)
	k.pipe(_rusty(), Vector3(0, 0.070, -0.190), Vector3(0, 0.070, -0.345), 0.0165, 0.003, 14)  # 총열 덮개
	k.pipe(_steel(), Vector3(0, 0.070, -0.190), Vector3(0, 0.070, -0.400), 0.0095, 0.0035, 12)
	for i in 4:
		k.pipe(_steel(Color(0.45, 0.45, 0.47)), Vector3(0, 0.070, -0.215 - i * 0.034), Vector3(0, 0.070, -0.224 - i * 0.034), 0.0182, 0.002, 14)
	k.box(_steel(Color(0.5, 0.5, 0.52)), Vector3(0, 0.034, -0.128), Vector3(0.032, 0.036, 0.050), 0.003)  # 탄창 끼우는 곳
	k.box(_steel(Color(0.36, 0.36, 0.38)), Vector3(0, -0.045, -0.132), Vector3(0.022, 0.165, 0.036), 0.003, Vector3(-6, 0, 0))
	k.box(_rusty(), Vector3(0, -0.124, -0.1405), Vector3(0.026, 0.010, 0.040), 0.002, Vector3(-6, 0, 0))
	k.lathe(_steel(Color(0.7, 0.7, 0.72)), Vector3(0.016, 0.078, -0.080), Vector3(0.046, 0.078, -0.080), [[0.0, 0.0045], [0.45, 0.0045], [0.5, 0.0075], [1.0, 0.0070]], 10)  # 노리쇠 손잡이
	k.box(_steel(Color(0.45, 0.45, 0.47)), Vector3(0, 0.102, 0.040), Vector3(0.016, 0.012, 0.005), 0.001)
	k.box(_steel(Color(0.45, 0.45, 0.47)), Vector3(0, 0.104, -0.330), Vector3(0.005, 0.034, 0.008), 0.001)
	k.box(_stock(), Vector3(0, -0.002, 0.004), Vector3(0.027, 0.100, 0.036), 0.007, Vector3(-14, 0, 0))
	k.wraps(_wrap(Color(0.22, 0.19, 0.16)), Vector3(0, 0.030, -0.003), Vector3(0, -0.046, 0.016), 0.0185, 8, 0.0052, 0.80)
	k.guard(_steel(Color(0.5, 0.5, 0.52)), Vector3(0, 0.044, -0.040), 0.032, 0.026)
	for s: float in [-1.0, 1.0]:  # 접는 철사 개머리판
		k.wire(_steel(), PackedVector3Array([Vector3(0.015 * s, 0.080, 0.060), Vector3(0.015 * s, 0.078, 0.150), Vector3(0.015 * s, 0.070, 0.245), Vector3(0.012 * s, 0.000, 0.262), Vector3(0, -0.010, 0.262)]), 0.0036, 6)
	return k.commit_to(ArrayMesh.new())


## 재질이 같은 면을 하나로 합친다.
func _merged(mesh: ArrayMesh) -> ArrayMesh:
	var by := {}
	for s in mesh.get_surface_count():
		var m := mesh.surface_get_material(s)
		if not by.has(m):
			by[m] = SurfaceTool.new()
		(by[m] as SurfaceTool).append_from(mesh, s, Transform3D.IDENTITY)
	var out := ArrayMesh.new()
	for m: Material in by:
		(by[m] as SurfaceTool).commit(out)
		out.surface_set_material(out.get_surface_count() - 1, m)
	return out


# ---------------------------------------------------------------- 부품 도구

## 재질마다 삼각형을 모으는 도우미. UV는 실제 크기(m)를 TILE로 나눈 값.
class Kit:
	const TILE := 0.30
	var tools := {}

	func _st(mat: Material) -> SurfaceTool:
		if not tools.has(mat):
			var st := SurfaceTool.new()
			st.begin(Mesh.PRIMITIVE_TRIANGLES)
			tools[mat] = st
		return tools[mat]

	func vert(mat: Material, p: Vector3, n: Vector3, uv: Vector2) -> void:
		var st := _st(mat)
		st.set_normal(n.normalized())
		st.set_uv(uv / TILE)
		st.add_vertex(p)

	## 점 넷의 면. 앞면이 법선 쪽을 보도록 방향을 맞춘다.
	func quad(mat: Material, p: Array, n: Array, uv: Array) -> void:
		var face: Vector3 = ((p[2] as Vector3) - p[0]).cross((p[1] as Vector3) - p[0])
		if face.length_squared() < 1e-14:
			face = ((p[3] as Vector3) - p[0]).cross((p[2] as Vector3) - p[0])
		var order: Array = [0, 1, 2, 0, 2, 3] if face.dot((n[0] as Vector3) + n[2]) >= 0.0 else [0, 2, 1, 0, 3, 2]
		for i: int in order:
			vert(mat, p[i], n[i], uv[i])

	static func frame(dir: Vector3) -> Basis:
		var x := dir.cross(Vector3.UP if absf(dir.y) < 0.9 else Vector3.RIGHT).normalized()
		return Basis(x, dir.cross(x).normalized(), dir)

	## 축 from→to를 도는 모양. profile = [[축을 따라간 비율, 반지름], …]. 양 끝은 막는다.
	func lathe(mat: Material, from: Vector3, to: Vector3, profile: Array, sides: int) -> void:
		var dir := (to - from).normalized()
		var length := from.distance_to(to)
		var b := frame(dir)
		for j in profile.size() - 1:
			var t0 := float(profile[j][0]) * length
			var t1 := float(profile[j + 1][0]) * length
			var r0 := float(profile[j][1])
			var r1 := float(profile[j + 1][1])
			var slope := Vector2(t1 - t0, r1 - r0).normalized()
			for i in sides:
				var a0 := TAU * i / sides
				var a1 := TAU * (i + 1) / sides
				var d0 := b.x * cos(a0) + b.y * sin(a0)
				var d1 := b.x * cos(a1) + b.y * sin(a1)
				var n0 := d0 * slope.x - dir * slope.y
				var n1 := d1 * slope.x - dir * slope.y
				quad(mat, [from + dir * t0 + d0 * r0, from + dir * t0 + d1 * r0, from + dir * t1 + d1 * r1, from + dir * t1 + d0 * r1], [n0, n1, n1, n0],
					[Vector2(a0 * r0, t0), Vector2(a1 * r0, t0), Vector2(a1 * r0, t1), Vector2(a0 * r0, t1)])
		for e: int in [0, -1]:
			var r := float(profile[e][1])
			var c := from + dir * float(profile[e][0]) * length
			var n := -dir if e == 0 else dir
			for i in sides:
				var a0 := TAU * i / sides
				var a1 := TAU * (i + 1) / sides
				var p0 := c + (b.x * cos(a0) + b.y * sin(a0)) * r
				var p1 := c + (b.x * cos(a1) + b.y * sin(a1)) * r
				quad(mat, [c, p0, p1, c], [n, n, n, n], [Vector2.ZERO, Vector2(cos(a0), sin(a0)) * r, Vector2(cos(a1), sin(a1)) * r, Vector2.ZERO])

	## 속이 빈 관(양 끝에서 구멍이 보인다). wall = 두께.
	func pipe(mat: Material, from: Vector3, to: Vector3, r: float, wall: float, sides: int) -> void:
		var dir := (to - from).normalized()
		var length := from.distance_to(to)
		var b := frame(dir)
		var inner := maxf(r - wall, 0.0)
		var depth := minf(0.03, length * 0.45)
		var bevel := minf(0.0012, wall * 0.4)
		for i in sides:
			var a0 := TAU * i / sides
			var a1 := TAU * (i + 1) / sides
			var d0 := b.x * cos(a0) + b.y * sin(a0)
			var d1 := b.x * cos(a1) + b.y * sin(a1)
			quad(mat, [from + dir * bevel + d0 * r, from + dir * bevel + d1 * r, to - dir * bevel + d1 * r, to - dir * bevel + d0 * r], [d0, d1, d1, d0],
				[Vector2(a0 * r, 0), Vector2(a1 * r, 0), Vector2(a1 * r, length), Vector2(a0 * r, length)])
			for e: Array in [[from, -dir], [to, dir]]:
				var c: Vector3 = e[0]
				var n: Vector3 = e[1]
				var rim := r - bevel
				quad(mat, [c - n * bevel + d0 * r, c - n * bevel + d1 * r, c + d1 * rim, c + d0 * rim], [(d0 + n), (d1 + n), (d1 + n), (d0 + n)],
					[Vector2(a0 * r, 0), Vector2(a1 * r, 0), Vector2(a1 * r, bevel), Vector2(a0 * r, bevel)])
				quad(mat, [c + d0 * rim, c + d1 * rim, c + d1 * inner, c + d0 * inner], [n, n, n, n], [Vector2(a0 * r, 0), Vector2(a1 * r, 0), Vector2(a1 * r, wall), Vector2(a0 * r, wall)])
				if inner > 0.001:
					quad(mat, [c + d0 * inner, c + d1 * inner, c - n * depth + d1 * inner, c - n * depth + d0 * inner], [-d0, -d1, -d1, -d0],
						[Vector2(a0 * r, 0), Vector2(a1 * r, 0), Vector2(a1 * r, depth), Vector2(a0 * r, depth)])

	## 모서리를 깎은 상자.
	func box(mat: Material, c: Vector3, size: Vector3, bevel: float, rot_deg := Vector3.ZERO) -> void:
		var b := Basis.from_euler(rot_deg * PI / 180.0)
		var h := size * 0.5
		var g := h - Vector3.ONE * bevel
		for ax in 3:
			var u := (ax + 1) % 3
			var v := (ax + 2) % 3
			for s: float in [-1.0, 1.0]:
				var p: Array = []
				var uv: Array = []
				var n := Vector3.ZERO
				n[ax] = s
				for k: Array in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]:
					var q := Vector3.ZERO
					q[ax] = h[ax] * s
					q[u] = g[u] * k[0]
					q[v] = g[v] * k[1]
					p.append(c + b * q)
					uv.append(Vector2(q[u] + c[u], q[v] + c[v]) if ax != 1 else Vector2(q[v] + c[v], q[u] + c[u]))
				quad(mat, p, [b * n, b * n, b * n, b * n], uv)
				for s2: float in [-1.0, 1.0]:  # 모서리: 축 ax와 u 사이
					var m := Vector3.ZERO
					m[ax] = s
					m[u] = s2
					var e: Array = []
					var euv: Array = []
					for k: Array in [[0, -1.0], [0, 1.0], [1, 1.0], [1, -1.0]]:
						var q := Vector3.ZERO
						q[ax] = (h if k[0] == 0 else g)[ax] * s
						q[u] = (g if k[0] == 0 else h)[u] * s2
						q[v] = g[v] * k[1]
						e.append(c + b * q)
						euv.append(Vector2(q[v] + c[v], bevel * k[0]))
					quad(mat, e, [b * m, b * m, b * m, b * m], euv)
		for sx: float in [-1.0, 1.0]:
			for sy: float in [-1.0, 1.0]:
				for sz: float in [-1.0, 1.0]:
					var s := Vector3(sx, sy, sz)
					var a0 := c + b * (Vector3(h.x, g.y, g.z) * s)
					quad(mat, [a0, c + b * (Vector3(g.x, h.y, g.z) * s), c + b * (Vector3(g.x, g.y, h.z) * s), a0], [b * s, b * s, b * s, b * s], [Vector2.ZERO, Vector2(bevel, 0), Vector2(0, bevel), Vector2.ZERO])

	## YZ 평면에 놓인 얇은 판(두께는 X). 다각형의 x = 뒤(+Z), y = 위.
	func plate(mat: Material, poly: PackedVector2Array, xf: Transform3D, thick: float) -> void:
		var at := func(p: Vector2, side: float) -> Vector3: return xf * Vector3(thick * 0.5 * side, p.y, p.x)
		var ix := Geometry2D.triangulate_polygon(poly)
		for side: float in [-1.0, 1.0]:
			var n := xf.basis.x * side
			for t in range(0, ix.size(), 3):
				quad(mat, [at.call(poly[ix[t]], side), at.call(poly[ix[t + 1]], side), at.call(poly[ix[t + 2]], side), at.call(poly[ix[t]], side)], [n, n, n, n],
					[poly[ix[t]], poly[ix[t + 1]], poly[ix[t + 2]], poly[ix[t]]])
		var turn := 1.0 if Geometry2D.is_polygon_clockwise(poly) else -1.0
		for i in poly.size():
			var a := poly[i]
			var c := poly[(i + 1) % poly.size()]
			var o := Vector2(-(c - a).y, (c - a).x) * turn
			var n := xf.basis * Vector3(0, o.y, o.x)
			quad(mat, [at.call(a, -1.0), at.call(c, -1.0), at.call(c, 1.0), at.call(a, 1.0)], [n, n, n, n], [a, c, c + Vector2(thick, 0), a + Vector2(thick, 0)])

	## 점들을 잇는 철사.
	func wire(mat: Material, pts: PackedVector3Array, r: float, sides: int) -> void:
		var x := Vector3.ZERO
		var rows: Array = []
		var run := 0.0
		for i in pts.size():
			var dir := (pts[mini(i + 1, pts.size() - 1)] - pts[maxi(i - 1, 0)]).normalized()
			x = frame(dir).x if x == Vector3.ZERO else (x - dir * x.dot(dir)).normalized()
			var y := dir.cross(x)
			if i > 0:
				run += pts[i].distance_to(pts[i - 1])
			var row: Array = []
			for s in sides + 1:
				var a := TAU * s / sides
				var n := x * cos(a) + y * sin(a)
				row.append([pts[i] + n * r, n, Vector2(a * r, run)])
			rows.append(row)
		for i in pts.size() - 1:
			for s in sides:
				var q: Array = [rows[i][s], rows[i][s + 1], rows[i + 1][s + 1], rows[i + 1][s]]
				quad(mat, q.map(func(e: Array) -> Vector3: return e[0]), q.map(func(e: Array) -> Vector3: return e[1]), q.map(func(e: Array) -> Vector2: return e[2]))
		for e: Array in [[0, pts[0] - pts[1]], [pts.size() - 1, pts[pts.size() - 1] - pts[pts.size() - 2]]]:
			for s in sides:
				quad(mat, [pts[e[0]], rows[e[0]][s][0], rows[e[0]][s + 1][0], pts[e[0]]], [e[1], e[1], e[1], e[1]], [Vector2.ZERO, Vector2(r, 0), Vector2(0, r), Vector2.ZERO])

	func cone(mat: Material, at: Vector3, dir: Vector3, r: float, length: float) -> void:
		lathe(mat, at - dir * r, at + dir * length, [[0.0, r], [0.55, r * 0.8], [1.0, r * 0.12]], 5)

	## 울퉁불퉁한 나무 막대(가지를 다듬은 자루).
	func limb(mat: Material, from: Vector3, to: Vector3, r0: float, r1: float, rough: float, seed: int, rings: int) -> void:
		var noise := FastNoiseLite.new()
		noise.seed = seed
		noise.frequency = 1.0
		var dir := (to - from).normalized()
		var b := frame(dir)
		var length := from.distance_to(to)
		var sides := 12
		var rows: Array = []
		for j in rings + 1:
			var t := float(j) / rings
			var round_end := minf(1.0, sqrt(minf(t, 1.0 - t) / 0.018 + 0.12))
			var bend := (b.x * noise.get_noise_2d(t * 2.2, 5.0) + b.y * noise.get_noise_2d(t * 2.2, 25.0)) * rough * 1.6
			var row: Array = []
			for i in sides + 1:
				var a := TAU * (i % sides) / sides
				var d := b.x * cos(a) + b.y * sin(a)
				var r := lerpf(r0, r1, t) * round_end + rough * noise.get_noise_3d(cos(a) * 1.1, sin(a) * 1.1, t * length * 14.0)
				row.append([from + dir * t * length + bend + d * r, d, Vector2(TAU * i / sides * r0 * 1.6, t * length)])
			rows.append(row)
		for j in rings:
			for i in sides:
				var q: Array = [rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]]
				quad(mat, q.map(func(e: Array) -> Vector3: return e[0]), q.map(func(e: Array) -> Vector3: return e[1]), q.map(func(e: Array) -> Vector2: return e[2]))
		for e: Array in [[0, -dir], [rings, dir]]:
			var c := Vector3.ZERO
			for i in sides:
				c += (rows[e[0]][i][0] as Vector3) / sides
			for i in sides:
				quad(mat, [c, rows[e[0]][i][0], rows[e[0]][i + 1][0], c], [e[1], e[1], e[1], e[1]], [Vector2.ZERO, Vector2(r0, 0), Vector2(0, r0), Vector2.ZERO])

	## 자루를 나선으로 감은 끈. flat < 1이면 옆으로 납작한 손잡이.
	func wraps(mat: Material, from: Vector3, to: Vector3, r: float, turns: int, width: float, flat := 1.0) -> void:
		var dir := (to - from).normalized()
		var b := frame(dir)
		var x := b.x if absf(b.x.x) > 0.5 else b.y
		var y := dir.cross(x)
		var pts := PackedVector3Array()
		var steps := turns * 12
		for i in steps + 1:
			var a := TAU * i / 12.0
			var wob := 1.0 + 0.03 * sin(i * 1.7) + 0.02 * sin(i * 0.61)
			pts.append(from.lerp(to, float(i) / steps) + (x * cos(a) * flat + y * sin(a)) * r * wob)
		wire(mat, pts, width * 0.62, 5)

	## 머리를 자루에 엇갈려 묶은 끈.
	func lash(mat: Material, at: Vector3, r: float, span: float) -> void:
		for s: float in [-1.0, 1.0]:
			for k in 3:
				var pts := PackedVector3Array()
				for i in 19:
					var a := TAU * i / 18.0
					pts.append(at + Vector3(sin(a) * r * 1.02, cos(a) * r * 1.12, s * cos(a) * span * 0.55 + (k - 1) * 0.0085))
				wire(mat, pts, 0.0032, 5)
		for k in 3:
			var pts := PackedVector3Array()
			for i in 15:
				var a := TAU * i / 14.0
				pts.append(at + Vector3(sin(a) * r * 0.98, cos(a) * r * 0.98, span + 0.006 * k + 0.003 * a / TAU))
			wire(mat, pts, 0.0030, 5)

	## 방아쇠와 방아쇠울.
	func guard(mat: Material, at: Vector3, half: float, drop: float) -> void:
		var pts := PackedVector3Array()
		for i in 11:
			var a := PI * i / 10.0
			pts.append(at + Vector3(0, -sin(a) * drop, -cos(a) * half))
		wire(mat, pts, 0.0026, 6)
		wire(mat, PackedVector3Array([at + Vector3(0, 0.002, -0.002), at + Vector3(0, -0.009, 0.000), at + Vector3(0, -0.018, -0.006)]), 0.0026, 5)

	## 개머리판: 뒤로 갈수록 바뀌는 둥근 네모 단면을 잇는다. rows = [[z, 가운데 y, 반폭, 높이], …]
	func stock(mat: Material, rows: Array) -> void:
		var sides := 16
		var rings: Array = []
		for row: Array in rows:
			var ring: Array = []
			for i in sides + 1:
				var a := TAU * (i % sides) / sides
				var c := cos(a)
				var s := sin(a)
				var k := pow(pow(absf(c), 3.0) + pow(absf(s), 3.0), -1.0 / 3.0)
				ring.append(Vector3(c * k * float(row[2]) * 0.86, float(row[1]) + s * k * float(row[3]) * 0.5, float(row[0])))
			rings.append(ring)
		var normal := func(j: int, i: int) -> Vector3:
			var along: Vector3 = rings[mini(j + 1, rings.size() - 1)][i] - rings[maxi(j - 1, 0)][i]
			var around: Vector3 = rings[j][(i + 1) % sides] - rings[j][(i + sides - 1) % sides]
			var n := along.cross(around).normalized()
			var c := Vector3(0, float(rows[j][1]), float(rows[j][0]))
			return n if n.dot((rings[j][i] as Vector3) - c) > 0.0 else -n
		for j in rings.size() - 1:
			for i in sides:
				var u0 := float(i) / sides * 0.16
				var u1 := float(i + 1) / sides * 0.16
				quad(mat, [rings[j][i], rings[j][i + 1], rings[j + 1][i + 1], rings[j + 1][i]], [normal.call(j, i), normal.call(j, (i + 1) % sides), normal.call(j + 1, (i + 1) % sides), normal.call(j + 1, i)],
					[Vector2(rings[j][i].z, u0), Vector2(rings[j][i].z, u1), Vector2(rings[j + 1][i].z, u1), Vector2(rings[j + 1][i].z, u0)])
		for e: Array in [[0, Vector3(0, 0, -1)], [rings.size() - 1, Vector3(0, 0, 1)]]:
			var c := Vector3(0, float(rows[e[0]][1]), float(rows[e[0]][0]))
			for i in sides:
				quad(mat, [c, rings[e[0]][i], rings[e[0]][i + 1], c], [e[1], e[1], e[1], e[1]], [Vector2.ZERO, Vector2(0.02, 0), Vector2(0, 0.02), Vector2.ZERO])

	## 스캔한 바위를 늘여 만든 돌날.
	func rock(i: int, xf: Transform3D) -> void:
		var a := OreMesh.ROCKS[i].surface_get_arrays(0)
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var n: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		var uv: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
		var nb := xf.basis.inverse().transposed()
		var mat := stone(i)
		for k: int in a[Mesh.ARRAY_INDEX]:
			vert(mat, xf * v[k], nb * n[k], uv[k] * TILE)

	## 뾰족하게 깬 돌: 끝으로 갈수록 가늘어지는 각진 덩어리.
	func spike(at: Vector3, dir: Vector3, length: float, w: float, t: float) -> void:
		var x := Vector3.RIGHT
		var z := x.cross(dir).normalized()
		var mat := stone(1)
		var rng := RandomNumberGenerator.new()
		rng.seed = hash(dir)
		var rings: Array = []
		var rows := [[0.0, 1.0], [0.25, 1.05], [0.5, 0.86], [0.75, 0.56], [0.92, 0.26], [1.0, 0.05]]
		for row: Array in rows:
			var ring: Array = []
			for i in 7:
				var a := TAU * i / 7.0
				var k := float(row[1]) * rng.randf_range(0.84, 1.12)
				ring.append(at + dir * float(row[0]) * length - z * 0.02 * float(row[0]) * float(row[0]) + x * cos(a) * t * k + z * sin(a) * w * k)
			rings.append(ring)
		for j in rings.size() - 1:
			for i in 7:
				var p: Array = [rings[j][i], rings[j][(i + 1) % 7], rings[j + 1][(i + 1) % 7], rings[j + 1][i]]
				var mid := TAU * (i + 0.5) / 7.0
				var n: Vector3 = ((p[2] as Vector3) - p[0]).cross((p[3] as Vector3) - p[1]).normalized()
				if n.dot(x * cos(mid) + z * sin(mid)) < 0.0:
					n = -n
				var u := i * 0.05
				quad(mat, p, [n, n, n, n], [Vector2(u, j * 0.05), Vector2(u + 0.05, j * 0.05), Vector2(u + 0.05, j * 0.05 + 0.05), Vector2(u, j * 0.05 + 0.05)])

	static var _stones := {}

	static func stone(i: int) -> StandardMaterial3D:
		if not _stones.has(i):
			var m := StandardMaterial3D.new()
			m.albedo_texture = OreMesh.PHOTOS[i]
			m.albedo_color = Color(0.92, 0.95, 1.0)
			m.normal_enabled = true
			m.normal_texture = OreMesh.BUMPS[i]
			m.roughness = 0.9
			_stones[i] = m
		return _stones[i]

	func commit_to(mesh: ArrayMesh) -> ArrayMesh:
		for mat: Material in tools:
			var st: SurfaceTool = tools[mat]
			st.index()
			st.generate_tangents()
			st.commit(mesh)
			mesh.surface_set_material(mesh.get_surface_count() - 1, mat)
		return mesh
