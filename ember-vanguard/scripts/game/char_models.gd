class_name CharModels
extends RefCounted
## 영웅 8종·몹 8종·보스 2종의 3D 모델을 코드로 만든다 (오리지널 디자인, 외부 에셋 없음).
## 같은 종류는 메시를 한 번만 만들어 캐시하고, 재질만 개체마다 따로 둔다 (피격 번쩍임).

const MB = preload("res://scripts/game/mesh_builder.gd")
const HEAD_R := 0.40

static var _mesh_cache := {}
static var _toon: Shader
static var _outline_mat: ShaderMaterial
static var _outline_thin: ShaderMaterial

## 영웅 색·장비 (2D 원화와 같은 팔레트)
const HEROES := {
	"guardian": {"armor": "#3f73d6", "trim": "#f0c850", "boots": "#5a4434", "skin": "#ffd8b8", "hair": "#8a5a30", "pants": "#2c3e7a", "weapon": "sword", "head": "helm"},
	"berserker": {"armor": "#8a5434", "trim": "#e8dcc8", "boots": "#3a2a24", "skin": "#f6c8a0", "hair": "#e0482a", "pants": "#4a3428", "weapon": "axe", "head": "horns"},
	"swordsman": {"armor": "#f4f4fa", "trim": "#3a5ab8", "boots": "#2a2a3a", "skin": "#ffdcc0", "hair": "#34385a", "pants": "#2e3550", "weapon": "katana", "head": "topknot"},
	"archer": {"armor": "#4aa456", "trim": "#a07a40", "boots": "#6a4a2a", "skin": "#ffd8b8", "hair": "#c89050", "pants": "#5a4a32", "weapon": "bow", "head": "hood_green"},
	"rogue": {"armor": "#5a4a7e", "trim": "#c03a5a", "boots": "#2a2030", "skin": "#f6d0b0", "hair": "#d8d8e8", "pants": "#2e2640", "weapon": "daggers", "head": "hood_rogue"},
	"elementalist": {"armor": "#4a5ae0", "trim": "#f0c850", "boots": "#2a2a5a", "skin": "#ffdcc0", "hair": "#f4ecd8", "pants": "#2a2a5a", "weapon": "staff_fire", "head": "wizard"},
	"shaman": {"armor": "#6a3a84", "trim": "#a8e040", "boots": "#3a2a3a", "skin": "#e8b890", "hair": "#4a3050", "pants": "#3a2a3a", "weapon": "staff_nature", "head": "feather"},
	"healer": {"armor": "#fbfbff", "trim": "#f0c850", "boots": "#b8a890", "skin": "#ffe0c8", "hair": "#f6d27a", "pants": "#d8d0c0", "weapon": "staff_light", "head": "halo"},
}
const ROBES := ["elementalist", "shaman", "healer"]


# ═══════════════════ 재질 ═══════════════════
static func toon_material(rim := 0.45) -> ShaderMaterial:
	if _toon == null:
		_toon = load("res://assets/shaders/toon.gdshader")
		var os: Shader = load("res://assets/shaders/outline.gdshader")
		_outline_mat = ShaderMaterial.new()
		_outline_mat.shader = os
		_outline_thin = ShaderMaterial.new()
		_outline_thin.shader = os
		_outline_thin.set_shader_parameter("width", 0.03)
	var m := ShaderMaterial.new()
	m.shader = _toon
	m.set_shader_parameter("rim", rim)
	m.next_pass = _outline_mat
	return m


static func prop_material() -> ShaderMaterial:
	var m := toon_material(0.15)
	m.next_pass = _outline_thin
	return m


static func _mi(parent: Node3D, mesh: Mesh, mat: Material, pos := Vector3.ZERO, shadow := true) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.mesh = mesh
	n.material_override = mat
	n.position = pos
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(n)
	return n


static func _node(parent: Node3D, pos: Vector3, nm := "") -> Node3D:
	var n := Node3D.new()
	n.position = pos
	if nm != "":
		n.name = nm
	parent.add_child(n)
	return n


static func _dir(az: float, el: float) -> Vector3:
	return Vector3(cos(el) * cos(az), sin(el), cos(el) * sin(az))


## X축이 d(표면 바깥 방향)를 향하는 회전
static func _face_basis(d: Vector3) -> Basis:
	var x := d.normalized()
	var y := (Vector3.UP - x * Vector3.UP.dot(x)).normalized()
	var z := x.cross(y)
	return Basis(x, y, z)


static func _rz(a: float) -> Basis:
	return Basis(Vector3(0, 0, 1), a)


## Y축(극)을 d 방향으로
static func _pole(d: Vector3) -> Basis:
	return MB.align_y(d)


# ═══════════════════ 얼굴 ═══════════════════
## 눈(깜빡임용 별도 노드)·입(벌림용 별도 노드)·볼터치. 반환: [eyes_mb, eyes_origin, mouth_mb, mouth_origin]
static func _face(hb: MeshBuilder, hc: Vector3, r: float, style := "hero", mouth_col := "#7a2a3a") -> Array:
	var k := r / HEAD_R
	var eb := MeshBuilder.new()
	var el := -0.04 if style == "hero" else -0.02
	var eye_y := hc.y + r * sin(el)
	var origin := Vector3(0, eye_y, 0)
	for az in [0.36, -0.36]:
		var d := _dir(az, el)
		var bas := _face_basis(d)
		var ec := hc + d * r * 0.975 - origin
		if style == "hero":
			eb.sphere(ec, Vector3(0.035, 0.09, 0.064) * k, MB.c("#1d1530", MB.NOLINE), 12, 8, bas)
			eb.sphere(ec + bas * (Vector3(0.026, -0.035, 0.0) * k), Vector3(0.016, 0.03, 0.05) * k, MB.c("#4a3a8a", MB.NOLINE), 10, 6, bas)
			eb.sphere(ec + bas * (Vector3(0.03, 0.034, 0.016) * k), Vector3(0.014, 0.024, 0.024) * k, MB.c("#ffffff", MB.EMIT), 8, 5, bas)
		else:
			# 몬스터: 흰자 + 동공 + 하이라이트 (+ 화난 눈썹)
			eb.sphere(ec, Vector3(0.05, 0.12, 0.1) * k, MB.c("#ffffff", MB.LINE), 12, 8, bas)
			var pc := ec + bas * (Vector3(0.04, -0.014, 0.014) * k)
			eb.sphere(pc, Vector3(0.026, 0.075, 0.062) * k, MB.c("#1d1530", MB.NOLINE), 10, 6, bas)
			eb.sphere(pc + bas * (Vector3(0.02, 0.028, 0.014) * k), Vector3(0.012, 0.022, 0.022) * k, MB.c("#ffffff", MB.EMIT), 8, 5, bas)
			if style == "angry":
				var bc := hc + _dir(az, el + 0.32) * r * 1.0 - origin
				var brow := _face_basis(_dir(az, el + 0.32)) * _rz(0.0)
				var tilt := Basis(Vector3(1, 0, 0), 0.45 if az > 0 else -0.45)
				eb.box(bc, Vector3(0.025, 0.022, 0.08) * k, MB.c("#1d1530", MB.NOLINE), brow * tilt)
	# 볼터치
	if style == "hero":
		for az in [0.78, -0.78]:
			var d2 := _dir(az, -0.30)
			hb.sphere(hc + d2 * r * 0.985, Vector3(0.012, 0.034, 0.058) * k, MB.c("#ff9aa2", MB.NOLINE), 10, 6, _face_basis(d2))
	# 입
	var mb := MeshBuilder.new()
	var md := _dir(0.0, -0.42)
	var mo := hc + md * r * 0.985
	mb.sphere(Vector3.ZERO, Vector3(0.022, 0.018, 0.05) * k, MB.c(mouth_col, MB.NOLINE), 10, 6, _face_basis(md))
	return [eb, origin, mb, mo]


static func _attach_face(head: Node3D, parts: Array, mat: Material, m: Model3D) -> void:
	var en := _mi(head, (parts[0] as MeshBuilder).commit(), mat, parts[1], false)
	m.eyes = en
	var mn := _mi(head, (parts[2] as MeshBuilder).commit(), mat, parts[3], false)
	m.mouth = mn


# ═══════════════════ 영웅 ═══════════════════
static func hero(key: String) -> Model3D:
	var spec: Dictionary = HEROES[key]
	var m := Model3D.new()
	m.kind = key
	m.mat = toon_material()
	var parts: Dictionary = _hero_meshes(key)
	m.hip_h = 0.40
	m.height = 1.75
	m.body = _node(m, Vector3(0, m.hip_h, 0), "Body")
	_mi(m.body, parts.body, m.mat)
	var robe: bool = key in ROBES
	m.head = _node(m.body, Vector3(0, 0.52, 0), "Head")
	_mi(m.head, parts.head, m.mat)
	_attach_face(m.head, parts.face, m.mat, m)
	m.arm_r = _node(m.body, Vector3(0, 0.42, 0.29), "ArmR")
	_mi(m.arm_r, parts.arm_r, m.mat)
	m.hand_r = _node(m.arm_r, Vector3(0, -0.30, 0), "HandR")
	m.arm_l = _node(m.body, Vector3(0, 0.42, -0.29), "ArmL")
	_mi(m.arm_l, parts.arm_l, m.mat)
	m.hand_l = _node(m.arm_l, Vector3(0, -0.30, 0), "HandL")
	m.leg_r = _node(m.body, Vector3(0, -0.02, 0.12), "LegR")
	_mi(m.leg_r, parts.leg, m.mat)
	m.leg_l = _node(m.body, Vector3(0, -0.02, -0.12), "LegL")
	_mi(m.leg_l, parts.leg, m.mat)
	if parts.has("weapon_r"):
		var wr := _mi(m.hand_r, parts.weapon_r, m.mat)
		if spec.weapon == "bow":
			wr.visible = false
			m.extra["arrow"] = wr
	if parts.has("weapon_l"):
		_mi(m.hand_l, parts.weapon_l, m.mat)
	if parts.has("halo"):
		var h := _node(m.head, Vector3(0, 0.36 + 0.56, 0), "Halo")
		_mi(h, parts.halo, m.mat, Vector3.ZERO, false)
		m.extra["halo"] = h
	# 팔을 몸통에서 살짝 벌린다 (지팡이는 머리와 겹치지 않게 더 바깥으로)
	m.arm_r.rotation.x = -0.3 if key in ROBES else -0.18
	m.arm_l.rotation.x = 0.18
	if key in ROBES:
		m.hand_r.rotation.x = 0.62   # 지팡이를 바깥쪽으로 기울여 머리·모자와 겹치지 않게
	m.head.scale = Vector3.ONE * 1.1
	match spec.weapon:
		"sword":
			m.base_arm_r = Vector2(20, 70)
			m.base_arm_l = Vector2(40, -10)
		"axe":
			m.base_arm_r = Vector2(25, 125)
			m.base_arm_l = Vector2(35, 0)
		"katana":
			m.base_arm_r = Vector2(30, 45)
			m.base_arm_l = Vector2(30, 0)
		"bow":
			m.base_arm_r = Vector2(35, 0)
			m.base_arm_l = Vector2(70, 0)
		"daggers":
			m.base_arm_r = Vector2(30, 80)
			m.base_arm_l = Vector2(30, 80)
		_:
			m.base_arm_r = Vector2(12, 168)
			m.base_arm_l = Vector2(18, 0)
	return m


static func _hero_meshes(key: String) -> Dictionary:
	if _mesh_cache.has("hero_" + key):
		return _mesh_cache["hero_" + key]
	var s: Dictionary = HEROES[key]
	var robe: bool = key in ROBES
	var out := {}
	# ── 몸통 (골반 원점, 위로 0.56) ──
	var b := MeshBuilder.new()
	var arm_c := MB.c(s.armor)
	var trim := MB.c(s.trim)
	if robe:
		b.lathe([Vector2(0.0, 0.56), Vector2(0.15, 0.55), Vector2(0.24, 0.46), Vector2(0.26, 0.28), Vector2(0.28, 0.08),
			Vector2(0.31, -0.16), Vector2(0.345, -0.33), Vector2(0.35, -0.37), Vector2(0.0, -0.37)], Vector3.ZERO, arm_c, 18)
		b.torus(Vector3(0, -0.33, 0), 0.338, 0.03, trim, 22, 6)
		b.box(Vector3(0.255, 0.1, 0), Vector3(0.02, 0.36, 0.04), trim, _rz(-0.12))
		b.torus(Vector3(0, 0.12, 0), 0.265, 0.03, trim, 20, 6)
	else:
		b.lathe([Vector2(0.0, 0.56), Vector2(0.16, 0.54), Vector2(0.25, 0.44), Vector2(0.27, 0.27), Vector2(0.25, 0.1),
			Vector2(0.21, -0.02), Vector2(0.15, -0.07), Vector2(0.0, -0.07)], Vector3.ZERO, arm_c, 18, Basis(), 1.06)
		b.torus(Vector3(0, 0.07, 0), 0.24, 0.036, MB.c("#5a3a24") if key != "swordsman" else trim, 20, 6)
		b.box(Vector3(0.245, 0.07, 0), Vector3(0.02, 0.045, 0.055), MB.c("#f0c850"), Basis())
	match key:
		"guardian":
			for zz in [0.29, -0.29]:
				b.sphere(Vector3(0.0, 0.47, zz), Vector3(0.15, 0.13, 0.13), MB.c("#dfe6f2"), 14, 7, Basis(), 0.0, 1.7)
			b.slab(PackedVector2Array([Vector2(0, 0.1), Vector2(0.07, 0.0), Vector2(0, -0.1), Vector2(-0.07, 0.0)]),
				Vector3(0.262, 0.3, 0.0), 0.03, MB.c("#f0c850"), Basis(Vector3.UP, PI / 2))
			b.torus(Vector3(0, 0.53, 0), 0.15, 0.04, MB.c("#dfe6f2"), 16, 6)
		"berserker":
			b.torus(Vector3(0, 0.5, 0), 0.19, 0.085, MB.c("#e8dcc8"), 18, 8)
			b.box(Vector3(0.22, 0.3, 0.0), Vector3(0.05, 0.16, 0.13), MB.c("#f6c8a0"), _rz(-0.15))
		"swordsman":
			for zz in [1.0, -1.0]:
				b.box(Vector3(0.22, 0.36, 0.06 * zz), Vector3(0.03, 0.16, 0.035), MB.c("#3a5ab8"), Basis(Vector3(1, 0, 0), 0.45 * zz))
			b.torus(Vector3(0, 0.07, 0), 0.25, 0.05, MB.c("#3a5ab8"), 20, 6)
		"archer":
			b.tube(Vector3(-0.2, 0.02, 0.1), Vector3(-0.3, 0.62, -0.04), 0.075, 0.08, MB.c("#8a5a30"), 10)
			for i in 3:
				var tip := Vector3(-0.3, 0.66, -0.04) + Vector3(0.02 * i, 0.0, 0.04 * (i - 1))
				b.tube(tip - Vector3(0, 0.08, 0), tip + Vector3(-0.02, 0.12, 0), 0.012, 0.012, MB.c("#e8e0d0"), 6)
				b.slab(PackedVector2Array([Vector2(0, 0.09), Vector2(0.035, 0.0), Vector2(0, -0.05), Vector2(-0.035, 0.0)]),
					tip + Vector3(-0.02, 0.1, 0), 0.01, MB.c("#e8404a" if i != 1 else "#ffffff"), Basis(Vector3.UP, PI / 2))
			b.torus(Vector3(-0.02, 0.32, 0.0), 0.255, 0.022, MB.c("#8a5a30"), 20, 5, Basis(Vector3(1, 0, 0), 0.6))
		"rogue":
			b.torus(Vector3(0, 0.52, 0), 0.17, 0.07, MB.c("#c03a5a"), 18, 8)
			b.slab(PackedVector2Array([Vector2(0.06, 0.0), Vector2(0.05, -0.3), Vector2(-0.02, -0.34), Vector2(-0.05, 0.0)]),
				Vector3(-0.2, 0.48, 0.05), 0.02, MB.c("#c03a5a"), Basis(Vector3.UP, 0.4) * _rz(-0.3))
		"elementalist":
			b.torus(Vector3(0, 0.5, 0), 0.16, 0.05, MB.c("#f0c850"), 16, 6)
		"shaman":
			for i in 5:
				var a := -0.8 + i * 0.4
				b.sphere(Vector3(0.17 * cos(a), 0.46 - 0.06 * absf(i - 2), 0.17 * sin(a) * 1.3), Vector3(0.035, 0.035, 0.035), MB.c("#e8e0c0" if i % 2 == 0 else "#a8e040"), 8, 5)
			b.torus(Vector3(0, 0.5, 0), 0.17, 0.035, MB.c("#a8e040"), 16, 6)
		"healer":
			b.torus(Vector3(0, 0.5, 0), 0.17, 0.05, MB.c("#f0c850"), 16, 6)
			b.slab(PackedVector2Array([Vector2(0, 0.06), Vector2(0.018, 0.018), Vector2(0.06, 0), Vector2(0.018, -0.018), Vector2(0, -0.06), Vector2(-0.018, -0.018), Vector2(-0.06, 0), Vector2(-0.018, 0.018)]),
				Vector3(0.262, 0.32, 0.0), 0.02, MB.c("#f0c850", MB.EMIT), Basis(Vector3.UP, PI / 2))
	out.body = b.commit()
	# ── 머리 ──
	var hb := MeshBuilder.new()
	var hc := Vector3(0, 0.36, 0)
	var r := HEAD_R
	hb.sphere(hc, Vector3(r, r * 0.97, r), MB.c(s.skin), 22, 14)
	_head_gear(hb, key, s, hc, r)
	out.face = _face(hb, hc, r)
	out.head = hb.commit()
	# 후광
	if key == "healer":
		var hl := MeshBuilder.new()
		hl.torus(Vector3.ZERO, 0.27, 0.028, MB.c("#ffe27a", MB.EMIT), 24, 6, Basis(Vector3(1, 0, 0), 0.25))
		out.halo = hl.commit()
	# ── 팔 ──
	for side in ["r", "l"]:
		var ab := MeshBuilder.new()
		var sleeve := MB.c(s.armor) if key != "berserker" else MB.c(s.skin)
		if robe:
			ab.tube(Vector3(0, 0.03, 0), Vector3(0, -0.2, 0), 0.085, 0.12, sleeve, 12)
			ab.torus(Vector3(0, -0.2, 0), 0.115, 0.02, trim, 14, 5)
		else:
			ab.sphere(Vector3(0, -0.1, 0), Vector3(0.085, 0.16, 0.085), sleeve, 12, 8)
			if key == "berserker":
				ab.tube(Vector3(0, -0.13, 0), Vector3(0, -0.23, 0), 0.085, 0.08, MB.c("#6a4a30"), 12)
			elif key == "guardian":
				ab.tube(Vector3(0, -0.15, 0), Vector3(0, -0.24, 0), 0.08, 0.09, MB.c("#dfe6f2"), 12)
		ab.sphere(Vector3(0, -0.3, 0), Vector3(0.085, 0.085, 0.085), MB.c(s.skin), 12, 8)
		out["arm_" + side] = ab.commit()
	# ── 다리 ──
	var lb := MeshBuilder.new()
	if robe:
		lb.sphere(Vector3(0.06, -0.32, 0), Vector3(0.12, 0.075, 0.09), MB.c(s.boots), 12, 7)
	else:
		lb.tube(Vector3(0, 0.02, 0), Vector3(0, -0.24, 0), 0.09, 0.08, MB.c(s.pants), 12)
		lb.sphere(Vector3(0.035, -0.305, 0), Vector3(0.13, 0.095, 0.1), MB.c(s.boots), 12, 8)
	out.leg = lb.commit()
	# ── 무기 ──
	_weapons(out, s)
	_mesh_cache["hero_" + key] = out
	return out


static func _head_gear(hb: MeshBuilder, key: String, s: Dictionary, hc: Vector3, r: float) -> void:
	var hair := MB.c(s.hair)
	match s.head:
		"helm":
			var silver := MB.c("#dfe6f2")
			hb.sphere(hc, Vector3(r, r, r) * 1.08, silver, 22, 10, Basis(), 0.0, 1.32)
			hb.sphere(hc, Vector3(r, r, r) * 1.07, silver, 20, 10, _pole(Vector3(-1, 0.35, 0)), 0.0, 1.5)
			hb.torus(hc + Vector3(0, r * 1.08 * cos(1.32), 0), r * 1.08 * sin(1.32), 0.032, MB.c("#f0c850"), 26, 6)
			for zz in [1.0, -1.0]:
				var d := _dir(1.2 * zz, -0.32)
				hb.sphere(hc + d * r * 1.0, Vector3(0.05, 0.13, 0.11), silver, 12, 7, _face_basis(d))
			for i in 5:
				var a := 1.25 + i * 0.3
				var p := hc + Vector3(cos(a), sin(a), 0) * r * 1.12
				hb.sphere(p, Vector3(0.1, 0.075, 0.05) * (1.0 - i * 0.08), MB.c("#e8404a"), 12, 7, _rz(a - PI / 2))
		"horns":
			hb.sphere(hc + Vector3(-0.1, -0.06, 0), Vector3(0.38, 0.34, 0.41), hair, 18, 10)
			for i in 6:
				var a := 2.3 + i * 0.28
				var d := Vector3(cos(a), sin(a) * 0.5 - 0.2, 0.35 * (1 if i % 2 == 0 else -1)).normalized()
				hb.tube(hc + d * 0.3, hc + d * 0.55, 0.07, 0.0, hair, 7, false)
			hb.sphere(hc, Vector3(r, r, r) * 1.07, MB.c("#d8dde8"), 22, 10, Basis(), 0.0, 1.15)
			hb.torus(hc + Vector3(0, r * 1.07 * cos(1.15), 0), r * 1.07 * sin(1.15), 0.04, MB.c("#6a4a30"), 26, 6)
			for zz in [1.0, -1.0]:
				var p0 := hc + Vector3(0.0, 0.18, 0.34 * zz)
				var p1 := hc + Vector3(0.02, 0.32, 0.6 * zz)
				var p2 := hc + Vector3(0.1, 0.62, 0.68 * zz)
				hb.tube(p0, p1, 0.08, 0.055, MB.c("#f4ecd8"), 10, false)
				hb.tube(p1, p2, 0.055, 0.0, MB.c("#f4ecd8"), 10, false)
				hb.sphere(p1, Vector3(0.055, 0.055, 0.055), MB.c("#f4ecd8"), 10, 6)
		"topknot":
			hb.sphere(hc, Vector3(r, r, r) * 1.05, hair, 22, 12, _rz(0.42), 0.0, 1.45)
			hb.sphere(hc + Vector3(-0.1, 0.43, 0), Vector3(0.12, 0.12, 0.12), hair, 12, 8)
			hb.torus(hc + Vector3(0.02, 0.14, 0), r * 1.02, 0.035, MB.c("#e03a4a"), 26, 6, _rz(0.32))
			for zz in [1.0, -1.0]:
				hb.slab(PackedVector2Array([Vector2(0.03, 0.0), Vector2(0.02, -0.26), Vector2(-0.03, -0.24), Vector2(-0.03, 0.0)]),
					hc + Vector3(-0.42, 0.06, 0.05 * zz), 0.02, MB.c("#e03a4a"), Basis(Vector3.UP, 0.3 * zz) * _rz(-0.4))
		"hood_green", "hood_rogue":
			var hood := MB.c("#3d8a48") if s.head == "hood_green" else MB.c("#5a4a84")
			hb.sphere(hc, Vector3(r, r, r) * 1.0, hair, 20, 10, _rz(-0.55), 0.0, 0.8)
			hb.sphere(hc, Vector3(r, r, r) * 1.12, hood, 22, 12, _rz(0.55), 0.0, 1.55)
			hb.tube(hc + Vector3(-0.36, 0.22, 0), hc + Vector3(-0.66, 0.0, 0), 0.14, 0.0, hood, 12, false)
			if s.head == "hood_rogue":
				hb.sphere(hc, Vector3(r, r, r) * 1.03, MB.c("#7a2a48"), 20, 8, _pole(_dir(0.0, -0.75)), 0.0, 0.55)
		"wizard":
			for zz in [1.0, -1.0]:
				hb.sphere(hc + _dir(1.25 * zz, -0.15) * r * 0.95, Vector3(0.14, 0.16, 0.12), hair, 12, 8)
				hb.sphere(hc + _dir(0.33 * zz, 0.2) * r * 0.99, Vector3(0.03, 0.03, 0.07), MB.c("#ffffff"), 10, 6, _face_basis(_dir(0.33 * zz, 0.2)))
			var hat := MB.c(s.armor)
			var tilt := _rz(0.12)
			hb.lathe([Vector2(0.0, 0.035), Vector2(0.5, 0.02), Vector2(0.6, 0.0), Vector2(0.58, -0.025), Vector2(0.0, -0.02)], hc + Vector3(0, 0.2, 0), hat, 26, tilt)
			var p0 := hc + Vector3(-0.02, 0.21, 0)
			var p1 := hc + Vector3(-0.08, 0.55, 0)
			var p2 := hc + Vector3(-0.2, 0.8, 0)
			var p3 := hc + Vector3(-0.44, 0.9, 0)
			hb.tube(p0, p1, 0.36, 0.22, hat, 18, false)
			hb.tube(p1, p2, 0.22, 0.1, hat, 16, false)
			hb.tube(p2, p3, 0.1, 0.0, hat, 12, false)
			hb.sphere(p1, Vector3(0.22, 0.02, 0.22), hat, 14, 4)
			hb.torus(hc + Vector3(-0.03, 0.27, 0), 0.33, 0.035, MB.c("#f0c850"), 24, 6, tilt)
			for st in [[p1 + Vector3(0.12, 0.05, 0.15), 0.06], [p0 + Vector3(0.18, 0.2, -0.2), 0.045]]:
				var pts := PackedVector2Array()
				for i in 10:
					var aa := -PI / 2 + TAU * i / 10.0
					var rr: float = st[1] if i % 2 == 0 else st[1] * 0.45
					pts.append(Vector2(cos(aa), -sin(aa)) * rr)
				hb.slab(pts, st[0], 0.015, MB.c("#fff2a0", MB.EMIT), Basis(Vector3.UP, -0.6))
		"feather":
			hb.sphere(hc, Vector3(r, r, r) * 1.05, hair, 22, 12, _rz(0.3), 0.0, 1.4)
			hb.torus(hc + Vector3(0.01, 0.14, 0), r * 1.03, 0.035, MB.c("#a8e040"), 26, 6, _rz(0.25))
			var fc := ["#a8e040", "#f0f0e0", "#e05a3a"]
			for i in 3:
				var base := hc + Vector3(-0.3, 0.3, (i - 1) * 0.1)
				hb.slab(PackedVector2Array([Vector2(0, 0.0), Vector2(0.06, 0.15), Vector2(0.0, 0.34), Vector2(-0.06, 0.15)]),
					base, 0.02, MB.c(fc[i]), Basis(Vector3.UP, PI / 2 + (i - 1) * 0.25) * _rz(0.25 + i * 0.25))
		"halo":
			hb.sphere(hc, Vector3(r, r, r) * 1.05, hair, 22, 12, _rz(0.25), 0.0, 1.5)
			hb.sphere(hc + Vector3(-0.12, -0.1, 0), Vector3(0.35, 0.42, 0.4), hair, 16, 10)
			for zz in [1.0, -1.0]:
				hb.sphere(hc + _dir(1.35 * zz, -0.4) * r * 0.96, Vector3(0.1, 0.2, 0.1), hair, 12, 8)
			hb.sphere(hc + _dir(0.0, 0.62) * r * 1.0, Vector3(0.06, 0.06, 0.2), hair, 12, 6, _face_basis(_dir(0.0, 0.62)))


static func _weapons(out: Dictionary, s: Dictionary) -> void:
	var steel := MB.c("#e4ecf8")
	var gold := MB.c("#f0c850")
	var wood := MB.c("#7a4a2a")
	match s.weapon:
		"sword":
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.1, 0), Vector3(0, -0.07, 0), 0.028, 0.028, wood, 8)
			w.sphere(Vector3(0, 0.12, 0), Vector3(0.04, 0.04, 0.04), gold, 10, 6)
			w.box(Vector3(0, -0.08, 0), Vector3(0.13, 0.025, 0.03), gold)
			w.slab(PackedVector2Array([Vector2(-0.045, -0.09), Vector2(0.045, -0.09), Vector2(0.04, -0.62), Vector2(0.0, -0.72), Vector2(-0.04, -0.62)]),
				Vector3.ZERO, 0.025, steel)
			out.weapon_r = w.commit()
			var sh := MeshBuilder.new()
			var pts := PackedVector2Array([Vector2(-0.2, 0.2), Vector2(0.2, 0.2), Vector2(0.21, -0.02), Vector2(0.12, -0.2), Vector2(0.0, -0.3), Vector2(-0.12, -0.2), Vector2(-0.21, -0.02)])
			var rot := Basis(Vector3(1, 0, 0), PI / 2) * Basis(Vector3(0, 0, 1), PI / 2)
			sh.slab(pts, Vector3(0, -0.06, 0), 0.05, MB.c("#3f73d6"), Basis(Vector3(0, 1, 0), PI / 2) * Basis(Vector3(0, 0, 1), 0.0))
			sh.slab(PackedVector2Array([Vector2(-0.025, 0.17), Vector2(0.025, 0.17), Vector2(0.025, -0.24), Vector2(-0.025, -0.24)]), Vector3(0.03, -0.06, 0), 0.02, gold, Basis(Vector3(0, 1, 0), PI / 2))
			sh.slab(PackedVector2Array([Vector2(-0.16, 0.06), Vector2(0.16, 0.06), Vector2(0.16, 0.01), Vector2(-0.16, 0.01)]), Vector3(0.03, -0.06, 0), 0.02, gold, Basis(Vector3(0, 1, 0), PI / 2))
			out.weapon_l = sh.commit()
		"axe":
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.28, 0), Vector3(0, -0.72, 0), 0.032, 0.032, wood, 8)
			w.sphere(Vector3(0, -0.74, 0), Vector3(0.045, 0.045, 0.045), gold, 10, 6)
			var blade := PackedVector2Array([Vector2(0.03, -0.46), Vector2(0.2, -0.38), Vector2(0.3, -0.5), Vector2(0.3, -0.66), Vector2(0.2, -0.74), Vector2(0.03, -0.66)])
			w.slab(blade, Vector3.ZERO, 0.03, steel)
			var blade2 := PackedVector2Array()
			for i in range(blade.size() - 1, -1, -1):
				blade2.append(Vector2(-blade[i].x * 0.75, blade[i].y))
			w.slab(blade2, Vector3.ZERO, 0.03, steel)
			w.tube(Vector3(0, -0.47, 0), Vector3(0, -0.66, 0), 0.045, 0.045, gold, 8)
			out.weapon_r = w.commit()
		"katana":
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.2, 0), Vector3(0, -0.04, 0), 0.026, 0.026, MB.c("#30303e"), 8)
			w.sphere(Vector3(0, -0.05, 0), Vector3(0.075, 0.018, 0.075), gold, 12, 5)
			var pts := PackedVector2Array([Vector2(-0.022, -0.06), Vector2(0.024, -0.06), Vector2(0.03, -0.42), Vector2(0.018, -0.7), Vector2(-0.02, -0.82), Vector2(-0.02, -0.62), Vector2(-0.024, -0.3)])
			w.slab(pts, Vector3.ZERO, 0.016, steel)
			out.weapon_r = w.commit()
		"bow":
			var w := MeshBuilder.new()
			var pts := []
			for i in 9:
				var t := -1.0 + i * 0.25
				pts.append(Vector3(t * 0.5, 0.15 * t * t - 0.02, 0))
			for i in 8:
				var rr := 0.03 - absf(-1.0 + (i + 0.5) * 0.25) * 0.015
				w.tube(pts[i], pts[i + 1], rr, rr, MB.c("#b07a3a"), 8, false)
				w.sphere(pts[i + 1], Vector3(rr, rr, rr), MB.c("#b07a3a"), 8, 5)
			w.tube(pts[0], pts[8], 0.007, 0.007, MB.c("#f4ead0", MB.NOLINE), 5)
			w.box(Vector3(0, -0.02, 0), Vector3(0.06, 0.035, 0.035), MB.c("#6a4a2a"))
			out.weapon_l = w.commit()
			# 오른손: 화살 한 대 (당길 때 보임)
			var a := MeshBuilder.new()
			a.tube(Vector3(0, 0.05, 0), Vector3(0, -0.62, 0), 0.01, 0.01, MB.c("#e8d0a0"), 6)
			a.tube(Vector3(0, -0.62, 0), Vector3(0, -0.72, 0), 0.03, 0.0, MB.c("#dfe8f5"), 8)
			a.slab(PackedVector2Array([Vector2(0, 0.08), Vector2(0.03, 0.0), Vector2(0, -0.02), Vector2(-0.03, 0.0)]), Vector3(0, 0.02, 0), 0.01, MB.c("#e8404a"))
			out.weapon_r = a.commit()
		"daggers":
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.08, 0), Vector3(0, -0.05, 0), 0.024, 0.024, MB.c("#2e2438"), 8)
			w.box(Vector3(0, -0.06, 0), Vector3(0.08, 0.018, 0.025), MB.c("#9a3a5a"))
			w.slab(PackedVector2Array([Vector2(-0.035, -0.07), Vector2(0.035, -0.07), Vector2(0.0, -0.42)]), Vector3.ZERO, 0.018, steel)
			var m := w.commit()
			out.weapon_r = m
			out.weapon_l = m
		_:
			var orb: Array = {"staff_fire": ["#fff2a0", "#ff6a1a"], "staff_nature": ["#f0ffb0", "#6ad03a"], "staff_light": ["#ffffff", "#ffd24a"]}[s.weapon]
			var shaft := wood if s.weapon == "staff_fire" else (MB.c("#e8e0d0") if s.weapon == "staff_nature" else MB.c("#f6eccc"))
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.32, 0), Vector3(0, -0.92, 0), 0.03, 0.035, shaft, 8)
			w.sphere(Vector3(0, -1.08, 0), Vector3(0.11, 0.11, 0.11), MB.c(orb[1], MB.EMIT), 14, 9)
			w.sphere(Vector3(0.03, -1.11, 0.03), Vector3(0.05, 0.05, 0.05), MB.c(orb[0], MB.EMIT_HI), 10, 6)
			if s.weapon == "staff_nature":
				for zz in [1.0, -1.0]:
					w.tube(Vector3(0, -0.92, 0), Vector3(0.0, -1.12, 0.14 * zz), 0.025, 0.012, shaft, 6, false)
					w.slab(PackedVector2Array([Vector2(0, 0), Vector2(0.05, -0.07), Vector2(0, -0.16), Vector2(-0.05, -0.07)]), Vector3(0, -0.9, 0.08 * zz), 0.012, MB.c("#5ab84a"), Basis(Vector3(1, 0, 0), 0.8 * zz))
			else:
				w.torus(Vector3(0, -1.08, 0), 0.15, 0.022, MB.c("#f0c850"), 18, 5, Basis(Vector3(0, 0, 1), PI / 2))
				w.tube(Vector3(0, -0.9, 0), Vector3(0, -0.95, 0), 0.05, 0.03, MB.c("#f0c850"), 8)
			out.weapon_r = w.commit()


# ═══════════════════ 몹 ═══════════════════
static func mob(kind: String) -> Model3D:
	var m := Model3D.new()
	m.kind = kind
	m.mat = toon_material(0.4)
	m.humanoid = false
	match kind:
		"mon_goblin", "mon_yeti", "boss_stage", "boss_raid", "boss_moss":
			_humanoid_mob(m, kind)
		_:
			_blob_mob(m, kind)
	return m


static func _blob_mob(m: Model3D, kind: String) -> void:
	var key := "mob_" + kind
	var parts: Dictionary = _mesh_cache.get(key, {})
	var build := parts.is_empty()
	m.hip_h = 0.0
	m.body = _node(m, Vector3.ZERO, "Body")
	match kind:
		"mon_slime":
			m.height = 0.95
			if build:
				var b := MeshBuilder.new()
				b.lathe([Vector2(0, 0.86), Vector2(0.2, 0.83), Vector2(0.4, 0.7), Vector2(0.52, 0.48), Vector2(0.56, 0.24), Vector2(0.52, 0.06), Vector2(0.42, 0.0), Vector2(0, 0.0)],
					Vector3.ZERO, MB.c("#5fd35a"), 20)
				b.shade_y(0, 0.0, 0.86, 0.6, 0.25)
				# 정수리 물방울 꼭지 (뒷모습에서도 슬라임으로 읽히게)
				var tip0 := b.verts.size()
				b.lathe([Vector2(0, 0.2), Vector2(0.035, 0.15), Vector2(0.075, 0.07), Vector2(0.08, 0.02), Vector2(0, -0.04)],
					Vector3(-0.06, 0.84, 0), MB.c("#7fe27a"), 12, _rz(0.35))
				b.shade_y(tip0, 0.8, 1.05, 0.85, 0.3)
				b.sphere(Vector3(0.12, 0.66, 0.24), Vector3(0.12, 0.07, 0.06), MB.c("#e8ffe0", MB.EMIT), 12, 6, _rz(-0.6))
				b.sphere(Vector3(-0.2, 0.66, -0.2), Vector3(0.1, 0.055, 0.05), MB.c("#e8ffe0", MB.EMIT), 10, 6, _rz(0.6))
				parts.body = b.commit()
				var hb := MeshBuilder.new()
				parts.face = _face(hb, Vector3(0, 0.36, 0), 0.565, "mob", "#1d5a20")
			_mi(m.body, parts.body, m.mat)
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
		"mon_mushroom":
			m.height = 1.25
			if build:
				var b := MeshBuilder.new()
				b.lathe([Vector2(0, 0.7), Vector2(0.25, 0.68), Vector2(0.3, 0.5), Vector2(0.33, 0.26), Vector2(0.31, 0.07), Vector2(0.23, 0.0), Vector2(0, 0.0)], Vector3.ZERO, MB.c("#fff1dc"), 18)
				for zz in [0.13, -0.13]:
					b.sphere(Vector3(0.06, 0.04, zz), Vector3(0.12, 0.065, 0.09), MB.c("#8a5a3a"), 10, 6)
				parts.body = b.commit()
				var cb := MeshBuilder.new()
				cb.lathe([Vector2(0, 0.5), Vector2(0.24, 0.47), Vector2(0.4, 0.34), Vector2(0.45, 0.18), Vector2(0.41, 0.07), Vector2(0.2, 0.03), Vector2(0, 0.05)],
					Vector3.ZERO, MB.c("#e8323e"), 22)
				for sp in [[0.5, 0.95, 0.1], [1.7, 0.6, 0.11], [-1.0, 0.7, 0.1], [2.9, 0.8, 0.09], [-2.2, 0.5, 0.1], [0.1, 0.32, 0.09]]:
					var d := _dir(sp[0], sp[1])
					var sp_pos := Vector3(d.x * 0.425, 0.05 + d.y * 0.41, d.z * 0.425)
					cb.sphere(sp_pos, Vector3(0.025, sp[2], sp[2]), MB.c("#fff6f0", MB.NOLINE), 10, 6, _face_basis(Vector3(d.x, d.y * 1.3, d.z)))
				parts.cap = cb.commit()
				var hb := MeshBuilder.new()
				parts.face = _face(hb, Vector3(0, 0.4, 0), 0.31, "mob", "#7a2a3a")
			_mi(m.body, parts.body, m.mat)
			var cap := _node(m.body, Vector3(0, 0.66, 0), "Cap")
			_mi(cap, parts.cap, m.mat)
			m.extra["cap"] = cap
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
		"mon_bat":
			m.height = 1.5
			m.hip_h = 0.85
			m.body.position.y = 0.85
			if build:
				var b := MeshBuilder.new()
				b.sphere(Vector3.ZERO, Vector3(0.3, 0.29, 0.3), MB.c("#8a5ac8"), 18, 12)
				for zz in [1.0, -1.0]:
					b.tube(Vector3(-0.02, 0.18, 0.14 * zz), Vector3(-0.04, 0.42, 0.22 * zz), 0.09, 0.0, MB.c("#6a3aa8"), 10)
				b.sphere(Vector3(0.0, -0.22, 0), Vector3(0.12, 0.08, 0.14), MB.c("#a07ad8"), 10, 6)
				for zz in [0.05, -0.05]:
					b.tube(Vector3(0.24, -0.08, zz), Vector3(0.26, -0.16, zz), 0.022, 0.0, MB.c("#ffffff"), 6)
				parts.body = b.commit()
				var w := MeshBuilder.new()
				var pts := PackedVector2Array([Vector2(0.0, 0.08), Vector2(0.25, 0.22), Vector2(0.6, 0.18), Vector2(0.62, -0.02), Vector2(0.45, 0.02), Vector2(0.38, -0.12), Vector2(0.22, -0.05), Vector2(0.0, -0.1)])
				w.slab(pts, Vector3.ZERO, 0.025, MB.c("#7a4ab8"), Basis(Vector3(1, 0, 0), -PI / 2) * Basis(Vector3(0, 0, 1), -PI / 2))
				parts.wing_r = w.commit()
				var w2 := MeshBuilder.new()
				w2.slab(pts, Vector3.ZERO, 0.025, MB.c("#7a4ab8"), Basis(Vector3(1, 0, 0), PI / 2) * Basis(Vector3(0, 0, 1), -PI / 2))
				parts.wing_l = w2.commit()
				var hb := MeshBuilder.new()
				parts.face = _face(hb, Vector3(0, 0.0, 0), 0.3, "angry", "#3a0a2a")
			_mi(m.body, parts.body, m.mat)
			for zz in [1.0, -1.0]:
				var wn := _node(m.body, Vector3(-0.05, 0.08, 0.2 * zz))
				_mi(wn, parts.wing_r if zz > 0 else parts.wing_l, m.mat)
				wn.rotation.x = -0.45 * zz
				m.extra["wing_r" if zz > 0 else "wing_l"] = wn
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
		"mon_scorpion":
			m.height = 1.0
			if build:
				var b := MeshBuilder.new()
				var sand := MB.c("#e0a050")
				b.sphere(Vector3(0.12, 0.26, 0), Vector3(0.3, 0.2, 0.26), sand, 16, 10)
				b.sphere(Vector3(-0.22, 0.24, 0), Vector3(0.24, 0.17, 0.22), MB.c("#c8843a"), 14, 9)
				for i in 3:
					for zz in [1.0, -1.0]:
						var x := 0.1 - i * 0.16
						b.tube(Vector3(x, 0.2, 0.18 * zz), Vector3(x + 0.04, 0.14, 0.38 * zz), 0.03, 0.025, MB.c("#a0602a"), 6)
						b.tube(Vector3(x + 0.04, 0.14, 0.38 * zz), Vector3(x + 0.08, 0.0, 0.44 * zz), 0.025, 0.012, MB.c("#a0602a"), 6)
				for zz in [1.0, -1.0]:
					b.tube(Vector3(0.3, 0.26, 0.16 * zz), Vector3(0.5, 0.24, 0.3 * zz), 0.05, 0.045, sand, 8)
					b.sphere(Vector3(0.6, 0.26, 0.32 * zz), Vector3(0.13, 0.08, 0.09), sand, 12, 7)
					b.tube(Vector3(0.66, 0.28, 0.34 * zz), Vector3(0.8, 0.3, 0.3 * zz), 0.05, 0.0, MB.c("#c8843a"), 8)
					b.tube(Vector3(0.66, 0.23, 0.3 * zz), Vector3(0.78, 0.22, 0.26 * zz), 0.04, 0.0, MB.c("#c8843a"), 8)
				parts.body = b.commit()
				var t := MeshBuilder.new()
				var pts := [Vector3(0, 0, 0), Vector3(-0.15, 0.18, 0), Vector3(-0.17, 0.42, 0), Vector3(-0.05, 0.6, 0), Vector3(0.14, 0.66, 0)]
				for i in pts.size():
					t.sphere(pts[i], Vector3(1, 1, 1) * (0.12 - i * 0.012), MB.c("#e0a050" if i % 2 == 0 else "#c8843a"), 12, 8)
				t.tube(Vector3(0.14, 0.66, 0), Vector3(0.32, 0.56, 0), 0.06, 0.0, MB.c("#fff4e0"), 8)
				parts.tail = t.commit()
				var hb := MeshBuilder.new()
				parts.face = _face(hb, Vector3(0.2, 0.28, 0), 0.24, "angry", "#5a2a0a")
			_mi(m.body, parts.body, m.mat)
			var tail := _node(m.body, Vector3(-0.38, 0.3, 0), "Tail")
			_mi(tail, parts.tail, m.mat)
			m.extra["tail"] = tail
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
		"mon_imp":
			m.height = 1.3
			m.hip_h = 0.25
			m.body.position.y = 0.25
			if build:
				var b := MeshBuilder.new()
				b.lathe([Vector2(0, 1.05), Vector2(0.06, 0.92), Vector2(0.2, 0.7), Vector2(0.36, 0.45), Vector2(0.42, 0.25), Vector2(0.36, 0.06), Vector2(0.2, -0.02), Vector2(0, -0.03)],
					Vector3.ZERO, MB.c("#ff7a1a", 0.35), 20)
				b.lathe([Vector2(0, 0.7), Vector2(0.12, 0.55), Vector2(0.24, 0.35), Vector2(0.27, 0.2), Vector2(0.22, 0.08), Vector2(0, 0.06)],
					Vector3(0.12, 0.0, 0.0), MB.c("#fff0a0", MB.EMIT_HI), 16)
				for zz in [1.0, -1.0]:
					b.tube(Vector3(-0.05, 0.55, 0.25 * zz), Vector3(-0.12, 0.95, 0.4 * zz), 0.12, 0.0, MB.c("#ff9a2a", 0.35), 10)
				parts.body = b.commit()
				var hb := MeshBuilder.new()
				parts.face = _face(hb, Vector3(0.0, 0.32, 0), 0.38, "angry", "#5a1a08")
			_mi(m.body, parts.body, m.mat, Vector3.ZERO, false)
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
		"mon_wisp":
			m.height = 1.4
			m.hip_h = 0.35
			m.body.position.y = 0.35
			if build:
				var b := MeshBuilder.new()
				b.lathe([Vector2(0, 1.0), Vector2(0.25, 0.96), Vector2(0.42, 0.8), Vector2(0.46, 0.58), Vector2(0.4, 0.35), Vector2(0.28, 0.15), Vector2(0.12, -0.08), Vector2(0, -0.2)],
					Vector3.ZERO, MB.c("#8a5ad8", 0.45), 20)
				b.shade_y(0, -0.2, 1.0, 0.55, 0.3)
				# 뒤로 흩날리는 불꽃 꼬리 (뒷모습 실루엣)
				var t0 := b.verts.size()
				b.tube(Vector3(-0.12, 0.88, 0), Vector3(-0.42, 1.32, 0), 0.17, 0.01, MB.c("#b48cff", 0.4), 10)
				b.tube(Vector3(-0.3, 0.7, 0.2), Vector3(-0.66, 0.98, 0.36), 0.12, 0.01, MB.c("#a47cf0", 0.42), 10)
				b.tube(Vector3(-0.3, 0.7, -0.2), Vector3(-0.66, 0.98, -0.36), 0.12, 0.01, MB.c("#a47cf0", 0.42), 10)
				b.shade_y(t0, 0.6, 1.3, 0.8, 0.45)
				parts.body = b.commit()
				var eb := MeshBuilder.new()
				var d := Vector3(1, 0.05, 0.15).normalized()
				var bas := _face_basis(d)
				eb.sphere(Vector3.ZERO, Vector3(0.06, 0.2, 0.2), MB.c("#ffffff"), 16, 10, bas)
				eb.sphere(bas * Vector3(0.05, 0, 0), Vector3(0.03, 0.11, 0.11), MB.c("#50e8ff", MB.EMIT), 14, 8, bas)
				eb.sphere(bas * Vector3(0.07, 0, 0), Vector3(0.02, 0.055, 0.055), MB.c("#1d1530", MB.NOLINE), 10, 6, bas)
				eb.sphere(bas * Vector3(0.085, 0.04, 0.03), Vector3(0.01, 0.025, 0.025), MB.c("#ffffff", MB.EMIT_HI), 8, 5, bas)
				parts.face = [eb, Vector3(0.43, 0.6, 0.06), MeshBuilder.new().sphere(Vector3.ZERO, Vector3(0.01, 0.01, 0.01), MB.c("#1d1530", MB.NOLINE), 4, 3), Vector3(0.36, 0.4, 0)]
			_mi(m.body, parts.body, m.mat, Vector3.ZERO, false)
			m.head = _node(m.body, Vector3.ZERO)
			_attach_face(m.head, parts.face, m.mat, m)
	_mesh_cache[key] = parts


static func _humanoid_mob(m: Model3D, kind: String) -> void:
	var key := "mob_" + kind
	var parts: Dictionary = _mesh_cache.get(key, {})
	var build := parts.is_empty()
	var cfg: Dictionary = {
		"mon_goblin": {"skin": "#7cc84a", "cloth": "#a0784a", "boots": "#5a3a24", "hr": 0.36, "torso": 0.22, "hip": 0.34, "arm": 0.26, "h": 1.35},
		"mon_yeti": {"skin": "#e4ecfa", "cloth": "#e4ecfa", "boots": "#9fb2d6", "hr": 0.36, "torso": 0.36, "hip": 0.36, "arm": 0.3, "h": 1.55},
		"boss_stage": {"skin": "#d83848", "cloth": "#5a2a44", "boots": "#3a1a24", "hr": 0.42, "torso": 0.34, "hip": 0.42, "arm": 0.32, "h": 1.75},
		"boss_raid": {"skin": "#6a4ab8", "cloth": "#3a2a78", "boots": "#20124a", "hr": 0.42, "torso": 0.34, "hip": 0.42, "arm": 0.32, "h": 1.8},
		"boss_moss": {"skin": "#6f9a4a", "cloth": "#5c4630", "boots": "#3e3020", "hr": 0.42, "torso": 0.37, "hip": 0.42, "arm": 0.34, "h": 1.75},
	}[kind]
	var hr: float = cfg.hr
	var tw: float = cfg.torso
	m.hip_h = cfg.hip
	m.height = cfg.h
	var face_style := "angry"
	if build:
		var skin := MB.c(cfg.skin)
		var cloth := MB.c(cfg.cloth)
		var b := MeshBuilder.new()
		b.lathe([Vector2(0.0, 0.5), Vector2(tw * 0.6, 0.48), Vector2(tw, 0.36), Vector2(tw * 1.05, 0.2), Vector2(tw * 0.92, 0.04), Vector2(tw * 0.6, -0.06), Vector2(0, -0.06)],
			Vector3.ZERO, cloth if kind != "mon_yeti" else skin, 18)
		match kind:
			"mon_goblin":
				b.torus(Vector3(0, 0.06, 0), tw * 0.95, 0.03, MB.c("#5a3a24"), 18, 5)
			"mon_yeti":
				b.sphere(Vector3(0.12, 0.25, 0), Vector3(0.22, 0.24, 0.28), MB.c("#dbe6f8"), 14, 8)
			"boss_stage":
				b.slab(PackedVector2Array([Vector2(0, 0.16), Vector2(0.18, 0.0), Vector2(0.0, -0.16), Vector2(-0.18, 0.0)]), Vector3(tw * 1.0, 0.26, 0), 0.05, MB.c("#1d1020"), Basis(Vector3.UP, PI / 2))
				b.sphere(Vector3(tw * 1.03, 0.26, 0), Vector3(0.06, 0.06, 0.06), MB.c("#ffb020", MB.EMIT_HI), 12, 8)
				for zz in [1.0, -1.0]:
					b.tube(Vector3(0, 0.44, 0.3 * zz), Vector3(-0.05, 0.72, 0.45 * zz), 0.1, 0.0, MB.c("#e8ecf4"), 10)
			"boss_moss":   # 이끼 거인: 어깨·등에 이끼 덩어리와 버섯
				for zz in [1.0, -1.0]:
					b.sphere(Vector3(-0.02, 0.44, 0.3 * zz), Vector3(0.2, 0.14, 0.2), MB.c("#4f8a36"), 12, 7)
					b.sphere(Vector3(-0.12, 0.5, 0.2 * zz), Vector3(0.13, 0.1, 0.13), MB.c("#79b84a"), 10, 6)
				for mp in [Vector3(-0.3, 0.3, 0.12), Vector3(-0.28, 0.16, -0.16), Vector3(-0.25, 0.42, -0.05)]:
					b.tube(mp, mp + Vector3(-0.08, 0.06, 0), 0.03, 0.03, MB.c("#efe2c4"), 6)
					b.sphere(mp + Vector3(-0.1, 0.08, 0), Vector3(0.09, 0.05, 0.09), MB.c("#e0483a"), 10, 6)
				b.torus(Vector3(0, 0.08, 0), tw * 0.98, 0.035, MB.c("#3e3020"), 18, 5)
			"boss_raid":
				b.lathe([Vector2(tw * 0.95, 0.04), Vector2(tw * 1.2, -0.2), Vector2(tw * 1.4, -0.42), Vector2(0, -0.42)], Vector3.ZERO, cloth, 18)
				for i in 3:
					b.box(Vector3(tw * 0.98, 0.3 - i * 0.1, 0), Vector3(0.02, 0.012, 0.1 - i * 0.02), MB.c("#c890ff", MB.EMIT), Basis())
		parts.body = b.commit()
		var hb := MeshBuilder.new()
		var hc := Vector3(0, hr * 0.9, 0)
		hb.sphere(hc, Vector3(hr, hr * 0.95, hr), skin, 20, 12)
		match kind:
			"mon_goblin":
				for zz in [1.0, -1.0]:
					hb.tube(hc + Vector3(-0.02, 0.05, hr * 0.85 * zz), hc + Vector3(-0.12, 0.2, hr * 1.9 * zz), 0.1, 0.0, skin, 10)
				hb.sphere(hc + _dir(0.0, -0.2) * hr * 0.98, Vector3(0.09, 0.07, 0.07), MB.c("#6ab038"), 10, 6)
			"mon_yeti":
				hb.sphere(hc + Vector3(0.12, -0.02, 0), Vector3(0.28, 0.24, 0.3), MB.c("#8aaee0"), 16, 10)
				for zz in [1.0, -1.0]:
					hb.tube(hc + Vector3(-0.05, 0.25, 0.2 * zz), hc + Vector3(0.0, 0.42, 0.32 * zz), 0.06, 0.0, MB.c("#c8d8f0"), 8)
			"boss_stage":
				for zz in [1.0, -1.0]:
					hb.tube(hc + Vector3(0, 0.22, 0.28 * zz), hc + Vector3(-0.05, 0.5, 0.42 * zz), 0.09, 0.05, MB.c("#f4ecd8"), 10, false)
					hb.tube(hc + Vector3(-0.05, 0.5, 0.42 * zz), hc + Vector3(0.06, 0.72, 0.38 * zz), 0.05, 0.0, MB.c("#f4ecd8"), 10, false)
			"boss_raid":
				for zz in [1.0, -1.0]:
					hb.tube(hc + Vector3(-0.05, 0.25, 0.22 * zz), hc + Vector3(-0.25, 0.65, 0.36 * zz), 0.08, 0.0, MB.c("#e0d0ff"), 10)
			"boss_moss":   # 머리 위 풀숲 + 나뭇가지 뿔
				for q in [Vector3(-0.08, hr * 0.85, 0.0), Vector3(0.02, hr * 0.78, 0.2), Vector3(0.0, hr * 0.8, -0.2), Vector3(-0.2, hr * 0.7, 0.1)]:
					hb.sphere(hc + q, Vector3(0.17, 0.12, 0.17), MB.c("#5fa03e"), 10, 6)
				for zz in [1.0, -1.0]:
					hb.tube(hc + Vector3(-0.02, 0.3, 0.24 * zz), hc + Vector3(-0.1, 0.62, 0.4 * zz), 0.06, 0.02, MB.c("#7a5634"), 8)
					hb.tube(hc + Vector3(-0.08, 0.52, 0.36 * zz), hc + Vector3(0.05, 0.66, 0.5 * zz), 0.03, 0.0, MB.c("#7a5634"), 6)
		var face: Array
		if kind == "boss_stage" or kind == "boss_raid" or kind == "boss_moss":
			# 보스: 빛나는 눈
			var eb := MeshBuilder.new()
			var col: String = {"boss_stage": "#ffd040", "boss_raid": "#ff60d0", "boss_moss": "#c8ff50"}[kind]
			var el := -0.05
			var origin := Vector3(0, hc.y + hr * sin(el), 0)
			for az in [0.38, -0.38]:
				var d := _dir(az, el)
				var bas := _face_basis(d)
				eb.sphere(hc + d * hr * 0.97 - origin, Vector3(0.04, 0.07, 0.1), MB.c(col, MB.EMIT_HI), 12, 8, bas * Basis(Vector3(1, 0, 0), 0.35 if az > 0 else -0.35))
				var bc := hc + _dir(az, el + 0.3) * hr - origin
				eb.box(bc, Vector3(0.03, 0.025, 0.11), MB.c("#1d1530", MB.NOLINE), _face_basis(_dir(az, el + 0.3)) * Basis(Vector3(1, 0, 0), 0.5 if az > 0 else -0.5))
			var mb := MeshBuilder.new()
			var md := _dir(0.0, -0.45)
			var mpts := PackedVector2Array([Vector2(-0.12, 0.02), Vector2(0.12, 0.02), Vector2(0.09, -0.05), Vector2(0.0, -0.07), Vector2(-0.09, -0.05)])
			mb.slab(mpts, Vector3.ZERO, 0.02, MB.c("#ffffff", MB.NOLINE), _face_basis(md) * Basis(Vector3.UP, PI / 2))
			face = [eb, origin, mb, hc + md * hr * 1.0]
		else:
			face = _face(hb, hc, hr, "angry", "#3a1a10")
		parts.head = hb.commit()
		parts.face = face
		var ab := MeshBuilder.new()
		var arm_r := 0.09 if kind == "mon_goblin" else 0.12
		ab.sphere(Vector3(0, -cfg.arm * 0.4, 0), Vector3(arm_r, cfg.arm * 0.55, arm_r), skin, 12, 8)
		ab.sphere(Vector3(0, -cfg.arm, 0), Vector3(1, 1, 1) * arm_r * 1.05, skin, 10, 7)
		if kind == "boss_stage" or kind == "boss_raid" or kind == "mon_yeti" or kind == "boss_moss":
			for i in 3:
				ab.tube(Vector3(0.04, -cfg.arm - 0.06, (i - 1) * 0.05), Vector3(0.1, -cfg.arm - 0.16, (i - 1) * 0.06), 0.025, 0.0, MB.c("#f4ecd8"), 6)
		parts.arm = ab.commit()
		var lb := MeshBuilder.new()
		lb.tube(Vector3(0, 0.02, 0), Vector3(0, -cfg.hip * 0.6, 0), 0.1, 0.09, MB.c(cfg.boots) if kind != "mon_yeti" else skin, 10)
		lb.sphere(Vector3(0.04, -cfg.hip * 0.78, 0), Vector3(0.14, 0.09, 0.11), MB.c(cfg.boots), 12, 7)
		parts.leg = lb.commit()
		if kind == "mon_goblin":
			var w := MeshBuilder.new()
			w.tube(Vector3(0, 0.06, 0), Vector3(0, -0.05, 0), 0.02, 0.02, MB.c("#5a3a24"), 6)
			w.slab(PackedVector2Array([Vector2(-0.03, -0.05), Vector2(0.03, -0.05), Vector2(0.0, -0.34)]), Vector3.ZERO, 0.016, MB.c("#d8e0f0"))
			parts.weapon = w.commit()
		if kind == "boss_raid":
			var wb := MeshBuilder.new()
			var pts := PackedVector2Array([Vector2(0.0, 0.1), Vector2(0.4, 0.5), Vector2(1.1, 0.55), Vector2(1.2, 0.1), Vector2(0.95, 0.2), Vector2(0.8, -0.15), Vector2(0.5, 0.0), Vector2(0.3, -0.3), Vector2(0.0, -0.15)])
			wb.slab(pts, Vector3.ZERO, 0.03, MB.c("#5a3aa8"), Basis(Vector3(1, 0, 0), -PI / 2) * Basis(Vector3(0, 0, 1), -PI / 2))
			parts.wing_r = wb.commit()
			var wb2 := MeshBuilder.new()
			wb2.slab(pts, Vector3.ZERO, 0.03, MB.c("#5a3aa8"), Basis(Vector3(1, 0, 0), PI / 2) * Basis(Vector3(0, 0, 1), -PI / 2))
			parts.wing_l = wb2.commit()
		_mesh_cache[key] = parts
	m.humanoid = true
	m.body = _node(m, Vector3(0, m.hip_h, 0), "Body")
	_mi(m.body, parts.body, m.mat)
	m.head = _node(m.body, Vector3(0, 0.5, 0), "Head")
	_mi(m.head, parts.head, m.mat)
	_attach_face(m.head, parts.face, m.mat, m)
	m.arm_r = _node(m.body, Vector3(0, 0.38, tw + 0.06))
	_mi(m.arm_r, parts.arm, m.mat)
	m.hand_r = _node(m.arm_r, Vector3(0, -cfg.arm, 0))
	m.arm_l = _node(m.body, Vector3(0, 0.38, -tw - 0.06))
	_mi(m.arm_l, parts.arm, m.mat)
	m.hand_l = _node(m.arm_l, Vector3(0, -cfg.arm, 0))
	m.leg_r = _node(m.body, Vector3(0, -0.02, tw * 0.45))
	_mi(m.leg_r, parts.leg, m.mat)
	m.leg_l = _node(m.body, Vector3(0, -0.02, -tw * 0.45))
	_mi(m.leg_l, parts.leg, m.mat)
	m.base_arm_r = Vector2(25, 70)
	m.base_arm_l = Vector2(20, 0)
	if parts.has("weapon"):
		_mi(m.hand_r, parts.weapon, m.mat)
	if parts.has("wing_r"):
		for zz in [1.0, -1.0]:
			var wn := _node(m.body, Vector3(-0.22, 0.42, 0.14 * zz))
			_mi(wn, parts.wing_r if zz > 0 else parts.wing_l, m.mat)
			wn.rotation = Vector3(-0.85 * zz, 0.35 * zz, 0.0)
			m.extra["wing_r" if zz > 0 else "wing_l"] = wn
