## 건축 부품의 겉모습: 충돌 덩어리(PieceShapes.solids)를 등급에 맞는 뼈대·판·장식으로 바꿔 메시를 만든다.
## 메시의 면 0 = 본체(등급 표면), 면 1 = 테두리·장식(trim). 같은 모양은 메시 하나를 공유한다.
class_name PieceLook
extends RefCounted

const STICK := 0.05

static var _cache: Dictionary = {}


## 부품 메시. 토대는 깊이가 제각각이라 0.25m 단위로 올려 공유한다(땅속으로 조금 더 들어갈 뿐).
static func mesh_for(type: String, cls: String, tier: String, depth := 1.0, sides := 0) -> ArrayMesh:
	var d := ceilf(depth * 4.0) / 4.0 if cls == "foundation" else 1.0
	var key := "%s|%s|%.2f|%d" % [type, tier, d, sides]
	if not _cache.has(key):
		_cache[key] = _build(type, cls, tier, d, sides)
	return _cache[key]


## 문짝 하나씩 따로 도는 부품은 덩어리마다 메시 하나.
static func leaf_mesh(solid: Dictionary, tier: String, key: String) -> ArrayMesh:
	var ck := "leaf|%s|%s" % [key, tier]
	if not _cache.has(ck):
		var main: Array = []
		var trim: Array = []
		if solid.has("ladder"):
			_ladder(solid["box"], trim)
		else:
			_wall_panel(solid["panel"], tier, main, trim)
		if tier == "twig":
			main.append_array(trim)
			trim = []
		_cache[ck] = _commit(main, trim)
	return _cache[ck]


## 세로 기둥 둘과 발판들.
static func _ladder(b: Dictionary, out: Array) -> void:
	var size: Vector3 = b["size"]
	var mid: Vector3 = (b["xform"] as Transform3D).origin
	for x: float in [-1.0, 1.0]:
		out.append(PieceShapes.box(Vector3(0.06, size.y, 0.08), mid + Vector3(x * (size.x - 0.06) * 0.5, 0, 0)))
	var rungs := roundi(size.y / 0.3)
	for i in rungs:
		out.append(PieceShapes.box(Vector3(size.x - 0.12, 0.045, 0.045), mid + Vector3(0, -size.y * 0.5 + (i + 0.5) * size.y / rungs, 0)))


static func _build(type: String, cls: String, tier: String, depth: float, sides: int) -> ArrayMesh:
	var main: Array = []
	var trim: Array = []
	if type == "pier":
		_pier(depth, tier, main, trim)
		return _commit(main, trim)
	for s: Dictionary in PieceShapes.solids(type, depth, sides):
		var panel: Dictionary = s.get("panel", {})
		match cls:
			"wall":
				_wall_panel(panel, tier, main, trim)
			"foundation", "floor":
				_deck_panel(panel, tier, type.ends_with("_frame"), main, trim)
			"roof":
				if panel.is_empty():
					_roof_slab(s, tier, main, trim)
				else:
					_wall_panel(panel, tier, main, trim)
			"stairs", "ramp":
				_solid_part(s, tier, main, trim)
			_:
				main.append(s)
	return _commit(main, trim)


static func _commit(main: Array, trim: Array) -> ArrayMesh:
	var mesh := PieceShapes.mesh_of(main if not main.is_empty() else trim)
	if not main.is_empty() and not trim.is_empty():
		PieceShapes.mesh_of(trim, mesh)
	return mesh


## 평면 위 두 점을 잇는 막대.
static func _stick(a: Vector2, b: Vector2, width: float, z0: float, z1: float, xf: Transform3D) -> Dictionary:
	var d := (b - a).normalized()
	var n := Vector2(-d.y, d.x) * width * 0.5
	return PieceShapes.prism(PackedVector2Array([a - n, b - n, b + n, a + n]), z0, z1, xf)


## 볼록 도형을 세로(vertical)나 가로로 일정 간격으로 자른 선분들.
static func _slices(o: PackedVector2Array, spacing: float, vertical: bool) -> Array:
	var lo := INF
	var hi := -INF
	for p in o:
		var v := p.x if vertical else p.y
		lo = minf(lo, v)
		hi = maxf(hi, v)
	var count := maxi(1, roundi((hi - lo) / spacing) - 1)
	var out: Array = []
	for i in count:
		var at := lerpf(lo, hi, (i + 1.0) / (count + 1.0))
		var cuts: Array[float] = []
		for k in o.size():
			var a := o[k]
			var b := o[(k + 1) % o.size()]
			var va := a.x if vertical else a.y
			var vb := b.x if vertical else b.y
			if (va < at) != (vb < at):
				var p := a.lerp(b, (at - va) / (vb - va))
				cuts.append(p.y if vertical else p.x)
		if cuts.size() == 2:
			out.append([Vector2(at, cuts[0]), Vector2(at, cuts[1])] if vertical else [Vector2(cuts[0], at), Vector2(cuts[1], at)])
	return out


static func _size_of(o: PackedVector2Array) -> Vector2:
	var r := Rect2(o[0], Vector2.ZERO)
	for p in o:
		r = r.expand(p)
	return r.size


static func _wall_panel(p: Dictionary, tier: String, main: Array, trim: Array) -> void:
	var o: PackedVector2Array = p["outline"]
	var z0: float = p["z0"]
	var z1: float = p["z1"]
	var xf: Transform3D = p["xform"]
	var mid := (z0 + z1) * 0.5
	var size := _size_of(o)
	var small := minf(size.x, size.y) < 0.5
	if small and tier != "twig":
		trim.append(PieceShapes.prism(o, z0, z1, xf))
		return
	match tier:
		"twig":
			trim.append_array(PieceShapes.ring(o, 0.07, mid - 0.04, mid + 0.04, xf))
			if small:
				return
			for s: Array in _slices(o, 0.26, true):
				main.append(_stick(s[0], s[1], STICK, mid - 0.03, mid + 0.02, xf))
			for s: Array in _slices(o, 0.75, false):
				main.append(_stick(s[0], s[1], STICK, mid + 0.015, mid + 0.055, xf))
		"wood":
			trim.append_array(PieceShapes.ring(o, 0.13, z0, z1, xf))
			main.append(PieceShapes.prism(PieceShapes.inset(o, 0.12), z0 + 0.045, z1 - 0.045, xf))
			for s: Array in _slices(o, 1.5, false):
				trim.append(_stick(s[0], s[1], 0.12, z0 + 0.012, z1 - 0.012, xf))
		"stone":
			main.append(PieceShapes.prism(o, z0 + 0.02, z1 - 0.02, xf))
			trim.append_array(PieceShapes.ring(o, 0.16, z0, z1, xf))
		"metal":
			main.append(PieceShapes.prism(PieceShapes.inset(o, 0.07), z0 + 0.06, z1 - 0.06, xf))
			trim.append_array(PieceShapes.ring(o, 0.08, z0, z1, xf))
			for s: Array in _slices(o, 0.5, true):
				trim.append(_stick(s[0], s[1], 0.06, z0 + 0.03, z1 - 0.03, xf))
		_:
			main.append(PieceShapes.prism(PieceShapes.inset(o, 0.17), z0 + 0.03, z1 - 0.03, xf))
			trim.append_array(PieceShapes.ring(o, 0.18, z0, z1, xf))
			for s: Array in _slices(o, 1.5, false):
				trim.append(_stick(s[0], s[1], 0.18, z0, z1, xf))


static func _deck_panel(p: Dictionary, tier: String, beam: bool, main: Array, trim: Array) -> void:
	var o: PackedVector2Array = p["outline"]
	var z0: float = p["z0"]
	var z1: float = p["z1"]
	var xf: Transform3D = p["xform"]
	if beam:
		trim.append(PieceShapes.prism(o, z0, z1, xf))
		return
	if tier == "twig":
		trim.append_array(PieceShapes.ring(o, 0.1, z1 - 0.1, z1, xf))
		for s: Array in _slices(o, 0.19, false):
			main.append(_stick(s[0], s[1], 0.12, z1 - 0.05, z1 - 0.005, xf))
		for s: Array in _slices(o, 1.0, true):
			main.append(_stick(s[0], s[1], 0.08, z1 - 0.12, z1 - 0.05, xf))
		if z1 - z0 > PieceShapes.FLOOR_T + 0.01:
			# 토대: 모서리마다 땅에 박은 말뚝
			var leg := PieceShapes.inset(o, 0.09)
			for v in leg:
				trim.append(PieceShapes.prism(PackedVector2Array([v + Vector2(-0.07, -0.07), v + Vector2(0.07, -0.07), v + Vector2(0.07, 0.07), v + Vector2(-0.07, 0.07)]), z0, z1 - 0.1, xf))
		return
	var rim: float = {"wood": 0.12, "stone": 0.2, "metal": 0.08}.get(tier, 0.16)
	var thick := minf(z1 - z0, 0.24)
	trim.append_array(PieceShapes.ring(o, rim, z1 - thick, z1, xf))
	main.append(PieceShapes.prism(PieceShapes.inset(o, rim), z0 if thick >= z1 - z0 else z1 - thick, z1, xf))
	if thick < z1 - z0:
		main.append(PieceShapes.prism(PieceShapes.inset(o, 0.04), z0, z1 - thick, xf))
	elif tier == "wood":
		for s: Array in _slices(o, 1.0, true):
			trim.append(_stick(s[0], s[1], 0.1, z0 - 0.06, z0, xf))


## 선착장: 틈을 둔 널판과 그 밑의 들보, 네 귀퉁이의 기둥(판 위로 조금 솟음)과 물에 닿는 고무 받침.
static func _pier(depth: float, tier: String, main: Array, trim: Array) -> void:
	var g := PieceShapes.G
	if tier == "stone":
		main.append(PieceShapes.box(Vector3(g, 0.3, g), Vector3(0, -0.15, 0)))
	else:
		var n := 12
		for i in n:
			main.append(PieceShapes.box(Vector3(g, 0.08, g / n - 0.025), Vector3(0, -0.04, (i + 0.5) * g / n - g * 0.5)))
	var under := -0.3 if tier == "stone" else -0.08
	for s: float in [-1.0, 1.0]:
		trim.append(PieceShapes.box(Vector3(0.14, PieceShapes.PIER_T + under, g), Vector3(s * (g * 0.5 - 0.08), (under - PieceShapes.PIER_T) * 0.5, 0)))
		trim.append(PieceShapes.box(Vector3(g - 0.3, 0.2, 0.12), Vector3(0, under - 0.1, s * (g * 0.5 - 0.08))))
	var at := g * 0.5 - 0.22
	for x: float in [-at, at]:
		for z: float in [-at, at]:
			trim.append(PieceShapes.box(Vector3(PieceShapes.PIER_POST, depth + 0.02, PieceShapes.PIER_POST), Vector3(x, 0.02 - (depth + 0.02) * 0.5, z)))


static func _roof_slab(s: Dictionary, tier: String, main: Array, trim: Array) -> void:
	if tier != "twig":
		main.append(s)
		return
	# 잔가지 지붕: 기울어진 테두리와 가로대
	var v: PackedVector3Array = s["verts"]
	var n: int = s["n"]
	var a := v[0]
	var right := (v[1] - v[0]).normalized()
	var up := PieceShapes.face_normal(v, [0, 2, 1])
	if up.y < 0.0:
		up = -up
	var xf := Transform3D(Basis(right, up.cross(right), up), a)
	var inv := xf.affine_inverse()
	var o := PackedVector2Array()
	for i in n:
		var l := inv * v[i]
		o.append(Vector2(l.x, l.y))
	trim.append_array(PieceShapes.ring(o, 0.1, -0.1, 0.0, xf))
	for c: Array in _slices(o, 0.19, false):
		main.append(_stick(c[0], c[1], 0.13, -0.05, -0.005, xf))
	for c: Array in _slices(o, 1.0, true):
		main.append(_stick(c[0], c[1], 0.08, -0.12, -0.05, xf))


## 계단·경사로: 덩어리 그대로에 디딤판 끝(또는 경사로 옆면)에 테를 두른다.
static func _solid_part(s: Dictionary, _tier: String, main: Array, trim: Array) -> void:
	main.append(s)
	if s.has("box"):
		var b: Dictionary = s["box"]
		var size: Vector3 = b["size"]
		var xf: Transform3D = b["xform"]
		if size.y > 0.05:
			trim.append(PieceShapes.box(Vector3(size.x + 0.03, 0.05, size.z + 0.03), xf * Vector3(0, size.y * 0.5 - 0.02, 0), xf.basis))


# ---------------------------------------------------------------- 재질

## [본체 재질, 장식 재질]. 많이 부서질수록 어둡다(dmg 0~1).
## finish·color = 꾸민 겉면과 칠한 색(DecorDB). 테두리는 등급 그대로 두어 어느 등급인지 보이게 한다.
static func materials(tier: String, dmg: float, shade := 0.0, finish := "", color := "") -> Array:
	var dark := int(dmg * 4.0) * 0.08 + shade
	var surface := DecorDB.surface_of(finish, tier)
	var main := SurfaceMaterials.get_material(surface, dark) if color.is_empty() else SurfaceMaterials.painted(surface, dark, color)
	return [main, SurfaceMaterials.get_material(StructureDB.tier_trim(tier), dark)]
