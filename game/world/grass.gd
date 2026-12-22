## 풀 장식(그리기 전용: 충돌·길찾기·저장 없음). 이 프로젝트에서 만든 풀 덤불 메시(풀잎 삼각형 BLADES장) 하나를
## 지형 청크마다 TILE m 칸으로 나눈 MultiMesh로 그린다(칸 단위로 화면 밖·먼 곳은 통째로 빠짐).
## - 배치: 작업 스레드(TerrainGen.build_chunk → place). 지면 메시와 같은 삼각형 높이, 아스팔트·건물 부지·가파른 비탈 제외.
## - 셰이더(grass.gdshader): 바람에 흔들리고, FADE_BEGIN~FADE_END에서 땅으로 줄어들어 칸이 빠질 때 튀지 않는다. 그림자 없음.
## - 설정 "grass": 0 끔 / 1 적게 / 2 보통(배치 순서를 섞어 두어 앞에서부터 일부만 그리면 고르게 줄어든다).
## - 플레이어 건축물(토대 등) 밑의 풀은 숨긴다(TerrainChunk.update_grass_cover).
class_name Grass
extends RefCounted

const TILE := 16.0
## 지터 격자 간격(m): 칸마다 덤불이 하나 날 수 있다
const CELL := 1.15
const FADE_BEGIN := 26.0
const FADE_END := 38.0
## 칸 노드는 가운데 기준으로 이 거리 밖이면 통째로 안 그린다(칸 모서리 풀까지 다 줄어든 뒤)
const TILE_RANGE := FADE_END + TILE * 0.75
const BLADES := 9
## 격자 칸에 덤불이 날 확률(바이옴별)
const DENSITY := {"plains": 0.85, "forest": 0.55, "hills": 0.35}
## 설정 grass 값별 그리는 비율
const LEVEL_FRACTION := [0.0, 0.45, 1.0]
## 이보다 가파르면(지면 법선 y) 풀 없음(지형이 흙·바위 색으로 바뀌는 기준과 같음)
const MIN_NORMAL_Y := 0.8
## 아스팔트 가장자리에서 더 비우는 폭(m)
const ROAD_MARGIN := 0.4
## 건물·마당 부지 둘레로 더 비우는 폭(m)
const SITE_MARGIN := 0.8
## MultiMesh 버퍼 한 덤불 = 변환 12 + 색 4
const STRIDE := 16
const SHADER := preload("res://game/world/grass.gdshader")

static var _mesh: ArrayMesh
static var _material: ShaderMaterial


## 청크 하나의 풀(작업 스레드에서 부름). src = TerrainGen.build_chunk의 grass_src:
## hs = 지면 높이 격자((n+1)², 청크 기준), rd = 여유 m칸 포함 격자(gw²)의 도로 중심 거리(비었으면 도로 없음), sites = 건물·마당 부지.
## 반환: 칸 배열 [{center(청크 기준), count, buffer(STRIDE씩, 칸 기준 변환), pos(청크 기준)}].
static func place(gen: TerrainGen, cx: int, cz: int, src: Dictionary) -> Array:
	var hs: PackedFloat32Array = src["hs"]
	var rd: PackedFloat64Array = src["rd"]
	var n: int = src["n"]
	var cell: float = src["cell"]
	var gw: int = src["gw"]
	var m: int = src["m"]
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([gen.seed_value, cx, cz, "grass"])  # 자원·마을 난수와 따로(월드 배치에 영향 없음)
	var origin := gen.chunk_origin(cx, cz)
	var size := gen.chunk_size
	var road_clear := gen.roads.half_width + ROAD_MARGIN if gen.roads != null else 0.0
	var sites: Array = src.get("sites", [])
	var tiles_per_side := int(round(size / TILE))
	var steps := int(floor(TILE / CELL))
	var step := TILE / steps
	var out: Array = []
	for tj in tiles_per_side:
		for ti in tiles_per_side:
			var t0 := Vector2(ti * TILE, tj * TILE)
			var pts := PackedVector3Array()
			var cols := PackedColorArray()
			for gj in steps:
				for gi in steps:
					var lx := t0.x + (gi + rng.randf()) * step
					var lz := t0.y + (gj + rng.randf()) * step
					var roll := rng.randf()
					var tint := rng.randf_range(0.85, 1.12)
					var wx := origin.x + lx
					var wz := origin.z + lz
					var b := gen.biome(wx, wz)
					if roll >= float(DENSITY.get(b, 0.0)):
						continue
					var hn := mesh_height_normal(hs, n, cell, lx, lz)
					if hn.y < MIN_NORMAL_Y:
						continue
					if not rd.is_empty() and grid_lerp(rd, gw, cell, m, lx, lz) < road_clear:
						continue
					var on_site := false
					for s: Dictionary in sites:
						if gen._site_distance(s, wx, wz) < SITE_MARGIN:
							if s.has("clear") and FacilityGen.grass_grows(s, wx, wz, gen.facility_noise(wx, wz)):
								continue
							on_site = true
							break
					if on_site:
						continue
					pts.append(Vector3(lx, hn.x - 0.02, lz))
					var c := gen.base_color(wx, wz)
					cols.append(Color(c.r * 1.12 * tint, c.g * 1.16 * tint, c.b * 1.05 * tint))
			if pts.is_empty():
				continue
			# 순서를 섞어 두면 설정 "적게"에서 앞부분만 그려도 칸 전체에 고르게 남는다
			var order := range(pts.size())
			for k in range(order.size() - 1, 0, -1):
				var r := rng.randi_range(0, k)
				var tmp: int = order[k]
				order[k] = order[r]
				order[r] = tmp
			var center := Vector3(t0.x + TILE * 0.5, 0.0, t0.y + TILE * 0.5)
			var hsum := 0.0
			for p in pts:
				hsum += p.y
			center.y = hsum / pts.size()
			var buf := PackedFloat32Array()
			buf.resize(pts.size() * STRIDE)
			var pos := PackedVector3Array()
			pos.resize(pts.size())
			for k in order.size():
				var p := pts[order[k]]
				pos[k] = p
				var s := rng.randf_range(0.7, 1.3)
				var basis := Basis(Vector3.UP, rng.randf() * TAU).scaled(Vector3(s, s * rng.randf_range(0.8, 1.25), s))
				write_instance(buf, k, Transform3D(basis, p - center), cols[order[k]])
			out.append({"center": center, "count": pts.size(), "buffer": buf, "pos": pos})
	return out


## MultiMesh 버퍼(TRANSFORM_3D + 색)에 덤불 하나를 쓴다. 변환은 행 우선 3x4(기저 행 + 원점), 그다음 색 RGBA.
static func write_instance(buf: PackedFloat32Array, i: int, xf: Transform3D, col: Color) -> void:
	var o := i * STRIDE
	var bs := xf.basis
	buf[o] = bs.x.x
	buf[o + 1] = bs.y.x
	buf[o + 2] = bs.z.x
	buf[o + 3] = xf.origin.x
	buf[o + 4] = bs.x.y
	buf[o + 5] = bs.y.y
	buf[o + 6] = bs.z.y
	buf[o + 7] = xf.origin.y
	buf[o + 8] = bs.x.z
	buf[o + 9] = bs.y.z
	buf[o + 10] = bs.z.z
	buf[o + 11] = xf.origin.z
	buf[o + 12] = col.r
	buf[o + 13] = col.g
	buf[o + 14] = col.b
	buf[o + 15] = col.a


## 버퍼 i번째 덤불의 변환(시험·숨기기용).
static func read_transform(buf: PackedFloat32Array, i: int) -> Transform3D:
	var o := i * STRIDE
	var bs := Basis(Vector3(buf[o], buf[o + 4], buf[o + 8]), Vector3(buf[o + 1], buf[o + 5], buf[o + 9]), Vector3(buf[o + 2], buf[o + 6], buf[o + 10]))
	return Transform3D(bs, Vector3(buf[o + 3], buf[o + 7], buf[o + 11]))


## 지면 메시(TerrainGen.build_chunk와 같은 삼각형 감김)의 높이와 그 삼각형 법선 y: Vector2(높이, 법선 y).
static func mesh_height_normal(hs: PackedFloat32Array, n: int, cell: float, lx: float, lz: float) -> Vector2:
	var i := clampi(floori(lx / cell), 0, n - 1)
	var j := clampi(floori(lz / cell), 0, n - 1)
	var fx := lx / cell - i
	var fz := lz / cell - j
	var w := n + 1
	var h00 := hs[j * w + i]
	var h10 := hs[j * w + i + 1]
	var h01 := hs[(j + 1) * w + i]
	var h11 := hs[(j + 1) * w + i + 1]
	var dx: float
	var dz: float
	var h: float
	if fx >= fz:  # 삼각형 (p00, p10, p11)
		dx = h10 - h00
		dz = h11 - h10
		h = h00 + dx * fx + dz * fz
	else:  # 삼각형 (p00, p11, p01)
		dx = h11 - h01
		dz = h01 - h00
		h = h00 + dx * fx + dz * fz
	var gx := dx / cell
	var gz := dz / cell
	return Vector2(h, 1.0 / sqrt(1.0 + gx * gx + gz * gz))


## 여유 m칸 포함 격자 값(도로 거리)을 청크 기준 (lx, lz)에서 쌍선형 보간.
static func grid_lerp(g: PackedFloat64Array, gw: int, cell: float, m: int, lx: float, lz: float) -> float:
	var fx := lx / cell + m
	var fz := lz / cell + m
	var i := clampi(floori(fx), 0, gw - 2)
	var j := clampi(floori(fz), 0, gw - 2)
	var ax := fx - i
	var az := fz - j
	var a := lerpf(g[j * gw + i], g[j * gw + i + 1], ax)
	var b := lerpf(g[(j + 1) * gw + i], g[(j + 1) * gw + i + 1], ax)
	return lerpf(a, b, az)


## 풀 덤불 메시(모든 칸이 공유). 가운데에서 바깥으로 기운 풀잎 삼각형 BLADES장, 뿌리 y = 0.
## 정점 색은 밝기만(뿌리 어둡게 → 끝 밝게), 실제 색은 덤불마다 MultiMesh 색(바이옴 색)이 곱해진다.
static func clump_mesh() -> ArrayMesh:
	if _mesh != null:
		return _mesh
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261221
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var cols := PackedColorArray()
	for b in BLADES:
		var a := (b + rng.randf_range(-0.3, 0.3)) * TAU / BLADES
		var r := rng.randf_range(0.04, 0.3)
		var base := Vector3(cos(a) * r, 0.0, sin(a) * r)
		var out := Vector3(cos(a), 0.0, sin(a))
		var face := a + PI * 0.5 + rng.randf_range(-0.6, 0.6)
		var side := Vector3(cos(face), 0.0, sin(face)) * rng.randf_range(0.03, 0.045)
		var tip := base + out * rng.randf_range(0.08, 0.22) + Vector3.UP * rng.randf_range(0.3, 0.6)
		for v: Vector3 in [base - side, base + side, tip]:
			verts.append(v)
			norms.append(Vector3.UP)
		var dark := rng.randf_range(0.5, 0.6)
		cols.append(Color(dark, dark, dark))
		cols.append(Color(dark, dark, dark))
		cols.append(Color(1.0, 1.0, 1.0))
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_COLOR] = cols
	_mesh = ArrayMesh.new()
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return _mesh


## 풀 재질(모든 칸이 공유).
static func material() -> ShaderMaterial:
	if _material == null:
		_material = ShaderMaterial.new()
		_material.shader = SHADER
		_material.set_shader_parameter("fade_begin", FADE_BEGIN)
		_material.set_shader_parameter("fade_end", FADE_END)
	return _material


## 설정 grass(0~2) → 그릴 비율.
static func level_fraction(level: int) -> float:
	return LEVEL_FRACTION[clampi(level, 0, LEVEL_FRACTION.size() - 1)]


## 풀 셰이더 첫 준비(컴파일)를 월드를 불러올 때 하도록 땅속 깊이 보이지 않는 덤불 하나를 둔다(게임 중 멈칫 방지).
static func warm_up(parent: Node) -> void:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.mesh = clump_mesh()
	mm.instance_count = 1
	mm.set_instance_transform(0, Transform3D(Basis.IDENTITY, Vector3(0.0, -500.0, 0.0)))
	var mmi := MultiMeshInstance3D.new()
	mmi.name = "GrassWarmUp"
	mmi.multimesh = mm
	mmi.material_override = material()
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(mmi)
