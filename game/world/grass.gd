## 풀 장식(그리기 전용: 충돌·길찾기·저장 없음). 마른 풀 사진으로 만든 카드(tools/art/make_grass_atlas.py) CARDS장을 엇갈려 세운
## 덤불 메시를 지형 청크마다 TILE m 칸으로 나눈 MultiMesh로 그린다(칸 단위로 화면 밖·먼 곳은 통째로 빠짐).
## - 배치: 작업 스레드(ChunkBuilder.build_chunk → place). 지면 메시와 같은 삼각형 높이, 아스팔트·건물 부지·가파른 비탈 제외.
## - 셰이더(grass.gdshader): 바람에 흔들리고, 그리는 거리 끝에서 땅으로 줄어들어 칸이 빠질 때 튀지 않는다. 그림자는 받기만 한다.
## - 설정 "grass": 0 끔 / 1 적게 / 2 보통 / 3 많이. 배치 순서를 섞어 두어 앞에서부터 일부만 그리면 고르게 줄어들고, 거리도 단계마다 다르다.
## - 플레이어 건축물(토대 등) 밑의 풀은 숨긴다(TerrainChunk.update_grass_cover).
class_name Grass
extends RefCounted

const TILE := 16.0
## 지터 격자 간격(m): 칸마다 덤불이 하나 날 수 있다
const CELL := 0.9
## 설정 grass 값별 그리는 비율과 거리(풀이 땅으로 다 줄어드는 곳, m)
const LEVEL_FRACTION := [0.0, 0.5, 0.8, 1.0]
const LEVEL_RANGE := [0.0, 26.0, 42.0, 60.0]
## 거리 끝에서 이만큼 앞부터 줄어들기 시작한다(m)
const FADE := 14.0
const MAX_LEVEL := 3
const MAX_RANGE := 60.0
## 덤불 하나에 세우는 풀 카드 수와 카드 크기(m). 그림에는 카드가 ATLAS_COLS x ATLAS_ROWS장 있다.
const CARDS := 3
## 뿌리를 땅에 묻는 깊이(m): 비탈에서 카드 밑단이 뜨지 않게
const SINK := 0.06
const CARD_WIDTH := 1.5
const CARD_HEIGHT := 0.72
const ATLAS_COLS := 2
const ATLAS_ROWS := 4
const ATLAS := preload("res://assets/textures/grass/grass_cards.png")
## 격자 칸에 덤불이 날 확률(바이옴별)
const DENSITY := {"plains": 0.94, "forest": 0.6, "hills": 0.4, "snowfield": 0.06, "taiga": 0.06, "desert": 0.03, "scrub": 0.34, "badlands": 0.1, "palm_beach": 0.03, "deadland": 0.2}
## 덤불 키(바이옴별 배율): 숲 그늘과 산은 낮다
const TALLNESS := {"plains": 1.0, "forest": 0.7, "hills": 0.62, "snowfield": 0.85, "taiga": 0.75, "desert": 0.85, "scrub": 0.8, "badlands": 0.8, "palm_beach": 0.9, "deadland": 0.7}
## 덤불 너비(바이옴별 배율): 산에는 작은 포기만 드문드문
const WIDENESS := {"plains": 1.0, "forest": 0.9, "hills": 0.5, "snowfield": 0.7, "taiga": 0.7, "desert": 0.65, "scrub": 0.6, "badlands": 0.65, "palm_beach": 0.7, "deadland": 0.6}
## 땅색 대신 마른 풀 색을 쓰는 바이옴(산의 바위색·눈·모래색 풀이 되지 않게)
const DRY_GRASS := {"hills": Color("857a55"), "snowfield": Color("7d735a"), "taiga": Color("706850"), "desert": Color("8b7346"), "scrub": Color("806a40"), "badlands": Color("7e6440"), "palm_beach": Color("86784c"), "deadland": Color("655d40")}
## 이보다 가파르면(지면 법선 y) 풀 없음(지형이 바위로 바뀌는 기준과 같음)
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


## 청크 하나의 풀(작업 스레드에서 부름). src = ChunkBuilder.build_chunk의 grass_src:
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
			var build := PackedVector2Array()  # 너비·키 배율
			var lean := PackedVector2Array()  # 땅 기울기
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
						if gen.site_distance(s, wx, wz) < SITE_MARGIN:
							if s.has("clear") and FacilityGen.grass_grows(s, wx, wz, gen.atlas.facility_noise(wx, wz)):
								continue
							on_site = true
							break
					if on_site:
						continue
					pts.append(Vector3(lx, hn.x - SINK, lz))
					var c: Color = DRY_GRASS[b] if DRY_GRASS.has(b) else GroundPaint.base_color(gen, wx, wz)
					cols.append(Color(c.r * tint, c.g * 0.985 * tint, c.b * 0.95 * tint))
					build.append(Vector2(WIDENESS.get(b, 1.0), TALLNESS.get(b, 1.0)))
					lean.append(Vector2(hn.z, hn.w))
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
				var s := rng.randf_range(0.8, 1.2)
				var basis := Basis(Vector3.UP, rng.randf() * TAU).scaled(Vector3(s * build[order[k]].x, s * rng.randf_range(0.7, 1.3) * build[order[k]].y, s * build[order[k]].x))
				# 카드 밑단이 비탈을 따라 눕게(줄기는 위로 선 채)
				var g := lean[order[k]]
				basis.x.y = basis.x.x * g.x + basis.x.z * g.y
				basis.z.y = basis.z.x * g.x + basis.z.z * g.y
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


## 지면 메시(ChunkBuilder.build_chunk와 같은 삼각형 감김)의 높이, 법선 y, x·z 방향 기울기: Vector4(높이, 법선 y, dy/dx, dy/dz).
static func mesh_height_normal(hs: PackedFloat32Array, n: int, cell: float, lx: float, lz: float) -> Vector4:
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
	return Vector4(h, 1.0 / sqrt(1.0 + gx * gx + gz * gz), gx, gz)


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


## 풀 덤불 메시(모든 칸이 공유): 가운데를 어긋나게 지나는 풀 카드 CARDS장. 뿌리 y = 0, 위로 갈수록 바깥으로 살짝 눕는다.
## UV2 = (카드 번호, 높이 0~1): 셰이더가 덤불마다 다른 그림을 고르고 끝만 흔든다. 법선 = 위쪽으로 둥글게.
static func clump_mesh() -> ArrayMesh:
	if _mesh != null:
		return _mesh
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261221
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var picks := PackedVector2Array()
	for c in CARDS:
		var a := (c + rng.randf_range(-0.2, 0.2)) * PI / CARDS
		var side := Vector3(cos(a), 0.0, sin(a))
		var out := Vector3(-side.z, 0.0, side.x)
		var root := out * rng.randf_range(-0.22, 0.22)
		var lean := out * rng.randf_range(-0.16, 0.16)
		var w := CARD_WIDTH * 0.5
		var h := CARD_HEIGHT * rng.randf_range(0.9, 1.05)
		var quad := [[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]]
		for i: int in [0, 1, 2, 0, 2, 3]:
			var u: float = quad[i][0]
			var v: float = quad[i][1]
			verts.append(root + side * w * u + (lean + Vector3.UP * h) * v)
			norms.append((Vector3.UP + side * u * 0.45 + out * 0.15).normalized())
			uvs.append(Vector2(u * 0.5 + 0.5, 1.0 - v))
			picks.append(Vector2(float(c) / CARDS, v))
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_TEX_UV2] = picks
	_mesh = ArrayMesh.new()
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return _mesh


## 풀 재질(모든 칸이 공유).
static func material() -> ShaderMaterial:
	if _material == null:
		_material = ShaderMaterial.new()
		_material.shader = SHADER
		_material.set_shader_parameter("cards", ATLAS)
		set_level(MAX_LEVEL - 1)
	return _material


## 설정 grass 값 → 그릴 비율.
static func level_fraction(level: int) -> float:
	return LEVEL_FRACTION[clampi(level, 0, MAX_LEVEL)]


## 설정 grass 값 → 풀이 보이는 거리(m).
static func level_range(level: int) -> float:
	return LEVEL_RANGE[clampi(level, 0, MAX_LEVEL)]


## 칸 노드는 가운데 기준으로 이 거리 밖이면 통째로 안 그린다(칸 모서리 풀까지 다 줄어든 뒤).
static func tile_range(level: int) -> float:
	return level_range(level) + TILE * 0.75


## 셰이더가 풀을 줄이는 거리를 설정에 맞춘다.
static func set_level(level: int) -> void:
	var end := maxf(level_range(level), FADE)
	material().set_shader_parameter("fade_begin", end - FADE)
	material().set_shader_parameter("fade_end", end)
	SurfaceMaterials.terrain_material().set_shader_parameter("grass_end", level_range(level))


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
