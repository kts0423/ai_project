## 먼 풍경(월드 판 3): 청크가 올라오는 거리 밖의 섬 전체와 바다, 시설의 높은 건물을 성긴 메시로 보여 준다.
## 그리기 전용이라 충돌·길찾기·저장이 없다. 올라온 청크 자리는 작은 마스크 그림(청크 하나 = 한 칸)으로 가린다.
class_name Horizon
extends Node3D

const TERRAIN_SHADER := preload("res://game/world/far_terrain.gdshader")
const OCEAN_SHADER := preload("res://game/world/far_ocean.gdshader")
## 배경 나무: 섬 땅 한 칸(16m)에 세우는 평균 그루 수(가까운 숲의 밀도와 비슷하게). 자리는 진짜 나무와 다르고, 청크가 올라오면 숨는다.
const TREES_FOREST := 1.7
const TREES_OPEN := 0.14
## 배경 나무를 묶는 구역 한 변(m)과 그리는 거리(m)
const TREE_SECTOR := 416.0
## 먼 땅을 나누는 구역 한 변(격자 칸 수, 한 칸 16m): 화면 밖 구역은 통째로 빠진다
const LAND_SECTOR := 48
const TREE_RANGE := 1700.0
## 섬 둘레로 그리는 바다의 한 변(섬 반지름의 배수)
const OCEAN_SIZE := 7.0

var _gen: TerrainGen
var _mask := Image.new()
var _mask_tex: ImageTexture
var _first := Vector2i.ZERO  # 마스크 (0, 0)의 청크
var _side := 0
var _dirty := false
var _land_mat: ShaderMaterial
var _lands: Array[MeshInstance3D] = []
var _ocean: MeshInstance3D
var landmarks := {}  # 청크 -> [Node3D] 굴뚝·냉각탑처럼 멀리서도 보이는 건물


var _snow_tex: ImageTexture


func _init() -> void:
	name = "Horizon"


## 지형 생성기에 맞춰 다시 만든다. 섬이 아닌 월드(판 1·2)면 아무것도 그리지 않는다.
func setup(gen: TerrainGen) -> void:
	_gen = gen
	for c in get_children():
		c.queue_free()
	_lands.clear()
	_ocean = null
	landmarks.clear()
	if gen.island == null:
		_side = 0
		return
	var isl := gen.island
	_set_snow_map(gen)
	var span := (isl.n - 1) * isl.cell
	_first = Vector2i((isl.origin / gen.chunk_size).floor())
	_side = ceili(span / gen.chunk_size) + 1
	_mask = Image.create(_side, _side, false, Image.FORMAT_RG8)
	_mask_tex = ImageTexture.create_from_image(_mask)
	var rect := Vector4(_first.x * gen.chunk_size, _first.y * gen.chunk_size, _side * gen.chunk_size, _side * gen.chunk_size)
	var tm := ShaderMaterial.new()
	tm.shader = TERRAIN_SHADER
	tm.set_shader_parameter("mask_rect", rect)
	tm.set_shader_parameter("loaded_mask", _mask_tex)
	tm.set_shader_parameter("loaded_soft", _mask_tex)
	SurfaceMaterials.set_ground_layers(tm)
	tm.set_shader_parameter("layer_stretch", 9.0)
	tm.set_shader_parameter("grid", isl.cell)
	_land_mat = tm
	set_relief(int(Settings.get_value("effects")) >= 1)
	var trees := {}  # 구역 -> MultiMesh 버퍼
	for mesh in _land_meshes(gen, trees):
		var land := MeshInstance3D.new()
		land.name = "FarLand_%d" % _lands.size()
		land.mesh = mesh
		land.material_override = tm
		land.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		land.extra_cull_margin = 4.0  # 셰이더가 가장자리를 가라앉히는 깊이
		add_child(land)
		_lands.append(land)
	_add_trees(trees, rect)
	var om := ShaderMaterial.new()
	om.shader = OCEAN_SHADER
	om.set_shader_parameter("mask_rect", rect)
	om.set_shader_parameter("loaded_mask", _mask_tex)
	om.set_shader_parameter("height_map", ImageTexture.create_from_image(Image.create_from_data(isl.n, isl.n, false, Image.FORMAT_RF, isl.land.to_byte_array())))
	# 그림의 점은 칸 가운데에 있으므로 반 칸 넓혀 맞춘다
	om.set_shader_parameter("height_rect", Vector4(isl.origin.x - isl.cell * 0.5, isl.origin.y - isl.cell * 0.5, isl.n * isl.cell, isl.n * isl.cell))
	om.set_shader_parameter("sea_level", isl.sea)
	var plane := PlaneMesh.new()
	plane.size = Vector2.ONE * isl.radius * OCEAN_SIZE
	plane.subdivide_width = 24
	plane.subdivide_depth = 24
	_ocean = MeshInstance3D.new()
	_ocean.name = "FarOcean"
	_ocean.mesh = plane
	_ocean.material_override = om
	_ocean.position = Vector3(isl.center.x, isl.sea - 0.03, isl.center.y)
	_ocean.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_ocean)
	for e: Dictionary in FacilityGen.landmarks(gen):
		_add_landmark(e)
	_dirty = true


const SNOW_STEP := 4  # 눈 지대 그림의 한 점 = 섬 격자 네 칸(64m)


## 눈 지대가 어디인지를 담은 거친 그림(바위 셰이더가 윗면의 눈에 쓴다). 기후 지역이 없는 판에서는 온통 0.
func _set_snow_map(gen: TerrainGen) -> void:
	var isl := gen.island
	var n := ceili(float(isl.n) / SNOW_STEP)
	var step := isl.cell * SNOW_STEP
	var img := Image.create(n, n, false, Image.FORMAT_R8)
	if gen.has_climate():
		for j in n:
			for i in n:
				img.set_pixel(i, j, Color(gen.climate(isl.origin.x + (i + 0.5) * step, isl.origin.y + (j + 0.5) * step).x, 0.0, 0.0))
	_snow_tex = ImageTexture.create_from_image(img)
	RenderingServer.global_shader_parameter_set("snow_map", _snow_tex)
	RenderingServer.global_shader_parameter_set("snow_rect", Vector4(isl.origin.x, isl.origin.y, n * step, n * step))


## 먼 산의 울퉁불퉁한 빛(설정 "effects" 0이면 끔).
func set_relief(on: bool) -> void:
	if _land_mat != null:
		_land_mat.set_shader_parameter("relief", 0.8 if on else 0.0)


func _add_landmark(e: Dictionary) -> void:
	var holder := Node3D.new()
	holder.name = "Landmark_%s" % e["data"]["type"]
	holder.transform = e["xform"]
	var mi := MeshInstance3D.new()
	mi.mesh = TerrainChunk.building_mesh(e["data"], "mesh_far" if e["data"].has("mesh_far") else "mesh")
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	holder.add_child(mi)
	for n: Dictionary in e["data"]["nodes"]:
		if n["kind"] in ["smoke", "light_beam", "bucket_wheel"]:
			holder.add_child(FacilityNodes.make(n))
	add_child(holder)
	if not landmarks.has(e["chunk"]):
		landmarks[e["chunk"]] = []
	landmarks[e["chunk"]].append(holder)


## 청크가 올라오거나 내려갔다(다음 프레임에 마스크를 한 번만 다시 만든다).
func mark_dirty() -> void:
	_dirty = true


func _process(_delta: float) -> void:
	if not _dirty or _side == 0:
		return
	_dirty = false
	var cm := get_parent() as ChunkManager
	if cm != null:
		update_mask(cm.seen_chunks())


## r = 둘레까지 모두 올라온 청크(먼 땅을 버림), g = 올라온 청크(먼 바다를 버리고 먼 땅을 가라앉힘).
func update_mask(loaded: Dictionary) -> void:
	for c: Vector2i in landmarks:
		for lm: Node3D in landmarks[c]:
			lm.visible = not loaded.has(c)
	_mask.fill(Color.BLACK)
	for c: Vector2i in loaded:
		var p := c - _first
		if p.x < 0 or p.y < 0 or p.x >= _side or p.y >= _side:
			continue
		var inner := loaded.has(c + Vector2i.LEFT) and loaded.has(c + Vector2i.RIGHT) and loaded.has(c + Vector2i.UP) and loaded.has(c + Vector2i.DOWN)
		_mask.set_pixelv(p, Color(1.0 if inner else 0.0, 1.0, 0.0))
	_mask_tex.update(_mask)


func is_hidden_at(c: Vector2i) -> bool:
	var p := c - _first
	return p.x >= 0 and p.y >= 0 and p.x < _side and p.y < _side and _mask.get_pixelv(p).r > 0.5


## 섬 땅 메시: 16m 격자(물에 깊이 잠긴 칸은 뺌), 점마다 바이옴 색. LAND_SECTOR칸씩 나눈 메시들을 준다(땅이 없는 구역은 뺌).
static func _land_meshes(gen: TerrainGen, trees: Dictionary) -> Array[ArrayMesh]:
	var isl := gen.island
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([gen.seed_value, "far_trees"])
	var sides := {}  # 자원 종류 -> 모양마다 그림 한 변
	for kind: String in TreeMesh.FAR_KINDS:
		var list := PackedFloat32Array()
		for v: Array in ModelLibrary.resource_variants(kind):
			list.append(TreeMesh.far_side(v))
		sides[kind] = list
	var zoned := gen.world_version >= 15
	var biomes: Dictionary = gen.cfg["biomes"]
	var n := isl.n
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var mix := PackedColorArray()
	verts.resize(n * n)
	normals.resize(n * n)
	colors.resize(n * n)
	mix.resize(n * n)
	var low := isl.sea - 5.0
	for j in n:
		var z := isl.origin.y + j * isl.cell
		for i in n:
			var k := j * n + i
			var h := isl.land[k]
			var x := isl.origin.x + i * isl.cell
			verts[k] = Vector3(x, h, z)
			var l := isl.land[k - 1 if i > 0 else k]
			var r := isl.land[k + 1 if i < n - 1 else k]
			var u := isl.land[k - n if j > 0 else k]
			var d := isl.land[k + n if j < n - 1 else k]
			normals[k] = Vector3(l - r, 2.0 * isl.cell, u - d).normalized()
			if h > low:
				var g := GroundPaint.ground_point(gen, x, z)
				colors[k] = _far_color(g[0], g[1], h).srgb_to_linear()
				mix[k] = g[1]
				if h > isl.sea + (0.8 if zoned and gen.biome(x, z) == "palm_beach" else 2.5) and normals[k].y > 0.8:
					var mixed: Dictionary = biomes[gen.biome(x, z)].get("far_trees", {}) if zoned else {}
					if mixed.is_empty():
						mixed = {"tree": lerpf(TREES_OPEN, TREES_FOREST, g[1].r) * (1.0 - g[1].a)}
					for kind: String in mixed:
						for _t in int(float(mixed[kind]) + rng.randf()):
							var at := Vector2(x + rng.randf_range(-0.5, 0.5) * isl.cell, z + rng.randf_range(-0.5, 0.5) * isl.cell)
							if isl.coarse(at.x, at.y) < isl.sea + 0.4:
								continue  # 물가에서 바다 쪽으로 밀려난 것
							var vi: int = rng.randi() % (sides[kind] as PackedFloat32Array).size()
							_add_tree(trees, isl, at, TreeMesh.far_index(kind, vi), sides[kind][vi] * rng.randf_range(0.8, 1.2), rng.randf() * PI, TreeMesh.far_plain(kind))
	var out: Array[ArrayMesh] = []
	for sj in range(0, n - 1, LAND_SECTOR):
		for si in range(0, n - 1, LAND_SECTOR):
			var ni := mini(LAND_SECTOR, n - 1 - si)
			var nj := mini(LAND_SECTOR, n - 1 - sj)
			var index := PackedInt32Array()
			for j in nj:
				for i in ni:
					var k := (sj + j) * n + si + i
					if maxf(maxf(isl.land[k], isl.land[k + 1]), maxf(isl.land[k + n], isl.land[k + n + 1])) < low:
						continue
					var o := j * (ni + 1) + i
					index.append_array([o, o + 1, o + ni + 2, o, o + ni + 2, o + ni + 1])
			if index.is_empty():
				continue
			var arrays := []
			arrays.resize(Mesh.ARRAY_MAX)
			var v := PackedVector3Array()
			var nor := PackedVector3Array()
			var col := PackedColorArray()
			var mx := PackedColorArray()
			for j in nj + 1:  # 이웃 구역과 가장자리 점을 똑같이 가져 틈이 없다
				var from := (sj + j) * n + si
				v.append_array(verts.slice(from, from + ni + 1))
				nor.append_array(normals.slice(from, from + ni + 1))
				col.append_array(colors.slice(from, from + ni + 1))
				mx.append_array(mix.slice(from, from + ni + 1))
			arrays[Mesh.ARRAY_VERTEX] = v
			arrays[Mesh.ARRAY_NORMAL] = nor
			arrays[Mesh.ARRAY_COLOR] = col
			arrays[Mesh.ARRAY_CUSTOM0] = SurfaceMaterials.pack_mix(mx)
			arrays[Mesh.ARRAY_INDEX] = index
			var mesh := ArrayMesh.new()
			mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, SurfaceMaterials.MIX_FORMAT)
			out.append(mesh)
	return out


## 배경 나무 하나를 구역 버퍼(변환 12 + 사용자 값 4)에 더한다. 사용자 값 x = 그림 칸 번호, y = 색을 물들이지 않는 정도.
static func _add_tree(trees: Dictionary, isl: IslandMap, at: Vector2, index: int, side: float, yaw: float, plain := 0.0) -> void:
	var key := Vector2i((at / TREE_SECTOR).floor())
	if not trees.has(key):
		trees[key] = PackedFloat32Array()
	var c := cos(yaw) * side
	var s := sin(yaw) * side
	trees[key].append_array([  # as로 바꾸면 사본에 더해지므로 그대로 부른다
		c, 0.0, s, at.x - (key.x + 0.5) * TREE_SECTOR,
		0.0, side, 0.0, isl.coarse(at.x, at.y) - 0.15,
		-s, 0.0, c, at.y - (key.y + 0.5) * TREE_SECTOR,
		float(index), plain, 0.0, 0.0])


func _add_trees(trees: Dictionary, mask_rect: Vector4) -> void:
	var mat := ShaderMaterial.new()
	mat.shader = TreeMesh.FAR_SHADER
	mat.set_shader_parameter("trees", TreeMesh.FAR)
	mat.set_shader_parameter("masked", true)
	mat.set_shader_parameter("loaded_mask", _mask_tex)
	mat.set_shader_parameter("mask_rect", mask_rect)
	var mesh := TreeMesh.far_mesh(-1, 1.0)
	for key: Vector2i in trees:
		var buf: PackedFloat32Array = trees[key]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_custom_data = true
		mm.mesh = mesh
		mm.instance_count = buf.size() / 16
		mm.buffer = buf
		var mmi := MultiMeshInstance3D.new()
		mmi.name = "FarTrees_%d_%d" % [key.x, key.y]
		mmi.multimesh = mm
		mmi.material_override = mat
		mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mmi.position = Vector3((key.x + 0.5) * TREE_SECTOR, 0.0, (key.y + 0.5) * TREE_SECTOR)
		mmi.visibility_range_end = TREE_RANGE
		add_child(mmi)


## 멀리서 본 땅 색: 숲은 나무 때문에 더 어둡게(가파른 산의 바위는 셰이더가 정한다).
static func _far_color(c: Color, mix: Color, h: float) -> Color:
	var under := mix.r * 0.45 * (1.0 - mix.a)  # 눈 덮인 숲은 덜 어둡다
	c = c.lerp(Color(Color("26361f"), c.a), under)
	var v := 1.0 + clampf(h / 200.0, -0.05, 0.15)
	return Color(c.r * v, c.g * v, c.b * v, c.a)
