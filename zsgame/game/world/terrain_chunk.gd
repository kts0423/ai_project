## 지형 청크 하나: 메시, 충돌, 자원(충돌은 개별, 모양은 종류별 MultiMesh), 길찾기 영역.
class_name TerrainChunk
extends Node3D

const RESOURCE_SCRIPT := preload("res://game/world/resource_node.gd")
const CONTAINER_SCRIPT := preload("res://game/world/loot_container.gd")

var coord := Vector2i.ZERO
var resources: Array[ResourceNode] = []
var containers: Array[LootContainer] = []
var building: Node3D  ## 첫 건물(예전 코드·시험 호환)
var buildings: Array[Node3D] = []
## 플레이어가 고쳐서 가져간 차들 {id: true}(VehicleSystem이 통째로 바꿔 넣음, 작업 스레드에서도 읽음)
static var taken_vehicles: Dictionary = {}
var vehicles: Array[LootContainer] = []  ## 버려진 차량(파밍 상자이기도 함)
var survivors: Array[Survivor] = []  ## 마을 생존자(물물교환)
var road_mesh: MeshInstance3D  ## 도로(없으면 null)
var water: MeshInstance3D  ## 물 표면(없으면 null)
var prop_count := 0
## 가로등 [{key, state, seed, value, local(전구 위치, 청크 기준), mmi, index}]. StreetLights가 읽고 바꾼다.
var lamps: Array = []
## 풀 칸 [{mmi, center, count, buffer(원래 버퍼), pos(덤불 위치, 청크 기준), hidden(건축물 밑 = 1), hidden_n}]
var grass_tiles: Array = []
var grass_level := -1
## 풀 만들기 재료(TerrainGen grass_src)와 상태: 플레이어가 가까이 오면 ChunkManager가 작업 스레드에서 만든다.
var grass_src: Dictionary = {}
enum { GRASS_NONE, GRASS_REQUESTED, GRASS_BUILT }
var grass_state := GRASS_NONE
var nav_region: NavigationRegion3D
var nav_ready := false
## 건축물 때문에 길찾기 메시를 다시 구운 횟수(시험·확인용)
var nav_rebakes := 0
## 굽은 메시에서 걷어낸 겹친 다각형 수(시험·점검용)
var nav_overlaps_removed := 0
var nav_rebaking := false
var _nav_set_iter := 0  # 마지막 메시를 넣을 때의 지역 반영 번호(이보다 커지면 서버 지역에 새 메시가 들어간 것)

var _nav_cfg: NavigationMesh
var _nav_data: Dictionary = {}  # 다시 굽기용(지면 면·자원·건물·차량·소품)

var _multimeshes: Dictionary = {}  # kind -> Array[{mmi, xform, variant}] (모양 후보·조각별)
var _index_in_kind: Dictionary = {}  # node_id -> 같은 종류·모양 후보 안에서의 순번
var _variant_of: Dictionary = {}  # node_id -> 모양 후보 번호
var _base_xforms: Dictionary = {}  # node_id -> Transform3D
var _stumps: Dictionary = {}  # node_id -> 그루터기 MeshInstance3D(베어 낸 나무만)
## 측정용(개발·벤치): 켜면 setup 단계별 메인 스레드 시간(µs)을 prof에 모은다. 끄면 비용 없음.
static var profile := false
## 참이면 setup에서 지면 충돌·첫 길찾기 굽기를 미뤄 둔다(ChunkManager가 다음 프레임들에 build_ground_collision·start_nav_bake).
## 한 프레임에 청크 완성 작업이 몰려 끊기지 않게 나눈다.
var defer_collision := false
var _collision_faces := PackedVector3Array()
## 미뤄 둔 길찾기 굽기 시작([NavigationMesh, 원본]). 굽기 요청이 원본을 복사하느라 큰 청크에서 수 ms 걸려 따로 나눈다.
var _pending_bake: Array = []
## 단계 -> [합(µs), 최대(µs), 횟수]
static var prof: Dictionary = {}
var _prof_t := 0


static func prof_add(step: String, us: int) -> void:
	var e: Array = prof.get(step, [0, 0, 0])
	e[0] += us
	e[1] = maxi(e[1], us)
	e[2] += 1
	prof[step] = e


func _pt(step: String) -> void:
	if not profile:
		return
	var now := Time.get_ticks_usec()
	if not step.is_empty():
		prof_add(step, now - _prof_t)
	_prof_t = now


## data = ChunkBuilder.build_chunk 결과, states = 저장된 자원 상태 {id: dict}
## structures = 이 청크에 걸친 건축물 덩어리(ChunkManager.structure_solids_for, 청크 기준 좌표)
func setup(data: Dictionary, gen: TerrainGen, states: Dictionary, nav_cfg: NavigationMesh, structures: Array = []) -> void:
	coord = Vector2i(data["cx"], data["cz"])
	name = "Chunk_%d_%d" % [coord.x, coord.y]
	position = gen.chunk_origin(coord.x, coord.y)
	_pt("")
	# 지면 메시
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	var shared: Dictionary = data.get("shared", {})
	arrays[Mesh.ARRAY_VERTEX] = data["verts"] if shared.is_empty() else shared["points"]
	arrays[Mesh.ARRAY_NORMAL] = data["normals"] if shared.is_empty() else shared["normals"]
	arrays[Mesh.ARRAY_COLOR] = data["colors"] if shared.is_empty() else shared["colors"]
	arrays[Mesh.ARRAY_CUSTOM0] = SurfaceMaterials.pack_mix(data["mix"] if shared.is_empty() else shared["mix"])
	if not shared.is_empty():
		arrays[Mesh.ARRAY_INDEX] = _grid_index(shared["n"])
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, SurfaceMaterials.MIX_FORMAT)
	mesh.surface_set_material(0, SurfaceMaterials.terrain_material())
	var mi := MeshInstance3D.new()
	mi.name = "Ground"
	mi.mesh = mesh
	_ground = mi
	_steepest = float(data.get("steepest", INF))
	add_child(mi)
	_pt("ground_mesh")
	# 지면 충돌(메시와 같은 삼각형)
	_collision_faces = data["verts"]
	if not defer_collision:
		build_ground_collision()
	_pt("ground_collision")
	# 자원
	var by_kind: Dictionary = {}
	for o: Dictionary in data["objects"]:
		var r: ResourceNode = RESOURCE_SCRIPT.new()
		r.node_id = o["id"]
		r.kind = o["kind"]
		r.external_visual = true
		r.size_scale = float(o["scale"])
		var xf := Transform3D(Basis(Vector3.UP, o["yaw"]).scaled(Vector3.ONE * float(o["scale"])), o["pos"])
		r.transform = Transform3D(Basis(Vector3.UP, o["yaw"]), o["pos"])
		if states.has(r.node_id):
			r.preset_state(states[r.node_id])
		add_child(r)
		resources.append(r)
		r.remaining_changed.connect(_on_resource_changed)
		r.weak_moved.connect(_tell_changed)
		r.felled.connect(_on_resource_felled)
		if not by_kind.has(r.kind):
			by_kind[r.kind] = {}
		var vi := ModelLibrary.variant_index(r.node_id, ResourceNode.visual_variants(r.kind).size()) + (ROOFED if o.get("roofed", false) else 0)
		if not by_kind[r.kind].has(vi):
			by_kind[r.kind][vi] = []
		_variant_of[r.node_id] = vi
		_index_in_kind[r.node_id] = by_kind[r.kind][vi].size()
		_base_xforms[r.node_id] = xf
		by_kind[r.kind][vi].append(r)
	_pt("resource_nodes")
	for kind: String in by_kind:
		_build_multimesh(kind, by_kind[kind])
	for r in resources:
		_on_resource_changed(r)
	_pt("resource_multimesh")
	var blist: Array = data.get("buildings", [])
	if blist.is_empty() and not data.get("building", {}).is_empty():
		blist = [data["building"]]
	_late_states = states
	for bdata: Dictionary in blist:
		if defer_collision and (bdata["boxes"] as Array).size() > LATE_BOXES:
			_late.append(bdata)
		else:
			_build_building(bdata, states)
	_pt("buildings")
	var road: Dictionary = data.get("road", {})
	if not road.is_empty() and (road["verts"] as PackedVector3Array).size() > 0:
		_build_road(road)
	_pt("road")
	_build_water(data.get("water", {}))
	_build_props(data.get("props", []))
	_pt("props")
	grass_src = data.get("grass_src", {})
	_build_vehicles(data.get("vehicles", []), states)
	_build_survivors(data.get("survivors", []))
	for xf: Transform3D in data.get("pumps", []):
		var pump := WaterPump.new()
		pump.transform = xf
		add_child(pump)
	_pt("vehicles_survivors")
	# 길찾기 메시는 비동기로 굽고, 다 구운 뒤에 지역 노드를 만든다(_on_nav_baked).
	_nav_cfg = nav_cfg
	for k in ["cx", "cz", "nav_faces", "nav_edge", "road", "objects", "building", "buildings", "vehicles", "props", "survivors", "pumps"]:
		if data.has(k):
			_nav_data[k] = data[k]
	var nm: NavigationMesh = nav_cfg.duplicate()
	var size := float(get_meta("chunk_size", 64.0))
	var src: NavigationMeshSourceGeometryData3D
	if data.get("nav_src") is NavigationMeshSourceGeometryData3D:
		# 작업 스레드가 미리 만든 지형·자원·건물 부분에 지금의 건축물만 더한다
		src = data["nav_src"]
		set_bake_bounds(nm, size)
		add_structures_to_source(src, structures)
	else:
		src = nav_source(data, nm, size, structures)
	_pt("nav_source")
	_pending_bake = [nm, src]
	if not defer_collision:
		start_nav_bake()
	_pt("nav_bake_call")


## 해 높이의 기울기(tan)보다 완만한 땅은 그림자를 만들 수 없다: 그런 청크는 그림자 그리기에서 뺀다(지하 구멍이 난 청크는 늘 그림).
func set_ground_shadow(sun_slope: float) -> void:
	var cast := GeometryInstance3D.SHADOW_CASTING_SETTING_ON if _steepest > sun_slope else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if _ground != null and _ground.cast_shadow != cast:
		_ground.cast_shadow = cast


## 자세한 나무는 SHADOW_LOD보다 가까울 때만 그림자를 만든다(그 밖은 그림 카드가 만듦, tree_wind.gdshaderinc).
## 청크 전체가 그보다 멀면 셰이더가 접어 버릴 점을 그림자 지도마다 계산하지 않도록 통째로 뺀다. eye = 카메라 자리.
const TREE_SHADOW_REACH := 26.0 + 6.0  # 다음 확인 때까지 움직이는 거리와 청크 밖으로 나온 줄기의 여유
var _detailed_trees: Array[MultiMeshInstance3D] = []


func set_tree_shadow(eye: Vector3) -> void:
	if _detailed_trees.is_empty():
		return
	var size: float = get_meta("chunk_size", 64.0)
	var dx := maxf(maxf(position.x - eye.x, eye.x - position.x - size), 0.0)
	var dz := maxf(maxf(position.z - eye.z, eye.z - position.z - size), 0.0)
	var near := dx * dx + dz * dz < TREE_SHADOW_REACH * TREE_SHADOW_REACH
	var cast := GeometryInstance3D.SHADOW_CASTING_SETTING_ON if near else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	for mmi in _detailed_trees:
		if mmi.cast_shadow != cast:
			mmi.cast_shadow = cast


## n x n칸 땅의 삼각형 순서(ChunkBuilder.build_chunk와 같은 감김). 모든 청크가 같다.
static func _grid_index(n: int) -> PackedInt32Array:
	if not _grid_indices.has(n):
		var out := PackedInt32Array()
		for j in n:
			for i in n:
				var a := j * (n + 1) + i
				var c := a + n + 2
				out.append_array([a, a + 1, c, a, c, a + n + 1])
		_grid_indices[n] = out
	return _grid_indices[n]


static var _grid_indices := {}
var _ground: MeshInstance3D
var _steepest := INF


## 이보다 조각이 많은 건물(대도시 등)은 다음 프레임들에 하나씩 세운다.
const LATE_BOXES := 90
var _late: Array = []
var _late_states: Dictionary = {}


func has_pending_buildings() -> bool:
	return not _late.is_empty()


## 미뤄 둔 건물 하나를 세운다.
func build_late() -> void:
	if not _late.is_empty():
		_build_building(_late.pop_front(), _late_states)


## 미뤄 둔 첫 길찾기 굽기를 시작한다(비동기, 다 구우면 _on_nav_baked).
func start_nav_bake() -> void:
	if _pending_bake.is_empty():
		return
	var nm: NavigationMesh = _pending_bake[0]
	var src: NavigationMeshSourceGeometryData3D = _pending_bake[1]
	_pending_bake = []
	NavigationServer3D.bake_from_source_geometry_data_async(nm, src, _on_nav_baked.bind(nm))


func has_pending_bake() -> bool:
	return not _pending_bake.is_empty()


## 미뤄 둔 지면 충돌을 만든다(이미 있으면 아무것도 안 함).
func build_ground_collision() -> void:
	if _collision_faces.is_empty():
		return
	var body := StaticBody3D.new()
	body.name = "GroundBody"
	body.collision_layer = 1
	body.collision_mask = 0
	var shape := ConcavePolygonShape3D.new()
	shape.set_faces(_collision_faces)
	var cs := CollisionShape3D.new()
	cs.shape = shape
	body.add_child(cs)
	add_child(body)
	_collision_faces = PackedVector3Array()


func has_pending_collision() -> bool:
	return not _collision_faces.is_empty()


## 동굴 속 광맥은 모양 번호에 이만큼 더해 따로 묶는다(눈이 쌓이지 않게)
const ROOFED := 1000


func _build_multimesh(kind: String, groups: Dictionary) -> void:
	var variants := ResourceNode.visual_variants(kind)
	var arr: Array = []
	for vi: int in groups:
		var far := ModelLibrary.resource_far(kind, vi % ROOFED)
		for part: Dictionary in variants[vi % ROOFED]:
			var mmi := _add_multimesh("MM_%s_%d" % [kind, vi], part["mesh"], part.get("material"), groups[vi].size())
			if vi >= ROOFED:
				mmi.set_instance_shader_parameter("roofed", 1.0)
			# 나무는 그루마다 셰이더가 LOD_DISTANCE에서 그림 카드로 바꾼다. 청크 전체가 그보다 멀면 자세한 모양을 통째로 뺀다.
			mmi.visibility_range_end = 220.0 if far == null else TreeMesh.LOD_DISTANCE + FAR_MARGIN
			arr.append({"mmi": mmi, "xform": part["xform"], "variant": vi})
			if far != null:
				_detailed_trees.append(mmi)
		if far != null:
			# 가까운 청크에서도 그림자는 그림 카드가 만든다(tree_wind.gdshaderinc SHADOW_LOD)
			var mmi := _add_multimesh("MM_%s_%d_far" % [kind, vi], far, null, groups[vi].size())
			arr.append({"mmi": mmi, "xform": Transform3D.IDENTITY, "variant": vi})
	_multimeshes[kind] = arr


## 청크 가운데에서 모서리까지의 거리(높낮이 여유 포함): 보이는 거리는 노드 가운데 기준이라서 더하고 뺀다.
const FAR_MARGIN := 56.0


func _add_multimesh(node_name: String, mesh: Mesh, material: Material, count: int) -> MultiMeshInstance3D:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = count
	var mmi := MultiMeshInstance3D.new()
	mmi.name = node_name
	mmi.multimesh = mm
	mmi.material_override = material
	add_child(mmi)
	return mmi


func _on_resource_changed(r: ResourceNode) -> void:
	if not _multimeshes.has(r.kind) or not _index_in_kind.has(r.node_id):
		return
	var idx: int = _index_in_kind[r.node_id]
	var vi: int = _variant_of[r.node_id]
	for e: Dictionary in _multimeshes[r.kind]:
		if e["variant"] == vi:
			e["mmi"].multimesh.set_instance_transform(idx, part_transform(r, e))
	_update_stump(r)
	_tell_changed(r)


## 함께 하는 사람들에게 이 자원이나 상자가 바뀌었음을 알린다(청크를 올리며 저장된 상태를 넣는 동안은 빼고).
func _tell_changed(n: Node) -> void:
	if is_node_ready():
		Net.world.note(NetWorld.THINGS, ChunkManager.thing_key(coord, n.get("node_id")))


## 이 청크의 자원이나 파밍 상자. 없으면 null.
func thing(id: String) -> Node:
	for r in resources:
		if r.node_id == id:
			return r
	for c in containers:
		if c.node_id == id:
			return c
	return null


## 자원 하나의 모양 조각(MultiMesh 항목 e)이 그려질 변환. 다 쓴 자원은 크기 0(숨김), 바위·광맥은 캘수록 작아진다.
func part_transform(r: ResourceNode, e: Dictionary) -> Transform3D:
	var base: Transform3D = _base_xforms[r.node_id]
	if r.remaining > 0:
		return base.scaled_local(Vector3.ONE * r.stage_scale()) * e["xform"]
	return Transform3D(Basis().scaled(Vector3.ZERO), base.origin)


## 베어 낸 나무 자리의 그루터기: 비어 있는 동안만 보인다.
func _update_stump(r: ResourceNode) -> void:
	var stump: MeshInstance3D = _stumps.get(r.node_id)
	if r.remaining > 0 or not bool(HarvestDB.def(r.kind).get("fells", false)):
		if stump != null:
			_stumps.erase(r.node_id)
			stump.queue_free()
		return
	if stump != null:
		return
	stump = MeshInstance3D.new()
	stump.name = "Stump_%s" % r.node_id
	stump.mesh = ResourceNode.cut_meshes(r.kind, _variant_of[r.node_id])["bottom"]
	stump.transform = _base_xforms[r.node_id]
	stump.visibility_range_end = 120.0
	add_child(stump)
	_stumps[r.node_id] = stump


func _on_resource_felled(r: ResourceNode, dir: Vector3) -> void:
	var base: Transform3D = _base_xforms[r.node_id]
	var at := to_global(base * Vector3(0, ResourceNode.STUMP_HEIGHT, 0))
	Net.world.tree_felled(ChunkManager.thing_key(coord, r.node_id), at, dir)
	FallingTree.spawn(self, ResourceNode.cut_meshes(r.kind, _variant_of[r.node_id])["top"], at, base.basis, dir)


func _build_building(b: Dictionary, states: Dictionary) -> void:
	var bnode := Node3D.new()
	bnode.name = "Building_%s" % b["type"] if buildings.is_empty() else "Building_%s_%d" % [b["type"], buildings.size()]
	add_child(bnode)
	buildings.append(bnode)
	if building == null:
		building = bnode
	var boxes := raise_building(bnode, b, states)
	for lc in boxes:
		lc.contents_changed.connect(_tell_changed)
	containers.append_array(boxes)


## 건물 하나를 bnode에 채운다: 충돌 상자, 재질별로 합친 메시 하나, 파밍 상자, 장치. 놓은 파밍 상자들을 돌려준다(화물선도 같이 씀).
static func raise_building(bnode: Node3D, b: Dictionary, states: Dictionary) -> Array[LootContainer]:
	var boxes: Array[LootContainer] = []
	bnode.transform = b["xform"]
	bnode.set_meta("building_type", b["type"])
	var body := StaticBody3D.new()
	body.name = "Body"
	body.collision_layer = 1
	body.collision_mask = 0
	body.add_to_group("no_build")
	for bx: Dictionary in b["boxes"]:
		if not bx["collide"]:
			continue
		var shape := BoxShape3D.new()
		shape.size = bx["size"]
		var so := body.create_shape_owner(body)  # 상자마다 노드를 만들지 않는다(큰 건물은 상자 수백 개)
		body.shape_owner_set_transform(so, bx["xform"])
		body.shape_owner_add_shape(so, shape)
	if b.has("faces"):  # 상자로 만들 수 없는 굽은 면(지하철 터널)
		var bent := ConcavePolygonShape3D.new()
		bent.set_faces(b["faces"])
		var fs := CollisionShape3D.new()
		fs.shape = bent
		body.add_child(fs)
	bnode.add_child(body)
	var mi := MeshInstance3D.new()
	mi.name = "Mesh"
	mi.mesh = building_mesh(b)
	SurfaceMat.scatter(mi, mi.mesh.get_aabb().position)
	mi.visibility_range_end = 0.0 if b.get("far", false) else 260.0
	bnode.add_child(mi)
	if b.has("mesh_far"):  # 대도시 건물: 가까우면 실내까지, 멀면 창을 재질로 그린 상자(CityShapes)
		mi.visibility_range_end = float(b["near_range"])
		mi.visibility_range_end_margin = 2.0
		var fm := MeshInstance3D.new()
		fm.name = "FarMesh"
		fm.mesh = building_mesh(b, "mesh_far")
		fm.custom_aabb = mi.mesh.get_aabb()  # 두 모양이 같은 거리에서 바뀌게
		fm.visibility_range_begin = float(b["near_range"])
		fm.visibility_range_begin_margin = 2.0
		bnode.add_child(fm)
	for c: Dictionary in b["containers"]:
		if not LootDB.has_container(c["kind"]):
			continue
		var lc: LootContainer = CONTAINER_SCRIPT.new()
		lc.node_id = c["id"]
		lc.kind = c["kind"]
		lc.loot_seed = c["seed"]
		lc.name = "Loot_%s" % c["id"]
		lc.transform = Transform3D(Basis(Vector3.UP, c["yaw"]), c["pos"])
		if states.has(lc.node_id):
			lc.preset_state(states[lc.node_id])
		bnode.add_child(lc)
		boxes.append(lc)
	for n: Dictionary in b.get("nodes", []):  # 큰 시설: 고정 사다리·발전기·셔터·경고등·지하 조명
		bnode.add_child(FacilityNodes.make(n))
	return boxes


## 건물 데이터의 재질별 면을 메시 하나로(먼 풍경의 이정표도 같이 씀).
static func building_mesh(b: Dictionary, part := "mesh") -> ArrayMesh:
	var mesh := ArrayMesh.new()
	for mat_name: String in b[part]:
		var e: Dictionary = b[part][mat_name]
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = e["verts"]
		arrays[Mesh.ARRAY_NORMAL] = e["normals"]
		if e.has("colors"):
			arrays[Mesh.ARRAY_COLOR] = e["colors"]  # 장식 색(SurfaceMaterials "detail"이 텍스처에 곱함)
		if e.has("uvs"):
			arrays[Mesh.ARRAY_TEX_UV] = e["uvs"]
			arrays[Mesh.ARRAY_TEX_UV2] = e["uvs2"]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		var tex_mat: Material = SurfaceMaterials.cave_material() if mat_name == CaveMesh.MATERIAL else SurfaceMaterials.facade(mat_name == CityShapes.FACADE_CUT) if e.has("uvs") else SurfaceMaterials.get_material(str(e.get("texture", "")), 0.0, e.get("tint", Color.WHITE))
		mesh.surface_set_material(mesh.get_surface_count() - 1, tex_mat if tex_mat != null else _flat_material(e["color"]))
	return mesh


## 도로: 아스팔트 띠(정점 색 × 아스팔트 사진)와 중앙선, 윗면 충돌(땅과 같은 층).
func _build_road(r: Dictionary) -> void:
	var mesh := ArrayMesh.new()
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = r["verts"]
	arrays[Mesh.ARRAY_NORMAL] = r["normals"]
	arrays[Mesh.ARRAY_COLOR] = r["colors"]
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.surface_set_material(0, SurfaceMaterials.road_material())
	var marks: PackedVector3Array = r["marks"]
	if marks.size() > 0:
		var ma := []
		ma.resize(Mesh.ARRAY_MAX)
		ma[Mesh.ARRAY_VERTEX] = marks
		ma[Mesh.ARRAY_NORMAL] = r["marks_normals"]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, ma)
		mesh.surface_set_material(1, SurfaceMaterials.road_mark_material())
	road_mesh = MeshInstance3D.new()
	road_mesh.name = "Road"
	road_mesh.mesh = mesh
	road_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 납작해서 그림자가 필요 없음
	add_child(road_mesh)
	var body := StaticBody3D.new()
	body.name = "RoadBody"
	body.collision_layer = 1
	body.collision_mask = 0
	var shape := ConcavePolygonShape3D.new()
	shape.set_faces(r["collision"])
	var cs := CollisionShape3D.new()
	cs.shape = shape
	body.add_child(cs)
	for r_seg: Dictionary in r.get("rails", []):  # 다리 난간: 떨어지지 않게 막는 얇은 벽
		var a: Vector3 = r_seg["a"]
		var b: Vector3 = r_seg["b"]
		var bs := BoxShape3D.new()
		bs.size = Vector3(0.16, RoadMesh.RAIL_HEIGHT + 0.6, a.distance_to(b) + 0.05)
		var rc := CollisionShape3D.new()
		rc.shape = bs
		rc.transform = Transform3D(Basis.looking_at(b - a), (a + b) * 0.5 + Vector3(0, RoadMesh.RAIL_HEIGHT * 0.5 - 0.3, 0))
		body.add_child(rc)
	add_child(body)


## 물 표면(바다·강). 충돌은 없고, 헤엄은 TerrainGen.water_level로 정한다.
func _build_water(w: Dictionary) -> void:
	if w.is_empty():
		return
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = w["verts"]
	arrays[Mesh.ARRAY_COLOR] = w["colors"]
	arrays[Mesh.ARRAY_TEX_UV] = w["uvs"]
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.surface_set_material(0, SurfaceMaterials.water_material())
	water = MeshInstance3D.new()
	water.name = "Water"
	water.mesh = mesh
	water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(water)


## 소품: 모델별 MultiMesh(그리기 호출 절약), 충돌 상자는 몸체 하나에 모은다(건축 금지).
func _build_props(props: Array) -> void:
	if props.is_empty():
		return
	var by_model: Dictionary = {}
	var lit: Dictionary = {}  # 늘 멀쩡한 가로등(안전 거점)의 자리
	for p: Dictionary in props:
		if not by_model.has(p["model"]):
			by_model[p["model"]] = []
		by_model[p["model"]].append(p["xform"])
		if p.get("lit", false):
			lit[(p["xform"] as Transform3D).origin] = true
	var body: StaticBody3D = null
	for model: String in by_model:
		var xforms: Array = by_model[model]
		var parts := ModelLibrary.prop_parts(model)
		var col := ModelLibrary.prop_collider(model)
		var lamp := ModelLibrary.prop_lamp(model)
		for pi in parts.size():
			var part: Dictionary = parts[pi]
			var is_lamp: bool = not lamp.is_empty() and lamp["part"] == pi
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.use_custom_data = is_lamp  # 가로등마다 밝기·고장(instance_count보다 먼저 정해야 함)
			mm.mesh = part["mesh"]
			mm.instance_count = xforms.size()
			for i in xforms.size():
				mm.set_instance_transform(i, (xforms[i] as Transform3D) * (part["xform"] as Transform3D))
			var mmi := MultiMeshInstance3D.new()
			mmi.name = "Prop_%s" % model
			mmi.multimesh = mm
			if is_lamp:
				# 면별 재질(갓 = 발광)은 메시에 둔다. 덮어쓰기 재질을 쓰면 갓도 팔레트 재질이 된다.
				StreetLights.prepare_mesh(part["mesh"], part.get("material"), lamp["surface"])
				for i in xforms.size():
					var local: Vector3 = (xforms[i] as Transform3D) * (lamp["bulb"] as Vector3)
					var info := StreetLights.lamp_info(position + local)
					if lit.has((xforms[i] as Transform3D).origin):
						info["state"] = StreetLights.ON
						info["value"] = 1.0
					info["local"] = local
					info["mmi"] = mmi
					info["index"] = i
					mm.set_instance_custom_data(i, StreetLights.custom_data(info))
					lamps.append(info)
			else:
				mmi.material_override = part.get("material")
			mmi.visibility_range_end = 180.0 if not col.is_empty() else 70.0
			if col.is_empty():
				mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 작은 소품은 그림자 생략
			add_child(mmi)
		if not col.is_empty():
			if body == null:
				body = StaticBody3D.new()
				body.name = "PropsBody"
				body.collision_layer = 1
				body.collision_mask = 0
				body.add_to_group("no_build")
				add_child(body)
			for xf: Transform3D in xforms:
				var shape := BoxShape3D.new()
				shape.size = col["size"]
				var cs := CollisionShape3D.new()
				cs.shape = shape
				cs.transform = xf * Transform3D(Basis(), col["pos"])
				body.add_child(cs)
		prop_count += xforms.size()
	if not lamps.is_empty():
		add_to_group(StreetLights.GROUP)


## 풀: 칸마다 MultiMesh 하나(버퍼는 작업 스레드에서 다 만들어 옴 → 여기선 한 번에 넣기만).
func build_grass(tiles: Array, structures: Array) -> void:
	clear_grass()
	grass_state = GRASS_BUILT
	if tiles.is_empty():
		return
	var mat := Grass.material()
	var mesh := Grass.clump_mesh()
	for t: Dictionary in tiles:
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.mesh = mesh
		mm.instance_count = t["count"]
		mm.buffer = t["buffer"]
		var mmi := MultiMeshInstance3D.new()
		mmi.name = "Grass_%d" % grass_tiles.size()
		mmi.multimesh = mm
		mmi.position = t["center"]
		mmi.material_override = mat
		mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(mmi)
		var hidden := PackedByteArray()
		hidden.resize(t["count"])
		grass_tiles.append({"mmi": mmi, "center": t["center"], "count": t["count"], "buffer": t["buffer"], "pos": t["pos"], "hidden": hidden, "hidden_n": 0})
	apply_grass_level(int(Settings.get_value("grass")))
	if not structures.is_empty():
		update_grass_cover(structures)


## 풀 노드를 내린다(플레이어가 멀어짐). 다시 가까워지면 새로 만든다.
func clear_grass() -> void:
	for t: Dictionary in grass_tiles:
		(t["mmi"] as Node).queue_free()
	grass_tiles.clear()
	grass_state = GRASS_NONE


## 풀 덤불 수(지금 만들어 둔 것).
func grass_count() -> int:
	var k := 0
	for t: Dictionary in grass_tiles:
		k += int(t["count"])
	return k


## 설정 grass(0 끔 / 1 적게 / 2 보통 / 3 많이)에 맞춰 칸마다 앞에서부터 일부만 그린다(배치 순서가 섞여 있어 고르게 줄어듦).
func apply_grass_level(level: int) -> void:
	grass_level = level
	var f := Grass.level_fraction(level)
	for t: Dictionary in grass_tiles:
		var mmi: MultiMeshInstance3D = t["mmi"]
		mmi.visible = f > 0.0
		mmi.visibility_range_end = Grass.tile_range(level)
		mmi.multimesh.visible_instance_count = -1 if f >= 1.0 else int(round(int(t["count"]) * f))


## 건축물(토대·바닥·벽 등) 밑의 풀을 숨긴다. boxes = ChunkManager.structure_solids_for(청크 기준). 바뀐 칸만 버퍼를 다시 넣는다.
## area(청크 기준 XZ)를 주면 그 범위에 닿는 칸만 다시 본다. 이때 boxes는 그 칸들에 닿는 것이 모두 있어야 한다.
func update_grass_cover(boxes: Array, area := Rect2()) -> void:
	if grass_tiles.is_empty():
		return
	var feet: Array = []
	for b: Dictionary in boxes:
		feet.append(_footprint(b))
	var touched := area.grow(GRASS_COVER_MARGIN * 2.0)
	for t: Dictionary in grass_tiles:
		var c: Vector3 = t["center"]
		var rect := Rect2(c.x - Grass.TILE * 0.5, c.z - Grass.TILE * 0.5, Grass.TILE, Grass.TILE).grow(0.5)
		if area.size != Vector2.ZERO and not touched.intersects(rect):
			continue
		var near: Array = []
		for f: Dictionary in feet:
			if (f["rect"] as Rect2).intersects(rect):
				near.append(f)
		var count: int = t["count"]
		var hidden := PackedByteArray()
		hidden.resize(count)
		var n_hidden := 0
		if not near.is_empty():
			var pos: PackedVector3Array = t["pos"]
			for i in count:
				var p := pos[i]
				for f: Dictionary in near:
					if p.y + GRASS_COVER_HEIGHT >= float(f["bottom"]) and _in_footprint(f, p):
						hidden[i] = 1
						n_hidden += 1
						break
		if hidden == t["hidden"]:
			continue
		t["hidden"] = hidden
		t["hidden_n"] = n_hidden
		var buf: PackedFloat32Array = t["buffer"]
		if n_hidden > 0:
			buf = buf.duplicate()
			for i in count:
				if hidden[i] == 1:
					var o := i * Grass.STRIDE
					for k: int in [0, 1, 2, 4, 5, 6, 8, 9, 10]:
						buf[o + k] = 0.0  # 크기 0 = 안 보임(자리는 그대로)
		(t["mmi"] as MultiMeshInstance3D).multimesh.buffer = buf


## 풀을 덮는 건축물: 바닥이 풀 뿌리보다 이 높이(m) 안이면 그 밑 풀을 숨긴다(2층 바닥 밑은 그대로).
const GRASS_COVER_HEIGHT := 1.0
## 건축물 가장자리 밖으로 더 숨기는 폭(m, 풀잎이 벽 밖으로 삐져나오지 않게)
const GRASS_COVER_MARGIN := 0.45


func _footprint(b: Dictionary) -> Dictionary:
	var bottom := INF
	for v: Vector3 in b["verts"]:
		bottom = minf(bottom, v.y)
	var poly := ground_outline(b["verts"], GRASS_COVER_MARGIN)
	var rect := Rect2(poly[0], Vector2.ZERO)
	for p in poly:
		rect = rect.expand(p)
	return {"poly": poly, "bottom": bottom, "rect": rect}


func _in_footprint(f: Dictionary, p: Vector3) -> bool:
	var at := Vector2(p.x, p.z)
	return (f["rect"] as Rect2).has_point(at) and Geometry2D.is_point_in_polygon(at, f["poly"])


## 덩어리를 위에서 본 볼록 윤곽(XZ)을 margin만큼 넓힌 것.
static func ground_outline(verts: PackedVector3Array, margin: float) -> PackedVector2Array:
	var flat := PackedVector2Array()
	for v in verts:
		flat.append(Vector2(v.x, v.z))
	var hull := Geometry2D.convex_hull(flat)  # 첫 점이 끝에 한 번 더 들어 있다
	hull.resize(hull.size() - 1)
	var grown := Geometry2D.offset_polygon(hull, margin, Geometry2D.JOIN_MITER)
	return grown[0] if not grown.is_empty() else hull


## 버려진 차량 = 파밍 상자(트렁크·차 안). 모델은 loot.json 크기 그대로.
func _build_vehicles(list: Array, states: Dictionary) -> void:
	for v: Dictionary in list:
		if not LootDB.has_container(v["kind"]):
			continue
		var lc: LootContainer = CONTAINER_SCRIPT.new()
		lc.node_id = v["id"]
		lc.kind = v["kind"]
		lc.loot_seed = v["seed"]
		lc.name = "Vehicle_%s" % v["id"]
		lc.gone = taken_vehicles.has(v["id"])
		lc.transform = v["xform"]
		lc.add_to_group("vehicles")
		lc.add_to_group("no_build")
		if states.has(lc.node_id):
			lc.preset_state(states[lc.node_id])
		lc.contents_changed.connect(_tell_changed)
		add_child(lc)
		containers.append(lc)
		vehicles.append(lc)


## 마을 생존자: 앞마당에 세운다(상태는 SurvivorRegistry에 있어 청크가 다시 올라와도 이어진다).
func _build_survivors(list: Array) -> void:
	for d: Dictionary in list:
		var sv := Survivor.new()
		sv.setup(str(d["key"]), int(d["seed"]), d["face"])
		if d.has("role"):
			sv.setup_outpost(d["role"], d["character"])
		sv.position = d["pos"]
		add_child(sv)
		survivors.append(sv)


static var _mat_cache: Dictionary = {}


static func _flat_material(c: Color) -> StandardMaterial3D:
	var key := c.to_html()
	if not _mat_cache.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.95
		_mat_cache[key] = m
	return _mat_cache[key]


func _on_nav_baked(nm: NavigationMesh) -> void:
	# 내려서 트리에서 빠진 청크(지우기 대기 중)는 마무리하지 않는다
	if not is_instance_valid(self) or is_queued_for_deletion() or not is_inside_tree():
		return
	var t0 := Time.get_ticks_usec() if profile else 0
	nav_overlaps_removed += _fix_nav(nm)
	if profile:
		prof_add("TOTAL_nav_fix", Time.get_ticks_usec() - t0)
	# 메시를 넣은 뒤 트리에 추가한다. Godot 4.7.2에서 지역의 첫 비동기 동기화가 도는 중에
	# 메시를 바꾸면 그 변경이 반영되지 않는 경우를 테스트에서 확인했다(빈 지역으로 남음).
	nav_region = NavigationRegion3D.new()
	nav_region.name = "Nav"
	nav_region.navigation_mesh = nm
	add_child(nav_region)
	nav_ready = true
	if profile:
		prof_add("TOTAL_nav_done", Time.get_ticks_usec() - t0)


## 구운 메시의 겹친 다각형을 걷어낸다(길찾기 서버의 "edge error" 방지, NavMeshFix 참고).
func _fix_nav(nm: NavigationMesh) -> int:
	var map := get_world_3d().navigation_map if is_inside_tree() else RID()
	var origin := global_position if is_inside_tree() else position
	return NavMeshFix.remove_overlaps(nm, origin, NavMeshFix.merge_cell(map))


## 건축물이 바뀌어 길찾기 메시를 다시 굽는다(비동기). 첫 메시가 서버에 들어간 뒤에만 부른다
## (첫 비동기 동기화 중에 메시를 바꾸면 반영되지 않을 수 있음 → ChunkManager가 기다렸다 부름).
func rebake_nav(structures: Array) -> void:
	nav_rebaking = true
	var nm: NavigationMesh = _nav_cfg.duplicate()
	var src := nav_source(_nav_data, nm, float(get_meta("chunk_size", 64.0)), structures)
	NavigationServer3D.bake_from_source_geometry_data_async(nm, src, _on_nav_rebaked.bind(nm))


func _on_nav_rebaked(nm: NavigationMesh) -> void:
	# 내려서 트리에서 빠진 청크(지우기 대기 중)는 마무리하지 않는다
	if not is_instance_valid(self) or is_queued_for_deletion() or not is_inside_tree():
		return
	nav_rebaking = false
	nav_overlaps_removed += _fix_nav(nm)
	_nav_set_iter = NavigationServer3D.region_get_iteration_id(nav_region.get_rid())
	nav_region.navigation_mesh = nm
	nav_rebakes += 1


## 구운 메시가 길찾기 서버에 실제로 반영됐는지(서버 동기화는 비동기라 몇 프레임 늦을 수 있음).
func is_nav_synced() -> bool:
	return nav_ready and NavigationServer3D.region_get_iteration_id(nav_region.get_rid()) > 0


## 마지막으로 넣은 메시(다시 구운 것 포함)까지 길찾기 서버 지역에 반영됐는지.
## ChunkManager는 이게 참일 때만 다음 굽기를 시작한다 → 지역의 비동기 갱신이 겹치지 않아 번호 비교가 맞다.
func is_nav_current() -> bool:
	return is_nav_synced() and NavigationServer3D.region_get_iteration_id(nav_region.get_rid()) > _nav_set_iter


## 지역뿐 아니라 맵(좀비가 실제로 쓰는 길찾기)에도 이 청크가 들어갔는지.
## 청크 가운데에서 가장 가까운 지역 위 점을 맵에 물어 같은 점이 나오면 반영된 것.
func is_nav_on_map() -> bool:
	if not is_nav_synced() or not is_inside_tree():
		return false
	var probe := global_position + Vector3(32, 0, 32)
	var rp := NavigationServer3D.region_get_closest_point(nav_region.get_rid(), probe)
	var mp := NavigationServer3D.map_get_closest_point(get_world_3d().navigation_map, rp)
	return mp.distance_to(rp) < 0.05


## 건축 장애물을 실제 상자보다 넓히는 폭(m). 좀비 몸 반지름(0.35)보다 조금 크게(길이 모서리를 스치면 걸려서 부수기 시작함).
## 장애물은 agent_radius만큼 더 넓히지 않고(carve) 이 폭만 쓴다: agent_radius 0.5는 격자(0.25m) 2칸으로 깎여
## 문틀 틈(1.2m)이 막히기 때문. 0.4면 틈이 0.4m 남아 어느 각도로 지은 문틀이든 길이 이어진다
## (각도 30개 × 위치 24곳에서 막힘 0. 0.45는 비스듬한 문틀의 셋 중 하나가 막혔음).
const STRUCTURE_NAV_MARGIN := 0.4


## 굽기 입력(지면 + 경계 여유 + 자원·건물·차량·소품·건축물). nm의 굽기 범위를 청크로 제한한다.
## structures = [{verts(청크 기준), n, walkable}] — walkable(토대·바닥·계단)은 면으로, 나머지는 장애물로.
static func nav_source(data: Dictionary, nm: NavigationMesh, size: float, structures: Array = []) -> NavigationMeshSourceGeometryData3D:
	set_bake_bounds(nm, size)
	var src := nav_source_base(data)
	add_structures_to_source(src, structures)
	return src


## 굽기 범위를 border_size만큼 넓혀야 결과가 정확히 청크 경계(0~size)에서 잘린다.
## (border_size는 굽기 범위 안쪽으로 잘라내는 폭이라, 넓히지 않으면 이웃 청크와 틈이 생김)
static func set_bake_bounds(nm: NavigationMesh, size: float) -> void:
	var b := nm.border_size
	nm.filter_baking_aabb = AABB(Vector3(-b, -200, -b), Vector3(size + 2.0 * b, 400, size + 2.0 * b))


## 청크 데이터만으로 정해지는 길찾기 원본(지면·자원·건물·상자·차량·소품·생존자). 노드를 건드리지 않아 작업 스레드에서도 만든다.
static func nav_source_base(data: Dictionary) -> NavigationMeshSourceGeometryData3D:
	var src := NavigationMeshSourceGeometryData3D.new()
	if not (data["nav_faces"] as PackedVector3Array).is_empty():  # 깊은 바다 청크는 걸을 땅이 없다
		src.add_faces(data["nav_faces"], Transform3D.IDENTITY)
	if not (data.get("nav_edge", PackedVector3Array()) as PackedVector3Array).is_empty():  # 이웃 청크 건물이 넘어온 벽
		src.add_faces(data["nav_edge"], Transform3D.IDENTITY)
	var deck: PackedVector3Array = (data.get("road", {}) as Dictionary).get("nav_deck", PackedVector3Array())
	if not deck.is_empty():  # 다리가 있는 청크만: 상판 위로도 걸어서 건넌다
		src.add_faces(deck, Transform3D.IDENTITY)
	for o: Dictionary in data["objects"]:
		var p: Vector3 = o["pos"]
		var r := 1.0 if o["kind"] in HarvestDB.ROCKS else 0.6
		var outline := PackedVector3Array([p + Vector3(-r, 0, -r), p + Vector3(r, 0, -r), p + Vector3(r, 0, r), p + Vector3(-r, 0, r)])
		src.add_projected_obstruction(outline, p.y - 0.5, 3.0, false)
	var blist: Array = data.get("buildings", [])
	if blist.is_empty() and not data.get("building", {}).is_empty():
		blist = [data["building"]]
	for bld: Dictionary in blist:
		var bxf: Transform3D = bld["xform"]
		if not (bld["nav_faces"] as PackedVector3Array).is_empty():
			src.add_faces(bld["nav_faces"], bxf)
		for c: Dictionary in bld["containers"]:
			var def := LootDB.container_def(c["kind"])
			if def.is_empty():
				continue
			var sz: Vector3 = def["size"]
			var cxf := bxf * Transform3D(Basis(Vector3.UP, c["yaw"]), c["pos"] + Vector3(0, sz.y * 0.5, 0))
			src.add_faces(BuildingGen.box_tris(sz, Transform3D.IDENTITY), cxf)
	# 차량·충돌 있는 소품은 좀비가 돌아가도록 장애물로(바닥 사각형을 위로 세운 기둥)
	var taken := taken_vehicles
	for v: Dictionary in data.get("vehicles", []):
		var def := LootDB.container_def(v["kind"])
		if not def.is_empty() and not taken.has(v["id"]):
			_add_box_obstruction(src, v["xform"], def["size"], Vector3(0, (def["size"] as Vector3).y * 0.5, 0))
	for p: Dictionary in data.get("props", []):
		var col := ModelLibrary.prop_collider(p["model"])
		if not col.is_empty():
			_add_box_obstruction(src, p["xform"], col["size"], col["pos"])
	# 생존자 자리도 좀비가 돌아가게
	for sv: Dictionary in data.get("survivors", []):
		_add_box_obstruction(src, Transform3D(Basis(), sv["pos"]), Vector3(0.7, 1.8, 0.7), Vector3(0, 0.9, 0))
	for xf: Transform3D in data.get("pumps", []):
		_add_box_obstruction(src, xf, WaterPump.SIZE, Vector3(0, WaterPump.SIZE.y * 0.5, 0))
	return src


## 플레이어가 지은 건축물(걸을 수 있는 면 또는 장애물)을 길찾기 원본에 더한다.
static func add_structures_to_source(src: NavigationMeshSourceGeometryData3D, structures: Array) -> void:
	for s: Dictionary in structures:
		if s["walkable"]:
			src.add_faces(PieceShapes.tris(s), Transform3D.IDENTITY)
		else:
			_add_structure_obstruction(src, s["verts"])


## 건축물 덩어리 둘레(STRUCTURE_NAV_MARGIN만큼 넓힘)를 막는다. 밑면 0.5m 아래부터 윗면까지.
static func _add_structure_obstruction(src: NavigationMeshSourceGeometryData3D, verts: PackedVector3Array) -> void:
	var low := INF
	var high := -INF
	for v in verts:
		low = minf(low, v.y)
		high = maxf(high, v.y)
	var outline := PackedVector3Array()
	for p in ground_outline(verts, STRUCTURE_NAV_MARGIN):
		outline.append(Vector3(p.x, low, p.y))
	src.add_projected_obstruction(outline, low - 0.5, high - low + 0.5, true)


static func _add_box_obstruction(src: NavigationMeshSourceGeometryData3D, xf: Transform3D, size: Vector3, center: Vector3) -> void:
	var h := size * 0.5
	var outline := PackedVector3Array()
	for c: Vector2 in [Vector2(-h.x, -h.z), Vector2(h.x, -h.z), Vector2(h.x, h.z), Vector2(-h.x, h.z)]:
		outline.append(xf * (center + Vector3(c.x, -h.y, c.y)))
	var base := xf * (center - Vector3(0, h.y, 0))
	src.add_projected_obstruction(outline, base.y - 0.5, size.y + 1.0, false)


## 동기 굽기(테스트·도구용). fix = 게임처럼 겹친 다각형을 걷어냄(청크 위치는 data의 cx, cz).
static func bake_nav(data: Dictionary, nav_cfg: NavigationMesh, size: float, fix := true) -> NavigationMesh:
	var nm: NavigationMesh = nav_cfg.duplicate()
	NavigationServer3D.bake_from_source_geometry_data(nm, nav_source(data, nm, size))
	if fix:
		NavMeshFix.remove_overlaps(nm, Vector3(int(data["cx"]) * size, 0.0, int(data["cz"]) * size), NavMeshFix.merge_cell())
	return nm


## 바뀐 자원 상태만 모은다(저장·언로드용).
func collect_states() -> Dictionary:
	var out := {}
	for r in resources:
		if r.is_changed():
			out[r.node_id] = r.save_state()
	for c in containers:
		if c.is_changed():
			out[c.node_id] = c.save_state()
	for b: Dictionary in _late:  # 아직 세우지 않은 건물의 상자는 받은 상태 그대로
		for c: Dictionary in b["containers"]:
			if _late_states.has(c["id"]):
				out[c["id"]] = _late_states[c["id"]]
	return out
