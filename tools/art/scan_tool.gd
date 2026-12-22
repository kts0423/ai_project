## 스캔 모델을 게임 메시로 바꾸는 도구들의 공통 부분(개발용): 원본 읽기와 사진 재질.
extends SceneTree

var src := ""  # 원본 폴더
var tex_dir := ""
var mats := {}


## 사진 재질. arm 그림이 있으면 거칠기·금속·그늘을 거기서 읽는다.
func _mat(name: String, tint := Color.WHITE, rough := 1.0, metal := 0.0, vertex_color := false) -> StandardMaterial3D:
	var key := "%s%s%s%s%s" % [name, tint, rough, metal, vertex_color]
	if not mats.has(key):
		var m := StandardMaterial3D.new()
		m.resource_name = name
		m.albedo_texture = load(tex_dir + name + "_diff.jpg")
		m.albedo_color = tint
		m.normal_enabled = true
		m.normal_texture = load(tex_dir + name + "_nor.jpg")
		m.roughness = rough
		m.metallic = metal
		m.vertex_color_use_as_albedo = vertex_color
		if ResourceLoader.exists(tex_dir + name + "_arm.jpg"):
			var arm: Texture2D = load(tex_dir + name + "_arm.jpg")
			m.roughness_texture = arm
			m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
			m.metallic_texture = arm
			m.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
			m.metallic = 1.0
			m.ao_enabled = true
			m.ao_texture = arm
			m.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
		mats[key] = m
	return mats[key]


## 원본 gltf의 메시 조각 {노드 이름: [배열, 변환]}.
func _nodes(asset: String) -> Dictionary:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file("%s/%s/%s_1k.gltf" % [src, asset, asset], state)
	assert(err == OK, "읽기 실패: %s" % asset)
	var out := {}
	for n in state.get_nodes():
		if n.mesh >= 0:
			var im: ImporterMesh = state.get_meshes()[n.mesh].mesh
			out[n.resource_name if n.original_name.is_empty() else n.original_name] = [im.get_surface_arrays(0), n.xform]
	return out
