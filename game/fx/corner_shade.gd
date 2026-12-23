## 구석 그늘(SSAO)을 직접 그린다. 엔진의 SSAO는 표면 방향 그림이 필요해서 모든 재질을 깊이 단계에서 한 번 더 계산하지만,
## 여기서는 이미 있는 깊이만으로 방향까지 구해 그 비용이 없다. 절반 크기로 구하고 가장자리를 살려 키운 뒤 화면에 곱한다.
class_name CornerShade
extends CompositorEffect

const FOLDER := "res://game/fx/shade/"
const STEPS := ["half_depth", "corner_shade", "smooth_shade", "lay_shade"]
const NAME := &"corner_shade"

## 모양을 정하는 값(엔진 SSAO와 견주어 맞춤)
var radius := 1.4
var intensity := 1.0
var power := 1.5
var fade_from := 50.0
var fade_to := 110.0
## 해가 안 닿는 보통 물건의 밝기(화면에 그리기 전의 값). 이보다 밝으면 햇빛을 받는 것으로 보고 그늘을 옅게 한다
var ambient := 1000.0

var _rd: RenderingDevice
var _shaders: Array[RID] = []
var _pipelines := {}  # "단계|출력 형식" -> RID
var _sampler: RID


func _init() -> void:
	effect_callback_type = EFFECT_CALLBACK_TYPE_POST_OPAQUE
	RenderingServer.call_on_render_thread(_setup)


func _setup() -> void:
	_rd = RenderingServer.get_rendering_device()
	if _rd == null:
		return
	for s: String in STEPS:
		_shaders.append(_rd.shader_create_from_spirv((load(FOLDER + s + ".glsl") as RDShaderFile).get_spirv()))
	_sampler = _rd.sampler_create(RDSamplerState.new())  # 가장 가까운 점, 가장자리 고정


func _notification(what: int) -> void:
	if what == NOTIFICATION_PREDELETE and _rd != null:
		for s in _shaders:
			_rd.free_rid(s)  # 이 셰이더로 만든 파이프라인도 함께 사라진다
		_rd.free_rid(_sampler)


func _pipeline(step: int, fb: RID) -> RID:
	var form := _rd.framebuffer_get_format(fb)
	var key := "%d|%d" % [step, form]
	if not _pipelines.has(key):
		var a := RDPipelineColorBlendStateAttachment.new()
		if step == 3:  # 이미 그린 색에 곱하기, 투명도는 그대로
			a.enable_blend = true
			a.src_color_blend_factor = RenderingDevice.BLEND_FACTOR_ZERO
			a.dst_color_blend_factor = RenderingDevice.BLEND_FACTOR_SRC_COLOR
			a.src_alpha_blend_factor = RenderingDevice.BLEND_FACTOR_ZERO
			a.dst_alpha_blend_factor = RenderingDevice.BLEND_FACTOR_ONE
		var blend := RDPipelineColorBlendState.new()
		blend.attachments = [a]
		_pipelines[key] = _rd.render_pipeline_create(_shaders[step], form, RenderingDevice.INVALID_FORMAT_ID, RenderingDevice.RENDER_PRIMITIVE_TRIANGLES,
			RDPipelineRasterizationState.new(), RDPipelineMultisampleState.new(), RDPipelineDepthStencilState.new(), blend)
	return _pipelines[key]


func _source(step: int, slot: int, tex: RID) -> RID:
	var u := RDUniform.new()
	u.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
	u.binding = 0
	u.add_id(_sampler)
	u.add_id(tex)
	return UniformSetCacheRD.get_cache(_shaders[step], slot, [u])


func _render_callback(_type: int, data: RenderData) -> void:
	if _rd == null or _shaders.size() < STEPS.size():
		return
	var buffers := data.get_render_scene_buffers() as RenderSceneBuffersRD
	var scene := data.get_render_scene_data()
	if buffers == null or scene == null:
		return
	var size := buffers.get_internal_size()
	if size.x < 8 or size.y < 8:
		return
	var half := Vector2i((size.x + 1) / 2, (size.y + 1) / 2)
	var usage := RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_COLOR_ATTACHMENT_BIT
	if not buffers.has_texture(NAME, &"dist"):  # 화면 크기가 바뀌면 엔진이 함께 지운다
		buffers.create_texture(NAME, &"dist", RenderingDevice.DATA_FORMAT_R16_SFLOAT, usage, RenderingDevice.TEXTURE_SAMPLES_1, half, 1, 1, true, false)
		for n: StringName in [&"raw", &"smooth"]:
			buffers.create_texture(NAME, n, RenderingDevice.DATA_FORMAT_R16G16_SFLOAT, usage, RenderingDevice.TEXTURE_SAMPLES_1, half, 1, 1, true, false)
	var proj := scene.get_cam_projection()  # 화면 보정까지 든 값(깊이는 1 = 가까움, 위아래가 뒤집힘)
	var base := PackedFloat32Array([1.0 / absf(proj.x.x), 1.0 / absf(proj.y.y), proj.z.z, proj.w.z, 1.0 / half.x, 1.0 / half.y,
		radius * absf(proj.x.x) * 0.5 * half.x, radius, intensity, power, fade_from, fade_to, ambient, 0.0, 0.0, 0.0])
	var push := base.to_byte_array()
	var depth := buffers.get_depth_layer(0)
	var color := buffers.get_color_layer(0)
	var dist := buffers.get_texture(NAME, &"dist")
	var raw := buffers.get_texture(NAME, &"raw")
	var soft := buffers.get_texture(NAME, &"smooth")
	_draw(0, [depth], dist, push)
	_draw(1, [dist, color], raw, push)
	_draw(2, [raw], soft, push)
	_draw(3, [soft, depth], color, push)


func _draw(step: int, from: Array, to: RID, push: PackedByteArray) -> void:
	var fb := FramebufferCacheRD.get_cache_multipass([to], [], 1)
	var list := _rd.draw_list_begin(fb, RenderingDevice.DRAW_DEFAULT_ALL if step == 3 else RenderingDevice.DRAW_IGNORE_COLOR_ALL)
	_rd.draw_list_bind_render_pipeline(list, _pipeline(step, fb))
	for i in from.size():
		_rd.draw_list_bind_uniform_set(list, _source(step, i, from[i]), i)
	_rd.draw_list_set_push_constant(list, push, push.size())
	_rd.draw_list_draw(list, false, 1, 3)
	_rd.draw_list_end()
