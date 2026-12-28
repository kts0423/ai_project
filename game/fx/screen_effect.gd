## 화면 전체를 삼각형 하나로 덮어 그리는 효과의 공통 부분(구석 그늘 CornerShade, 빛 번짐 SoftGlow).
class_name ScreenEffect
extends CompositorEffect

## 이미 그린 색과 섞는 방식
enum Mix { REPLACE, MULTIPLY, GLOW }

var _rd: RenderingDevice

## 셰이더와 파이프라인은 처음 한 번만 만들어 게임이 끝날 때까지 함께 쓴다(메뉴로 나갔다 다시 들어와도 그대로).
## 효과가 사라질 때 직접 지우면 게임을 끌 때 엔진이 멈추므로 지우지 않는다.
static var _shaders := {}  # "파일|판" -> RID
static var _pipelines := {}  # "셰이더|출력 형식" -> RID
static var _samplers := {}  # 부드럽게 읽기 -> RID


func _init() -> void:
	RenderingServer.call_on_render_thread(_setup)


func _setup() -> void:
	_rd = RenderingServer.get_rendering_device()
	if _rd == null or not _samplers.is_empty():
		return
	for smooth: bool in [false, true]:  # 가장자리는 고정
		var s := RDSamplerState.new()
		if smooth:
			s.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
			s.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
		_samplers[smooth] = _rd.sampler_create(s)


func _shader(path: String, version: StringName) -> RID:
	var key := path + "|" + version
	if not _shaders.has(key):
		_shaders[key] = _rd.shader_create_from_spirv((load(path) as RDShaderFile).get_spirv(version))
	return _shaders[key]


func _pipeline(shader: RID, fb: RID, blend: Mix) -> RID:
	var form := _rd.framebuffer_get_format(fb)
	var key := "%d|%d" % [shader.get_id(), form]
	if not _pipelines.has(key):
		var a := RDPipelineColorBlendStateAttachment.new()
		if blend != Mix.REPLACE:  # 화면의 투명도는 그대로 둔다
			a.enable_blend = true
			a.src_color_blend_factor = RenderingDevice.BLEND_FACTOR_ZERO if blend == Mix.MULTIPLY else RenderingDevice.BLEND_FACTOR_ONE
			a.dst_color_blend_factor = RenderingDevice.BLEND_FACTOR_SRC_COLOR if blend == Mix.MULTIPLY else RenderingDevice.BLEND_FACTOR_SRC_ALPHA
			a.src_alpha_blend_factor = RenderingDevice.BLEND_FACTOR_ZERO
			a.dst_alpha_blend_factor = RenderingDevice.BLEND_FACTOR_ONE
		var state := RDPipelineColorBlendState.new()
		state.attachments = [a]
		_pipelines[key] = _rd.render_pipeline_create(shader, form, RenderingDevice.INVALID_FORMAT_ID, RenderingDevice.RENDER_PRIMITIVE_TRIANGLES,
			RDPipelineRasterizationState.new(), RDPipelineMultisampleState.new(), RDPipelineDepthStencilState.new(), state)
	return _pipelines[key]


## from의 그림들을 차례로 읽어 to에 그린다.
func _draw(shader: RID, from: Array, to: RID, push: PackedByteArray, blend := Mix.REPLACE, smooth := false) -> void:
	var fb := FramebufferCacheRD.get_cache_multipass([to], [], 1)
	var list := _rd.draw_list_begin(fb, RenderingDevice.DRAW_IGNORE_COLOR_ALL if blend == Mix.REPLACE else RenderingDevice.DRAW_DEFAULT_ALL)
	_rd.draw_list_bind_render_pipeline(list, _pipeline(shader, fb, blend))
	for i in from.size():
		var u := RDUniform.new()
		u.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
		u.binding = 0
		u.add_id(_samplers[smooth])
		u.add_id(from[i])
		_rd.draw_list_bind_uniform_set(list, UniformSetCacheRD.get_cache(shader, i, [u]), i)
	_rd.draw_list_set_push_constant(list, push, push.size())
	_rd.draw_list_draw(list, false, 1, 3)
	_rd.draw_list_end()
