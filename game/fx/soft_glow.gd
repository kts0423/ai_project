## 빛 번짐(글로우)을 직접 그린다. 엔진 것은 쓰지 않는 절반 크기 그림까지 만들고 화면을 다 그린 뒤 크기별로 세 번 더 읽는다.
## 여기서는 같은 식·같은 세기로 1/4 크기에서 시작해 한 장으로 모은 뒤 한 번만 얹는다. Forward+가 아니면 엔진 것을 쓴다.
class_name SoftGlow
extends ScreenEffect

const SHADER := "res://game/fx/glow/soft_glow.glsl"
const NAME := &"soft_glow"
## 1/4, 1/8, 1/16 크기 그림의 세기(엔진 기본값의 2~4단계)
const WEIGHTS := [0.8, 0.4, 0.1]

var threshold := 1.2
var scale := 2.0
var bloom := 0.03
var cap := 12.0
var intensity := 0.5
var white := 6.0


func _init() -> void:
	effect_callback_type = EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
	super()


## 화면 설정의 빛 번짐 값을 그대로 따른다.
func follow(env: Environment) -> void:
	threshold = env.glow_hdr_threshold
	scale = env.glow_hdr_scale
	bloom = env.glow_bloom
	cap = env.glow_hdr_luminance_cap
	intensity = env.glow_intensity
	white = env.tonemap_white


func _render_callback(_type: int, data: RenderData) -> void:
	var buffers := data.get_render_scene_buffers() as RenderSceneBuffersRD
	if _rd == null or buffers == null:
		return
	var size := buffers.get_internal_size()
	if size.x < 32 or size.y < 32:
		return
	var sizes: Array[Vector2i] = [size / 4, size / 8, size / 16]
	if not buffers.has_texture(NAME, &"a0"):  # 화면 크기가 바뀌면 엔진이 함께 지운다
		var usage := RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_COLOR_ATTACHMENT_BIT
		for i in 3:
			for n: String in ["a", "b"]:
				buffers.create_texture(NAME, n + str(i), RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RenderingDevice.TEXTURE_SAMPLES_1, sizes[i], 1, 1, true, false)
	var a: Array[RID] = []
	var b: Array[RID] = []
	for i in 3:
		a.append(buffers.get_texture(NAME, "a" + str(i)))
		b.append(buffers.get_texture(NAME, "b" + str(i)))
	var color := buffers.get_color_layer(0)
	_pass(&"pick", [color], a[0], Vector2.ONE / Vector2(size))
	_pass(&"bright", [a[0]], b[0], Vector2.ONE / Vector2(sizes[0]))
	for i in 3:
		var step := Vector2.ONE / Vector2(sizes[i])
		_pass(&"blur", [b[0] if i == 0 else b[i - 1]], a[i], Vector2(step.x, 0.0))
		_pass(&"blur", [a[i]], b[i], Vector2(0.0, step.y))
	_pass(&"gather", b, a[0], Vector2.ZERO)
	_pass(&"lay", [a[0]], color, Vector2.ZERO, Mix.GLOW)


func _pass(version: StringName, from: Array, to: RID, pitch: Vector2, blend := Mix.REPLACE) -> void:
	var push := PackedFloat32Array([pitch.x, pitch.y, threshold, scale, bloom, cap, intensity, white, WEIGHTS[0], WEIGHTS[1], WEIGHTS[2], 0.0])
	_draw(_shader(SHADER, version), from, to, push.to_byte_array(), blend, true)
