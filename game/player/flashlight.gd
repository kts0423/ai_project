## 손전등: 가지고 있으면(칸은 상관없음) 켜고 끌 수 있는 앞을 비추는 빛. 카메라에 붙고, 시선을 살짝 늦게 따라간다.
## 어두운 곳에서 켜면 잘 보이는 대신 좀비도 더 멀리서 알아챈다(SEEN_FROM).
class_name Flashlight
extends SpotLight3D

const ITEM := "flashlight"
const RANGE := 26.0
const SEEN_FROM := 1.35
const FOLLOW := 16.0  # 시선을 따라가는 빠르기
const SPILL := 0.32  # 빛살 밖으로 번지는 약한 빛: 바로 둘레와 손을 비춘다
const OFFSET := Vector3(0.16, -0.14, 0.05)

var on := false
var player: Player
var _aim := Basis.IDENTITY


func _init(p_player: Player) -> void:
	player = p_player
	name = "Flashlight"
	top_level = true
	light_color = Color(1.0, 0.95, 0.84)
	light_energy = 6.0
	light_volumetric_fog_energy = 0.0
	light_specular = 0.4
	spot_range = RANGE
	spot_angle = 31.0
	spot_angle_attenuation = 0.8
	spot_attenuation = 0.9
	shadow_bias = 0.06
	light_cull_mask &= ~ViewModel.NEAR_LAYER
	visible = false
	var spill := OmniLight3D.new()
	spill.name = "Spill"
	spill.light_color = light_color
	spill.light_energy = SPILL
	spill.light_specular = 0.0
	spill.light_volumetric_fog_energy = 0.0
	spill.omni_range = 9.0
	spill.omni_attenuation = 0.5
	add_child(spill)


func owned() -> bool:
	return player.inventory.count_item(ITEM) > 0


## 켜고 끈다. 손전등이 없으면 알려 주고 false.
func toggle() -> bool:
	if not on and not owned():
		player.tell(L.t("손전등이 없습니다. '무기 제작'을 연구하면 만들 수 있습니다"))
		return false
	switch(not on)
	player.hear("ui_click", -4.0)
	return true


func switch(lit: bool) -> void:
	on = lit
	visible = lit and player.is_local  # 다른 사람의 빛은 그 사람의 모습(PersonView)이 비춘다
	_aim = Basis.from_euler(player.camera.global_rotation) if lit and player.is_inside_tree() else _aim


## 좀비가 알아채는 거리에 곱할 값: 어두운 곳에서 켠 빛만 눈에 띈다.
func exposure() -> float:
	return SEEN_FROM if on and (WorldTime.is_night() or player.senses.is_underground()) else 1.0


func _process(delta: float) -> void:
	if not on:
		return
	if player.stats.dead or not owned():
		switch(false)
		return
	shadow_enabled = bool(Settings.get_value("shadows"))
	var goal := Basis.from_euler(player.camera.global_rotation)
	_aim = _aim.orthonormalized().slerp(goal, clampf(FOLLOW * delta, 0.0, 1.0))
	global_transform = Transform3D(_aim, player.camera.global_position + goal * OFFSET)
