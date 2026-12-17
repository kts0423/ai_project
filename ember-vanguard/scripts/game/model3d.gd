class_name Model3D
extends Node3D
## 코드로 만든 3D 캐릭터 1체. 관절 노드를 들고 있고 apply()로 포즈를 적용한다.
## 모델은 +X 방향을 정면으로 만든다 (오른손 = +Z 쪽 = 카메라 쪽).

var kind := ""                 # 클래스 키 또는 몹 종류
var humanoid := true
var mat: ShaderMaterial        # 이 캐릭터 전용 재질 (피격 번쩍임용)
var body: Node3D               # 골반 (기울기·찌그러짐)
var head: Node3D
var eyes: Node3D
var mouth: Node3D
var arm_r: Node3D
var hand_r: Node3D
var arm_l: Node3D
var hand_l: Node3D
var leg_r: Node3D
var leg_l: Node3D
var extra: Dictionary = {}     # 날개·꼬리·후광 등 종류별 추가 관절
var hip_h := 0.4               # 골반 높이
var height := 1.7              # 대략적인 키 (머리 위 텍스트·HP바 위치용)
var base_arm_r := Vector2(15, 75)   # (어깨 각도, 손목 각도) 기본 자세
var base_arm_l := Vector2(25, 0)
var blink_t := 0.0
var _flash := 0.0


func set_flash(v: float, col := Color.WHITE) -> void:
	if mat == null:
		return
	if absf(v - _flash) < 0.01 and v > 0.0:
		return
	_flash = v
	mat.set_shader_parameter("flash", Color(col.r, col.g, col.b, v))


func set_tint(col: Color) -> void:
	if mat != null:
		mat.set_shader_parameter("tint", col)


## p: 포즈 사전. 없는 키는 기본값.
##  off(Vector3, 로컬 이동), lean(앞으로 기울기, 라디안), sx/sy(찌그러짐), ar/wr/al/wl(팔·손목 각도, 도),
##  lr/ll(다리 각도, 도), head(고개 끄덕, 도), mouth(0~1 벌림), spin(추가 회전 Y, 라디안), vis(0~1 크기)
func apply(p: Dictionary, dt: float) -> void:
	var off: Vector3 = p.get("off", Vector3.ZERO)
	var vis: float = p.get("vis", 1.0)
	body.position = Vector3(off.x, hip_h + off.y, off.z)
	body.rotation = Vector3(0, p.get("spin", 0.0), -p.get("lean", 0.0))
	var sx: float = p.get("sx", 1.0)
	var sy: float = p.get("sy", 1.0)
	body.scale = Vector3(sx, sy, sx) * vis
	if humanoid:
		arm_r.rotation.z = deg_to_rad(p.get("ar", base_arm_r.x))
		hand_r.rotation.z = deg_to_rad(p.get("wr", base_arm_r.y))
		arm_l.rotation.z = deg_to_rad(p.get("al", base_arm_l.x))
		hand_l.rotation.z = deg_to_rad(p.get("wl", base_arm_l.y))
		leg_r.rotation.z = deg_to_rad(p.get("lr", 0.0))
		leg_l.rotation.z = deg_to_rad(p.get("ll", 0.0))
	if head != null:
		head.rotation.z = -deg_to_rad(p.get("head", 0.0))
	# 눈 깜빡임
	blink_t -= dt
	if blink_t < -0.12:
		blink_t = randf_range(2.0, 4.5)
	if eyes != null:
		var closed: bool = blink_t < 0.0 or p.get("squint", false)
		eyes.scale.y = 0.12 if closed else 1.0
	if mouth != null:
		var m: float = p.get("mouth", 0.0)
		mouth.scale = Vector3(1.0, 1.0 + m * 2.2, 1.0 + m * 0.3)


func head_top() -> Vector3:
	return global_position + Vector3(0, height * scale.y + 0.15, 0)


func center() -> Vector3:
	return global_position + Vector3(0, height * scale.y * 0.5, 0)


## 오른손(무기 손) 월드 위치
func hand_pos() -> Vector3:
	if hand_r != null:
		return hand_r.global_position
	return center()


## 무기 끝 (손에서 무기 방향으로 len 만큼)
func weapon_tip(len := 0.7) -> Vector3:
	if hand_r == null:
		return center()
	return hand_r.global_transform * Vector3(0, -len, 0)
