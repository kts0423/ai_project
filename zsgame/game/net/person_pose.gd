## 한 사람의 순간 모습을 21바이트로: 자리(cm보다 잘게), 보는 쪽, 하는 일, 든 물건.
## 손님 → 방장은 자기 것 하나, 방장 → 손님은 모두의 것을 한 묶음으로 초당 20번 보낸다.
class_name PersonPose
extends RefCounted

const BYTES := 21
## 하는 일(여러 개가 겹칠 수 있음)
const CROUCH := 1
const SPRINT := 2
const AIR := 4
const SWIM := 8
const DEAD := 16
const LIGHT := 32
const AIM := 64
const SEATED := 128
const LYING := 16  # base와 함께 보내는 표시: 침대에 누워 있다(at = 몸의 발끝 쪽, yaw = 침대의 쪽)

var base := MovingFloor.NONE  ## at·yaw의 기준: 배나 열차 위에 있으면 그 바닥
var at := Vector3.ZERO
var yaw := 0.0
var lying := false
var pitch := 0.0
var flags := 0
var held := ""
var act := 0  ## 휘두르거나 쏠 때마다 1씩 느는 수(0~255를 돈다). 늘었으면 그 동작을 한 번 보인다

static var _ids: PackedStringArray = []


## 물건 이름 ↔ 번호. 두 컴퓨터의 데이터가 같으므로(지문 확인) 이름 순서가 같다.
static func item_ids() -> PackedStringArray:
	if _ids.is_empty():
		_ids = PackedStringArray(ItemDB.get_all_ids())
		_ids.sort()
	return _ids


## 이 화면의 사람(또는 방장이 맡은 몸)의 지금 모습.
static func of(p: Player) -> PersonPose:
	var s := PersonPose.new()
	s.stand(MovingFloor.under(p), p)
	s.pitch = p.head.rotation.x
	s.held = p.equipped_id
	s.act = p.acts & 0xff
	s.flags = (CROUCH if p.is_crouching else 0) | (SPRINT if p.is_sprinting else 0) | (DEAD if p.stats.dead else 0) | (LIGHT if p.flashlight.on else 0) \
		| (SWIM if p.water.swimming else 0) | (AIM if p.aiming.amount > 0.5 or p.arms.drawing else 0) | (SEATED if p.seat.is_mounted() else 0) \
		| (AIR if p.is_local and not p.is_on_floor() and not p.water.swimming and not p.ladder.on and not p.seat.is_mounted() else 0)
	return s


## p의 자리를 바닥(floor_id) 기준으로 적는다.
func stand(floor_id: int, p: Player) -> void:
	base = floor_id
	at = p.global_position
	yaw = p.rotation.y
	if base != MovingFloor.NONE:
		var xf: Transform3D = MovingFloor.spot(p.get_tree(), base)
		at = xf.affine_inverse() * at
		yaw -= MovingFloor.yaw_of(xf)


## 침대에 누운 모습으로(SettlerBody._place_visual과 같은 자리).
func lie_on(bed: Node3D) -> void:
	var b := bed.global_transform.basis.orthonormalized()
	lying = true
	base = MovingFloor.NONE
	at = bed.global_position + b.y * SettlerBody.LIE_HEIGHT - b.z * 0.9
	yaw = bed.global_rotation.y


## 월드 기준으로 바꾼 새 모습. 그 바닥이 이 월드에 없으면(먼 배) null.
func world(tree: SceneTree) -> PersonPose:
	var xf: Variant = MovingFloor.spot(tree, base)
	if xf == null:
		return null
	var s := PersonPose.new()
	s.at = xf * at
	s.yaw = yaw + (MovingFloor.yaw_of(xf) if base != MovingFloor.NONE else 0.0)
	s.pitch = pitch
	s.flags = flags
	s.held = held
	s.act = act
	s.lying = lying
	return s


func write(b: PackedByteArray, o: int) -> void:
	b.encode_float(o, at.x)
	b.encode_float(o + 4, at.y)
	b.encode_float(o + 8, at.z)
	b.encode_u16(o + 12, roundi(fposmod(yaw, TAU) / TAU * 65535.0))
	b.encode_s16(o + 14, roundi(clampf(pitch / (PI * 0.5), -1.0, 1.0) * 32767.0))
	b.encode_u8(o + 16, flags)
	b.encode_u8(o + 17, act)
	b.encode_u16(o + 18, item_ids().bsearch(held) + 1 if not held.is_empty() else 0)
	b.encode_u8(o + 20, base | (LYING if lying else 0))


## 읽을 수 없는 값(숫자가 아닌 자리, 섬 밖)이면 null.
static func read(b: PackedByteArray, o: int) -> PersonPose:
	if b.size() < o + BYTES:
		return null
	var s := PersonPose.new()
	s.at = Vector3(b.decode_float(o), b.decode_float(o + 4), b.decode_float(o + 8))
	if not s.at.is_finite() or absf(s.at.x) > 20000.0 or absf(s.at.z) > 20000.0 or absf(s.at.y) > 2000.0:
		return null
	s.lying = b.decode_u8(o + 20) & LYING != 0
	s.base = b.decode_u8(o + 20) & ~LYING
	if s.base > MovingFloor.TRAIN:
		return null
	s.yaw = b.decode_u16(o + 12) / 65535.0 * TAU
	s.pitch = b.decode_s16(o + 14) / 32767.0 * PI * 0.5
	s.flags = b.decode_u8(o + 16)
	s.act = b.decode_u8(o + 17)
	var n := b.decode_u16(o + 18)
	s.held = item_ids()[n - 1] if n > 0 and n <= item_ids().size() else ""
	return s


func has(flag: int) -> bool:
	return flags & flag != 0
