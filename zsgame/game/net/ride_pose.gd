## 차·배·말 하나의 순간 모습을 28바이트로: 자리, 기울기, 빠르기, 조종. 모는 사람이 정하고 초당 20번 보낸다(NetRides).
class_name RidePose
extends RefCounted

const BYTES := 28
const BRAKE := 1
const WEDGED := 2  # 끼어서 못 움직임
const GALLOP := 4
const SPIN := 16  # 헬기의 엔진이 돌고 있음
const AFLOAT := 8  # 바퀴가 땅에, 배가 물에 닿아 있음

var id := 0  ## 차·배 = Vehicle.net_id, 말 = NetFoes의 번호
var at := Vector3.ZERO
var turn := Quaternion.IDENTITY
var v := 0.0  ## 앞으로 가는 속도(m/s)
var steer := 0.0  ## 차 = 앞바퀴가 꺾인 각, 배 = 키
var throttle := 0.0
var flags := 0
var jumps := 0  ## 말이 뛴 횟수(0~255를 돈다)


func xform() -> Transform3D:
	return Transform3D(Basis(turn), at)


func has(flag: int) -> bool:
	return flags & flag != 0


func write(b: PackedByteArray, o: int) -> void:
	b.encode_u16(o, id)
	b.encode_float(o + 2, at.x)
	b.encode_float(o + 6, at.y)
	b.encode_float(o + 10, at.z)
	var q := Vector4(turn.x, turn.y, turn.z, turn.w)
	for i in 4:
		b.encode_s16(o + 14 + i * 2, roundi(clampf(q[i], -1.0, 1.0) * 32767.0))
	b.encode_s16(o + 22, clampi(roundi(v * 100.0), -32767, 32767))
	b.encode_s8(o + 24, clampi(roundi(steer * 100.0), -127, 127))
	b.encode_s8(o + 25, clampi(roundi(throttle * 100.0), -127, 127))
	b.encode_u8(o + 26, flags)
	b.encode_u8(o + 27, jumps)


## 읽을 수 없는 값이면 null.
static func read(b: PackedByteArray, o: int) -> RidePose:
	if b.size() < o + BYTES:
		return null
	var s := RidePose.new()
	s.id = b.decode_u16(o)
	s.at = Vector3(b.decode_float(o + 2), b.decode_float(o + 6), b.decode_float(o + 10))
	if not s.at.is_finite() or absf(s.at.x) > 20000.0 or absf(s.at.z) > 20000.0 or absf(s.at.y) > 2000.0:
		return null
	var q := Vector4.ZERO
	for i in 4:
		q[i] = b.decode_s16(o + 14 + i * 2) / 32767.0
	if q.length_squared() < 0.5:
		return null
	q = q.normalized()
	s.turn = Quaternion(q.x, q.y, q.z, q.w)
	s.v = b.decode_s16(o + 22) / 100.0
	s.steer = b.decode_s8(o + 24) / 100.0
	s.throttle = b.decode_s8(o + 25) / 100.0
	s.flags = b.decode_u8(o + 26)
	s.jumps = b.decode_u8(o + 27)
	return s
