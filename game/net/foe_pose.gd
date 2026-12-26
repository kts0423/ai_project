## 좀비·짐승·과학자·기지 사람 하나의 순간 모습을 12바이트로. 방장 → 손님으로 초당 15번, 여럿을 한 묶음으로 보낸다(NetFoes).
class_name FoePose
extends RefCounted

const BYTES := 12
const STEP := 0.02  # 자리의 눈금(m). 묶음의 가운데에서 ±655m까지
## 한 번 하고 마는 동작: act = 센 수(5비트) << 3 | 종류
const ATTACK := 1
const HIT := 2
const CALL := 3  # 비명·울음·포효

var id := 0
var at := Vector3.ZERO
var yaw := 0.0
var look := 0  ## 종류마다 다른 모습 비트(Creature.look_bits)
var act := 0
var lean := 0  ## 좀비 = 남은 체력(0~255), 짐승 = 비탈에 기운 정도, 기지 사람 = 손에 든 도구


func write(b: PackedByteArray, o: int, from: Vector3) -> void:
	var off := (at - from) / STEP
	b.encode_u16(o, id)
	b.encode_s16(o + 2, clampi(roundi(off.x), -32767, 32767))
	b.encode_s16(o + 4, clampi(roundi(off.y), -32767, 32767))
	b.encode_s16(o + 6, clampi(roundi(off.z), -32767, 32767))
	b.encode_u8(o + 8, roundi(fposmod(yaw, TAU) / TAU * 256.0) & 0xff)
	b.encode_u8(o + 9, look)
	b.encode_u8(o + 10, act)
	b.encode_u8(o + 11, lean)


static func read(b: PackedByteArray, o: int, from: Vector3) -> FoePose:
	var s := FoePose.new()
	s.id = b.decode_u16(o)
	s.at = from + Vector3(b.decode_s16(o + 2), b.decode_s16(o + 4), b.decode_s16(o + 6)) * STEP
	s.yaw = b.decode_u8(o + 8) / 256.0 * TAU
	s.look = b.decode_u8(o + 9)
	s.act = b.decode_u8(o + 10)
	s.lean = b.decode_u8(o + 11)
	return s


## 바로 앞의 것과 보이는 것이 같은가.
func same(o: FoePose) -> bool:
	return at.distance_squared_to(o.at) < 0.0004 and absf(angle_difference(yaw, o.yaw)) < 0.03 and look == o.look and act == o.act and absi(lean - o.lean) < 2
