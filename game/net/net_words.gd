## 다른 컴퓨터에서 온 것을 믿기 전에 읽고 거르는 일: 바이트 → 값, 모양 확인, 이름·채팅에서 못 쓸 글자 빼기.
class_name NetWords
extends RefCounted

const PERSON_NAME := 14
const ROOM_NAME := 24
const CHAT := 120


## 바이트를 값으로. 물건(Object)은 받지 않고, 못 읽으면 null.
static func read(b: PackedByteArray) -> Variant:
	return bytes_to_var(b) if b.size() >= 4 else null


## v가 정해 둔 칸과 값의 종류를 모두 가진 Dictionary인가.
static func fits(v: Variant, shape: Dictionary) -> bool:
	if typeof(v) != TYPE_DICTIONARY:
		return false
	for k: String in shape:
		if not (v as Dictionary).has(k) or typeof(v[k]) != shape[k]:
			return false
	return true


## 한 줄 글: 줄바꿈·보이지 않는 글자·글자 방향을 뒤집는 글자를 빼고 길이를 자른다.
static func plain(text: String, longest: int) -> String:
	var out := ""
	for c in text:
		var u := c.unicode_at(0)
		var hidden := u < 32 or (u >= 0x7f and u < 0xa0) or (u >= 0x200b and u <= 0x200f) or (u >= 0x2028 and u <= 0x202e) or (u >= 0x2060 and u <= 0x206f) or u == 0xfeff
		out += " " if u == 9 or u == 10 else ("" if hidden else c)
	return out.strip_edges().left(longest).strip_edges()


## 화면에 보낼 값인가: 물건이나 함수가 들어 있지 않다.
static func is_plain(v: Variant) -> bool:
	match typeof(v):
		TYPE_OBJECT, TYPE_CALLABLE, TYPE_SIGNAL, TYPE_RID:
			return v == null
		TYPE_ARRAY:
			return (v as Array).all(is_plain)
		TYPE_DICTIONARY:
			return (v as Dictionary).values().all(is_plain)
	return true
