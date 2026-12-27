## 방장: 연결이 끊긴 사람이 다시 들어올 수 있게 한동안 비워 두는 자리. 스스로 나갔거나 내보낸 사람의 자리는 맡지 않는다.
class_name KeptSeats
extends RefCounted

const HOLD_SEC := 180.0

var _kept: Dictionary = {}  # 열쇠 -> {name, seat, until}


func keep(person: NetPerson, now: float) -> void:
	_kept[person.key] = {"name": person.name, "seat": person.seat, "until": now + HOLD_SEC}


func has(key: String) -> bool:
	return _kept.has(key)


## 이 사람이 앉던 자리(맡아 두지 않았으면 0).
func seat_of(key: String) -> int:
	return int(_kept[key]["seat"]) if _kept.has(key) else 0


func give_up(key: String) -> void:
	_kept.erase(key)


func clear() -> void:
	_kept.clear()


## 이 사람(key) 말고 다른 사람들에게 맡아 둔 자리의 수.
func count(besides := "") -> int:
	return _kept.size() - (1 if _kept.has(besides) else 0)


func is_kept(seat: int, besides := "") -> bool:
	return _kept.keys().any(func(k: String) -> bool: return k != besides and int(_kept[k]["seat"]) == seat)


## 기다리는 사람들 [{key, name, left(초)}].
func waiting(now: float) -> Array:
	return _kept.keys().map(func(k: String) -> Dictionary: return {"key": k, "name": _kept[k]["name"], "left": maxf(0.0, float(_kept[k]["until"]) - now)})


## 기다릴 만큼 기다린 자리를 내준다. 내준 것이 있으면 true.
func expire(now: float) -> bool:
	var was := _kept.size()
	for k: String in _kept.keys():
		if now > float(_kept[k]["until"]):
			_kept.erase(k)
	return _kept.size() != was
