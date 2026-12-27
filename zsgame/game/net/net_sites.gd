## 스스로 흘러가는 것들(시설 장치, 사건, 보급품, 화물선, 상점, 기지 사람, 구조 요청)의 상태를 손님에게 맞춘다.
## 시스템마다 net_parts()가 이름 -> 지금 상태를 내고, 방장은 바뀐 이름만 보낸다. 손님은 follow(이름, 상태)로 따르고, 없어진 것은 null이다.
## 남은 시간처럼 늘 흐르는 수(FLOWS)는 손님 화면도 스스로 세므로 AGAIN초마다만 바로잡는다.
class_name NetSites
extends NetPart

const EVERY := 0.5
const AGAIN := 5.0
const FLOWS := ["t", "left", "flow"]
## 갈래 -> 그 시스템의 그룹. 차례대로 따른다(기지 사람은 마을의 자리 다음).
const SYSTEMS := {"facilities": "facility_system", "restock": "restock", "events": "site_events", "drops": "air_drops", "flotsam": "flotsam_system", "sea": "sea_system",
	"places": "place_system", "survivors": "survivor_registry", "settlers": "settler_system", "endgame": "endgame"}

var _left := 0.0
var _said: Dictionary = {}  # 갈래 -> {이름: [지문, 보낸 때, 흐르는가]}
var _hurry := false  # 흐르는 것도 지금 바로잡는다


func _ready() -> void:
	EventBus.player_slept.connect(func(_h: float, _r: String) -> void: look_now())
	EventBus.rescue_arrived.connect(func(stats: Dictionary) -> void:
		if net.role == NetSession.Role.HOST:
			_to_all(_rescued, [stats]))


func clear() -> void:
	_said.clear()


## 누가 만진 결과가 다음 바퀴를 기다리지 않게.
func look_now() -> void:
	_left = 0.0
	_hurry = true


func tick(delta: float) -> void:
	if net.role != NetSession.Role.HOST or net.guests().is_empty():
		return
	_left -= delta
	if _left > 0.0:
		return
	_left = EVERY
	var out := {}
	for kind: String in SYSTEMS:
		var part := _changed(kind)
		if not part.is_empty():
			out[kind] = part
	_hurry = false
	if not out.is_empty():
		_to_all(_follow, [Time.get_ticks_msec(), out])


func _changed(kind: String) -> Dictionary:
	var sys := _system(kind)
	if sys == null:
		return {}
	var out := {}
	var now: Dictionary = sys.call("net_parts")
	var said: Dictionary = _said.get_or_add(kind, {})
	for id: String in now:
		var s := sign_of(now[id])
		var was: Array = said.get(id, [])
		if was.is_empty() or was[0] != s[0] or s[1] and (_hurry or _now() - float(was[1]) > AGAIN):
			said[id] = [s[0], _now()]
			out[id] = now[id]
	for id: String in said.keys():
		if not now.has(id):
			said.erase(id)
			out[id] = null
	return out


## [바뀐 것을 가려내는 값, 흐르고 있는가].
static func sign_of(v: Variant) -> Array:
	if not v is Dictionary:
		return [hash(v), false]
	var d := (v as Dictionary).duplicate()
	var flows := false
	for k: String in FLOWS:
		if d.has(k):
			var on: bool = not (d[k] as Dictionary).is_empty() if d[k] is Dictionary else float(d[k]) > 0.0
			d[k] = on if d[k] is Dictionary else signf(d[k])
			flows = flows or on
	return [d.hash(), flows]


## 막 들어온 손님에게 모두. 섬을 만드는 동안 없어진 것은 손님이 견주어 지운다.
func welcome(p: NetPerson) -> void:
	var out := {}
	for kind: String in SYSTEMS:
		if _system(kind) != null:
			out[kind] = _system(kind).call("net_parts")
	_to(p, _all, [Time.get_ticks_msec(), out])


func _system(kind: String) -> Node:
	return get_tree().get_first_node_in_group(SYSTEMS[kind])


# ---------------------------------------------------------------- 손님

@rpc("authority", "call_remote", "reliable", 2)
func _all(stamp: int, d: Dictionary) -> void:
	if _mirror() == null:
		return
	for kind: String in SYSTEMS:
		var sys := _system(kind)
		if sys != null and d.get(kind) is Dictionary:
			for id: String in (sys.call("net_parts") as Dictionary):
				if not (d[kind] as Dictionary).has(id):
					d[kind][id] = null
	_follow(stamp, d)


@rpc("authority", "call_remote", "reliable", 2)
func _follow(stamp: int, d: Dictionary) -> void:
	if _mirror() == null or not net.in_world:
		return
	net.foes.heard_at(stamp)
	for kind: String in SYSTEMS:
		var sys := _system(kind)
		if sys == null or not d.get(kind) is Dictionary:
			continue
		for id: Variant in d[kind]:
			if id is String:
				sys.call("follow", id, d[kind][id], stamp / 1000.0)


## 구조대가 왔다: 손님도 엔딩을 본다.
@rpc("authority", "call_remote", "reliable", 2)
func _rescued(stats: Dictionary) -> void:
	if _mirror() != null:
		EventBus.rescue_arrived.emit(stats)
