## 손님의 월드에 선 적 하나를 방장이 알려 준 모습대로 움직인다: 조금(DELAY) 지난 때를 보여 주어 늦거나 빠진 소식 사이를 채운다.
## 몸은 방장의 월드와 같은 노드(Zombie, Animal, Scientist)라서 조준이 닿고 길을 막는다.
class_name FoePuppet
extends RefCounted

const DELAY := 0.15
const COAST := 0.12  # 새 소식이 없을 때 가던 대로 더 가 보는 시간
const JUMP := 5.0
const KEEP := 12
const LULL := 0.2  # 가만히 있는 것은 드물게 알리므로, 이보다 뜸하다 움직이면 방금 움직이기 시작한 것
const OWN_HIT := 0.6  # 내가 때려 움찔한 것을 방장의 소식으로 다시 움찔하지 않게

var me: Node3D
var glow := Color(0, 0, 0, 0)  ## 지금 몸에 비친 빛(Zombie)
var pace := 0.0
var _list: Array = []  # [방장의 시각(초), FoePose]
var _act := -1
var _struck_at := -10.0


func _init(body: Node3D) -> void:
	me = body


func add(sent: float, pose: FoePose) -> void:
	if not _list.is_empty():
		var last: Array = _list[-1]
		if sent <= float(last[0]):
			return
		if sent - float(last[0]) > LULL and (last[1] as FoePose).at.distance_to(pose.at) < 0.6:
			_list.append([sent - NetFoes.EVERY, last[1]])
	_list.append([sent, pose])
	while _list.size() > KEEP:
		_list.pop_front()


func struck() -> void:
	_struck_at = Time.get_ticks_msec() / 1000.0


## 한 물리 프레임.
func follow(delta: float) -> void:
	if _list.is_empty():
		return
	var pose := at(Net.foes.shown_time())
	var v := (pose.at - me.global_position) / maxf(delta, 0.001)
	if me.global_position.distance_to(pose.at) > JUMP:
		v = Vector3.ZERO
	pace = lerpf(pace, v.length(), minf(1.0, delta * 12.0))
	me.global_position = pose.at
	me.rotation = Vector3(0.0, pose.yaw, 0.0)
	if me is Creature:
		(me as Creature).velocity = v.limit_length(12.0)
	if _act >= 0 and pose.act != _act and not (pose.act & 7 == FoePose.HIT and Time.get_ticks_msec() / 1000.0 - _struck_at < OWN_HIT):
		me.call("show_act", pose.act & 7)
	_act = pose.act
	me.call("show_as", pose.look, pose.lean, pace if pace > 0.08 else 0.0, delta)


## 방장의 시각 t에 보일 모습.
func at(t: float) -> FoePose:
	if _list.size() == 1 or t <= float(_list[0][0]):
		return _list[0][1]
	var i := _list.size() - 1
	while i > 0 and float(_list[i][0]) > t:
		i -= 1
	if i == _list.size() - 1:
		i -= 1
		t = minf(t, float(_list[i + 1][0]) + COAST)
	var a: FoePose = _list[i][1]
	var b: FoePose = _list[i + 1][1]
	var k := (t - float(_list[i][0])) / maxf(0.001, float(_list[i + 1][0]) - float(_list[i][0]))
	var out := FoePose.new()
	var now := a if k < 1.0 else b  # 하는 일은 그때가 되어야 바뀐다(내가 본 때와 방장이 아는 때가 같게)
	out.id = b.id
	out.look = now.look
	out.act = now.act
	out.lean = now.lean
	out.at = b.at if a.at.distance_to(b.at) > JUMP else a.at.lerp(b.at, k)
	out.yaw = lerp_angle(a.yaw, b.yaw, minf(k, 1.0))
	return out
