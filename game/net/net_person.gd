## 방에 있는 한 사람. 방장은 모두의 몸(body)을 가지고, 손님은 남의 모습(view)만 가진다.
class_name NetPerson
extends RefCounted

const COLORS := [Color("ffd166"), Color("6ec6ff"), Color("9be564"), Color("ff9ad5")]  # 자리마다 하나

var seat := 0  ## 0 = 방장
var name := ""
var look := ""
var here := false  ## 월드에 들어와 있음(섬을 만드는 중이면 false)
var lag := -1
var track := PoseTrack.new()
var view: PersonView = null
var shown: PersonPose = null  ## 지금 보이는 모습
var _target: PersonTarget = null
var ride: Node = null  ## 손님: 이 사람이 타고 있는 것(Vehicle, Animal, MetroSystem). 방장은 body.seat를 본다
var ride_place := 0
# 아래는 방장만 안다
var peer := 0
var key := ""
var lang := ""
var body: Player = null
var since := 0.0
var sent_off := false  ## 스스로 나갔거나 내보낸 사람(끊긴 것이 아니다)
var fresh := false  ## 이 섬에 처음 온 사람
var place: Dictionary = {}  ## 지난번에 떠난 자리에 대해 적어 둔 것(GuestPlace)
var returned := false  ## 끊겼다가 돌아온 사람
var printed := false  ## 섬 지문을 보냈음
var things_changed := false
var words := Allowance.new(5.0, 1.0)
var marks := Allowance.new(4.0, 1.0)
var asks := Allowance.new(60.0, 30.0)
var foes: Dictionary = {}  ## 이 손님의 화면에 있는 적 {NetFoes의 번호: true}
var flights: Dictionary = {}  ## 이 손님이 쏘아 날아가는 것 {부탁 번호: Arrow}
var shots: Dictionary = {}  ## 이 손님이 쏘아 아직 날고 있을 총알 {부탁 번호: CombatCommands.Shot}
var asked := 0  ## 이 손님에게서 받은 부탁의 수. 손님이 센 것과 같다
var things_wait := 0.0
var crashes := Allowance.new(4.0, 2.0)
var catches := Allowance.new(2.0, 0.25)
var repairs := Allowance.new(2.0, 0.05)
var owed: Dictionary = {}  ## 아직 알리지 않은 월드의 변화 {갈래: {이름: 어떻게}}(NetWorld)


## 한꺼번에 most번, 그 뒤로는 1초에 per_sec번까지.
class Allowance:
	var _most: float
	var _per_sec: float
	var _left: float
	var _at := 0.0

	func _init(most: float, per_sec: float) -> void:
		_most = most
		_per_sec = per_sec
		_left = most

	func spend(now: float) -> bool:
		_left = minf(_most, _left + (now - _at) * _per_sec)
		_at = now
		if _left < 1.0:
			return false
		_left -= 1.0
		return true


## 이 사람을 맞힐 때의 과녁(한 사람에 하나).
func target() -> PersonTarget:
	if _target == null:
		_target = PersonTarget.new(self)
	return _target


func color() -> Color:
	return COLORS[seat % COLORS.size()]


func about() -> Dictionary:
	return {"seat": seat, "name": name, "look": look, "here": here, "lag": lag}
