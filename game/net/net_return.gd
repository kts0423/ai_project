## 손님: 연결이 저절로 끊겨 시작 메뉴로 나왔을 때 같은 방에 다시 들어가 본다.
## 방장은 그동안 자리를 비워 두므로(KeptSeats) 몸과 가방은 끊긴 자리에서 이어진다.
class_name NetReturn
extends NetPart

signal changed

const WAITS := [1.0, 2.0, 4.0, 6.0, 10.0]  # 한 번 안 되면 조금씩 더 기다린다(s)
const GIVE_UP_SEC := 170.0  # 방장이 자리를 비워 두는 시간보다 조금 짧게
## 기다리면 풀릴 수 있는 까닭. 나머지(판 다름, 내보내짐, 방 닫힘 …)는 다시 해도 같다
const MAY_PASS := ["lost", "unreachable"]

var active := false
var tries := 0
var wait_left := 0.0
var _until := 0.0


func _ready() -> void:
	net.refused.connect(_on_refused)


func _on_refused(why: String) -> void:
	if active:
		_next(why)


## 방에서 끊겼다(NetSession). 이미 다시 잇는 중에 또 끊겼으면 남은 시간 안에서 이어 한다.
func begin() -> void:
	if not active:
		active = true
		tries = 0
		_until = _now() + GIVE_UP_SEC
	_next("lost")


func stop() -> void:
	if active:
		active = false
		changed.emit()


func _next(why: String) -> void:
	if not MAY_PASS.has(why) or _now() > _until:
		stop()
		return
	wait_left = WAITS[mini(tries, WAITS.size() - 1)]
	changed.emit()


## 지금 하는 일을 사람에게 보일 글로.
func text() -> String:
	if net.busy:
		return L.t("방장과 연결이 끊겨 다시 잇는 중… (%d번째)") % tries
	return L.t("방장과 연결이 끊겼습니다. %d초 뒤에 다시 이어 봅니다") % ceili(wait_left)


func _process(delta: float) -> void:
	if not active or net.busy or LoadingScreen.is_up(get_tree()):
		return
	if net.in_world:  # 다시 이어졌다
		stop()
		return
	wait_left -= delta
	if wait_left <= 0.0:
		tries += 1
		net.go_back()
		changed.emit()
