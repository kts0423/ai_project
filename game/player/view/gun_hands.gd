## 총을 다루는 손: 탄창 갈기와, 쏜 뒤 다음 탄 넣기(펌프·노리쇠). 진행도를 받아 그때 손이 있을 곳을 낸다.
class_name GunHands
extends RefCounted

const POUCH := Vector3(0.08, -0.47, -0.26)  # 새 탄창·산탄·볼트를 꺼내는 왼 손목(카메라 기준, 뒤집은 값, 화면 아래)
## 재장전 중 왼손의 길: [진행도, 어디에, 손을 풀고 총에서 비켜 돌아가는 정도(0 = 쥔 채 곧장)]. 총마다 길의 이름과 총을 기울이는 만큼은 models.json held의 reload에 있다.
## home = 원래 있던 곳, pouch = 주머니(화면 아래), 나머지 = 탄창을 쥔 손 모양을 SPOTS만큼 옮긴 곳(pull = 탄창을 뽑아 내린 곳, 총마다 다름)
const WAYS := {
	"swap": [[0.0, "home", 0.0], [0.15, "mag", 0.7], [0.22, "mag", 0.0], [0.3, "pull", 0.0], [0.44, "pouch", 0.0], [0.54, "pouch", 0.0], [0.68, "pull", 0.0], [0.74, "mag", 0.0], [0.84, "mag", 0.0], [1.0, "home", 0.7]],
	"shells": [[0.0, "home", 0.0], [0.13, "pouch", 0.5], [0.16, "pouch", 0.0], [0.26, "port", 0.0], [0.3, "push", 0.0], [0.4, "pouch", 0.0], [0.43, "pouch", 0.0], [0.53, "port", 0.0], [0.57, "push", 0.0], [0.67, "pouch", 0.0], [0.7, "pouch", 0.0], [0.8, "port", 0.0], [0.84, "push", 0.0], [1.0, "home", 0.7]],
	"string": [[0.0, "home", 0.0], [0.11, "string", 1.4], [0.13, "string", 0.0], [0.3, "cocked", 0.0], [0.33, "cocked", 0.0], [0.45, "pouch", 0.0], [0.49, "pouch", 0.0], [0.7, "mag", 0.7], [0.75, "mag", 0.0], [1.0, "home", 1.6]],
}
const SPOTS := {"mag": Vector3.ZERO, "port": Vector3(0, -0.02, 0.015), "push": Vector3(0, 0.008, -0.03), "string": Vector3(0, 0, -0.159), "cocked": Vector3(0, 0, 0.112)}
## 왼손이 탄창·산탄·볼트를 들고 있는 동안
const CARRIED := {"swap": [[0.22, 0.74]], "shells": [[0.13, 0.3], [0.41, 0.57], [0.68, 0.84]], "string": [[0.47, 0.73]]}
## 재장전 중 총이 받는 힘: [진행도, 이동, 회전]
const JOLTS := {
	"swap": [[0.22, Vector3(0, -0.35, 0.05), Vector3(-0.6, 0, -0.5)], [0.74, Vector3(0, 0.5, 0.05), Vector3(1.0, 0, 0.7)], [0.92, Vector3(0, -0.12, 0.45), Vector3(0.5, 0.5, 0)]],
	"shells": [[0.3, Vector3(0, 0.3, -0.12), Vector3(0.6, 0, 0.4)], [0.57, Vector3(0, 0.3, -0.12), Vector3(0.6, 0, 0.4)], [0.84, Vector3(0, 0.3, -0.12), Vector3(0.6, 0, 0.4)]],
	"string": [[0.15, Vector3(0, -0.1, 0.4), Vector3(-0.7, 0, 0.3)], [0.3, Vector3(0, 0.1, -0.35), Vector3(0.6, 0, -0.4)], [0.73, Vector3(0, -0.15, 0.05), Vector3(-0.4, 0, 0)]],
}
## 쏜 뒤 다음 탄을 넣는 손: [진행도, 손이 손잡이로 간 정도, 손잡이를 들어 올린 정도, 당긴 정도].
## 총마다의 값은 models.json held의 cycle = {hand, at(손잡이의 자리), pull(당기는 길이), from·sec(초), turn(기울임: 위로·왼쪽으로·옆으로, 라디안), shoulder(그때 어깨가 움직인 만큼), lift[각도, 축 x, y]}
## hand가 없으면 스스로 튕기는 슬라이드·노리쇠.
const CYCLE := [[0.0, 0, 0, 0], [0.22, 1, 0, 0], [0.32, 1, 1, 0], [0.48, 1, 1, 1], [0.56, 1, 1, 1], [0.7, 1, 1, 0], [0.8, 1, 0, 0], [1.0, 0, 0, 0]]
const ASIDE := Vector3(0.06, -0.02, 0.03)  # 쥔 곳을 바꾸러 갈 때 총에서 비켜나는 쪽(바깥·아래·뒤)
const FOLLOW := 0.35  # 노리쇠를 들어 올릴 때 손이 함께 도는 정도
const CLICKS := [0.3, 0.57]  # 당기는 소리와 미는 소리가 시작하는 진행도

var cycle := {}  ## 든 총의 models.json cycle
var how := {}  ## 든 총의 models.json reload
var spent := -1.0  ## 쏜 뒤 다음 탄을 넣기까지 지난 시간(초), 음수 = 아님
var reload := -1.0  ## 재장전 진행도 0~1, 음수 = 아님
var item := ""
var _mag: HandPose  # 탄창(산탄·볼트·시위)을 쥔 왼손


func hold(id: String) -> void:
	item = id
	var held: Dictionary = ModelLibrary.cfg["held"].get(id, {}) if not id.is_empty() else {}
	cycle = held.get("cycle", {})
	how = held.get("reload", {})
	_mag = HandPose.of(id, "magazine") if not how.is_empty() else null
	spent = -1.0
	reload = -1.0


func part() -> float:
	return (spent - float(cycle.get("from", 0.0))) / float(cycle["sec"])


## 지금 손이 손잡이로 간 정도(x), 들어 올린 정도(y), 당긴 정도(z).
func cycled() -> Vector3:
	if spent < 0.0:
		return Vector3.ZERO
	var p := part()
	if not cycle.has("hand"):  # 가스로 튕겨 나갔다가 용수철로 돌아온다
		return Vector3(0, 0, clampf(p * 5.0, 0.0, 1.0) if p < 0.4 else 1.0 - smoothstep(0.4, 1.0, p))
	for i in range(1, CYCLE.size()):
		var b: Array = CYCLE[i]
		if p <= float(b[0]):
			var a: Array = CYCLE[i - 1]
			return Vector3(a[1], a[2], a[3]).lerp(Vector3(b[1], b[2], b[3]), smoothstep(float(a[0]), float(b[0]), p))
	return Vector3.ZERO


## 움직이는 부분의 자리(총 기준).
func action(c: Vector3) -> Transform3D:
	if c.y <= 0.0 and c.z <= 0.0:
		return Transform3D.IDENTITY
	var back := Vector3(0, 0, float(cycle["pull"]) * c.z)
	if not cycle.has("lift"):
		return Transform3D(Basis.IDENTITY, back)
	var lift: Array = cycle["lift"]
	return ViewModel.about(Vector3(lift[1], lift[2], 0), Vector3(0, 0, deg_to_rad(float(lift[0])) * c.y), back)


## 노리쇠·펌프를 당기는 손. held = 총, grip = 원래 쥐던 모양.
func cycling(side: String, held: Transform3D, grip: HandPose, c: Vector3) -> HandPose:
	var left := side == "left"
	var knob := HandPose.of(item, "knob")
	if knob == null:
		return grip.on(held * action(c), left)
	# 손잡이는 손끝에서 구르므로 손은 자리만 따라가고 조금만 돈다
	var at := _vec(cycle["at"])
	var b := Basis(Vector3.BACK, deg_to_rad(float(cycle["lift"][0])) * c.y * FOLLOW)
	return grip.on(held, left).mix(knob.on(held * Transform3D(b, action(c) * at - b * at), left), c.x)


## 재장전하는 왼손. home = 재장전하지 않을 때의 왼손, arm = 왼팔(주머니로 간 손은 아래팔에 맞춘다).
func reloading(held: Transform3D, home: HandPose, arm: ArmRig) -> HandPose:
	var way: Array = WAYS[how["way"]]
	var i := 1
	while i < way.size() - 1 and reload > float(way[i][0]):
		i += 1
	var u := clampf(inverse_lerp(float(way[i - 1][0]), float(way[i][0]), reload), 0.0, 1.0)
	var from := _spot(way[i - 1][1], held, home, arm)
	var to := _spot(way[i][1], held, home, arm)
	var round := float(way[i][2])
	if round <= 0.0:
		return from.mix(to, smoothstep(0.0, 1.0, u))
	return arm.regrasp(from, to, u, ASIDE * round)


func _spot(where: String, held: Transform3D, home: HandPose, arm: ArmRig) -> HandPose:
	if where == "home":
		return home
	if where == "pouch":
		return _mag.at(arm.eased(POUCH, ArmRig.EASED))
	return _mag.on(held * Transform3D(Basis.IDENTITY, _vec(how["pull"]) if where == "pull" else SPOTS[where]), true)


## 왼손이 지금 탄창·산탄·볼트를 들고 있는가.
func carrying() -> bool:
	if reload < 0.0 or how.is_empty():
		return false
	for span: Array in CARRIED[how["way"]]:
		if reload >= float(span[0]) and reload < float(span[1]):
			return true
	return false


## 그 손에 든 것이 총에 끼워진 자리에서 떨어진 만큼(총 기준). hand = 지금 왼손.
func carried(held: Transform3D, hand: Transform3D) -> Transform3D:
	return held.affine_inverse() * HandPose.flipped(hand) * HandPose.flipped(_mag.place).affine_inverse()


## 재장전 때 총을 기울이는 정도 0~1.
func leaning() -> float:
	return smoothstep(0.0, 0.14, reload) * (1.0 - smoothstep(0.86, 1.0, reload)) if reload >= 0.0 else 0.0


## 그만큼 기울인 총. pose = 든 자세.
func leaned(pose: Transform3D) -> Transform3D:
	var k := leaning()
	return Transform3D(Basis.IDENTITY, _vec(how["move"]) * k) * pose * Transform3D(Basis.from_euler(_vec(how["turn"]) * k * (PI / 180.0)), Vector3.ZERO)


## 그때 어깨가 움직인 만큼(side = right·left).
func shoulder(side: String) -> Vector3:
	if reload >= 0.0:
		return _vec(how[side]) * leaning()
	if spent >= 0.0 and cycle.has("shoulder") and side == str(cycle["hand"]):
		return _vec(cycle["shoulder"]) * cycled().x
	return Vector3.ZERO


static func _vec(v: Array) -> Vector3:
	return Vector3(v[0], v[1], v[2])
