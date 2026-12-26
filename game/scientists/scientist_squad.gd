## 과학자 분대(시설이나 역 하나에 한 분대). 누가 본 것을 나눠 알고, 한꺼번에 쏘는 수를 정하고, 한 명을 옆으로 돌리고, 놓치면 찾을 곳을 나눠 준다.
class_name ScientistSquad
extends RefCounted

const FLANK_AREA := 8.0  # 돌아간 곳에서 엄폐를 찾는 반경

var id := ""
var members: Array[Scientist] = []
var cover: CoverMap
## 플레이어와 싸우는 중(본 적이 있고 아직 포기하지 않음)
var contact := false
## 마지막으로 본 발 위치와 그때 움직이던 속도
var last_seen := Vector3.ZERO
var last_vel := Vector3.ZERO
var unseen_for := 0.0
var fight_sec := 0.0
var search_left := 0.0
var search_points: Array[Vector3] = []
var wary_left := 0.0
var flanker: Scientist = null
var _shooters: Array[Scientist] = []
var _rng := RandomNumberGenerator.new()


func _init(p_id: String, p_cover: CoverMap) -> void:
	id = p_id
	cover = p_cover
	_rng.seed = hash(p_id)


func alive() -> Array[Scientist]:
	var out: Array[Scientist] = []
	for m in members:
		if is_instance_valid(m) and m.is_active() and not m.is_dead():
			out.append(m)
	return out


func tick(delta: float) -> void:
	wary_left = maxf(0.0, wary_left - delta)
	_shooters.assign(_shooters.filter(func(s: Scientist) -> bool: return is_instance_valid(s) and s.is_active() and not s.is_dead()))
	if contact:
		unseen_for += delta
		fight_sec += delta
		if unseen_for >= ScientistDB.squad("lose_sec"):
			begin_search()
			return
		if unseen_for > 1.0 and cover.pending() == 0:
			cover.request(last_seen, 12.0)  # 곧 뒤질 곳의 숨을 자리를 미리 잰다
		if flanker == null or not is_instance_valid(flanker) or flanker.is_dead() or not flanker.is_active():
			_pick_flanker()
	elif search_left > 0.0:
		search_left -= delta
		if search_left <= 0.0:
			end_search()


## 누군가 플레이어를 봤다. 처음이면 무전으로 동료에게 알린다(조금씩 늦게 알아듣는다).
func report(by: Scientist, pos: Vector3, vel := Vector3.ZERO) -> void:
	last_seen = pos
	last_vel = vel
	unseen_for = 0.0
	if contact:
		return
	contact = true
	fight_sec = 0.0
	search_left = 0.0
	search_points.clear()
	cover.request(by.global_position, 18.0)
	Net.world.sound("radio_alert", by.global_position + Vector3.UP * 1.5)
	for m in alive():
		if m != by and m.global_position.distance_to(by.global_position) <= ScientistDB.squad("call_range"):
			m.hear_call(ScientistDB.squad("call_sec") * _rng.randf_range(0.6, 1.5))


## 싸우는 중에 플레이어의 총소리를 들었다: 대략 어디인지 다시 안다.
func hear_shot(pos: Vector3) -> void:
	if contact and unseen_for > 1.0:
		last_seen = pos + Vector3(_rng.randf_range(-2.5, 2.5), 0, _rng.randf_range(-2.5, 2.5))
		unseen_for = minf(unseen_for, 2.0)


## 마지막으로 본 플레이어의 눈 자리.
func threat_eye() -> Vector3:
	return last_seen + Vector3.UP * 1.6


# ---------------------------------------------------------------- 쏘는 차례

func max_shooters() -> int:
	return int(ScientistDB.squad("max_shooters")) + (1 if alive().size() >= 6 else 0)


func take_turn(m: Scientist) -> bool:
	if _shooters.has(m):
		return true
	if _shooters.size() >= max_shooters():
		return false
	_shooters.append(m)
	return true


func give_turn(m: Scientist) -> void:
	_shooters.erase(m)


func shooters() -> int:
	return _shooters.size()


# ---------------------------------------------------------------- 자리와 옆으로 돌기

## 동료들이 잡은 자리(겹치지 않게).
func taken_spots(besides: Scientist) -> Array:
	var out: Array = []
	for m in alive():
		if m != besides:
			out.append(m.spot["pos"] if not m.spot.is_empty() else m.global_position)
	return out


## 싸움이 이어지면 한 명을 골라 옆으로 돌린다(중무장·저격수는 빼고, 플레이어에게 가까운 사람).
func _pick_flanker() -> void:
	flanker = null
	if fight_sec < ScientistDB.squad("flank_after"):
		return
	var list := alive().filter(func(m: Scientist) -> bool: return m.state == Scientist.State.COMBAT)
	if list.size() < 2:
		return
	var best := INF
	for m: Scientist in list:
		if m.is_fixed() or m.cfg.has("push") or m.cfg.has("glint"):
			continue
		var d := m.global_position.distance_to(last_seen)
		if d < best:
			best = d
			flanker = m
	if flanker != null:
		for p in flank_points(flanker):
			cover.request(p, FLANK_AREA)
		flanker.leave_spot()


## 플레이어 옆쪽으로 돌아갈 만한 곳(가까운 쪽부터). 그 둘레의 엄폐 자리를 먼저 찾고, 없으면 그곳에 선다.
func flank_points(m: Scientist) -> Array[Vector3]:
	var out: Array[Vector3] = []
	var front := front_dir(m)
	if front == Vector3.ZERO:
		return out
	var keep: Array = m.cfg["keep"]
	var far := clampf(m.global_position.distance_to(last_seen), float(keep[0]) + 3.0, 18.0)
	for deg: float in [75.0, 100.0]:
		for side: float in [1.0, -1.0]:
			var p: Variant = cover.snap(last_seen + front.rotated(Vector3.UP, deg_to_rad(deg * side)) * far, 3.0)
			if p != null:
				out.append(p)
	out.sort_custom(func(a: Vector3, b: Vector3) -> bool: return a.distance_squared_to(m.global_position) < b.distance_squared_to(m.global_position))
	return out


## 플레이어에게서 볼 때 pos가 동료들 쪽에서 벗어난 각도(도).
func flank_angle(m: Scientist, pos: Vector3) -> float:
	var d := pos - last_seen
	d.y = 0.0
	return rad_to_deg(d.angle_to(front_dir(m)))


## 플레이어에게서 본, 나머지 동료들이 있는 쪽.
func front_dir(besides: Scientist) -> Vector3:
	var sum := Vector3.ZERO
	for m in alive():
		if m != besides and m.state == Scientist.State.COMBAT:
			var d := m.global_position - last_seen
			d.y = 0.0
			sum += d.normalized()
	return sum.normalized()


# ---------------------------------------------------------------- 수색

## 놓쳤다: 마지막으로 본 자리와 달아난 쪽의 엄폐 자리들을 나눠 뒤진다.
func begin_search() -> void:
	contact = false
	flanker = null
	_shooters.clear()
	search_left = ScientistDB.squad("search_sec")
	var guess := last_seen + Vector3(last_vel.x, 0, last_vel.z).limit_length(4.0) * 1.5
	search_points = [last_seen]
	var found: Array = []
	for p in cover.spots_around(last_seen, 10):
		found.append([p.distance_to(guess) + _rng.randf() * 3.0, p])
	found.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	for e: Array in found:
		var p: Vector3 = e[1]
		if search_points.all(func(q: Vector3) -> bool: return q.distance_to(p) > 4.0):
			search_points.append(p)
		if search_points.size() >= 10:
			break
	for i in 6:  # 숨을 곳이 드문 빈 땅이면 달아난 쪽 둘레를 돌아본다
		if search_points.size() >= 5:
			break
		var p: Variant = cover.snap(guess + Vector3(7.0, 0, 0).rotated(Vector3.UP, TAU * i / 6.0 + _rng.randf() * 0.6), 1.5)
		if p != null:
			search_points.append(p)
	for m in alive():
		if m.state == Scientist.State.COMBAT:
			m.start_search()


## 아직 어딘가를 뒤지러 가는 사람이 있는가
func still_searching() -> bool:
	return alive().any(func(m: Scientist) -> bool: return m.is_searching_somewhere())


## 배와 함께 옮긴다(d = 이번 프레임에 배가 움직인 변환).
func carry(d: Transform3D) -> void:
	last_seen = d * last_seen
	for i in search_points.size():
		search_points[i] = d * search_points[i]


## 다음에 뒤질 곳(가까운 것). 남은 곳이 없으면 null.
func next_search_point(m: Scientist) -> Variant:
	if search_points.is_empty():
		return null
	var best := 0
	for i in search_points.size():
		if search_points[i].distance_squared_to(m.global_position) < search_points[best].distance_squared_to(m.global_position):
			best = i
	return search_points.pop_at(best)


## 못 찾았다: 제자리로 돌아가되 한동안 경계한다.
func end_search() -> void:
	search_left = 0.0
	search_points.clear()
	wary_left = ScientistDB.squad("wary_sec")
	var told := false
	for m in alive():
		if m.state == Scientist.State.SEARCH:
			if not told:
				told = true
				Net.world.sound("radio_calm", m.global_position + Vector3.UP * 1.5)
			m.go_back()


## 플레이어가 쓰러졌거나 멀리 떠남.
func stand_down() -> void:
	contact = false
	flanker = null
	_shooters.clear()
	search_left = 0.0
	search_points.clear()
	for m in alive():
		if m.state in [Scientist.State.COMBAT, Scientist.State.SEARCH, Scientist.State.SUSPECT]:
			m.go_back()


## 소리를 살피러 간 사람 수(모두 몰려가지 않게).
func investigators() -> int:
	return alive().filter(func(m: Scientist) -> bool: return m.state == Scientist.State.SUSPECT and m.walks_to_noise).size()
