## 플레이어의 숨: 둘레 공기의 독한 정도를 살펴 방독면 필터를 닳게 하고, 몸에 들어오는 만큼을 SurvivalStats.toxic_dose에 적는다.
## 필터가 다 되면 가방의 새 필터로 저절로 갈고, 없으면 알린다. 중독이 깊어지면 기침이 나서 둘레의 좀비가 듣는다.
class_name Breathing
extends RefCounted

const SCAN_SEC := 0.3
const NOTICE_AIR := 0.08  # 이보다 독하면 알리고 필터를 쓴다
const QUIET_SEC := 45.0  # 맑은 곳에서 이만큼 지나야 다시 알린다
const BREATH_SEC := 3.4

## 지금 둘레 공기의 독한 정도와, 방독면이 거르고 있는가
var air := 0.0
var masked := false

var _scan := 0.0
var _clean_for := INF
var _cough_left := 0.0
var _breath_left := 0.0
var _told_low := false


func update(p: Player, delta: float) -> void:
	_scan -= delta
	if _scan <= 0.0:
		_scan = SCAN_SEC
		air = ToxicAir.at(p.get_tree(), p.water.gen_of(p), p.global_position + Vector3.UP)
	var c: Dictionary = p.stats.cfg["toxin"]
	var a := air * (float(c["cabin"]) if p.seat.driving != null and p.seat.driving.is_closed() else 1.0)
	if a > NOTICE_AIR:
		_enter(p)
	else:
		_clean_for += delta
	masked = p.gear.filter_left() > 0
	if masked and a > NOTICE_AIR:
		_breathe_filter(p, a * delta)
	p.stats.toxic_dose = a * dose_share(p.gear, c)
	_cough(p, delta)


## 숨과 살갗으로 들어오는 비율 0~1. 방독면은 숨을, 방호복은 살갗을 막는다.
static func dose_share(gear: WornGear, c: Dictionary) -> float:
	var skin := float(c["skin"])
	return (0.0 if gear.filter_left() > 0 else 1.0 - skin) + skin * (1.0 - gear.skin_guard())


func _enter(p: Player) -> void:
	if _clean_for > QUIET_SEC:
		if p.gear.filter_left() > 0:
			EventBus.notification.emit(L.t("독한 공기입니다. 방독면 필터가 닳습니다"))
		else:
			EventBus.notification.emit(L.t("독한 공기입니다! 방독면 없이 오래 있으면 중독됩니다"))
	_clean_for = 0.0


func _breathe_filter(p: Player, used: float) -> void:
	var before := p.gear.filter_left()
	p.gear.use_filter(used)
	var now := p.gear.filter_left()
	var low := int(p.stats.cfg["toxin"]["filter_warn_sec"])
	if now > low:
		_told_low = false
	elif not _told_low and before > 0:
		_told_low = true
		Sfx.play_ui("filter_low")
		EventBus.notification.emit(L.t("방독면 필터가 거의 다 됐습니다"))
	if now <= 0 and before > 0 and not GameCommands.items.request_change_filter(p, true):
		Sfx.play_ui("filter_low")
		EventBus.notification.emit(L.t("방독면 필터가 다 됐습니다!"))
	_breath_left -= used / maxf(air, 0.2)
	if _breath_left <= 0.0:
		_breath_left = BREATH_SEC * (0.6 if p.is_sprinting else 1.0)
		Sfx.play_ui("mask_breath")


func _cough(p: Player, delta: float) -> void:
	if not p.stats.is_poisoned():
		_cough_left = minf(_cough_left, 1.5)
		return
	_cough_left -= delta
	if _cough_left > 0.0:
		return
	var c: Dictionary = p.stats.cfg["toxin"]
	_cough_left = randf_range(float(c["cough_sec"][0]), float(c["cough_sec"][1])) * (0.6 if p.stats.is_badly_poisoned() else 1.0)
	Sfx.play("cough", p.get_eye_position())
	p.sight.add_shake(0.35)
	EventBus.noise_emitted.emit(p.global_position, float(c["cough_noise"]))
