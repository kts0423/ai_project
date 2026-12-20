## 테스트 파일의 기반 클래스. test_로 시작하는 메서드가 하나의 테스트다.
## 메서드는 await를 써도 된다(물리 프레임 대기 등).
class_name TestCase
extends Node

var _failures: PackedStringArray = []
var _current := ""


func before_each() -> void:
	pass


func after_each() -> void:
	pass


func _fail(msg: String) -> void:
	_failures.append("%s: %s" % [_current, msg])


func assert_true(cond: bool, msg := "") -> void:
	if not cond:
		_fail("참이어야 함. " + msg)


func assert_false(cond: bool, msg := "") -> void:
	if cond:
		_fail("거짓이어야 함. " + msg)


func assert_eq(actual: Variant, expected: Variant, msg := "") -> void:
	if typeof(actual) != typeof(expected) and not (_is_num(actual) and _is_num(expected)):
		_fail("타입 다름: 실제=%s(%s) 기대=%s(%s). %s" % [actual, type_string(typeof(actual)), expected, type_string(typeof(expected)), msg])
	elif actual != expected:
		_fail("실제=%s 기대=%s. %s" % [actual, expected, msg])


func assert_almost(actual: float, expected: float, tolerance: float, msg := "") -> void:
	if absf(actual - expected) > tolerance:
		_fail("실제=%.4f 기대=%.4f(±%.4f). %s" % [actual, expected, tolerance, msg])


func assert_gt(actual: float, bound: float, msg := "") -> void:
	if not actual > bound:
		_fail("%.4f > %.4f 이어야 함. %s" % [actual, bound, msg])


func assert_lt(actual: float, bound: float, msg := "") -> void:
	if not actual < bound:
		_fail("%.4f < %.4f 이어야 함. %s" % [actual, bound, msg])


func _is_num(v: Variant) -> bool:
	return typeof(v) == TYPE_INT or typeof(v) == TYPE_FLOAT


## 물리 프레임 n번 진행을 기다린다.
func physics_frames(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


## 화면(프로세스) 프레임 n번 진행을 기다린다(트윈 등).
func process_frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame
