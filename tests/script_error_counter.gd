## 테스트 중 GDScript 실행 오류(SCRIPT ERROR)를 센다.
## 실행 오류가 나면 그 테스트 함수는 중간에 멈추므로, 통과로 보이지 않게 실패 처리하는 데 쓴다.
class_name ScriptErrorCounter
extends Logger

var _mutex := Mutex.new()
var _count := 0
var last_message := ""


func _log_error(function: String, file: String, line: int, code: String, rationale: String, _editor_notify: bool, error_type: int, _script_backtraces: Array[ScriptBacktrace]) -> void:
	if error_type != ERROR_TYPE_SCRIPT:
		return
	_mutex.lock()
	_count += 1
	last_message = "%s (%s:%d %s)" % [rationale if not rationale.is_empty() else code, file, line, function]
	_mutex.unlock()


func _log_message(_message: String, _error: bool) -> void:
	pass


func count() -> int:
	_mutex.lock()
	var c := _count
	_mutex.unlock()
	return c
