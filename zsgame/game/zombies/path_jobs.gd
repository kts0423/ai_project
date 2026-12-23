## 길찾기 모아 처리하기(autoload "PathJobs"): 좀비들의 길찾기 요청을 줄 세워 작업 스레드에서 계산한다.
## 한 묶음(MAX_PER_BATCH)씩만 보내므로 90마리가 한꺼번에 요청해도 메인 스레드는 멈추지 않고, 결과만 나눠 받는다.
## 순서: 좀비가 요청(프레임 N) → 다음 프레임 시작에 위치를 채워 보냄 → 그다음 프레임 시작에 길을 받음.
extends Node

const MAX_PER_BATCH := 8

## 지금까지 계산한 길 수(시험·측정용)
var query_count := 0
var _queue: Array[PathFollower] = []
var _running: Array[PathFollower] = []
var _task := -1


func request(f: PathFollower) -> void:
	if f.queued:
		return
	f.queued = true
	_queue.append(f)


func pending() -> int:
	return _queue.size() + _running.size()


func _physics_process(_delta: float) -> void:
	if _task >= 0:
		if not WorkerThreadPool.is_task_completed(_task):
			return
		_finish_task()
	if not _queue.is_empty():
		_start_batch()


func _start_batch() -> void:
	var taken := 0
	while taken < _queue.size() and _running.size() < MAX_PER_BATCH:
		var f := _queue[taken]
		taken += 1
		f.queued = false
		if f.prepare():
			_running.append(f)
	_queue = _queue.slice(taken)
	if _running.is_empty():
		return
	query_count += _running.size()
	_task = WorkerThreadPool.add_task(_run_batch.bind(_running), true, "zombie paths")


static func _run_batch(batch: Array[PathFollower]) -> void:
	for f in batch:
		f.run_query()


func _finish_task() -> void:
	WorkerThreadPool.wait_for_task_completion(_task)
	_task = -1
	var done := _running
	_running = []
	for f in done:
		f.apply_result()


## 끝낼 때 계산 중인 묶음을 기다린다(스레드가 사라진 지도를 읽지 않게).
func _exit_tree() -> void:
	if _task >= 0:
		_finish_task()
	_queue.clear()
