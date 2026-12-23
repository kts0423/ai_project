## 측정 도구들이 함께 쓰는 프레임 시간 모음(개발용, 게임에 포함 안 됨): 평균·느린 5%·느린 1%·최대와,
## 가장 느린 프레임에 청크 완성의 어느 단계(TerrainChunk.prof)가 돌았는지 적는다.
extends RefCounted

var used: PackedInt64Array = []
var slowest: Array = []
var _before: Dictionary = {}


func start() -> void:
	TerrainChunk.profile = true
	used.clear()
	slowest.clear()
	_before = _counts()


## 방금 끝난 프레임이 쓴 시간(µs).
func add(us: int) -> void:
	used.append(us)
	var now := _counts()
	if us > 8000:
		var ran: PackedStringArray = []
		for k: String in now:
			if k.begins_with("TOTAL_") and int(now[k]) > int(_before.get(k, 0)):
				ran.append(k.trim_prefix("TOTAL_"))
		slowest.append([us, used.size(), ",".join(ran) if not ran.is_empty() else "-"])
	_before = now


func report(title: String) -> void:
	if used.is_empty():
		return
	var a := used.duplicate()
	a.sort()
	var n := a.size()
	var sum := 0
	for v in a:
		sum += v
	print("[비용] %s 프레임 %d 평균 %.2fms p50 %.2f p95 %.2f p99 %.2f 최대 %.1f | 8ms 넘음 %d, 16.7ms 넘음 %d" % [title, n, sum / 1000.0 / n,
		a[n / 2] / 1000.0, a[int(n * 0.95)] / 1000.0, a[int(n * 0.99)] / 1000.0, a[-1] / 1000.0, Array(a).filter(func(v: int) -> bool: return v > 8000).size(), slowest.filter(func(e: Array) -> bool: return e[0] > 16667).size()])
	slowest.sort_custom(func(x: Array, y: Array) -> bool: return x[0] > y[0])
	for e: Array in slowest.slice(0, 6):
		print("[느림] %.1fms (%d번째) %s" % [e[0] / 1000.0, e[1], e[2]])


func _counts() -> Dictionary:
	var d := {}
	for k: String in TerrainChunk.prof:
		d[k] = int(TerrainChunk.prof[k][2])
	return d
