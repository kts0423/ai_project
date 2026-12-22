## 굽은 길 하나(도로·강): 4m 안팎 간격의 꺾은선. t = 4m를 한 칸으로 센 길이 좌표(실제 간격은 1% 안에서 다름).
## 순수 계산이고 만든 뒤에는 바뀌지 않아 여러 스레드가 같이 읽는다.
class_name PathLine
extends RefCounted

const STEP := 4.0

var pts := PackedVector2Array()
var tan := PackedVector2Array()  ## 점마다 매끈한 진행 방향
var h := PackedFloat32Array()  ## 도로 = 길 높이, 강 = 수면 높이
var half_w := PackedFloat32Array()  ## 강의 반폭(도로는 비어 있음)
var depth := PackedFloat32Array()  ## 강의 가운데 깊이
var ground := PackedFloat32Array()  ## 도로: 땅이 길을 받치는 정도(1 = 땅 위, 0 = 다리, 다리 앞뒤 12m에서 줄어듦)
var closed := false  ## 섬을 한 바퀴 도는 길


func length() -> float:
	return (pts.size() - 1) * STEP


## 고리 길이면 t를 한 바퀴 안으로, 아니면 양 끝 안으로.
func wrap_t(t: float) -> float:
	return fposmod(t, length()) if closed else clampf(t, 0.0, length())


func point(t: float) -> Vector2:
	var f := wrap_t(t) / STEP
	var i := mini(int(f), pts.size() - 2)
	return pts[i].lerp(pts[i + 1], f - i)


func tangent(t: float) -> Vector2:
	var f := wrap_t(t) / STEP
	var i := mini(int(f), pts.size() - 2)
	return tan[i].lerp(tan[i + 1], f - i).normalized()


func height_at(t: float) -> float:
	return value_at(h, t)


## 점마다 정해 둔 값(높이·폭 등)을 t에서 읽는다(사이는 곧게 이음).
func value_at(a: PackedFloat32Array, t: float) -> float:
	var f := wrap_t(t) / STEP
	var i := mini(int(f), pts.size() - 2)
	return lerpf(a[i], a[i + 1], f - i)


## 꺾은선을 매끈하게(Chaikin 모서리 깎기 rounds번) 다듬고 일정한 간격으로 다시 나눈다.
static func smooth_from(src: PackedVector2Array, is_closed: bool, rounds := 3) -> PathLine:
	var p := src
	for r in rounds:
		var q := PackedVector2Array()
		var n := p.size()
		if not is_closed:
			q.append(p[0])
		for i in (n if is_closed else n - 1):
			var a := p[i]
			var b := p[(i + 1) % n]
			q.append(a.lerp(b, 0.25))
			q.append(a.lerp(b, 0.75))
		if not is_closed:
			q.append(p[n - 1])
		p = q
	if is_closed:
		p.append(p[0])
	var total := 0.0
	for i in p.size() - 1:
		total += p[i].distance_to(p[i + 1])
	var out := PathLine.new()
	out.closed = is_closed
	var count := maxi(2, roundi(total / STEP))
	var gap := total / count
	var acc := 0.0
	var next := 0.0
	for i in p.size() - 1:
		var seg := p[i].distance_to(p[i + 1])
		while next <= acc + seg + 0.0001 and out.pts.size() < count:
			out.pts.append(p[i].lerp(p[i + 1], (next - acc) / maxf(seg, 0.0001)))
			next += gap
		acc += seg
	out.pts.append(p[p.size() - 1])
	out._fill_tangents()
	return out


func _fill_tangents() -> void:
	var n := pts.size()
	tan.resize(n)
	for i in n:
		var a := i - 1
		var b := i + 1
		if closed:
			a = n - 2 if i == 0 else a
			b = 1 if i == n - 1 else b
		tan[i] = (pts[mini(b, n - 1)] - pts[maxi(a, 0)]).normalized()
