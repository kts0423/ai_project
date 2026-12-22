## 도로망 모양(순수 계산, 스레드에서 호출 가능). 같은 시드면 항상 같은 도로가 나온다.
## 도로는 두 방향의 굽은 선이 격자처럼 깔린다.
##   X 도로(axis 0): X 방향으로 뻗고 중심 z = 기준선 + 굽이(x)
##   Z 도로(axis 1): Z 방향으로 뻗고 중심 x = 기준선 + 굽이(z)
## 도로 하나 = Vector2i(axis, k). t = 도로를 따라가는 좌표(X 도로는 x, Z 도로는 z).
## 높이는 여기서 정하지 않는다(TerrainGen.road_height).
class_name RoadNet
extends RefCounted

var cfg: Dictionary
var spacing: float
var half_width: float  ## 아스팔트 반폭
var shoulder: float  ## 아스팔트 밖으로 도로 높이를 그대로 유지하는 폭
var falloff: float  ## 그 바깥에서 자연 지형으로 이어지는 폭
var protect: float  ## 건물 부지가 도로 높이를 바꾸지 못하게 막는 추가 폭
var amp: float
var _phase := [0.0, 0.0]
var _noise := FastNoiseLite.new()


func _init(road_cfg: Dictionary, seed_value: int) -> void:
	cfg = road_cfg
	spacing = float(cfg["spacing"])
	half_width = float(cfg["half_width"])
	shoulder = float(cfg["shoulder"])
	falloff = float(cfg["falloff"])
	protect = float(cfg.get("protect", 1.5))
	amp = float(cfg["meander_amp"])
	_noise.seed = seed_value + 11
	_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_noise.frequency = float(cfg["meander_freq"])
	_noise.fractal_octaves = 2
	# 기준 도로(k = 0)가 지정한 점을 지나도록 위상을 맞춘다
	var ax: Array = cfg["anchor_x_road"]  # X 도로가 지나는 [x, z]
	_phase[0] = float(ax[1]) - _wiggle(0, 0, float(ax[0]))
	var az: Array = cfg["anchor_z_road"]  # Z 도로가 지나는 [x, z]
	_phase[1] = float(az[0]) - _wiggle(1, 0, float(az[1]))


func _wiggle(axis: int, k: int, t: float) -> float:
	return amp * _noise.get_noise_2d(t, float(k * 2 + axis) * 977.0)


## 도로 중심선의 가로 좌표(X 도로면 z, Z 도로면 x).
func center(road: Vector2i, t: float) -> float:
	return _phase[road.x] + road.y * spacing + _wiggle(road.x, road.y, t)


## 중심선 기울기(가로 좌표 변화 / t 변화).
func slope_at(road: Vector2i, t: float) -> float:
	return (center(road, t + 1.0) - center(road, t - 1.0)) * 0.5


## 월드 XZ 점 → 이 도로의 t.
static func t_of(road: Vector2i, x: float, z: float) -> float:
	return x if road.x == 0 else z


## 월드 XZ 점에서 가장 가까운 도로 위 자리의 t(IslandRoads가 바꿔 씀).
func t_at(road: Vector2i, x: float, z: float) -> float:
	return t_of(road, x, z)


## 도로를 step(m) 구간으로 나눴을 때 사각형(월드 XZ) 근처에 있을 수 있는 구간 번호들. i번째 구간 = [i * step, (i + 1) * step].
func steps_in(road: Vector2i, rect: Rect2, step: float) -> PackedInt32Array:
	var t0 := rect.position.x if road.x == 0 else rect.position.y
	var t1 := rect.end.x if road.x == 0 else rect.end.y
	return PackedInt32Array(range(floori(t0 / step + 0.0001), ceili(t1 / step - 0.0001)))


## 도로를 땅 위로 띄우는 높이. 교차로에서 두 띠가 겹쳐도 깜박이지 않게 Z 도로를 조금 더 띄운다.
func lift(road: Vector2i) -> float:
	return float(cfg["lift"]) + (0.025 if road.x == 1 else 0.0)


## 다리(땅이 받치지 않는 구간)인가. 격자 도로에는 다리가 없다.
func is_bridge(_road: Vector2i, _t: float) -> bool:
	return false


## t가 든 마을 칸 번호.
func town_cell(_road: Vector2i, t: float) -> int:
	return floori(t / float(cfg["town"]["cell"]))


func town_chance() -> float:
	return float(cfg["town"]["chance"])


## 첫 마을 자리 [도로, t](없으면 빈 배열).
func first_town() -> Array:
	var f: Dictionary = cfg["town"].get("first", {})
	return [] if f.is_empty() else [Vector2i(int(f["axis"]), int(f["k"])), float(f["t"])]


## 중심선 위의 점(월드 XZ).
func point(road: Vector2i, t: float) -> Vector2:
	var c := center(road, t)
	return Vector2(t, c) if road.x == 0 else Vector2(c, t)


## 진행 방향(t가 커지는 쪽) 단위 벡터.
func tangent(road: Vector2i, t: float) -> Vector2:
	var s := slope_at(road, t)
	return (Vector2(1.0, s) if road.x == 0 else Vector2(s, 1.0)).normalized()


## 도로의 "+쪽" 단위 법선(X 도로는 +z 쪽, Z 도로는 +x 쪽).
func normal(road: Vector2i, t: float) -> Vector2:
	var s := slope_at(road, t)
	return (Vector2(-s, 1.0) if road.x == 0 else Vector2(1.0, -s)).normalized()


## 중심선에서 +쪽으로 떨어진 거리(부호 있음). 굽이가 완만해 수직 거리로 근사한다.
func signed_offset(road: Vector2i, x: float, z: float) -> float:
	var t := t_of(road, x, z)
	var across := z if road.x == 0 else x
	var s := slope_at(road, t)
	return (across - center(road, t)) / sqrt(1.0 + s * s)


func distance(road: Vector2i, x: float, z: float) -> float:
	return absf(signed_offset(road, x, z))


## 사각형(월드 XZ, pad만큼 넓혀서) 근처를 지날 수 있는 도로들.
func roads_near(x0: float, z0: float, x1: float, z1: float, pad: float) -> Array[Vector2i]:
	var out: Array[Vector2i] = []
	for axis in 2:
		var lo := (z0 if axis == 0 else x0) - pad - amp
		var hi := (z1 if axis == 0 else x1) + pad + amp
		var k0 := floori((lo - _phase[axis]) / spacing)
		var k1 := ceili((hi - _phase[axis]) / spacing)
		for k in range(k0, k1 + 1):
			var road := Vector2i(axis, k)
			# 사각형 구간에서 실제 중심선 범위로 한 번 더 거른다(3m 간격 표본)
			var ta := x0 if axis == 0 else z0
			var tb := x1 if axis == 0 else z1
			var a_lo := (z0 if axis == 0 else x0) - pad
			var a_hi := (z1 if axis == 0 else x1) + pad
			var t := ta - pad
			var hit := false
			while t <= tb + pad + 0.01:
				var c := center(road, t)
				if c >= a_lo - 3.0 and c <= a_hi + 3.0:
					hit = true
					break
				t += 3.0
			if hit:
				out.append(road)
	return out


## 가장 가까운 도로 {road, d}. 목록이 비면 d = INF.
func nearest(roads: Array[Vector2i], x: float, z: float) -> Dictionary:
	var best := INF
	var best_road := Vector2i(-1, 0)
	for r in roads:
		var d := distance(r, x, z)
		if d < best:
			best = d
			best_road = r
	return {"road": best_road, "d": best}
