## 월드 판 3의 섬 설계도(순수 계산): 해안선·산맥·강·도로를 섬 전체를 보고 한 번에 정한다.
## 청크는 이 설계도를 읽기만 하므로, 만든 뒤에는 여러 스레드가 같이 써도 된다. 같은 시드 = 항상 같은 섬.
##
## 순서: 지형 모양(잡음) → 앞바다의 작은 섬 자리(판 13부터) → 16m 격자로 섬 전체 높이 → 산의 샘에서 바다까지 강 → 해안 일주 도로와 산길.
## 강과 도로는 격자 위 최단 경로(비탈·물에 벌점)로 길을 찾고, 매끈하게 다듬은 뒤 높이를 정한다.
class_name IslandMap
extends RefCounted

const NO_WATER := -INF
## 길 여러 개의 높이를 섞는 거리(m). 도로가 땅에 영향을 주는 거리보다 조금 크게
const ROAD_BLEND_RANGE := 31.0
## 작은 섬이 바다 밑바닥을 끌어올리는 거리(가운데에서, m)
const ISLET_REACH := 420.0

var cfg: Dictionary
var seed_value: int
var sea: float
var center: Vector2
var radius: float
var cell: float
var n: int  ## 격자 한 변의 점 수
var origin: Vector2  ## 격자 (0, 0)의 월드 XZ
var grid := PackedFloat32Array()  ## 강을 파기 전 높이
var land := PackedFloat32Array()  ## 강을 판 뒤 높이(먼 풍경·지도용)
var rivers: PathIndex
var roads: PathIndex
var islets: Array[Dictionary] = []  ## 앞바다의 작은 섬 {center: Vector2, radius, dome}
var build_ms := 0.0

var _floor: float
var _shore_z: float
var _coast_amp: float
var _edge: float  # 지도 끝을 바다로 낮추는 폭
var _beach: float
var _mountain_h: float
var _mass_base: float  # 산이 있는 곳을 정하는 값: 바탕과 안쪽으로 갈수록 더하는 값
var _mass_in: float
var _hill_h: float
var _bank: float
var _valley: Vector2
var _coast_noise := FastNoiseLite.new()
var _mass_noise := FastNoiseLite.new()
var _ridge_noise := FastNoiseLite.new()
var _hill_noise := FastNoiseLite.new()

static var _shared: Dictionary = {}  # 시드 -> IslandMap
static var _shared_mutex := Mutex.new()


## 같은 시드의 섬은 한 번만 만든다(월드를 다시 열거나 시험할 때 다시 계산하지 않음).
static func shared(island_cfg: Dictionary, seed_v: int) -> IslandMap:
	_shared_mutex.lock()
	var key := hash([seed_v, island_cfg])
	var m: IslandMap = _shared.get(key)
	if m == null:
		m = IslandMap.new(island_cfg, seed_v)
		if _shared.size() >= 4:
			_shared.clear()
		_shared[key] = m
	_shared_mutex.unlock()
	return m


func _init(island_cfg: Dictionary, seed_v: int) -> void:
	var t0 := Time.get_ticks_usec()
	cfg = island_cfg
	seed_value = seed_v
	sea = float(cfg["sea_level"])
	center = Vector2(float(cfg["center"][0]), float(cfg["center"][1]))
	radius = float(cfg["radius"])
	cell = float(cfg["cell"])
	n = int(cfg["cells"]) + 1
	origin = center - Vector2.ONE * (n - 1) * cell * 0.5
	origin = (origin / cell).round() * cell
	_floor = float(cfg["sea_floor"])
	_shore_z = float(cfg["start_shore_z"])
	_coast_amp = float(cfg["coast_noise"])
	_edge = float(cfg["edge_sea"])
	_beach = float(cfg["beach_width"])
	_mountain_h = float(cfg["mountain_height"])
	_mass_base = float(cfg["mountain_mass"][1])
	_mass_in = float(cfg["mountain_mass"][2])
	_hill_h = float(cfg["hill_height"])
	var rc: Dictionary = cfg["rivers"]
	_bank = float(rc["bank"])
	_valley = Vector2(float(rc["valley"][0]), float(rc["valley"][1]))
	_set_noise(_coast_noise, 21, 0.0013, 4)
	_set_noise(_mass_noise, 22, float(cfg["mountain_mass"][0]), 2)
	_set_noise(_ridge_noise, 23, 0.0026, 4)
	_ridge_noise.fractal_type = FastNoiseLite.FRACTAL_RIDGED
	_set_noise(_hill_noise, 24, 0.0065, 3)
	grid.resize(n * n)
	for j in n:
		for i in n:
			grid[j * n + i] = shape(origin.x + i * cell, origin.y + j * cell)
	if cfg.has("islets"):
		_add_islets(cfg["islets"])
	var no_lines: Array[PathLine] = []
	rivers = PathIndex.new(no_lines, 1.0)
	rivers = PathIndex.new(IslandPaths.make_rivers(self), _valley.y + _max_half_width() + 1.0)
	roads = PathIndex.new(IslandPaths.make_roads(self), 48.0)
	build_ms = (Time.get_ticks_usec() - t0) / 1000.0


func _set_noise(f: FastNoiseLite, offset: int, freq: float, octaves: int) -> void:
	f.seed = seed_value + offset
	f.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	f.frequency = freq
	f.fractal_octaves = octaves


func _max_half_width() -> float:
	return float(cfg["rivers"]["half_width"][1])


## 해안에서 안쪽으로 들어온 거리(m, 바다 쪽은 음수). 시작점 둘레의 해안선은 언제나 남쪽 _shore_z 부근이다.
func inland(x: float, z: float) -> float:
	var c := _inland_start(x, z).x
	return c if islets.is_empty() else maxf(c, _in_islet(x, z)[0])


## 작은 섬의 자리: 본섬 해안에서 알맞게 떨어지고, 지도 안쪽이고, 서로 먼 바다. 같은 시드 = 같은 자리.
func _add_islets(c: Dictionary) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, "islets"])
	var found: Array[Dictionary] = []
	var half := (n - 1) * cell * 0.5 - float(c["edge"])
	for k in 3000:
		if found.size() >= int(c["count"]):
			break
		var p := center + Vector2(rng.randf_range(-half, half), rng.randf_range(-half, half))
		var r := rng.randf_range(float(c["radius"][0]), float(c["radius"][1]))
		var dome := rng.randf_range(float(c["dome"][0]), float(c["dome"][1]))
		if coarse(p.x, p.y) > sea - 4.0 or not found.all(func(o: Dictionary) -> bool: return (o["center"] as Vector2).distance_to(p) > float(c["gap"])):
			continue
		var off := from_shore(p) - r
		if off >= float(c["shore"][0]) and off <= float(c["shore"][1]):
			found.append({"center": p, "radius": r, "dome": dome})
	islets = found
	for o in islets:  # 섬 둘레의 격자만 다시 계산
		var lo := ((o["center"] as Vector2) - Vector2.ONE * ISLET_REACH - origin) / cell
		var hi := ((o["center"] as Vector2) + Vector2.ONE * ISLET_REACH - origin) / cell
		for j in range(maxi(int(lo.y), 0), mini(int(hi.y) + 2, n)):
			for i in range(maxi(int(lo.x), 0), mini(int(hi.x) + 2, n)):
				grid[j * n + i] = shape(origin.x + i * cell, origin.y + j * cell)


## 바다 위의 점에서 가장 가까운 땅까지의 대략 거리(m, 격자에서 32m 단위로 재어 봄). 땅 위면 0, 너무 멀면 900.
func from_shore(p: Vector2) -> float:
	if coarse(p.x, p.y) > sea:
		return 0.0
	for r in range(32, 900, 32):
		for k in 16:
			var q := p + Vector2.RIGHT.rotated(TAU * k / 16.0) * r
			if coarse(q.x, q.y) > sea:
				return r
	return 900.0


## 작은 섬의 해안에서 안쪽으로 들어온 거리(m)와 그 섬(없으면 {}). 해안선은 살짝 구불거린다.
func _in_islet(x: float, z: float) -> Array:
	var best := -INF
	var who := {}
	for o: Dictionary in islets:
		var c: Vector2 = o["center"]
		var dx := x - c.x
		var dz := z - c.y
		if absf(dx) < ISLET_REACH and absf(dz) < ISLET_REACH:
			var wave := _coast_noise.get_noise_2d(x * 9.0, z * 9.0) * 0.55
			var d := float(o["radius"]) * (1.0 + wave) - sqrt(dx * dx + dz * dz)
			if d > best:
				best = d
				who = o
	return [best, who]


## 이 점이 앞바다의 작은 섬(땅 위)이면 그 섬, 아니면 {}.
func islet_at(x: float, z: float) -> Dictionary:
	var e := _in_islet(x, z)
	return e[1] if e[0] > -12.0 else {}


## (해안에서 들어온 거리, 시작 구역이면 1 → 밖으로 갈수록 0).
func _inland_start(x: float, z: float) -> Vector2:
	var dx := x - center.x
	var dz := z - center.y
	var c := radius - sqrt(dx * dx + dz * dz) + _coast_noise.get_noise_2d(x, z) * _coast_amp * radius * 2.0
	if _edge > 0.0:
		c -= maxf(maxf(absf(dx), absf(dz)) - ((n - 1) * cell * 0.5 - _edge), 0.0) * 4.0
	var w := 1.0 - TerrainGen.smooth01((sqrt(x * x + z * z) - 260.0) / 260.0)
	if w > 0.0:
		c = lerpf(c, _shore_z - z + _coast_noise.get_noise_2d(x * 4.0, z * 4.0) * 40.0, w)
	return Vector2(c, w)


## 강·도로를 넣기 전 땅 높이.
func shape(x: float, z: float) -> float:
	var cs := _inland_start(x, z)
	var c := cs.x
	if c < 0.0 and not islets.is_empty():
		var e := _in_islet(x, z)
		if e[0] > c:
			c = e[0]
			if c > 0.0:
				return sea + minf(c * 0.13, 3.2) + float(e[1]["dome"]) * TerrainGen.smooth01((c - 14.0) / 34.0) + (_hill_noise.get_noise_2d(x * 2.0, z * 2.0) * 0.8 + 0.4) * TerrainGen.smooth01((c - 8.0) / 20.0)
	if c <= 0.0:
		return maxf(sea + c * 0.075, _floor)  # 바다 밑: 완만하게 깊어짐
	# 해변: 바다 높이에서 0m 높이까지 천천히 오름
	var h := lerpf(sea, 0.0, TerrainGen.smooth01(c / _beach) if c < _beach else 1.0)
	h += (_hill_noise.get_noise_2d(x, z) * 0.5 + 0.5) * _hill_h * (1.0 - 0.6 * cs.y) * TerrainGen.smooth01((c - _beach) / 220.0)
	var in_f := TerrainGen.smooth01((c - 330.0) / 420.0)
	if in_f > 0.0:
		var mass := TerrainGen.smooth01(_mass_noise.get_noise_2d(x, z) * 1.25 + _mass_base + in_f * _mass_in)
		var ridge := _ridge_noise.get_noise_2d(x, z) * 0.5 + 0.5
		h += in_f * mass * _mountain_h * (0.2 + 0.8 * ridge * ridge)
	return maxf(h, sea + 0.25)


## 격자에서 읽은 대략의 높이(강·도로 찾기, 지도, 먼 풍경).
func coarse(x: float, z: float) -> float:
	var fx := clampf((x - origin.x) / cell, 0.0, n - 1.001)
	var fz := clampf((z - origin.y) / cell, 0.0, n - 1.001)
	var i := int(fx)
	var j := int(fz)
	var k := j * n + i
	var a := lerpf(grid[k], grid[k + 1], fx - i)
	var b := lerpf(grid[k + n], grid[k + n + 1], fx - i)
	return lerpf(a, b, fz - j)


# ---------------------------------------------------------------- 강

## 땅 높이 h에 강을 판 높이. near = rivers.near(x, z). 물길 안은 강바닥, 물가 밖은 골짜기 비탈로 원래 땅에 이어진다.
func carve_rivers(h: float, near: Array) -> float:
	for e: Array in near:
		h = river_blend(h, rivers.lines[e[0]], e[1], e[2])
	return h


func river_blend(h: float, line: PathLine, d: float, t: float) -> float:
	var f := t / PathLine.STEP
	var i := mini(int(f), line.pts.size() - 2)
	var u := f - i
	var hw := lerpf(line.half_w[i], line.half_w[i + 1], u)
	var surf := lerpf(line.h[i], line.h[i + 1], u)
	if d < hw:
		var q := d / hw
		return minf(h, surf - lerpf(line.depth[i], line.depth[i + 1], u) * (1.0 - q * q))
	var top := surf + 0.7
	if d < hw + _bank:
		return minf(h, lerpf(surf, top, (d - hw) / _bank)) if h < top else lerpf(surf, top, (d - hw) / _bank)
	var fall := clampf(_valley.x + absf(h - top) * 1.25, _valley.x, _valley.y)
	return lerpf(top, h, TerrainGen.smooth01((d - hw - _bank) / fall))


## 물길 한가운데로 갈수록 1(그 밖은 0): 도로 비탈이 강을 메우지 못하게 다시 파낼 때 쓴다.
func river_core(line: PathLine, d: float, t: float) -> float:
	var f := t / PathLine.STEP
	var i := mini(int(f), line.pts.size() - 2)
	var hw := lerpf(line.half_w[i], line.half_w[i + 1], f - i)
	return 1.0 - TerrainGen.smooth01((d - hw) / _bank)


## 이 점의 강 수면 높이(강 폭 밖이면 NO_WATER). 바다는 넣지 않는다.
func river_surface(x: float, z: float) -> float:
	var out := NO_WATER
	for e: Array in rivers.near(x, z):
		var line: PathLine = rivers.lines[e[0]]
		var f: float = e[2] / PathLine.STEP
		var i := mini(int(f), line.pts.size() - 2)
		if e[1] <= lerpf(line.half_w[i], line.half_w[i + 1], f - i) + _bank * 0.5:
			out = maxf(out, lerpf(line.h[i], line.h[i + 1], f - i))
	return out


# ---------------------------------------------------------------- 도로

## 가까운 길들의 높이와 땅이 받치는 정도를 거리로 섞은 값 (높이, 받침). 갈림길에서도 매끈하게 이어진다.
## near = roads.near(x, z)(비어 있으면 안 됨). ROAD_BLEND_RANGE 밖의 길은 섞지 않는다(모두 밖이면 가장 가까운 길).
func road_blend(near: Array) -> Vector2:
	var sum := Vector2.ZERO
	var total := 0.0
	var closest: Array = near[0]
	for e: Array in near:
		if e[1] < closest[1]:
			closest = e
		var fade: float = 1.0 - pow(e[1] / ROAD_BLEND_RANGE, 2.0)
		if fade <= 0.0:
			continue
		var l: PathLine = roads.lines[e[0]]
		var w := fade * fade / pow(e[1] * e[1] + 0.25, 2.0)
		sum += Vector2(l.value_at(l.h, e[2]), l.value_at(l.ground, e[2])) * w
		total += w
	if total <= 0.0:
		var l: PathLine = roads.lines[closest[0]]
		return Vector2(l.value_at(l.h, closest[2]), l.value_at(l.ground, closest[2]))
	return sum / total
