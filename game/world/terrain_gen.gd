## 지형 생성 규칙(순수 계산, 스레드에서 호출 가능). 같은 시드면 항상 같은 지형이 나온다.
class_name TerrainGen
extends RefCounted

var cfg: Dictionary
var seed_value: int
var chunk_size: float
var resolution: int
var _height_noise := FastNoiseLite.new()
var _detail_noise := FastNoiseLite.new()
var _biome_noise := FastNoiseLite.new()
var _ridge_noise := FastNoiseLite.new()
var _biome_colors: Dictionary = {}
## 건물 부지(청크마다 0~1개). 여러 스레드가 읽으므로 캐시는 뮤텍스로 보호한다.
var bcfg: Dictionary
var _site_cache: Dictionary = {}
var _site_mutex := Mutex.new()
var _pad_color := Color("5a5040")


func _init(terrain_cfg: Dictionary, buildings_cfg: Dictionary = {}) -> void:
	cfg = terrain_cfg
	bcfg = buildings_cfg if not buildings_cfg.is_empty() else DataFiles.load_dict("res://data/buildings.json")
	seed_value = int(cfg["seed"])
	chunk_size = float(cfg["chunk_size"])
	resolution = int(cfg["resolution"])
	_height_noise.seed = seed_value
	_height_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_height_noise.frequency = float(cfg["base_frequency"])
	_height_noise.fractal_octaves = 4
	_detail_noise.seed = seed_value + 1
	_detail_noise.frequency = float(cfg["detail_frequency"])
	_biome_noise.seed = seed_value + 2
	_biome_noise.frequency = 0.0025
	_ridge_noise.seed = seed_value + 3
	_ridge_noise.frequency = 0.002
	for b: String in cfg["biomes"]:
		_biome_colors[b] = Color.from_string(str(cfg["biomes"][b]["color"]), Color.GRAY)


## 지면 높이(m). 원점 주변은 시작 지역이라 평평하고, 건물 부지는 평평하게 깎는다.
func height(x: float, z: float) -> float:
	return _height_with_site(x, z, site_for_chunk(floori(x / chunk_size), floori(z / chunk_size)))


## s = (x, z)가 속한 청크의 부지(이미 알고 있을 때 잠금 없이 계산).
func _height_with_site(x: float, z: float, s: Dictionary) -> float:
	var h := natural_height(x, z)
	if s.is_empty():
		return h
	var d := _site_distance(s, x, z)
	var m := float(bcfg["pad_margin"])
	var f := float(bcfg["pad_falloff"])
	if d <= m:
		return s["pad_h"]
	if d >= m + f:
		return h
	var t := (d - m) / f
	t = t * t * (3.0 - 2.0 * t)
	return lerpf(s["pad_h"], h, t)


## 건물 사각형 바깥까지의 수평 거리(안쪽이면 0).
func _site_distance(s: Dictionary, x: float, z: float) -> float:
	var c: Vector2 = s["center"]
	var half: Vector2 = s["half"]
	var dx := maxf(absf(x - c.x) - half.x, 0.0)
	var dz := maxf(absf(z - c.y) - half.y, 0.0)
	return Vector2(dx, dz).length()


## 건물 부지를 고려하지 않은 원래 지형 높이.
func natural_height(x: float, z: float) -> float:
	var hills := clampf(_ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3, 0.0, 1.0)
	var h := _height_noise.get_noise_2d(x, z) * float(cfg["height_amplitude"]) * (0.35 + hills)
	h += _detail_noise.get_noise_2d(x, z) * float(cfg["detail_amplitude"])
	var d := Vector2(x, z).length()
	var flat_r := float(cfg["flat_radius"])
	var blend := float(cfg["flat_blend"])
	var t := clampf((d - flat_r) / blend, 0.0, 1.0)
	t = t * t * (3.0 - 2.0 * t)
	return lerpf(0.0, h, t)


func biome(x: float, z: float) -> String:
	var hills := _ridge_noise.get_noise_2d(x, z) * 1.5 + 0.3
	if hills > 0.75:
		return "hills"
	return "forest" if _biome_noise.get_noise_2d(x, z) > 0.05 else "plains"


func biome_name(id: String) -> String:
	return str(cfg["biomes"][id]["name"])


## 경사(높이 변화량/거리). 0 = 평지.
func slope(x: float, z: float) -> float:
	var e := 1.0
	var dx := height(x + e, z) - height(x - e, z)
	var dz := height(x, z + e) - height(x, z - e)
	return Vector2(dx, dz).length() / (2.0 * e)


## 청크의 건물 부지. 없으면 빈 Dictionary.
## {type, center(월드 XZ), half(회전 반영 반크기), yaw, pad_h, seed, origin(청크 기준 위치)}
func site_for_chunk(cx: int, cz: int) -> Dictionary:
	var key := Vector2i(cx, cz)
	_site_mutex.lock()
	var cached: Variant = _site_cache.get(key)
	_site_mutex.unlock()
	if cached != null:
		return cached
	var s := _compute_site(cx, cz)
	_site_mutex.lock()
	if _site_cache.size() > 8192:
		_site_cache.clear()
	_site_cache[key] = s
	_site_mutex.unlock()
	return s


func _compute_site(cx: int, cz: int) -> Dictionary:
	if bcfg.is_empty():
		return {}
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, cx, cz, "site"])
	var origin := chunk_origin(cx, cz)
	var start: Dictionary = bcfg.get("start_site", {})
	var forced := not start.is_empty() and int(start["chunk"][0]) == cx and int(start["chunk"][1]) == cz
	var type := ""
	var b := biome(origin.x + chunk_size * 0.5, origin.z + chunk_size * 0.5)
	if forced:
		type = str(start["type"])
	else:
		var roll := rng.randf()
		if roll >= float(bcfg["chance_by_biome"].get(b, 0.0)):
			return {}
		var weights: Dictionary = bcfg["types_by_biome"].get(b, {})
		var total := 0.0
		for t: String in weights:
			total += float(weights[t])
		var pick := rng.randf() * total
		for t: String in weights:
			pick -= float(weights[t])
			if pick <= 0.0:
				type = t
				break
		if type.is_empty():
			return {}
	var tcfg: Dictionary = bcfg["types"][type]
	var quarter := int(start.get("yaw_quarter", 0)) if forced else rng.randi_range(0, 3)
	var half := Vector2(float(tcfg["size"][0]), float(tcfg["size"][1])) * 0.5
	if quarter % 2 == 1:
		half = Vector2(half.y, half.x)
	var reach := float(bcfg["pad_margin"]) + float(bcfg["pad_falloff"]) + 1.0
	var center: Vector2
	if forced:
		center = Vector2(float(start["center"][0]), float(start["center"][1]))
	else:
		var lx := rng.randf_range(half.x + reach, chunk_size - half.x - reach)
		var lz := rng.randf_range(half.y + reach, chunk_size - half.y - reach)
		center = Vector2(origin.x + lx, origin.z + lz)
	# 너무 가파른 곳이면 짓지 않는다(깎는 높이가 커지면 절벽처럼 보임)
	var pad_h := natural_height(center.x, center.y)
	var lo := pad_h
	var hi := pad_h
	for sx: float in [-1.0, 1.0]:
		for sz: float in [-1.0, 1.0]:
			var hh := natural_height(center.x + sx * half.x, center.y + sz * half.y)
			lo = minf(lo, hh)
			hi = maxf(hi, hh)
	if not forced and hi - lo > float(bcfg["max_pad_range"]):
		return {}
	return {
		"type": type, "cx": cx, "cz": cz,
		"center": center, "half": half, "yaw": quarter * PI * 0.5,
		"pad_h": pad_h, "seed": rng.randi(),
		"origin": Vector3(center.x - origin.x, pad_h, center.y - origin.z),
	}


func chunk_origin(cx: int, cz: int) -> Vector3:
	return Vector3(cx * chunk_size, 0.0, cz * chunk_size)


func chunk_of(pos: Vector3) -> Vector2i:
	return Vector2i(floori(pos.x / chunk_size), floori(pos.z / chunk_size))


## 청크 데이터 생성: 각진(flat-shaded) 메시용 삼각형 정점·색, 충돌 면, 자원 배치.
## 모든 좌표는 청크 원점 기준 지역 좌표.
func build_chunk(cx: int, cz: int) -> Dictionary:
	var origin := chunk_origin(cx, cz)
	var n := resolution
	var cell := chunk_size / n
	var site := site_for_chunk(cx, cz)
	# 경계 여유(m칸)까지 포함한 높이 격자를 한 번만 계산해 메시와 길찾기 면에 같이 쓴다.
	var m := NAV_MARGIN_CELLS
	var gw := n + 2 * m + 1
	var grid := PackedFloat32Array()
	grid.resize(gw * gw)
	for j in gw:
		for i in gw:
			var x := origin.x + (i - m) * cell
			var z := origin.z + (j - m) * cell
			var inside := i >= m and i <= n + m and j >= m and j <= n + m
			grid[j * gw + i] = _height_with_site(x, z, site) if inside else height(x, z)
	var hs := PackedFloat32Array()
	hs.resize((n + 1) * (n + 1))
	for j in n + 1:
		for i in n + 1:
			hs[j * (n + 1) + i] = grid[(j + m) * gw + (i + m)]
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	verts.resize(n * n * 6)
	normals.resize(n * n * 6)
	colors.resize(n * n * 6)
	var k := 0
	for j in n:
		for i in n:
			var p00 := Vector3(i * cell, hs[j * (n + 1) + i], j * cell)
			var p10 := Vector3((i + 1) * cell, hs[j * (n + 1) + i + 1], j * cell)
			var p01 := Vector3(i * cell, hs[(j + 1) * (n + 1) + i], (j + 1) * cell)
			var p11 := Vector3((i + 1) * cell, hs[(j + 1) * (n + 1) + i + 1], (j + 1) * cell)
			for tri: Array in [[p00, p10, p11], [p00, p11, p01]]:
				var a: Vector3 = tri[0]
				var b: Vector3 = tri[1]
				var c: Vector3 = tri[2]
				# Godot 앞면은 시계 방향. (p00, p10, p11)은 위에서 볼 때 시계 방향이다.
				var nrm := (c - a).cross(b - a).normalized()
				var center := (a + b + c) / 3.0
				var col := _ground_color(origin.x + center.x, origin.z + center.z, center.y, nrm)
				if not site.is_empty() and _site_distance(site, origin.x + center.x, origin.z + center.z) < float(bcfg["pad_margin"]) + 0.5:
					col = _pad_color
				for v: Vector3 in [a, b, c]:
					verts[k] = v
					normals[k] = nrm
					colors[k] = col
					k += 1
	var building := {}
	if not site.is_empty():
		building = BuildingGen.build(site, bcfg["types"][site["type"]], "c%d_%d_box" % [cx, cz])
	return {
		"cx": cx, "cz": cz,
		"verts": verts, "normals": normals, "colors": colors,
		"nav_faces": _nav_faces_from_grid(grid, gw, cell, m),
		"objects": _place_objects(cx, cz, site),
		"building": building,
	}


const NAV_MARGIN_CELLS := 3


## 길찾기 굽기용 면: 청크보다 m칸 넓게 만들어 경계에서 길이 끊기지 않게 한다.
func _nav_faces_from_grid(grid: PackedFloat32Array, gw: int, cell: float, m: int) -> PackedVector3Array:
	var faces := PackedVector3Array()
	faces.resize((gw - 1) * (gw - 1) * 6)
	var k := 0
	for j in gw - 1:
		for i in gw - 1:
			var x0 := (i - m) * cell
			var z0 := (j - m) * cell
			var p00 := Vector3(x0, grid[j * gw + i], z0)
			var p10 := Vector3(x0 + cell, grid[j * gw + i + 1], z0)
			var p01 := Vector3(x0, grid[(j + 1) * gw + i], z0 + cell)
			var p11 := Vector3(x0 + cell, grid[(j + 1) * gw + i + 1], z0 + cell)
			faces[k] = p00
			faces[k + 1] = p10
			faces[k + 2] = p11
			faces[k + 3] = p00
			faces[k + 4] = p11
			faces[k + 5] = p01
			k += 6
	return faces


func _ground_color(x: float, z: float, y: float, nrm: Vector3) -> Color:
	var c: Color = _biome_colors[biome(x, z)]
	if nrm.y < 0.8:
		c = c.lerp(Color("595048"), 0.6)
	# 높이와 작은 잡음으로 약간의 명암
	var v := 1.0 + clampf(y / 40.0, -0.15, 0.15) + _detail_noise.get_noise_2d(x * 3.1, z * 3.1) * 0.05
	return Color(c.r * v, c.g * v, c.b * v)


## 바이옴 밀도에 따라 자원 배치. id는 청크 좌표와 순번으로 고정(저장 키).
func _place_objects(cx: int, cz: int, site: Dictionary = {}) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed_value, cx, cz])
	var origin := chunk_origin(cx, cz)
	var center_biome := biome(origin.x + chunk_size * 0.5, origin.z + chunk_size * 0.5)
	var dens: Dictionary = cfg["biomes"][center_biome]["density"]
	var out: Array = []
	var max_slope := float(cfg["max_slope_for_objects"])
	var idx := 0
	for kind: String in ["tree", "rock", "bush", "scrap"]:
		var count := int(dens.get(kind, 0))
		for t in count:
			var lx := rng.randf_range(1.0, chunk_size - 1.0)
			var lz := rng.randf_range(1.0, chunk_size - 1.0)
			var wx := origin.x + lx
			var wz := origin.z + lz
			idx += 1
			if Vector2(wx, wz).length() < float(cfg["flat_radius"]) * 0.6:
				continue  # 시작 지점 근처는 비워 둔다
			if slope(wx, wz) > max_slope:
				continue
			if not site.is_empty() and _site_distance(site, wx, wz) < float(bcfg["pad_margin"]) + 2.0:
				continue  # 건물 주변은 비워 둔다
			# 섞인 바이옴 경계에서는 그 위치의 바이옴 밀도로 한 번 더 거른다
			var local_b := biome(wx, wz)
			if local_b != center_biome:
				var ld := float(cfg["biomes"][local_b]["density"].get(kind, 0))
				if rng.randf() * maxf(1.0, count) > ld:
					continue
			out.append({
				"id": "c%d_%d_%s%d" % [cx, cz, kind, idx],
				"kind": kind,
				"pos": Vector3(lx, height(wx, wz) - 0.05, lz),
				"yaw": rng.randf() * TAU,
				"scale": rng.randf_range(0.85, 1.25),
			})
	return out
