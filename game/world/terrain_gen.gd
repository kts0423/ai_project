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


func _init(terrain_cfg: Dictionary) -> void:
	cfg = terrain_cfg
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


## 지면 높이(m). 원점 주변은 시작 지역이라 평평하게 만든다.
func height(x: float, z: float) -> float:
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
	var hs := PackedFloat32Array()
	hs.resize((n + 1) * (n + 1))
	for j in n + 1:
		for i in n + 1:
			hs[j * (n + 1) + i] = height(origin.x + i * cell, origin.z + j * cell)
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
				for v: Vector3 in [a, b, c]:
					verts[k] = v
					normals[k] = nrm
					colors[k] = col
					k += 1
	return {
		"cx": cx, "cz": cz,
		"verts": verts, "normals": normals, "colors": colors,
		"nav_faces": _nav_faces(origin, cell, NAV_MARGIN_CELLS),
		"objects": _place_objects(cx, cz),
	}


const NAV_MARGIN_CELLS := 3


## 길찾기 굽기용 면: 청크보다 margin칸 넓게 만들어 경계에서 길이 끊기지 않게 한다.
func _nav_faces(origin: Vector3, cell: float, m: int) -> PackedVector3Array:
	var n := resolution
	var faces := PackedVector3Array()
	for j in range(-m, n + m):
		for i in range(-m, n + m):
			var p00 := Vector3(i * cell, height(origin.x + i * cell, origin.z + j * cell), j * cell)
			var p10 := Vector3((i + 1) * cell, height(origin.x + (i + 1) * cell, origin.z + j * cell), j * cell)
			var p01 := Vector3(i * cell, height(origin.x + i * cell, origin.z + (j + 1) * cell), (j + 1) * cell)
			var p11 := Vector3((i + 1) * cell, height(origin.x + (i + 1) * cell, origin.z + (j + 1) * cell), (j + 1) * cell)
			faces.append_array([p00, p10, p11, p00, p11, p01])
	return faces


func _ground_color(x: float, z: float, y: float, nrm: Vector3) -> Color:
	var c: Color = _biome_colors[biome(x, z)]
	if nrm.y < 0.8:
		c = c.lerp(Color("595048"), 0.6)
	# 높이와 작은 잡음으로 약간의 명암
	var v := 1.0 + clampf(y / 40.0, -0.15, 0.15) + _detail_noise.get_noise_2d(x * 3.1, z * 3.1) * 0.05
	return Color(c.r * v, c.g * v, c.b * v)


## 바이옴 밀도에 따라 자원 배치. id는 청크 좌표와 순번으로 고정(저장 키).
func _place_objects(cx: int, cz: int) -> Array:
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
