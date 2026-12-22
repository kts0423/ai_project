## 섬 지도 그림(월드 판 3): 땅·바다·강·도로·마을과 모눈. 게임 안 지도 창과 새 게임 화면의 미리보기가 같이 쓴다.
## 바탕 그림은 작업 스레드에서 한 번만 그리고(섬 전체 격자), 선과 표시는 그 위에 벡터로 그린다.
class_name MapView
extends Control

## 바탕 그림: 섬 격자 한 칸(16m)을 이만큼의 화소로
const PX_PER_CELL := 2
## 모눈 한 칸(m)과 이름(A1 …)
const GRID_M := 416.0
const WATER_DEEP := Color(0.11, 0.21, 0.28)
const WATER_SHALLOW := Color(0.25, 0.42, 0.46)
const RIVER := Color(0.24, 0.42, 0.52)
const ROAD := Color(0.13, 0.12, 0.11)
const METRO := Color(0.97, 0.76, 0.22)
const TOWN := Color(0.95, 0.85, 0.55)

var gen: TerrainGen
var show_towns := true
## 표시들 [{pos(월드 XZ), color, size, yaw(있으면 화살표), label}]
var markers: Array = []
var _tex: ImageTexture
var _task := -1
var _image: Image  # 작업 스레드가 다 그리면 채워짐
var _job_gen: TerrainGen
var _towns: Array = []
var _facilities: Array = []
var _metro: MetroMap


func _init() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	clip_contents = true


## 다른 섬으로 바꾼다(그림은 뒤에서 그리고, 끝나면 나타남).
func set_gen(g: TerrainGen) -> void:
	if g == gen:
		return
	gen = g
	_tex = null
	_towns = []
	_facilities = []
	_metro = null
	if _task < 0 and g != null and g.island != null:
		_start_job()
	queue_redraw()


func is_drawn() -> bool:
	return _tex != null


func _start_job() -> void:
	_job_gen = gen
	_image = null
	_task = WorkerThreadPool.add_task(_paint_job, true, "island map")


func _paint_job() -> void:
	if show_towns:
		_job_gen.all_towns()  # 처음이면 여기서 계산해 둔다
		_job_gen.facilities()
		_job_gen.metro()
	_image = paint(_job_gen)


func _process(_delta: float) -> void:
	if _task >= 0 and WorkerThreadPool.is_task_completed(_task):
		_finish_job()


func _finish_job() -> void:
	WorkerThreadPool.wait_for_task_completion(_task)
	_task = -1
	if _job_gen != gen:
		if gen != null and gen.island != null:
			_start_job()
		return
	_tex = ImageTexture.create_from_image(_image)
	if show_towns:
		_towns = gen.all_towns()
		_facilities = gen.facilities()
		_metro = gen.metro()
	queue_redraw()


func _exit_tree() -> void:
	if _task >= 0:
		WorkerThreadPool.wait_for_task_completion(_task)
		_task = -1


## 기다렸다가 바로 완성한다(시험·캡처용).
func finish_now() -> void:
	while _task >= 0:
		_finish_job()


# ---------------------------------------------------------------- 좌표

func world_rect() -> Rect2:
	var isl := gen.island
	var half := isl.cell * 0.5
	return Rect2(isl.origin - Vector2(half, half), Vector2.ONE * isl.n * isl.cell)


func to_map(p: Vector2) -> Vector2:
	var r := world_rect()
	return (p - r.position) / r.size * size


## 모눈 칸 이름: 서→동 A, B, …, 북→남 1, 2, …
func cell_name(p: Vector2) -> String:
	var c := ((p - world_rect().position) / GRID_M).floor()
	var cols := ceili(world_rect().size.x / GRID_M)
	if c.x < 0 or c.y < 0 or c.x >= cols or c.y >= cols:
		return "-"
	return "%s%d" % [String.chr(65 + int(c.x)), int(c.y) + 1]


# ---------------------------------------------------------------- 그리기

## 땅·바다 바탕 그림(순수 계산). 북서쪽에서 빛이 드는 음영.
static func paint(g: TerrainGen) -> Image:
	var isl := g.island
	var side := isl.n * PX_PER_CELL
	var data := PackedByteArray()
	data.resize(side * side * 3)
	var step := isl.cell / PX_PER_CELL
	var start := isl.origin - Vector2.ONE * (isl.cell - step) * 0.5
	var k := 0
	for j in side:
		var z := start.y + j * step
		for i in side:
			var x := start.x + i * step
			var h := isl.coarse(x, z)
			var c: Color
			if h < isl.sea:
				c = WATER_SHALLOW.lerp(WATER_DEEP, clampf((isl.sea - h) / 9.0, 0.0, 1.0))
			else:
				c = g.base_color(x, z)
				var light := (h - isl.coarse(x - 10.0, z - 10.0)) * 0.055
				c = c.lightened(clampf(light, 0.0, 0.35)) if light > 0.0 else c.darkened(clampf(-light, 0.0, 0.5))
			data[k] = int(clampf(c.r, 0.0, 1.0) * 255.0)
			data[k + 1] = int(clampf(c.g, 0.0, 1.0) * 255.0)
			data[k + 2] = int(clampf(c.b, 0.0, 1.0) * 255.0)
			k += 3
	return Image.create_from_data(side, side, false, Image.FORMAT_RGB8, data)


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), WATER_DEEP)
	if gen == null or gen.island == null:
		return
	if _tex == null:
		_text(size * 0.5 + Vector2(-60, 0), L.t("지도를 그리는 중…"), Color(0.8, 0.85, 0.88))
		return
	draw_texture_rect(_tex, Rect2(Vector2.ZERO, size), false)
	var scale_px := size.x / world_rect().size.x
	for l in gen.island.rivers.lines:
		_line(l, RIVER, maxf(9.0 * scale_px, 1.6))
	for l in gen.island.roads.lines:
		_line(l, ROAD, maxf(9.0 * scale_px, 1.8))
	if _metro != null:  # 지하철: 어두운 띠 위의 노란 점선
		_line(_metro.line, Color(0, 0, 0, 0.45), 4.0)
		_dashes(_metro.line, METRO)
	_draw_grid()
	for t: Dictionary in _towns:
		var c := to_map((t["bbox"] as Rect2).get_center())
		draw_rect(Rect2(c - Vector2(4, 4), Vector2(8, 8)), Color(0, 0, 0, 0.7))
		draw_rect(Rect2(c - Vector2(3, 3), Vector2(6, 6)), TOWN)
		if size.x > 420.0:
			_text(c + Vector2(8, 5), L.t("마을"), TOWN, 13)
	for s: Dictionary in _metro.stations if _metro != null else []:
		var c := to_map(s["center"])
		draw_circle(c, 5.5, Color(0, 0, 0, 0.8))
		draw_circle(c, 4.2, METRO)
		draw_circle(c, 2.0, Color(0.1, 0.1, 0.1))
	for f: Dictionary in _facilities:
		var c := to_map(f["center"])
		var col := Color.from_string(str(f["def"]["color"]), Color.ORANGE_RED)
		for e: Array in [[7.5, Color(0, 0, 0, 0.75)], [6.0, col]]:  # 마을보다 큰 마름모
			var r: float = e[0]
			draw_colored_polygon(PackedVector2Array([c + Vector2(0, -r), c + Vector2(r, 0), c + Vector2(0, r), c + Vector2(-r, 0)]), e[1])
		if size.x > 420.0:
			_text(c + Vector2(10, 5), L.t(f["name"]), col.lightened(0.25), 13)
	for m: Dictionary in markers:
		_marker(m)


func _line(l: PathLine, c: Color, width: float) -> void:
	var pts := PackedVector2Array()
	for i in range(0, l.pts.size(), 3):
		pts.append(to_map(l.pts[i]))
	pts.append(to_map(l.pts[l.pts.size() - 1]))
	draw_polyline(pts, c, width, true)


func _dashes(l: PathLine, c: Color) -> void:
	var t := 0.0
	while t < l.length():
		draw_line(to_map(l.point(t)), to_map(l.point(minf(t + 28.0, l.length()))), c, 2.0, true)
		t += 48.0


func _draw_grid() -> void:
	var r := world_rect()
	var cells := ceili(r.size.x / GRID_M)
	var c := Color(0, 0, 0, 0.16)
	for i in range(1, cells):
		var a := i * GRID_M / r.size.x * size.x
		draw_line(Vector2(a, 0), Vector2(a, size.y), c, 1.0)
		draw_line(Vector2(0, a), Vector2(size.x, a), c, 1.0)
	if size.x < 420.0:
		return
	for j in cells:
		for i in cells:
			_text(Vector2(i, j) * GRID_M / r.size.x * size.x + Vector2(5, 15), "%s%d" % [String.chr(65 + i), j + 1], Color(1, 1, 1, 0.45), 12)


func _marker(m: Dictionary) -> void:
	var p := to_map(m["pos"])
	var s := float(m.get("size", 5.0))
	if m.has("yaw"):
		# 화살표: 북쪽(-Z)이 위. 플레이어 회전(Y축, 반시계)을 그대로 쓴다
		var f := Vector2(-sin(m["yaw"]), -cos(m["yaw"]))
		var side := f.orthogonal()
		var tri := PackedVector2Array([p + f * s * 1.6, p - f * s + side * s, p - f * s * 0.4, p - f * s - side * s])
		draw_colored_polygon(tri, m["color"])
		tri.append(tri[0])
		draw_polyline(tri, Color.BLACK, 1.5, true)
	else:
		draw_circle(p, s + 1.0, Color(0, 0, 0, 0.75))
		draw_circle(p, s, m["color"])
	if m.has("label"):
		_text(p + Vector2(s + 5, 5), m["label"], m["color"], 13)


func _text(at: Vector2, text: String, c: Color, px := 15) -> void:
	var f := get_theme_default_font()
	draw_string_outline(f, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, 4, Color(0, 0, 0, c.a * 0.8))
	draw_string(f, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, c)
