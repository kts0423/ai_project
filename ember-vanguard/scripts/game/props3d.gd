class_name Props3D
extends RefCounted
## 지역별 배경 소품(나무·바위·선인장·얼음 결정·용암 바위·공허 수정 등)을 코드로 만든 로우폴리 메시. 종류별로 한 번만 만든다.

const MB = preload("res://scripts/game/mesh_builder.gd")

static var _cache := {}


static func mesh(kind: String) -> ArrayMesh:
	if _cache.has(kind):
		return _cache[kind]
	var b := MeshBuilder.new()
	match kind:
		"tree_round", "tree_round2":
			var leaf_a := "#4fae4a" if kind == "tree_round" else "#78bf3e"
			var leaf_b := "#3d9440" if kind == "tree_round" else "#5fa834"
			b.tube(Vector3(0, 0, 0), Vector3(0, 1.0, 0), 0.17, 0.11, MB.c("#8a5a34"), 8)
			b.tube(Vector3(0, 0.75, 0), Vector3(0.28, 1.05, 0.1), 0.07, 0.04, MB.c("#8a5a34"), 6)
			b.sphere(Vector3(0, 1.55, 0), Vector3(0.78, 0.7, 0.78), MB.c(leaf_a), 12, 8)
			b.sphere(Vector3(0.42, 1.22, 0.3), Vector3(0.5, 0.45, 0.5), MB.c(leaf_b), 10, 7)
			b.sphere(Vector3(-0.4, 1.28, -0.22), Vector3(0.55, 0.48, 0.55), MB.c(leaf_b), 10, 7)
			b.sphere(Vector3(0.12, 1.95, 0.1), Vector3(0.45, 0.38, 0.45), MB.c(leaf_a), 10, 6)
			if kind == "tree_round":
				for p in [Vector3(0.55, 1.6, 0.45), Vector3(-0.3, 1.75, 0.6), Vector3(0.2, 1.25, 0.72)]:
					b.sphere(p, Vector3(0.07, 0.07, 0.07), MB.c("#ff5a4a", MB.NOLINE), 6, 4)
		"bush":
			b.sphere(Vector3(0, 0.3, 0), Vector3(0.5, 0.36, 0.45), MB.c("#3f9e45"), 10, 6)
			b.sphere(Vector3(0.35, 0.24, 0.18), Vector3(0.33, 0.27, 0.32), MB.c("#56b84a"), 9, 6)
			b.sphere(Vector3(-0.32, 0.22, 0.12), Vector3(0.3, 0.24, 0.3), MB.c("#56b84a"), 9, 6)
			for p in [Vector3(0.2, 0.55, 0.3), Vector3(-0.15, 0.5, 0.4), Vector3(0.45, 0.35, 0.42)]:
				b.sphere(p, Vector3(0.06, 0.06, 0.06), MB.c("#ffe066", MB.NOLINE), 6, 4)
		"flowers":
			var cols := ["#ff7aa8", "#ffe066", "#ffffff", "#b48cff", "#ff8a4a"]
			for i in 7:
				var a := i * 2.4
				var r := 0.12 + 0.28 * fmod(i * 0.37, 1.0)
				var p := Vector3(cos(a) * r, 0, sin(a) * r)
				var h := 0.18 + 0.1 * fmod(i * 0.53, 1.0)
				b.tube(p, p + Vector3(0, h, 0), 0.012, 0.01, MB.c("#3f8a3a", MB.NOLINE), 4, false)
				b.sphere(p + Vector3(0, h + 0.03, 0), Vector3(0.06, 0.035, 0.06), MB.c(cols[i % cols.size()], MB.NOLINE), 7, 4)
				b.sphere(p + Vector3(0, h + 0.05, 0), Vector3(0.022, 0.02, 0.022), MB.c("#ffd23a", MB.NOLINE), 5, 3)
		"grass":
			for i in 6:
				var a := i * 1.9
				var p := Vector3(cos(a) * 0.1, 0, sin(a) * 0.1)
				var tip := p + Vector3(cos(a) * 0.12, 0.28 + 0.12 * fmod(i * 0.61, 1.0), sin(a) * 0.12)
				b.tube(p, tip, 0.035, 0.0, MB.c("#5cb84a" if i % 2 == 0 else "#7acc52", MB.NOLINE), 4, false)
		"rock", "rock_snow", "rock_dark", "rock_sand":
			var base := {"rock": "#9aa0ad", "rock_snow": "#a8b4c8", "rock_dark": "#4a3a40", "rock_sand": "#d09a5a"}[kind] as String
			var top := {"rock": "#b8bcc6", "rock_snow": "#ffffff", "rock_dark": "#5e4a50", "rock_sand": "#e8b878"}[kind] as String
			b.sphere(Vector3(0, 0.26, 0), Vector3(0.55, 0.42, 0.45), MB.c(base), 7, 5, Basis(Vector3.UP, 0.4))
			b.sphere(Vector3(0.38, 0.16, 0.22), Vector3(0.3, 0.24, 0.28), MB.c(base), 6, 4)
			b.sphere(Vector3(-0.05, 0.5, 0.0), Vector3(0.4, 0.16, 0.32), MB.c(top), 7, 4, Basis(Vector3.UP, 0.4), 0.0, 1.6)
			if kind == "rock_dark":
				b.box(Vector3(0.1, 0.4, 0.38), Vector3(0.18, 0.025, 0.02), MB.c("#ff7a1a", MB.EMIT_HI), Basis(Vector3(0, 0, 1), 0.5))
				b.box(Vector3(-0.2, 0.3, 0.36), Vector3(0.12, 0.022, 0.02), MB.c("#ffb020", MB.EMIT_HI), Basis(Vector3(0, 0, 1), -0.7))
		"pine", "pine_snow":
			b.tube(Vector3(0, 0, 0), Vector3(0, 0.6, 0), 0.13, 0.1, MB.c("#6a4630"), 7)
			var g := MB.c("#2f7a52")
			var g2 := MB.c("#3a9060")
			for i in 3:
				var y := 0.45 + i * 0.55
				var r := 0.85 - i * 0.22
				b.lathe([Vector2(0.0, y + 0.85 - i * 0.1), Vector2(r * 0.35, y + 0.5), Vector2(r, y + 0.04), Vector2(r * 0.9, y), Vector2(0.0, y + 0.02)],
					Vector3.ZERO, g if i % 2 == 0 else g2, 9)
				if kind == "pine_snow":
					b.lathe([Vector2(0.0, y + 0.87 - i * 0.1), Vector2(r * 0.3, y + 0.6), Vector2(r * 0.62, y + 0.32), Vector2(r * 0.5, y + 0.28), Vector2(0.0, y + 0.5)],
						Vector3(0, 0.015, 0), MB.c("#f4f8ff"), 9)
		"cactus":
			var cg := MB.c("#4aa85a")
			b.lathe([Vector2(0, 1.5), Vector2(0.14, 1.46), Vector2(0.22, 1.3), Vector2(0.24, 0.6), Vector2(0.26, 0.0), Vector2(0, 0.0)], Vector3.ZERO, cg, 10)
			b.tube(Vector3(0.18, 0.7, 0), Vector3(0.48, 0.72, 0), 0.11, 0.11, cg, 8)
			b.tube(Vector3(0.48, 0.7, 0), Vector3(0.5, 1.1, 0), 0.11, 0.09, cg, 8)
			b.sphere(Vector3(0.5, 1.1, 0), Vector3(0.09, 0.09, 0.09), cg, 8, 5)
			b.tube(Vector3(-0.18, 0.5, 0), Vector3(-0.42, 0.52, 0.05), 0.09, 0.09, cg, 8)
			b.tube(Vector3(-0.42, 0.5, 0.05), Vector3(-0.44, 0.82, 0.05), 0.09, 0.075, cg, 8)
			b.sphere(Vector3(-0.44, 0.82, 0.05), Vector3(0.075, 0.075, 0.075), cg, 8, 5)
			b.sphere(Vector3(0, 1.5, 0), Vector3(0.1, 0.08, 0.1), MB.c("#ff6a8a", MB.NOLINE), 8, 5)
		"mesa":
			b.lathe([Vector2(0, 1.3), Vector2(0.75, 1.3), Vector2(0.85, 1.2), Vector2(0.95, 0.5), Vector2(1.1, 0.0), Vector2(0, 0.0)], Vector3.ZERO, MB.c("#d88a4a"), 9)
			b.torus(Vector3(0, 0.75, 0), 0.92, 0.05, MB.c("#b86a3a"), 12, 4)
			b.torus(Vector3(0, 0.35, 0), 1.02, 0.05, MB.c("#b86a3a"), 12, 4)
		"bones":
			var bw := MB.c("#f4ecd8")
			b.tube(Vector3(-0.3, 0.05, 0), Vector3(0.3, 0.05, 0.1), 0.04, 0.04, bw, 6)
			for e in [Vector3(-0.3, 0.05, 0), Vector3(0.3, 0.05, 0.1)]:
				b.sphere(e + Vector3(0, 0, 0.05), Vector3(0.06, 0.06, 0.06), bw, 6, 4)
				b.sphere(e - Vector3(0, 0, 0.05), Vector3(0.06, 0.06, 0.06), bw, 6, 4)
			b.sphere(Vector3(0.1, 0.12, -0.25), Vector3(0.16, 0.13, 0.14), bw, 9, 6)
			b.sphere(Vector3(0.2, 0.1, -0.2), Vector3(0.035, 0.04, 0.035), MB.c("#3a2a24", MB.NOLINE), 5, 3)
		"ice":
			var ic := MB.c("#9fe0ff", 0.55)
			for sp in [[Vector3.ZERO, 1.2, 0.0], [Vector3(0.3, 0, 0.15), 0.8, 0.35], [Vector3(-0.28, 0, 0.05), 0.7, -0.4]]:
				var rot := Basis(Vector3(0, 0, 1), sp[2]) as Basis
				b.lathe([Vector2(0, sp[1]), Vector2(0.16, sp[1] * 0.78), Vector2(0.16, 0.08), Vector2(0, 0.0)], sp[0], ic, 5, rot)
		"burnt_tree":
			var bt := MB.c("#3a2a2a")
			b.tube(Vector3(0, 0, 0), Vector3(0.05, 1.5, 0), 0.16, 0.06, bt, 7)
			b.tube(Vector3(0.02, 0.8, 0), Vector3(0.45, 1.25, 0.1), 0.07, 0.02, bt, 6)
			b.tube(Vector3(0.03, 1.05, 0), Vector3(-0.38, 1.45, -0.1), 0.06, 0.02, bt, 6)
			b.box(Vector3(0.0, 0.5, 0.15), Vector3(0.02, 0.18, 0.01), MB.c("#ff7a1a", MB.EMIT_HI))
		"lava_pool":
			b.lathe([Vector2(0, 0.03), Vector2(0.9, 0.03), Vector2(0.95, 0.0), Vector2(0, 0.0)], Vector3.ZERO, MB.c("#ff6a12", MB.EMIT), 16, Basis(), 0.6)
			b.torus(Vector3(0, 0.02, 0), 0.95, 0.09, MB.c("#3a2228"), 18, 5, Basis(), TAU)
			b.sphere(Vector3(0.2, 0.05, 0.05), Vector3(0.12, 0.04, 0.12), MB.c("#ffd040", MB.EMIT_HI), 8, 4)
		"crystal", "crystal_fire":
			var cc := MB.c("#c07aff", 0.4) if kind == "crystal" else MB.c("#ff8a3a", 0.4)
			var cd := MB.c("#3a2a5a") if kind == "crystal" else MB.c("#4a2a2a")
			b.sphere(Vector3(0, 0.1, 0), Vector3(0.45, 0.2, 0.4), cd, 7, 4)
			for sp in [[Vector3(0, 0.05, 0), 1.3, 0.0], [Vector3(0.22, 0.05, 0.1), 0.85, 0.45], [Vector3(-0.2, 0.05, 0.05), 0.75, -0.5], [Vector3(0.05, 0.05, 0.22), 0.6, 0.2]]:
				var rot := Basis(Vector3(0, 0, 1), sp[2]) * Basis(Vector3(1, 0, 0), sp[2] * 0.5) as Basis
				b.lathe([Vector2(0, sp[1]), Vector2(0.14, sp[1] * 0.72), Vector2(0.14, 0.05), Vector2(0, 0.0)], sp[0], cc, 6, rot)
		"spire":
			b.lathe([Vector2(0, 2.6), Vector2(0.15, 2.2), Vector2(0.32, 1.2), Vector2(0.5, 0.2), Vector2(0.62, 0.0), Vector2(0, 0.0)], Vector3.ZERO, MB.c("#3a2a5a"), 7)
			b.sphere(Vector3(0, 2.7, 0), Vector3(0.14, 0.14, 0.14), MB.c("#e0a0ff", MB.EMIT_HI), 8, 5)
			b.torus(Vector3(0, 1.5, 0), 0.32, 0.03, MB.c("#c07aff", MB.EMIT), 12, 4)
		"pillar":
			var st := MB.c("#6a6280")
			b.box(Vector3(0, 0.12, 0), Vector3(0.55, 0.12, 0.55), st)
			b.lathe([Vector2(0, 2.9), Vector2(0.38, 2.9), Vector2(0.36, 0.24), Vector2(0, 0.24)], Vector3.ZERO, MB.c("#7a7290"), 10)
			b.box(Vector3(0, 2.95, 0), Vector3(0.52, 0.1, 0.52), st)
			b.torus(Vector3(0, 1.6, 0), 0.38, 0.035, MB.c("#d070ff", MB.EMIT), 14, 4)
		"torch":
			b.tube(Vector3(0, 0, 0), Vector3(0, 1.3, 0), 0.06, 0.05, MB.c("#4a3a3a"), 6)
			b.lathe([Vector2(0, 1.42), Vector2(0.17, 1.42), Vector2(0.12, 1.28), Vector2(0, 1.26)], Vector3.ZERO, MB.c("#5a4a4a"), 8)
			b.sphere(Vector3(0, 1.55, 0), Vector3(0.14, 0.22, 0.14), MB.c("#ff9a2a", MB.EMIT_HI), 8, 6)
			b.sphere(Vector3(0, 1.5, 0), Vector3(0.08, 0.12, 0.08), MB.c("#fff0a0", MB.EMIT_HI), 6, 4)
		"stump":
			b.tube(Vector3(0, 0, 0), Vector3(0, 0.32, 0), 0.3, 0.27, MB.c("#8a5a34"), 9)
			b.lathe([Vector2(0, 0.335), Vector2(0.27, 0.335), Vector2(0.27, 0.3), Vector2(0, 0.3)], Vector3.ZERO, MB.c("#e8c890"), 9)
			b.sphere(Vector3(0.18, 0.4, 0.1), Vector3(0.1, 0.06, 0.1), MB.c("#ff5a4a"), 8, 4)
			b.tube(Vector3(0.18, 0.3, 0.1), Vector3(0.18, 0.38, 0.1), 0.03, 0.03, MB.c("#fff1dc"), 5)
		_:
			b.box(Vector3(0, 0.2, 0), Vector3(0.2, 0.2, 0.2), MB.c("#ff00ff"))
	var m := b.commit()
	_cache[kind] = m
	return m


## 지역별 소품 구성: [종류, 가중치, 크기 최소, 크기 최대, 배치 구역("back"|"front"|"lane")]
const SETS := {
	"meadow": [["tree_round", 3, 0.9, 1.3, "back"], ["tree_round2", 2, 0.8, 1.2, "back"], ["bush", 3, 0.7, 1.1, "back"], ["rock", 1, 0.6, 1.0, "back"],
		["stump", 1, 0.8, 1.0, "back"], ["flowers", 4, 0.9, 1.3, "front"], ["grass", 6, 0.9, 1.4, "front"], ["bush", 1, 0.5, 0.7, "front"],
		["grass", 5, 0.7, 1.1, "lane"], ["flowers", 2, 0.7, 1.0, "lane"]],
	"desert": [["mesa", 2, 0.8, 1.1, "back"], ["cactus", 4, 0.8, 1.2, "back"], ["rock_sand", 3, 0.7, 1.3, "back"], ["bones", 1, 1.0, 1.3, "back"],
		["cactus", 1, 0.5, 0.7, "front"], ["rock_sand", 3, 0.4, 0.7, "front"], ["bones", 2, 0.8, 1.0, "front"], ["rock_sand", 3, 0.25, 0.4, "lane"]],
	"snow": [["pine_snow", 5, 0.9, 1.4, "back"], ["pine", 1, 0.9, 1.2, "back"], ["rock_snow", 2, 0.7, 1.2, "back"], ["ice", 2, 0.8, 1.2, "back"],
		["rock_snow", 3, 0.4, 0.7, "front"], ["ice", 2, 0.5, 0.8, "front"], ["rock_snow", 3, 0.25, 0.4, "lane"]],
	"volcano": [["rock_dark", 4, 0.8, 1.4, "back"], ["burnt_tree", 3, 0.9, 1.3, "back"], ["crystal_fire", 2, 0.8, 1.2, "back"], ["lava_pool", 2, 0.9, 1.4, "back"],
		["rock_dark", 3, 0.4, 0.7, "front"], ["lava_pool", 1, 0.5, 0.7, "front"], ["crystal_fire", 1, 0.5, 0.7, "front"], ["rock_dark", 3, 0.25, 0.4, "lane"]],
	"void": [["spire", 3, 0.8, 1.2, "back"], ["crystal", 4, 0.8, 1.3, "back"], ["rock_dark", 2, 0.7, 1.1, "back"],
		["crystal", 3, 0.4, 0.7, "front"], ["rock_dark", 2, 0.4, 0.6, "front"], ["crystal", 2, 0.25, 0.4, "lane"]],
	"raid": [["pillar", 3, 0.9, 1.1, "back"], ["torch", 3, 0.9, 1.1, "back"], ["crystal", 2, 0.8, 1.1, "back"], ["rock_dark", 1, 0.8, 1.1, "back"],
		["torch", 1, 0.8, 1.0, "front"], ["crystal", 2, 0.4, 0.6, "front"], ["rock_dark", 2, 0.25, 0.4, "lane"]],
}
