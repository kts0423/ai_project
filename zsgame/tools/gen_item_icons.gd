## 아이템 아이콘 만들기(개발용, 게임에 포함 안 됨): 아이템마다 작은 3D 장면을 찍어 assets/icons/items/<id>.png(64×64)로 저장한다.
## 모델이 있는 아이템은 손 모델(assets/models/held)과 바위 모델을 그대로 쓰고,
## 모델이 없는 아이템(통조림·붕대·탄약 등)은 여기 적은 단순 도형으로 만든다. 결과 그림은 이 프로젝트의 자체 제작물(장부 기록).
## 실행(그래픽 필요): xvfb-run godot --path . res://tools/gen_item_icons.tscn [-- --only=id,id --out=폴더]
## 그 다음 godot --headless --path . --import 로 새 그림을 가져온다.
extends Node

const OUT_DIR := "res://assets/icons/items"
const RENDER := 192
## 기본 보기 각도(물체 회전, 도): 위를 살짝 보이게 기울이고 비스듬히 돌림
const PROP_VIEW := [24, -32, 0]
## 긴 물건(무기·막대)은 왼쪽 아래 → 오른쪽 위 대각선
const LONG_VIEW := [0, 90, 42]

## 아이템 -> 모양. print = 그 아이템의 아이콘을 흰 선으로 옮긴 파란 설계도, held = 손 모델(data/models.json), mesh = 모델 파일(assets/models), ore = 광맥 모양(OreMesh), resource = 자원 모양(바위), prims = 단순 도형 목록. view = 물체 회전(도)
const ICONS := {
	"wood": {"prims": [
		{"shape": "cyl", "radius": 0.16, "height": 0.95, "pos": [0, 0, -0.17], "rot_deg": [0, 0, 90], "color": "#5e3a1a"},
		{"shape": "cyl", "radius": 0.145, "height": 0.955, "pos": [0, 0, -0.17], "rot_deg": [0, 0, 90], "color": "#e3b679"},
		{"shape": "cyl", "radius": 0.16, "height": 0.95, "pos": [0.05, 0, 0.17], "rot_deg": [0, 0, 90], "color": "#6a421d"},
		{"shape": "cyl", "radius": 0.145, "height": 0.955, "pos": [0.05, 0, 0.17], "rot_deg": [0, 0, 90], "color": "#e8bd84"},
		{"shape": "cyl", "radius": 0.16, "height": 0.95, "pos": [-0.04, 0.27, 0], "rot_deg": [0, 0, 90], "color": "#634019"},
		{"shape": "cyl", "radius": 0.145, "height": 0.955, "pos": [-0.04, 0.27, 0], "rot_deg": [0, 0, 90], "color": "#e3b679"}], "view": [18, -38, 0]},
	"stone": {"resource": "rock", "view": [18, -24, 0]},
	"scrap_metal": {"prims": [
		{"shape": "box", "size": [0.72, 0.05, 0.5], "pos": [-0.15, 0, 0], "rot_deg": [0, 15, 10], "color": "#8a4f36", "metallic": 0.3, "roughness": 0.85},
		{"shape": "box", "size": [0.5, 0.05, 0.45], "pos": [0.22, 0.14, 0.12], "rot_deg": [0, -30, -25], "color": "#7d878d", "metallic": 0.6, "roughness": 0.55},
		{"shape": "cyl", "radius": 0.05, "height": 0.75, "pos": [0.0, 0.22, -0.18], "rot_deg": [0, 20, 75], "color": "#4f5a61", "metallic": 0.7, "roughness": 0.5},
		{"shape": "box", "size": [0.22, 0.18, 0.22], "pos": [-0.3, 0.12, 0.2], "rot_deg": [15, 35, 0], "color": "#6b3a28", "metallic": 0.3, "roughness": 0.9}], "view": [35, -25, 0]},
	"metal_plate": {"prims": [
		{"shape": "box", "size": [0.9, 0.06, 0.9], "color": "#9aa4ab", "metallic": 0.6, "roughness": 0.4},
		{"shape": "sphere", "radius": 0.04, "pos": [0.36, 0.04, 0.36], "color": "#5f6b73"},
		{"shape": "sphere", "radius": 0.04, "pos": [-0.36, 0.04, 0.36], "color": "#5f6b73"},
		{"shape": "sphere", "radius": 0.04, "pos": [0.36, 0.04, -0.36], "color": "#5f6b73"},
		{"shape": "sphere", "radius": 0.04, "pos": [-0.36, 0.04, -0.36], "color": "#5f6b73"}], "view": [48, -30, 0]},
	"copper_wire": {"prims": [
		{"shape": "torus", "inner": 0.24, "radius": 0.46, "scale": [1.0, 1.1, 1.0], "pos": [0, -0.1, 0], "color": "#c8793a", "metallic": 0.5, "roughness": 0.4},
		{"shape": "torus", "inner": 0.27, "radius": 0.46, "scale": [1.0, 1.0, 1.0], "pos": [0.01, 0.06, 0], "color": "#dd9350", "metallic": 0.5, "roughness": 0.38},
		{"shape": "torus", "inner": 0.25, "radius": 0.43, "scale": [1.0, 1.0, 1.0], "pos": [-0.01, 0.2, 0.01], "color": "#c8793a", "metallic": 0.5, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.035, "height": 0.42, "pos": [0.44, 0.02, 0.24], "rot_deg": [62, 0, 18], "color": "#e0a062", "metallic": 0.5, "roughness": 0.4},
		{"shape": "box", "size": [0.12, 0.5, 0.26], "pos": [-0.33, 0.05, 0.16], "rot_deg": [0, -28, 0], "color": "#38404a"}], "view": [34, -24, 0]},
	"gear": {"prims": [
		{"shape": "cyl", "radius": 0.4, "height": 0.16, "rot_deg": [90, 0, 0], "color": "#b8974c", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [0.440, 0.000, 0], "rot_deg": [0, 0, 0], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [0.356, 0.259, 0], "rot_deg": [0, 0, 36], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [0.136, 0.418, 0], "rot_deg": [0, 0, 72], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [-0.136, 0.418, 0], "rot_deg": [0, 0, 108], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [-0.356, 0.259, 0], "rot_deg": [0, 0, 144], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [-0.440, -0.000, 0], "rot_deg": [0, 0, 180], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [-0.356, -0.259, 0], "rot_deg": [0, 0, 216], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [-0.136, -0.418, 0], "rot_deg": [0, 0, 252], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [0.136, -0.418, 0], "rot_deg": [0, 0, 288], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.16, 0.18], "pos": [0.356, -0.259, 0], "rot_deg": [0, 0, 324], "color": "#b08f45", "metallic": 0.6, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.27, "height": 0.2, "rot_deg": [90, 0, 0], "color": "#94783a", "metallic": 0.6, "roughness": 0.45},
		{"shape": "cyl", "radius": 0.11, "height": 0.23, "rot_deg": [90, 0, 0], "color": "#24221c"}], "view": [-14, -28, 0]},
	"circuit": {"prims": [
		{"shape": "box", "size": [0.96, 0.05, 0.7], "color": "#2f7a4c", "roughness": 0.5},
		{"shape": "box", "size": [0.3, 0.09, 0.3], "pos": [-0.08, 0.06, 0.02], "color": "#1d2022"},
		{"shape": "box", "size": [0.36, 0.03, 0.24], "pos": [-0.08, 0.035, 0.02], "color": "#c9ced1", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.06, "height": 0.2, "pos": [0.28, 0.12, -0.18], "color": "#3a5f9a"},
		{"shape": "cyl", "radius": 0.06, "height": 0.2, "pos": [0.28, 0.12, -0.02], "color": "#3a5f9a"},
		{"shape": "box", "size": [0.12, 0.08, 0.2], "pos": [-0.36, 0.06, -0.2], "color": "#c7772f"},
		{"shape": "box", "size": [0.16, 0.04, 0.07], "pos": [0.28, 0.045, 0.2], "color": "#e0c25a", "metallic": 0.5},
		{"shape": "box", "size": [0.6, 0.012, 0.025], "pos": [0.05, 0.03, 0.28], "color": "#d9b84e", "metallic": 0.5},
		{"shape": "box", "size": [0.025, 0.012, 0.4], "pos": [-0.33, 0.03, 0.08], "color": "#d9b84e", "metallic": 0.5},
		{"shape": "box", "size": [0.5, 0.012, 0.025], "pos": [0.0, 0.03, -0.29], "color": "#d9b84e", "metallic": 0.5}], "view": [48, -28, 0]},
	"lab_keycard": {"prims": [
		{"shape": "box", "size": [0.92, 0.6, 0.03], "color": "#e9edee", "roughness": 0.4},
		{"shape": "box", "size": [0.92, 0.17, 0.034], "pos": [0, 0.19, 0], "color": "#2f93aa"},
		{"shape": "box", "size": [0.24, 0.3, 0.036], "pos": [-0.28, -0.07, 0], "color": "#8fa3ad"},
		{"shape": "sphere", "radius": 0.07, "pos": [-0.28, 0.0, 0.015], "scale": [1.0, 1.1, 0.3], "color": "#d9b79a"},
		{"shape": "box", "size": [0.17, 0.09, 0.038], "pos": [-0.28, -0.16, 0], "color": "#3c4a55"},
		{"shape": "box", "size": [0.42, 0.05, 0.036], "pos": [0.16, 0.0, 0], "color": "#5b666d"},
		{"shape": "box", "size": [0.32, 0.04, 0.036], "pos": [0.11, -0.1, 0], "color": "#9aa5ab"},
		{"shape": "box", "size": [0.14, 0.11, 0.036], "pos": [0.32, -0.18, 0], "color": "#d9ae2f", "metallic": 0.6, "roughness": 0.35},
		{"shape": "box", "size": [0.16, 0.035, 0.036], "pos": [0, 0.25, 0], "color": "#17323a"},
		{"shape": "torus", "inner": 0.09, "radius": 0.13, "pos": [0, 0.42, 0], "rot_deg": [90, 0, 0], "color": "#b9c1c5", "metallic": 0.7, "roughness": 0.35}], "view": [-6, -24, -10]},
	"tissue_sample": {"prims": [
		{"shape": "cyl", "radius": 0.3, "height": 0.52, "pos": [0, -0.1, 0], "color": "#c79aa6", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.305, "height": 0.3, "pos": [0, -0.2, 0], "color": "#8a3f52", "roughness": 0.2},
		{"shape": "sphere", "radius": 0.15, "scale": [1.2, 0.8, 1.0], "pos": [0.02, -0.14, 0.2], "color": "#5c1f30"},
		{"shape": "cyl", "radius": 0.33, "height": 0.16, "pos": [0, 0.24, 0], "color": "#d9702c", "roughness": 0.5},
		{"shape": "box", "size": [0.34, 0.2, 0.03], "pos": [0, 0.04, 0.29], "color": "#eef0ee"},
		{"shape": "box", "size": [0.22, 0.035, 0.034], "pos": [0, 0.07, 0.291], "color": "#4a5257"},
		{"shape": "box", "size": [0.16, 0.03, 0.034], "pos": [-0.03, 0.01, 0.291], "color": "#8b9499"}], "view": [18, -18, 0]},
	"vaccine": {"prims": [
		{"shape": "cyl", "radius": 0.19, "height": 0.46, "pos": [-0.24, -0.1, 0], "color": "#8fdcea", "roughness": 0.12},
		{"shape": "cyl", "radius": 0.195, "height": 0.2, "pos": [-0.24, -0.12, 0], "color": "#f2f5f4"},
		{"shape": "box", "size": [0.2, 0.04, 0.02], "pos": [-0.24, -0.1, 0.19], "color": "#2f93aa"},
		{"shape": "cyl", "radius": 0.1, "height": 0.1, "pos": [-0.24, 0.17, 0], "color": "#8fdcea"},
		{"shape": "cyl", "radius": 0.13, "height": 0.1, "pos": [-0.24, 0.25, 0], "color": "#2f93aa", "metallic": 0.4, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.09, "height": 0.6, "pos": [0.24, 0.02, 0.05], "rot_deg": [0, 0, -28], "color": "#dfe8ea", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.093, "height": 0.32, "pos": [0.18, -0.09, 0.05], "rot_deg": [0, 0, -28], "color": "#59c2d6", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.035, "height": 0.3, "pos": [0.42, 0.37, 0.05], "rot_deg": [0, 0, -28], "color": "#8d999e"},
		{"shape": "cyl", "radius": 0.1, "height": 0.03, "pos": [0.49, 0.5, 0.05], "rot_deg": [0, 0, -28], "color": "#6d787d"},
		{"shape": "cyl", "radius": 0.012, "height": 0.34, "pos": [0.03, -0.4, 0.05], "rot_deg": [0, 0, -28], "color": "#c4cdd1", "metallic": 0.8, "roughness": 0.3}], "view": [10, -10, 0]},
	"flashlight": {"prims": [
		{"shape": "cyl", "radius": 0.11, "height": 0.66, "pos": [0, -0.16, 0], "color": "#2c3034", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.118, "height": 0.05, "pos": [0, -0.32, 0], "color": "#d8b53a"},
		{"shape": "cyl", "radius": 0.118, "height": 0.05, "pos": [0, -0.42, 0], "color": "#d8b53a"},
		{"shape": "cyl", "radius": 0.2, "bottom_radius": 0.11, "height": 0.16, "pos": [0, 0.24, 0], "color": "#d8b53a", "roughness": 0.45},
		{"shape": "cyl", "radius": 0.21, "height": 0.16, "pos": [0, 0.39, 0], "color": "#2c3034", "roughness": 0.45},
		{"shape": "cyl", "radius": 0.175, "height": 0.02, "pos": [0, 0.475, 0], "color": "#fff3c4", "roughness": 0.1},
		{"shape": "box", "size": [0.08, 0.13, 0.06], "pos": [0, 0.02, 0.11], "color": "#c4452f"}], "view": [42, 0, -48]},
	"gas_mask": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [0.92, 1.08, 0.72], "pos": [0, 0.08, 0], "color": "#4a5449", "roughness": 0.6},
		{"shape": "cyl", "radius": 0.165, "height": 0.09, "pos": [-0.17, 0.16, 0.25], "rot_deg": [90, 0, -14], "color": "#2a2f2c", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.165, "height": 0.09, "pos": [0.17, 0.16, 0.25], "rot_deg": [90, 0, 14], "color": "#2a2f2c", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.128, "height": 0.1, "pos": [-0.17, 0.16, 0.262], "rot_deg": [90, 0, -14], "color": "#9fc4cc", "roughness": 0.12},
		{"shape": "cyl", "radius": 0.128, "height": 0.1, "pos": [0.17, 0.16, 0.262], "rot_deg": [90, 0, 14], "color": "#9fc4cc", "roughness": 0.12},
		{"shape": "cyl", "radius": 0.14, "bottom_radius": 0.19, "height": 0.2, "pos": [0, -0.13, 0.3], "rot_deg": [90, 0, 0], "color": "#363d37", "roughness": 0.6},
		{"shape": "cyl", "radius": 0.165, "height": 0.17, "pos": [-0.27, -0.24, 0.24], "rot_deg": [90, -42, 0], "color": "#7d8a4c", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.165, "height": 0.17, "pos": [0.27, -0.24, 0.24], "rot_deg": [90, 42, 0], "color": "#7d8a4c", "roughness": 0.5},
		{"shape": "box", "size": [0.92, 0.07, 0.05], "pos": [0, 0.3, -0.02], "color": "#252a28"},
		{"shape": "box", "size": [0.92, 0.07, 0.05], "pos": [0, -0.02, -0.02], "color": "#252a28"}], "view": [6, -20, 0]},
	"mask_filter": {"prims": [
		{"shape": "cyl", "radius": 0.36, "height": 0.36, "pos": [0, -0.04, 0], "color": "#7d8a4c", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.375, "height": 0.05, "pos": [0, 0.14, 0], "color": "#5c6638", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.375, "height": 0.05, "pos": [0, -0.21, 0], "color": "#5c6638", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.367, "height": 0.09, "pos": [0, -0.02, 0], "color": "#d9c23c", "roughness": 0.6},
		{"shape": "cyl", "radius": 0.17, "height": 0.16, "pos": [0, 0.22, 0], "color": "#33393a", "roughness": 0.45},
		{"shape": "torus", "inner": 0.155, "radius": 0.19, "pos": [0, 0.22, 0], "color": "#8b9496", "metallic": 0.7, "roughness": 0.35},
		{"shape": "torus", "inner": 0.155, "radius": 0.19, "pos": [0, 0.27, 0], "color": "#8b9496", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.13, "height": 0.02, "pos": [0, 0.3, 0], "color": "#17191a"}], "view": [34, -24, 10]},
	"antitoxin": {"prims": [
		{"shape": "cyl", "radius": 0.2, "height": 0.5, "pos": [-0.16, -0.08, 0], "color": "#c3d04e", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.206, "height": 0.2, "pos": [-0.16, -0.1, 0], "color": "#f0efe6", "roughness": 0.7},
		{"shape": "box", "size": [0.12, 0.04, 0.02], "pos": [-0.16, -0.1, 0.205], "color": "#3f8f4e"},
		{"shape": "box", "size": [0.04, 0.12, 0.02], "pos": [-0.16, -0.1, 0.206], "color": "#3f8f4e"},
		{"shape": "cyl", "radius": 0.11, "bottom_radius": 0.2, "height": 0.1, "pos": [-0.16, 0.22, 0], "color": "#c3d04e", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.13, "height": 0.13, "pos": [-0.16, 0.32, 0], "color": "#aab2b5", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.075, "height": 0.56, "pos": [0.27, 0.0, 0.05], "rot_deg": [0, 0, -16], "color": "#dfe8ea", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.079, "height": 0.26, "pos": [0.23, -0.12, 0.05], "rot_deg": [0, 0, -16], "color": "#c3d04e", "roughness": 0.2},
		{"shape": "cyl", "radius": 0.022, "height": 0.26, "pos": [0.37, 0.37, 0.05], "rot_deg": [0, 0, -16], "color": "#8b9496", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.09, "height": 0.03, "pos": [0.41, 0.5, 0.05], "rot_deg": [0, 0, -16], "color": "#8b9496", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.012, "height": 0.24, "pos": [0.155, -0.4, 0.05], "rot_deg": [0, 0, -16], "color": "#c9d0d3", "metallic": 0.8, "roughness": 0.3}], "view": [16, -14, 0]},
	"hazmat_suit": {"prims": [
		{"shape": "cyl", "radius": 0.25, "bottom_radius": 0.32, "height": 0.6, "scale": [1.0, 1.0, 0.65], "pos": [0, -0.02, 0], "color": "#dcc63c", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.13, "bottom_radius": 0.12, "height": 0.4, "pos": [-0.16, -0.46, 0], "color": "#cbb530", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.13, "bottom_radius": 0.12, "height": 0.4, "pos": [0.16, -0.46, 0], "color": "#cbb530", "roughness": 0.4},
		{"shape": "sphere", "radius": 0.25, "scale": [1.0, 1.05, 0.95], "pos": [0, 0.42, 0], "color": "#e6d24e", "roughness": 0.4},
		{"shape": "box", "size": [0.32, 0.2, 0.1], "pos": [0, 0.44, 0.19], "color": "#23343c", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.07, "height": 0.1, "pos": [0, 0.28, 0.25], "rot_deg": [90, 0, 0], "color": "#3a4043"},
		{"shape": "cyl", "radius": 0.085, "bottom_radius": 0.1, "height": 0.56, "pos": [-0.38, 0.02, 0], "rot_deg": [0, 0, -20], "color": "#dcc63c", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.085, "bottom_radius": 0.1, "height": 0.56, "pos": [0.38, 0.02, 0], "rot_deg": [0, 0, 20], "color": "#dcc63c", "roughness": 0.4},
		{"shape": "sphere", "radius": 0.1, "pos": [-0.49, -0.28, 0], "color": "#2c3336"},
		{"shape": "sphere", "radius": 0.1, "pos": [0.49, -0.28, 0], "color": "#2c3336"},
		{"shape": "box", "size": [0.04, 0.56, 0.03], "pos": [0, -0.02, 0.2], "color": "#8f7d1c"},
		{"shape": "box", "size": [0.6, 0.07, 0.4], "pos": [0, -0.2, 0], "color": "#3a4043"}], "view": [6, -16, 0]},
	"radio_parts": {"prims": [
		{"shape": "box", "size": [0.9, 0.05, 0.62], "color": "#2f6b3e"},
		{"shape": "box", "size": [0.22, 0.08, 0.22], "pos": [-0.2, 0.06, -0.08], "color": "#1c1f22"},
		{"shape": "box", "size": [0.14, 0.07, 0.3], "pos": [0.12, 0.06, 0.1], "color": "#22262a"},
		{"shape": "cyl", "radius": 0.06, "height": 0.16, "pos": [0.3, 0.1, -0.16], "color": "#2a5bb0"},
		{"shape": "cyl", "radius": 0.05, "height": 0.13, "pos": [-0.32, 0.09, 0.18], "color": "#c9a227", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.5, 0.012, 0.02], "pos": [0.0, 0.032, 0.24], "color": "#c9a227", "metallic": 0.7, "roughness": 0.35},
		{"shape": "box", "size": [0.02, 0.012, 0.4], "pos": [0.36, 0.032, 0.02], "color": "#c9a227", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.015, "height": 0.7, "pos": [0.36, 0.38, 0.22], "rot_deg": [0, 0, -12], "color": "#b9bec2", "metallic": 0.7, "roughness": 0.35}], "view": [40, -28, 0]},
	"water_bottle": {"prims": [
		{"shape": "cyl", "radius": 0.22, "height": 0.7, "color": "#7cc0ec", "roughness": 0.25},
		{"shape": "cyl", "radius": 0.225, "height": 0.24, "pos": [0, -0.04, 0], "color": "#2f7fc4"},
		{"shape": "cyl", "radius": 0.09, "bottom_radius": 0.22, "height": 0.16, "pos": [0, 0.43, 0], "color": "#7cc0ec", "roughness": 0.25},
		{"shape": "cyl", "radius": 0.1, "height": 0.1, "pos": [0, 0.56, 0], "color": "#1f5f9a"}], "view": [14, -25, -12]},
	"rain_water": {"prims": [
		{"shape": "cyl", "radius": 0.3, "height": 0.62, "color": "#a9bfc2", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.305, "height": 0.4, "pos": [0, -0.1, 0], "color": "#5f8088", "roughness": 0.2},
		{"shape": "cyl", "radius": 0.33, "height": 0.06, "pos": [0, 0.31, 0], "color": "#8a9599", "metallic": 0.5, "roughness": 0.4},
		{"shape": "sphere", "radius": 0.06, "pos": [-0.16, 0.62, 0], "scale": [1.0, 1.7, 1.0], "color": "#4f9fd8"},
		{"shape": "sphere", "radius": 0.05, "pos": [0.12, 0.74, 0], "scale": [1.0, 1.7, 1.0], "color": "#5aaee6"}], "view": [16, -20, 0]},
	"river_water": {"prims": [
		{"shape": "cyl", "radius": 0.3, "height": 0.62, "color": "#a9b8a2", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.305, "height": 0.46, "pos": [0, -0.07, 0], "color": "#5d7047", "roughness": 0.25},
		{"shape": "cyl", "radius": 0.33, "height": 0.06, "pos": [0, 0.31, 0], "color": "#8a9599", "metallic": 0.5, "roughness": 0.4},
		{"shape": "box", "size": [0.16, 0.05, 0.03], "pos": [0.08, 0.02, 0.31], "color": "#3f5a2c"},
		{"shape": "box", "size": [0.05, 0.12, 0.03], "pos": [-0.1, -0.12, 0.3], "color": "#4a3b26"}], "view": [16, -20, 0]},
	"boiled_water": {"prims": [
		{"shape": "cyl", "radius": 0.38, "height": 0.46, "color": "#8c949a", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.34, "height": 0.02, "pos": [0, 0.22, 0], "color": "#7fc4ef", "emission": "#3d8fd0"},
		{"shape": "box", "size": [0.5, 0.05, 0.08], "pos": [0.6, 0.12, 0], "color": "#3b3f42"},
		{"shape": "sphere", "radius": 0.05, "pos": [-0.12, 0.46, 0], "scale": [1.0, 3.2, 1.0], "rot_deg": [0, 0, 12], "color": "#f4f4f4"},
		{"shape": "sphere", "radius": 0.05, "pos": [0.04, 0.52, 0], "scale": [1.0, 3.6, 1.0], "rot_deg": [0, 0, -10], "color": "#ffffff"},
		{"shape": "sphere", "radius": 0.045, "pos": [0.17, 0.44, 0], "scale": [1.0, 3.0, 1.0], "rot_deg": [0, 0, 14], "color": "#ececec"}], "view": [26, -15, 0]},
	"potato": {"prims": [
		{"shape": "sphere", "radius": 0.3, "pos": [-0.12, 0, 0.05], "scale": [1.35, 0.85, 1.0], "rot_deg": [0, 20, 10], "color": "#b08d57"},
		{"shape": "sphere", "radius": 0.24, "pos": [0.3, -0.04, -0.12], "scale": [1.3, 0.85, 1.0], "rot_deg": [0, -35, -8], "color": "#a5824d"},
		{"shape": "sphere", "radius": 0.035, "pos": [-0.25, 0.2, 0.2], "color": "#6e5432"},
		{"shape": "sphere", "radius": 0.03, "pos": [0.05, 0.22, 0.12], "color": "#6e5432"},
		{"shape": "sphere", "radius": 0.03, "pos": [0.38, 0.14, 0.0], "color": "#6b5230"}], "view": [30, -20, 0]},
	"baked_potato": {"prims": [
		{"shape": "sphere", "radius": 0.36, "scale": [1.4, 0.8, 1.0], "color": "#7a4e25", "roughness": 0.95},
		{"shape": "box", "size": [0.5, 0.06, 0.12], "pos": [0, 0.26, 0], "color": "#f3e2a8"},
		{"shape": "box", "size": [0.16, 0.1, 0.16], "pos": [0.02, 0.31, 0], "rot_deg": [0, 20, 0], "color": "#f7d34a"},
		{"shape": "sphere", "radius": 0.045, "pos": [-0.14, 0.52, 0], "scale": [1.0, 3.2, 1.0], "rot_deg": [0, 0, 12], "color": "#f4f4f4"},
		{"shape": "sphere", "radius": 0.045, "pos": [0.12, 0.56, 0], "scale": [1.0, 3.4, 1.0], "rot_deg": [0, 0, -10], "color": "#ffffff"}], "view": [32, -18, 0]},
	"cloth": {"prims": [
		{"shape": "box", "size": [1.0, 0.09, 0.7], "color": "#b9ae92"},
		{"shape": "box", "size": [0.94, 0.09, 0.66], "pos": [0.02, 0.09, 0.0], "rot_deg": [0, 7, 0], "color": "#d6ccb2"},
		{"shape": "box", "size": [0.88, 0.09, 0.62], "pos": [-0.02, 0.18, 0.01], "rot_deg": [0, -5, 0], "color": "#c9bfa5"}], "view": [38, -28, 0]},
	"canned_food": {"prims": [
		{"shape": "cyl", "radius": 0.35, "height": 0.8, "color": "#b9bec2", "metallic": 0.6, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.356, "height": 0.52, "color": "#c0392b"},
		{"shape": "cyl", "radius": 0.36, "height": 0.08, "pos": [0, 0.0, 0], "color": "#f0e0b0"}], "view": [24, 0, 0]},
	"hot_canned_food": {"prims": [
		{"shape": "cyl", "radius": 0.35, "height": 0.8, "color": "#b9bec2", "metallic": 0.6, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.356, "height": 0.52, "color": "#d0663a"},
		{"shape": "cyl", "radius": 0.31, "height": 0.02, "pos": [0, 0.4, 0], "color": "#c4501c", "emission": "#ff7a2a"},
		{"shape": "sphere", "radius": 0.05, "pos": [-0.12, 0.66, 0], "scale": [1.0, 3.2, 1.0], "rot_deg": [0, 0, 12], "color": "#f4f4f4"},
		{"shape": "sphere", "radius": 0.05, "pos": [0.04, 0.72, 0], "scale": [1.0, 3.6, 1.0], "rot_deg": [0, 0, -10], "color": "#ffffff"},
		{"shape": "sphere", "radius": 0.045, "pos": [0.17, 0.64, 0], "scale": [1.0, 3.0, 1.0], "rot_deg": [0, 0, 14], "color": "#ececec"}], "view": [24, 0, 0]},
	"bandage": {"prims": [
		{"shape": "cyl", "radius": 0.33, "height": 0.42, "rot_deg": [0, 0, 90], "color": "#eef1f2"},
		{"shape": "cyl", "radius": 0.12, "height": 0.43, "rot_deg": [0, 0, 90], "color": "#8e969b"},
		{"shape": "box", "size": [0.42, 0.02, 0.5], "pos": [0, -0.32, 0.25], "color": "#e4e8ea"}], "view": [18, -40, 0]},
	"berries": {"prims": [
		{"shape": "sphere", "radius": 0.17, "pos": [0, 0, 0], "color": "#8e2a52"},
		{"shape": "sphere", "radius": 0.16, "pos": [0.3, -0.04, 0.05], "color": "#7a2246"},
		{"shape": "sphere", "radius": 0.16, "pos": [-0.3, -0.03, 0.06], "color": "#9a3060"},
		{"shape": "sphere", "radius": 0.15, "pos": [0.15, 0.24, -0.05], "color": "#6d1d3f"},
		{"shape": "sphere", "radius": 0.15, "pos": [-0.16, 0.25, -0.04], "color": "#8e2a52"},
		{"shape": "sphere", "radius": 0.15, "pos": [0.0, -0.27, 0.1], "color": "#7a2246"},
		{"shape": "sphere", "radius": 0.2, "pos": [0.12, 0.5, -0.1], "scale": [1.3, 0.35, 0.7], "rot_deg": [0, 0, 25], "color": "#3f7a3a"}], "view": [10, -10, 0]},
	"ammo": {"prims": [
		{"shape": "box", "size": [1.0, 0.55, 0.55], "color": "#55602f"},
		{"shape": "box", "size": [1.03, 0.1, 0.58], "pos": [0, 0.3, 0], "color": "#434b25"},
		{"shape": "box", "size": [0.5, 0.14, 0.01], "pos": [0, 0.02, 0.28], "color": "#c9a227"},
		{"shape": "box", "size": [0.3, 0.06, 0.1], "pos": [0, 0.38, 0], "color": "#2c3018"}], "view": [22, -30, 0]},
	"pistol_ammo": {"prims": [
		{"shape": "cyl", "radius": 0.09, "height": 0.36, "pos": [-0.22, 0, 0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.09, "height": 0.16, "pos": [-0.22, 0.26, 0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.09, "height": 0.36, "pos": [0, 0, -0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.09, "height": 0.16, "pos": [0, 0.26, -0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.09, "height": 0.36, "pos": [0.22, 0, 0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.09, "height": 0.16, "pos": [0.22, 0.26, 0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35}], "view": [14, -20, 0]},
	"rifle_ammo": {"prims": [
		{"shape": "cyl", "radius": 0.07, "height": 0.5, "pos": [-0.18, 0, 0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.06, "height": 0.2, "pos": [-0.18, 0.35, 0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.07, "height": 0.5, "pos": [0.0, 0, -0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.06, "height": 0.2, "pos": [0.0, 0.35, -0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.07, "height": 0.5, "pos": [0.18, 0, 0.05], "color": "#b8962e", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.0, "bottom_radius": 0.06, "height": 0.2, "pos": [0.18, 0.35, 0.05], "color": "#b87333", "metallic": 0.7, "roughness": 0.35}], "view": [14, -20, 0]},
	"shotgun_shell": {"prims": [
		{"shape": "cyl", "radius": 0.13, "height": 0.46, "pos": [-0.16, 0, 0], "color": "#a8342a"},
		{"shape": "cyl", "radius": 0.135, "height": 0.13, "pos": [-0.16, -0.2, 0], "color": "#c9a227", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.13, "height": 0.46, "pos": [0.16, 0.04, -0.06], "color": "#b33b30"},
		{"shape": "cyl", "radius": 0.135, "height": 0.13, "pos": [0.16, -0.16, -0.06], "color": "#c9a227", "metallic": 0.8, "roughness": 0.3}], "view": [14, -20, -8]},
	"first_aid_kit": {"prims": [
		{"shape": "box", "size": [0.9, 0.62, 0.34], "color": "#d94040"},
		{"shape": "box", "size": [0.4, 0.12, 0.02], "pos": [0, 0, 0.18], "color": "#ffffff"},
		{"shape": "box", "size": [0.12, 0.4, 0.02], "pos": [0, 0, 0.18], "color": "#ffffff"},
		{"shape": "box", "size": [0.32, 0.07, 0.09], "pos": [0, 0.35, 0], "color": "#3a2a2a"}], "view": [16, -26, 0]},
	"antibiotics": {"prims": [
		{"shape": "box", "size": [0.78, 0.5, 0.2], "pos": [-0.08, 0.06, -0.1], "color": "#f2f4f2"},
		{"shape": "box", "size": [0.78, 0.14, 0.205], "pos": [-0.08, 0.12, -0.1], "color": "#3f9a55"},
		{"shape": "box", "size": [0.16, 0.05, 0.21], "pos": [0.16, -0.08, -0.1], "color": "#3f9a55"},
		{"shape": "sphere", "radius": 0.08, "pos": [0.3, -0.27, 0.22], "scale": [2.0, 0.9, 0.9], "rot_deg": [0, 25, 0], "color": "#e9e5d2"},
		{"shape": "sphere", "radius": 0.08, "pos": [0.42, -0.27, 0.29], "scale": [1.0, 0.9, 0.9], "rot_deg": [0, 25, 0], "color": "#4caf63"},
		{"shape": "sphere", "radius": 0.08, "pos": [0.05, -0.28, 0.32], "scale": [2.0, 0.9, 0.9], "rot_deg": [0, -20, 0], "color": "#e9e5d2"},
		{"shape": "sphere", "radius": 0.08, "pos": [0.17, -0.28, 0.28], "scale": [1.0, 0.9, 0.9], "rot_deg": [0, -20, 0], "color": "#4caf63"}], "view": [20, -24, 0]},
	"repair_kit": {"prims": [
		{"shape": "box", "size": [0.9, 0.36, 0.5], "pos": [0, -0.12, 0], "color": "#8d6e4a"},
		{"shape": "box", "size": [0.92, 0.06, 0.52], "pos": [0, 0.04, 0], "color": "#6b5236"},
		{"shape": "box", "size": [0.3, 0.06, 0.06], "pos": [0, 0.12, 0], "color": "#3a2c1d"},
		{"shape": "cyl", "radius": 0.04, "height": 0.62, "pos": [-0.12, 0.26, 0.05], "rot_deg": [0, 30, 70], "color": "#8a9399", "metallic": 0.7, "roughness": 0.4},
		{"shape": "box", "size": [0.2, 0.08, 0.1], "pos": [0.16, 0.38, -0.08], "rot_deg": [0, 30, 70], "color": "#8a9399", "metallic": 0.7, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.035, "height": 0.5, "pos": [0.14, 0.24, 0.12], "rot_deg": [0, -25, -65], "color": "#c0392b"},
		{"shape": "box", "size": [0.08, 0.16, 0.05], "pos": [-0.08, 0.38, 0.22], "rot_deg": [0, -25, -65], "color": "#9aa3a8", "metallic": 0.7, "roughness": 0.4}], "view": [26, -28, 0]},
	"painkillers": {"prims": [
		{"shape": "cyl", "radius": 0.25, "height": 0.58, "color": "#ece6cf"},
		{"shape": "cyl", "radius": 0.257, "height": 0.26, "pos": [0, -0.02, 0], "color": "#3a7bd5"},
		{"shape": "cyl", "radius": 0.27, "height": 0.16, "pos": [0, 0.36, 0], "color": "#f7f7f7"},
		{"shape": "sphere", "radius": 0.09, "pos": [0.42, -0.25, 0.15], "scale": [1.0, 0.5, 1.0], "color": "#ffffff"},
		{"shape": "sphere", "radius": 0.09, "pos": [0.32, -0.26, 0.32], "scale": [1.0, 0.5, 1.0], "color": "#f4f4f4"}], "view": [20, -20, 0]},
	"energy_bar": {"prims": [
		{"shape": "box", "size": [1.0, 0.16, 0.34], "color": "#b5813a"},
		{"shape": "box", "size": [0.34, 0.165, 0.345], "color": "#e3c35a"},
		{"shape": "box", "size": [0.07, 0.12, 0.36], "pos": [0.53, 0, 0], "color": "#8a6128"},
		{"shape": "box", "size": [0.07, 0.12, 0.36], "pos": [-0.53, 0, 0], "color": "#8a6128"}], "view": [40, -24, 0]},
	"berry_jam": {"prims": [
		{"shape": "cyl", "radius": 0.3, "height": 0.52, "color": "#7a1f3d", "roughness": 0.2},
		{"shape": "cyl", "radius": 0.305, "height": 0.2, "pos": [0, -0.04, 0], "color": "#f0e6d0"},
		{"shape": "cyl", "radius": 0.32, "height": 0.1, "pos": [0, 0.3, 0], "color": "#c9a227", "metallic": 0.7, "roughness": 0.35}], "view": [22, 0, 0]},
	"pipe": {"held": "pipe", "view": [0, 90, 220]},
	"pipe_bomb": {"held": "pipe_bomb", "view": [0, 90, 220]},
	"signal_smoke": {"held": "signal_smoke", "view": [30, 60, 38]},
	"keycard_guard": {"mesh": "held/keycard_guard", "view": [72, 0, 24]},
	"keycard_admin": {"mesh": "held/keycard_admin", "view": [72, 0, 24]},
	"keycard_control": {"mesh": "held/keycard_control", "view": [72, 0, 24]},
	"corn": {"mesh": "farm/corn", "view": [50, 0, 28]},
	"tomato": {"mesh": "farm/tomato", "view": [24, -20, 0]},
	"carrot": {"mesh": "farm/carrot", "view": [55, 0, -38]},
	"cabbage": {"mesh": "farm/cabbage", "view": [35, -20, 32]},
	"corn_seeds": {"packet": ["farm/corn", [0.005, 0.02, -0.012], 90, 0.36], "band": "#d9ad35", "view": [62, -14, 0]},
	"tomato_seeds": {"packet": ["farm/tomato", [0, 0.018, -0.012], 0, 0.62], "band": "#c2301f", "view": [62, -14, 0]},
	"carrot_seeds": {"packet": ["farm/carrot", [0.002, 0.018, -0.014], 38, 0.36], "band": "#dd7825", "view": [62, -14, 0]},
	"cabbage_seeds": {"packet": ["farm/cabbage", [0, 0.008, -0.014], 90, 0.24], "band": "#5f8d34", "view": [62, -14, 0]},
	"fertilizer": {"mesh": "farm/fertilizer", "view": [14, 166, 0]},
	"meat_stew": {"mesh": "farm/meat_stew", "view": [38, -20, 0]},
	"tomato_soup": {"mesh": "farm/tomato_soup", "view": [38, -20, 0]},
	"salad": {"mesh": "farm/salad", "view": [34, -20, 0]},
	"roast_corn": {"mesh": "farm/roast_corn", "view": [45, 0, 38]},
	"kimchi": {"mesh": "farm/kimchi", "view": [38, 25, 0]},
	"pack_small": {"mesh": "drop/pack_small", "view": [14, -28, 0]},
	"pack_hiker": {"mesh": "drop/pack_hiker", "view": [14, -28, 0]},
	"pack_army": {"mesh": "drop/pack_army", "view": [14, -28, 0]},
	"suppressor": {"mesh": "gunparts/suppressor", "view": [20, 60, 30]},
	"sight_reddot": {"mesh": "gunparts/sight_reddot", "view": [16, 148, 0]},
	"sight_scope": {"mesh": "gunparts/sight_scope", "view": [18, 128, 10]},
	"mag_extended": {"mesh": "gunparts/mag_rifle", "view": [8, 62, 0]},
	"crossbow": {"held": "crossbow", "view": [62, 28, -22]},
	"bolt_wood": {"fan": "bolt_wood", "view": [80, 0, -45]},
	"bolt_iron": {"fan": "bolt_iron", "view": [80, 0, -45]},
	"bow": {"held": "bow", "view": [0, 90, -45], "thick": 2.4},
	"stone_arrow": {"held": "stone_arrow", "view": [20, 90, 225], "thick": 3.2},
	"iron_arrow": {"held": "iron_arrow", "view": [20, 90, 225], "thick": 3.2},
	"wood_club": {"held": "wood_club", "view": [0, 90, 220]},
	"stone_axe": {"held": "stone_axe", "view": [0, 90, 220]},
	"knife": {"held": "knife", "view": [0, 90, 220]},
	"fire_axe": {"held": "fire_axe", "view": [0, 90, 220]},
	"barbed_bat": {"held": "barbed_bat", "view": [0, 90, 220]},
	"pistol": {"held": "pistol", "view": [0, 90, 0]},
	"shotgun": {"held": "shotgun", "view": [0, 90, 35], "thick": 1.9},
	"rifle": {"held": "rifle", "view": [0, 90, 35], "thick": 1.9},
	"sniper_rifle": {"held": "sniper_rifle", "view": [0, 90, 35], "thick": 1.9},
	"splint": {"prims": [
		{"shape": "box", "size": [0.09, 0.62, 0.025], "pos": [-0.085, 0, 0], "color": "#b08a5a", "roughness": 0.9},
		{"shape": "box", "size": [0.09, 0.62, 0.025], "pos": [0.085, 0, 0], "color": "#a47c4c", "roughness": 0.9},
		{"shape": "box", "size": [0.29, 0.06, 0.05], "pos": [0, 0.19, 0], "color": "#ebe4d4", "roughness": 1.0},
		{"shape": "box", "size": [0.29, 0.06, 0.05], "pos": [0, 0, 0], "color": "#e2dac8", "roughness": 1.0},
		{"shape": "box", "size": [0.29, 0.06, 0.05], "pos": [0, -0.19, 0], "color": "#ebe4d4", "roughness": 1.0}
	], "view": [-14, 24, 32]},
	"smg": {"held": "smg", "view": [0, 90, 0]},
	"spear": {"held": "spear", "view": [0, 90, 225], "thick": 2.0},
	"saw_bat": {"held": "saw_bat", "view": [0, 90, 220]},
	"stash_note": {"prims": [
		{"shape": "box", "size": [0.74, 0.02, 0.92], "color": "#d9c79a", "roughness": 1.0},
		{"shape": "box", "size": [0.74, 0.021, 0.02], "pos": [0, 0.001, 0.02], "color": "#b39f70", "roughness": 1.0},
		{"shape": "box", "size": [0.02, 0.021, 0.92], "pos": [-0.02, 0.001, 0], "color": "#b39f70", "roughness": 1.0},
		{"shape": "box", "size": [0.05, 0.024, 0.3], "pos": [0.16, 0.004, -0.2], "rot_deg": [0, 45, 0], "color": "#b5271f"},
		{"shape": "box", "size": [0.05, 0.024, 0.3], "pos": [0.16, 0.004, -0.2], "rot_deg": [0, -45, 0], "color": "#b5271f"},
		{"shape": "box", "size": [0.04, 0.024, 0.12], "pos": [-0.2, 0.004, 0.32], "rot_deg": [0, -30, 0], "color": "#463823"},
		{"shape": "box", "size": [0.04, 0.024, 0.12], "pos": [-0.12, 0.004, 0.16], "rot_deg": [0, -20, 0], "color": "#463823"},
		{"shape": "box", "size": [0.04, 0.024, 0.12], "pos": [-0.03, 0.004, 0.0], "rot_deg": [0, -40, 0], "color": "#463823"}], "view": [62, -20, 0]},
	"bp_pistol": {"print": "pistol"},
	"bp_shotgun": {"print": "shotgun"},
	"bp_smg": {"print": "smg"},
	"bp_rifle": {"print": "rifle"},
	"bp_combat_helmet": {"print": "combat_helmet"},
	"bp_ballistic_vest": {"print": "ballistic_vest"},
	"bp_combat_boots": {"print": "combat_boots"},
	"bp_antibiotics": {"print": "antibiotics"},
	"building_plan": {"held": "building_plan", "view": [-8, 24, 8]},
	"hammer": {"held": "hammer", "view": [0, 90, 220]},
	"paint_brush": {"held": "paint_brush", "view": [62, 0, 38]},
	"paint_can": {"prims": [
		{"shape": "cyl", "radius": 0.36, "bottom_radius": 0.35, "height": 0.66, "segments": 28, "color": "#c9ced1", "metallic": 0.6, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.365, "bottom_radius": 0.365, "height": 0.36, "pos": [0, -0.03, 0], "segments": 28, "color": "#3d7f80", "roughness": 0.6},
		{"shape": "cyl", "radius": 0.385, "bottom_radius": 0.385, "height": 0.05, "pos": [0, 0.33, 0], "segments": 28, "color": "#a4abaf", "metallic": 0.6, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.31, "bottom_radius": 0.31, "height": 0.02, "pos": [0, 0.352, 0], "segments": 28, "color": "#c8732f", "roughness": 0.4},
		{"shape": "box", "size": [0.09, 0.3, 0.03], "pos": [0.1, 0.2, 0.365], "color": "#c8732f", "roughness": 0.4},
		{"shape": "box", "size": [0.07, 0.18, 0.03], "pos": [0.19, 0.26, 0.33], "color": "#c8732f", "roughness": 0.4}], "view": [28, -18, 0]},
	"stone_pickaxe": {"held": "stone_pickaxe", "view": [0, 42, 226]},
	"iron_axe": {"held": "iron_axe", "view": [0, 90, 220]},
	"iron_pickaxe": {"held": "iron_pickaxe", "view": [0, 42, 226]},
	"iron_ore": {"ore": "iron", "view": [18, -24, 0]},
	"copper_ore": {"ore": "copper", "view": [18, 10, 0]},
	"sulfur_ore": {"ore": "sulfur", "view": [18, 40, 0]},
	"sulfur": {"prims": [
		{"shape": "cyl", "radius": 0.06, "bottom_radius": 0.48, "height": 0.42, "segments": 10, "color": "#ead25a", "roughness": 0.95},
		{"shape": "box", "size": [0.16, 0.14, 0.15], "pos": [0.34, -0.12, 0.3], "rot_deg": [10, 30, 20], "color": "#f3e07a", "roughness": 0.9},
		{"shape": "box", "size": [0.13, 0.12, 0.12], "pos": [-0.36, -0.13, 0.28], "rot_deg": [20, 10, 40], "color": "#dcc043", "roughness": 0.9},
		{"shape": "box", "size": [0.12, 0.1, 0.12], "pos": [0.02, -0.12, 0.48], "rot_deg": [0, 50, 15], "color": "#f0da68", "roughness": 0.9}], "view": [24, -20, 0]},
	"charcoal": {"prims": [
		{"shape": "box", "size": [0.5, 0.26, 0.3], "pos": [-0.16, -0.08, 0.06], "rot_deg": [4, 24, 6], "color": "#3a3735", "roughness": 0.9},
		{"shape": "box", "size": [0.42, 0.24, 0.28], "pos": [0.26, -0.08, 0.1], "rot_deg": [0, -38, -8], "color": "#2e2c2b", "roughness": 0.85},
		{"shape": "box", "size": [0.4, 0.22, 0.26], "pos": [0.04, 0.15, -0.02], "rot_deg": [8, 10, 14], "color": "#45413f", "roughness": 0.9},
		{"shape": "box", "size": [0.16, 0.12, 0.14], "pos": [-0.32, -0.14, 0.34], "rot_deg": [15, 45, 0], "color": "#363331", "roughness": 0.9}], "view": [26, -22, 0]},
	"gunpowder": {"prims": [
		{"shape": "cyl", "radius": 0.36, "bottom_radius": 0.3, "height": 0.44, "segments": 12, "color": "#8a6d48", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.39, "height": 0.08, "pos": [0, 0.22, 0], "segments": 12, "color": "#a3845a", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.02, "bottom_radius": 0.33, "height": 0.2, "pos": [0, 0.33, 0], "segments": 10, "color": "#3d4144", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.03, "bottom_radius": 0.2, "height": 0.1, "pos": [0.42, -0.18, 0.2], "segments": 8, "color": "#3d4144", "roughness": 0.95}], "view": [26, -16, 0]},
	"beanie": {"prims": [
		{"shape": "dome", "radius": 0.42, "scale": [1.0, 1.12, 1.0], "pos": [0, 0.06, 0], "color": "#8c3b34", "roughness": 0.95},
		{"shape": "torus", "inner": 0.33, "radius": 0.5, "scale": [1.0, 1.5, 1.0], "pos": [0, 0.05, 0], "color": "#a34a41", "roughness": 0.95},
		{"shape": "sphere", "radius": 0.12, "pos": [0, 0.58, 0], "color": "#e6ddc8", "roughness": 1.0}], "view": [14, -20, 0]},
	"sun_hat": {"prims": [
		{"shape": "dome", "radius": 0.33, "scale": [1.0, 1.45, 1.12], "pos": [0, 0.02, 0], "color": "#cdb078", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.7, "bottom_radius": 0.74, "height": 0.035, "scale": [1.0, 1.0, 1.06], "pos": [0, 0.0, 0], "segments": 32, "color": "#c2a46a", "roughness": 0.95},
		{"shape": "torus", "inner": 0.66, "radius": 0.74, "scale": [1.0, 0.5, 1.06], "pos": [0, 0.0, 0], "color": "#a98a52", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.335, "height": 0.1, "scale": [1.0, 1.0, 1.12], "pos": [0, 0.07, 0], "segments": 28, "color": "#6d3b2c", "roughness": 0.9}], "view": [24, -24, 0]},
	"coconut": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.0, 0.95, 1.0], "pos": [-0.2, 0.02, -0.12], "color": "#6b4a2c", "roughness": 0.98},
		{"shape": "sphere", "radius": 0.045, "pos": [-0.3, 0.3, 0.12], "color": "#2e1d10"}, {"shape": "sphere", "radius": 0.045, "pos": [-0.17, 0.32, 0.12], "color": "#2e1d10"}, {"shape": "sphere", "radius": 0.045, "pos": [-0.23, 0.22, 0.2], "color": "#2e1d10"},
		{"shape": "dome", "radius": 0.36, "rot_deg": [128, 0, -14], "pos": [0.34, -0.12, 0.28], "color": "#6b4a2c", "roughness": 0.98},
		{"shape": "cyl", "radius": 0.335, "height": 0.03, "rot_deg": [38, 0, -14], "pos": [0.34, -0.11, 0.285], "segments": 28, "color": "#f3eee0", "roughness": 0.7},
		{"shape": "cyl", "radius": 0.23, "height": 0.034, "rot_deg": [38, 0, -14], "pos": [0.341, -0.105, 0.288], "segments": 28, "color": "#dfe3dc", "roughness": 0.25}], "view": [26, -14, 0]},
	"cactus_fruit": {"prims": [
		{"shape": "sphere", "radius": 0.27, "scale": [0.85, 1.25, 0.85], "rot_deg": [0, 0, 24], "pos": [-0.24, 0.02, 0], "color": "#b8365f", "roughness": 0.55},
		{"shape": "cyl", "radius": 0.13, "bottom_radius": 0.1, "height": 0.06, "rot_deg": [0, 0, 24], "pos": [-0.375, 0.32, 0], "segments": 14, "color": "#7f8a3c", "roughness": 0.9},
		{"shape": "sphere", "radius": 0.25, "scale": [0.85, 1.25, 0.85], "rot_deg": [0, 0, -30], "pos": [0.26, -0.03, 0.06], "color": "#cf5a3a", "roughness": 0.55},
		{"shape": "cyl", "radius": 0.12, "bottom_radius": 0.09, "height": 0.06, "rot_deg": [0, 0, -30], "pos": [0.42, 0.24, 0.06], "segments": 14, "color": "#7f8a3c", "roughness": 0.9},
		{"shape": "sphere", "radius": 0.02, "pos": [-0.2, 0.1, 0.24], "color": "#e8d9a0"}, {"shape": "sphere", "radius": 0.02, "pos": [-0.32, -0.06, 0.21], "color": "#e8d9a0"}, {"shape": "sphere", "radius": 0.02, "pos": [-0.14, -0.14, 0.22], "color": "#e8d9a0"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.22, 0.08, 0.27], "color": "#f0dca0"}, {"shape": "sphere", "radius": 0.02, "pos": [0.32, -0.08, 0.26], "color": "#f0dca0"}, {"shape": "sphere", "radius": 0.02, "pos": [0.14, -0.14, 0.26], "color": "#f0dca0"}], "view": [14, -10, 0]},
	"hard_hat": {"prims": [
		{"shape": "dome", "radius": 0.44, "scale": [1.0, 1.3, 1.12], "color": "#e8b92f", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.52, "height": 0.045, "scale": [0.98, 1.0, 1.22], "pos": [0, 0, 0.05], "color": "#d9a71f", "roughness": 0.4},
		{"shape": "torus", "inner": 0.4, "radius": 0.47, "scale": [1.3, 0.35, 1.12], "rot_deg": [0, 0, 90], "pos": [0, 0, 0], "color": "#f4d268", "roughness": 0.4}], "view": [18, -58, 0]},
	"metal_helmet": {"prims": [
		{"shape": "dome", "radius": 0.43, "scale": [1.0, 1.05, 1.08], "pos": [0, 0.08, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "cyl", "radius": 0.44, "height": 0.4, "scale": [1.0, 1.0, 1.08], "pos": [0, -0.12, 0], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "box", "size": [0.62, 0.09, 0.1], "pos": [0, 0.0, 0.44], "color": "#15181a"},
		{"shape": "box", "size": [0.12, 0.42, 0.06], "pos": [0, -0.12, 0.5], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "box", "size": [0.1, 0.05, 0.8], "pos": [0, 0.54, 0], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "sphere", "radius": 0.03, "pos": [-0.3, -0.05, 0.36], "color": "#4c565d"}, {"shape": "sphere", "radius": 0.03, "pos": [0.3, -0.05, 0.36], "color": "#4c565d"}], "view": [12, -28, 0]},
	"combat_helmet": {"prims": [
		{"shape": "dome", "radius": 0.45, "scale": [1.0, 1.0, 1.14], "pos": [0, 0.02, 0], "color": "#5f6648", "roughness": 0.85},
		{"shape": "cyl", "radius": 0.455, "bottom_radius": 0.5, "height": 0.14, "scale": [1.0, 1.0, 1.14], "pos": [0, -0.03, 0], "color": "#565d41", "roughness": 0.85},
		{"shape": "box", "size": [0.5, 0.04, 0.2], "pos": [0, 0.0, 0.56], "rot_deg": [14, 0, 0], "color": "#4b5138", "roughness": 0.85},
		{"shape": "torus", "inner": 0.44, "radius": 0.475, "scale": [1.0, 1.6, 1.14], "pos": [0, 0.08, 0], "color": "#2f3324", "roughness": 0.95},
		{"shape": "box", "size": [0.05, 0.34, 0.09], "pos": [0.42, -0.22, 0.12], "rot_deg": [0, 0, -12], "color": "#3a3c2c"},
		{"shape": "box", "size": [0.05, 0.34, 0.09], "pos": [-0.42, -0.22, 0.12], "rot_deg": [0, 0, 12], "color": "#3a3c2c"}], "view": [14, -34, 0]},
	"ballistic_vest": {"prims": [
		{"shape": "box", "size": [0.66, 0.66, 0.26], "pos": [0, -0.02, 0], "color": "#5a6046", "roughness": 0.95},
		{"shape": "box", "size": [0.46, 0.4, 0.06], "pos": [0, 0.1, 0.15], "color": "#686f52", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.24, 0.1], "pos": [-0.21, -0.2, 0.17], "color": "#4a5038", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.24, 0.1], "pos": [0, -0.2, 0.17], "color": "#4a5038", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.24, 0.1], "pos": [0.21, -0.2, 0.17], "color": "#4a5038", "roughness": 0.95},
		{"shape": "box", "size": [0.18, 0.07, 0.12], "pos": [-0.21, -0.1, 0.18], "color": "#7a8162"},
		{"shape": "box", "size": [0.18, 0.07, 0.12], "pos": [0, -0.1, 0.18], "color": "#7a8162"},
		{"shape": "box", "size": [0.18, 0.07, 0.12], "pos": [0.21, -0.1, 0.18], "color": "#7a8162"},
		{"shape": "box", "size": [0.15, 0.3, 0.3], "pos": [-0.25, 0.4, 0], "rot_deg": [0, 0, 12], "color": "#4d533b", "roughness": 0.95},
		{"shape": "box", "size": [0.15, 0.3, 0.3], "pos": [0.25, 0.4, 0], "rot_deg": [0, 0, -12], "color": "#4d533b", "roughness": 0.95},
		{"shape": "box", "size": [0.7, 0.1, 0.29], "pos": [0, -0.31, 0], "color": "#3b402c"}], "view": [12, -24, 0]},
	"raw_meat": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.15, 0.42, 0.85], "color": "#b23a38", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [1.24, 0.34, 0.95], "pos": [0, -0.03, 0], "color": "#ecd2bd", "roughness": 0.5},
		{"shape": "sphere", "radius": 0.15, "scale": [1.5, 0.3, 0.35], "pos": [-0.1, 0.155, 0.02], "rot_deg": [0, 28, 0], "color": "#e2a79a", "roughness": 0.4},
		{"shape": "sphere", "radius": 0.12, "scale": [1.4, 0.3, 0.3], "pos": [0.16, 0.15, 0.1], "rot_deg": [0, -20, 0], "color": "#dd9d92", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.085, "height": 0.1, "pos": [0.24, 0.14, -0.1], "color": "#f0e6d6"},
		{"shape": "cyl", "radius": 0.045, "height": 0.104, "pos": [0.24, 0.142, -0.1], "color": "#b86a58"}], "view": [52, -28, 0]},
	"cooked_meat": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.15, 0.45, 0.85], "color": "#7b4424", "roughness": 0.5},
		{"shape": "sphere", "radius": 0.4, "scale": [1.2, 0.34, 0.92], "pos": [0, -0.04, 0], "color": "#a8743f", "roughness": 0.55},
		{"shape": "box", "size": [0.05, 0.03, 0.56], "pos": [-0.2, 0.15, 0], "rot_deg": [0, 24, 8], "color": "#33190c"},
		{"shape": "box", "size": [0.05, 0.03, 0.62], "pos": [0.0, 0.172, 0], "rot_deg": [0, 24, 0], "color": "#33190c"},
		{"shape": "box", "size": [0.05, 0.03, 0.54], "pos": [0.2, 0.148, 0], "rot_deg": [0, 24, -8], "color": "#33190c"}], "view": [52, -28, 0]},
	"leather": {"prims": [
		{"shape": "box", "size": [0.86, 0.05, 0.62], "pos": [0, -0.08, 0], "rot_deg": [0, 6, 0], "color": "#7a4b28", "roughness": 0.8},
		{"shape": "box", "size": [0.8, 0.05, 0.6], "pos": [0.02, -0.01, 0.01], "rot_deg": [0, -4, 0], "color": "#8f5a32", "roughness": 0.8},
		{"shape": "cyl", "radius": 0.13, "height": 0.78, "pos": [0, 0.13, -0.08], "rot_deg": [0, 0, 90], "color": "#9a6539", "roughness": 0.75},
		{"shape": "cyl", "radius": 0.09, "height": 0.785, "pos": [0, 0.13, -0.08], "rot_deg": [0, 0, 90], "color": "#c79a68", "roughness": 0.9},
		{"shape": "box", "size": [0.035, 0.29, 0.29], "pos": [-0.2, 0.12, -0.08], "color": "#d8c7a2"},
		{"shape": "box", "size": [0.035, 0.29, 0.29], "pos": [0.2, 0.12, -0.08], "color": "#d8c7a2"}], "view": [34, -30, 0]},
	"feather": {"prims": [
		{"shape": "sphere", "radius": 0.3, "scale": [0.42, 1.75, 0.08], "pos": [0, 0.12, 0], "color": "#efeadd", "roughness": 0.9},
		{"shape": "sphere", "radius": 0.24, "scale": [0.3, 1.2, 0.09], "pos": [0.02, 0.3, 0.004], "color": "#cfc3ab", "roughness": 0.9},
		{"shape": "cyl", "radius": 0.014, "height": 1.2, "pos": [0, -0.06, 0.03], "color": "#b59f78"},
		{"shape": "sphere", "radius": 0.1, "scale": [0.8, 1.1, 0.2], "pos": [-0.04, -0.36, 0.0], "color": "#ffffff", "roughness": 0.95},
		{"shape": "sphere", "radius": 0.26, "scale": [0.36, 1.6, 0.08], "pos": [0.32, -0.02, -0.1], "rot_deg": [0, 0, -34], "color": "#8a5a36", "roughness": 0.9},
		{"shape": "cyl", "radius": 0.013, "height": 0.95, "pos": [0.29, -0.06, -0.07], "rot_deg": [0, 0, -34], "color": "#d9c49c"}], "view": [0, 0, -22]},
	"fuel": {"prims": [
		{"shape": "box", "size": [0.62, 0.78, 0.3], "pos": [0, -0.08, 0], "color": "#b5342a", "roughness": 0.45},
		{"shape": "box", "size": [0.5, 0.06, 0.32], "pos": [0, 0.02, 0], "rot_deg": [0, 0, 52], "color": "#8e251d", "roughness": 0.5},
		{"shape": "box", "size": [0.5, 0.06, 0.32], "pos": [0, 0.02, 0], "rot_deg": [0, 0, -52], "color": "#8e251d", "roughness": 0.5},
		{"shape": "box", "size": [0.4, 0.05, 0.08], "pos": [-0.06, 0.47, 0], "color": "#8e251d", "roughness": 0.5},
		{"shape": "box", "size": [0.05, 0.14, 0.08], "pos": [-0.24, 0.38, 0], "color": "#8e251d", "roughness": 0.5},
		{"shape": "box", "size": [0.05, 0.14, 0.08], "pos": [0.12, 0.38, 0], "color": "#8e251d", "roughness": 0.5},
		{"shape": "cyl", "radius": 0.075, "height": 0.24, "pos": [0.27, 0.4, 0], "rot_deg": [0, 0, -28], "color": "#2a2c2e", "roughness": 0.4}], "view": [16, -30, 0]},
	"car_tire": {"prims": [
		{"shape": "torus", "inner": 0.24, "radius": 0.52, "scale": [1.0, 1.35, 1.0], "color": "#3a3c3f", "roughness": 0.9},
		{"shape": "torus", "inner": 0.22, "radius": 0.3, "scale": [1.0, 1.5, 1.0], "pos": [0, 0.05, 0], "color": "#55595d", "roughness": 0.7}], "view": [58, -20, 0]},
	"engine_parts": {"prims": [
		{"shape": "box", "size": [0.62, 0.42, 0.44], "pos": [0, -0.14, 0], "color": "#7f868a", "metallic": 0.6, "roughness": 0.5},
		{"shape": "box", "size": [0.68, 0.08, 0.5], "pos": [0, 0.1, 0], "color": "#9aa1a5", "metallic": 0.7, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.1, "height": 0.26, "pos": [-0.21, 0.25, 0], "color": "#b9bfc2", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.1, "height": 0.26, "pos": [0.0, 0.2, 0], "color": "#b9bfc2", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.1, "height": 0.26, "pos": [0.21, 0.25, 0], "color": "#b9bfc2", "metallic": 0.8, "roughness": 0.3},
		{"shape": "cyl", "radius": 0.2, "height": 0.08, "pos": [-0.1, -0.12, 0.27], "rot_deg": [90, 0, 0], "color": "#4a4f52", "metallic": 0.6, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.11, "height": 0.1, "pos": [0.2, -0.02, 0.27], "rot_deg": [90, 0, 0], "color": "#c08a3e", "metallic": 0.6, "roughness": 0.4}], "view": [24, -34, 0]},
	"car_battery": {"prims": [
		{"shape": "box", "size": [0.82, 0.5, 0.48], "pos": [0, -0.12, 0], "color": "#2c3238", "roughness": 0.55},
		{"shape": "box", "size": [0.84, 0.1, 0.5], "pos": [0, 0.17, 0], "color": "#48545e", "roughness": 0.5},
		{"shape": "box", "size": [0.6, 0.2, 0.02], "pos": [0, -0.12, 0.25], "color": "#d9a93a", "roughness": 0.6},
		{"shape": "cyl", "radius": 0.07, "height": 0.14, "pos": [-0.28, 0.27, 0.08], "color": "#c0392b", "roughness": 0.4},
		{"shape": "cyl", "radius": 0.07, "height": 0.14, "pos": [0.28, 0.27, 0.08], "color": "#aab0b4", "metallic": 0.8, "roughness": 0.3}], "view": [26, -32, 0]},
	"saddle": {"prims": [
		{"shape": "cyl", "radius": 0.36, "height": 0.66, "scale": [1.0, 1.0, 0.5], "pos": [0, -0.02, 0], "rot_deg": [90, 0, 0], "color": "#6e4224", "roughness": 0.55},
		{"shape": "cyl", "radius": 0.3, "height": 0.5, "scale": [1.0, 1.0, 0.45], "pos": [0, 0.06, 0], "rot_deg": [90, 0, 0], "color": "#8a5630", "roughness": 0.5},
		{"shape": "sphere", "radius": 0.24, "scale": [1.1, 0.75, 0.32], "pos": [0, 0.2, 0.3], "rot_deg": [-18, 0, 0], "color": "#5b341b", "roughness": 0.55},
		{"shape": "sphere", "radius": 0.15, "scale": [1.0, 1.0, 0.5], "pos": [0, 0.2, -0.28], "color": "#5b341b", "roughness": 0.55},
		{"shape": "box", "size": [0.05, 0.5, 0.42], "pos": [-0.37, -0.22, 0], "rot_deg": [0, 0, -8], "color": "#7a4a28", "roughness": 0.6},
		{"shape": "box", "size": [0.05, 0.5, 0.42], "pos": [0.37, -0.22, 0], "rot_deg": [0, 0, 8], "color": "#7a4a28", "roughness": 0.6},
		{"shape": "box", "size": [0.03, 0.34, 0.05], "pos": [0.42, -0.48, 0], "color": "#3e2412"},
		{"shape": "torus", "inner": 0.07, "radius": 0.105, "pos": [0.42, -0.68, 0], "rot_deg": [0, 0, 90], "color": "#aeb6ba", "metallic": 0.8, "roughness": 0.3}], "view": [22, -52, 0]},
	"fishing_rod": {"prims": [
		{"shape": "cyl", "radius": 0.055, "height": 0.42, "pos": [-0.42, -0.42, 0], "rot_deg": [0, 0, -45], "color": "#4a3426"},
		{"shape": "cyl", "radius": 0.036, "height": 0.62, "pos": [-0.06, -0.06, 0], "rot_deg": [0, 0, -45], "color": "#a9834f"},
		{"shape": "cyl", "radius": 0.024, "height": 0.5, "pos": [0.33, 0.33, 0], "rot_deg": [0, 0, -45], "color": "#c09a62"},
		{"shape": "cyl", "radius": 0.13, "height": 0.1, "pos": [-0.14, -0.33, 0.02], "rot_deg": [90, 0, 0], "color": "#8f989c", "metallic": 0.7, "roughness": 0.35},
		{"shape": "cyl", "radius": 0.06, "height": 0.14, "pos": [-0.14, -0.33, 0.04], "rot_deg": [90, 0, 0], "color": "#2f3436"},
		{"shape": "cyl", "radius": 0.01, "height": 0.62, "pos": [0.5, 0.19, 0], "color": "#e6e6e0"},
		{"shape": "sphere", "radius": 0.075, "pos": [0.5, -0.17, 0], "color": "#c8402c"},
		{"shape": "sphere", "radius": 0.06, "pos": [0.5, -0.23, 0], "color": "#f0ece0"}], "view": [6, -8, 0]},
	"small_fish": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.03, 0.37, 0.26], "color": "#7f98a2", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [0.98, 0.29, 0.27], "pos": [0.02, -0.036, 0], "color": "#dfe6e4", "roughness": 0.35},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.45, 0.09, 0], "rot_deg": [0, 0, -42], "color": "#5f757e"},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.45, -0.09, 0], "rot_deg": [0, 0, 42], "color": "#5f757e"},
		{"shape": "box", "size": [0.26, 0.1, 0.02], "pos": [-0.02, 0.16, 0], "rot_deg": [0, 0, -8], "color": "#5f757e"},
		{"shape": "box", "size": [0.14, 0.05, 0.02], "pos": [0.14, -0.05, 0.11], "rot_deg": [0, 0, 28], "color": "#5f757e"},
		{"shape": "sphere", "radius": 0.035, "pos": [0.30, 0.035, 0.075], "color": "#f0e9c8"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.31, 0.035, 0.105], "color": "#101214"}], "view": [8, -18, 26]},
	"trout": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.20, 0.46, 0.26], "color": "#7a6a35", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [1.14, 0.36, 0.27], "pos": [0.02, -0.045, 0], "color": "#d9b98a", "roughness": 0.35},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.52, 0.09, 0], "rot_deg": [0, 0, -42], "color": "#6a5426"},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.52, -0.09, 0], "rot_deg": [0, 0, 42], "color": "#6a5426"},
		{"shape": "box", "size": [0.26, 0.1, 0.02], "pos": [-0.02, 0.20, 0], "rot_deg": [0, 0, -8], "color": "#6a5426"},
		{"shape": "box", "size": [0.14, 0.05, 0.02], "pos": [0.14, -0.06, 0.11], "rot_deg": [0, 0, 28], "color": "#6a5426"},
		{"shape": "sphere", "radius": 0.035, "pos": [0.35, 0.035, 0.075], "color": "#f0e9c8"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.35, 0.035, 0.105], "color": "#101214"},
		{"shape": "box", "size": [0.035, 0.05, 0.02], "pos": [-0.22, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3c3318"},
		{"shape": "box", "size": [0.035, 0.05, 0.02], "pos": [-0.08, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3c3318"},
		{"shape": "box", "size": [0.035, 0.05, 0.02], "pos": [0.06, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3c3318"},
		{"shape": "box", "size": [0.035, 0.05, 0.02], "pos": [0.18, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#b0462e"}], "view": [8, -18, 26]},
	"mackerel": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.26, 0.40, 0.26], "color": "#2f6d92", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [1.20, 0.31, 0.27], "pos": [0.02, -0.039, 0], "color": "#e4ebea", "roughness": 0.35},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.55, 0.09, 0], "rot_deg": [0, 0, -42], "color": "#2a4f66"},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.55, -0.09, 0], "rot_deg": [0, 0, 42], "color": "#2a4f66"},
		{"shape": "box", "size": [0.26, 0.1, 0.02], "pos": [-0.02, 0.17, 0], "rot_deg": [0, 0, -8], "color": "#2a4f66"},
		{"shape": "box", "size": [0.14, 0.05, 0.02], "pos": [0.14, -0.05, 0.11], "rot_deg": [0, 0, 28], "color": "#2a4f66"},
		{"shape": "sphere", "radius": 0.035, "pos": [0.37, 0.035, 0.075], "color": "#f0e9c8"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.37, 0.035, 0.105], "color": "#101214"},
		{"shape": "box", "size": [0.035, 0.12, 0.02], "pos": [-0.26, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#12303f"},
		{"shape": "box", "size": [0.035, 0.13, 0.02], "pos": [-0.15, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#12303f"},
		{"shape": "box", "size": [0.035, 0.14, 0.02], "pos": [-0.04, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#12303f"},
		{"shape": "box", "size": [0.035, 0.13, 0.02], "pos": [0.07, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#12303f"},
		{"shape": "box", "size": [0.035, 0.12, 0.02], "pos": [0.18, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#12303f"}], "view": [8, -18, 26]},
	"amberjack": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.32, 0.62, 0.26], "color": "#4d6470", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [1.25, 0.49, 0.27], "pos": [0.02, -0.061, 0], "color": "#e9ebe6", "roughness": 0.35},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.57, 0.09, 0], "rot_deg": [0, 0, -42], "color": "#c9a53a"},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.57, -0.09, 0], "rot_deg": [0, 0, 42], "color": "#c9a53a"},
		{"shape": "box", "size": [0.26, 0.1, 0.02], "pos": [-0.02, 0.27, 0], "rot_deg": [0, 0, -8], "color": "#c9a53a"},
		{"shape": "box", "size": [0.14, 0.05, 0.02], "pos": [0.14, -0.08, 0.11], "rot_deg": [0, 0, 28], "color": "#c9a53a"},
		{"shape": "sphere", "radius": 0.035, "pos": [0.39, 0.035, 0.075], "color": "#f0e9c8"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.39, 0.035, 0.105], "color": "#101214"}], "view": [8, -18, 26]},
	"cooked_fish": {"prims": [
		{"shape": "sphere", "radius": 0.4, "scale": [1.20, 0.46, 0.26], "color": "#a8662c", "roughness": 0.35},
		{"shape": "sphere", "radius": 0.4, "scale": [1.14, 0.36, 0.27], "pos": [0.02, -0.045, 0], "color": "#d09a55", "roughness": 0.35},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.52, 0.09, 0], "rot_deg": [0, 0, -42], "color": "#6b3c17"},
		{"shape": "box", "size": [0.2, 0.05, 0.03], "pos": [-0.52, -0.09, 0], "rot_deg": [0, 0, 42], "color": "#6b3c17"},
		{"shape": "box", "size": [0.26, 0.1, 0.02], "pos": [-0.02, 0.20, 0], "rot_deg": [0, 0, -8], "color": "#6b3c17"},
		{"shape": "box", "size": [0.14, 0.05, 0.02], "pos": [0.14, -0.06, 0.11], "rot_deg": [0, 0, 28], "color": "#6b3c17"},
		{"shape": "sphere", "radius": 0.035, "pos": [0.35, 0.035, 0.075], "color": "#f0e9c8"},
		{"shape": "sphere", "radius": 0.02, "pos": [0.35, 0.035, 0.105], "color": "#101214"},
		{"shape": "box", "size": [0.035, 0.22, 0.02], "pos": [-0.2, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3a1c0a"},
		{"shape": "box", "size": [0.035, 0.26, 0.02], "pos": [-0.04, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3a1c0a"},
		{"shape": "box", "size": [0.035, 0.24, 0.02], "pos": [0.12, 0.09, 0.095], "rot_deg": [-14, 0, 14], "color": "#3a1c0a"}], "view": [8, -18, 26]},
	"bottle_letter": {"prims": [
		{"shape": "cyl", "radius": 0.21, "height": 0.62, "pos": [0, -0.12, 0], "color": "#4f8f6c", "roughness": 0.15},
		{"shape": "sphere", "radius": 0.21, "scale": [1.0, 0.7, 1.0], "pos": [0, 0.19, 0], "color": "#4f8f6c", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.075, "height": 0.26, "pos": [0, 0.4, 0], "color": "#5fa37e", "roughness": 0.15},
		{"shape": "cyl", "radius": 0.07, "height": 0.13, "pos": [0, 0.55, 0], "color": "#b98a55", "roughness": 0.9},
		{"shape": "box", "size": [0.24, 0.42, 0.03], "pos": [0, -0.1, 0.205], "rot_deg": [0, 0, 6], "color": "#efe2bb"},
		{"shape": "box", "size": [0.16, 0.025, 0.02], "pos": [0, 0.0, 0.225], "rot_deg": [0, 0, 6], "color": "#7b5a38"},
		{"shape": "box", "size": [0.16, 0.025, 0.02], "pos": [0.01, -0.08, 0.225], "rot_deg": [0, 0, 6], "color": "#7b5a38"},
		{"shape": "box", "size": [0.1, 0.025, 0.02], "pos": [-0.01, -0.16, 0.225], "rot_deg": [0, 0, 6], "color": "#a8412c"}], "view": [6, -12, -28]},
	"raft": {"prims": [
		{"shape": "cyl", "radius": 0.085, "height": 0.95, "pos": [-0.40, 0, 0], "rot_deg": [90, 0, 0], "color": "#8a6134"},
		{"shape": "cyl", "radius": 0.085, "height": 1.00, "pos": [-0.24, 0, 0], "rot_deg": [90, 0, 0], "color": "#7a532b"},
		{"shape": "cyl", "radius": 0.085, "height": 0.95, "pos": [-0.08, 0, 0], "rot_deg": [90, 0, 0], "color": "#8a6134"},
		{"shape": "cyl", "radius": 0.085, "height": 1.00, "pos": [0.08, 0, 0], "rot_deg": [90, 0, 0], "color": "#7a532b"},
		{"shape": "cyl", "radius": 0.085, "height": 0.95, "pos": [0.24, 0, 0], "rot_deg": [90, 0, 0], "color": "#8a6134"},
		{"shape": "cyl", "radius": 0.085, "height": 1.00, "pos": [0.40, 0, 0], "rot_deg": [90, 0, 0], "color": "#7a532b"},
		{"shape": "cyl", "radius": 0.035, "height": 1.0, "pos": [0, 0.1, -0.3], "rot_deg": [0, 0, 90], "color": "#d8bd86"},
		{"shape": "cyl", "radius": 0.035, "height": 1.0, "pos": [0, 0.1, 0.3], "rot_deg": [0, 0, 90], "color": "#d8bd86"},
		{"shape": "cyl", "radius": 0.025, "height": 0.85, "pos": [0.05, 0.17, 0.02], "rot_deg": [0, 35, 90], "color": "#c79a5c"},
		{"shape": "box", "size": [0.24, 0.03, 0.12], "pos": [0.42, 0.17, -0.24], "rot_deg": [0, 35, 0], "color": "#c79a5c"}], "view": [36, -34, 0]},
	"heli_light_kit": {"prims": [
		{"shape": "box", "size": [0.5, 0.05, 0.26], "pos": [0.16, -0.16, 0], "color": "#7f868a", "metallic": 0.5, "roughness": 0.5},
		{"shape": "box", "size": [0.16, 0.14, 0.24], "pos": [0.44, -0.07, 0], "color": "#7a5a34"},
		{"shape": "box", "size": [0.16, 0.05, 0.2], "pos": [0.14, -0.06, 0], "color": "#3a3f3c"},
		{"shape": "box", "size": [0.05, 0.24, 0.2], "pos": [0.05, 0.05, 0], "rot_deg": [0, 0, 8], "color": "#3a3f3c"},
		{"shape": "box", "size": [0.2, 0.17, 0.22], "pos": [-0.12, -0.05, 0], "color": "#4a5054", "metallic": 0.6, "roughness": 0.4},
		{"shape": "box", "size": [0.12, 0.12, 0.24], "pos": [-0.15, 0.11, 0], "color": "#a5291c"},
		{"shape": "cyl", "radius": 0.022, "height": 0.52, "pos": [0.12, 0.12, 0.1], "rot_deg": [0, 0, 18], "color": "#c96a24"},
		{"shape": "cyl", "radius": 0.022, "height": 0.52, "pos": [-0.07, 0.12, 0.1], "rot_deg": [0, 0, -14], "color": "#c96a24"},
		{"shape": "cyl", "radius": 0.024, "height": 0.62, "pos": [-0.48, 0.02, 0], "rot_deg": [0, 0, 80], "color": "#c96a24"},
		{"shape": "cyl", "radius": 0.02, "height": 0.6, "pos": [-0.46, -0.08, 0], "rot_deg": [0, 0, 66], "color": "#c96a24"},
		{"shape": "box", "size": [0.09, 0.28, 0.02], "pos": [-0.76, 0.14, 0], "rot_deg": [0, 0, 18], "color": "#99a1a4"},
		{"shape": "cyl", "radius": 0.03, "height": 0.16, "pos": [0.02, 0.42, 0], "color": "#9aa2a6", "metallic": 0.7, "roughness": 0.35},
		{"shape": "box", "size": [1.5, 0.022, 0.075], "pos": [0.02, 0.49, 0], "rot_deg": [0, 16, 0], "color": "#2a2d30"},
		{"shape": "cyl", "radius": 0.022, "height": 0.78, "pos": [0.12, -0.33, 0.2], "rot_deg": [0, 0, 90], "color": "#5d6468", "metallic": 0.5, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.022, "height": 0.78, "pos": [0.12, -0.33, -0.2], "rot_deg": [0, 0, 90], "color": "#5d6468", "metallic": 0.5, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.016, "height": 0.2, "pos": [0.32, -0.25, 0.16], "rot_deg": [28, 0, 0], "color": "#5d6468"},
		{"shape": "cyl", "radius": 0.016, "height": 0.2, "pos": [-0.06, -0.25, 0.16], "rot_deg": [28, 0, 0], "color": "#5d6468"}], "view": [14, -28, 0]},
	"heli_cargo_kit": {"prims": [
		{"shape": "box", "size": [0.74, 0.36, 0.42], "pos": [0.1, -0.04, 0], "color": "#8d9a91"},
		{"shape": "sphere", "radius": 0.24, "scale": [1.1, 0.7, 0.9], "pos": [0.5, -0.12, 0], "color": "#8d9a91"},
		{"shape": "box", "size": [0.2, 0.2, 0.38], "pos": [0.42, 0.06, 0], "rot_deg": [0, 0, 32], "color": "#23333b", "roughness": 0.2},
		{"shape": "box", "size": [0.26, 0.27, 0.02], "pos": [0.06, -0.05, 0.212], "color": "#1d2224"},
		{"shape": "box", "size": [0.76, 0.05, 0.435], "pos": [0.1, -0.1, 0], "color": "#22546a"},
		{"shape": "box", "size": [0.13, 0.15, 0.02], "pos": [-0.16, -0.04, 0.215], "color": "#8a5f28"},
		{"shape": "box", "size": [0.5, 0.13, 0.26], "pos": [0.0, 0.2, 0], "color": "#7d8688", "metallic": 0.5, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.085, "height": 0.62, "pos": [-0.54, 0.09, 0], "rot_deg": [0, 0, 82], "color": "#8d9a91"},
		{"shape": "box", "size": [0.12, 0.3, 0.03], "pos": [-0.86, 0.24, 0], "rot_deg": [0, 0, 20], "color": "#8d9a91"},
		{"shape": "box", "size": [0.13, 0.08, 0.035], "pos": [-0.9, 0.36, 0], "rot_deg": [0, 0, 20], "color": "#22546a"},
		{"shape": "cyl", "radius": 0.035, "height": 0.16, "pos": [0.0, 0.32, 0], "color": "#9aa2a6", "metallic": 0.7, "roughness": 0.35},
		{"shape": "box", "size": [1.7, 0.024, 0.09], "pos": [0.0, 0.4, 0], "rot_deg": [0, 24, 0], "color": "#2a2d30"},
		{"shape": "box", "size": [1.7, 0.024, 0.09], "pos": [0.0, 0.4, 0], "rot_deg": [0, -52, 0], "color": "#2a2d30"},
		{"shape": "cyl", "radius": 0.026, "height": 0.86, "pos": [0.12, -0.36, 0.24], "rot_deg": [0, 0, 90], "color": "#5d6468", "metallic": 0.5, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.02, "height": 0.16, "pos": [0.34, -0.28, 0.2], "rot_deg": [20, 0, 0], "color": "#5d6468"},
		{"shape": "cyl", "radius": 0.02, "height": 0.16, "pos": [-0.1, -0.28, 0.2], "rot_deg": [20, 0, 0], "color": "#5d6468"}], "view": [14, -28, 0]},
	"motorboat_kit": {"prims": [
		{"shape": "sphere", "radius": 0.5, "scale": [1.15, 0.5, 0.42], "pos": [0.04, -0.06, 0], "color": "#c3ccca", "roughness": 0.4},
		{"shape": "sphere", "radius": 0.5, "scale": [1.05, 0.3, 0.34], "pos": [0.04, 0.07, 0], "color": "#6d5236"},
		{"shape": "box", "size": [0.86, 0.05, 0.02], "pos": [0.04, 0.0, 0.2], "color": "#2f6d92"},
		{"shape": "box", "size": [0.16, 0.2, 0.22], "pos": [0.1, 0.24, 0], "color": "#dfe4e2"},
		{"shape": "box", "size": [0.16, 0.24, 0.18], "pos": [-0.58, 0.22, 0], "color": "#30363a"},
		{"shape": "box", "size": [0.07, 0.42, 0.07], "pos": [-0.58, -0.08, 0], "color": "#8d979b", "metallic": 0.6, "roughness": 0.4},
		{"shape": "cyl", "radius": 0.1, "height": 0.03, "pos": [-0.63, -0.26, 0], "rot_deg": [0, 0, 90], "color": "#b0b8bb", "metallic": 0.6, "roughness": 0.4}], "view": [26, -30, 0]},
	"fur_coat": {"prims": [
		{"shape": "box", "size": [0.64, 0.84, 0.32], "pos": [0, -0.04, 0], "color": "#6b4a30", "roughness": 1.0},
		{"shape": "box", "size": [0.05, 0.84, 0.34], "pos": [0, -0.04, 0], "color": "#b99a72", "roughness": 1.0},
		{"shape": "box", "size": [0.68, 0.1, 0.36], "pos": [0, -0.45, 0], "color": "#c2a57e", "roughness": 1.0},
		{"shape": "box", "size": [0.66, 0.06, 0.34], "pos": [0, -0.1, 0], "color": "#3a2413"},
		{"shape": "cyl", "radius": 0.13, "height": 0.7, "pos": [-0.43, -0.02, 0], "rot_deg": [0, 0, -16], "color": "#75523a", "roughness": 1.0},
		{"shape": "cyl", "radius": 0.13, "height": 0.7, "pos": [0.43, -0.02, 0], "rot_deg": [0, 0, 16], "color": "#75523a", "roughness": 1.0},
		{"shape": "cyl", "radius": 0.15, "height": 0.1, "pos": [-0.52, -0.33, 0], "rot_deg": [0, 0, -16], "color": "#c2a57e", "roughness": 1.0},
		{"shape": "cyl", "radius": 0.15, "height": 0.1, "pos": [0.52, -0.33, 0], "rot_deg": [0, 0, 16], "color": "#c2a57e", "roughness": 1.0},
		{"shape": "torus", "inner": 0.1, "radius": 0.29, "scale": [1.0, 1.5, 0.85], "pos": [0, 0.42, 0], "color": "#c9ad86", "roughness": 1.0}], "view": [10, -18, 0]},
	"padded_jacket": {"prims": [
		{"shape": "box", "size": [0.62, 0.74, 0.3], "color": "#4f5f7a", "roughness": 0.95},
		{"shape": "box", "size": [0.64, 0.02, 0.32], "pos": [0, 0.16, 0], "color": "#33405a"},
		{"shape": "box", "size": [0.64, 0.02, 0.32], "pos": [0, -0.04, 0], "color": "#33405a"},
		{"shape": "box", "size": [0.64, 0.02, 0.32], "pos": [0, -0.23, 0], "color": "#33405a"},
		{"shape": "box", "size": [0.03, 0.74, 0.32], "color": "#c9b27a"},
		{"shape": "cyl", "radius": 0.12, "height": 0.7, "pos": [-0.42, -0.02, 0], "rot_deg": [0, 0, -16], "color": "#586a88", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.12, "height": 0.7, "pos": [0.42, -0.02, 0], "rot_deg": [0, 0, 16], "color": "#586a88", "roughness": 0.95},
		{"shape": "torus", "inner": 0.1, "radius": 0.24, "scale": [1.0, 1.3, 0.8], "pos": [0, 0.4, 0], "color": "#6d7f9d", "roughness": 0.95}], "view": [10, -18, 0]},
	"raincoat": {"prims": [
		{"shape": "cyl", "radius": 0.26, "bottom_radius": 0.44, "height": 0.92, "scale": [1.0, 1.0, 0.6], "pos": [0, -0.08, 0], "color": "#dcae2c", "roughness": 0.3},
		{"shape": "dome", "radius": 0.23, "scale": [1.0, 1.25, 0.95], "pos": [0, 0.36, -0.02], "color": "#e8bd3f", "roughness": 0.3},
		{"shape": "sphere", "radius": 0.15, "scale": [1.0, 1.1, 0.5], "pos": [0, 0.46, 0.16], "color": "#3a2f14"},
		{"shape": "cyl", "radius": 0.09, "bottom_radius": 0.12, "height": 0.62, "pos": [-0.4, 0.04, 0], "rot_deg": [0, 0, -24], "color": "#cf9f22", "roughness": 0.3},
		{"shape": "cyl", "radius": 0.09, "bottom_radius": 0.12, "height": 0.62, "pos": [0.4, 0.04, 0], "rot_deg": [0, 0, 24], "color": "#cf9f22", "roughness": 0.3},
		{"shape": "box", "size": [0.03, 0.8, 0.03], "pos": [0, -0.1, 0.23], "rot_deg": [-7, 0, 0], "color": "#8a6a14"}], "view": [8, -14, 0]},
	"wood_vest": {"prims": [
		{"shape": "box", "size": [0.17, 0.8, 0.09], "pos": [-0.27, 0, 0], "rot_deg": [0, -14, 0], "color": "#8f6539", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.86, 0.09], "pos": [-0.09, 0.02, 0.03], "color": "#a37543", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.83, 0.09], "pos": [0.09, 0, 0.03], "color": "#966b3d", "roughness": 0.95},
		{"shape": "box", "size": [0.17, 0.78, 0.09], "pos": [0.27, 0.01, 0], "rot_deg": [0, 14, 0], "color": "#a87a47", "roughness": 0.95},
		{"shape": "box", "size": [0.8, 0.08, 0.05], "pos": [0, 0.2, 0.09], "color": "#cdbb96"},
		{"shape": "box", "size": [0.8, 0.08, 0.05], "pos": [0, -0.22, 0.09], "color": "#cdbb96"},
		{"shape": "box", "size": [0.09, 0.34, 0.05], "pos": [-0.22, 0.52, -0.05], "rot_deg": [-20, 0, -8], "color": "#bba982"},
		{"shape": "box", "size": [0.09, 0.34, 0.05], "pos": [0.22, 0.52, -0.05], "rot_deg": [-20, 0, 8], "color": "#bba982"}], "view": [10, -22, 0]},
	"metal_vest": {"prims": [
		{"shape": "cyl", "radius": 0.4, "bottom_radius": 0.32, "height": 0.56, "scale": [1.0, 1.0, 0.55], "pos": [0, 0.08, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "cyl", "radius": 0.34, "bottom_radius": 0.38, "height": 0.26, "scale": [1.0, 1.0, 0.56], "pos": [0, -0.3, 0], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "box", "size": [0.05, 0.56, 0.05], "pos": [0, 0.08, 0.2], "rot_deg": [5, 0, 0], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "box", "size": [0.13, 0.3, 0.3], "pos": [-0.28, 0.42, 0], "rot_deg": [0, 0, 18], "color": "#4a3a2a"},
		{"shape": "box", "size": [0.13, 0.3, 0.3], "pos": [0.28, 0.42, 0], "rot_deg": [0, 0, -18], "color": "#4a3a2a"},
		{"shape": "sphere", "radius": 0.03, "pos": [-0.26, 0.26, 0.17], "color": "#4c565d"}, {"shape": "sphere", "radius": 0.03, "pos": [0.26, 0.26, 0.17], "color": "#4c565d"}, {"shape": "sphere", "radius": 0.03, "pos": [-0.2, -0.3, 0.18], "color": "#4c565d"}, {"shape": "sphere", "radius": 0.03, "pos": [0.2, -0.3, 0.18], "color": "#4c565d"}], "view": [12, -24, 0]},
	"work_gloves": {"prims": [
		{"shape": "box", "size": [0.4, 0.42, 0.16], "pos": [0, 0, 0], "color": "#a9793f", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.055, "height": 0.34, "pos": [-0.15, 0.34, 0], "rot_deg": [0, 0, 6], "color": "#b98a4e", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.055, "height": 0.4, "pos": [-0.05, 0.37, 0], "color": "#b98a4e", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.055, "height": 0.38, "pos": [0.055, 0.36, 0], "color": "#b98a4e", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.05, "height": 0.3, "pos": [0.155, 0.31, 0], "rot_deg": [0, 0, -7], "color": "#b98a4e", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.06, "height": 0.34, "pos": [-0.27, 0.08, 0.03], "rot_deg": [0, 0, 38], "color": "#b98a4e", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.25, "height": 0.16, "scale": [1.0, 1.0, 0.5], "pos": [0, -0.28, 0], "color": "#5c4a34", "roughness": 0.95}], "view": [8, -16, 14]},
	"metal_bracers": {"prims": [
		{"shape": "cyl", "radius": 0.24, "bottom_radius": 0.17, "height": 0.86, "pos": [-0.22, 0, 0], "rot_deg": [0, 0, -14], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "cyl", "radius": 0.246, "bottom_radius": 0.236, "height": 0.08, "pos": [-0.155, 0.28, 0], "rot_deg": [0, 0, -14], "color": "#4a3a2a"},
		{"shape": "cyl", "radius": 0.2, "bottom_radius": 0.19, "height": 0.08, "pos": [-0.29, -0.28, 0], "rot_deg": [0, 0, -14], "color": "#4a3a2a"},
		{"shape": "cyl", "radius": 0.24, "bottom_radius": 0.17, "height": 0.86, "pos": [0.26, -0.04, -0.2], "rot_deg": [0, 0, 14], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.246, "bottom_radius": 0.236, "height": 0.08, "pos": [0.195, 0.24, -0.2], "rot_deg": [0, 0, 14], "color": "#4a3a2a"}], "view": [14, -14, 0]},
	"padded_pants": {"prims": [
		{"shape": "box", "size": [0.56, 0.26, 0.28], "pos": [0, 0.4, 0], "color": "#46546a", "roughness": 0.95},
		{"shape": "box", "size": [0.58, 0.07, 0.3], "pos": [0, 0.52, 0], "color": "#7a5a34"},
		{"shape": "cyl", "radius": 0.15, "bottom_radius": 0.12, "height": 0.86, "pos": [-0.17, -0.12, 0], "rot_deg": [0, 0, -4], "color": "#4d5c74", "roughness": 0.95},
		{"shape": "cyl", "radius": 0.15, "bottom_radius": 0.12, "height": 0.86, "pos": [0.17, -0.12, 0], "rot_deg": [0, 0, 4], "color": "#4d5c74", "roughness": 0.95},
		{"shape": "box", "size": [0.2, 0.22, 0.06], "pos": [-0.18, -0.12, 0.13], "color": "#64748e", "roughness": 0.95},
		{"shape": "box", "size": [0.2, 0.22, 0.06], "pos": [0.18, -0.12, 0.13], "color": "#64748e", "roughness": 0.95}], "view": [10, -20, 0]},
	"metal_leg_guards": {"prims": [
		{"shape": "cyl", "radius": 0.18, "bottom_radius": 0.13, "height": 0.62, "pos": [-0.22, -0.2, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "sphere", "radius": 0.18, "scale": [1.0, 0.95, 0.9], "pos": [-0.22, 0.2, 0.05], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.22, "bottom_radius": 0.18, "height": 0.34, "pos": [-0.22, 0.46, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "cyl", "radius": 0.18, "bottom_radius": 0.13, "height": 0.62, "pos": [0.22, -0.2, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "sphere", "radius": 0.18, "scale": [1.0, 0.95, 0.9], "pos": [0.22, 0.2, 0.05], "color": "#5b666e", "metallic": 0.6, "roughness": 0.5},
		{"shape": "cyl", "radius": 0.22, "bottom_radius": 0.18, "height": 0.34, "pos": [0.22, 0.46, 0], "color": "#97a1a8", "metallic": 0.6, "roughness": 0.42},
		{"shape": "box", "size": [0.76, 0.07, 0.3], "pos": [0, -0.32, 0], "scale": [1.0, 1.0, 0.9], "color": "#4a3a2a"}], "view": [10, -20, 0]},
	"work_boots": {"prims": [
		{"shape": "cyl", "radius": 0.18, "bottom_radius": 0.19, "height": 0.52, "pos": [-0.14, 0.2, 0], "color": "#6a4a2d", "roughness": 0.85},
		{"shape": "sphere", "radius": 0.2, "scale": [1.75, 0.95, 1.0], "pos": [0.08, -0.06, 0], "color": "#7a5634", "roughness": 0.85},
		{"shape": "box", "size": [0.8, 0.1, 0.38], "pos": [0.06, -0.24, 0], "color": "#231d18"},
		{"shape": "torus", "inner": 0.13, "radius": 0.23, "pos": [-0.14, 0.46, 0], "color": "#c9b083", "roughness": 0.95},
		{"shape": "box", "size": [0.05, 0.03, 0.22], "pos": [0.05, 0.12, 0], "rot_deg": [0, 0, -45], "color": "#e0cfa2"},
		{"shape": "box", "size": [0.05, 0.03, 0.24], "pos": [0.02, 0.24, 0], "rot_deg": [0, 0, -70], "color": "#e0cfa2"}], "view": [16, -22, 0]},
	"combat_boots": {"prims": [
		{"shape": "cyl", "radius": 0.165, "bottom_radius": 0.185, "height": 0.7, "pos": [-0.16, 0.24, 0], "color": "#4a463e", "roughness": 0.6},
		{"shape": "sphere", "radius": 0.2, "scale": [1.75, 0.9, 1.0], "pos": [0.06, -0.1, 0], "color": "#57524a", "roughness": 0.55},
		{"shape": "box", "size": [0.82, 0.12, 0.38], "pos": [0.04, -0.28, 0], "color": "#201e1b"},
		{"shape": "torus", "inner": 0.12, "radius": 0.2, "pos": [-0.16, 0.58, 0], "color": "#6b6456", "roughness": 0.9},
		{"shape": "box", "size": [0.04, 0.03, 0.2], "pos": [0.07, 0.07, 0], "rot_deg": [0, 0, -45], "color": "#b3ab96"},
		{"shape": "box", "size": [0.04, 0.03, 0.2], "pos": [0.015, 0.19, 0], "rot_deg": [0, 0, -75], "color": "#b3ab96"},
		{"shape": "box", "size": [0.04, 0.03, 0.2], "pos": [0.01, 0.31, 0], "rot_deg": [0, 0, -85], "color": "#b3ab96"},
		{"shape": "box", "size": [0.04, 0.03, 0.2], "pos": [0.005, 0.43, 0], "rot_deg": [0, 0, -85], "color": "#b3ab96"}], "view": [16, -22, 0]},
}

var icon_size := 64
var brightness := 1.0
var _vp: SubViewport
var _pivot: Node3D
var _cam: Camera3D


func _ready() -> void:
	var out := OUT_DIR
	var only: PackedStringArray = []
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(out) if out.begins_with("res://") else out)
	_setup()
	var missing: PackedStringArray = []
	for id in ItemDB.get_all_ids():
		if not ICONS.has(id):
			missing.append(id)
	if not missing.is_empty():
		push_error("아이콘 설정 없음: %s" % ", ".join(missing))
	for id: String in ICONS:
		if not only.is_empty() and not only.has(id):
			continue
		_keep_dark = KEEP_DARK.has(id)
		var img := await _render(ICONS[id])
		if img == null:
			push_error("아이콘 실패: " + id)
			continue
		var path := out.path_join(id + ".png")
		img.save_png(ProjectSettings.globalize_path(path) if path.begins_with("res://") else path)
		print("icon ", id, " -> ", path)
	get_tree().quit(0 if missing.is_empty() else 1)


func _setup() -> void:
	_vp = SubViewport.new()
	_vp.size = Vector2i(RENDER, RENDER)
	_vp.transparent_bg = true
	_vp.own_world_3d = true
	_vp.msaa_3d = Viewport.MSAA_4X
	_vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(_vp)
	var env := Environment.new()
	env.background_mode = Environment.BG_CLEAR_COLOR
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.62, 0.64, 0.7)
	env.ambient_light_energy = 0.9 * brightness
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	var we := WorldEnvironment.new()
	we.environment = env
	_vp.add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-48, -35, 0)
	sun.light_energy = 1.25 * brightness
	_vp.add_child(sun)
	var fill := DirectionalLight3D.new()
	fill.rotation_degrees = Vector3(-10, 150, 0)
	fill.light_energy = 0.35
	_vp.add_child(fill)
	_cam = Camera3D.new()
	_cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	_cam.position = Vector3(0, 0, 20)
	_cam.near = 0.1
	_cam.far = 50.0
	_vp.add_child(_cam)
	_pivot = Node3D.new()
	_vp.add_child(_pivot)


func _parts_for(spec: Dictionary) -> Array:
	if spec.has("mesh"):
		return [{"mesh": load(ModelLibrary.MESH_PATH % str(spec["mesh"])), "xform": Transform3D(), "material": null}]
	if spec.has("packet"):  # 씨앗 봉투: 띠에 색을 입히고 작물 그림을 얹는다
		var packet: ArrayMesh = (load(ModelLibrary.MESH_PATH % "farm/seed_packet") as ArrayMesh).duplicate()
		for i in packet.get_surface_count():
			var m := packet.surface_get_material(i) as StandardMaterial3D
			if m.resource_path.ends_with("/tier.tres"):
				m = m.duplicate()
				m.albedo_color = Color(str(spec["band"]))
				packet.surface_set_material(i, m)
		var on: Array = spec["packet"]
		return [{"mesh": packet, "xform": Transform3D(), "material": null},
			{"mesh": load(ModelLibrary.MESH_PATH % str(on[0])), "xform": Transform3D(Basis(Vector3.UP, deg_to_rad(on[2])).scaled(Vector3.ONE * float(on[3])), Vector3(on[1][0], on[1][1], on[1][2])), "material": null}]
	if spec.has("fan"):  # 같은 것 셋을 부챗살로
		var fan: Array = []
		for k in [0, 1, -1]:
			fan.append({"mesh": ModelLibrary.held_parts(str(spec["fan"]))[0]["mesh"], "xform": Transform3D(Basis(Vector3.UP, deg_to_rad(5.0 * k)), Vector3(0.032 * k, 0, 0.014 * absi(k))), "material": null})
		return fan
	if spec.has("held"):
		return ModelLibrary.held_parts(str(spec["held"]))
	if spec.has("ore"):
		return OreMesh.variants(str(spec["ore"]))[0]
	if spec.has("resource"):
		return ModelLibrary.resource_variants(str(spec["resource"]))[0]
	var out: Array = []
	for p: Dictionary in spec.get("prims", []):
		out.append(_prim(p))
	return out


func _prim(p: Dictionary) -> Dictionary:
	var mesh: Mesh
	match str(p["shape"]):
		"box":
			var b := BoxMesh.new()
			var s: Array = p["size"]
			b.size = Vector3(s[0], s[1], s[2])
			mesh = b
		"cyl":
			var c := CylinderMesh.new()
			c.top_radius = float(p.get("radius", 0.3))
			c.bottom_radius = float(p.get("bottom_radius", c.top_radius))
			c.height = float(p.get("height", 1.0))
			c.radial_segments = int(p.get("segments", 20))
			c.rings = 1
			mesh = c
		"sphere":
			var sp := SphereMesh.new()
			sp.radius = float(p.get("radius", 0.2))
			sp.height = sp.radius * 2.0
			sp.radial_segments = 16
			sp.rings = 8
			mesh = sp
		"dome":  # 위쪽 반구
			var dm := SphereMesh.new()
			dm.radius = float(p.get("radius", 0.2))
			dm.height = dm.radius
			dm.is_hemisphere = true
			dm.radial_segments = 20
			dm.rings = 8
			mesh = dm
		"torus":
			var tm := TorusMesh.new()
			tm.inner_radius = float(p.get("inner", 0.2))
			tm.outer_radius = float(p.get("radius", 0.3))
			tm.rings = 24
			tm.ring_segments = 10
			mesh = tm
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color.from_string(str(p.get("color", "#808080")), Color.GRAY)
	mat.metallic = float(p.get("metallic", 0.0))
	mat.roughness = float(p.get("roughness", 0.75))
	if p.has("emission"):
		mat.emission_enabled = true
		mat.emission = Color.from_string(str(p["emission"]), Color.ORANGE)
		mat.emission_energy_multiplier = 1.5
	var rot: Array = p.get("rot_deg", [0, 0, 0])
	var pos: Array = p.get("pos", [0, 0, 0])
	var sc: Array = p.get("scale", [1, 1, 1])
	var basis := Basis.from_euler(Vector3(deg_to_rad(rot[0]), deg_to_rad(rot[1]), deg_to_rad(rot[2]))).scaled_local(Vector3(sc[0], sc[1], sc[2]))
	return {"mesh": mesh, "xform": Transform3D(basis, Vector3(pos[0], pos[1], pos[2])), "material": mat}


func _render(spec: Dictionary) -> Image:
	for c in _pivot.get_children():
		c.free()
	if spec.has("print"):
		return _blueprint(str(spec["print"]))
	var parts := _parts_for(spec)
	if parts.is_empty():
		return null
	var view: Array = spec.get("view", PROP_VIEW)
	var turn := Basis.from_euler(Vector3(deg_to_rad(view[0]), deg_to_rad(view[1]), deg_to_rad(view[2])), EULER_ORDER_ZXY)
	# thick: 아주 가는 긴 물건(창)은 화면 대각선에 수직인 방향으로만 두껍게 그린다(아이콘에서만, 게임 모델은 그대로)
	var thick := float(spec.get("thick", 1.0))
	if thick != 1.0:
		var diag := Basis(Vector3.BACK, deg_to_rad(45.0))
		turn = diag * Basis.from_scale(Vector3(1.0, thick, 1.0)) * diag.inverse() * turn
	for p: Dictionary in parts:
		var mi := MeshInstance3D.new()
		mi.mesh = p["mesh"]
		mi.transform = Transform3D(turn) * (p["xform"] as Transform3D)
		if p.get("material") != null:
			mi.material_override = p["material"]
		_pivot.add_child(mi)
	return await _shoot()


## 설계도: 모눈이 그려진 파란 종이, 접힌 모서리, 물건 아이콘의 윤곽과 안쪽 선. 물건 아이콘이 먼저 있어야 한다.
func _blueprint(item: String) -> Image:
	var src := Image.load_from_file(ProjectSettings.globalize_path(OUT_DIR.path_join(item + ".png")))
	if src == null:
		return null
	const N := 256
	const FOLD := 52
	src.convert(Image.FORMAT_RGBA8)
	src.resize(176, 176, Image.INTERPOLATE_CUBIC)
	var img := Image.create(N, N, false, Image.FORMAT_RGBA8)
	var paper := Rect2i(20, 12, 216, 232)
	for y in range(paper.position.y, paper.end.y):
		for x in range(paper.position.x, paper.end.x):
			var fx := paper.end.x - x
			var fy := y - paper.position.y
			if fx + fy < FOLD:
				continue
			var c := Color("2f6fb5").lerp(Color("24588f"), y / float(N))
			if fx < FOLD and fy < FOLD:
				c = Color("9cc4ea")  # 접힌 모서리
			elif (x - 20) % 27 < 2 or (y - 12) % 29 < 2:
				c = c.lightened(0.16)
			if x < 26 or y > 237 or (fx < 7 and fy >= FOLD) or (fy < 6 and fx > FOLD):
				c = Color("bcd8f2")
			img.set_pixel(x, y, c)
	var at := Vector2i(40, 46)
	for y in range(3, 173):
		for x in range(3, 173):
			var p := src.get_pixel(x, y)
			var line := 0.0
			for d: Vector2i in [Vector2i(3, 0), Vector2i(-3, 0), Vector2i(0, 3), Vector2i(0, -3)]:
				var q := src.get_pixel(x + d.x, y + d.y)
				line = maxf(line, maxf(absf(q.a - p.a) * 1.4, absf(q.get_luminance() - p.get_luminance()) * minf(p.a, q.a) * 2.2))
			var k := clampf(maxf(line, p.a * 0.42), 0.0, 1.0)
			if k > 0.02:
				var t := at + Vector2i(x, y)
				img.set_pixelv(t, img.get_pixelv(t).lerp(Color("eef6ff"), k))
	img.resize(icon_size, icon_size, Image.INTERPOLATE_LANCZOS)
	return _outlined(img)


## _pivot 아래에 놓인 보이는 메시를 모두 담아 찍는다.
func _shoot() -> Image:
	var box := AABB()
	var first := true
	_pivot.position = Vector3.ZERO
	for n in _pivot.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.mesh == null or not mi.is_visible_in_tree():
			continue
		var b: AABB = mi.global_transform * mi.mesh.get_aabb()
		box = b if first else box.merge(b)
		first = false
	# 화면 가운데에 맞추고 가장 긴 쪽이 그림의 86%가 되게
	_pivot.position = -box.get_center()
	_cam.size = maxf(box.size.x, box.size.y) / 0.86
	for i in 4:
		await RenderingServer.frame_post_draw
	var img := _vp.get_texture().get_image()
	img.convert(Image.FORMAT_RGBA8)
	img.resize(icon_size, icon_size, Image.INTERPOLATE_LANCZOS)
	return _outlined(img)


## 1픽셀 어두운 테두리(어두운 창 배경에서도 모양이 보이게).
## 어두운 물건(도구·총)은 어두운 칸 위에서 안 보인다: 평균 밝기가 모자라면 감마로 올린다.
const LIGHT_GOAL := 112.0
const KEEP_DARK := ["charcoal"]
var _keep_dark := false


func _lifted(img: Image) -> void:
	if _keep_dark:
		return
	var sum := 0.0
	var n := 0
	for y in icon_size:
		for x in icon_size:
			var c := img.get_pixel(x, y)
			if c.a > 0.8:
				sum += (c.r * 0.3 + c.g * 0.59 + c.b * 0.11) * 255.0
				n += 1
	var mean := sum / maxi(1, n)
	if mean >= LIGHT_GOAL or mean < 1.0:
		return
	var gamma := maxf(0.55, log(LIGHT_GOAL / 255.0) / log(mean / 255.0))
	for y in icon_size:
		for x in icon_size:
			var c := img.get_pixel(x, y)
			img.set_pixel(x, y, Color(pow(c.r, gamma), pow(c.g, gamma), pow(c.b, gamma), c.a))


func _outlined(img: Image) -> Image:
	_lifted(img)
	var out := Image.create(icon_size, icon_size, false, Image.FORMAT_RGBA8)
	var edge := Color(0.05, 0.05, 0.06)
	for y in icon_size:
		for x in icon_size:
			var a := 0.0
			for d: Vector2i in [Vector2i(1, 0), Vector2i(-1, 0), Vector2i(0, 1), Vector2i(0, -1), Vector2i(1, 1)]:
				var q := Vector2i(x, y) + d
				if q.x >= 0 and q.y >= 0 and q.x < icon_size and q.y < icon_size:
					a = maxf(a, img.get_pixel(q.x, q.y).a)
			out.set_pixel(x, y, Color(edge, a * 0.85))
	out.blend_rect(img, Rect2i(0, 0, icon_size, icon_size), Vector2i.ZERO)
	return out
