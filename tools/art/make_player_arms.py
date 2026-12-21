"""1인칭 손·팔 모델 생성(개발용). 이미 쓰는 Quaternius 생존자 모델(CC0) Characters_Lis의 무기 쥔 팔만 떼어 낸다.
실행: python3 -I tools/art/make_player_arms.py  (저장소 루트에서)
결과: assets/models/player_arms/arm_right.glb, arm_left.glb (정점 색, 뼈대 없음)

좌표(손 기준, 단위 m): 원점 = 쥔 물건의 가운데, +Y = 엄지 쪽(쥔 막대가 뻗는 방향), +Z = 팔꿈치 쪽,
오른손은 +X가 손등. data/models.json "held"의 hands가 이 좌표로 무기에 손을 놓는다.
"""
import base64
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "assets/models/quaternius_survivors/Characters_Lis.gltf")
ATLAS = os.path.join(ROOT, "assets/models/quaternius_survivors/Characters_Lis_Zombie_Atlas.png")
OUT = os.path.join(ROOT, "assets/models/player_arms")

ANIMATION = "Idle_Gun"  # 무기를 쥔 자세(첫 프레임)
HELD_NODE = "Axe"  # 이 무기 노드의 좌표에서 z축이 자루, 원점이 쥔 곳
SIDE = ".L"  # 이 모델은 왼손에 무기를 든다 → 오른손은 거울상
PARTS = ("LowerArm", "Index", "Middle", "Pinky", "Thumb")
SCALE = 0.40  # 만화풍 큰 손을 화면 속 무기 크기에 맞춤(주먹 너비 약 10cm)
WRIST = 0.23  # 원점에서 팔꿈치 쪽으로 이만큼(모델 단위)부터 팔뚝으로 보고 늘린다
STRETCH = 3.4  # 원본 팔뚝이 짧아서
WRIST_BEND = 20.0  # 손목을 더 꺾는 각도(도)
SLEEVE_SIDES = 10
_CLOTH, _CUFF = (0.27, 0.31, 0.24), (0.21, 0.24, 0.19)
# 소매 고리 [손목에서 거리(m), 반지름(m), 앞 고리와 이 고리 사이 색(sRGB)]
SLEEVE = [(0.125, 0.028, _CUFF), (0.120, 0.041, _CUFF), (0.130, 0.045, _CUFF), (0.158, 0.045, _CUFF), (0.166, 0.041, _CUFF),
          (0.280, 0.045, _CLOTH), (0.440, 0.053, _CLOTH), (1.150, 0.060, _CLOTH)]


def load(path):
    doc = json.load(open(path, encoding="utf-8"))
    bufs = [base64.b64decode(b["uri"].split(",", 1)[1]) for b in doc["buffers"]]
    types = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
    counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dt = np.dtype(types[a["componentType"]])
        n = counts[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        assert view.get("byteStride", dt.itemsize * n) == dt.itemsize * n, "끼워 넣은 배열은 지원하지 않음"
        return np.frombuffer(bufs[view["buffer"]], dt, a["count"] * n, start).reshape(a["count"], n)

    return doc, read


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def first_frame(doc, read, animation):
    """애니메이션 첫 프레임의 노드별 전역 행렬."""
    nodes = doc["nodes"]
    trs = [{"translation": np.array(n.get("translation", [0, 0, 0]), float), "rotation": np.array(n.get("rotation", [0, 0, 0, 1]), float),
            "scale": np.array(n.get("scale", [1, 1, 1]), float)} for n in nodes]
    anim = next(a for a in doc["animations"] if a["name"] == animation)
    for ch in anim["channels"]:
        values = read(anim["samplers"][ch["sampler"]]["output"]).astype(float)
        cubic = anim["samplers"][ch["sampler"]].get("interpolation") == "CUBICSPLINE"
        trs[ch["target"]["node"]][ch["target"]["path"]] = values[1 if cubic else 0]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    done = {}

    def world(i):
        if i not in done:
            m = np.eye(4)
            m[:3, :3] = rotation(trs[i]["rotation"]) * trs[i]["scale"]
            m[:3, 3] = trs[i]["translation"]
            done[i] = world(parent[i]) @ m if i in parent else m
        return done[i]

    return [world(i) for i in range(len(nodes))]


def extract_arm():
    """쥔 물건 좌표에서 본 팔: 정점, 법선, 색(sRGB 0~1), 삼각형."""
    doc, read = load(SRC)
    world = first_frame(doc, read, ANIMATION)
    node = next(n for n in doc["nodes"] if "skin" in n)
    prim = doc["meshes"][node["mesh"]]["primitives"][0]
    skin = doc["skins"][node["skin"]]
    inverse_bind = read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    joints = np.array([world[j] @ inverse_bind[k] for k, j in enumerate(skin["joints"])])
    attr = {k: read(v) for k, v in prim["attributes"].items()}
    weights = attr["WEIGHTS_0"].astype(float)
    index = attr["JOINTS_0"].astype(int)
    held = next(i for i, n in enumerate(doc["nodes"]) if n.get("name") == HELD_NODE)
    m = np.einsum("ij,vjk->vik", np.linalg.inv(world[held]), np.einsum("vk,vkij->vij", weights, joints[index]))
    pos = np.einsum("vij,vj->vi", m[:, :3, :3], attr["POSITION"].astype(float)) + m[:, :3, 3]
    nor = np.einsum("vij,vj->vi", m[:, :3, :3], attr["NORMAL"].astype(float))
    names = [doc["nodes"][j]["name"] for j in skin["joints"]]
    wanted = [k for k, n in enumerate(names) if n.endswith(SIDE) and n.startswith(PARTS)]
    keep = np.isin(index[np.arange(len(index)), weights.argmax(1)], wanted)
    tris = read(prim["indices"]).reshape(-1, 3).astype(int)
    tris = tris[keep[tris].all(1)]
    used, tris = np.unique(tris, return_inverse=True)
    atlas = np.asarray(Image.open(ATLAS).convert("RGB")) / 255.0
    uv = attr["TEXCOORD_0"][used] % 1.0
    color = atlas[(uv[:, 1] * (atlas.shape[0] - 1)).astype(int), (uv[:, 0] * (atlas.shape[1] - 1)).astype(int)]
    return pos[used], nor[used], color, tris.reshape(-1, 3)


def rotate_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def bend_wrist(pos, nor):
    """손목에서 팔뚝을 새끼손가락 쪽으로 더 꺾는다(자루와 팔뚝이 이루는 각을 실제 쥐는 각도에 맞춤). 손목 둘레는 부드럽게."""
    t = np.clip((pos[:, 2] - (WRIST - 0.08)) / 0.16, 0.0, 1.0)
    pivot = pos[np.abs(pos[:, 2] - WRIST) < 0.03].mean(0)
    turns = np.array([rotate_x(WRIST_BEND * k) for k in t])
    return np.einsum("vij,vj->vi", turns, pos - pivot) + pivot, np.einsum("vij,vj->vi", turns, nor)


def forearm(pos):
    """(손목 가운데, 팔꿈치 방향 단위 벡터)"""
    elbow_side = pos[pos[:, 2] > np.quantile(pos[:, 2], 0.97)].mean(0)
    wrist = pos[np.abs(pos[:, 2] - WRIST) < 0.03].mean(0)
    return wrist, (elbow_side - wrist) / np.linalg.norm(elbow_side - wrist)


def stretch_forearm(pos):
    """손목부터 팔꿈치 쪽을 팔뚝 방향으로 늘린다."""
    wrist, axis = forearm(pos)
    along = np.maximum((pos - wrist) @ axis, 0.0)
    return pos + np.outer(along * (STRETCH - 1.0), axis)


def sleeve(wrist, axis):
    """걷어 올린 소매(원뿔대 고리). 원본 팔이 짧아 팔꿈치 너머까지 이어 준다."""
    side = np.cross(axis, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, axis)
    ang = np.linspace(0, 2 * np.pi, SLEEVE_SIDES + 1)
    pos, nor, color, tris = [], [], [], []
    for (d0, r0, _), (d1, r1, shade) in zip(SLEEVE, SLEEVE[1:]):
        slope = np.array([r1 - r0, d1 - d0]) / np.hypot(r1 - r0, d1 - d0)
        for k in range(SLEEVE_SIDES):
            quad = []
            for d, r, a in [(d0, r0, ang[k]), (d1, r1, ang[k]), (d1, r1, ang[k + 1]), (d0, r0, ang[k + 1])]:
                out = side * np.cos(a) + up * np.sin(a)
                quad.append(len(pos))
                pos.append(wrist + axis * d + out * r)
                nor.append(out * slope[1] - axis * slope[0])
                color.append(shade)
            tris += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    pos, nor, tris = np.array(pos), np.array(nor), np.array(tris)
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    if np.einsum("ij,ij->i", face, nor[tris[:, 0]]).mean() < 0:
        tris = tris[:, ::-1]
    return pos, nor, np.array(color), tris


def write_glb(path, pos, nor, color, tris):
    blobs, views, accessors = [], [], []
    for data, target, kind in [(pos.astype("<f4"), 34962, "VEC3"), (nor.astype("<f4"), 34962, "VEC3"),
                               (np.c_[color, np.ones(len(color))].astype("<f4"), 34962, "VEC4"), (tris.astype("<u2").reshape(-1, 1), 34963, "SCALAR")]:
        raw = data.tobytes()
        raw += b"\0" * (-len(raw) % 4)
        views.append({"buffer": 0, "byteOffset": sum(map(len, blobs)), "byteLength": data.nbytes, "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": 5123 if target == 34963 else 5126, "count": len(data), "type": kind}
        if len(accessors) == 0:
            acc["min"] = data.min(0).tolist()
            acc["max"] = data.max(0).tolist()
        accessors.append(acc)
        blobs.append(raw)
    blob = b"".join(blobs)
    name = os.path.splitext(os.path.basename(path))[0]
    doc = {"asset": {"version": "2.0", "generator": "tools/art/make_player_arms.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"name": name, "mesh": 0}],
           "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3}]}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors}
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)))
        f.write(struct.pack("<I4s", len(head), b"JSON") + head)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def main():
    pos, nor, color, tris = extract_arm()
    # 자루 z → +Y(엄지 쪽), 팔 -x → +Z(팔꿈치 쪽), 손등 +y → +X. 뒤집힌 변환이라 왼팔이 오른팔이 된다
    turn = np.array([[0, 1, 0], [0, 0, 1], [-1, 0, 0]], float)
    pos, nor = bend_wrist(pos @ turn.T, nor @ turn.T)
    pos = stretch_forearm(pos) * SCALE
    nor /= np.linalg.norm(nor, axis=1)[:, None]
    tris = tris[:, ::-1]
    wrist, axis = forearm(pos / SCALE)
    extra = sleeve(wrist * SCALE, axis)
    tris = np.r_[tris, extra[3] + len(pos)]
    pos, nor, color = np.r_[pos, extra[0]], np.r_[nor, extra[1]], np.r_[color, extra[2]]
    os.makedirs(OUT, exist_ok=True)
    mirror = np.array([-1.0, 1.0, 1.0])
    write_glb(os.path.join(OUT, "arm_right.glb"), pos, nor, color, tris)
    write_glb(os.path.join(OUT, "arm_left.glb"), pos * mirror, nor * mirror, color, tris[:, ::-1])
    print("정점 %d, 삼각형 %d, 크기 %s ~ %s" % (len(pos), len(tris), pos.min(0).round(3), pos.max(0).round(3)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
