"""게임 사람 뼈대: 원본(Rocketbox Bip01, Quaternius DEF)의 뼈를 28개로 줄이고, 뼈마다 같은 뜻의 축을 정한다.

축이 같은 뜻이면(팔: +Y가 팔꿈치 쪽, X가 접히는 축) 어떤 원본의 동작이든 회전만 옮겨 모든 사람이 함께 쓸 수 있다.
"""
import numpy as np

BONES = ["Body", "Abdomen", "Chest", "Torso", "Neck", "Head"]
PARENT = {"Body": None, "Abdomen": "Body", "Chest": "Abdomen", "Torso": "Chest", "Neck": "Torso", "Head": "Neck"}
for s in "LR":
    for b, p in [("Shoulder", "Torso"), ("UpperArm", "Shoulder."), ("LowerArm", "UpperArm."), ("Hand", "LowerArm."),
                 ("Middle1", "Hand."), ("Middle2", "Middle1."), ("Thumb1", "Hand."), ("Thumb2", "Thumb1."),
                 ("UpperLeg", "Body"), ("LowerLeg", "UpperLeg."), ("Foot", "LowerLeg.")]:
        BONES.append(f"{b}.{s}")
        PARENT[f"{b}.{s}"] = p + s if p.endswith(".") else p
INDEX = {b: i for i, b in enumerate(BONES)}
PAR = [INDEX[PARENT[b]] if PARENT[b] else -1 for b in BONES]

ROCKETBOX = {"Body": "Pelvis", "Abdomen": "Spine", "Chest": "Spine1", "Torso": "Spine2", "Neck": "Neck", "Head": "Head"}
QUATERNIUS = {"Body": "hips", "Abdomen": "spine.001", "Chest": "spine.002", "Torso": "spine.003", "Neck": "neck", "Head": "head"}
for s in "LR":
    for b, r, q in [("Shoulder", "Clavicle", "shoulder"), ("UpperArm", "UpperArm", "upper_arm"), ("LowerArm", "Forearm", "forearm"),
                    ("Hand", "Hand", "hand"), ("Middle1", "Finger2", "f_middle.01"), ("Middle2", "Finger21", "f_middle.02"),
                    ("Thumb1", "Finger0", "thumb.01"), ("Thumb2", "Finger01", "thumb.02"), ("UpperLeg", "Thigh", "thigh"),
                    ("LowerLeg", "Calf", "shin"), ("Foot", "Foot", "foot"), ("_index", "Finger1", "f_index.01"),
                    ("_pinky", "Finger4", "f_pinky.01"), ("_fingertip", "Finger22", "f_middle.03"), ("_thumbtip", "Finger02", "thumb.03")]:
        ROCKETBOX[f"{b}.{s}"] = f"{s} {r}"
        QUATERNIUS[f"{b}.{s}"] = f"{q}.{s}"
ROCKETBOX = {k: "Bip01 " + v for k, v in ROCKETBOX.items()}
QUATERNIUS = {k: "DEF-" + v for k, v in QUATERNIUS.items()}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(y, x_ref):
    y = unit(y)
    x = unit(x_ref - y * np.sum(x_ref * y, -1, keepdims=True))
    return np.stack([x, y, np.cross(x, y)], -1)


def source_map(names):
    names = [str(n) for n in names]
    table = ROCKETBOX if "Bip01 Pelvis" in names else QUATERNIUS
    return {k: names.index(v) for k, v in table.items()}


def rest_frames(names, rest):
    """쉬는 자세에서 뼈마다 (3×3 축, 위치)."""
    m = source_map(names)
    h = {k: rest[i][:3, 3] for k, i in m.items()}
    out = np.tile(np.eye(4), (len(BONES), 1, 1))
    for b in BONES:
        out[INDEX[b]][:3, 3] = h[b]
    for s in "LR":
        fwd = np.array([0.0, 0, 1])
        up, fo = h[f"LowerArm.{s}"] - h[f"UpperArm.{s}"], h[f"Hand.{s}"] - h[f"LowerArm.{s}"]
        hinge = np.cross(unit(up), unit(fo))
        if np.linalg.norm(hinge) < 0.12:
            hinge = np.cross(unit(up), fwd)
        knuckle = h[f"_pinky.{s}"] - h[f"_index.{s}"]
        hand = (h[f"_index.{s}"] + h[f"_pinky.{s}"]) / 2 - h[f"Hand.{s}"]
        side = np.array([1.0, 0, 0])
        for b, y, x in [("UpperArm", up, hinge), ("LowerArm", fo, hinge), ("Hand", hand, knuckle),
                        ("Middle1", h[f"Middle2.{s}"] - h[f"Middle1.{s}"], knuckle),
                        ("Middle2", h[f"_fingertip.{s}"] - h[f"Middle2.{s}"], knuckle),
                        ("Thumb1", h[f"Thumb2.{s}"] - h[f"Thumb1.{s}"], hand), ("Thumb2", h[f"_thumbtip.{s}"] - h[f"Thumb2.{s}"], hand),
                        ("UpperLeg", h[f"LowerLeg.{s}"] - h[f"UpperLeg.{s}"], side), ("LowerLeg", h[f"Foot.{s}"] - h[f"LowerLeg.{s}"], side)]:
            out[INDEX[f"{b}.{s}"]][:3, :3] = frame(y, x)
    return out


def quat(r):
    """회전 행렬(…×3×3) → 사원수(xyzw)."""
    from scipy.spatial.transform import Rotation
    sh = r.shape[:-2]
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*sh, 4)


def rot(axis, deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()


def write_glb(path, gltf, blobs):
    """gltf 사전과 조각(배열, 형식, 대상) 목록을 glb로."""
    import json
    import struct
    buf, views, acc = b"", [], []
    for a, kind, target in blobs:
        a = np.ascontiguousarray(a)
        buf += b"\0" * (-len(buf) % 4)
        v = {"buffer": 0, "byteOffset": len(buf), "byteLength": a.nbytes}
        if target:
            v["target"] = target
        views.append(v)
        d = {"bufferView": len(views) - 1, "type": kind, "count": len(a),
             "componentType": {"f4": 5126, "u2": 5123, "u4": 5125, "u1": 5121}[a.dtype.str[1:]]}
        if a.dtype.kind == "f" and kind in ("VEC3", "SCALAR"):
            d["min"], d["max"] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        acc.append(d)
        buf += a.tobytes()
    buf += b"\0" * (-len(buf) % 4)
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "bufferViews": views, "accessors": acc, "buffers": [{"byteLength": len(buf)}], **gltf}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(buf)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(buf), b"BIN\0") + buf)


def skeleton_nodes(rest):
    """뼈 노드 목록(0번부터 BONES 순서)과 뒤집은 쉬는 자세."""
    nodes = []
    for i, b in enumerate(BONES):
        loc = rest[i] if PAR[i] < 0 else np.linalg.inv(rest[PAR[i]]) @ rest[i]
        nodes.append({"name": b, "translation": loc[:3, 3].tolist(), "rotation": quat(loc[:3, :3]).tolist(),
                      "children": [k for k, p in enumerate(PAR) if p == i]})
        if not nodes[-1]["children"]:
            del nodes[-1]["children"]
    return nodes, np.linalg.inv(rest)
