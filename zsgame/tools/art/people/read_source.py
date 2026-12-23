"""사람 모델·동작 원본(FBX, glTF)을 읽어 numpy 파일로 바꾼다. Blender 모듈(bpy)이 필요한 유일한 단계.

사용: python -I read_source.py mesh|anim 결과폴더 원본파일…
좌표는 glTF 기준으로 바꿔 적는다: +Y 위, +Z 앞(얼굴 쪽), +X 몸의 왼쪽, 미터.
"""
import os
import sys

import bpy
import numpy as np

TO_GLTF = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    return next(o for o in bpy.data.objects if o.type == "ARMATURE")


def rest(arm):
    w = np.array(arm.matrix_world)
    return np.array([TO_GLTF @ w @ np.array(b.matrix_local) for b in arm.data.bones])


def read_mesh(path, out):
    arm = load(path)
    arm.data.pose_position = "REST"
    names = [b.name for b in arm.data.bones]
    pos, nor, uv, mat, wei, mats = [], [], [], [], [], []
    for o in (o for o in bpy.data.objects if o.type == "MESH"):
        me = o.data
        me.calc_loop_triangles()
        w = TO_GLTF @ np.array(o.matrix_world)
        n = len(me.loops)
        vi = np.empty(n, np.int32)
        me.loops.foreach_get("vertex_index", vi)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        no = np.empty(n * 3)
        me.corner_normals.foreach_get("vector", no)
        no = no.reshape(-1, 3) @ np.linalg.inv(w[:3, :3])
        no /= np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-9)
        tex = np.empty(n * 2)
        me.uv_layers[0].data.foreach_get("uv", tex)
        tex = tex.reshape(-1, 2)
        vw = np.zeros((len(me.vertices), len(names)))
        groups = [names.index(g.name) if g.name in names else -1 for g in o.vertex_groups]
        for v in me.vertices:
            for g in v.groups:
                if groups[g.group] >= 0:
                    vw[v.index, groups[g.group]] += g.weight
        tri = np.array([t.loops[:] for t in me.loop_triangles]).reshape(-1)
        tm = np.array([t.material_index for t in me.loop_triangles])
        base = len(mats)
        mats += [m.name for m in me.materials]
        pos.append(co[vi[tri]]); nor.append(no[tri]); uv.append(tex[tri]); wei.append(vw[vi[tri]])
        mat.append(tm + base)
    np.savez_compressed(out, bones=names, rest=rest(arm), pos=np.concatenate(pos), nor=np.concatenate(nor),
                        uv=np.concatenate(uv), wei=np.concatenate(wei).astype(np.float32), mat=np.concatenate(mat), mats=mats)


def read_anim(path, out):
    """동작마다 뼈의 월드 변환(프레임 × 뼈 × 4 × 4)."""
    arm = load(path)
    scene = bpy.context.scene
    names = [b.name for b in arm.data.bones]
    data = {"bones": names, "rest": rest(arm), "fps": scene.render.fps}
    acts = [a for a in bpy.data.actions if "Footsteps" not in a.name and "Helper" not in a.name]
    only = os.environ.get("ACTIONS", "").split()
    for a in acts:
        key = "clip" if path.endswith(".fbx") else a.name
        if only and key != "clip" and key not in only:
            continue
        if key != "clip":
            for t in list(arm.animation_data.nla_tracks):
                arm.animation_data.nla_tracks.remove(t)
            arm.animation_data.action = a
            if a.slots:
                arm.animation_data.action_slot = a.slots[0]
        f0, f1 = (int(round(x)) for x in a.frame_range)
        w = TO_GLTF @ np.array(arm.matrix_world)
        fr = []
        for f in range(f0, min(f1, f0 + int(os.environ.get("MAX_FRAMES", "400"))) + 1):
            scene.frame_set(f)
            fr.append([w @ np.array(b.matrix) for b in arm.pose.bones])
        data["a:" + key] = np.array(fr, np.float32)
    data["pose_bones"] = [b.name for b in arm.pose.bones]
    np.savez_compressed(out, **data)


if __name__ == "__main__":
    kind, folder = sys.argv[1:3]
    for p in sys.argv[3:]:
        name = os.path.basename(p).split(".")[0]
        (read_mesh if kind == "mesh" else read_anim)(p, os.path.join(folder, name + ".npz"))
