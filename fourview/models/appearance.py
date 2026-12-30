"""Project the input photos onto visible triangles and pack a printable-size glTF."""

import io

import cv2 as cv
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from ..diagnostics import compare
from ..native import rasterize
from .pose import project


def raster(mesh, o, p, k):
    uv, z, R = project(mesh.vertices, o, p, k)
    zbuf, face = rasterize(mesh, uv, o.mask.shape, z)
    fg = face >= 0
    dist = o.dim / (np.exp(p[3]) * k)
    d = dist / (1 + zbuf * k / o.dim)
    d[~fg] = 0.0
    return uv, dist / (1 + z * k / o.dim), d, R


def encode(array):
    return cv.imencode(".png", array)[1].tobytes()


def diagnostics(f, body, scale):
    files = {}
    quality = []
    for i, (o, p) in enumerate(zip(f.obs, f.cams)):
        uv, z, d, R = raster(body, o, p, f.k)
        seen = d > 0
        quality.append(compare(files, i, o.rgb, o.mask, seen))
        files[f"depth/{i}.png"] = encode(np.uint16(np.round(d * scale).clip(0, 65535)))
    return files, quality


def paint(f, m):
    v = m.vertices
    t = m.faces
    base = v[:, 2] < -837.8
    col = np.zeros_like(v)
    sum_w = np.zeros(len(v))
    widths = []
    patches = []
    maps = []
    weights = []
    for i, (o, p) in enumerate(zip(f.obs, f.cams)):
        uv, z, d, R = raster(m, o, p, f.k)
        h, w = d.shape
        x, y = np.rint(uv).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        dist = cv.distanceTransform(o.mask, cv.DIST_L2, 5)
        cosine = (m.vertex_normals @ R[2]).clip(0, 1)
        good = (
            (abs(z - d[y, x]) < np.clip(3 / np.exp(p[3]), 6, 24))
            & inside
            & (~base)
            & (dist[y, x] > 1.35)
        )
        wt = good * cosine**3 * np.clip((dist[y, x] - 1) / 4, 0, 1)
        col += o.rgb[y, x] * wt[:, None]
        sum_w += wt
        weights.append(wt[t].min(1))
        # Store only the masked subject, without image metadata.
        a, b, bw, bh = cv.boundingRect(o.mask)
        rgb = o.rgb.copy()
        rgb[dist < 1.2] = 0
        patch = cv.copyMakeBorder(rgb[b : b + bh, a : a + bw], 4, 4, 4, 4, cv.BORDER_CONSTANT)
        patches.append(patch)
        maps.append(uv + [4 - a + sum(widths), 4 - b])
        widths.append(bw + 8)
    known = sum_w > 0.0005
    if known.sum() < 100:
        raise ValueError("色を抽出できませんでした。写真の背景を確認してください。")
    col[known] /= sum_w[known, None]
    miss = ~known & ~base
    if miss.any():
        col[miss] = col[known][cKDTree(v[known]).query(v[miss])[1]]
    col[base] = [56.0, 68.0, 80.0]
    # Face assignment requires visibility for all corners. Unseen regions get a colour swatch.
    W = np.stack(weights, 1)
    use = W.max(1) > 0.002
    sel = W.argmax(1)
    H = max(p.shape[0] for p in patches)
    width = max(512, sum(widths))
    atlas = np.zeros((H + 264, width, 3), np.uint8)
    for i, pat in enumerate(patches):
        off = sum(widths[:i])
        atlas[: pat.shape[0], off : off + pat.shape[1]] = pat
    # 4 bits/channel, one 4 x 4 swatch per colour.
    keys = np.arange(4096)
    lut = np.uint8(np.stack([keys // 256, keys // 16 % 16, keys % 16], 1) * 17)
    atlas[H + 4 : H + 260, :256] = lut.reshape(64, 64, 3).repeat(4, 0).repeat(4, 1)
    pal = (np.round(col[t].mean(1) / 17).astype(int) @ [256, 16, 1]).clip(0, 4095)
    sel[~use] = len(maps) + pal[~use]
    # Duplicate vertices only along UV seams.
    keys = sel[:, None] * len(v) + t
    unique, ix = np.unique(keys.ravel(), return_inverse=True)
    photo = unique // len(v)
    index = unique % len(v)
    coords = np.empty((len(index), 2))
    for i, uv in enumerate(maps):
        ok = photo == i
        coords[ok] = uv[index[ok]] + 0.5
    ok = photo >= len(maps)
    pk = photo[ok] - len(maps)
    coords[ok] = np.c_[4 * (pk % 64) + 2, H + 6 + 4 * (pk // 64)]
    coords /= np.array([width, H + 264])
    coords[:, 1] = 1 - coords[:, 1]
    coverage = 100 * m.area_faces[use].sum() / m.area_faces[(~base[t]).any(1)].sum()
    return dict(
        index=index,
        uv=coords,
        faces=ix.reshape(-1, 3),
        atlas=atlas,
        rgb=np.uint8(col.clip(0, 255)),
        coverage=round(float(coverage), 2),
    )


def glb(m, painted):
    # STL in mm with +Z up; glTF in metres with +Y up, facing +Z.
    transform = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    idx = painted["index"]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(painted["atlas"]), roughnessFactor=0.88, metallicFactor=0.0
    )
    vis = trimesh.visual.TextureVisuals(uv=painted["uv"], material=mat)
    part = trimesh.Trimesh(
        m.vertices[idx] @ transform * 0.001,
        painted["faces"],
        vertex_normals=m.vertex_normals[idx] @ transform,
        visual=vis,
        process=False,
    )
    data = part.export(file_type="glb")
    scene = trimesh.load(io.BytesIO(data), file_type="glb", process=False)
    piece = next(iter(scene.geometry.values()))
    if (
        piece.visual.kind != "texture"
        or piece.visual.material.baseColorTexture is None
        or len(piece.faces) != len(m.faces)
        or abs(scene.extents[1] * 1000 - m.extents[2]) > 0.002
    ):
        raise ValueError("GLBのテクスチャまたは寸法を確認できません。")
    return data
