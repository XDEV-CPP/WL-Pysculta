"""青花瓷茶杯 —— 用 pysculta 内核生成，含几何与青花分色。

几何：一条闭合 (r, z) 轮廓绕 Z 轴旋转成形，轮廓同时走外壁、口沿、内壁，
      所以一次成型的杯子就是有壁厚的中空实体，不需要布尔挖空。
分色：按面心 (r, z, angle) 判定材质槽，画出弦纹、莲瓣、足圈。

运行：
  python examples/teacup.py [输出目录]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Main"))

from pysculta import ops  # noqa: E402
from pysculta.mesh import Mesh, make_material  # noqa: E402
from pysculta.primitives import revolve  # noqa: E402

# --------------------------------------------------------------------------- #
# 尺寸（mm）
# --------------------------------------------------------------------------- #

RIM_Z = 70.0          # 口沿高度
WALL = 2.5            # 壁厚
FOOT_R = 22.0         # 足圈外径
BELLY_R = 38.0        # 最大腹径

# 闭合轮廓：底部中心 -> 外壁 -> 口沿 -> 内壁 -> 内底 -> 回到中心
PROFILE = [
    (0.0, 1.5),       # 内底中心（比足圈低 1.5，形成圈足凹陷）
    (18.0, 1.5),      # 凹陷平面
    (20.0, 0.0),      # 圈足外沿落地
    (FOOT_R, 0.0),    # 圈足底
    (FOOT_R, 4.0),    # 圈足壁
    (26.0, 6.0),      # 足腹过渡
    (33.0, 18.0),
    (37.0, 35.0),
    (BELLY_R, 50.0),  # 最宽处
    (36.5, 62.0),
    (34.0, RIM_Z),    # 口沿外
    (31.5, RIM_Z),    # 口沿内（口沿宽 2.5）
    (34.0, 62.0),
    (35.5, 50.0),
    (34.5, 35.0),
    (30.0, 18.0),
    (23.5, 6.0),
    (19.5, 4.0),      # 内壁到内足
    (19.5, 4.0),
    (0.0, 4.0),       # 内底
]

SEGS = 128            # 圆周分段，越高口沿越圆


def densify(profile, max_len: float = 2.0) -> list[tuple[float, float]]:
    """Subdivide the profile so painted bands can resolve.

    Material is chosen per face, so a face that spans 8 mm of height can only
    ever be one colour.  Splitting long segments down to `max_len` is what lets
    a 1.5 mm 弦纹 stay a line instead of swallowing the whole shoulder.
    """
    out: list[tuple[float, float]] = []
    for i in range(len(profile)):
        r0, z0 = profile[i]
        r1, z1 = profile[(i + 1) % len(profile)]
        length = math.hypot(r1 - r0, z1 - z0)
        steps = max(1, int(math.ceil(length / max_len)))
        for k in range(steps):
            t = k / steps
            out.append((r0 + (r1 - r0) * t, z0 + (z1 - z0) * t))
    return out


# --------------------------------------------------------------------------- #
# 材质
# --------------------------------------------------------------------------- #

def porcelain_materials() -> list[dict]:
    """槽 0 白釉，槽 1 青花，槽 2 圈足露胎。"""
    return [
        make_material(name="porcelain-white", color=(0.955, 0.965, 0.955, 1.0),
                      metallic=0.0, roughness=0.06, ior=1.52),
        make_material(name="cobalt-blue", color=(0.085, 0.215, 0.560, 1.0),
                      metallic=0.0, roughness=0.08, ior=1.52),
        make_material(name="biscuit-foot", color=(0.780, 0.720, 0.630, 1.0),
                      metallic=0.0, roughness=0.55),
    ]


WHITE, BLUE, FOOT = 0, 1, 2


# --------------------------------------------------------------------------- #
# 青花分色
# --------------------------------------------------------------------------- #

def _sector_offset(angle: float, count: int) -> float:
    """Signed angle offset from the nearest of `count` evenly spaced centres."""
    step = 2.0 * math.pi / count
    k = round(angle / step)
    delta = angle - k * step
    while delta > math.pi:
        delta -= 2.0 * math.pi
    while delta < -math.pi:
        delta += 2.0 * math.pi
    return delta


def paint_blue_white(mesh: Mesh) -> Mesh:
    """Assign material slots from each face centroid (radius, height, angle).

    Inner and outer walls sit at almost the same radius, so position alone cannot
    tell them apart -- the face normal can.  A face whose normal points back
    toward the axis is inside the cup, and the inside of real blue-and-white ware
    is left plain white.
    """
    out = mesh.copy()
    out.materials = porcelain_materials()
    out.mats = [WHITE] * len(out.faces)
    centers = out.face_centers()
    normals = out.face_normals()
    for fi, c in enumerate(centers):
        r = math.hypot(float(c[0]), float(c[1]))
        z = float(c[2])
        ang = math.atan2(float(c[1]), float(c[0]))

        # inward-facing surface: interior of the cup, keep it plain
        if r > 1e-6:
            radial = np.array([c[0] / r, c[1] / r, 0.0])
            if float(np.dot(normals[fi], radial)) < -0.25 and z > 4.5:
                out.mats[fi] = WHITE
                continue

        slot = WHITE

        # 圈足：露胎，不施釉
        if z <= 4.2 and r >= 19.0:
            slot = FOOT

        # 足部弦纹（两道）
        elif 5.5 <= z <= 6.8 or 7.6 <= z <= 8.6:
            slot = BLUE

        # 腹部主纹：八瓣莲瓣（瓣间留白，青花讲究疏朗）
        elif 14.0 <= z <= 52.0:
            t = (z - 14.0) / (52.0 - 14.0)          # 0 底部, 1 顶部
            half = math.pi / 8.0 * 0.40             # 瓣底半角，只占扇区四成
            width = half * math.sin(math.pi * t) ** 0.7
            off = abs(_sector_offset(ang, 8))
            if off <= width:
                slot = BLUE
            # 瓣尖内描线
            elif off <= width * 1.35 and 0.62 < t < 0.80:
                slot = BLUE
            # 瓣间小点
            elif 0.16 < t < 0.22 and abs(off - half * 1.9) < 0.016:
                slot = BLUE

        # 肩部回纹带
        elif 53.0 <= z <= 57.0:
            if int((ang + math.pi) / (math.pi / 32.0)) % 2 == 0:
                slot = BLUE

        # 口沿下双弦纹
        elif 63.0 <= z <= 64.2 or 65.0 <= z <= 66.2:
            slot = BLUE

        out.mats[fi] = slot
    return out


# --------------------------------------------------------------------------- #
# 组装
# --------------------------------------------------------------------------- #

def build_teacup() -> Mesh:
    cup = revolve(densify(PROFILE, 1.6), SEGS)
    cup = paint_blue_white(cup)
    cup = ops.smooth(cup, 32.0)
    cup.tags["name"] = "teacup"
    return cup


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    cup = build_teacup()
    inv = cup.invariants()
    print(f"teacup WT={'ok' if inv['watertight'] else 'OPEN'} NM={inv['non_manifold_edges']} "
          f"V={inv['verts']} F={inv['faces']} g={inv['genus']} vol={inv['volume']:.1f} mm3")
    print(f"size {np.round(inv['size'], 2)} bbox {np.round(inv['bbox_min'], 2)}..{np.round(inv['bbox_max'], 2)}")

    counts = {i: sum(1 for m in cup.mats if m == i) for i in range(3)}
    total = sum(counts.values())
    for i, name in enumerate(("white glaze", "cobalt blue", "biscuit foot")):
        print(f"  slot {i} {name:14s} {counts[i]:5d} faces ({100 * counts[i] / total:.1f}%)")

    from pysculta.io.formats import export_bytes

    glb = export_bytes("teacup.glb", {"teacup": cup}, "mm", 32.0)
    (out_dir / "teacup.glb").write_bytes(glb)
    print(f"wrote {out_dir / 'teacup.glb'} ({len(glb)} bytes)")

    from pysculta.render import draw_svg, render_png

    for view in ("iso", "front"):
        png = render_png({"teacup": cup}, size=900, view=view, unit="mm")
        (out_dir / f"teacup_{view}.png").write_bytes(png)
        print(f"wrote {out_dir / f'teacup_{view}.png'}")

    svg = draw_svg({"teacup": cup}, unit="mm")
    (out_dir / "teacup.svg").write_text(svg, encoding="utf-8")
    print(f"wrote {out_dir / 'teacup.svg'}")


if __name__ == "__main__":
    main()
