"""Common command line for all reconstruction profiles."""

import argparse
import json
from pathlib import Path

from .engine import PROFILES, reconstruct


def main():
    p = argparse.ArgumentParser(prog="python -m fourview")
    sub = p.add_subparsers(dest="target", required=True)
    web = sub.add_parser("serve", help="共通画面を起動")
    web.add_argument("--port", type=int, default=8787)
    web.add_argument("--initial", choices=PROFILES, default="lens")
    for kind, profile in PROFILES.items():
        cmd = sub.add_parser(kind, help=profile.name)
        cmd.add_argument("folder", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
        if kind != "figure":
            cmd.add_argument(
                "--mixed",
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help="平面と曲面の境界を補正（標準で有効、肉厚指定を除く）",
            )
            cmd.add_argument(
                "--features",
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help="内部の特徴線と対称性を使って補正（既定は曲面補正に連動）",
            )
        if kind in ("board", "objects"):
            cmd.add_argument(
                "--edges",
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help="内部エッジで平面・角・開口を補正（台紙では標準）",
            )
            cmd.add_argument("--hollow", action="store_true", help="支持された開口を推定空洞につなぐ")
        if kind == "board":
            cmd.add_argument(
                "--flip-last",
                action="store_true",
                help="最後の写真だけ対象を前後軸まわりに裏返して底面を撮影",
            )
        elif kind == "figure":
            cmd.add_argument("--views", choices=[3, 4, 5], type=int, default=3)
            cmd.add_argument("--height", type=float, default=120, help="台座込み (mm)")
            cmd.add_argument("--stature", type=float, default=1700, help="靴込み身長 (mm)")
            cmd.add_argument("--legacy-order", action="store_true")
        else:
            cmd.add_argument("--length", type=float, required=True, help="既知の寸法 (mm)")
            cmd.add_argument("--limit", type=int, choices=[3, 4, 5], default=5)
            cmd.add_argument("--force", action="store_true")
        if kind == "lens":
            cmd.add_argument("--parallel", action="store_true")
        if kind == "objects":
            cmd.add_argument("--axis", choices=["longest", "x", "y", "z"], default="longest")
            cmd.add_argument(
                "--mode", choices=["auto", "round", "lathe", "plate", "hull", "vessel"], default="auto"
            )
            cmd.add_argument("--wall", type=float)
            cmd.add_argument("--bottom", type=float)
    args = vars(p.parse_args())
    target = args.pop("target")
    if target == "serve":
        from .web import serve

        serve(**args)
        return
    try:
        out = args.pop("out")
        folder = args.pop("folder")
        result = reconstruct(target, folder, **args)
        result.save(out)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            dict(
                target=target,
                status=result.status,
                used=result.used,
                next_shot=result.report.get("next_shot"),
                size_mm=result.mesh.extents.round(3).tolist(),
                output=str(out),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
