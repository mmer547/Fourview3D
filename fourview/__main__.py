"""Common command line for all reconstruction profiles."""

import argparse
import json
from pathlib import Path

from .engine import PROFILES, reconstruct


def cad_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cad",
        action="store_const",
        dest="cad",
        const="standard",
        default=False,
        help="平面・円筒面・自由曲面を認識したSTEPを出力",
    )
    group.add_argument(
        "--cad-fine",
        action="store_const",
        dest="cad",
        const="fine",
        default=False,
        help="自由曲面に多くの面を使う精細版のSTEPを出力",
    )


def main():
    p = argparse.ArgumentParser(prog="python -m fourview")
    sub = p.add_subparsers(dest="target", required=True)
    web = sub.add_parser("serve", help="共通画面を起動")
    web.add_argument("--port", type=int, default=8787)
    web.add_argument("--initial", choices=PROFILES, default="lens")
    convert = sub.add_parser("step", help="保存済みSTL（mm）をSTEPに変換")
    cad_options(convert)
    convert.add_argument("stl", type=Path)
    convert.add_argument(
        "--out", type=Path, required=True, help="新規の .step または .stp ファイル"
    )
    convert.add_argument(
        "--step-tolerance", type=float, default=0.0, help="簡略化量（mm、0で無効）"
    )
    fit = sub.add_parser("parametric", help="STL（mm）から寸法モデルとSTEPを生成")
    fit.add_argument("stl", type=Path)
    fit.add_argument("--cad-fine", action="store_true")
    rebuild = sub.add_parser("rebuild", help="寸法モデルからSTEPを再生成")
    rebuild.add_argument("source", type=Path)
    rebuild.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="絶対寸法（mm）または全体倍率。複数指定可",
    )
    for action in (fit, rebuild):
        action.add_argument("--out", type=Path, required=True)
    for kind, profile in PROFILES.items():
        cmd = sub.add_parser(kind, help=profile.name)
        cad_options(cmd)
        cmd.add_argument("folder", type=Path)
        cmd.add_argument("--step", action="store_true", help="STLに加えてSTEPソリッドを出力")
        cmd.add_argument(
            "--step-tolerance", type=float, default=0.0, help="STEPだけを簡略化（mm、0で無効）"
        )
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
                "--holdout-last",
                action="store_true",
                help="最後の写真を復元から除外し、輪郭の一致率を別に検証",
            )
            cmd.add_argument(
                "--vehicle", action="store_true", help="台紙で2軸4輪車を復元。車の正面は01 FRONT"
            )
            cmd.add_argument(
                "--color",
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help="台紙の色を基準に明るい物体を抽出（ミニカーでは標準）",
            )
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
        if target in ("parametric", "rebuild"):
            from .parametric import create_model, rebuild_model

            if target == "parametric":
                model = create_model(
                    args["stl"].read_bytes(), quality="fine" if args["cad_fine"] else "standard"
                )
            else:
                changes = {}
                for option in args["set"]:
                    key, sep, value = option.partition("=")
                    if not key or not sep or key in changes:
                        raise ValueError("--set で寸法名と値を1つずつ指定してください。")
                    changes[key] = float(value)
                model = rebuild_model(args["source"].read_bytes(), changes)
            model.save(out)
            print(
                json.dumps(
                    dict(
                        output=str(out),
                        faces=model.report["faces"],
                        size_mm=model.report["size_mm"],
                        parameters=model.model["values"],
                    ),
                    ensure_ascii=False,
                )
            )
            return
        if target == "step":
            from .step import export_step

            if out.suffix.lower() not in (".step", ".stp"):
                raise ValueError("出力先に .step または .stp ファイルを指定してください。")
            data, info = export_step(
                args["stl"].read_bytes(), args["step_tolerance"], cad=args["cad"]
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(data)
            print(json.dumps(dict(output=str(out), **info), ensure_ascii=False))
            return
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
                **({"step": result.report["step"]} if result.step is not None else {}),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
