# 寸法を変えてCADを再生成する

同じ仕組みをマーカー、ミニカー、一般物体、人物に使います。形状から認識できた寸法が対象になります。元の設計図や製造公差は別途確認してください。

## 寸法モデルを作る

[通常のセットアップ](../README.md#起動)後に、同じ環境で `python -m pip install -r requirements-cad.txt` を実行します。

- 写真から作る場合はブラウザーの「CAD曲面」または各復元コマンドの `--cad` や `--cad-fine` を使います。曲面モデルが検査を通ると自動で寸法モデルがZIPまたは出力フォルダーに入ります。多面体に戻った場合は入りません。
- 既存のSTLから作る場合は次のコマンドを使います。長さの単位はmmです。精細版には `--cad-fine` を追加できます。直接STEPを1ファイルだけ作る `fourview step` も従来どおり使えます。

```sh
python -m fourview parametric private/part.stl --out output/base
```

| ファイル | 内容 |
|---|---|
| `model.fvparam.json` | 再生成用の原形状、初期値、現在値。これ1つで編集できます。元写真は含みません。 |
| `parameters.csv` | 編集できる寸法名、値、単位、初期値、直接寸法か目標値かの一覧。閲覧用です。 |
| `cad-features.csv` | 検出した要素と対応するSTEP面の番号。検出時のみ出力します。 |
| `model.step` | 現在の寸法を反映したソリッド。写真から作った人物モードの初回だけ `figure.step` です。 |
| `cad-report.json` | 単独の生成・再生成コマンドでの検査結果。写真からの初回生成では復元レポートの `step` に入ります。 |

## 寸法を編集する

`parameters.csv` の1列目で使える名前を確認します。次は全体を1.05倍にする例と、矩形開口の幅・高さを同時に指定する例です。実際のモデルにある名前を使ってください。

```sh
python -m fourview rebuild output/base/model.fvparam.json --set model.scale=1.05 --out output/larger
python -m fourview rebuild output/base/model.fvparam.json \
  --set OPENING_005.width=12.6 --set OPENING_005.height=4.3 --out output/edit
```

- 値は絶対寸法です。指定しなかった項目は前回値を引き継ぎます。毎回、保存した基準形状から計算するので変形を重ねた誤差を避けられます。元に戻すには初期ファイルか初期値を使います。出力先は毎回新しいフォルダーにします。
- `model.scale` は0.1〜10の倍率で、局所寸法を設定した**後**に全座標に掛けます。例として幅12 mmと倍率1.05を同時に指定すると最終幅は12.6 mmになります。
- `direct` は矩形の対向壁間の幅と高さ、丸穴や円筒の直径、独立した底面を持つ止まり穴の深さ、2平面に接するフィレットの半径です。矩形は壁法線の主軸がX、Y、Zの順になるよう幅、高さを割り当てます。穴の中心を維持し、対向壁を半分ずつ動かします。複雑な開口など、形状が定まらない箇所は項目に含めません。
- `nominal` は円筒に近い自由曲面の径と、近くにある平行な円筒候補同士の軸間距離です。軸方向に重なりがある離れた候補を近い組から選びます。軸間距離の変更では対を同じ量ずつ反対向きに動かします。候補の意味や組み合わせは位置を見て確認してください。周辺の曲面も滑らかに変形し、元の真円からのずれが残ります。CSVの半径・中心は目標値です。変更後の面から測った値と差が出ます。指定可能範囲は初期値の±20%以内で、形状によって小さな変更でも失敗します。
- 局所寸法が取れない場合は全体倍率のみです。大きな変更で面同士の交差や辺の反転が起きると、検査で出力を止めます。STEPを読み戻してソリッドと位相を確認し、編集時は再分割した三角形の交差も調べます。接するだけの面や分割精度より小さい干渉は見逃す可能性があります。設計に使う場合はCADでも肉厚や干渉を確認してください。

## Pythonで一括変更する

```python
from pathlib import Path
from fourview.parametric import create_model, rebuild_model

base = create_model(Path("private/part.stl").read_bytes())
base.save("output/original")
changes = {k: v * 0.95 for k, v in base.model["values"].items() if k.endswith(".diameter")}
edited = rebuild_model(base.model, changes)
edited.save("output/new")
print(edited.report["faces"], edited.report["size_mm"])
```

## FreeCADで開く

LinuxのFreeCAD 1.0で動作を確認しました。FreeCAD側にFourview3Dの依存ライブラリを入れる必要はありません。寸法の再生成には、手元のFourview3D環境を外部プロセスとして使います。信頼できるモデルだけを読み込んでください。

1. リポジトリのルートで仮想環境を有効にして、次のようにFreeCADを起動します。既存のFreeCADプロセスは先に閉じます。

   ```sh
   export FOURVIEW3D_PYTHON="$(command -v python)"
   export FOURVIEW3D_ROOT="$PWD"
   freecad
   ```

2. FreeCADの「表示」からPythonコンソールを開き、以下を実行します。新しく作るときはファイルの場所を自分のものに置き換えてください。

   ```python
   import os, sys
   sys.path.insert(0, os.path.join(os.environ["FOURVIEW3D_ROOT"], "tools", "freecad"))
   import FourviewFeature as fv
   obj = fv.create("/absolute/path/model.fvparam.json")
   Gui.activeDocument().activeView().fitAll()
   ```

3. 既存の `.FCStd` を使うときは上の `import FourviewFeature as fv` まで実行してからファイルを開き、`create` の代わりに次を実行します。再度開いたときも編集前に有効化してください。ファイルを開いただけでは再生成処理は起動しません。

   ```python
   obj = fv.bind(App.ActiveDocument.getObject("Fourview"))
   ```

4. ツリーでFourview3Dを選択し、データタブの `FV_` から始まるプロパティを変更して再計算します。複数プロパティを変えるならコンソールでまとめて設定し、最後に `obj.Document.recompute()` を実行します。自由曲面は数十秒以上かかることがあります。再計算に失敗すると形状は前回成功時のままです。エラーになった値を戻して再計算してください。保存はFreeCADの「名前を付けて保存」を使います。

FCStd内のモデルは、Fourview3Dの再生成機能を結び付けた1個のFeaturePythonオブジェクトです。元のCADソフトのスケッチや押し出し履歴は復元しません。ほかのCADへ渡すSTEPには再生成機能が含まれないので、編集用ファイルも保管してください。
