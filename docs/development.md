# 開発の引き継ぎ

## 現在の構成

既存の統合版のカメラ・形状補正を含む実装を基準にしています。ミニカー、一般物体、着衣の人物の3種類が通常の復元対象です。Python API は `fourview.reconstruct(target, source, **options)` です。

| パス | 役割 |
| --- | --- |
| `fourview/engine.py` | 対象の登録、共通の復元API |
| `fourview/capture.py`、`background.py`、`outline.py` | 読み込み、背景除去、輪郭処理 |
| `fourview/geometry.py`、`geometry.cpp`、`native.py` | 投影、ヤコビ行列、可視面と輪郭の判定 |
| `fourview/refine.py` | カメラと形状の追加調整 |
| `fourview/models/` | 対象に固有の形状、姿勢、初期値 |
| `fourview/mesh.py`、`result.py` | 寸法、STL再読込、データ保存 |
| `fourview/web.py`、`app.html`、`__main__.py` | ローカル画面とCLI |
| `fourview/examples/`、`checks/` | 合成画像とテスト |
| `tools/` | 撮影台紙と追加モデルのローカル導入 |

撮影枚数を増やさずに精度を上げるのが開発方針です。投影・輪郭・メッシュ検査は各対象に共通化し、対象固有の仮定はモデル側に置いています。Gitの履歴に写真や実物由来の形状が入らないよう、手元の入力は `private/`、結果は `output/` に保存します。これらと学習済み重みはGitの追跡対象から除外しています。

## テスト

ルートでREADMEの仮想環境を有効にして実行します。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s checks -v
```

重みを導入していない状態では、実ファイルの読み込みテストだけがスキップされます。モデルなしのエラー、背景推定、投影の微分、対象別の復元、STL・GLBの再読込は通常テストに含まれます。

ブラウザー試験は任意です。Chromiumのある環境で実行します。テスト用のHTTPサーバーはループバック上で起動し、各対象の合成画像を使います。

```sh
python -m pip install 'playwright>=1.50,<2'
CHROMIUM=/usr/bin/chromium python -m checks.test_browser
```

追加機能の依存関係をまとめて導入する場合は `python -m pip install -r requirements-optional.txt` を実行します。モデル本体とChromiumは含みません。

## A4マーカーの実験ツール

```sh
python -m pip install 'reportlab>=4,<5'
python -m tools.board pdf output/board.pdf
python -m tools.board detect private/oblique.jpg
```

A4横、100%で印刷し、定規で100 mmの検査線を確認します。24 mm角の ArUco DICT_4X4_50 を8個配置しています。斜めの撮影では横・縦に広がる4個以上が必要です。真上に近い画像や浅すぎる角度では推定を棄却します。推定値は JSON で表示します。

このツールは単体の姿勢確認用です。通常の3種類の復元処理にカメラ姿勢を渡す機能は未接続です。別途検証したノズルの復元では人手で特徴点を指定し、専用形状を当てはめました。汎用の自動復元から同じCADが出力されるわけではありません。専用形状、実測画像の座標や研究用の重いデータはこのツリーに含めていません。

## 次の実験

マーカーの有無を切り替え、同じ入力枚数でカメラ外部パラメータを比較するのが次の候補です。対象物を固定した合成データで姿勢と長さの誤差を分けて測り、未使用視点の投影、不可視面、出力形状も評価します。人物では被写体自身の動きとカメラの移動を分離する必要があります。
