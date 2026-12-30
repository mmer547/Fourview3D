# 開発の引き継ぎ

## 現在の構成

既存の統合版のカメラ・形状補正を含む実装を基準にしています。ミニカー、一般物体、着衣の人物の3種類に加え、台紙付きの小物には共通の board モードがあります。Python API は `fourview.reconstruct(target, source, **options)` です。

| パス | 役割 |
| --- | --- |
| `fourview/markers.py` | 共通の台紙配置、マーカー検出、カメラ校正 |
| `fourview/metric.py` | 台紙上の前景抽出、実寸の輪郭交差、位置合わせ、外形の推定 |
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

復元用の `board` と単画像の `tools.board detect` は同じマーカー検出・姿勢推定を使います。複数視点では縦横に広がるマーカーを持つ写真から、長辺を基準にした焦点距離を共有します。内部パラメータは画面中心の主点・正方画素・歪み補正済みを仮定します。マーカーが1個だけの写真は位置の誤差が大きくなる可能性があります。

台紙モードは対象別の形状モデルに依存しません。一般の画像入力、投影、輪郭微分、STL検証、結果保存と画面を再利用します。写真を独立に処理する前に複数枚のマーカーを読むため、`metric.estimate` にバイト列の取得関数を渡します。検出が済んだ姿勢とマスクから再計算する場合は `metric.reconstruct_masks` が幾何処理の入口です。

1. 台紙の十字付近を探索し、マーカー領域を除外して前景を得ます。背景がつながる場合は局所的な明暗の変化で分離し、GrabCutで境界を調整します。
2. 各輪郭の符号付き距離を水平断面に射影し、全視点の内部にある領域を求めます。粗い外形に対して `refine.Observation` の輪郭微分で台紙上の並進と回転を推定します。裏返し時は推定した高さを使います。
3. 細かな格子で再構成し、各画素の視線が立体に入る点と出る点から、輪郭を維持するために必要な外寸を見積もります。各軸で極端な0.2%を除き、切り詰めは各面で元の寸法の10%までです。細い突起が落ちる場合があります。
4. 最大の連結部分を使い、閉じた単一のSTLを検査して再投影します。`board.hull_size_mm` は外寸の補正前です。`board.placement_xy_mm_yaw_rad` は裏返し変換の手前で適用する平面内の移動量と回転角です。

`checks/test_metric.py` では寸法既知の合成画像から、寸法、焦点距離、少数マーカーでの推定、底面の置き直し、退化した入力の棄却を検証します。実写や対象固有のCADは同梱していません。

## 次の実験

撮影位置の異なる未使用視点で評価し、見えない凹みと薄い部分の精度を測ります。マーカーが少ない写真でのレンズ歪み、動く人物の姿勢差は別途検証が必要です。
