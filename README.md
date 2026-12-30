# Fourview3D

写真3〜5枚と、台紙のマーカーまたは実測寸法を手がかりに、ミニカー、一般物体、着衣の人物の3D形状を推定します。推定形状を撮影方向に投影し、写真の輪郭に合うように形状とカメラを調整します。Linux上で動くローカル向けの試作です。Pythonのパッケージ名は既存の `fourview` を維持しています。

## 撮影用マーカー（任意）

[A4マーカー台紙をダウンロード（PDF）](https://github.com/mmer547/Fourview3D/raw/refs/heads/main/docs/Fourview3D-A4.pdf) · [PDFをプレビュー](docs/Fourview3D-A4.pdf)

**A4横・実際のサイズ（100%）** で印刷し、下端の目盛りが定規で100 mmになることを確認してください。中央の十字に被写体を置き、正面を「01 FRONT」に向けます。

**「マーカー」モード** では小物を台紙の上に固定し、同じレンズ・ズームで3〜5方向から撮影します。少なくとも1枚は台紙全体を斜め上から撮り、ほかもマーカーを1個以上入れてください。被写体の寸法を入力せず、カメラの姿勢・実寸・外形を自動で推定します。明るい背景と濃色の物体に適しています。

写真を `0.jpg` から順に置き、次のコマンドで復元できます。底面撮影の条件や精度の見方は[操作ガイド](docs/usage.md#マーカーで小物を復元する)にあります。従来のミニカー・一般物体・人物モードは台紙なしで使えます。

```sh
python -m fourview board private/photos --out output/board
```

## マーカー付きミニカー

[撮影マニュアル（A4・全3ページ）](docs/Fourview3D-Capture-Guide.pdf) · [スマホ版（HTML）](docs/Fourview3D-Capture-Guide.html)

台紙の配置図と5方向の撮影見本を掲載しています。スマホ版はダウンロードしてブラウザーで開くと、見本の拡大と撮影済みのチェックができます。

画面で「マーカー」→「台紙上の対象」→「ミニカー（2軸4輪）」を選びます。「見本を使う」で仮想撮影を試せます。正面、側面、上面と、台紙を広く写した斜め後方の計4枚を推奨します。台紙から縮尺を求め、車体と車輪を同時に合わせます。全長の入力は不要です。

```sh
python -m fourview board private/car --vehicle --out output/car
```

5枚目がある場合は `--holdout-last` で最後の写真を検証用に分けられます。[撮影と結果の読み方](docs/usage.md#台紙でミニカーを復元する)

## STEP出力

4モード共通で、ローカル画面の「出力形式」から「STL ＋ STEP」を選べます。生成後に「STEPを保存」で直接ダウンロードでき、ZIPにも含まれます。CLIでは復元コマンドに `--step` を追加します。以前の結果も写真を再処理せずに変換できます。

```sh
python -m fourview step output/model.stl --out output/model.step
```

CADで面を選択して編集する場合は、通常のセットアップ後に追加ライブラリを導入し、「STL ＋ STEP（CAD曲面）」を選びます。平面・円筒面または平面・自由曲面を推定し、Open CASCADEで読み戻して確認します。

```sh
python -m pip install -r requirements-cad.txt
python -m fourview step output/model.stl --cad --out output/surfaces.step
```

CAD曲面では向きのそろった自由曲面を統合し、貫通穴、止まり穴、開口、フィレット、円筒を検出します。復元時に検出した設計要素とSTEPの面番号を `cad-features.csv` に出力します。円筒に近い自由形状には候補の印を付けます。[設計要素の読み方](docs/usage.md#設計要素を確認する)

出力はmm単位のSTEP AP214です。通常の `--step` は多面体を維持します。`--cad` と `--cad-fine` は曲面近似を試み、検査に通らないときは多面体に戻します。設計履歴は含みません。[設定と制限、Pythonでの使用方法](docs/usage.md#step出力)

## 寸法を編集できるCADモデル

「CAD曲面」と「CAD曲面・精細」では、検査に通ったモデルに `model.fvparam.json` と `parameters.csv` が付きます。穴径や開口の幅・高さ、フィレット半径などを指定してSTEPを再生成できます。自由曲面では円筒候補の径と軸間距離を目標値として扱います。すでにあるSTLからも作れます。

```sh
python -m fourview parametric private/part.stl --out output/base
python -m fourview rebuild output/base/model.fvparam.json --set model.scale=1.05 --out output/edited
```

[部位別の編集・Python API・FreeCADでの操作](docs/parametric.md)

## 特徴線と対称性による補正

ミニカー・一般物体・マーカーの各モードで、撮影済みの画像の内側に見える稜線や面の境界を使います。左右がよく似た形状では、見えている側の修正を反対側にも反映します。直線で囲まれた開口では、向かい合う縁の間隔を測り直します。

ローカル画面の「内部の特徴線と左右対称性で形状を補正」で切り替えます。前回の平面・曲面補正と比較するには `--no-features` を指定してください。対称性は初期形状からの推測です。左右で異なる部品や隠れた流路を確定することはできません。[確認画像と判定の読み方](docs/usage.md#特徴線と対称性)

## 平面と曲面が混じる部品

ミニカー、一般物体、マーカーの各モードで、復元に使用した写真から面の境界と丸みを推定します。追加撮影は不要です。角丸の筐体には直線と円弧を組み合わせた形状を当てはめます。自由形状では、平面を保つ制約を加えながら局所的な変形を調整します。

ローカル画面の「平面を保ちながら曲面を補正」で切り替えられます。CLI で同じ枚数の旧方式と比較するときは、同じ設定で出力先を変えて `--no-mixed` を指定してください。[使い方と制限](docs/usage.md#平面と曲面の補正)

## 平面・角・開口の復元

**内部エッジ** は写真の被写体領域の内側にある明暗の境界です。マーカーモードでは、同じ写真の内部エッジから、直線的な段差や開口の縁を探します。カメラの推定結果を使って他の視点と照合し、条件が合うときに面と角を補正します。一般物体では任意で有効にできます。写真は追加不要です。

通常は検出した開口をくぼみとして表現します。中空であると分かっている部品には「開口を推定した空洞につなぐ」を指定できます。内部形状と肉厚には仮定が入ります。[設定と対応範囲](docs/usage.md#内部エッジによる補正)をご覧ください。

## 起動

Linux x86-64、Python 3.12、g++（C++17）で確認しています。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r fourview/requirements.txt
sh start-fourview.sh
```

[ローカル画面](http://127.0.0.1:8787/) で対象を選び、「見本を使う」から「3Dモデルを生成」に進みます。見本はすべて合成画像です。処理にはCPUを使います。初回にC++部分をビルドします。

CLIで一般物体の見本を試す場合は、保存先に空のディレクトリか新しいパスを指定します。

```sh
python -m fourview objects fourview/examples/objects --length 80 --axis z --out output/bottle
```

- ミニカーと一般物体はSTL、人物はSTLと色付きGLBなどを出力します。STLの寸法はmmです。
- 単色背景か透過PNGを推奨します。複雑な背景に使う学習済みモデルは任意です。[追加手順](#背景除去の追加モデル)をご覧ください。
- 写っていない面と内部の推定には限界があります。輪郭の一致率だけでは3D形状の精度を判定できません。
- 入力と保存データはローカルで管理してください。人物は撮影・利用への同意を確認してください。ZIPには写真由来の画像やテクスチャが含まれます。

## ガイド

| 資料 | 内容 |
| --- | --- |
| [操作ガイド](docs/usage.md) | 撮影順、入力形式、CLI、Python API、精度指標 |
| [理論と参考文献](docs/theory.md) | 微分可能レンダリングと輪郭の制約 |
| [開発の引き継ぎ](docs/development.md) | 実装の位置、テスト、マーカー撮影、今後の課題 |
| [外部ソフトウェアと素材](THIRD_PARTY.md) | 依存関係、重み、合成見本の出典 |

## 背景除去の追加モデル

重みファイルは同梱していません。利用条件を確認したうえで、必要な場合だけ [rembg の配布ファイル](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) を自分の環境に保存してください。仮想環境を有効にし、保存場所に合わせて次を実行します。

```sh
python -m pip install 'onnxruntime>=1.20,<2'
python -m tools.install_background /path/to/u2netp.onnx
python -m unittest checks.test_plus.PlusTests.test_weights
```

導入ツールは指定ファイルのSHA-256を確認し、既存ファイルを上書きしません。起動時や写真処理時に重みを取得する通信はありません。反映にはアプリを再起動してください。

## ライセンス

Fourview3D のソースコード、ドキュメント、テスト、合成見本画像は [Apache License 2.0](LICENSE) の下で提供します。外部ライブラリと別途取得する学習済みモデルには、それぞれの利用条件が適用されます。出典と条件は [第三者の著作物](THIRD_PARTY.md) を参照してください。
