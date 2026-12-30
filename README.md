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
