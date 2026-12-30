# 外部ソフトウェアと素材

この文書は出典とライセンスの区分を示します。本体のライセンスを定めるものではありません。

## 実行時に導入するソフトウェア

依存ライブラリはソースツリーやZIPには同梱せず、利用環境でインストールします。表は確認した配布版の主要な表記です。複合ライセンスの詳細は、実際に配布する版の各ライセンスファイルを確認してください。

| ライブラリ | 確認した版 | 主なライセンス |
| --- | --- | --- |
| [NumPy](https://pypi.org/project/numpy/2.3.5/) | 2.3.5 | BSD-3-Clause ほか |
| [Pillow](https://pypi.org/project/pillow/13.0.0/) | 13.0.0 | MIT-CMU |
| [SciPy](https://pypi.org/project/scipy/1.17.0/) | 1.17.0 | BSD-3-Clause ほか |
| [scikit-image](https://pypi.org/project/scikit-image/0.26.0/) | 0.26.0 | BSD-3-Clause ほか |
| [trimesh](https://pypi.org/project/trimesh/5.2.6/) | 5.2.6 | MIT |
| [opencv-python-headless](https://pypi.org/project/opencv-python-headless/4.11.0.86/) | 4.11.0.86 | Python用パッケージ構築部分はMIT、OpenCV本体はApache-2.0。付属バイナリに別条件あり |
| [manifold3d](https://pypi.org/project/manifold3d/3.5.5/) | 3.5.5 | Apache-2.0、平面の押し出しと立体の和・差 |
| [ONNX Runtime](https://pypi.org/project/onnxruntime/1.32.0/) | 1.32.0 | MIT、追加モデル使用時 |
| [ReportLab](https://pypi.org/project/reportlab/4.4.9/) | 4.4.9 | BSD系、台紙出力時 |
| [Playwright](https://pypi.org/project/playwright/1.62.0/) | 1.62.0 | Apache-2.0、画面試験用 |

Python、C++コンパイラ、Chromiumも別途用意します。実行ファイル、Dockerイメージ、仮想環境などを配布する際には、依存先の再配布条件を改めて確認してください。例えば、検証に使ったOpenCVのwheelの LICENSE-3RD-PARTY.txt は、同梱のFFmpegにLGPL-2.1を掲げています。NumPyとSciPyのwheelにも数値計算用の外部ライブラリが含まれます。

## 背景除去

- [U²-Net](https://github.com/xuebinqin/U-2-Net) は Xuebin Qin らの研究です。リポジトリのライセンスは [Apache-2.0](fourview/weights/LICENSE-U2NET.txt) です。
- ONNX変換版の配布元は [rembg](https://github.com/danielgatis/rembg) です。リポジトリのライセンスは [MIT](fourview/weights/LICENSE-rembg.txt) です。
- これらのコードのライセンスだけでは、重みと学習素材のすべての権利は確認できません。重みは同梱せず、希望者が配布元の条件を確認して個別に導入する構成です。ファイルの出典と照合値は [NOTICE](fourview/weights/NOTICE.txt) に記録しています。

## CAD曲面出力の追加依存関係

`requirements-cad.txt` で任意にインストールします。バイナリは同梱しません。

- [libigl 2.6.3](https://pypi.org/project/libigl/2.6.3/) の[本体](https://github.com/libigl/libigl)は主にMPL-2.0です。別条件のモジュールもあります。Fourview3Dの曲面出力では `qslim` と `point_mesh_squared_distance` を使用します。
- [cadquery-ocp 7.8.1.1.post1](https://pypi.org/project/cadquery-ocp/7.8.1.1.post1/) は [Open CASCADE Technology](https://dev.opencascade.org/license) のPythonバインディングです。OCCTはLGPL-2.1と追加例外の条件があります。バインディングや同梱ライブラリの条件も各配布元で確認してください。
- [VTK 9.3.1](https://pypi.org/project/vtk/9.3.1/) はcadquery-ocpの依存先です。主なライセンスはBSD系です。

## 合成画像、写真、3Dデータ

`fourview/examples/` の15枚は、プロジェクト内の手続き生成によるピックアップ車、回転体のボトル、着衣のマネキンを仮想撮影したものです。実写写真や利用者の画像を含みません。幾何学的なモデルから生成したテスト用データで、実機での性能を保証しません。

マーカーモードの見本は `fourview/board_example.py` で段付きブロックとOpenCVのArUcoマーカーを描画し、実行時に生成します。

実在の人物、ロゴ、工業製品などに関する利用許諾は、ソフトウェアの利用条件とは別です。入力写真や出力形状を公開するときは、撮影者・被写体・製品の権利や契約条件を確認してください。
