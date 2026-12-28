# Summer Delta Attention V3　実験と再現手順

[英語論文](../../papers/v3/SDA-v3-EN.pdf)と[LaTeX原稿](../../papers/v3/SDA-v3-EN.tex)を同梱。既存のパッケージAPIは変更していない。V3 はこの研究原稿の版名である。本体コードは研究用の NumPy 実装で、学習済みの言語モデルや GPU カーネルを含まない。

## 何を修正したか

1. 補題1で Top-m の第 m 位を枝刈りの基準に変更。定理26では有効候補が空なら実効ゲートを0にする。定理29は単位キーでのチャンク逆行列ノルム、定理30は球面キーと線形信号＋独立ノイズの有限長の期待再構成誤差を扱う。因果的な読み出しを別途実装した。
2. 固定保存予算で、アーカイブから追い出された記録と、格納を見送った記録だけを状態へ一度ずつ書く。最後に任意で、保持分を使い状態を事前値としたリッジ回帰を行う。比較側にも追加10件とリッジ回帰、独立したゲート調整を与えた。
3. 強いノイズで固定ゲートが負けるため、全候補と「記録なし」の尤度を使う方式を追加した。続いて直近32件を使う方法を試し、ノイズが毎回変わると破綻したため、一定ノイズと独立ノイズの両仮説を比較する方法を検証した。

## 読む順番

- 表5　元の16シードの同一予算比較。512件で旧版と追加10件のKVの差はほぼゼロ。
- 表6　独立した64シード、キー32次元、値16次元、半数保持。低～中ノイズ3段階を平均し、6対比較をHolm補正。Pは改訂版、Kは10件多く保存できる回帰付きKV。Pが有利なのはこの平均であり全ノイズ水準での保証ではない。
- 表7　強いノイズを開発条件に加え、別の64シードで検証。候補全体を使うとPは改善するがKも改善する。
- 表8　さらに別の32シードで、履歴が有効かを判定する読み出しを検証。強いノイズが続くとKが有利。毎回変わる場合は履歴なしがわずかに良い。
- MSEは1成分あたりの二乗誤差で小さいほど良い。異なるシード群の値を引いて改善量にしない。95%区間の単位はクエリではなく乱数シード。履歴実験は各シード内で系列長3種と信号2種を平均した。いずれも合成データ、書き込み後の既出対象の再構成。新しい文書や未知の言語タスクに対する汎化は未検証。
- 保存容量は主要配列だけを数えた。Kの回帰行列は読出し時に再計算可能として永続容量には含めない。後段の尤度参照表、履歴、作業メモリは別。ピークRAM、GPU速度、学習性能の比較ではない。

## 最小の使用例

Python 3.12.16で確認。最小実装には NumPy、SciPy と data/locked.json、data/scales.json が必要。以下はこのディレクトリ（research/sda_v3）で実行する。

~~~python
import numpy as np
from sda_v3 import DiscardMemory
rng = np.random.default_rng(45)
mem = DiscardMemory(n=512, seed=17)
k = rng.normal(size=(512, 32))
v = rng.normal(size=(512, 16))
for x, y in zip(k, v):
    mem.write(x, y)
mem.seal()
print(mem.payload_bytes)                 # 102400
print(mem.read(k[0], mode="fixed"))      # 表6のP
mem.reset_history()
print(mem.read(k[0], mode="adaptive"))   # 表8のP
~~~

対応長は128、512、2048。保持率1/2、FP64。内部でキーを単位化し、N件の書き込み後に一度だけ seal を呼ぶ。追記や同一キーの上書きは未対応。uniform は履歴なし。adaptive は同一クエリ列でのみ履歴を共有する。別の列に移る前に reset_history を呼ぶ。モデル評価のために合成データに合わせた設定であり、入力分布が変わる場合は再調整が必要。

## 再現

保存済みの結果を残すには別の作業コピーで実行する。スクリプトはそのフォルダ内の対応するCSVやJSONを再生成する。データ取得やネットワーク接続は不要。依存パッケージは先に用意する。

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../experiment.py
python study.py gate rate fit lock test
python posterior.py fit test
python history.py
python robust.py
python figures.py  # papers/v3/ の図を再生成
python sda_checks.py
python check_sda_math.py
python verify_runtime.py
~~~

調整済みパラメータで評価だけを再現する場合、study.py と posterior.py の引数をそれぞれ test のみに変更する。旧CSVのバイト一致は環境に依存する。新しい実験用に保存した各 protocol.txt と .sha256 はローカルな評価条件の記録。公開事前登録や時刻証明ではない。リポジトリ収録時に protocol.txt の行末空白1個を除き、対応するチェックサムを更新した。末尾の改行直前に半角空白を戻すと、実験時の SHA-256 は b202fecea0ca58e9c8adeb49703d8e26ab3975532430dba8336ddd146b129396 になる。

## 結果ファイル

- data/legacy_matched.csv と legacy_ci.csv は旧版16シード。ひとつ上の階層の元実験CSVは旧版の保存済みデータとバイト一致した。
- data/test.csv は表6の一次集計前の行。R0は従来式、directは採用時の出力を値そのものに変更、R1はゲート変更、R1tは全件更新の率を再調整。sameRateはR2と同じ率で全件更新、R2は非保持分だけ更新。MはR2のゲート再調整、Pは最終の回帰選択も含む。Kは調整した回帰付きKV、KVはゼロフォールバックでゲートを調整。correct_accept と false_accept はゲート0.5以上を受理とした全クエリ中の割合。primary.csv が主要6比較。alpha=0.4またはsigma=1.5はこの段階では追加検証のみ。
- posterior.csv、history.csv、robust.csv は順に全候補・履歴・両仮説の追加実験。sigma=-1 は1件ごとに4水準から一様抽出した混合条件。knownはノイズ量を与える参考値。diff_cap はKからPを引くため正ならP有利。diff_base は履歴なしPから最終P、diff_hist は履歴のみPから最終Pを引いた値。主な表と図は各 means、pool、ci から確認できる。
- sda_checks.py は新しい数値チェックと因果的な参照実装。check_sda_math.py は18件の有理数による全列挙検証。verify_runtime.py はストリーミング用実装とベクトル化した実験の2,304出力を比較する。Leanの再実行はしていない。

## 旧版の回帰テスト

基準コミットは 40f9b2075336e452601c7a0366c4394e1d8a2673。旧版の84テストとV3実装の検証は別に行った。以下はリポジトリのルートで、SymPy と PyTorch を追加した環境で実行する。検証時は SymPy 1.14.0、PyTorch 2.16.0+cpu を使用した。

~~~bash
python -m unittest discover -s tests -v
python research/sda_v3/proof_checks.py
python research/compact_allocated_benchmark.py
~~~

## 論文のビルド

XeLaTeX と Liberation Serif、Liberation Sans、DejaVu Sans Mono を用意し、papers/v3 ディレクトリで xelatex -halt-on-error SDA-v3-EN.tex を2回実行する。
