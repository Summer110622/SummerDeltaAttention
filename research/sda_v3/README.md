# Summer Delta Attention V3　実験と再現手順

[英語論文](../../papers/v3/SDA-v3-EN.pdf)と[LaTeX原稿](../../papers/v3/SDA-v3-EN.tex)を同梱。既存のパッケージAPIは変更していない。V3 はこの研究原稿の版名である。本体コードは研究用の NumPy 実装で、学習済みの言語モデルや GPU カーネルを含まない。

## 版と実行場所

- [旧実装 40f9b207](https://github.com/Summer110622/SummerDeltaAttention/tree/40f9b2075336e452601c7a0366c4394e1d8a2673) は旧版の84テスト、従来の合成実験とSDA+の基準。V3のファイルは含まない。
- [初版 V3 5419bab](https://github.com/Summer110622/SummerDeltaAttention/tree/5419babdca681217f7ab59e26dce829764fbd5cc) で表5～8の当時の処理を確認できる。以下のコマンドは、近接キーと設定選択の修正、区間ごとのノイズ変化、保存精度の比較を含む改訂版を対象とする。旧版を再現するときは別の作業コピーを使う。
- FP64で固定した従来の表と、FP32・INT8・INT4でキーの次元や保持件数も変える[精度比較](../precision/README.md)は実験条件が違う。精度比較のコマンドはリポジトリのルートから実行する。

## 何を修正したか

1. 補題1で Top-m の第 m 位を枝刈りの基準に変更。定理26では有効候補が空なら実効ゲートを0にする。定理29は単位キーでのチャンク逆行列ノルム、定理30は球面キーと線形信号＋独立ノイズの有限長の期待再構成誤差を扱う。因果的な読み出しを別途実装した。
2. 固定保存予算で、アーカイブから追い出された記録と、格納を見送った記録だけを状態へ一度ずつ書く。最後に任意で、保持分を使い状態を事前値としたリッジ回帰を行う。比較側にも追加10件とリッジ回帰、独立したゲート調整を与えた。
3. 強いノイズで固定ゲートが負けるため、全候補と「記録なし」の尤度を使う方式を追加した。続いて直近32件を使う方法を試し、ノイズが毎回変わると破綻したため、一定ノイズと独立ノイズの両仮説を比較する方法を検証した。
4. 近接キーの内積がどちらも1に丸められる場合、正規化後のベクトルを直接引いて距離を比較する。設定選択は同じ正規化と集計手順を用い、計算した推定値が0.4ちょうどなら高信号側を選ぶ。大きな値の二乗和と尤度による重み付けの順序を修正し、更新値と出力の有限性を検査する。
5. 区間ごとのノイズ変化を追う方式 switching を追加した。履歴を持たない方式と従来の32件窓の両方を同じ評価データで比較する。
6. 信号推定で大きな対角項を引くときの桁落ちや閾値付近を検知し、必要時は入力浮動小数点数を共通分母の整数にして非対角項を直接集計する。内積が1から離れていても順位が丸めに左右される場合は候補の内積を同じ方法で再計算する。
7. switching の12個の重みを対数で保持し、長い履歴の後でも重みを回復できるようにした。一括評価でも値との積を取る前に重みを正規化する。切替周期を変えた56条件と量子化時の増幅反例を追加した。

## 読む順番

- 表5　元の16シードの同一予算比較。512件で旧版と追加10件のKVの差はほぼゼロ。
- 表6　独立した64シード、キー32次元、値16次元、半数保持。低～中ノイズ3段階を平均し、6対比較をHolm補正。Pは改訂版、Kは10件多く保存できるKVで、回帰を使わない設定も選択肢に含む。Pが有利なのはこの平均であり全ノイズ水準での保証ではない。
- 表7　強いノイズを開発条件に加え、別の64シードで検証。候補全体を使うとPは改善するがKも改善する。
- 表8　さらに別の32シードで、履歴が有効かを判定する読み出しを検証。強いノイズが続くとKが有利。毎回変わる場合は履歴なしがわずかに良い。
- 表9　新しい32シードで、ノイズが一定、毎回独立、区間ごとに変化する計8条件を検証。区間が切り替わった直後4件の平均も分けて記録する。
- 表10・11　保存精度ごとの512件の比較と追加の8予算。元の64シードの再評価と、再調整後の設定を固定した新しい64シードの結果を分けて示す。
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
mem.reset_history()
print(mem.read(k[0], mode="switching"))  # 表9のP
~~~

対応長は128、512、2048。保持率1/2、FP64。内部でキーを単位化し、N件の書き込み後に一度だけ seal を呼ぶ。追記や同一キーの上書きは未対応。uniform は履歴なし。adaptive は直近32件、switching は直前までのノイズ水準と再抽出確率の同時分布を使う。この2モードの履歴は独立で、そのモードを呼んだときだけ進む。別の列に移る前に reset_history を呼ぶ。モデル評価のために合成データに合わせた設定であり、入力分布が変わる場合は再調整が必要。

実行版の入力は有限の実数を用いる。ゼロのキーやクエリ、絶対値が 1e300 を超える値成分は受け付けない。正規化後の距離が √(2×10⁻¹²) 以下なら uniform、adaptive、switching は最近傍を一致扱いする。fixed は正しい候補を選べても混合重みが1になる保証はない。内積の上位2件が同時に1に近い場合は順位の決定に直接距離を使い、これも同じ場合にのみ保存順で解決する。完全に同一のキーに異なる値を書いた場合の選択を保証する方式ではない。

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
python switching_study.py fit test
python periods.py
python figures.py  # papers/v3/ の図を再生成
python sda_checks.py
python check_sda_math.py
python verify_runtime.py
~~~

調整済みパラメータで評価だけを再現する場合、study.py、posterior.py、switching_study.py の引数をそれぞれ test のみに変更する。切替実験では switching_results/selected.json と switching.py の選択値が一致することを確認する。旧CSVのバイト一致は環境に依存し、今回の数値修正で丸め順も変化する。新しい実験用に保存した各 protocol.txt と .sha256 はローカルな評価条件の記録。公開事前登録や時刻証明ではない。リポジトリ収録時に protocol.txt の行末空白1個を除き、対応するチェックサムを更新した。末尾の改行直前に半角空白を戻すと、実験時の SHA-256 は b202fecea0ca58e9c8adeb49703d8e26ab3975532430dba8336ddd146b129396 になる。

初版の4つの照合ファイルは [historical/5419bab](historical/5419bab/README.md) に保存した。改訂版で配布したソースと固定済みの係数は、再生成する前にこのディレクトリで `sha256sum -c *.sha256` を実行して照合できる。再調整した係数と旧版の差は [再検証結果](revalidation.csv) に記載した。

## 結果ファイル

- data/legacy_matched.csv と legacy_ci.csv は旧版16シード。ひとつ上の階層の元実験CSVは旧版の保存済みデータとバイト一致した。
- data/test.csv は表6の一次集計前の行。R0は従来式、directは採用時の出力を値そのものに変更、R1はゲート変更、R1tは全件更新の率を再調整。sameRateはR2と同じ率で全件更新、R2は非保持分だけ更新。MはR2のゲート再調整、Pは最終の回帰選択も含む。Kは調整した回帰付きKV、KVはゼロフォールバックでゲートを調整。correct_accept と false_accept はゲート0.5以上を受理とした全クエリ中の割合。primary.csv が主要6比較。alpha=0.4またはsigma=1.5はこの段階では追加検証のみ。
- posterior.csv、history.csv、robust.csv は順に全候補・履歴・両仮説の追加実験。sigma=-1 は1件ごとに4水準から一様抽出した混合条件。knownはノイズ量を与える参考値。diff_cap はKからPを引くため正ならP有利。diff_base は履歴なしPから最終P、diff_hist は履歴のみPから最終Pを引いた値。主な表と図は各 means、pool、ci から確認できる。
- [switching_results](switching_results/README.md) には開発用の探索結果と選択値、試験用のシード別結果、平均と対応差の95%区間を収録する。ここでは switching から対照を引き、負なら switching が有利。
- sda_checks.py は新しい数値チェックと因果的な参照実装。check_sda_math.py は18件の有理数による全列挙検証。verify_runtime.py はストリーミング用実装とベクトル化した実験の2,304出力を比較する。Leanの再実行はしていない。

## FP32・INT8・INT4の比較

Linux環境で g++ と必要な依存パッケージを用意し、[実験条件と再現手順](../precision/README.md)を確認する。以下はリポジトリのルートで実行する。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.precision.run dev test
python -m research.precision.policy
python -m research.precision.summarize
python -m research.precision.plot
python -m research.precision.profile_reads
python -m research.precision.replicate fit test
python -m research.precision.stress
python -m research.precision.sensitivity
python -m research.precision.summarize --check
python -m research.precision.replicate --check
python -m research.precision.stress --check
python -m research.precision.sensitivity --check
~~~

## 旧版の回帰テスト

基準コミットは 40f9b2075336e452601c7a0366c4394e1d8a2673。旧版の84テストとV3実装の検証は別に行った。改訂版ではV3テストを含むため総数が変わる。SciPyがない場合は実行版のテストがスキップされるため、上記の requirements.txt を先に導入する。以下はリポジトリのルートで、SymPy と PyTorch を追加した環境で実行する。検証時は SymPy 1.14.0、PyTorch 2.16.0+cpu を使用した。

~~~bash
python -m unittest discover -s tests -v
python research/sda_v3/proof_checks.py
python research/compact_allocated_benchmark.py
~~~

## 論文のビルド

XeLaTeX と Liberation Serif、Liberation Sans、DejaVu Sans Mono を用意する。改訂版では精度比較節の precision.tex、図の baseline.pdf、comparisons.pdf と precision-results.pdf を主原稿と同じ場所に置く。リポジトリのルートから以下を実行する。

~~~bash
cd papers/v3
xelatex -halt-on-error SDA-v3-EN.tex
xelatex -halt-on-error SDA-v3-EN.tex
~~~
