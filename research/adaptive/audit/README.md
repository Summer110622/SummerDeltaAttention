# 混合想起の追加監査

> このページは[修正前のコミット 9e0fe7b](https://github.com/Summer110622/SummerDeltaAttention/tree/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4)の結果を保存したものです。以下の再現手順はそのコミットで実行してください。修正後の方式と新しいシードの結果は[追試の記録](../revision/README.md)にあります。 現行実装ではバッチ件数による予測差と入力拒否後の乱数のずれを修正し、補完係数の定義を明確にしました。

[監査対象のコミット](https://github.com/Summer110622/SummerDeltaAttention/commit/67fed30758a9dc12269bd94095b4b740a4fa3d5a) で報告された **WDN 対 B の 24 条件すべての改善は、元の条件で再現した**。ただし比較対象の設定を変えると結論が変わる。以下は論文の集計後に設計した感度分析で、元の実験とは分けて掲載する。

対象は 512 件を書き終えた時点での合成想起。全体から一様に選ぶ質問と、直近 64 件から選ぶ質問に等しく重みを付けた。直近 64 件の実際の確率質量は 9/16。FP32・INT8・INT4 は保存形式で、比較するのはストリームごとの保存上限。共有係数、乱数生成器、作業領域、入出力は含めない。

## 1. 読み出しの内積倍率を選べる範囲

[元の探索](https://github.com/Summer110622/SummerDeltaAttention/blob/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4/research/adaptive/train.py)では、B と WD の読み出し候補は近傍ゲート群と倍率 32 の softmax。補完を含む WDN では 24・40・64 から倍率を選ぶ。追加試験では WDN を凍結し、B と WD に限って元の選択肢を残したまま、両キー幅の softmax に 24・32・40・64 を許した。倍率は内積に掛ける係数で、大きいほど分布が鋭くなる。既存候補と開発損失が同じ場合は既存候補を優先した。

| 対照 | WDN の誤差が有意に低い | 有意に高い | 未確定 |
|---|---:|---:|---:|
| 論文の B | 24 | 0 | 0 |
| 倍率候補を増やした B | 22 | 0 | 2 |
| 論文の WD | 24 | 0 | 0 |
| 倍率候補を増やした WD | 21 | 0 | 3 |

INT8 の 32・96 KiB では全件を保持でき、同じ設定が選ばれた。B の倍率は 32 から 40 に変わり、MSE は 0.011969 から 0.011636 に下がった。WDN は 0.011712。変更後は B の点推定が小さいが、補正後 p = 0.357 で優劣は未確定。WD でも同じ 2 条件に加え、FP32 の 96 KiB で有意差が消えた。この比較が示すのは倍率の選択範囲への感度である。各方式の全探索量は揃えていない。

[全条件と区間](results/scale_comparison.csv) ・ [選択した設定](results/scale_policy.json) ・ [変更した対照の再評価](results/scale_replay.csv.gz)

## 2. 新しい 128 シードでの追試

元の結果を調べた後に 2 条件を選び、開発・試験 A・試験 B と重ならない 8300000〜8300127 のストリームで再評価した。追加の再調整は行っていない。表の差は WDN − 対照、区間は個別の 95% 信頼区間。

| 条件 | 対照 | WDN | 対照 MSE | 平均差の 95% 区間 |
|---|---|---:|---:|---:|
| 8 KiB・INT4 | B、両探索で同一 | 0.201424 | 0.367175 | [−0.170922, −0.160581] |
| 32 KiB・INT8 | 元の B | 0.011244 | 0.011578 | [−0.000529, −0.000140] |
| 32 KiB・INT8 | 倍率候補を増やした B | 0.011244 | 0.011168 | [−0.000038, +0.000190] |

8 KiB・INT4 での改善率は 45.1%。32 KiB・INT8 では、倍率候補を増やすと有意差が消える点も再現した。試験対象は上記の 2 条件に限られる。

[追試の集計](results/fresh_summary.csv) ・ [シード別の誤差](results/fresh.csv.gz)

## 3. 行列を使う効果と、行列を作る時点の効果

[元の WDN 対 WN](../stats/paired.csv) は D の選択肢全体を比較していた。WDN が有意に改善した 3 条件ではすべて、最終的な行列の容量が 0 バイトだった。12 KiB・FP32 では行列を作らずに KV だけを残し、16 KiB・INT4 と 96 KiB・FP32 では全件が入り、切り替えが起きなかった。

- **行列なしの対照**では、短期窓・一様標本・補完を維持し、行列を保存しない設定だけでキー幅、倍率、正則化、補完係数を選び直した。余った容量で保持件数と窓の長さも変わり得る。WDN は FP32 で 5 条件、INT8 で 6 条件、INT4 で 2 条件の計 13 条件で有意に低誤差だった。8 KiB・INT4 では対照 0.202558、WDN 0.202304、相対差は約 0.13% で、補正後 p = 1。元の B に対する 46.0% を行列だけの寄与として扱うことはできない。
- **割り当て時点だけ変えた対照**では、実際に途中で行列を作った 17 条件に限り、同じ WDN の設定で最初から行列を確保した。切り替え時の更新順の違いを含む。17 条件とも有意差は確認できなかった。等価性や、書き込み途中の読み出しについては未検証。

[行列の比較表](results/ablate_summary.csv) ・ [シード別の誤差](results/ablate.csv.gz) ・ [行列なしの設定](results/policies.csv) ・ [補完係数を含む設定](results/kvpolicy.json)

この表に限り差は対照 − WDN。正なら WDN が低誤差。state は WDN の行列バイト数。行列を作らなかった 7 条件では fixed_diff = 0 と補正用の p = 1 を置いた。これらは割り当て時点の差の実測値に含めない。

## Diagnostics

以下は研究用 API で再現した挙動。バッチの差は BLAS や実行環境で変わり得る。境界に近い入力を意図的に選んだ例から通常の試験での発生頻度は推定できない。

| 条件 | 観測した現象 | 実装で確認すべき箇所 |
|---|---|---|
| 8 KiB・INT4、同じ質問 1 件と 32 件 | FP32 のスコアが 0.65 の境界をまたぎ、予測の最大絶対差は 0.8585 | [ビン判定](https://github.com/Summer110622/SummerDeltaAttention/blob/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4/research/adaptive/model.py)の境界付近を固定順・高精度で計算し、[テスト](https://github.com/Summer110622/SummerDeltaAttention/blob/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4/research/adaptive/test_model.py)で境界を除外せず比較する |
| 8 KiB・INT4、100 件の後で不正な 17 次元の値を拒否 | 有効な入力列と乱数シードが同じでも再試行後に 8,192 バイト中 5,688 バイトが変化 | [書き込み処理](https://github.com/Summer110622/SummerDeltaAttention/blob/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4/research/adaptive/model.py)で乱数消費前に検証するか、拒否時に乱数状態を復元する |
| 32 KiB・INT8、512 件すべて保持 | 768 問中 717 問で 1−a が正。最大 0.16266 | [学習目的](https://github.com/Summer110622/SummerDeltaAttention/blob/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4/research/adaptive/train.py)は出力 MSE。1−a は仮想候補の重みで、保存対象の欠損確率を推定する量とは限らない |

## 再現手順

Linux、g++、Python 3.12、[指定の依存パッケージ](../requirements.txt)を使用。リポジトリのルートから実行する。出力先を分けて、元の結果を保持する。

~~~bash
python -m pip install -r research/adaptive/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.adaptive.audit.probes
python -m research.adaptive.audit.allocation --output research/adaptive/audit/results --check
OUT=$(mktemp -d)
python -m research.adaptive.audit.scale --output "$OUT"
python -m research.adaptive.audit.allocation --output "$OUT"
~~~

開発用の 16 シードで選択後、元の A・B 各 64 シードで比較した。倍率試験は変更した対照だけを再評価し、その他は保存済みの誤差を使う。行列試験では WDN の 6,144 件の混合 MSE を再計算し、保存値との最大絶対差は 1.12 × 10⁻¹⁶ 未満だった。

各シードで信号割合を等しく平均し、両側の対応のある t 検定を適用。Holm 補正は対照・探索範囲ごとに 24 条件、追加シードの追試は両探索の重複を含めて 4 比較に適用した。全探索を通した同時推論は行っていない。同じ構成が複数の予算で選ばれた場合も各予算を 1 条件と数えるため、条件数は独立な追試の回数を表さない。
