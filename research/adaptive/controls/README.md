# 前回の対照方式を新しい 128 シードで評価する

> このページは[修正前のコミット 9e0fe7b](https://github.com/Summer110622/SummerDeltaAttention/tree/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4)の結果を保存したものです。以下の再現手順はそのコミットで実行してください。修正後の方式と新しいシードの結果は[追試の記録](../revision/README.md)にあります。

## 前回の開発設定を固定した比較

前回の実験一式 SDA-Attention-benchmark.zip の SHA-256 は 7e545404c5a87aac7cff42f987771bd25a5f3e98e07083c0ed871e87327240dc。[基準実装](https://github.com/Summer110622/SummerDeltaAttention/tree/bfa0f007189c13f282e5f54b2ac20b81344110c0) の保存形式と数値計算を使用している。前回の実験で 16 シードを使って選んだ読み出し規則、キー幅、係数を policies.json に収録した。開発データは 2100000〜2100015。開発結果を移植しているため、前回の ZIP がなくても再実行できる。

- SDA と Archive-fit-ext は sda_dev.csv、SDA-null は nullstate_dev.csv、KV-window と KV-null-ridge は sparse_dev.csv、Full-softmax は full_dev.csv の行を使用。出力近似は teacher/ 以下の対応するファイルから取得。
- SDA は状態と標本を保存し、Archive-fit-ext は標本のみで条件付きリッジ回帰を行う。どちらも幅 16 と 32 から選ぶ。SDA-null は状態を事前値にした回帰予測を softmax に組み込む元の派生設定。これらは今回の改良方式に対する比較用の再実装。
- KV-window は末尾の格納可能な件数、KV-null-ridge は一様標本を使う。全 512 件を保持する場合、前回と格納順を揃えるため、いずれも同じ一様な順序にする。Full-softmax は書き込み順を使用。全件のキー幅 32 を保持できる INT4 16 KiB、INT8 28 KiB、FP32 96 KiB 以上でのみ評価。集計上の cap は KiB、bytes は実使用バイト数。前回の設定ファイル内の Full-softmax の cap=0 は容量固定の識別子。
- test.csv.gz は 129,024 行。新しい試験シード群は 6100000〜6100063 と 6200000〜6200063。信号割合 0 と 0.8 の各条件で、それぞれ 3 段階のノイズをかけた 128 問ずつを評価。各行の mse は 384 問 × 16 成分の二乗誤差平均。uniform は 512 件全体、recent は末尾 64 件、early は先頭 64 件が対象。いずれも前回の一様想起で選んだ設定のまま。teacher は全件 softmax の出力を目標とし、前回の同課題で選んだ設定を使う。
- reference.csv は前回のシード 5500000 について格納済みの誤差から計算した 492 個の対照値。新しい 128 シードの集計に含めない。run.log に検算結果、verify.log に独立した容量計算と先頭・末尾の読み出し検算を収録。

## 混合条件で再調整した追加比較

mixed.py は KV-window と KV-null-ridge を、全体からの一様想起 50% と末尾 64 件からの想起 50% の MSE で調整し直す。試験前に上記の開発用 16 シードのみで選択。キー幅は従来の 32 次元のまま。候補は両方式で内積倍率 9 通り、KV-null-ridge はこれに仮想候補のしきい値 12 通り、正則化 8 通りを掛け合わせる。正則化係数の負号は信号が弱い場合の条件付き無効化を表す。先頭 64 件だけを尋ねる条件は開発時の損失に含めない。

mixed_policies.json に 48 個の設定、mixed.csv.gz に一様・末尾・先頭の各試験を計 36,864 行収録。一様想起で固定した test.csv.gz とは分けて利用する。この補足比較にも、方式間で候補数や探索計算量が異なる制約がある。

## 再現

Linux、Python 3.12、NumPy、pandas、SciPy、g++ を使用。リポジトリのルートから次を実行する。再実行時は試験 CSV と混合条件で選んだ設定ファイルを上書きする。

~~~bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.adaptive.controls
python research/adaptive/controls/verify.py
python research/adaptive/controls/mixed.py
~~~

前回の設定を抽出し直す場合のみ、最初のコマンドの前に以下を実行する。前回の ZIP 内の必要な CSV だけを読み込む。

~~~bash
python -m research.adaptive.controls --freeze /path/to/SDA-Attention-benchmark.zip
~~~
