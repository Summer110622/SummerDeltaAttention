# Summer Delta Attention の短期窓・容量配分・欠損補完

[PR #15 を反映した基準版](https://github.com/Summer110622/SummerDeltaAttention/tree/bfa0f007189c13f282e5f54b2ac20b81344110c0) の合成想起実験を拡張した CPU 参照実装。実装は research/adaptive にまとめた。[V3 論文](../../papers/v3/SDA-v3-EN.pdf) に追加実験を反映し、公開パッケージの API は維持した。

[論文の追加節](../../papers/v3/adaptive.tex) と [日本語報告書](SDA-Adaptive-results.pdf) は当初の比較を収録している。以下の[追加監査](audit/README.md)では、比較対象の読み出し倍率と行列の有無を変え、差が残る条件を調べた。

## 混合想起の結果と追加監査

512 件を書き終えた後、全体からの一様な質問と直近 64 件からの質問を半分ずつ混ぜた。下表は保存上限 8 KiB、128 シードでの 1 成分あたりの平均二乗誤差。小さいほど良い。

| 保存精度 | 論文の基準 B | 3 機能を使える WDN | B 比の誤差削減率 | 短期窓と補完を使う行列なしの対照 |
|---|---:|---:|---:|---:|
| FP32 | 0.60373 | 0.48236 | 20.1% | 0.48806 |
| INT8 | 0.47810 | 0.26524 | 44.5% | 0.27348 |
| INT4 | 0.37483 | 0.20230 | 46.0% | 0.20256 |

- **比較対象の影響**　元の基準 B には 24 条件すべてで有意な改善があった。B の softmax の内積倍率を開発データで選べるようにすると 22 条件で改善し、INT8 の 32・96 KiB では差を確定できなかった。両者は 512 件すべてを保持する同じ設定を使う。
- **行列の寄与**　短期窓と補完を使う行列なしの対照に対しては、全体で 13 条件、8 KiB では INT8 だけで改善した。行列を作る時点だけを変えた比較では、実際に切り替えた 17 条件のいずれでも有意差を確認できなかった。
- **古い記録への影響**　混合用の設定を固定し、先頭 64 件を尋ねると、元の B より 16 条件で悪化した。全体から一様に尋ねる目的で再調整した場合は 5 条件で改善し、19 条件は未確定だった。

各比較で 24 条件に Holm 補正を適用した。詳細は[追加対照と別の 128 シードでの追試](audit/README.md)を参照。実装には[校正境界でのバッチ依存と入力拒否後の再試行に関する既知の問題](audit/README.md#diagnostics)がある。

## すぐ試す

リポジトリのルートから実行する。Linux、g++、Python 3.12 で確認。学習済みの言語モデルや GPU、ネットワークへのアクセスは実験に不要。依存パッケージが手元にない場合は最初にインストールする。

~~~bash
python -m pip install -r research/adaptive/requirements.txt
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.adaptive.example
python -m unittest -v research.adaptive.test_model research.adaptive.test_stream
python research/adaptive/stats/test_stats.py
~~~

自分のキーと値を与える場合は次の形を使う。例は 8 KiB、INT4。入力 k は 512×32、v は 512×16、q は任意の件数×32。複数回の extend や 1 件ずつの append でも書き込める。先頭 16 座標を使う設定でその射影がゼロになるキーやクエリは扱えない。

~~~python
from research.adaptive import AdaptiveSDA, load_policy, read
p = load_policy(8, 4, profile="mix", method="WDN")
m = AdaptiveSDA(p, seed=17)
m.extend(k[:256], v[:256])
m.extend(k[256:], v[256:])
result = m.read(q)
payload = m.snapshot()
assert payload.nbytes <= 8192 and m.bank.allocated_bytes <= 8192
restored = read(p, payload, q)
~~~

ラッパーの読み出しは 512 件の書き込み後に限定した。下層の Bank は逐次更新でき、他の系列長にも対応する。ほかの長さや次元、入力分布では新たな校正と評価が必要。条件選択は推論の前に固定し、テスト時の正解や信号割合で設定を選ばない。

## 3 つの変更

- W は直近 w 件のリングバッファ。w は min(64, B−2)。B は選んだレイアウトの保持件数で、自動切替では行列を作った後の最大保持件数を使う。窓を出た記録だけを過去の一様標本へ移す。そこから漏れた記録を行列更新に使う。コード上は stream.py と stream.cpp。記録 ID の検算は test_stream.py を参照。
- D は状態の動的割り当て。auto はまず全容量を KV に使い、初回の容量超過時だけ標本を縮小し、押し出した記録から行列を構築する。長期標本と窓を同じバッファ内で移す。開発段階では、全件保存が不可能なら容量をすべて KV に使い続ける候補も比較。両者を保存したままテスト時に選択することはない。D なしの条件は最初から行列分を確保する。詳細は [stream.md](stream.md)。
- N は SDA-null の仮想候補への重みを学習する。保持したキーへの softmax から得る値を A、回帰または行列の予測を F とすると出力は aA+rF。学習時の制約は a と r が非負で a+r ≤ 1。FP32 への丸めで微小な誤差が生じる。仮想候補の重みは 1−a、候補値は a<1 のとき rF/(1−a) に相当する。重みは出力の MSE を小さくするように選ぶ。全件が保存されていても正の重みを取り得るため、これを欠損確率とは解釈できない。

N の係数は最大内積 + 0.25 × 上位 2 件の差を 14 区間に分け、最良候補が窓に属するかで 2 分した計 28 組。各組に全体平均の 24 問相当を加え、開発データ上で制約付き最小二乗解を求める。二次形式の内部の停留点と三辺上の解を比較する。校正器は学習した共有パラメータで、FP32 なら 28 × 2 × 4 = 224 バイト。各ストリームのデータとは別に、選択された条件ごとに必要。SDA-null の旧版は仮想ロジットを持つ方式として別に測定した。

## 何を固定したか

| 記号 | 条件 |
|---|---|
| SDA | 前回の V3 設定を固定した対照。位置を変えた試験でも一様想起用を使う |
| B | 今回の探索範囲で調整した変更なしの基準。混合では混合の目的に合わせる |
| W、D、N | 変更を 1 個だけ有効化 |
| WD、WN、DN | 変更を 2 個だけ有効化 |
| WDN | 3 つすべてが利用できる構成。D は容量に応じて状態なしにもなる |
| KV-window-mix、KV-null-ridge-mix | 混合目的に再調整した外部対照。キー幅は 32 のまま |

B を含む 8 組はそれぞれキー幅 32 と 16、更新率、正則化などを開発用データのみで選択。N なしの読出しは基準版と同じ近傍ゲート群と softmax の候補。N ありの内積倍率は想起で 24、40、64、全件近似で √32、8、16。B は正則化の候補と調整の目的が原版に対して変わり得る。各要素を除いた比較では残る係数も再調整するため、固定した係数での純粋な因果効果を表さない。候補数、演算量と処理時間を揃えていない。

## 実験と読み方

- FP32・INT8・INT4 は保存精度。各精度の内部で上限を 3・4・6・8・12・16・32・96 KiB に一致させた。使用量は compact な保存バッファの長さ。常駐するデータバッファも同じ上限内に収まる。整数では各ベクトルに 4 バイトのスケールを含め、INT4 は 2 要素を 1 バイトに格納。行列は更新ごとに再符号化。入力、スカラー管理情報、乱数生成器、共有設定、作業領域、受渡し用コピーと出力は対象外。演算の多くは FP32。ピーク RAM、VRAM、推論速度は測っていない。
- 1 ストリームは 512 件。32 次元の球面キーに対し、16 次元の値は独立または信号割合 0.8 の線形構造を持つ。128 件を復元抽出し、雑音 0、0.4、1 で 384 問。位置を変える際にも同じ乱数を使う。開発 2100000〜2100015、試験 A 6100000〜6100063、試験 B 6200000〜6200063。試験の間に再調整しない。
- mix は 512 件から一様な質問と末尾 64 件への質問を各 50% とした平均。全体からの抽出にも末尾は含まれる。位置別の recent、early、mix_uniform はこの設定を固定し、それぞれ末尾 64 件、先頭 64 件、全体を尋ねた値。uniform は全体用に別途調整。teacher は全 512 件への softmax(√32 qK^T)V を FP64 で計算し、それを目標に一様な問いで再調整する。MSE は 1 成分当たり。異なる目標間の MSE の大きさを直接比較しない。
- 日本語の比較表は [混合想起](stats/mix_table.csv)、[一様想起](stats/uniform_table.csv)、[全件出力の近似](stats/teacher_table.csv)。各 24 行で、WDN の保存内訳、試験別の平均、変更の全組み合わせ、基準 B との差を確認できる。全件が収まらない場合、Full-softmax 列は空欄。
- [stats/summary.csv](stats/summary.csv) は条件別集計、[stats/paired.csv](stats/paired.csv) は対応差と 95% 区間、[stats/counts.csv](stats/counts.csv) は勝敗数。block は all、A、B。差は左の方式から比較相手を引く。負なら左の方式が良好。Holm 補正は指標・対戦相手・試験群ごとの 24 条件に適用。詳しくは [stats/README.md](stats/README.md) と [controls/README.md](controls/README.md)。
- [results/policies.json](results/policies.json) に全 576 設定と N の校正係数を収録。単一方式の展開時は該当 1 設定だけを使う。[results/test.csv.gz](results/test.csv.gz) は 344,064 行。旧版対照は [controls/test.csv.gz](controls/test.csv.gz) に 129,024 行、混合対照は [controls/mixed.csv.gz](controls/mixed.csv.gz) に 36,864 行。実験は合成記憶タスク。自然言語モデルの性能には直接換算できない。

## 全試験の再現

そのまま再集計するには python -m research.adaptive.stats を使う。全実験は下記を実行する。既存結果のファイルを更新するため、作業用のコピーで実行する。計算機と BLAS によって最終桁や僅差の設定の選択が変わり得る。

~~~bash
JOBS=6 bash research/adaptive/reproduce.sh
~~~

## 論文の表と PDF

集計済みの stats/paired.csv から論文の 2 表と位置別の図を生成する。照合だけなら下記 1 行目に --check を追加する。PDF は XeLaTeX と Liberation Serif、Liberation Sans、DejaVu Sans Mono を使う。

~~~bash
python -m research.adaptive.paper
python -m research.adaptive.plot_positions
cd papers/v3
latexmk -xelatex -interaction=nonstopmode -halt-on-error SDA-v3-EN.tex
~~~
