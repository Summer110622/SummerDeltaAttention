# Summer Delta Attention の短期窓・容量配分・欠損補完

[PR #15 を反映した基準版](https://github.com/Summer110622/SummerDeltaAttention/tree/bfa0f007189c13f282e5f54b2ac20b81344110c0) の合成想起実験を拡張した CPU 参照実装。実装は research/adaptive にまとめた。[V3 論文](../../papers/v3/SDA-v3-EN.pdf) に追加実験を反映し、公開パッケージの API は維持した。

[論文の追加節](../../papers/v3/adaptive.tex) ・ [日本語報告書](SDA-Adaptive-results.pdf) ・ [新しい試験の設計と全結果](revision/README.md) ・ [前回の監査](audit/README.md)

## 同じ保存上限での混合想起

512 件の書き込み後に、全件から一様に選ぶ質問と直近 64 件から選ぶ質問を半分ずつ評価した。16 シードで設定を選び、未使用の 64 シードずつで試験 A・B を実施した。表は 128 シードの値の各座標あたりの平均二乗誤差（MSE）。小さいほど良い。基準 B は一様標本と事前確保した行列を使う。WDN は短期窓・行列の配分選択・学習した混合重みを組み合わせる。KV は行列を使わずに窓と読み出しを再調整した対照。

**上限 8 KiB** では、WDN の実使用量は 3 精度とも 8,192 バイトだった。

| 保存精度 | WDN の保持件数 | 基準 B | WDN | B 比の低下率 | 行列なし KV |
|---|---:|---:|---:|---:|---:|
| FP32 | 32 | 0.60187 | 0.48213 | 19.9% | 0.48675 |
| INT8 | 136 | 0.47347 | 0.26401 | 44.2% | 0.27165 |
| INT4 | 246 | 0.36713 | 0.20183 | 45.0% | 0.20226 |

- **[精度間の直接比較](revision/results/precision.csv)** では、3・4・6・8・12・16 KiB で INT4、32 KiB で INT8 がほかの 2 精度より有意に低い MSE を示した。96 KiB では全精度で 512 件を保持でき、FP32 と INT8 が INT4 を上回った。FP32 と INT8 の差は有意でなかった。比較には保存件数や方策の差も含む。
- **[基準 B との比較](revision/results/paired.csv)** では試験 A、B、統合後のいずれでも、24 条件のうち 22 条件で WDN が有意に改善した。INT8 の 32・96 KiB は有意差なし。対照別の 24 検定を Holm 補正し、統合後の混合想起で全 216 比較を一括補正しても 22 条件の改善が残った。
- **行列の寄与** を調べると、KV に対して統合後に有意に改善したのは 13 条件で、8 KiB では INT8 のみ。途中で行列を作る 17 条件で、確保時点だけを変える FIX との有意差はなかった。これは同等性の証明ではない。
- **先頭 64 件の誤差** は混合用の設定を固定すると 18 条件で基準 B より有意に増えた。全件からの一様想起に合わせて再調整すると、5 条件で改善し、19 条件で有意差がなかった。

上限は各ストリームが保持するデータバッファに適用した。共有係数、管理情報、作業領域は別に必要。この実験から言語モデルの品質や推論速度、ピーク VRAM は判断できない。

## 前回の監査から変更した点

- 内積倍率の候補を標準の softmax と混合読み出しで揃えた。前者だけが倍率 32 に固定されていた初回の結果と今回の試験は別に扱う。
- 行列を使わない KV と、確保時点だけを変える FIX を追加。W を外すと保存する記録に加えて、読み出しで使う窓所属の情報も変わる。
- 質問とキーの内積、注意の加重平均、補完値の積和を FP32 の融合積和で座標順に計算する。単独・複数・並べ替えた質問で校正区間が変わる問題に回帰テストを追加した。異なる CPU 間で完全に同じ浮動小数点値になる保証はない。
- 不正な書き込みを拒否したら乱数状態を復元する。16 座標への射影前に全 32 座標を検証する。新しい係数は FP32 に丸めた後も a+r ≤ 1 を満たす。旧設定を明示的に読み込む場合は、丸めで生じたごく小さな超過分を読み出し時に補正する。元のファイルは変更しない。
- [試験用コード](revision/test_replication.py)を既存 CI の検出対象に加えた。保存済みの 720 設定、シードの分離、バッチ読み出し、書き込みの分割を検査する。

## すぐ試す

リポジトリのルートから実行する。Linux、g++、Python 3.12 で確認。学習済みの言語モデルや GPU、ネットワークへのアクセスは実験に不要。依存パッケージが手元にない場合は最初にインストールする。

~~~bash
python -m pip install -r research/adaptive/requirements.txt
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.adaptive.example
python -m unittest discover -v -s tests -p test_sda_v3_adaptive.py
python -m research.adaptive.audit.probes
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
- N は SDA-null の仮想候補への重みを学習する。保持したキーへの softmax から得る値を A、回帰または行列の予測を F とすると出力は aA+rF。学習時の制約は a と r が非負で a+r ≤ 1。FP32 への丸めで和が 1 を超えそうな場合は r を制約内に収める。仮想候補の重みは 1−a、候補値は a<1 のとき rF/(1−a) に相当する。重みは出力の MSE を小さくするように選ぶ。全件が保存されていても正の重みを取り得るため、これを欠損確率とは解釈できない。

N の係数は最大内積 + 0.25 × 上位 2 件の差を 14 区間に分け、最良候補が窓に属するかで 2 分した計 28 組。各組に全体平均の 24 問相当を加え、開発データ上で制約付き最小二乗解を求める。二次形式の内部の停留点と三辺上の解を比較する。校正器は学習した共有パラメータで、FP32 なら 28 × 2 × 4 = 224 バイト。各ストリームのデータとは別に、選択された条件ごとに必要。SDA-null の旧版は仮想ロジットを持つ方式として別に測定した。

## 比較対象とデータ

| 記号 | 条件 |
|---|---|
| B | 全体の一様標本と最初から確保する行列。各目的に合わせて再調整 |
| W、D、N | 変更を 1 個だけ有効化 |
| WD、WN、DN | 変更を 2 個だけ有効化 |
| WDN | 3 つすべてが利用できる構成。D は行列を持たない設定も選べる |
| KV | 行列を保存せず、窓と混合読み出しを再調整。必要に応じて保持した KV から回帰を計算 |
| FIX | WDN が最終的に行列を持つ条件で、同じ設定のまま最初から行列を確保。それ以外は WDN と同じ |

想起の内積倍率は 24・32・40・64、全件 softmax 近似では √32・8・16。各方式で保存精度を固定し、キー幅、更新率、正則化など該当する係数を開発用 16 シードで選んだ。設定選択に評価データを使用しない。各方式の探索量や実行時間は異なる。

1 ストリームの保存上限に窓・長期標本・行列・量子化スケールを含める。INT4 は 2 要素を 1 バイトに格納し、行列は更新ごとに再符号化する。共有係数・乱数生成器・管理用スカラー・作業領域・入出力は別に必要。ピーク RAM や VRAM の比較は行っていない。

- [設定一覧](revision/results/policies.json)と[測定値 430,080 行](revision/results/test.csv.gz)
- [条件別の平均](revision/results/summary.csv)と[各対照との差](revision/results/paired.csv)
- [精度間の直接比較](revision/results/precision.csv)と[新しい試験の集計手順](revision/README.md)

初回の [結果](stats/README.md) と [対照](controls/README.md) は以前の条件を記録したもの。初回と追加監査を再現する場合は [9e0fe7b](https://github.com/Summer110622/SummerDeltaAttention/tree/9e0fe7b788cdb93ba6b4369378a20c1a5ee717d4) のコードと設定を使う。

## 全試験の再現

保存分の集計を確認するには次の 1 行目を使う。2 行目では設定の選択から評価を繰り返し、新しい試験の結果と論文用の表・図を再生成する。作業用のコピーで実行する。

~~~bash
python -m research.adaptive.revision.report --check
JOBS=6 bash research/adaptive/reproduce.sh
~~~

## 論文の表と PDF

集計済みの paired.csv と precision.csv から論文の 3 表と位置別の図を生成する。照合だけなら下記 1 行目に --check を追加する。PDF は XeLaTeX と Liberation Serif、Liberation Sans、DejaVu Sans Mono を使う。

~~~bash
python -m research.adaptive.paper
python -m research.adaptive.plot_positions
cd papers/v3
latexmk -xelatex -interaction=nonstopmode -halt-on-error SDA-v3-EN.tex
~~~
