"""Compact UTF-8 Japanese tables for comparing the fixed budgets in the report."""
from pathlib import Path
import json
from itertools import product
import pandas as pd

V=Path(__file__).resolve().parent
S=V/'stats'

def main():
    summary=pd.read_csv(S/'summary.csv',float_precision='round_trip').set_index(['metric','method','cap','bits','block'])
    pairs=pd.read_csv(S/'paired.csv',float_precision='round_trip').set_index(['metric','method','comparator','cap','bits','block'])
    plans={(r['method'],r['profile'],r['cap'],r['bits']):r for r in json.loads((V/'results/policies.json').read_text())}
    for metric,title in [('mix','混合想起'),('uniform','一様想起'),('teacher','全件出力の近似')]:
        rows=[]
        for b,c in product((32,8,4),(3,4,6,8,12,16,32,96)):
            def mse(m,block='all',task=metric):
                return summary.loc[(task,m,c,b,block),'mse']
            p=plans['WDN',metric,c,b]
            paired=pairs.loc[(metric,'WDN','B',c,b,'all')]
            r={'課題':title,'精度':{32:'FP32',8:'INT8',4:'INT4'}[b],'上限 KiB':c,
               '実使用 B':p['bytes'],'短期 件':p['window'],'長期 件':p['retained']-p['window'],
               '行列 B':p['state_bytes'],'キー幅':p['d'],'試験A WDN':mse('WDN','A'),'試験B WDN':mse('WDN','B')}
            methods=['WDN','B','W','D','N','WD','WN','DN','SDA','SDA-null','Archive-fit-ext','KV-null-ridge','KV-window']
            if metric=='mix':methods+=['KV-window-mix','KV-null-ridge-mix']
            for m in methods:r[m]=mse(m)
            if (metric,'Full-softmax',c,b,'all') in summary.index:r['Full-softmax']=mse('Full-softmax')
            if metric=='mix':
                for label,t in [('先頭64件','early'),('一様','mix_uniform'),('末尾64件','recent')]:
                    r[label+' WDN']=mse('WDN',task=t)
                    r[label+' B']=mse('B',task=t)
            r.update({'WDN−B':paired['diff'],'95%下限':paired.lo95,'95%上限':paired.hi95,
                      '補正p値':paired.holm24,'判定':('未確定' if paired.holm24>=.05 else '改善' if paired['diff']<0 else '悪化')})
            rows.append(r)
        pd.DataFrame(rows).to_csv(S/(metric+'_table.csv'),index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
