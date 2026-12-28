"""Plot locked seed-level results for the manuscript."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import pandas as pd
from .run import OUT, NS, BITS, caps


def draw():
    df = pd.read_csv(OUT/'primary.csv')
    colors = LinearSegmentedColormap.from_list('effects',
             ['#a33c24','#f7d0bf','#f7f8f8','#b9dbec','#16537a'])
    scale = TwoSlopeNorm(0., -.05, .10)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.family':'DejaVu Sans','font.size':8})
    fig, grid = plt.subplots(1,3,figsize=(7.05,1.72))
    fig.subplots_adjust(left=.065,right=.995,top=.69,bottom=.23,wspace=.10)
    for ax, n in zip(grid, NS):
        ax.set_xlim(0,5)
        ax.set_ylim(3,0)
        ax.axis('off')
        ax.text(2.5,-1.12,f'{n:,} writes',ha='center',va='center',weight='bold',size=9)
        for col, cap in enumerate(caps(n)):
            ax.text(col+.5,-.37,str(cap//1024),ha='center',va='center')
            for row,bits in enumerate(BITS):
                if col == 0 and n == NS[0]:
                    ax.text(-.12,row+.5,'FP32' if bits==32 else f'INT{bits}',
                            ha='right',va='center',size=7.5)
                r = df[(df.n==n)&(df.cap==cap)&(df.bits==bits)].iloc[0]
                g = r.gain
                face = colors(scale(g)) if g != 0 else '#f1f3f4'
                ax.add_patch(Rectangle((col,row),1,1,ec='white',lw=.9,fc=face))
                val = (f'{1000*g:+.1f}' if 0<abs(g)<.001 else f'{1000*g:+.0f}') if g else '0'
                if r.holm < .05:
                    val += '*'
                ink = 'white' if g>=.08 or g<=-.041 else '#152633'
                ax.text(col+.5,row+.51,val,ha='center',va='center',color=ink,size=7)
    fig.text(.065,.066,'Cap in KiB  /  MSE difference × 1,000',size=7.4,color='#263e51')
    fig.text(.55,.066,'+ favors hybrid P',size=7.4,color='#155378',weight='bold')
    fig.text(.774,.066,'− favors archive K',size=7.4,color='#9c361e',weight='bold')
    fig.savefig(OUT.parents[2]/'papers'/'v3'/'precision-results.pdf',
                metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/'precision-results.png',dpi=260)
    plt.close(fig)


if __name__ == '__main__':
    draw()
