"""Rebuild the comparison graphic and its daily series from aligned account ledgers."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager as fm, dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from base7 import R


def plot():
    font=Path('/System/Library/Fonts/STHeiti Light.ttc')
    if font.is_file():
        fm.fontManager.addfont(str(font))
        mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
    else:
        mpl.rcParams['font.family']=['Noto Sans CJK SC','Microsoft YaHei','sans-serif']
    navy,muted,grid='#152F47','#556D80','#DFE7EB'
    colors=['#6E8295','#3B69A5','#00786D']
    mpl.rcParams.update({'axes.unicode_minus':False,'text.color':navy,'font.size':11,
        'axes.titlecolor':navy,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
        'xtick.color':muted,'ytick.color':muted,**{'axes.spines.'+s:False for s in ('left','bottom','right','top')}})
    keys=['Early','Main','Open5Guard']
    labels=['V6 早盘候选','V7 预设主方案','V7 五日候选 · 探索']
    df=pd.concat([pd.read_csv(R/name).query("case=='guard' and model in @keys")
                  for name in ['daily.csv.gz','risk_daily.csv.gz']],ignore_index=True)
    assert (df.groupby('date').size()==3).all() and len(df)==702*3
    series=pd.DataFrame()
    for k in keys:
        f=df.loc[df.model==k].set_index('date').sort_index()
        assert f.index.is_unique and np.allclose(f.net-f.ref,f.active)
        for name in ['net','ref','active','fee','turnover','cash']:
            series[k+'_'+name]=f[name]
        series[k+'_relative']=(1+f.net).cumprod()/(1+f.ref).cumprod()-1
    assert series.notna().all().all()
    series.to_csv(R/'comparison_daily.csv.gz',compression={'method':'gzip','mtime':0})
    dates=pd.to_datetime(series.index.astype(str),format='%Y%m%d')
    fig=plt.figure(figsize=(14.2,9.3),facecolor='white')
    layout=fig.add_gridspec(2,2,left=.076,right=.96,top=.772,bottom=.13,
                            height_ratios=[1,1.34],hspace=.57,wspace=.47)
    a,b,c=(fig.add_subplot(layout[index]) for index in [(0,0),(0,1),(1,slice(None))])
    fig.text(.046,.93,'沪深 300 指数增强    /    五日候选的改善集中在 2025 年',fontsize=22)
    fig.text(.048,.883,'历史模拟     2024-01-03 至 2026-11-27     |     702 个交易日     |     初始资金 1,000 万元     |     超额相对各自窗口的被动代理计算',fontsize=12,color=muted)
    a.set_title('分年净超额  ·  日均差值 × 252',loc='left',pad=15,size=14)
    a.set_xticks(range(3),['2024','2025','2026 至 11 月 27 日'])
    a.set_ylim(-1.8,5.3)
    a.set_yticks([-1,0,1,2,3,4,5])
    a.yaxis.set_major_formatter(PercentFormatter(100,0))
    a.grid(axis='y',color=grid)
    a.axhline(0,color=muted,lw=.8)
    c.set_title('累计相对收益  ·  策略净值 ÷ 同期被动净值 − 1',loc='left',size=14,pad=14)
    for i,k in enumerate(keys):
        annual=series[k+'_active'].groupby(dates.year).mean()*25200
        bars=a.bar(np.arange(3)+.26*(i-1),annual,width=.237,color=colors[i])
        a.bar_label(bars,fmt='%.2f',padding=3,fontsize=10,color=colors[i])
        cum=series[k+'_relative']*100
        c.plot(dates,cum,color=colors[i],lw=[1.45,1.55,2.1][i],label=labels[i])
        c.annotate(f'{cum.iloc[-1]:.2f}%',(dates[-1],cum.iloc[-1]),
                   xytext=(7,[0,1,0][i]),textcoords='offset points',va='center',color=colors[i],size=11)
    c.set_xlim(dates[0],dates[-1]+pd.Timedelta(days=60))
    c.set_ylim(-2.25,11.65)
    c.yaxis.set_major_formatter(PercentFormatter(100,0))
    c.grid(axis='y',color=grid)
    c.axhline(0,color=muted,lw=.85)
    c.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2,5,8,11]))
    c.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.legend(*c.get_legend_handles_labels(),ncol=3,frameon=False,bbox_to_anchor=(.042,.864),
               loc='upper left',handlelength=2.3,columnspacing=2.3)
    main=pd.read_csv(R/'primary.csv').set_index('name')
    extra=pd.read_csv(R/'candidate_ci.csv').query("lag==10").set_index('base')
    rows=[(main.loc['Main_vs_passive'],'主方案与被动',1),
          (main.loc['Main_vs_V6early'],'主方案与 V6 早盘',1),
          (extra.loc['passive'],'五日候选与被动',2),
          (extra.loc['V6_early'],'五日候选与 V6 早盘',2),
          (extra.loc['V6_late'],'五日候选与 V6 尾盘',2)]
    b.set_title('年化差值  ·  HAC 95% 区间（未校正，百分点）',loc='left',pad=15,size=14)
    b.set_yticks(range(5),[r[1] for r in rows])
    b.set_xlim(-2.0,7.5)
    b.set_ylim(4.55,-.55)
    b.grid(axis='x',color=grid)
    b.axvline(0,color=muted,lw=1.1)
    for i,(row,_,idx) in enumerate(rows):
        v=row.get('delta',row.get('mean'))*100
        b.plot(np.array([row.low,row.high])*100,[i,i],lw=2.3,color=colors[idx])
        b.plot(v,i,'o',color=colors[idx],ms=7)
        b.text(row.high*100+.23,i,f'{v:+.2f}',va='center',color=colors[idx],fontsize=11)
    fig.text(.048,.052,'五日候选相对被动的原始 p = 0.033，计入 12 个候选与两类基准的选择后 p = 0.224。相对 V6 早盘的增量原始 p = 0.296。',color=muted,size=11)
    fig.savefig(R/'results.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    plot()
