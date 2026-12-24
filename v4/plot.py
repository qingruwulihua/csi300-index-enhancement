from analysis import R
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager as fm
from pathlib import Path
font=Path('/System/Library/Fonts/STHeiti Light.ttc')
if font.exists():
    fm.fontManager.addfont(font)
    mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
else:mpl.rcParams['font.family']=['Noto Sans CJK SC','SimHei','sans-serif']
mpl.rcParams['axes.unicode_minus']=False
ink='#112F46';blue='#2B679C';green='#007968';neg='#AD5036';grey='#627381'
a=pd.read_csv(R/'alpha_daily.csv')
z=a[a.h==3].pivot(index='date',columns='model',values='ic')
s=pd.read_csv(R/'socp_daily.csv.gz')
p=pd.read_csv(R/'portfolio_daily.csv.gz')
fig,axs=plt.subplots(2,2,figsize=(13.8,8.6))
fig.subplots_adjust(top=.83,bottom=.105,left=.075,right=.966,wspace=.24,hspace=.47)
fig.text(.064,.935,'沪深300指数增强   /   预测增量与交易结果',color=ink,size=21,weight='normal')
fig.text(.065,.885,'2024 年 1 月至 2026 年 11 月   ·   699 日三日预测评价   ·   702 日开盘交易回测   ·   2026 年截至 11 月 27 日',color=grey,size=12)
def style(ax,title):
    ax.set_title(title,loc='left',size=14,pad=13,color=ink)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,labelcolor=grey,pad=6)
    ax.grid(axis='y',color='#E4EBEF');ax.set_axisbelow(True)
def times(ax,x):
    ix=np.flatnonzero((x//100)%100%6==1)
    ix=ix[np.r_[True,np.diff(ix)>1]]
    ax.set_xticks(ix,[f'{str(x[i])[2:4]}.{str(x[i])[4:6]}' for i in ix]);ax.set_xlim(0,len(x))
    ax.axhline(0,color=grey,lw=.8)
ax=axs[0,0];style(ax,'01   三日 RankIC，60 日滚动均值')
for k,c in [('Fusion',green),('Daily',blue),('A3',grey)]:ax.plot(z[k].rolling(60).mean().values,label=k,c=c,lw=1.55)
times(ax,z.index.to_numpy());ax.set_ylim(top=.20);ax.legend(ncol=3,frameon=False,loc='upper right')
ax=axs[0,1];style(ax,'02   前 30 名相对等权池的三日收益（基点）')
x=np.arange(3)
for i,(k,c) in enumerate([('Fusion',green),('Daily',blue),('A3',grey)]):
 t=a[(a.h==3)&(a.model==k)]
 ax.bar(x+(i-1)*.23,t.groupby(t.date//10000).top30.mean(),width=.21,color=c,label=k)
ax.set_xticks(x,['2024','2025','2026']);ax.axhline(0,color=grey,lw=.8)
ax.set_ylim(bottom=-17);ax.legend(frameon=False,ncol=3,loc='lower left',fontsize=9)
ax=axs[1,0];style(ax,'03   二阶锥优化组合相对被动组合的累计收益差')
for k,c in [('Fusion',green),('Daily',blue),('A1',grey)]:
 t=s[s.model==k];ax.plot((t.net-t.passive).cumsum().values,color=c,lw=1.6,label=k)
times(ax,t.date.to_numpy());ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_ylim(top=.064);ax.legend(frameon=False,ncol=3,loc='upper left')
ax=axs[1,1];style(ax,'04   A1 加入成本惩罚后的累计收益差')
t=p[p.model=='A1'];z=t.pivot(index='date',columns='mode',values='net');g=t.pivot(index='date',columns='mode',values='gross')
net=z.cost-z.risk;gross=g.cost-g.risk
for x,c,n in [(net,green,'净增量'),(gross,blue,'毛收益变化'),(net-gross,neg,'费用节省')]:ax.plot(x.cumsum().values,color=c,label=n,lw=1.7)
times(ax,z.index.to_numpy());ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1));ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=9)
fig.text(.065,.028,'下排按每日收益差累加。被动对照采用已公告 ETF 持仓与滞后申赎清单估算的权重，执行规则相同。历史复盘结果仅用于研究。',size=10,color=grey)
fig.savefig(R/'results.png',dpi=155)
