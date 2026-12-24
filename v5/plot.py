"""Render the fixed historical comparison and the exploratory implementation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as mdates

R=Path(__file__).resolve().parents[1]/'reports/v5'
font=Path('/System/Library/Fonts/STHeiti Light.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
else:
    mpl.rcParams['font.family']=['Noto Sans CJK SC','Microsoft YaHei','sans-serif']
ink='#16324A';muted='#526B7C';light='#DDE7EB';teal='#007F72';gold='#B86631';blue='#38679B'
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':ink,'axes.axisbelow':True,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,
    'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(13,8.6),facecolor='white')
grid=fig.add_gridspec(2,2,left=.092,right=.963,bottom=.125,top=.801,
                      height_ratios=[1,1.38],hspace=.57,wspace=.29)
a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[0,1]);c=fig.add_subplot(grid[1,:])
fig.text(.036,.937,'沪深 300 指数增强    /    预测与交易分开检验',size=23)
fig.text(.037,.887,'V5    历史模拟      2024.01.03 – 2026.11.27      |      1,000 万元      |      702 个交易日      |      对照为同规则交易的 ETF 持仓代理',size=11.5,color=muted)
labels=['滚动对照','拆分模型','日频组合','分钟低波组合','日频低波组合']
alpha=pd.read_csv(R/'alpha.csv').query("metric=='total'").set_index('model')
vals=alpha.loc[['Control','Split','Daily','RV5','Low60'],'ic'].to_numpy()
a.set_title('三日收益预测  ·  平均 RankIC',loc='left',pad=13,size=14)
a.barh(labels,vals,color=[light,blue,light,teal,'#76B6AD'],height=.6)
for i,x in enumerate(vals):
    a.text(x+.0011,i,f'{x:.4f}',va='center',size=10)
a.invert_yaxis();a.set_xlim(0,.077);a.set_xticks([0,.02,.04,.06]);a.grid(axis='x',color=light,lw=.7)
b.set_title('调整取整后  ·  分年净超额（年化）',loc='left',pad=13,size=14)
annual=pd.read_csv(R/'rounding_year.csv').query("mode=='guard'").pivot(index='year',columns='model',values='net')
x=np.arange(3)
for series,color,off,label in [('SlowRV',blue,-.178,'低波对照'),('SlowOverlay',teal,.178,'低波＋新增信号')]:
    v=annual[series].values
    b.bar(x+off,v,width=.322,color=color,label=label)
    for i,y in enumerate(v):
        b.text(x[i]+off,y+np.sign(y)*.0017,f'{100*y:+.2f}%',va='bottom' if y>0 else 'top',ha='center',fontsize=9)
b.axhline(0,color=muted,lw=.8);b.grid(axis='y',color=light,lw=.7)
b.set_xticks(x,['2024','2025','2026 至 11 月 27 日']);b.set_ylim(-.034,.059)
b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
b.legend(loc='upper right',frameon=False,fontsize=10,borderaxespad=0)
c.set_title('调整取整后  ·  相对被动组合的累计净值变化',loc='left',pad=15,size=14)
passive=pd.read_csv(R/'runs/guard_Passive.csv.gz')
dt=pd.to_datetime(passive.date.astype(str))
for series,color,label in [('SlowRV',blue,'低波对照'),('SlowOverlay',teal,'低波＋新增信号')]:
    f=pd.read_csv(R/'runs'/f'guard_{series}.csv.gz')
    curve=(1+f.net).cumprod()/(1+passive.net).cumprod()-1
    c.plot(dt,curve,color=color,lw=1.75,label=label)
    c.scatter(dt.iloc[-1],curve.iloc[-1],color=color,s=24,zorder=4)
    c.annotate(f'{curve.iloc[-1]:+.2%}',(dt.iloc[-1],curve.iloc[-1]),xytext=(7,0),textcoords='offset points',va='center',color=color,size=11)
c.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
c.set_xticks(pd.date_range('2024-01-01','2026-07-01',freq='6MS').append(pd.DatetimeIndex([dt.iloc[-1]])))
c.xaxis.set_major_formatter(mdates.DateFormatter('%Y.%m'))
c.set_xlim(pd.Timestamp('2023-12-25'),dt.iloc[-1]+pd.Timedelta(days=75))
c.grid(axis='y',color=light,lw=.8);c.axhline(0,color=muted,lw=.85)
c.legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.194),fontsize=10.5)
fig.text(.038,.041,'分年净超额按日均收益差乘 252。累计曲线用两组合净值之比减 1。新增信号和取整调整均属探索性实验，未通过独立样本验证。',color=muted,size=10.5)
fig.savefig(R/'results.png',dpi=170)
