"""Render historical results with the exploratory timing case clearly separated."""
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm,dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path
from build import R
from timing import read

font=Path('/System/Library/Fonts/STHeiti Light.ttc')
if font.is_file():
    fm.fontManager.addfont(str(font))
    mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
else:
    mpl.rcParams['font.family']=['Noto Sans CJK SC','Microsoft YaHei','sans-serif']
navy='#142F43';muted='#536D7D';light='#DEE6E9';green='#007E73';blue='#456C96';orange='#AE5B26'
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':navy,
  'axes.titlecolor':navy,'axes.axisbelow':True,'axes.spines.top':False,
  'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
  'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(13.8,8.9),facecolor='white')
layout=fig.add_gridspec(2,2,left=.078,right=.96,top=.797,bottom=.128,height_ratios=[1,1.37],wspace=.42,hspace=.61)
a,b,c=(fig.add_subplot(layout[key]) for key in [(0,0),(0,1),(1,slice(None))])
fig.text(.042,.934,'沪深 300 指数增强    /    隔夜预测与扣费后表现',fontsize=23)
fig.text(.044,.878,'V6    历史模拟      2024 年 1 月至 2026 年 11 月 27 日      |      699 个预测日      |      702 个交易日      |      初始资金 1,000 万元',color=muted,fontsize=12)
annual=pd.read_csv(R/'alpha_year.csv').query("metric=='night3'").pivot(index='year',columns='model',values='ic')
a.set_title('三夜 RankIC   ·   分年比较',loc='left',pad=12,size=14)
for name,color,off,label in [('V5',blue,-.18,'V5 交易信号'),('Night',green,.18,'隔夜专用模型')]:
    y=annual[name].values
    x=np.arange(3)+off
    a.bar(x,y,width=.32,color=color,label=label)
    for k,i in zip(x,y):
        a.text(k,i+.006,f'{i:.3f}',ha='center',fontsize=10)
a.set_xticks(range(3),['2024','2025','2026 至 11 月']);a.set_ylim(-.005,.256)
a.legend(frameon=False,loc='upper right',fontsize=10)
a.grid(axis='y',color=light,lw=.75)
b.set_title('早盘成交   ·   年化净超额',loc='left',pad=12,size=14)
port=pd.read_csv(R/'portfolio.csv').query("case=='guard'").set_index('model')
vals=port.loc[['V5','Joint','V5_dynamic','Joint_dynamic'],'net'].values
b.barh(['V5 原方案','只改信号','只改成本','信号与成本同改'],vals,color=[blue,'#9EB6CD','#6EB2AB',green],height=.6)
for i,v in enumerate(vals):b.text(v+.00035,i,f'{v:.2%}',va='center',fontsize=11)
b.set_xlim(0,.0205);b.set_xticks([0,.005,.01,.015,.02]);b.xaxis.set_major_formatter(PercentFormatter(1,1))
b.grid(axis='x',color=light,lw=.75);b.invert_yaxis()
c.set_title('相对同窗口被动组合的累计净值变化',loc='left',pad=16,size=14)
d={}
for mode,model,label,color,ls in [('open','V5','V5 原方案',blue,'-'),('open','Joint_dynamic','V6 主方案',green,'-'),
                                  ('late','NightOnly_dynamic','尾盘探索方案',orange,'--')]:
    g=read(mode,model);p=read(mode,'Passive')
    dt=pd.to_datetime(g.date.astype(str))
    curve=g.nav/p.nav-1
    d['date']=g.date;d[model]=curve
    c.plot(dt,curve,color=color,lw=1.6,label=label,ls=ls)
    c.scatter(dt.iloc[-1],curve.iloc[-1],s=18,color=color,zorder=4)
    c.annotate(f'{curve.iloc[-1]:+.2%}',(dt.iloc[-1],curve.iloc[-1]),xytext=(7,0),textcoords='offset points',va='center',color=color,size=10)
pd.DataFrame(d).to_csv(R/'relative_nav.csv',index=False)
c.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
c.set_xticks(pd.date_range('2024-01-01','2026-07-01',freq='6MS').append(pd.DatetimeIndex([dt.iloc[-1]])))
c.xaxis.set_major_formatter(mdates.DateFormatter('%Y.%m'))
c.set_xlim(pd.Timestamp('2023-12-25'),dt.iloc[-1]+pd.Timedelta(days=70))
c.grid(axis='y',color=light,lw=.75);c.axhline(0,lw=.7,color=muted)
c.legend(loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(1,1.188),fontsize=10.5)
fig.text(.043,.047,'主方案将隔夜和日内预测共同折算为持有期收益。虚线方案只叠加隔夜预测并在尾盘调仓，属于事后探索。累计曲线为净值之比减 1。',color=muted,size=10.5)
fig.savefig(R/'results.png',dpi=170)
