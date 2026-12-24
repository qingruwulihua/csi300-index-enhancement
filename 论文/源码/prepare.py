"""Regenerate the tables and vector figures using the frozen, local account ledgers."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, dates as md, font_manager as fm
from matplotlib.ticker import FuncFormatter

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=here.parents[1])
root=p.parse_args().root.resolve()
r=root/'reports/v7'
out=here/'tables'
figures=here/'figures'
for path in [out,figures]: path.mkdir(exist_ok=True)
def read(key): return pd.read_csv(r/(key+'.csv'))
def basic(key): return read(key).query("case=='guard'").drop(columns='case')
def tab(name,rows):
    (out/(name+'.tex')).write_text(''.join((s if isinstance(s,str) else ' & '.join(str(a) for a in s)+r' \\')+'\n' for s in rows),encoding='utf-8')
def f(x,d=2):
    return ('{:.%df}'%d).format(x).replace('-',r'$-$')
def pct(x,d=2): return f(100*x,d)
def ci(lo,hi,d=2):
    return f'$[{100*lo:.{d}f},\\,{100*hi:.{d}f}]$'
def icci(lo,hi):return f'$[{lo:.4f},\\,{hi:.4f}]$'
def keyval(k):
    return dict(Early='原早盘组合',Late='原尾盘组合',Shift='原信号换窗',Prior5='前收五日',Open5='早盘五日',
                Main='多期限主方案',Fast='主方案不平滑',NewOnly='仅用新增信号',ShiftGuard='原信号换窗＋收紧',
                MainGuard='多期限＋收紧',Open5Guard='五日＋收紧',ShiftProtect='原信号换窗＋加罚',
                MainProtect='多期限＋加罚',Open5Protect='五日＋加罚')[k]

q=json.loads((root/'data/processed/qc_report_v2.json').read_text())
qc=pd.read_parquet(root/'data/processed/qc_stock_days_v2.parquet')
m=np.load(root/'data/v4/market.npz')
a=np.load(root/'data/v7/panel7.npz')
pred=np.load(root/'data/v7/pred7.npz')
y=np.load(root/'data/v7/realized.npz')
sel=a['date']>=20240103
assert np.array_equal(pred['date'],a['date'])
assert np.array_equal(pred['stock'],a['stock'])
assert (len(m['dates']),len(m['codes']))==(1187,422)
assert (int(q['membership_stock_days']),int(q['complete_48_bar_days']))==(356100,355734)
assert (len(sel),y['ready'].sum(),sel.sum(),y['ready'][sel].sum())==(355434,355184,210289,210139)
assert (qc.close_gap_bps.abs()>10).sum()==5891
audit=pred['audit']
tr=[]
for year in range(2023,2027):
    sl=audit[audit[:,0]==year]
    assert len(sl)==4 and sl[1,2]==sl[3,2] and np.all(sl[:,3]<year*10000+101)
    assert np.all(sl[:,4]>=year*10000+101)
    tr.append([year,*[f'{n:,}' for n in sl[:3,2]],pd.to_datetime(str(sl[1,3])).strftime('%Y-%m-%d'),f'{sl[1,5]:,}'])
tab('trains',tr)
ic=read('ic').set_index(['h','model'])
test=read('ic_tests')
icrows=[]
for model,b in [('LGB_H5','LGB_Prior5'),('Main','Shift')]:
    for j in [1,5,10]:
        t=test[(test.h==j)&(test.model==model)].iloc[0]
        head=('五日模型' if model.startswith('LGB') else '主方案') if j==1 else ''
        x,z=ic.loc[(j,model)],ic.loc[(j,b)]
        np.testing.assert_allclose(x.ic-z.ic,t.delta,atol=1e-10)
        assert x.coverage==[208717,207181,205308][[1,5,10].index(j)] and x.n==t.n
        icrows.append([head,j,int(t.n),f(z.ic,5),f(x.ic,5),f(t.delta,5),f(t.p,3),f(t.holm,3)])
    if model.startswith('LGB'): icrows.append(r'\midrule')
tab('ic',icrows)
port=pd.concat([basic('portfolio'),read('risk')],ignore_index=True).set_index('model')
years=pd.concat([basic('years'),read('risk_years')],ignore_index=True).pivot(index='model',columns='year',values='active')
daily=pd.concat([pd.read_csv(r/fn).query("case=='guard'") for fn in ['daily.csv.gz','risk_daily.csv.gz']])
active=daily.pivot(index='date',columns='model',values='active')
assert active.shape==(702,15) and active.notna().all().all()
assert active.index[0]==20240103 and active.index[-1]==20261127
def row(k):
    w=port.loc[k]
    g=daily[daily.model==k].sort_values('date')
    rel=(1+g.net).cumprod()/(1+g.ref).cumprod()
    np.testing.assert_allclose(g.active,g.net-g.ref,atol=1e-12)
    np.testing.assert_allclose([w.active,w.te,w.dd,w.ir,w.turn,w.relative],
      [252*g.active.mean(),np.sqrt(252)*g.active.std(),(rel/rel.cummax().clip(lower=1)-1).min(),
       np.sqrt(252)*g.active.mean()/g.active.std(),g.turnover.mean()*252,rel.iloc[-1]-1],atol=1e-10)
    return [keyval(k),pct(w.active),pct(w.te),f(w.ir),pct(-w.dd),f(w.turn),pct(w.relative)]
groups=[['Early','Late','Shift','Prior5','Open5','Main'],['ShiftGuard','MainGuard','Open5Guard'],
        ['Fast','NewOnly','ShiftProtect','MainProtect','Open5Protect']]
for title,names in zip(['port','risk','rest'],groups):tab(title,[row(k) for k in names])
tab('annual',[[keyval(k),*[pct(v) for v in years.loc[k]],pct(port.loc[k].active)] for k in
   ['Early','Main','Prior5','Open5','Open5Guard']]+[r'\midrule',
   ['五日＋收紧减原早盘',*[pct(v) for v in years.loc['Open5Guard']-years.loc['Early']],pct(port.loc['Open5Guard'].active-port.loc['Early'].active)]])
pri=read('primary').set_index('name')
alltests=read('all_tests')
assert (len(pri),len(alltests),(alltests.p<.05).sum(),(alltests.holm<.05).sum())==(2,63,3,0)
assert not pri.passed.any() and (alltests.BH>=.05).all()
tests=alltests.query("case=='guard'").set_index('name')
checklist=[('主方案减被动','Main_vs_passive','Main','Passive'),('主方案减原早盘','Main_vs_V6early','Main','Early'),
    ('原信号换窗减原早盘','Shift_vs_V6early','Shift','Early'),('主方案减原信号换窗','Main_vs_shift','Main','Shift'),
    ('早盘五日减前收五日','Open5_vs_Prior5','Open5','Prior5'),
    ('收紧前后，五日信号','Open5Guard_vs_Open5','Open5Guard','Open5'),
    ('同收紧约束，信号差','Open5Guard_vs_ShiftGuard','Open5Guard','ShiftGuard'),
    ('五日＋收紧减原早盘','Open5Guard_vs_Early','Open5Guard','Early'),
    ('五日＋收紧减被动','Open5Guard_vs_Passive','Open5Guard','Passive')]
data=[]
for label,key,m1,m0 in checklist:
    w=tests.loc[key]
    v=(active[m1]-active[m0]).to_numpy()*252
    se=np.linalg.norm(np.convolve(v-v.mean(),np.ones(11)))/np.sqrt(11)/len(v)
    np.testing.assert_allclose([v.mean(),v.mean()/se],[w.delta,w.t_stat],atol=1e-9)
    data.append([label,pct(w.delta),f(w.t_stat),ci(w.low,w.high),ci(w.boot_low,w.boot_high),f(w.p,3)])
tab('pairs',data[:2]+[r'\midrule']+data[2:5]+[r'\midrule']+data[5:])
def attrib(w):
    c=[w.overnight,w.intraday,w.timing,w.action,-w.fees]
    assert abs(sum(c)-w.active)<1e-9
    return [pct(z,3) for z in c+[w.active]]
tab('attrib',[[keyval(k),*attrib(port.loc[k])] for k in ['Early','Main','Prior5','Open5','Open5Guard']]+[r'\midrule',
   ['早盘五日减前收五日',*attrib(port.loc['Open5']-port.loc['Prior5'])],
   ['五日＋收紧减原早盘',*attrib(port.loc['Open5Guard']-port.loc['Early'])]])
stress=read('stress').set_index(['case','model'])
srows=[]
for key,lab in [('guard','基础条件'),('cost5','买卖各加 5 bp'),('cost10','买卖各加 10 bp'),('large','本金 1 亿元'),('delay10','成交延迟 10 分钟')]:
    c,b=stress.loc[(key,'Open5Guard')],stress.loc[(key,'ShiftGuard')]
    t=alltests[(alltests['case']==key)&(alltests.name=='Open5Guard_vs_Passive')].iloc[0]
    tv=alltests[(alltests['case']==key)&(alltests.name=='Open5Guard_vs_ShiftGuard')].iloc[0]
    assert abs(c.active-b.active-tv.delta)<1e-10
    srows.append([lab,pct(c.active),pct(b.active),pct(tv.delta),f(tv.p,3),f(c.turn),f(t.p,3)])
tab('stress',srows)
selci=read('candidate_ci').query("base=='passive'")
tab('band',[[int(w.lag),int(w.block),ci(w.low,w.high),ci(w.boot_low,w.boot_high),f(w.p,3)] for w in selci.itertuples()])
influence=read('candidate_influence').set_index(['base','omit'])
assert abs(influence.loc[('V6_early','2025'),'annual']-
           (active.Open5Guard-active.Early)[active.index//10000!=2025].mean()*252)<1e-10
maxp=read('max_stat').set_index('comparison')
assert abs(maxp.loc['Open5Guard_passive','adjusted_p']-.22408)<1e-5
print('Frozen daily pairings, sample counts, HAC, accounting and selection checks passed.')
print((out/'attrib.tex').read_text())

# Vector plots. Reuse a local CJK outline font; no downloaded artwork or fonts.
font=Path('/System/Library/Fonts/STHeiti Light.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    family=fm.FontProperties(fname=font).get_name()
else:
    family='Noto Sans CJK SC'
ink,green,rust,grey,line='#182D44','#006A68','#AA562F','#536578','#D9E1E5'
mpl.rcParams.update({'font.family':['DejaVu Sans',family],'pdf.fonttype':42,
    'axes.unicode_minus':False,'axes.axisbelow':True,'font.size':9.4,'text.color':ink,
    'xtick.color':grey,'ytick.color':grey,'xtick.major.size':0,'ytick.major.size':0,
    **{'axes.spines.'+s:False for s in ('left','right','top','bottom')}})
def save(fig,name):
    fig.savefig(figures/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Creator':'Python / Matplotlib'})
    plt.close(fig)

ser=pd.read_csv(r/'comparison_daily.csv.gz')
dt=pd.to_datetime(ser.date.astype(str),format='%Y%m%d')
fig,ax=plt.subplots(2,1,sharex=True,figsize=(6.45,3.50),gridspec_kw={'height_ratios':[1.9,1],'hspace':.23})
fig.subplots_adjust(top=.845,left=.066,bottom=.107,right=.907)
styles=[('Early','原早盘组合',grey,(0,(3.2,2)),.95),('Main','多期限主方案',green,'-',1.1),
        ('Open5Guard','五日＋收紧（探索）',rust,'-',1.1)]
for k,label,color,style,width in styles:
    g=ser[k+'_relative']*100
    dd=(1-(100+g)/(100+g).cummax().clip(lower=100))*100
    assert abs(dd.max()+100*port.loc[k].dd)<1e-8
    ax[0].plot(dt,g,label=label,color=color,ls=style,lw=width)
    ax[1].plot(dt,-dd,color=color,ls=style,lw=width)
    ax[0].annotate(f'{g.iloc[-1]:.2f}%',(dt.iloc[-1],g.iloc[-1]),xytext=(5,{'Main':3,'Early':-2,'Open5Guard':0}[k]),
       textcoords='offset points',ha='left',va='center',fontsize=8.7,color=color)
ax[0].legend(loc='upper center',bbox_to_anchor=(.51,1.37),frameon=False,ncol=3,columnspacing=1.8,
             handlelength=2.1,handletextpad=.55,fontsize=9.2)
for i,y in enumerate([[-2,0,2,4,6,8,10],[-4,-3,-2,-1,0]]):
    a=ax[i];a.grid(axis='y',color=line,lw=.5);a.axhline(0,color=grey,lw=.7)
    a.set_yticks(y)
    a.yaxis.set_major_formatter(FuncFormatter(lambda q,pos:f'{q:.0f}%'))
    a.tick_params(labelsize=8.3)
    for yr in ['2025','2026']:a.axvline(pd.Timestamp(yr+'-01-01'),color=line,lw=.65,ls=(0,(3,3)))
    a.set_xlim(pd.Timestamp('2024-01-01'),dt.iloc[-1])
ax[0].set_ylim(-2.3,11.35)
ax[1].set_ylim(-4.28,.2)
ax[1].set_xticks(pd.to_datetime(['2024-01-01','2024-07-01','2025-01-01','2025-07-01','2026-01-01','2026-07-01','2026-11-27']))
ax[1].xaxis.set_major_formatter(md.DateFormatter('%Y.%m'))
ax[0].text(.014,.88,'累计相对收益',transform=ax[0].transAxes,color=ink,fontsize=9.3)
save(fig,'net')

# Compare feature-level and strategy-level accounting on the identical annual scale.
fig,ax=plt.subplots(figsize=(6.45,2.24))
fig.subplots_adjust(top=.79,bottom=.145,left=.19,right=.914)
cols=['overnight','intraday','timing','action','fees','active']
for j,(k,base,label,color) in enumerate([('Open5','Prior5','只更换五日模型输入',green),
                                ('Open5Guard','Early','探索组合相对原早盘',rust)]):
    g=(port.loc[k,cols]-port.loc[base,cols]).astype(float)*100
    g['fees']*=-1
    assert abs(sum(g.iloc[:-1])-g.iloc[-1])<1e-9
    y=np.arange(len(g))+(.18 if j else -.18)
    ax.hlines(y,0,g,color=color,lw=1.2)
    ax.scatter(g,y,c=color,s=22,marker='s' if j else 'o',label=label,zorder=4)
    for i,z in enumerate(g):
        if i!=3:ax.text(z+(.065 if z>=0 else -.065),y[i],f'{z:+.3f}' if abs(z)<.005 else f'{z:+.2f}',fontsize=8.2,ha='left' if z>=0 else 'right',va='center',color=color)
ax.set_yticks(range(6),['隔夜持仓','日内持仓','成交时点','公司行为','费用影响','净超额差'])
ax.set_xlim(-2.14,2.75);ax.set_ylim(5.52,-.58);ax.set_xticks([-2,-1,0,1,2])
ax.axvline(0,color=grey,lw=.8);ax.grid(axis='x',color=line,lw=.55)
ax.axhline(4.54,color=line,lw=.75)
ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.42,1.375),handletextpad=.12,columnspacing=2)
ax.tick_params(labelsize=8.5)
save(fig,'components')
print('Saved vector figures and',len(list(out.glob('*.tex'))),'table fragments.')

# Check the secondary findings quoted in the paper and on the CV.
ov=pd.read_csv(root/'reports/v6/alpha.csv').query("metric=='night3'").set_index('model')
ovtest=pd.read_csv(root/'reports/v6/alpha_tests.csv')
assert (ov.loc[['Full3','Base3','Night'],'days']==699).all()
np.testing.assert_allclose(ov.loc[['Full3','Base3','Night'],'ic'],[.1700,.1402,.1712],atol=.00005)
assert len(ovtest)==26
three=ovtest[(ovtest.iloc[:,0]=='night3')&(ovtest.iloc[:,1]=='ic')&
             (ovtest.iloc[:,2]=='Full3')&(ovtest.iloc[:,3]=='Base3')].iloc[0]
assert abs(three.delta-(ov.loc['Full3','ic']-ov.loc['Base3','ic']))<1e-10
assert np.isclose(three.holm,1.78e-11,atol=0,rtol=.004)
benchmark=json.loads((root/'reports/tables/v2_cpp_benchmark.json').read_text())
assert benchmark['n_stock_session_rows']==361333 and benchmark['n_complete_stock_days']==355734
assert round(benchmark['kernel_compute_seconds']['numpy_pandas_rolling']/benchmark['kernel_compute_seconds']['cpp17_8threads'],1)==9.5
assert (active.Open5Guard.groupby(active.index//100).sum()>0).sum()==24
assert list(active.groupby(active.index//10000).size())==[241,243,218]
from scipy.stats import t as student
cand=daily.query("model=='Open5Guard'").sort_values('date')
cash=(cand.active-cand.cash_effect).to_numpy()*252
se=np.linalg.norm(np.convolve(cash-cash.mean(),np.ones(11)))/np.sqrt(11)/len(cash)
assert round(cash.mean()*100,2)==2.86 and round(2*student.sf(abs(cash.mean()/se),701),3)==.061
print('Verified V6 overnight comparisons, C++ benchmark, date groups and cash sensitivity.')
