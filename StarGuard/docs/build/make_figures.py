import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R='results/'; O='docs/figures/'  # run from the repository root
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'savefig.bbox':'tight'})
# architecture
fig,ax=plt.subplots(figsize=(8,5.2)); ax.set_xlim(0,10); ax.set_ylim(0,10.2); ax.axis('off')
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',fc=c,ec='#333'))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9.5)
def arr(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#333'))
box(.3,8.8,4.2,1.1,'GH Archive WatchEvent\n(BigQuery extraction)','#eeeeee')
box(5.5,8.8,4.2,1.1,'StarScout labels (Zenodo)\nsuspected campaigns','#eeeeee')
box(.3,7.1,4.2,1,'Parquet store, partitioned by day\n35.9 M events, 0.95 GiB','#dbe9f6')
box(1.8,5.4,6.4,1,'Spark SQL: cohort, t0, label join, chronological splits\n22,032 repositories','#dbe9f6')
names=['A  timing\n(Spark + pandas)','B  account\n(window functions)','C  graph\n(MinHash LSH)','D  compression\n(gzip NCD UDF)']
for i,n in enumerate(names):
    box(.15+i*2.5,3.5,2.15,1.1,n,'#dbe9f6'); arr((5,5.35),(1.22+i*2.5,4.65)); arr((1.22+i*2.5,3.45),(5,2.65))
box(.15,1.7,9.7,.9,'Models: logistic regression, GBT (scikit-learn; Spark MLlib cross-check)','#e4f2e1')
box(.15,.2,9.7,.9,'Evaluation: PR-AUC, recall at fixed false-alarm rate, bootstrap CIs','#e4f2e1')
arr((2.4,8.75),(2.4,8.15)); arr((2.4,7.05),(3.2,6.45)); arr((7.6,8.75),(6.8,6.45)); arr((5,1.65),(5,1.15))
fig.savefig(O+'fig1_architecture.png'); plt.close()
# walk-forward lines
d=pd.read_csv(R+'figures_v8/data/fig2_model_families_data.csv',index_col=0)
fig,ax=plt.subplots(figsize=(7,3.8))
for k,l,s in [('AB_GBT','StarGuard A+B (GBT)','o-'),('REF_volume','Star count','s--'),('R3_burst','Burst rule','^--'),('R1_full','StarScout-style rule','x:')]:
    ax.plot(d.columns,d.loc[k],s,label=l)
ax.set_ylabel('PR-AUC'); ax.set_xlabel('History visible after first star'); ax.set_ylim(.3,.62); ax.legend(frameon=False,ncol=2,fontsize=9)
fig.savefig(O+'fig2_walk_forward.png'); plt.close()
# later period
f=pd.read_csv(R+'fixed_pipeline_v6.csv')
def v(c,p): return float(f[(f.cutoff==c)&f.step.str.startswith(p[0])&f.model.str.startswith(p[1])].PR_AUC.iloc[0])
items=[('Star count',('baseline','REF')),('Burst rule',('baseline','R3')),('A+B LR (pre-declared)',('S0','LR')),('StarGuard final (S4)',('S4','LR'))]
fig,ax=plt.subplots(figsize=(7,3.6)); x=np.arange(2)
for i,(l,p) in enumerate(items):
    y=[v(c,p) for c in ('24h','7d')]; b=ax.bar(x+(i-1.5)*.2,y,.2,label=l,color=['#888','#bbb','#9ecae1','#2171b5'][i]); ax.bar_label(b,fmt='%.3f',fontsize=8)
ax.axhline(.339,ls=':',c='k',label='Random scorer (0.339)'); ax.set_xticks(x,['First 24 h','First 7 d']); ax.set_ylabel('PR-AUC'); ax.set_ylim(0,.68)
ax.legend(frameon=False,fontsize=8.5,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.1)); fig.savefig(O+'fig3_later_period.png'); plt.close()
# scaling
days=['14 days (3.0 M)','56 days (12.5 M)','167 days (35.9 M)']; t={1:[22.5,65.0,194.3],2:[17.6,57.7,168.5],4:[17.2,61.2,172.2]}
fig,ax=plt.subplots(figsize=(7,3.3)); x=np.arange(3)
for i,(c,y) in enumerate(t.items()):
    ax.bar(x+(i-1)*.27,y,.27,label=f'local[{c}]',color=['#c6dbef','#6baed6','#2171b5'][i])
ax.set_xticks(x,days); ax.set_ylabel('seconds'); ax.legend(frameon=False); fig.savefig(O+'fig4_scaling.png'); plt.close()
