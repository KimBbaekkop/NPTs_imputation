"""Rebuild manuscript figures and tables from authorized evaluation exports."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DS = dict(adni="ADNI", naccmmse="NACC-MMSE", naccmoca="NACC-MoCA", oasis="OASIS-3")
METHOD = dict(ddpm="DDPM", remasker="ReMasker", missforest="MissForest", mice="MICE", knn="kNN", mean="Mean", median="Median")
COLORS = dict(zip(METHOD, ["#2978b5","#d9773e","#2a9d83","#c8a326","#b95675","#414141","#888888"]))
MARKERS = dict(zip(METHOD, ["o","s","^","D","v","P","X"]))
RATES = [25,50,75]
MECH = ["MCAR","MAR","MNAR"]
KEY = ["dataset","rate","mechanism","method"]
PAIR = ["dataset","rate","method","pair"]
METRICS = ["MSE","MAE","CRPS","Wasserstein","SWD","CPE","C2ST_accuracy"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})

def primary(d):
    return d.loc[(d.rounding=="raw") & ((d.method.isin(["ddpm","mice"]) & (d["mode"]=="draw_avg")) | (~d.method.isin(["ddpm","mice"]) & (d["mode"]=="single")))].copy()

def primary_mode(d):
    return d.loc[((d.method.isin(["ddpm","mice"]) & (d["mode"]=="draw_avg")) | (~d.method.isin(["ddpm","mice"]) & (d["mode"]=="single")))].copy()

class Build:
    def __init__(self, data, out):
        self.data=Path(data); self.root=self.data/"evaluation_results"; self.out=Path(out)
        if self.out.resolve().is_relative_to(Path(__file__).resolve().parent):
            raise ValueError("Choose an output directory outside the script directory.")
        self.out.mkdir(parents=True,exist_ok=True)
        self.p=self.read("pointwise/pointwise_summary.csv")
        self.dist=self.read("distribution/distribution_summary.csv")
        self.c2=self.read("c2st/c2st_summary.csv")
        self.c=self.read("cohen_d/cohen_d_summary.csv")
        self.cut=self.read("cutoff/cutoff_summary.csv")
    def read(self, f, **kw): return pd.read_csv(self.root/f, **kw)
    def save(self, d, name): d.to_csv(self.out/(name+".csv"),index=False)
    def fig(self, f, name): f.savefig(self.out/(name+".pdf"),bbox_inches="tight"); plt.close(f)
    def legend(self, f, subset=tuple(METHOD), **kwargs):
        f.legend([Line2D([],[],color=COLORS[m],marker=MARKERS[m],linestyle="none",label=METHOD[m]) for m in subset], [METHOD[m] for m in subset],loc="upper center",ncol=len(subset),frameon=False,**kwargs)
    def metrics(self):
        p=primary(self.p); d=primary(self.dist); c=primary(self.c2)
        x=p[KEY+["n_runs","n_seeds","min_masks_per_seed"]+[v for m in METRICS[:3] for v in [m,m+"_sd"]]].merge(d[KEY+[v for m in METRICS[3:6] for v in [m,m+"_sd"]]],on=KEY,validate="one_to_one").merge(c[KEY+["C2ST_accuracy","C2ST_accuracy_sd"]],on=KEY,validate="one_to_one")
        assert len(x)==252 and (x.n_runs==30).all()
        for m in METRICS: x[m+"_rank"]=x.groupby(KEY[:-1])[m].rank(method="min")
        self.save(x,"TableS3A")
        rank=x.groupby("method")[[m+"_rank" for m in METRICS]].mean().reindex(METHOD).reset_index()
        self.save(rank,"Table3")
        wins=x.groupby("method")[[m+"_rank" for m in METRICS]].agg(lambda s:(s==1).sum())
        assert wins.loc["remasker","MSE_rank"]==34 and wins.loc["remasker","MAE_rank"]==32
        assert wins.loc["ddpm","CRPS_rank"]==wins.loc["ddpm","Wasserstein_rank"]==36
    def figure1(self):
        p=primary(self.p); single=p[~p.method.isin(["ddpm","mice"])]
        best=single.loc[single.groupby(KEY[:-1]).MSE.idxmin(),KEY+["MSE"]].rename(columns={"method":"best_method","MSE":"best_MSE"})
        v=self.p.query("rounding=='raw' and method in ['ddpm','mice'] and mode in ['draw_avg','score_mean']").merge(best,on=KEY[:-1],validate="many_to_one");v["ratio"]=v.MSE/v.best_MSE
        self.save(v,"TableS3E_MSE_mean5_long")
        specs=[("ddpm","draw_avg","o","black","DDPM: draw-averaged MSE"),("ddpm","score_mean","s","white","DDPM: MSE of five-draw mean"),("mice","draw_avg","D","white","MICE: draw-averaged MSE")]
        f,axs=plt.subplots(1,4,figsize=(11,3),sharey=True)
        for ax,(ds,lbl) in zip(axs,DS.items()):
            for m,mode,marker,fc,label in specs:
                q=v[(v.dataset==ds)&(v.method==m)&(v["mode"]==mode)]
                x=q.rate.map({25:0,50:1,75:2})+q.mechanism.map(dict(MCAR=-.22,MAR=0,MNAR=.22))
                ax.scatter(x,q.ratio,marker=marker,facecolors=fc,edgecolors="black",s=28,label=label)
            for y in [2,1.2]:ax.axhline(y,color=".6",ls="--",lw=.8)
            ax.set(title=lbl,xticks=range(3),xticklabels=["25%","50%","75%"],ylim=(1,2.35))
        axs[0].set_ylabel("MSE / best single-prediction MSE")
        f.legend(*axs[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
        f.supxlabel("Missingness rate • within each rate: MCAR, MAR, MNAR"); f.subplots_adjust(top=.75,bottom=.23,wspace=.25)
        self.fig(f,"Figure1")
        for m,mode,lo,hi in [("ddpm","draw_avg",1.8265,2.2226),("mice","draw_avg",1.8482,2.2163),("ddpm","score_mean",1.0975,1.2486)]:
            q=v[(v.method==m)&(v["mode"]==mode)].ratio
            np.testing.assert_allclose([q.min(),q.max()],[lo,hi],atol=.0001)
    def figure2(self):
        panels=[("adni","FAQTOTAL","A. Floor effect • FAQ, ADNI",(0,30)),("naccmmse","MEMUNITS","B. Complex distribution • MEMUNITS, NACC-MMSE",(0,25)),("naccmmse","TRAILB","C. Tail and upper limit • TRAILB, NACC-MMSE",(0,300)),("naccmoca","MOCATOTS","D. Screening scores • MoCA, NACC-MoCA",(0,30))]
        sources=["DDPM · draw avg","ReMasker","MissForest","MICE · draw avg","kNN"]
        chunks=[]
        for q in pd.read_csv(self.root/"histograms/hist_counts.csv.gz",chunksize=250000):
            q=q.query("rounding=='raw' and group=='ALL' and mechanism=='MCAR' and rate in [25,75]")
            chunks.append(q.loc[q.feature.isin([p[1] for p in panels]) & q.source.isin(["GT"]+sources)])
        h=pd.concat(chunks,ignore_index=True)
        f,axs=plt.subplots(8,5,figsize=(12,12))
        for i,(ds,feat,title,limits) in enumerate(panels):
            for j,r in enumerate([25,75]):
                for k,source in enumerate(sources):
                    ax=axs[2*i+j,k]
                    for src in ["GT",source]:
                        q=h[(h.dataset==ds)&(h.feature==feat)&(h.rate==r)&(h.source==src)]
                        assert q.seed.nunique()==3 and q.groupby("seed").total.nunique().eq(1).all()
                        n=q.drop_duplicates("seed").total.sum()
                        a=q.groupby(["bin_left","bin_right"],as_index=False)["count"].sum().sort_values("bin_left")
                        y=a["count"]/n
                        if src=="GT":ax.bar(a.bin_left,y,width=a.bin_right-a.bin_left,align="edge",color=".8",linewidth=0)
                        else:
                            ax.stairs(y,np.r_[a.bin_left.to_numpy(),a.bin_right.iloc[-1]],color="black",lw=1)
                            omitted=max(0.,1-y.sum())
                            if source=="MICE · draw avg" and omitted>=.005:
                                ax.text(.98,.95,f"{omitted:.0%} outside plotted bins",ha="right",va="top",transform=ax.transAxes,fontsize=6)
                    ax.set(xlim=limits,yticks=[])
                    if i==0 and j==0:ax.set_title(source.replace(" · draw avg"," (draws)"),pad=20)
                    if k==0:ax.set_ylabel(f"{r}%")
                if j==0:axs[2*i,0].text(0,2.0 if i==0 else 1.40,title,transform=axs[2*i,0].transAxes,weight="bold",fontsize=9)
        f.legend([Patch(color=".8"),Line2D([],[],color="black")],["Complete-data reference","Imputed values"],loc="upper center",ncol=2,frameon=False)
        f.supxlabel("Raw score • Vertical scales vary by subplot");f.subplots_adjust(top=.85,hspace=1.35,wspace=.26,bottom=.07)
        # Never write histogram bin counts or values as separate output files.
        self.fig(f,"Figure2")
    def figure3(self):
        c=primary(self.c); c["bias_pct"]=100*c.rel_bias
        pairs=c.groupby(PAIR,as_index=False).agg(median_bias=("bias_pct","median"),n=("bias_pct","size"))
        a=pairs.groupby(PAIR[:-1],as_index=False).agg(dot=("median_bias","median"),lo=("median_bias","min"),hi=("median_bias","max"),n=("pair","size"))
        b=c.query("rate==75 and dataset!='oasis'").groupby(PAIR,as_index=False).agg(x=("pooled_sd_ratio","median"),y=("mean_diff_ratio","median"),n=("feature","size"))
        q=primary_mode(self.cut).query("test=='MoCA' and cutoff==23 and scope=='full_test' and rounding=='rounded'")
        z=q.groupby(PAIR[:-1],as_index=False).agg(dot=("bias_pp","mean"),lo=("bias_pp","min"),hi=("bias_pp","max"),reference=("actual_pct","mean"),n=("mechanism","nunique"))
        self.save(pairs,"TableS3B_summary");self.save(a,"Figure3A_values");self.save(b,"Figure3B_values");self.save(z,"Figure3C_values")
        f=plt.figure(figsize=(12,10)); g=f.add_gridspec(3,12,hspace=1.15)
        def error_panels(df,dslist,row,ylabel,title):
            for i,ds in enumerate(dslist):
                ax=f.add_subplot(g[row,i*(12//len(dslist)):(i+1)*(12//len(dslist))])
                q=df[df.dataset==ds]
                for j,m in enumerate(METHOD):
                    w=q[q.method==m].sort_values("rate"); x=w.rate.map({25:0,50:1,75:2})+(j-3)*.09
                    ax.errorbar(x,w["dot"],yerr=[w["dot"]-w.lo,w.hi-w["dot"]],fmt=MARKERS[m],ms=4,color=COLORS[m],lw=.8)
                ax.axhline(0,color=".5",lw=.8); ax.grid(axis="y",alpha=.2)
                ax.set(xticks=range(3),xticklabels=["25%","50%","75%"],title=DS[ds]+(f"\nReference: {q.reference.iloc[0]:.1f}%" if "reference" in q else f"\n{q.n.iloc[0]} comparisons"))
                ax.set_ylim((-65,45) if row==0 else (-26,6))
                if i==0: ax.set_ylabel(ylabel);ax.text(0,1.45,title,transform=ax.transAxes,weight="bold")
                else:ax.tick_params(labelleft=False)
        error_panels(a,list(DS),0,"Relative bias in Cohen's d (%)","A. Relative effect-size bias across diagnostic comparisons")
        ax=f.add_subplot(g[1,1:11])
        for m in METHOD:
            q=b[b.method==m];ax.scatter(q.x,q.y,c=COLORS[m],marker=MARKERS[m],s=20)
        ax.plot([.15,1.15],[.15,1.15],ls="--",color=".6"); ax.set(xlabel="Pooled within-group SD ratio",ylabel="Signed mean difference ratio",title="B. Components of effect-size bias at 75% missingness",xlim=(.15,1.15),ylim=(.15,1.15));ax.grid(alpha=.2)
        error_panels(z,["adni","naccmoca","oasis"],2,"Bias (percentage points)","C. Bias in the proportion of visits with MoCA < 23")
        self.legend(f);f.subplots_adjust(top=.82,bottom=.08);self.fig(f,"Figure3")
    def figure4(self):
        q=self.c.query("rounding=='raw' and method in ['ddpm','mice']").groupby(PAIR+["mode"],as_index=False).rel_bias.median()
        w=q.pivot(index=PAIR,columns="mode",values="rel_bias").reset_index()
        for m in ["draw_avg","score_mean"]:w[m]*=100
        w["reversal"]=w.draw_avg*w.score_mean<0
        self.save(w,"TableS3E_summary")
        f,axs=plt.subplots(2,3,figsize=(11,9),sharex=True)
        order=sorted(set(zip(w.dataset,w.pair)),key=lambda x:(list(DS).index(x[0]),x[1]))
        for i,m in enumerate(["ddpm","mice"]):
            for j,r in enumerate(RATES):
                ax=axs[i,j];p=w.query("method==@m and rate==@r").set_index(["dataset","pair"]).loc[order]
                y=np.arange(len(p)); ax.hlines(y,p.draw_avg,p.score_mean,color=".5",lw=.8); ax.scatter(p.draw_avg,y,color="black",s=16);ax.scatter(p.score_mean,y,facecolor="white",edgecolor="black",s=16)
                ax.axvline(0,color=".3",lw=.8); ax.set(yticks=y,yticklabels=[DS[d]+" "+p for d,p in order] if j==0 else [],ylim=(14.5,-.5),xlim=(-34,25),xticks=[-30,-20,-10,0,10,20],title=f"{r}% missingness\n{p.reversal.sum()}/15 bias reversals")
                ax.grid(axis="x",alpha=.2)
            axs[i,0].text(-.5,1.18,("A. " if i==0 else "B. ")+METHOD[m],transform=axs[i,0].transAxes,weight="bold")
        f.legend([Line2D([],[],marker="o",color="black",ls=""),Line2D([],[],marker="o",color="black",mfc="white",ls="")],["Analyze first","Average first"],loc="upper center",ncol=2,frameon=False);f.supxlabel("Relative bias in Cohen's d (%)");f.subplots_adjust(left=.25,top=.88,bottom=.08,hspace=.55,wspace=.18)
        self.fig(f,"Figure4")
        assert w.groupby(["method","rate"]).reversal.sum().tolist()==[13,15,15,12,15,8]
    def figureS1(self):
        x=primary(self.c2).merge(primary(self.dist),on=KEY,validate="one_to_one",suffixes=("","_dist")).query("mechanism=='MCAR'")
        f,axs=plt.subplots(3,4,figsize=(12,8),sharex=True)
        for i,(metric,label) in enumerate([("C2ST_accuracy","C2ST accuracy"),("SWD","Sliced Wasserstein distance"),("CPE","Correlation preservation error")]):
            for j,(ds,name) in enumerate(DS.items()):
                ax=axs[i,j]
                for m in METHOD:
                    q=x[(x.dataset==ds)&(x.method==m)].sort_values("rate")
                    ax.errorbar(q.rate,q[metric],yerr=q[metric+"_sd"],color=COLORS[m],marker=MARKERS[m],ms=3,lw=1)
                if i==0:ax.axhline(.5,color=".6",ls="--");ax.set_title(name)
                if j==0:ax.set_ylabel(label)
                ax.set(xticks=RATES,xticklabels=["25%","50%","75%"],ylim=[(.48,1.01),(-.01,.47),(-.01,.75)][i]);ax.grid(axis="y",alpha=.2)
        self.legend(f);f.supxlabel("Nominal missingness rate");f.subplots_adjust(top=.88,hspace=.35,wspace=.35);self.fig(f,"FigureS1")
    def figureS2(self):
        d=self.read("cohen_d_extra/item10_group_sd_ratio_floor_features.csv")
        keep=list(METHOD)[:5];f,axs=plt.subplots(6,4,figsize=(12,11))
        for i,r in enumerate(RATES):
            for k,feat in enumerate(["CDR-SB","FAQ"]):
                for j,ds in enumerate(DS):
                    ax=axs[i*2+k,j];q=d.query("rate==@r and dataset==@ds and feat==@feat")
                    groups=[v for v in ["CN","MCI","IMP","ABN","Dementia"] if v in q.dx_group.unique()]
                    for z,m in enumerate(keep):
                        a=q[q.method==m].set_index("dx_group").reindex(groups);ax.errorbar(np.arange(len(groups))+(z-2)*.12,a.ratio,yerr=a.sd,fmt=MARKERS[m],color=COLORS[m],ms=3,lw=.8)
                    ax.axhline(1,color=".6",ls="--");ax.set(xticks=range(len(groups)),xticklabels=groups);ax.grid(axis="y",alpha=.2);ax.tick_params(axis="x",labelsize=7)
                    if j==0:ax.set_ylabel(feat+" SD ratio")
                    if k==0:ax.set_title(DS[ds])
                    if k==0 and j==0:ax.text(0,1.35,f"{chr(65+i)}. {r}% missingness",transform=ax.transAxes,weight="bold")
        self.legend(f,keep);f.subplots_adjust(top=.9,hspace=.9,wspace=.4);self.fig(f,"FigureS2")
    def figureS3(self):
        d=self.read("cohen_d_cluster/cluster_ci_coverage_equal_weight.csv").query("variance=='cluster' and mode=='rubin' and method in ['ddpm','mice'] and n_datasets==3")
        assert len(d)==6
        self.save(d,"FigureS3_values")
        f,ax=plt.subplots(figsize=(9,5))
        for i,m in enumerate(["ddpm","mice"]):
            q=d[d.method==m].sort_values("rate");bars=ax.bar(np.arange(3)+(i-.5)*.25,q.coverage*100,width=.23,color=[".2",".75"][i],edgecolor=".3",label=METHOD[m]);ax.bar_label(bars,fmt="%.0f%%",padding=3)
        ax.set(xticks=range(3),xticklabels=["25%","50%","75%"],ylim=(0,105),ylabel="Reference-estimate inclusion (%)",xlabel="Missingness rate");ax.legend(frameon=False);ax.grid(axis="y",alpha=.2);self.fig(f,"FigureS3")
    def run(self):
        for fn in [self.metrics,self.figure1,self.figure2,self.figure3,self.figure4,self.figureS1,self.figureS2,self.figureS3]:
            fn();print(fn.__name__,"OK",flush=True)
        from tables import build_tables
        build_tables(self)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--data",required=True);parser.add_argument("--out",required=True)
    args=parser.parse_args();Build(args.data,args.out).run()
