"""Table assembly. Metadata-only specifications are taken from the manuscript."""
import numpy as np
import pandas as pd
from reproduce import DS, METHOD, KEY, PAIR, primary, primary_mode

FEATURES = {
"adni":"MMSCORE LIMMTOTAL AVTOT1 AVTOT2 AVTOT3 AVTOT4 AVTOT5 TRABSCOR LDELTOTAL AVDEL30MIN FAQTOTAL MOCA CDRSB TOTSCORE ADASQ4SCORE ADASQ13SCORE".split(),
"naccmmse":"CDRSUM FAQ NACCMMSE LOGIMEM MEMUNITS DIGIF DIGIFLEN DIGIB DIGIBLEN ANIMALS VEG TRAILA TRAILB WAIS BOSTON".split(),
"naccmoca":"CDRSUM FAQ UDSBENTC UDSBENTD ANIMALS VEG TRAILA TRAILB UDSVERTN MOCATOTS CRAFTVRS DIGFORCT DIGFORSL DIGBACCT DIGBACLS CRAFTDVR MINTTOTW".split(),
"oasis":"MMSE CDRSUM PSY019 PSY021 ANIMALS VEG mentcont digsym tma tmb lettnum simon udsbentc udsbentd udsverfc udsverlc craftvrs crafturs craftdvr craftdre mocatots FAQ".split()
}
CONFIG = {
"Layers per stack":[3,4,4,2],"Attention heads":[4,4,4,2],"Embedding dimension":[64,64,64,32],"Feed-forward dimension":[256,256,256,128],"Dropout":[.1,0,0,.1],"Batch size":[128,256,256,64],"Epochs":[1500,600,600,3000],"Peak learning rate":[.0003,.0005,.0005,.0002],"Weight decay":[.05,.01,.01,.05],"EMA decay":[.9995,.9999,.9999,.999]
}
DESIGN = [
("Simulated missingness","Mechanisms","MCAR, MAR, MNAR"),("Simulated missingness","Missingness rates","25%, 50%, 75%"),("Simulated missingness","Experimental settings","36"),("Imputation methods","Sampling-based methods","DDPM, MICE (five draws per masked entry)"),("Imputation methods","Single-prediction methods","ReMasker, MissForest, kNN, Mean, Median (one prediction per masked entry)"),("Evaluation metrics","Pointwise accuracy","MSE, MAE"),("Evaluation metrics","Probabilistic accuracy","CRPS"),("Evaluation metrics","Marginal distributional fidelity","W1"),("Evaluation metrics","Multivariate distributional fidelity","SWD, C2ST accuracy"),("Evaluation metrics","Correlation structure preservation","CPE"),("Downstream statistical fidelity","Diagnostic group differences","Cohen's d"),("Downstream statistical fidelity","Cognitive screening proportions","Proportion of visits below MMSE and MoCA cutoffs")]
# Metadata: measure, range, direction, rounding step; unspecified range is represented by a dash.
def feature_table():
    fields = {}
    def add(keys, name, span="—", better="↑", step="1"):
        for k in keys.split():fields[k]=(name,span,better,step)
    add("MMSCORE NACCMMSE MMSE","Mini-Mental State Examination","0–30")
    add("MOCA MOCATOTS mocatots","Montreal Cognitive Assessment","0–30")
    add("CDRSB CDRSUM","Clinical Dementia Rating, Sum of Boxes","0–18","↓","0.5")
    add("FAQTOTAL FAQ","Functional Activities Questionnaire","0–30","↓")
    add("LIMMTOTAL LOGIMEM","Logical Memory, immediate recall")
    add("LDELTOTAL MEMUNITS","Logical Memory, delayed recall")
    for i in range(1,6):add(f"AVTOT{i}",f"Rey Auditory Verbal Learning Test, trial {i}","0–15")
    add("AVDEL30MIN","Rey Auditory Verbal Learning Test, 30-min recall","0–15")
    add("TRABSCOR TRAILB tmb","Trail Making Test B, time","—","↓","1s")
    add("TRAILA tma","Trail Making Test A, time","—","↓","1s")
    add("TOTSCORE","ADAS-Cog, 11-item total","0–70","↓","1/3")
    add("ADASQ4SCORE","ADAS-Cog, item 4","0–10","↓")
    add("ADASQ13SCORE","ADAS-Cog, item 13","0–5","↓")
    add("DIGIF DIGFORCT","Digit span, forward, correct trials")
    add("DIGIFLEN","Digit span, forward, longest span")
    add("DIGFORSL","Digit span, forward, longest span","—","↑","Valid lengths")
    add("DIGIB DIGBACCT","Digit span, backward, correct trials")
    add("DIGIBLEN","Digit span, backward, longest span")
    add("DIGBACLS","Digit span, backward, longest span","—","↑","Valid lengths")
    add("ANIMALS","Category fluency, animals");add("VEG","Category fluency, vegetables")
    add("WAIS","WAIS Digit Symbol");add("BOSTON","Boston Naming Test")
    add("UDSBENTC udsbentc","Benson figure, copy","0–17")
    add("UDSBENTD udsbentd","Benson figure, delayed recall","0–17")
    add("UDSVERTN","Letter fluency, total");add("udsverfc","Letter fluency, F");add("udsverlc","Letter fluency, L")
    add("CRAFTVRS craftvrs","Craft Story, immediate verbatim recall","0–44")
    add("CRAFTDVR craftdvr","Craft Story, delayed verbatim recall","0–44")
    add("crafturs","Craft Story, immediate paraphrase recall","0–25")
    add("craftdre","Craft Story, delayed paraphrase recall","0–25")
    add("MINTTOTW","Multilingual Naming Test, total");add("PSY019","WAIS Information","0–29")
    add("PSY021","WAIS Block Design","0–48");add("mentcont","WMS Mental Control","0–9")
    add("digsym","Digit Symbol","0–93");add("lettnum","Letter–Number Sequencing","0–21")
    add("simon","Simon task","—","—","1/6")
    return pd.DataFrame([(DS[d],v,*fields[v]) for d,features in FEATURES.items() for v in features],columns=["dataset","variable","measure","scale_range","better_score","rounding_step"])

def build_tables(b):
    split=pd.read_csv(b.data/"split_and_mask_summaries/TableS2_splits.csv")
    count=b.read("cohen_d/cohen_d_group_counts.csv").set_index("dataset")
    rows=[]
    for d,label in DS.items():
        s=split[split.Dataset==label].set_index("Split")
        row={"dataset":label,"participants":s.Participants.sum(),"visits":s.Visits.sum(),"cognitive_measures":len(FEATURES[d])}
        for part in ["train","val","test"]:
            row.update({f"{part}_participants":s.loc[part,"Participants"],f"{part}_visits":s.loc[part,"Visits"]})
        row.update({g:count.loc[d,g] for g in ["CN","MCI","IMP","Dementia","ABN"]})
        rows.append(row)
    b.save(pd.DataFrame(rows),"Table1")
    b.save(pd.DataFrame(DESIGN,columns=["component","category","specification"]),"Table2")
    b.save(feature_table(),"TableS1")
    b.save(pd.DataFrame(CONFIG,index=DS.values()).T.rename_axis("setting").reset_index(),"TableS2")
    # Detailed machine-readable companion tables. All outputs stay in a local private directory.
    c=primary(b.c);k=KEY+["pair","feature"]
    per=primary(b.read("cohen_d/cohen_d_per_mask.csv.gz"))
    per["valid"]=np.isfinite(per.d_ref)&np.isfinite(per.d_imp)
    per["reversal"]=(per.d_ref*per.d_imp<0)
    rev=per.groupby(k,as_index=False).agg(sign_reversal_n=("reversal","sum"),valid_n=("valid","sum"))
    c=c.merge(rev,on=k,validate="one_to_one")
    ref=b.read("cohen_d/cohen_d_reference.csv")
    c=c.merge(ref[["dataset","pair","feature","n_a","n_b"]],on=["dataset","pair","feature"],validate="many_to_one")
    c["relative_bias_pct"]=c.rel_bias*100
    c["relative_bias_sd_pct"]=c.rel_bias_sd*100
    c["sign_reversal_rate"]=c.sign_reversal_n/c.valid_n
    b.save(c[k+["mode","n_a","n_b","d_ref","d_imp","d_imp_sd","relative_bias_pct","relative_bias_sd_pct","n_runs","sign_reversal_n","sign_reversal_rate"]],"TableS3B")
    rr=per.groupby("method",as_index=False).agg(run_level_estimates=("valid","sum"),sign_reversals=("reversal","sum"))
    rr["sign_reversal_pct"]=100*rr.sign_reversals/rr.run_level_estimates;rr["share_of_all_reversals_pct"]=100*rr.sign_reversals/rr.sign_reversals.sum();b.save(rr,"TableS3B_reversals")
    groups=b.read("cohen_d/cohen_d_reference_groups.csv")
    refs=ref.copy();refs[["group_a","group_b"]]=refs.pair.str.split("-",n=1,expand=True)
    for letter in ["a","b"]:
        refs=refs.merge(groups.rename(columns={"dx_group":"group_"+letter,"mean_ref":"mean_"+letter,"sd_ref":"sd_"+letter})[["dataset","feature","group_"+letter,"mean_"+letter,"sd_"+letter]],on=["dataset","feature","group_"+letter],validate="many_to_one")
    refs["reference_mean_difference"]=refs.mean_b-refs.mean_a
    refs["reference_pooled_sd"]=np.sqrt(((refs.n_a-1)*refs.sd_a**2+(refs.n_b-1)*refs.sd_b**2)/(refs.n_a+refs.n_b-2))
    cc=c.merge(refs[["dataset","feature","pair","reference_mean_difference","reference_pooled_sd"]],on=["dataset","feature","pair"],validate="many_to_one")
    cc["imputed_mean_difference"]=cc.reference_mean_difference*cc.mean_diff_ratio
    cc["imputed_pooled_sd"]=cc.reference_pooled_sd*cc.pooled_sd_ratio
    b.save(cc[k+["mode","reference_mean_difference","imputed_mean_difference","reference_pooled_sd","imputed_pooled_sd","mean_diff_ratio","pooled_sd_ratio","n_runs"]],"TableS3C")
    b.save(b.read("method_comparisons/paired_differences.csv"),"TableS3A_paired")
    cutoff=[]
    for stem,source in [("cutoff/cutoff","conventional"),("cutoff_youden/cutoff_youden","training-set Youden")]:
        s=b.read(stem+"_summary.csv");p=b.read(stem+"_per_mask.csv")
        keys=KEY+["test","score_column","cutoff","scope","rounding","mode"]
        p=p.groupby(keys,as_index=False).agg(n_visits_mean=("n_rows","mean"),n_visits_min=("n_rows","min"),n_visits_max=("n_rows","max"),n_visits_score_masked_mean=("n_masked","mean"))
        s=s.merge(p,on=keys,validate="one_to_one");s["threshold_source"]=source;cutoff.append(s)
    b.save(pd.concat(cutoff,ignore_index=True),"TableS3D")
    q=b.c.query("rounding=='raw' and method in ['ddpm','mice']")
    e=q.pivot(index=k,columns="mode",values=["d_imp","rel_bias"]).reset_index()
    e.columns=["_".join([str(v) for v in col if v]) for col in e.columns];e["reversal"]=e.rel_bias_draw_avg*e.rel_bias_score_mean<0;b.save(e,"TableS3E")
    for f,name in [("cohen_d_cluster/cluster_ci_coverage_equal_weight.csv","TableS3F_equal_weight"),("cohen_d_cluster/cluster_ci_coverage_by_dataset.csv","TableS3F_by_dataset")]:b.save(b.read(f),"{}".format(name))
    b.save(pd.read_csv(b.data/"split_and_mask_summaries/TableS3_realized_missing_rates.csv"),"TableS3G_summary")
    p=b.read("c2st_perm/c2st_perm_per_draw.csv");p["run"]=p.seed.astype(str)+":"+p["mask"].astype(str)
    out=p.groupby(KEY,as_index=False).agg(n_tests=("accuracy","size"),n_runs=("run","nunique"),mean_accuracy=("accuracy","mean"),n_significant_permutation=("significant_perm","sum"),n_significant_normal_approx=("significant_normal","sum"),null_sd_median=("null_sd","median"))
    out["draws_per_run"]=out.n_tests/out.n_runs
    for m in ["permutation","normal_approx"]:out["pct_significant_"+m]=100*out["n_significant_"+m]/out.n_tests
    b.save(out,"TableS3G_permutation")
    # Sensitivity analysis quantities rather than prose copied from the paper.
    c=b.c; pc=primary_mode(c);w=pc.pivot(index=k+["mode"],columns="rounding",values="rel_bias").dropna()
    delta=(w.rounded-w.raw).abs()*100
    b.save(pd.DataFrame({"statistic":["median","p95","max"],"absolute_change_pp":[delta.median(),delta.quantile(.95),delta.max()]}),"TableS4_rounding")
    for f,n in [("cohen_d_extra/item11_imputed_only_vs_all.csv","TableS4_masked_visits"),("cohen_d_extra/item12_nacc_imp_vs_mci.csv","TableS4_group_definition"),("cutoff_youden/youden_cutoffs.csv","TableS4_youden_thresholds")]:b.save(b.read(f),n)
    for df,name in [(b.cut,"TableS4_conventional"),(b.read("cutoff_youden/cutoff_youden_summary.csv"),"TableS4_youden")]:b.save(df,"{}".format(name))
    # Compact sensitivity summaries corresponding to the prose in Table S4.
    masked=primary_mode(b.read("cohen_d_extra/item11_imputed_only_vs_all.csv")).query("rate==25 and dataset!='oasis'").copy()
    masked["bias_pp"]=100*masked.rel_bias_sub
    b.save(masked.groupby("method",as_index=False).bias_pp.agg(["min","max"]).reset_index(),"TableS4_masked_ranges")
    dx=b.read("cohen_d_extra/item12_nacc_imp_vs_mci.csv")
    ranks=dx.groupby(["dataset","rate","pair"])[["IMP","MCI_only"]].corr(method="spearman").loc[(slice(None),slice(None),slice(None),"IMP"),"MCI_only"]
    b.save(pd.DataFrame({"max_abs_change_pp":[dx.diff_pp.abs().max()],"min_rank_correlation":[ranks.min()],"max_rank_correlation":[ranks.max()]}),"TableS4_group_summary")
    conventional=b.cut.query("scope=='full_test'")
    moca=conventional.query("method=='ddpm' and test=='MoCA' and cutoff==23 and ((mode=='score_mean' and rounding=='rounded') or (mode=='draw_avg' and rounding=='raw'))")
    b.save(moca.groupby(["mode","rounding","rate"]).bias_pp.agg(["min","max"]).reset_index(),"TableS4_MoCA_ranges")
    mmse=primary_mode(conventional).query("test=='MMSE' and cutoff==24 and rounding=='rounded' and rate==75")
    b.save(mmse.groupby("method").bias_pp.agg(["min","max"]).reset_index(),"TableS4_MMSE_ranges")
    y=primary_mode(b.read("cutoff_youden/cutoff_youden_summary.csv")).query("scope=='full_test' and rounding=='rounded' and rate==75")
    b.save(y.query("test=='MMSE' or (test=='MoCA' and dataset=='naccmoca')").groupby(["test","method"]).bias_pp.agg(["min","max"]).reset_index(),"TableS4_Youden_ranges")
    # Workbook with available numeric tables, not a byte-for-byte replica of the original.
    with pd.ExcelWriter(b.out/"Table_S3_reconstructed.xlsx",engine="openpyxl") as writer:
        for f in sorted(b.out.glob("TableS3*.csv")):
            pd.read_csv(f).to_excel(writer,sheet_name=f.stem.replace("Table","")[:31],index=False)
        for name in ["Figure3A_values","Figure3B_values","Figure3C_values","FigureS3_values"]:
            pd.read_csv(b.out/(name+".csv")).to_excel(writer,sheet_name=name,index=False)
        pd.DataFrame({"limitations":["S3F detailed feature-by-setting interval counts and S3G per-mask diagnostics are not supplied; only aggregate summaries are reproduced.","S3G_summary input is rounded. Output is a numeric reconstruction, not original workbook formatting."]}).to_excel(writer,sheet_name="NOTES",index=False)
    print("tables OK")
