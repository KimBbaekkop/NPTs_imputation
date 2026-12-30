"""Independent comparisons with the original manuscript Table S3 workbook (local only)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from reproduce import DS, METHOD, METRICS
def main(out, workbook):
    out=Path(out)
    def local(name):
        d=pd.read_csv(out/(name+".csv"))
        if "dataset" in d:d.dataset=d.dataset.replace(DS)
        if "method" in d:d.method=d.method.replace(METHOD)
        if "rate" in d:d["nominal_rate"]=d.rate/100
        if "pair" in d:d["diagnostic_comparison"]=d.pair
        return d
    def cmp(localname,sheet,keys,values,transform=None,atol=1e-9):
        a=local(localname); b=pd.read_excel(workbook,sheet_name=sheet)
        if transform is not None:a=transform(a)
        m=a.merge(b,on=keys,suffixes=("_new","_old"),validate="one_to_one")
        if len(m)!=len(a) or len(m)!=len(b):raise AssertionError(f"{sheet}: row mismatch {len(a)}/{len(b)}/{len(m)}")
        n=0
        for left,right in values:
            x=m[left+"_new"] if left in b.columns and left not in keys else m[left]
            y=m[right+"_old"] if right in a.columns and right not in keys else m[right]
            np.testing.assert_allclose(x,y,atol=atol,rtol=1e-8,equal_nan=True,err_msg=f"{sheet}: {left}/{right}")
            n+=len(m)
        print(f"{sheet}: {len(m)} rows, {n} numerical cells match")
    k=["dataset","nominal_rate","method"]
    cmp("TableS3A","S3A",k+["mechanism"],[(m,("W1" if m=="Wasserstein" else m)+"_mean") for m in METRICS]+[(m+"_rank",("W1" if m=="Wasserstein" else m)+"_rank") for m in METRICS]+[(m+"_sd",("W1" if m=="Wasserstein" else m)+"_sd") for m in METRICS])
    cmp("TableS3B_summary","S3B_summary",k+["diagnostic_comparison"],[("median_bias","median_relative_bias_pct"),("n","n_feature_mechanism")])
    cmp("Figure3A_values","S3B_fig3A",k,[("dot","dot_median_across_comparisons"),("lo","whisker_min"),("hi","whisker_max"),("n","n_comparisons")])
    cmp("Figure3B_values","S3C_fig3B",k+["diagnostic_comparison"],[("x","median_pooled_sd_ratio"),("y","median_signed_mean_difference_ratio"),("n","n_feature_mechanism")])
    cmp("Figure3C_values","S3D_fig3C",k,[("dot","dot_mean_across_mechanisms"),("lo","whisker_min"),("hi","whisker_max"),("reference","reference_pct"),("n","n_mechanisms")])
    cmp("TableS3E_summary","S3E_summary",k+["diagnostic_comparison"],[("draw_avg","analyze_first_median_relative_bias_pct"),("score_mean","average_first_median_relative_bias_pct"),("reversal","reversal")])
    cmp("TableS3E_MSE_mean5_long","S3E_MSE_mean5",k+["mechanism"],[("ratio","ratio_analyze_first"),("MSE","MSE_analyze_first"),("best_MSE","best_single_prediction_MSE")],lambda x:x[x["mode"]=="draw_avg"])
    cmp("TableS3B","S3B",k+["mechanism","diagnostic_comparison","feature"],[("d_ref","reference_d"),("d_imp","average_imputed_d"),("d_imp_sd","imputed_d_sd_across_runs"),("relative_bias_pct","relative_bias_pct"),("relative_bias_sd_pct","relative_bias_sd_pct"),("sign_reversal_n","sign_reversal_n"),("sign_reversal_rate","sign_reversal_rate")])
    cmp("TableS3C","S3C",k+["mechanism","diagnostic_comparison","feature"],[("reference_mean_difference","reference_mean_difference"),("imputed_mean_difference","imputed_mean_difference"),("reference_pooled_sd","reference_pooled_sd"),("imputed_pooled_sd","imputed_pooled_sd"),("mean_diff_ratio","signed_mean_difference_ratio"),("pooled_sd_ratio","pooled_sd_ratio")])
    cmp("TableS3G_permutation","S3G_permutation",k+["mechanism"],[(v,v) for v in ["n_tests","n_runs","draws_per_run","mean_accuracy","n_significant_permutation","n_significant_normal_approx","null_sd_median","pct_significant_permutation","pct_significant_normal_approx"]])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);p.add_argument("--reference",required=True);a=p.parse_args();main(a.out,a.reference)
