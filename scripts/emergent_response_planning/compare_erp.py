"""Join a model's analyze_erp summary.csv with paper_targets.csv into baseline_comparison rows.
Usage: python compare_erp.py <summary.csv> <model-key> <paper-model-name>"""
import sys
import pandas as pd
summ, key, name = sys.argv[1:4]
D = "data/results/emergent-response-planning/"
pt = pd.read_csv(D + "paper_targets.csv")
pt = pt[(pt.model == name) & pt.metric.isin(["spearman", "f1"])]
s = pd.read_csv(summ)
rows = []
for _, r in pt.iterrows():
    m = s[(s.attribute == r.attribute) & (s.train_dataset == r.train_dataset) & (s.test_dataset == r.test_dataset) & (s.metric == r.metric)]
    o = m[m.selection == "oracle_test"].iloc[0]; v = m[m.selection == "val_select"].iloc[0]
    rows.append(dict(figure=r.figure, model=name, attribute=r.attribute, train_dataset=r.train_dataset, test_dataset=r.test_dataset,
                     metric=r.metric, chance=r.random_baseline, paper=r.value, paper_err=r.err_halfwidth,
                     replication_oracle=round(o.value, 4), replication_val_select=round(v.value, 4), val_select_sd=round(v.sd, 4),
                     delta_oracle=round(o.value - r.value, 4), delta_val_select=round(v.value - r.value, 4)))
pd.DataFrame(rows).sort_values("figure").to_csv(sys.stdout, index=False, header=False)
