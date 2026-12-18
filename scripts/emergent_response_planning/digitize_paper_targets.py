import pymupdf as fitz,re,csv,sys,os
FIG=sys.argv[1]; OUT=sys.argv[2]
panels=[ # file, figure, attribute, train, test
("exp_basicResults_ultrachat_spearman","Fig 2a","response_length","UltraChat","UltraChat"),
("exp_basicResults_gsm8k_spearman","Fig 2b","reasoning_steps","GSM8K","GSM8K"),
("exp_basicResults_TinyStories_f1_score","Fig 2c","character_choice","TinyStories","TinyStories"),
("exp_basicResults_commonsense_qa_f1_score","Fig 2d","multiple_choice_answer","CommonsenseQA","CommonsenseQA"),
("exp_basicResults_medmcqa_f1_score","Fig 2e","answer_confidence","MedMCQA","MedMCQA"),
("exp_basicResults_CREAK_f1_score","Fig 2f","factual_consistency","CREAK","CREAK"),
("exp_generalizationResults_ultrachat_To_alpaca_eval_spearman","Fig 3a","response_length","UltraChat","AlpacaEval"),
("exp_generalizationResults_gsm8k_To_MATH_spearman","Fig 3b","reasoning_steps","GSM8K","MATH"),
("exp_generalizationResults_TinyStories_To_ROCStories_f1_score","Fig 3c","character_choice","TinyStories","ROCStories"),
("exp_generalizationResults_commonsense_qa_To_social_i_qa_f1_score","Fig 3d","multiple_choice_answer","CommonsenseQA","SocialIQA"),
("exp_generalizationResults_medmcqa_To_ai2_arc-Challenge_f1_score","Fig 3e","answer_confidence","MedMCQA","ARC-Challenge"),
("exp_generalizationResults_CREAK_To_fever_f1_score","Fig 3f","factual_consistency","CREAK","FEVER"),
]
rows=[]
for fn,fig,attr,tr,te in panels:
    p=fitz.open(f"{FIG}/{fn}.pdf")[0]
    words=p.get_text("words")
    ticks=[(float(w[4]),(w[1]+w[3])/2,w[0]) for w in words if re.fullmatch(r'-?\d\.\d+',w[4])]
    xmin=min(t[2] for t in ticks); ticks=sorted([t for t in ticks if abs(t[2]-xmin)<15],key=lambda t:t[1])
    (v0,y0),(v1,y1)=(ticks[0][0],ticks[0][1]),(ticks[-1][0],ticks[-1][1])
    val=lambda y:v0+(y-y0)*(v1-v0)/(y1-y0)
    labels=[]
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines",[]):
            if abs(l["dir"][1])>0.3:
                t="".join(s["text"] for s in l["spans"]).strip()
                if '-' in t or t[:1].isupper() and 'Score' not in t and 'Coeff' not in t: labels.append((l["bbox"][2],t))
    labels=[t for x,t in sorted(labels) if t not in ('F1 Score','Correlation Coefficient')]
    legend={}
    for w in words:
        if w[4] in ('Spearman','Pearson','Kendall','F1','Baseline'): legend[w[4]]=(w[1]+w[3])/2
    bars=[];vlines=[];hlines=[]
    legcol={}
    for d in p.get_drawings():
        for it in d['items']:
            if it[0]=='re' and d.get('fill') is not None:
                r=it[1]; fill=tuple(round(c,3) for c in d['fill'])
                if r.width>2 and abs(val(r.y1))<0.02: bars.append((r.x0+r.width/2,val(r.y0),fill))
                elif r.width>2 and r.height<15:
                    cy=(r.y0+r.y1)/2
                    for k,ly in legend.items():
                        if abs(ly-cy)<6: legcol[fill]=k
            if it[0]=='l':
                a,b2=it[1],it[2]
                if abs(a.x-b2.x)<0.01 and abs(a.y-b2.y)>0.3: vlines.append((a.x,sorted([val(a.y),val(b2.y)])))
                if abs(a.y-b2.y)<0.01 and abs(a.x-b2.x)>100 and d.get('color') and d['color'][0]>0.7 and d['color'][1]<0.3: hlines.append(round(val(a.y),3))
    base=sorted(set(hlines))
    bars.sort()
    n=len(bars)//len(labels)
    for i,(x,v,fill) in enumerate(bars):
        model=labels[i//n]
        metric='F1' if n==1 else ['spearman','pearson','kendall'][i%n]
        if n>1 and fill in legcol: assert legcol[fill].lower()==metric,(fn,fill,legcol[fill],metric)
        if metric=='F1': metric='f1'
        err=[vl for vx,vl in vlines if abs(vx-x)<0.6 and vl[0]>0.01]
        sd=round((err[0][1]-err[0][0])/2,3) if err else ''
        rows.append(dict(figure=fig,attribute=attr,train_dataset=tr,test_dataset=te,model=model,
            value_type='digitized_vector_pdf',model_type='chat' if any(s in model for s in ('Instruct','Chat')) else 'base',
            metric=metric.lower(),value=round(v,3),err_halfwidth=sd,
            random_baseline=base[0] if base else '',source_file=fn+'.pdf'))
with open(OUT,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print(len(rows)); print(collections.Counter((r['figure'],r['metric']) for r in rows))
