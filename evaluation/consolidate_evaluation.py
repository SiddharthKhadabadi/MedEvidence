"""Recalculate saved draft metrics; no model inference or human review."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('evaluation'));p.add_argument('--output',type=Path,default=Path('evaluation/consolidated'));p.add_argument('--uploaded-names',action='store_true');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    names=['answer_scored_draft.csv','controlled_ablation_scored_draft.csv','detailed_answer_results.json','ground_truth.jsonl']
    if args.uploaded_names:names=['answer_scored_draft(1).csv','controlled_ablation_scored_draft(1).csv','detailed_answer_results(1).json','ground_truth(4).jsonl']
    paths=[args.input/n for n in names];a,b=[pd.read_csv(x) for x in paths[:2]];d=json.loads(paths[2].read_text(encoding='utf-8'));g={x['query_id']:x for x in map(json.loads,paths[3].read_text(encoding='utf-8').splitlines())};assert len(a)==len(d)==len(g)==50 and a.query_id.is_unique;assert len(b)==100 and not b.duplicated(['query_id','configuration']).any()
    lookup=a.set_index('query_id'); citations=[];responses={}
    for item in d:
        gt=item['ground_truth'];qid=gt['query_id'];assert gt==g[qid];r=item['pipeline_result'];ans=r['answer'];assert ans['answer']==lookup.loc[qid,'generated_answer'];responses[qid]=bool(ans['findings']);chunks={c['chunk_id']:c for c in r['investigation']['evidence']+r['verification']['additional_evidence']}
        for f in ans['findings']:
            c=chunks.get(f['chunk_id']);citations.append({'query_id':qid,'chunk_id':f['chunk_id'],'literal_match':bool(c and c['document_id']==f['document_id'] and f['statement'] in c['text'])})
    a['responded']=a.query_id.map(responses);assert a.responded.notna().all();scores=['correctness_score','completeness_score'];assert a[scores].isin([0,1,2]).all().all() and b[scores].isin([0,1,2]).all().all()
    for _,row in b[b.configuration=='with_verification'].iterrows():assert row.generated_answer==lookup.loc[row.query_id,'generated_answer']
    cat=a.groupby('category')[scores].mean().div(2);ab=b.groupby('configuration')[scores].mean().div(2);cat.to_csv(out/'category_scores.csv');ab.to_csv(out/'ablation_scores.csv');pd.DataFrame(citations).to_csv(out/'literal_citation_checks.csv',index=False);a[['query_id','category','answerable','responded',*scores,'reviewer_notes','review_status']].to_csv(out/'question_outcomes.csv',index=False)
    pos=a[a.answerable];neg=a[~a.answerable];summary={'assessment':'Existing AI-assisted draft scores; not independently rescored','questions':len(a),'answerable':len(pos),'normalized_correctness':a.correctness_score.mean()/2,'normalized_completeness':a.completeness_score.mean()/2,'answerable_correctness':pos.correctness_score.mean()/2,'answerable_full_credit':int((pos.correctness_score==2).sum()),'answerability_accuracy':float((a.responded==a.answerable).mean()),'negative_abstention':float((~neg.responded).mean()),'literal_findings_matched':sum(x['literal_match'] for x in citations),'literal_findings_checked':len(citations),'input_sha256':{n:hashlib.sha256(x.read_bytes()).hexdigest() for n,x in zip(names,paths)}}; (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for table,name,title in [(cat,'category_scores','Draft scores by query category'),(ab,'ablation_scores','Draft scores by verification configuration')]:
        ax=table.mul(100).plot.bar(figsize=(9,4.8),rot=15);ax.set_ylim(0,100);ax.set_ylabel('Normalized rubric score (%)');ax.set_title(title);ax.legend(['Correctness','Completeness']);ax.figure.tight_layout();ax.figure.savefig(out/(name+'.png'),dpi=300);plt.close(ax.figure)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
