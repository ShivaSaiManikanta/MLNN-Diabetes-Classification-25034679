"""Deterministic data audit; no fitted preprocessing or imputation."""
import argparse, json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=['Pregnancies','Glucose','Blood pressure','Skin thickness','Insulin','BMI','Pedigree function','Age','Outcome']
HEADERS=['Pregnancies','glucose_level (mg/dL)','Blood Pressure','SKIN_THICKNESS','Insulin (mu U/ml)','BMI','Diabetes_Pedigree_Func','Age','Outcome / Target']
UNITS={'Glucose':'mg/dL','Blood pressure':'mmHg','BMI':'kg/m2'}
LABELS={k:v for v,keys in [(0,['0','0.0','negative','neg','no','false']),(1,['1','1.0','positive','pos','yes','true'])] for k in keys}

def parse(value, column):
    if pd.isna(value): return np.nan
    token=str(value).strip().lower()
    if token in {'','?','missing'}: return np.nan
    if column=='Insulin' and token=='zero': return 0.0
    if column in UNITS: token=re.sub(r'\s*'+re.escape(UNITS[column].lower())+r'$', '', token)
    token=token.strip().strip('"').strip().replace(',','.')
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',token):
        raise ValueError(f'Unexpected token in {column}: {value!r}')
    return float(token)

def audit(source, output):
    output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(source,sheet_name='Data',header=1)
    if list(raw.columns.str.strip())!=HEADERS: raise ValueError('Unexpected workbook schema')
    raw.columns=NAMES
    duplicates=raw.duplicated()
    raw.loc[duplicates].to_csv(output/'exact_duplicates.csv',index_label='source_index')
    data=raw.loc[~duplicates].copy()
    audit=[]; events=[]
    for column in NAMES[:-1]:
        original=data[column].copy()
        parsed=original.map(lambda x:parse(x,column))
        direct=pd.to_numeric(original,errors='coerce')
        recovered=direct.isna() & parsed.notna()
        invalid=parsed.lt(0)
        if column in ['Glucose','Blood pressure','Skin thickness','Insulin','BMI']: invalid |= parsed.eq(0)
        if column=='Age': invalid |= parsed.le(0)|parsed.gt(120)
        cleaned=parsed.mask(invalid)
        for idx in original.index[recovered|invalid|(original.notna() & parsed.isna())]:
            events.append({'excel_row':idx+3,'variable':column,'original':original.loc[idx],'cleaned':cleaned.loc[idx],'reason':'invalid measurement' if invalid.loc[idx] else 'missing marker' if pd.isna(parsed.loc[idx]) else 'format recovered'})
        audit.append({'variable':column,'blank':int(original.isna().sum()),'text_missing':int((original.notna() & parsed.isna()).sum()),'format_recovered':int(recovered.sum()),'usable_recovered':int((recovered & ~invalid).sum()),'numeric_text':int((original.map(lambda x: isinstance(x,str)) & parsed.notna()).sum()),'invalid_numeric':int(invalid.sum()),'missing_final':int(cleaned.isna().sum()),'missing_pct':100*cleaned.isna().mean()})
        data[column]=cleaned
    labels=data.Outcome.map(lambda x: LABELS.get(str(x).strip().lower(),np.nan))
    if labels.isna().any(): raise ValueError('Unknown or missing outcome label; review manually')
    data.Outcome=labels.astype(int)
    canonical_duplicates=data.duplicated()
    if canonical_duplicates.any():
        raise ValueError('Additional canonical duplicates: review before splitting')
    data.to_csv(output/'cleaned_data.csv',index=False)
    pd.DataFrame(events).to_csv(output/'cell_audit.csv',index=False)
    summary=pd.DataFrame(audit); summary.to_csv(output/'cleaning_summary.csv',index=False)
    features=data[NAMES[:-1]]; corr=data.corr(); corr.to_csv(output/'pearson_correlations.csv')
    data.notna().astype(int).T.dot(data.notna().astype(int)).to_csv(output/'correlation_pair_counts.csv')
    features.describe().T.to_csv(output/'descriptive_statistics.csv')
    counts=data.Outcome.value_counts().sort_index(); counts.to_csv(output/'class_counts.csv')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(output/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(output/(name+'.svg'),bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); bars=ax.bar(['Negative (0)','Positive (1)'],counts.values); ax.bar_label(bars,labels=[f'{n} ({n/len(data):.1%})' for n in counts],padding=4); ax.set(ylim=(0,max(counts)*1.17),ylabel='Observations',title='Diabetes outcome distribution'); save(fig,'01_class_distribution')
    fig,axes=plt.subplots(4,2,figsize=(10,12));
    for ax,column in zip(axes.flat,features):
        values=features[column].dropna(); ax.hist(values,bins='auto',edgecolor='white'); ax.set(title=f'{column} (n={len(values)})',xlabel=column,ylabel='Frequency')
    save(fig,'02_feature_distributions')
    fig,ax=plt.subplots(figsize=(8,4.8)); missing=features.isna().mean().mul(100).sort_values(); bars=ax.barh(missing.index,missing); ax.bar_label(bars,fmt='%.1f%%',padding=4); ax.set(xlim=(0,max(missing)*1.2),xlabel='Missing observations (%)',title='Missing measurements after cleaning'); save(fig,'03_missingness')
    patterns=features.isna().apply(lambda r:', '.join(r.index[r]) or 'Complete',axis=1).value_counts(); patterns.to_csv(output/'missing_patterns.csv'); fig,ax=plt.subplots(figsize=(10,6)); top=patterns.head(10).sort_values(); bars=ax.barh(top.index,top); ax.bar_label(bars,padding=3); ax.set(xlim=(0,max(top)*1.15),xlabel='Observations',title='Ten most frequent missingness patterns'); save(fig,'04_missing_patterns')
    fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right'); ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v=corr.iloc[i,j]; ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.65 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Pearson r'); ax.set_title('Pairwise correlations (available observations)'); save(fig,'05_correlations')
    print(summary.to_string(index=False)); print('Rows',len(raw),len(data),'canonical duplicates',canonical_duplicates.sum(),'complete',features.notna().all(axis=1).sum()); print(counts); print(corr.round(3)); print(patterns.head(10)); print(features.describe().T)


from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from xgboost import XGBClassifier
SEED=42

def train(source, output):
    output.mkdir(parents=True, exist_ok=True)
    data=pd.read_csv(source)
    if list(data.columns)!=NAMES or set(data.Outcome)!={0,1} or data.drop(columns="Outcome").duplicated().any():
        raise ValueError('Expected unique cleaned records with eight predictors and binary Outcome')
    X=data.drop(columns='Outcome'); y=data.Outcome
    results=[]; selected=[]; predictions=[]; partitions=[]
    for test_size in (.2,.3):
        split=f'{int(round((1-test_size)*100))}:{int(test_size*100)}'
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,stratify=y,random_state=SEED)
        partitions.extend({'split':split,'row':i,'partition':p,'outcome':int(y.loc[i])} for p,idx in [('train',X_train.index),('test',X_test.index)] for i in idx)
        cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
        models={
          'Random Forest':(RandomForestClassifier(random_state=SEED,n_jobs=1),{'n_estimators':[100,200,300],'max_depth':[3,5,8,None],'min_samples_leaf':[1,2,4,8],'min_samples_split':[2,5,10],'max_features':['sqrt',.75,1.0],'class_weight':[None,'balanced']}),
          'XGBoost':(XGBClassifier(random_state=SEED,n_jobs=1,tree_method='hist',eval_metric='logloss'),{'n_estimators':[100,200,300],'max_depth':[2,3,4,5],'learning_rate':[.03,.05,.1],'subsample':[.7,.85,1.0],'colsample_bytree':[.7,.85,1.0],'min_child_weight':[1,3,5],'reg_lambda':[1,3,10],'scale_pos_weight':[1,2]})}
        for name,(model,space) in [('Baseline',(DummyClassifier(strategy='most_frequent'),None)),*models.items()]:
            pipeline=Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('model',model)])
            if space:
                search=RandomizedSearchCV(pipeline,{'model__'+k:v for k,v in space.items()},n_iter=10,scoring='roc_auc',cv=cv,random_state=SEED,n_jobs=2,return_train_score=True,error_score='raise')
                search.fit(X_train,y_train); fitted=search.best_estimator_; i=search.best_index_; r=search.cv_results_
                selected.append({'split':split,'model':name,'cv_auc':r['mean_test_score'][i],'cv_sd':r['std_test_score'][i],'cv_train_auc':r['mean_train_score'][i],'gap':r['mean_train_score'][i]-r['mean_test_score'][i],'params':json.dumps({k.removeprefix('model__'):v for k,v in search.best_params_.items()})})
                pd.DataFrame(r).to_csv(output/f'cv_{split.replace(":","_")}_{name.replace(" ","_")}.csv',index=False)
                fig,ax=plt.subplots(figsize=(7,4)); order=np.arange(1,11); ax.errorbar(order,r['mean_test_score'],yerr=r['std_test_score'],fmt='o-',label='Validation AUC'); ax.plot(order,r['mean_train_score'],'s--',label='Training AUC'); ax.plot(order,np.maximum.accumulate(r['mean_test_score']),':',label='Best validation so far'); ax.set(xlabel='Sampled configuration (search order)',ylabel='ROC-AUC',title=f'{name} | {split}',xticks=order); ax.legend(); fig.tight_layout(); fig.savefig(output/f'search_{split.replace(":","_")}_{name.replace(" ","_")}.png',dpi=300); plt.close(fig)
            else:
                fitted=pipeline.fit(X_train,y_train)
                selected.append({'split':split,'model':name,'cv_auc':.5,'cv_sd':0,'cv_train_auc':.5,'gap':0,'params':'{}'})
            pred=fitted.predict(X_test); prob=fitted.predict_proba(X_test)[:,1]; tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
            results.append(dict(split=split,model=name,n_train=len(y_train),n_test=len(y_test),accuracy=accuracy_score(y_test,pred),balanced_accuracy=balanced_accuracy_score(y_test,pred),precision=precision_score(y_test,pred,zero_division=0),recall=recall_score(y_test,pred),specificity=tn/(tn+fp),f1=f1_score(y_test,pred),roc_auc=roc_auc_score(y_test,prob),average_precision=average_precision_score(y_test,prob),tn=tn,fp=fp,fn=fn,tp=tp))
            predictions.extend(dict(split=split,model=name,row=i,outcome=int(a),prediction=int(b),probability=c) for i,a,b,c in zip(X_test.index,y_test,pred,prob))
    for name,rows in [('holdout_results',results),('selected_parameters',selected),('predictions',predictions),('partitions',partitions)]: pd.DataFrame(rows).to_csv(output/(name+'.csv'),index=False)
    print(pd.DataFrame(results).to_string(index=False)); print(pd.DataFrame(selected).to_string(index=False))

from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

def evaluate(source,out):
 out.mkdir(parents=True,exist_ok=True)
 data=pd.read_csv(source/'cleaned_data.csv'); X=data.drop(columns='Outcome'); y=data.Outcome
 parts=pd.read_csv(source/'partitions.csv'); preds=pd.read_csv(source/'predictions.csv'); params=pd.read_csv(source/'selected_parameters.csv')
 curves=[]; importance=[]; comparisons=[]; metrics=[]
 def save(fig,name):
  fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=300); plt.close(fig)
 for split in ['80:20','70:30']:
  tag=split.replace(':','_'); p=preds[preds.split==split]; idx=parts[(parts.split==split)&(parts.partition=='train')].row.to_numpy(); xt=X.loc[idx]; yt=y.loc[idx]
  fig,axes=plt.subplots(1,3,figsize=(12,4))
  for ax,(name,g) in zip(axes,p.groupby('model',sort=False)):
   ConfusionMatrixDisplay.from_predictions(g.outcome,g.prediction,ax=ax,colorbar=False,display_labels=['Negative','Positive']); ax.set_title(name)
   metrics.append(dict(split=split,model=name,accuracy=accuracy_score(g.outcome,g.prediction),precision=precision_score(g.outcome,g.prediction,zero_division=0),recall=recall_score(g.outcome,g.prediction),f1=f1_score(g.outcome,g.prediction),balanced_accuracy=balanced_accuracy_score(g.outcome,g.prediction),roc_auc=roc_auc_score(g.outcome,g.probability),average_precision=average_precision_score(g.outcome,g.probability)))
  fig.suptitle('Holdout confusion matrices | '+split); save(fig,'confusion_'+tag)
  for kind in ['ROC','PR']:
   fig,ax=plt.subplots(figsize=(6,5))
   for name,g in p.groupby('model',sort=False):
    if kind=='ROC': RocCurveDisplay.from_predictions(g.outcome,g.probability,name=name,ax=ax)
    else: PrecisionRecallDisplay.from_predictions(g.outcome,g.probability,name=name,ax=ax)
   if kind=='ROC': ax.plot([0,1],[0,1],'k:')
   else: ax.axhline(p.outcome.mean(),ls=':',color='black',label='Prevalence'); ax.legend()
   ax.set_title(kind+' | holdout '+split); save(fig,kind.lower()+'_'+tag)
  a=p[p.model=='Random Forest'].set_index('row'); b=p[p.model=='XGBoost'].set_index('row').loc[a.index]; rng=np.random.default_rng(42); dif=[]
  for _ in range(2000):
   ii=np.concatenate([rng.choice(np.flatnonzero(a.outcome.to_numpy()==k),sum(a.outcome==k),replace=True) for k in [0,1]])
   dif.append(roc_auc_score(a.outcome.iloc[ii],b.probability.iloc[ii])-roc_auc_score(a.outcome.iloc[ii],a.probability.iloc[ii]))
  comparisons.append(dict(split=split,delta=roc_auc_score(a.outcome,b.probability)-roc_auc_score(a.outcome,a.probability),low=np.quantile(dif,.025),high=np.quantile(dif,.975)))
  for name in ['Random Forest','XGBoost']:
   par=json.loads(params[(params.split==split)&(params.model==name)].params.iloc[0]); steps=sorted(set([10,25,50,75,100,150,200,250,300])|{par['n_estimators']}); steps=[s for s in steps if s<=par['n_estimators']]; rf=name=='Random Forest'
   for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(xt,yt)):
    xtr,xva=xt.iloc[tr],xt.iloc[va]; ytr,yva=yt.iloc[tr],yt.iloc[va]
    model=RandomForestClassifier(**par,random_state=42,n_jobs=1) if rf else XGBClassifier(**par,random_state=42,n_jobs=1,tree_method='hist',eval_metric='logloss')
    pipe=Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('model',model)]).fit(xtr,ytr)
    imp=permutation_importance(pipe,xva,yva,scoring='roc_auc',n_repeats=10,random_state=42,n_jobs=1)
    for feature,vals in zip(X.columns,imp.importances):
     for repeat,val in enumerate(vals): importance.append(dict(split=split,model=name,fold=fold,feature=feature,repeat=repeat,auc_drop=val))
    atr=pipe[0].transform(xtr); ava=pipe[0].transform(xva)
    for step in steps:
     if rf:
      prob=lambda z: np.mean([t.predict_proba(z)[:,1] for t in model.estimators_[:step]],axis=0)
     else: prob=lambda z:model.predict_proba(z,iteration_range=(0,step))[:,1]
     curves.append(dict(split=split,model=name,fold=fold,step=step,train=roc_auc_score(ytr,prob(atr)),validation=roc_auc_score(yva,prob(ava))))
   c=pd.DataFrame(curves); c=c[(c.split==split)&(c.model==name)].groupby('step')[['train','validation']].agg(['mean','std']); fig,ax=plt.subplots(figsize=(7,4))
   for k in ['train','validation']: ax.errorbar(c.index,c[k]['mean'],yerr=c[k]['std'],marker='o',label=k)
   ax.set(xlabel='Number of trees' if rf else 'Boosting iterations',ylabel='ROC-AUC',title=name+' | '+split); ax.legend(); save(fig,'convergence_'+tag+'_'+('rf' if rf else 'xgb'))
   d=pd.DataFrame(importance); d=d[(d.split==split)&(d.model==name)].groupby(['feature','fold']).auc_drop.mean().groupby('feature').agg(['mean','std']).sort_values('mean'); fig,ax=plt.subplots(figsize=(7,4)); ax.barh(d.index,d['mean'],xerr=d['std']); ax.axvline(0,color='black',lw=1); ax.set(xlabel='Validation ROC-AUC decrease (mean ± fold SD)',title=name+' | '+split); save(fig,'importance_'+tag+'_'+('rf' if rf else 'xgb'))
 for name,rows in [('convergence',curves),('importance',importance),('paired_auc_bootstrap',comparisons),('metrics',metrics)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)


def verify(source, out):
    data = pd.read_csv(source/'cleaned_data.csv')
    parts = pd.read_csv(source/'partitions.csv')
    preds = pd.read_csv(source/'predictions.csv')
    reported = pd.read_csv(source/'holdout_results.csv')
    for split, partition in parts.groupby('split'):
        tr = set(partition.loc[partition.partition=='train','row'])
        te = set(partition.loc[partition.partition=='test','row'])
        assert not tr & te and tr | te == set(data.index)
        for name,g in preds[preds.split==split].groupby('model'):
            assert set(g.row)==te and g.row.is_unique
            assert np.array_equal(g.outcome,data.loc[g.row,'Outcome'])
            assert g.probability.between(0,1).all()
            tn,fp,fn,tp=confusion_matrix(g.outcome,g.prediction,labels=[0,1]).ravel()
            expected=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(g),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),specificity=tn/(tn+fp),f1=2*tp/max(1,2*tp+fp+fn),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,roc_auc=roc_auc_score(g.outcome,g.probability),average_precision=average_precision_score(g.outcome,g.probability))
            row=reported[(reported.split==split)&(reported.model==name)].iloc[0]
            for key,value in expected.items(): np.testing.assert_allclose(row[key],value,atol=1e-12)
    joined=reported.merge(pd.read_csv(out/'metrics.csv'),on=['split','model'],suffixes=('_train','_eval'),validate='one_to_one')
    assert len(joined)==6
    for key in ['accuracy','precision','recall','f1','balanced_accuracy','roc_auc','average_precision']:
        np.testing.assert_allclose(joined[key+'_train'],joined[key+'_eval'],atol=1e-12)
    print('PASS: partitions, predictions, confusion counts and all seven metrics')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Complete diabetes classification experiment')
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('results'))
    args=parser.parse_args()
    try:
        audit(args.source,args.output/'eda')
        train(args.output/'eda'/'cleaned_data.csv',args.output/'models')
        import shutil
        shutil.copyfile(args.output/'eda'/'cleaned_data.csv',args.output/'models'/'cleaned_data.csv')
        evaluate(args.output/'models',args.output/'evaluation')
        verify(args.output/'models',args.output/'evaluation')
    except Exception as exc:
        parser.exit(1,f'Experiment failed: {exc}\n')
