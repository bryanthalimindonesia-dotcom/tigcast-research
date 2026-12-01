"""Frozen product-level VISUELLE experiment. Raw data and vectors stay local."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEED = 20261104
VALIDATION_START = pd.Timestamp('2018-11-26')
TEST_START = pd.Timestamp('2019-05-27')
K_GRID = (15, 50, 150)
TAG_NAMES = ['category', 'color', 'fabric']


def partition(date):
    date = pd.Timestamp(date)
    available = date + pd.Timedelta(days=14)
    if date < VALIDATION_START:
        return 'train' if available <= VALIDATION_START else 'gap'
    if date < TEST_START:
        return 'validation' if available <= TEST_START else 'gap'
    return 'test'


def lagged_trends(table, launch, tags):
    """No value whose week could overlap launch; missing sentinel stays unknown."""
    before = table.loc[table.index <= launch-pd.Timedelta(days=7)].tail(8)
    values = []
    for tag in tags:
        if tag not in before:
            values.extend([np.nan, np.nan]); continue
        v = before[tag].to_numpy(dtype=float)
        recent, old = v[-4:], v[:-4]
        last = np.mean(recent[np.isfinite(recent)]) if np.isfinite(recent).any() else np.nan
        previous = np.mean(old[np.isfinite(old)]) if np.isfinite(old).any() else np.nan
        values.extend([last, last-previous])
    return values


def catalogue(root, embeddings):
    sales = pd.read_csv(root/'sales.csv', parse_dates=['release_date'])
    if sales[['image_path','retail']].duplicated().any():
        raise ValueError('Repeated product/shop keys; audit before proceeding.')
    for key in ['external_code','category','color','fabric','season']:
        if sales.groupby('image_path')[key].nunique(dropna=False).max() != 1:
            raise ValueError(f'Conflicting product metadata: {key}')
    first = sales.groupby('image_path').release_date.transform('min')
    initial = sales.loc[sales.release_date.eq(first)].copy()
    price = pd.read_csv(root/'price_discount_series.csv', usecols=['external_code','retail','price'])
    initial = initial.merge(price,on=['external_code','retail'],how='left',validate='one_to_one')
    weekly = initial[['0','1']].apply(pd.to_numeric,errors='coerce')
    initial['invalid'] = ~np.isfinite(weekly).all(axis=1) | (weekly < 0).any(axis=1)
    initial['target'] = weekly.sum(axis=1,min_count=2)
    products = initial.groupby('image_path',sort=True).agg(
        product_id=('external_code','first'),launch=('release_date','first'),
        category=('category','first'),color=('color','first'),fabric=('fabric','first'),
        season=('season','first'),target=('target','mean'),price=('price','median'),
        initial_shops=('retail','nunique'),invalid=('invalid','any')).reset_index()
    products = products.sort_values(['launch','image_path'],kind='stable').reset_index(drop=True)
    products['split'] = products.launch.map(partition)
    products.loc[products.invalid,'split'] = 'invalid_target'
    archive = np.load(embeddings, allow_pickle=False)
    lookup = {str(p):i for i,p in enumerate(archive['paths'])}
    if len(lookup) != len(archive['paths']):
        raise ValueError('Duplicate embedding keys')
    missing_photo = ~products.image_path.isin(lookup)
    products.loc[missing_photo,'split'] = 'unreadable_photo'
    indices = [lookup.get(p,0) for p in products.image_path]
    vectors = archive['vectors'][indices]
    hashes = archive['sha256'][indices].copy()
    hashes[missing_photo.to_numpy()] = ''
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
        raise ValueError('Embedding vectors must be finite and unit length.')
    seen = {}
    duplicate_cross = 0
    for i,h in enumerate(hashes):
        split = products.loc[i,'split']
        if split not in ['train','validation','test']: continue
        if h in seen and seen[h] != split:
            products.loc[i,'split'] = 'duplicate_photo'; duplicate_cross += 1
        else: seen[h] = split
    products['photo_sha256'] = hashes
    trends = pd.read_csv(root/'vis2_gtrends_data.csv',index_col='date',parse_dates=True).replace(-1,np.nan).sort_index()
    t = np.array([lagged_trends(trends,row.launch,[row[k] for k in TAG_NAMES]) for _,row in products.iterrows()])
    for i in range(6): products[f'trend_{i}'] = t[:,i]
    audit = dict(source_products=len(products),source_shop_rows=len(sales),initial_shop_rows=len(initial),
                 shops=int(sales.retail.nunique()),seasons=sorted(sales.season.unique().tolist()),
                 photos=len(lookup),unreadable_photos=int(missing_photo.sum()),embedding_dimensions=int(vectors.shape[1]),
                 duplicate_photo_cross_split=duplicate_cross,extra_exact_photo_copies=len(hashes)-len(set(hashes)),
                 split_counts={str(k):int(v) for k,v in products.split.value_counts().items()},
                 products_with_different_shop_dates=int((sales.groupby('image_path').release_date.nunique()>1).sum()),
                 zero_total_shop_rows=int((sales[[str(i) for i in range(12)]].sum(axis=1)==0).sum()))
    return products,vectors,audit


def numeric_distance(reference,query):
    reference=np.asarray(reference,float);query=np.asarray(query,float)
    if reference.ndim==1: reference=reference[:,None];query=query[:,None]
    parts=[]
    for j in range(reference.shape[1]):
        r,q=reference[:,j],query[:,j]
        valid=r[np.isfinite(r)]
        scale=np.subtract(*np.percentile(valid,[75,25])) if len(valid) else 1.
        if scale<=1e-8: scale=max(float(np.std(valid)) if len(valid) else 0,1.)
        dist=np.minimum(np.abs(q[:,None]-r[None,:])/scale,1.)
        dist[~np.isfinite(dist)]=1.
        parts.append(dist)
    return np.mean(parts,axis=0).astype('float32')


def distances(ref,query,rv,qv):
    output={}
    for key in TAG_NAMES:
        r=ref[key].fillna('').to_numpy();q=query[key].fillna('').to_numpy()
        output[key]=((q[:,None]!=r[None,:])|(q[:,None]=='')|(r[None,:]=='')).astype('float32')
    output['image']=np.clip((1-qv@rv.T)/2,0,1).astype('float32')
    ra=2*np.pi*(ref.launch.dt.dayofyear.to_numpy()-1)/365.25
    qa=2*np.pi*(query.launch.dt.dayofyear.to_numpy()-1)/365.25
    output['timing']=((1-np.cos(qa[:,None]-ra[None,:]))/2).astype('float32')
    output['price']=numeric_distance(ref.price,query.price)
    keys=[f'trend_{i}' for i in range(6)]
    output['trends']=numeric_distance(ref[keys],query[keys])
    return output


def neighbours(parts,groups,weights,max_k=150):
    d=sum(parts[g]*w for g,w in zip(groups,weights))
    # Stable sorting gives deterministic ties, ordered by launch then image path.
    return np.argsort(d,axis=1,kind='stable')[:,:max_k]


def predict(nearest,y,k):
    return np.expm1(np.log1p(y[nearest[:,:min(k,nearest.shape[1])]]).mean(axis=1))


def metrics(y,p):
    rho=spearmanr(y,p).statistic if np.std(p)>1e-10 and np.std(y)>1e-10 else None
    return dict(mae=float(np.mean(np.abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))),
                log_mae=float(np.mean(np.abs(np.log1p(y)-np.log1p(p)))) ,rho=float(rho) if rho is not None and np.isfinite(rho) else None)


def weights_for(size,learned):
    values=[np.full(size,1/size)]
    if learned and size>1:
        values.extend(np.eye(size));values.extend(np.random.default_rng(SEED+size).dirichlet(np.ones(size),48))
    return values


def fit(name,groups,learned,parts,train_y,val_y):
    best=None;search=[]
    for candidate,w in enumerate(weights_for(len(groups),learned)):
        nn=neighbours(parts,groups,w)
        for k in K_GRID:
            prediction=predict(nn,train_y,k)
            score=metrics(val_y,prediction)
            row=dict(candidate=candidate,k=k,weights={g:float(x) for g,x in zip(groups,w)},mae=score['mae'])
            search.append(row)
            if best is None or score['mae']<best['validation']['mae']-1e-12:
                best=dict(id=name,groups=groups,k=k,weights=row['weights'],validation=score)
    return best,search


def baseline(ref,query,kind):
    median=float(ref.target.median())
    if kind=='global': return np.full(len(query),median)
    means=ref.groupby('category').target.median()
    return query.category.map(means).fillna(median).to_numpy()


def paired_interval(y,a,b,dates):
    diff=np.abs(y-a)-np.abs(y-b)
    codes,levels=pd.factorize(np.asarray(dates),sort=True)
    sums=np.bincount(codes,weights=diff);counts=np.bincount(codes)
    rng=np.random.default_rng(SEED); draws=[]
    for _ in range(1000):
        ids=rng.integers(0,len(levels),len(levels));draws.append(float(sums[ids].sum()/counts[ids].sum()))
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(mae_difference=float(diff.mean()),lower=float(lo),upper=float(hi),release_clusters=len(levels),bootstrap_repeats=1000)


def run(root,embeddings,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Keep completed results. Use an empty output folder.')
    out.mkdir(parents=True,exist_ok=True)
    df,vec,audit=catalogue(root,embeddings)
    df.to_csv(out/'catalogue_private.csv',index=False)
    df[~df.split.isin(['train','validation','test'])].to_csv(out/'excluded_private.csv',index=False)
    tr=df.split.eq('train').to_numpy();va=df.split.eq('validation').to_numpy();te=df.split.eq('test').to_numpy()
    ref=df[tr];val=df[va];test=df[te];ty=ref.target.to_numpy();vy=val.target.to_numpy();y=test.target.to_numpy()
    assert set(ref.image_path).isdisjoint(val.image_path) and set(test.image_path).isdisjoint(df[tr|va].image_path)
    assert (ref.launch+pd.Timedelta(days=14)<=VALIDATION_START).all()
    assert (val.launch+pd.Timedelta(days=14)<=TEST_START).all()
    dp=distances(ref,val,vec[tr],vec[va])
    configs=[('tags_equal',TAG_NAMES,False),('tags_weighted',TAG_NAMES,True),
             ('image', ['image'],False),('tags_image_equal',TAG_NAMES+['image'],False),
             ('tags_image_weighted',TAG_NAMES+['image'],True),
             ('context_equal',TAG_NAMES+['image','timing'],False),
             ('context_weighted',TAG_NAMES+['image','timing'],True),
             ('retrospective_equal',TAG_NAMES+['image','timing','price','trends'],False),
             ('retrospective_weighted',TAG_NAMES+['image','timing','price','trends'],True)]
    models=[];searches={}
    for kind in ['global','category']:
        models.append(dict(id=kind,validation=metrics(vy,baseline(ref,val,kind)),weights={},k=None))
    for name,groups,learned in configs:
        model,search=fit(name,groups,learned,dp,ty,vy);models.append(model);searches[name]=search
        print(name,'validation MAE',round(model['validation']['mae'],4),'k',model['k'],'weights',model['weights'],flush=True)
    selected=min((m for m in models if not m['id'].startswith('retrospective')),key=lambda m:m['validation']['mae'])['id']
    # Persist the frozen choices before the first final-test prediction.
    (out/'validation_choices.json').write_text(json.dumps(dict(selected=selected,models=models,search=searches),indent=2),encoding='utf8')
    del dp
    finalref=df[tr|va];fy=finalref.target.to_numpy()
    dp=distances(finalref,test,vec[tr|va],vec[te])
    predictions={}
    for model in models:
        name=model['id']
        if name in ['global','category']: pred=baseline(finalref,test,name)
        else: pred=predict(neighbours(dp,model['groups'],list(model['weights'].values())),fy,model['k'])
        predictions[name]=pred;model['test']=metrics(y,pred);model['selected']=name==selected
        print(name,'TEST',model['test'],flush=True)
    records=test[['image_path','product_id','launch','target']].copy()
    for name,pred in predictions.items():records[name]=pred
    records.to_csv(out/'test_predictions_private.csv',index=False)
    pairs={}
    for a,b in [('tags_image_weighted','tags_weighted'),('tags_image_equal','tags_equal'),('tags_weighted','tags_equal'),('tags_image_weighted','tags_image_equal'),('context_weighted','context_equal'),(selected,'category')]:
        pairs[f'{a}_minus_{b}']=paired_interval(y,predictions[a],predictions[b],test.launch)
    result=dict(schema=1,source='VISUELLE 2.0 / Nuna Lie',source_url='https://humaticslab.github.io/forecasting/visuelle',
                scope='One retailer in Italy, 2017–2019 seasons. Research only; not a forecast for another brand.',
                target='Mean observed sales in the first two reported weekly bins across recorded initial-launch shops',
                primary_metric='MAE in observed units per recorded initial shop',audit=audit,
                cutoffs=dict(validation='2018-11-26',test='2019-05-27',label_maturity_days=14),
                encoder=json.loads(embeddings.with_suffix('.json').read_text()),methods=models,selected=selected,paired_comparisons=pairs,
                split_dates={s:dict(first=str(df.loc[df.split.eq(s),'launch'].min().date()),last=str(df.loc[df.split.eq(s),'launch'].max().date())) for s in ['train','validation','test']},
                source_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['sales.csv','price_discount_series.csv','vis2_gtrends_data.csv']},
                protocol_sha256=hashlib.sha256(Path(__file__).with_name('PROTOCOL.md').read_bytes()).hexdigest(),
                limitations=[
                    'Recorded shops/products exclude some zero-sale combinations; stockouts and exposure are not fully observed. This is observed sales, not latent demand.',
                    'Shop release dates differ. Only the earliest-release cohort defines the target; later shop launches are excluded.',
                    'Two reported weekly bins are treated as mature after 14 days; exact record-publication timestamps are not supplied.',
                    'Tags and product-photo capture times are not supplied. Launch-time availability is a retrospective assumption.',
                    'Price and Google Trends variants are retrospective sensitivities: price recording time and historical Trends vintages are unverified.',
                    'No exact photo duplicates cross splits; similar designs with different photos may remain.',
                    'Weights are selected for this smoother and validation period, not causal feature importance or universal fashion weights.',
                    'One frozen generic encoder is tested. A negative image result does not rule out other image representations.',
                    'Public results contain aggregates and original analysis code only. Data redistribution and commercial-image use permissions are not established.',
                    'No user-photo similarity is converted into Bayesian prior strength, buying probability or stock orders.'
                ])
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    # Catalogue and vectors for an optional local retrieval exercise; never published.
    np.savez_compressed(out/'reference_private.npz',paths=finalref.image_path.to_numpy(dtype=str),vectors=vec[tr|va])
    print('Saved local research run:',out,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.data,a.embeddings,a.output)
