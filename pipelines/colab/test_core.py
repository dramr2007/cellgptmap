import numpy as np, time, cellgpt_core as C
def sim(signal, n=240, tiles=60, d=32, seed=0):
    r=np.random.default_rng(seed); y=(r.random(n)<0.3).astype(int); bags=[]
    mu=r.normal(size=d)*1.2
    for i in range(n):
        B=r.normal(size=(tiles,d)).astype(np.float32)
        k=int(tiles*(0.25 if y[i] else 0.05)) if signal else int(tiles*0.1)
        B[:k]+=mu                      # a minority "state" of tiles, commoner in responders
        bags.append(B)
    return bags,y,np.arange(n)
# step 1
r=np.random.default_rng(0); img=np.clip(np.stack([r.normal(200,25,(224,224)),r.normal(120,35,(224,224)),r.normal(170,25,(224,224))],-1),0,255).astype(np.uint8)
out=C.macenko_normalize(img); print('macenko', out.shape, out.dtype, 'changed', bool((out!=img).any()), 'white tile unchanged', bool((C.macenko_normalize(np.full((224,224,3),245,np.uint8))==245).all()))
print('tile size at 0.25 mpp', C.level0_tile_size(0.25), 'at 0.5', C.level0_tile_size(0.5), 'tissue frac', round(C.tissue_fraction(img),2), round(C.tissue_fraction(np.full((8,8,3),245,np.uint8)),2))
for name,sig in (('SIGNAL',True),('NULL',False)):
    bags,y,g=sim(sig); t=time.time()
    km=C.fit_prototypes(np.concatenate([b[:20] for b in bags]),k=8)
    comp=[C.slide_composition(b,km) for b in bags]; P=np.array([c[0] for c in comp]); H=np.array([c[1] for c in comp])
    mean=np.array([b.mean(0) for b in bags])
    ab=C.train_abmil(bags,y,g,epochs=12)
    rt,sim_=C.retrieval_oof(np.hstack([mean,P]),y,g)
    cb=C.combined_oof(np.column_stack([ab,rt,H]),y,g)
    cal=C.calibrate_oof(cb,y,g); dec,cov,unc=C.conformal_sets(cal,y,g)
    f=lambda p: '{auc:.3f} [{lo:.3f}, {hi:.3f}]'.format(**C.auc_ci(y,p,300))
    print(name,'ABMIL',f(ab),'| retrieval',f(rt),'| combined',f(cb),'| conformal coverage',round(cov,3),'uncertain',round(unc,3),'| entropy mean',round(H.mean(),2),'| %.0fs'%(time.time()-t))
csv,var=C.atlas_table(mean,[f'S{i}' for i in range(len(mean))],['BRCA']*len(mean)); print(csv.split('\n')[:2], [round(v,3) for v in var])
