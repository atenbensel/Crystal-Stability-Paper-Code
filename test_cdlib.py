import numpy as np, cdlib as C
rng=np.random.default_rng(0)
def gen(N):
    x=rng.normal(size=N); y=rng.uniform(size=N)<1/(1+np.exp(-(2*x-2)))
    #lower pred = more likely stable
    pred=-x+rng.normal(scale=.5,size=N)
    return x,y,pred
q=0.2; res={k:[] for k in ['cfbh','wbh_naive_unw','wbh','wcs']}
for r in range(200):
    x,y,pred=gen(6000)
    #exchangeable cfbh
    cal=rng.uniform(size=6000)<0.1
    s=C.cfbh(pred[cal],y[cal],pred[~cal],q); res['cfbh'].append(C.evaluate(s,y[~cal])['fdp'])
    #designed calibration, tail-heavy
    pi=C.design_probs(pred,300,'tail',tail=-0.5,tail_share=0.8)
    cal=C.draw_calibration(pi,rng); w=(1-pi)/pi
    t=~cal
    s=C.cfbh(pred[cal],y[cal],pred[t],q); res['wbh_naive_unw'].append(C.evaluate(s,y[t])['fdp'])
    s=C.wbh(pred[cal],y[cal],pred[t],w[cal],w[t],q); res['wbh'].append(C.evaluate(s,y[t])['fdp'])
    if r<60:
        s=C.wcs(pred[cal],y[cal],pred[t],w[cal],w[t],q); res['wcs'].append(C.evaluate(s,y[t])['fdp'])
for k,v in res.items(): print(k, 'FDR %.3f'%np.mean(v), 'n',len(v))
