"""Exhaustive independent recovery of textile v5, with a calibration ablation.

Inputs: only the three plate images and three CSVs. No generator, search
code, reference answer, known coordinates or calibration is needed.
For a given local checkerboard shift H, T = Q - odd*H is additive in
row and column. Write T[r,c]=X[r]-X[6+c], independently for x and y.
Both coordinates use two-pixel units during shortest-path propagation.
Each network D[i,j] bounds X[i]-X[j] from above. Incremental closure after
pinning one point uses the fact that a shortest simple path uses at most
one of the two added opposite arcs. We process 25 hypotheses in parallel.
Connectedness after any one deleted reading ensures that T is fixed at
all 36 sites by the time a recursive branch reaches its leaf.

For every surviving T, step errors have small interval domains. Additional
constraints on true positions P are bounds on sums of two error prefixes,
independently on each local axis. We count all solutions, including when
boundaries couple step errors, before comparing to any reference.
"""
from pathlib import Path
import hashlib, itertools, csv, json, sys, time, math
import cv2
import numpy as np

inp = Path(sys.argv[1]).resolve()
outdir = Path(sys.argv[2]).resolve()
outdir.mkdir(parents=True,exist_ok=True)
tol = np.array([2,2,2,1,1,1],dtype=np.int16)
radii = [0,1,2,4,7,13,22]
records = ['R%02d'%k for k in range(1,9)]
def csv_load(name):
    out={key:[] for key in records}
    with (inp/name).open() as fp:
        rd=csv.reader(fp)
        next(rd)
        for key,*v in rd:
            out[key].append(tuple(map(int,v)))
    return {k:sorted(v) for k,v in out.items()}

sites = csv_load('footprint.csv')
readings = csv_load('readings.csv')
targets = csv_load('targets.csv')
for k in records:
    assert len(sites[k])==len(set(sites[k]))==18
    assert [a[0] for a in readings[k]]==list(range(1,19))
    assert [a[0] for a in targets[k]]==[1,2,3]
    assert not set(sites[k]) & {(r,c) for _,r,c in targets[k]}
    # Every possible graph of 17 assigned sites spans and connects all 12 nodes.
    for miss in range(18):
        seen={0}
        for _ in range(12):
            for m,(r,c) in enumerate(sites[k]):
                if m!=miss and (r in seen or c+6 in seen):
                    seen.update([r,c+6])
        assert len(seen)==12

def all_features(g):
    h,w=g.shape
    s=cv2.integral(g,sdepth=cv2.CV_64F).astype(np.int64)
    def corner(i,j): return s[22+i:h-22+i:2,22+j:w-22+j:2]
    features=[]
    for k in radii:
        n=(2*k+1)**2
        total=corner(k+1,k+1)+corner(-k,-k)-corner(k+1,-k)-corner(-k,k+1)
        means=((total+n//2)//n).astype(np.int16)
        if k:
            features.append((prev-means).ravel())
        prev=means
    return features,prev.shape[1]

def pixels_for(sample,features,nx):
    dev=np.asarray(sample,dtype=np.int16)
    ranked = np.argsort(-np.abs(dev)/tol)
    q=ranked[0]
    idx=np.flatnonzero(np.abs(features[q]-dev[q])<=tol[q])
    for q in ranked[1:]:
        idx=idx[np.abs(features[q][idx]-dev[q])<=tol[q]]
    return np.column_stack((11+idx%nx,11+idx//nx)).astype(np.int32)

axes=np.array([[1,0],[0,1],[-1,0],[0,-1]],dtype=np.int32)
probe=np.array(list(itertools.product(range(-4,5,2),repeat=2)),dtype=np.int32)
odd=np.indices((6,6)).sum(axis=0)%2
nominal=np.array([[56,0]]*5+[[0,56]]*5)
def init(u,v,width,height,shifts):
    # Last two dimensions index H hypothesis and world axis.
    D=np.full((12,12,shifts.shape[2],2),10**6,dtype=np.int32)
    D[range(12),range(12)]=0
    D[:6,6:]=np.array([(width-23)//2,(height-23)//2])-shifts
    D[6:,:6]=shifts.transpose(1,0,2,3)-11
    for j in range(5):
        D[j+1,j]=28*v+6
        D[j,j+1]=-28*v+6
        D[6+j,7+j]=28*u+6
        D[7+j,6+j]=-28*u+6
    for k in range(12):
        D=np.minimum(D,D[:,k:k+1]+D[k:k+1,:])
    return D

def pin(D,a,b,p):
    one=D[:,a:a+1]+p+D[b:b+1,:]
    two=D[:,b:b+1]-p+D[a:a+1,:]
    return np.minimum(D,np.minimum(one,two))

def search(record,plate,g,pt):
    h,w = g.shape
    S=sites[record]
    row,col=np.array(S).T
    col=col+6
    order=sorted(range(18),key=lambda i:len(pt[i]))
    stats={'counts':[len(a) for a in pt], 'nodes':[0]*19,'live_branches':[0]*19,'solutions':[]}
    if len(pt[order[1]])==0:
        return stats
    assignment={}
    def verify(D,m,missing,basis,hid):
        # Recompute every matched reading directly from its native window.
        assert np.array_equal(D[:6,6:],-D[6:,:6].transpose(1,0,2))
        T=2*D[:6,6:]
        Q=T+odd[:,:,None]*(probe[hid]@basis)
        assert (Q>=22).all() and (Q<[w-22,h-22]).all() and (Q%2==0).all()
        for axis,long,slip in [(1,basis[0],basis[1]),(0,basis[1],basis[0])]:
            delta=np.diff(T,axis=axis)
            assert (np.abs(delta@long-56)<=12).all()
            assert (np.abs(delta@slip)<=12).all()
            assert (np.diff(delta,axis=1-axis)==0).all()
        for i,j in assignment.items():
            x,y=Q[S[j]]
            means=[int(g[y-k:y+k+1,x-k:x+k+1].sum(dtype=np.int64)+((2*k+1)**2)//2)//((2*k+1)**2) for k in radii]
            assert (np.abs(np.diff(means)+readings[record][i][1:])<=tol).all()
        r,c=S[m]
        stats['solutions'].append({'record':record,'plate':plate,'fault':[missing+1,r,c],
            'T':T.tolist(),'shape':[w,h],'basis':basis.tolist(),'H':probe[hid].tolist(),
            'sample_sites':[S[assignment[i]] if i!=missing else S[m] for i in range(18)]})
    def visit(D,remaining,free,omitted,basis,live):
        depth=18-len(remaining)
        stats['nodes'][depth]+=1
        stats['live_branches'][depth]+=len(live)
        if not remaining:
            assert len(free)==1 and omitted is not None
            for t,hid in enumerate(live):
                verify(D[:,:,t],free[0],omitted,basis,hid)
            return
        i=remaining[0]
        rest=remaining[1:]
        if omitted is None:
            visit(D,rest,free,i,basis,live)
            if not rest:
                return
        p=pt[i]
        if not len(p):
            return
        r,c=row[free],col[free]
        d=offsets[np.ix_(free,live)]
        lo,hi=-D[c,r]+d,D[r,c]+d
        if len(p)>200:
            # The first pin confines all later pixels to a fraction of the plate.
            left,top=lo.min(axis=(0,1))
            right,bottom=hi.max(axis=(0,1))
            p=p[(p[:,0]>=left)&(p[:,0]<=right)&(p[:,1]>=top)&(p[:,1]<=bottom)]
            if not len(p):
                return
        x=p[:,0,None,None]
        y=p[:,1,None,None]
        possible=(x>=lo[:,:,0]) & (x<=hi[:,:,0]) & (y>=lo[:,:,1]) & (y<=hi[:,:,1])
        for pixel,offset in zip(*np.nonzero(possible.any(axis=2))):
            site=free[offset]
            assignment[i]=site
            mask=possible[pixel,offset]
            if mask.all():
                sub=pin(D,r[offset],c[offset],p[pixel]-d[offset])
                subset=live
            else:
                sub=pin(D[:,:,mask],r[offset],c[offset],p[pixel]-d[offset,mask])
                subset=live[mask]
            visit(sub,rest,np.delete(free,offset),omitted,basis,subset)
            del assignment[i]
    for u,v in itertools.permutations(axes,2):
        if u@v==0:
            basis=np.stack((u,v))
            shifts=(odd[:,:,None,None]*(probe@basis//2)).astype(np.int32)
            offsets=shifts[row,col-6]
            visit(init(u,v,w,h,shifts),order,np.arange(18),None,basis,np.arange(len(probe)))
    return stats

def box(s):
    """Domains on ten step corrections, plus true-center boundary conditions."""
    T=np.array(s['T'])
    basis=np.array(s['basis'])
    ds=np.concatenate([np.diff(T[0],axis=0),np.diff(T[:,0],axis=0)])@basis.T
    errors=ds-nominal
    a=(T-22)@basis.T
    b=(T-((np.array(s['shape'])-23)//2*2))@basis.T
    return (np.maximum(-4,errors-8), np.minimum(4,errors+8),
            np.minimum(a,b), np.maximum(a,b))

def prefix(x):
    return np.concatenate([[0],np.cumsum(x)])

def count_axis(lo,hi,L,U):
    """Count exact step vectors on one of U,V. Retain two contrast witnesses."""
    if (lo>hi).any() or (L>U).any():
        return 0,None,None,False
    # If every lower/upper bound is attained by the two extremal vectors
    # inside image limits then the Cartesian interval product is exact.
    pmin=prefix(lo[:5])[None,:]+prefix(lo[5:])[:,None]
    pmax=prefix(hi[:5])[None,:]+prefix(hi[5:])[:,None]
    if (pmin>=L).all() and (pmax<=U).all():
        return math.prod(map(int,(hi-lo)//2+1)),lo,hi,False
    # Otherwise enumerate each half of the 10-variable domain (at most
    # 3125 x 3125). Given the column sequence, all row bounds are unary.
    domains=[range(int(a),int(b)+1,2) for a,b in zip(lo,hi)]
    columns=np.array(list(itertools.product(*domains[:5])),dtype=np.int32)
    rows=np.array(list(itertools.product(*domains[5:])),dtype=np.int32)
    rp=np.column_stack((np.zeros(len(rows),dtype=np.int32),rows.cumsum(axis=1)))
    count=0
    first=last=None
    for C in columns:
        cp=prefix(C)
        limits_low=(L-cp[None,:]).max(axis=1)
        limits_high=(U-cp[None,:]).min(axis=1)
        ids=np.flatnonzero(((rp>=limits_low)&(rp<=limits_high)).all(axis=1))
        if ids.size:
            count+=int(ids.size)
            if first is None:
                first=np.r_[C,rows[ids[0]]]
            last=np.r_[C,rows[ids[-1]]]
    return count,first,last,True

def project(s,cal):
    E=np.array(cal[:20]).reshape(10,2)
    H=np.array(cal[20:])
    assert np.array_equal(H,s['H'])
    assert (np.abs(cal)<=4).all() and (np.array(cal)%2==0).all()
    bias=np.stack([prefix(E[:5,j])[None,:]+prefix(E[5:,j])[:,None] for j in range(2)],axis=-1)
    basis=np.array(s['basis'])
    T=np.array(s['T'])
    P=T-bias@basis
    assert (P>=22).all() and (P<np.array(s['shape'])-22).all() and (P%2==0).all()
    assert np.array_equal(P[0,0],T[0,0])
    for axis,long,slip in [(1,basis[0],basis[1]),(0,basis[1],basis[0])]:
        delta=np.diff(P,axis=axis)
        assert (np.abs(delta@long-56)<=8).all()
        assert (np.abs(delta@slip)<=8).all()
        assert (np.diff(delta,axis=1-axis)==0).all()
    _,r,c=s['fault']
    answer=[s['plate'],*s['fault'],*P[r,c].tolist()]
    for _,r,c in targets[s['record']]:
        answer.extend(P[r,c].tolist())
    return answer

def join(cases,keys):
    """Exhaust all compatible H and all combinations of grid assignments."""
    n=0
    h_live=[]
    witnesses=[]
    same_h_multiple=False
    boundary_activations=0
    products=0
    for h in probe.tolist():
        good_for_h=0
        for group in itertools.product(*[[s for s in cases[k] if s['H']==h] for k in keys]):
            products+=1
            limits=list(zip(*(box(s) for s in group)))
            lo,hi,L,U=[f(c,axis=0) for f,c in zip([np.max,np.min]*2,limits)]
            counts=[count_axis(lo[:,j],hi[:,j],L[:,:,j],U[:,:,j]) for j in (0,1)]
            if not all(x[0] for x in counts):
                continue
            boundary_activations+=int(any(x[3] for x in counts))
            good_for_h+=1
            n+=math.prod(x[0] for x in counts)
            for i in (1,2):
                cal=np.stack([x[i] for x in counts],axis=-1).ravel().tolist()+h
                result={s['record']:project(s,cal) for s in group}
                result['calibration']=cal
                if result not in witnesses and len(witnesses)<3:
                    witnesses.append(result)
        if good_for_h:
            h_live.append(h)
            same_h_multiple |= good_for_h>1
    return {'joint_assignments':n,'feasible_H':h_live,'sets_before_step_filter':products,
            'exact_calibration_count':None if same_h_multiple else n,
            'boundary_restricted_groups':boundary_activations,'witnesses':witnesses,
            'query_ambiguity_witnessed':any(a[k][4:]!=b[k][4:] for a,b in itertools.combinations(witnesses,2) for k in keys)}

def main():
    begin=time.monotonic()
    audit={'opencv':cv2.__version__,'numpy':np.__version__,
        'hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inp.iterdir()) if p.suffix in ['.csv','.jpg']},
        'connected_after_any_deletion':8*18,'search':{}}
    cases={k:[] for k in records}
    for plate in 'ABC':
        g=cv2.imread(str(inp/(plate+'.jpg')),cv2.IMREAD_COLOR)[:,:,1].copy()
        features,nx=all_features(g)
        audit['search'][plate]={}
        for k in records:
            then=time.monotonic()
            p=[pixels_for(s[1:],features,nx) for s in readings[k]]
            part=search(k,plate,g,p)
            audit['search'][plate][k]=part
            cases[k].extend(part['solutions'])
            print(plate,k,'nodes',sum(part['nodes']),'solutions',len(part['solutions']),'seconds',round(time.monotonic()-then,3),flush=True)
        del features
    audit['seconds_search']=time.monotonic()-begin
    audit['grid_hypotheses']={k:len(v) for k,v in cases.items()}
    audit['joint']=join(cases,records)
    audit['alone']={k:join(cases,[k]) for k in records}
    audit['excluded']={k:join(cases,[j for j in records if j!=k]) for k in records}
    audit['seconds_total']=time.monotonic()-begin
    (outdir/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('grids', audit['grid_hypotheses'], 'elapsed',round(audit['seconds_total'],2))
    for group in ['alone','excluded']:
        print(group,{k:(a['joint_assignments'],len(a['feasible_H']),a['query_ambiguity_witnessed']) for k,a in audit[group].items()})
    j=audit['joint']
    print('joint',j['joint_assignments'])
    assert j['joint_assignments']==1
    (outdir/'recovered.json').write_text(json.dumps(j['witnesses'][0],indent=2)+'\n')

if __name__=='__main__':
    main()
