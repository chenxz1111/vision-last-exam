"""Fit scale arcs without source or rendering parameters. Bound radial calibration error."""
import argparse, hashlib, json, math, csv
from pathlib import Path
from itertools import groupby
import numpy as np
import cv2

# Manual reading of each original PNG. Thresholds A, B, BASE, TIGHT in cm.
# Per dial: inner cm, outer cm, +1 clockwise or -1 counterclockwise.
VISIBLE = {
 'T1': ((-35,45,-60,-40),[(-120,100,1),(100,-80,-1),(-80,120,-1),(-80,80,1)]),
 'T2': ((-40,60,-45,-15),[(120,-80,-1),(-80,120,1),(120,-80,1),(-120,120,-1)]),
 'T3': ((-40,50,-5,30),[(-80,140,-1),(140,-100,1),(-120,120,-1),(60,-40,1)]),
 'T4': ((-10,50,10,35),[(100,-60,1),(-100,120,-1),(-20,60,1),(120,-120,-1)])
}

def arc(label, labels, stats):
    x,y,w,h,_=stats[label]
    Y,X=np.where(labels[y:y+h,x:x+w]==label)
    X=X.astype(float)+x;Y=Y.astype(float)+y
    design=np.stack([2*X,2*Y,np.ones_like(X)],axis=1)
    a,b,c=np.linalg.lstsq(design,X*X+Y*Y,rcond=None)[0]
    return np.array([a,b]),math.sqrt(c+a*a+b*b)

def extract(crop, scale, cutoff):
    lo,hi,direction=scale
    mask=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)[:,:,1]>cutoff
    _,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    largest=np.argsort(stats[1:,4])[-2:]+1
    (cin,ri),(cout,ro)=[arc(i,labels,stats) for i in largest]
    center=(cin+cout)/2
    assert np.linalg.norm(cin-cout)<0.3
    dots=[]; badges=[]
    for i,(x,y,w,h,a) in enumerate(stats[1:],1):
        r=np.linalg.norm(centers[i]-center)
        if ri<r<ro and 9<=w<=13 and 9<=h<=13 and 60<a<130:
            dots.append(centers[i])
        if r>ro and 44<=w<=52 and 44<=h<=52:
            badges.append((int(a),i))
    assert len(dots)==72 and len(badges)==2,(len(dots),badges,cutoff)
    ((small,end),(large,start))=sorted(badges)
    assert large>4*small
    def angle(xy):
        x,y=xy-center
        return math.degrees(math.atan2(y,x))*direction
    origin=angle(centers[start])
    extent=(angle(centers[end])-origin)%360
    assert 250<extent<330
    def order(pt):
        return (angle(pt)-origin+15)%360-15
    dots=sorted(dots,key=order)
    theta=np.array(list(map(order,dots)))
    residual=abs(theta-np.linspace(0,extent,72))
    rs=np.linalg.norm(np.asarray(dots)-center,axis=1)
    # Two pixels of tangential displacement for BOTH badges and each dot.
    # atan is not an upper bound, use arcsin to enclose a circular uncertainty region.
    uncertainty=np.degrees(np.arcsin(2/rs))+math.degrees(math.asin(2/ro))
    remaining=extent/(2*71)-residual-uncertainty
    assert min(remaining)>0 and all(ri+2<r<ro-2 for r in rs)
    slope=(hi-lo)/(ro-ri)
    cm=lo+(rs-ri)*slope
    return cm,abs(slope),dict(inner_px=round(ri,4),outer_px=round(ro,4),
            ring_center_disagreement_px=round(float(np.linalg.norm(cin-cout)),4),
            center_xy_crop=np.round(center,3).tolist(),max_angular_residual_deg=round(float(max(residual)),4),
            min_remaining_half_spoke_margin_deg=round(float(min(remaining)),4),
            slope_cm_per_px=round(slope,6))

def runs(tests):
    passed=tests.all(axis=0)
    bridged=passed.copy()
    bridged[1:-1]|=passed[:-2]&passed[2:]
    answer=[]
    for bit,grp in groupby(range(len(bridged)),key=bridged.__getitem__):
        positions=list(grp)
        if bit and len(positions)>=4:
            a,b=positions[0],positions[-1]
            assert a>0 and b<71
            codes=[]
            for i in (a-1,b+1):
                failed=np.where(~tests[:,i])[0]
                assert len(failed)==1
                codes.append('ABG'[int(failed[0])])
            answer.append([a,b,*codes])
    return answer,[int(x) for x in np.where(bridged & ~passed)[0]]

def solve(path,thresholds,scales):
    frame=cv2.imread(str(path))
    assert frame.shape==(3240,3000,3)
    data=[];slopes=[]; info=[]
    for i,scale in enumerate(scales):
        y=(260,1750)[i//2]; x=1500*(i%2)
        crop=frame[y:y+1480,x:x+1500]
        variants=[extract(crop,scale,c) for c in (120,105,135)]
        cm,slope,report=variants[0]
        report['max_alt_mask_delta_cm']=round(float(max(np.max(abs(v[0]-cm)) for v in variants)),4)
        data.append(cm); slopes.append(slope);info.append(report)
    a,b,c,d=data
    # If each radius (inner, outer, point) has an independent error <= e,
    # (r-ri)/(ro-ri) increases in r and decreases in both ri and ro.
    # Extremes move the two arcs together, so the exact error is 2*e*|slope|.
    budgets=2*np.array([slopes[0],slopes[1],slopes[2]+slopes[3]])
    answer={}; checks={}; details=[]
    for label,gate in zip(('base','tight'),thresholds[2:]):
        margins=np.array([a-thresholds[0],thresholds[1]-b,c-d-gate])
        slack=abs(margins)-budgets[:,None]
        assert slack.min()>0
        cert=abs(margins)/budgets[:,None]
        r,t=np.unravel_index(cert.argmin(),cert.shape)
        answer[label],bridges=runs(margins>=0)
        checks[label]={'min_nominal_margin_cm':round(float(abs(margins).min()),5),
                       'min_slack_after_1px_cm':round(float(slack.min()),5),
                       'first_possible_gate_flip_px':round(float(cert.min()),5),
                       'limiting_gate':'ABG'[r],'limiting_index':int(t),'bridged_indices':bridges}
        for t in range(72):
            details.append([path.stem,label,t,*[round(float(v[t]),5) for v in data],
                            *np.round(margins[:,t],5).tolist(),*np.round(slack[:,t],5).tolist()])
    return answer,dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),dials=info,checks=checks),details

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('assets',type=Path)
    ap.add_argument('--compare',type=Path)
    args=ap.parse_args()
    answer={};checks={};table=[]
    for sheet,(gates,scales) in VISIBLE.items():
        ans,report,rows=solve(args.assets/(sheet+'.png'),gates,scales)
        answer[sheet]=ans; checks[sheet]=report;table.extend(rows)
        print(sheet,ans,report['checks'])
    Path('tide-answer.json').write_text(json.dumps(answer,indent=2)+'\n')
    Path('tide-evidence.json').write_text(json.dumps(checks,indent=2)+'\n')
    with open('tide-margins.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['sheet','setting','index','A_cm','B_cm','C_cm','D_cm','A_margin','B_margin','G_margin',
                         'A_slack_1px','B_slack_1px','G_slack_1px'])
        writer.writerows(table)
    if args.compare:
        assert json.loads(args.compare.read_bytes())==answer
        print('Exact match with submitted GT')
