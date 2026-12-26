"""Read visible panels, solve with a Boolean truth table and exhaust distinct plans.
Only read the task video, then optionally compare the final result with gt.json.
"""
from pathlib import Path
import argparse, hashlib, json, math
from itertools import combinations, permutations, product
import cv2
import numpy as np

LETTERS = "ABCDEFGHJKLMNP"
# Manual reading of zero-based frames 1,389,777,1165. Horizontal rows go
# left to right from plus to lamp. Internal columns go top to bottom.
# Uppercase NO, lowercase NC, dash wire, dot absent. Outer rails are wires.
MAPS = [
    [("bGah Pf-C", "K D l"), ("pb- NfD Kac", "HM J."),
     ("JCl Gbp","d E"), ("pgKC Bj-D Mh-e", "al NF ..")],
    [("jnLM d-kf", "P C H"), ("g-C- dhpL AfME", ".B .n Jk"),
     ("EHn jdA", "c M"), ("JmP eGf L-A", "Ch b.")],
    [("NCEb aL-f","G h k"), ("Cjpb -FEK -LNH", "ga .. dm"),
     ("bFH PEg", "d j"), ("chA NP- emB", "l. JK")],
    [("-HDM FnLg cEj-",".. pA bk"), ("Jbd kAF", "l G"),
     ("jPB- MdgC","e L n"), ("Dcl a-K EPn","Hj B.")],
]
# Manual transcription of fixed control legends and shuffled probe IDs.
LAYOUTS = [
    ("ENJFMBACGLPKHD","3142",[2,9,6,5,8,4,11,3,12,7,10,1]),
    ("DMLJFCAPEGKBNH","1234",[12,4,3,10,6,7,1,5,2,8,9,11]),
    ("GJCPHNDFLBEMKA","2431",[10,9,1,3,6,7,2,5,4,11,8,12]),
    ("ELBHPKGNFMADJC","2431",[7,2,10,5,1,4,12,9,11,6,8,3]),
]
def read_console(video):
    cap=cv2.VideoCapture(str(video))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT)==1552
    assert cap.get(cv2.CAP_PROP_FPS)==8
    panels=[]
    for p,(keys,lamps,ids) in enumerate(LAYOUTS):
        assert sorted(keys)==list(LETTERS) and sorted(ids)==list(range(1,13))
        rows=[]
        for _ in range(48):
            assert cap.grab()
        contrasts=[]; lamp_gaps=[]
        for t in range(17):
            patches=[]; readings=[]; stamps=[]
            for i in range(20):
                ok,frame=cap.read()
                assert ok
                if i not in (*range(3,9),*range(13,19)):continue
                stamps.append(frame[31:71,1410:1540].astype(float))
                if i<10:
                    states={}
                    for n,key in enumerate(keys):
                        r,c=divmod(n,7)
                        x=110+56*((p+r)%2)+146*c
                        # Large bright switch disc at one of the three marked levels.
                        lum=[]
                        for y in [291+264*r,345+264*r,399+264*r]:
                            lum.append(frame[y-12:y+13,x-12:x+13].mean())
                        contrasts.append(max(lum)-sorted(lum)[1])
                        states[key]="1.0"[int(np.argmax(lum))]
                    patches.append(''.join(states[k] for k in LETTERS))
                else:
                    measured={}
                    # Use the left-hand flat fill away from text and borders.
                    for k,y in zip(lamps,[266,400,534,668]):
                        b,g,r=frame[y-7:y+8,1325:1338].mean(axis=(0,1))
                        # BGR: blank slate-blue, OFF white, ON amber, ARM mint.
                        dist=[np.linalg.norm([b-b0,g-g0,r-r0]) for b0,g0,r0 in
                              ((86,65,40),(250,250,250),(112,207,249),(197,238,125))]
                        state='.01?'[int(np.argmin(dist))]
                        lamp_gaps.append(sorted(dist)[1]-min(dist))
                        if state!='.':measured[k]=state
                    assert len(measured)==2
                    readings.append(''.join(k+measured[k] for k in sorted(measured)))
            assert len(set(patches))==len(set(readings))==1
            assert max(np.mean(np.abs(s-stamps[0])) for s in stamps)<5
            assert readings[0].count('?')==(0 if t<5 else 2)
            rows.append(dict(step=('H%02d'%(t+1) if t<5 else 'T%02d'%ids[t-5]),
                             patch=patches[0],meters=readings[0],frame0=388*p+48+t*20))
        assert min(contrasts)>60 and min(lamp_gaps)>50
        panels.append(dict(steps=rows,min_switch_contrast=round(float(min(contrasts)),3),
                          min_meter_color_gap=round(float(min(lamp_gaps)),3)))
    cap.release()
    return panels

def truth(horizontal,vertical):
    rows=horizontal.split(); cols=vertical.split()
    h=len(rows); w=len(rows[0])
    assert all(len(r)==w for r in rows) and len(cols)==w-1 and all(len(c)==h-1 for c in cols)
    # Every bit in this Python integer represents one complete state of 14 actuators.
    states=np.arange(1<<14,dtype=np.uint16)
    all_on=(1<<len(states))-1
    edges={'-':all_on,'.':0}
    for i,k in enumerate(LETTERS):
        mask=int.from_bytes(np.packbits((states>>i)&1,bitorder='little').tobytes(),'little')
        edges[k]=mask
        edges[k.lower()]=all_on^mask
    nodes=2+h*(w-1)
    links=[[0]*nodes for _ in range(nodes)]
    def node(r,c):return 0 if c==0 else 1 if c==w else 2+r*(w-1)+c-1
    def link(a,b,k):links[a][b]=links[b][a]=edges[k]
    for r,row in enumerate(rows):
        for c,k in enumerate(row):link(node(r,c),node(r,c+1),k)
    for c,col in enumerate(cols,1):
        for r,k in enumerate(col):link(node(r,c),node(r+1,c),k)
    # Boolean Floyd-Warshall closure across all 16,384 commands simultaneously.
    for k in range(nodes):
        for i in range(nodes):
            if links[i][k]:
                for j in range(nodes):
                    links[i][j]|=links[i][k]&links[k][j]
    return np.unpackbits(np.frombuffer(links[0][1].to_bytes(2048,'little'),dtype=np.uint8),bitorder='little')

def solve(panel,networks):
    lamps=np.stack([truth(*network) for network in networks])
    faults=[]
    for i,j in combinations(range(14),2):
        for a,b in product(range(2),repeat=2):
            faults.append((f'{LETTERS[i]}{a} {LETTERS[j]}{b}',~((1<<i)|(1<<j)),(a<<i)|(b<<j)))
    assert len(faults)==364
    def apply(word,step):
        for i,char in enumerate(step['patch']):
            if char!='.':word=(word&~(1<<i))|(int(char)<<i)
        return word
    def sense(word,step,group):
        m=step['meters']
        a,b=int(m[0])-1,int(m[2])-1
        values=[(word&keep)|stuck for label,keep,stuck in group]
        return tuple((2*lamps[a,values]+lamps[b,values]).tolist())
    word=0; history=[]
    for step in panel['steps'][:5]:
        word=apply(word,step)
        actual=int(step['meters'][1::2],2)
        faults=[f for f,v in zip(faults,sense(word,step,faults)) if v==actual]
        history.append(len(faults))
    assert len(faults)>4
    probes={int(s['step'][1:]):s for s in panel['steps'][5:]}
    ids=range(1,13)
    memo={(): (word,(0,)*len(faults))}
    def plan(path):
        if path not in memo:
            prev,sig=plan(path[:-1])
            s=probes[path[-1]]; stored=apply(prev,s)
            out=sense(stored,s,faults)
            memo[path]=(stored,tuple(4*x+y for x,y in zip(sig,out)))
        return memo[path]
    def distinct(path):
        sig=plan(path)[1]
        return len(set(sig))==len(sig)
    audit={}
    policies={}
    for a in ids:
        first=plan((a,))[1]
        branches={}
        for v in range(4):
            ix=[i for i,r in enumerate(first) if r==v]
            options=[0] if len(ix)<2 else [b for b in ids if b!=a and
                    len({plan((a,b))[1][i] for i in ix})==len(ix)]
            branches[f'{v:02b}']={'size':len(ix),'options':options}
        audit[a]=branches
        count=math.prod(len(b['options']) for b in branches.values())
        if count:policies[a]=count
    first=min(policies)
    branches={k:dict(size=b['size'],next=min(b['options'])) for k,b in audit[first].items()}
    counts=[]
    for length in range(1,6):
        fixed=[p for p in permutations(ids,length) if distinct(p)]
        counts.append(dict(length=length,tested=math.perm(12,length),successful=len(fixed)))
        if fixed:break
    assert fixed
    result={'candidates':len(faults),'first':first,'branches':branches,'fixed':list(min(fixed))}
    certificate={'history_survivors':history,'hypotheses':[f[0] for f in faults],
                 'adaptive_plan_counts_by_first':policies,'branch_options':audit,
                 'fixed_counts':counts,'all_shortest_fixed_plans':fixed,
                 'fixed_signatures':[format(v, f'0{2*length}b') for v in plan(min(fixed))[1]]}
    return result,certificate

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('video',type=Path)
    ap.add_argument('--compare',type=Path)
    args=ap.parse_args()
    answer={}; log={}
    for i,(panel,maps) in enumerate(zip(read_console(args.video),MAPS),1):
        ans,proof=solve(panel,maps)
        print(f'P{i}',ans,'total adaptive plans',sum(proof['adaptive_plan_counts_by_first'].values()),'fixed',proof['fixed_counts'][-1])
        answer[f'P{i}']=ans; log[f'P{i}']={**panel,**proof}
    Path('relay-answer.json').write_text(json.dumps(answer,indent=2)+'\n')
    Path('relay-evidence.json').write_text(json.dumps(dict(sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
        actuator_order=LETTERS,panels=log),indent=2)+'\n')
    if args.compare:
        assert json.loads(args.compare.read_bytes())==answer
        print('Exact match with submitted GT')
