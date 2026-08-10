"""Small controlled ablation lab for AION's proposed code-learning objectives.

This is NOT the 1B training run. It is a cheap falsification test on generated,
execution-derived toy programs. Benchmark questions/answers are not used.
Only techniques that beat the matched baseline on held-out program-state,
entity, hierarchy, edit, and refinement probes are candidates for AION-1B.
"""
from __future__ import annotations
import argparse, math, random, json
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED=1729
random.seed(SEED); torch.manual_seed(SEED)

# A tiny vocabulary of a synthetic programming language. The evaluator uses
# generated programs only; no public benchmark prompts or answers are present.
TOKENS = ["PAD","BOS","EOS","SET","ADD","MUL","IFGT","ELSE","END","LOOP","INC","RETURN",
          "A","B","C","D","E","F","0","1","2","3","4","5","6","7","8","9"]
V={t:i for i,t in enumerate(TOKENS)}
IV={i:t for t,i in V.items()}

@dataclass
class Example:
    ids:list[int]
    state_targets:list[int]
    entity_ids:list[int]
    level_targets:list[int]
    delta_targets:list[int]
    edit_ids:list[int]
    refinement_ids:list[int]


def make_program(rng):
    # Generated programs are deliberately simple enough for exact execution.
    a=rng.randrange(1,6); b=rng.randrange(1,6); op=rng.choice(["ADD","MUL"])
    toks=["BOS","SET","A",str(a),"SET","B",str(b),op,"A","B","SET","C","RETURN","C","EOS"]
    if op=="ADD": c=a+b
    else: c=a*b
    # state class is a compact symbolic state label: 0 initial, 1 A, 2 A+B, 3 C/result
    states=[]; cur=0
    for t in toks:
        if t=="SET" and not states: cur=1
        elif t==op: cur=2
        elif t=="C": cur=3
        states.append(cur)
    # Entity identity labels: A=1, B=2, C=3 wherever referenced.
    ents=[1 if t=="A" else 2 if t=="B" else 3 if t=="C" else 0 for t in toks]
    # Hierarchy: token 0, statement 1, expression/operator 2, return 3.
    levels=[]
    for t in toks:
        levels.append(3 if t=="RETURN" else 2 if t in {"ADD","MUL"} else 1 if t in {"SET","IFGT","ELSE","END","LOOP","INC"} else 0)
    # Delta: whether the current token changes a variable state.
    deltas=[1 if t in {"SET","ADD","MUL"} else 0 for t in toks]
    # Minimal semantic edit: swap ADD->MUL, preserve all other tokens.
    edit=[V["MUL"] if t=="ADD" else V[t] for t in toks]
    # Progressive refinement: mask an operation and recover it from context.
    refinement=[V["PAD"] if t in {"ADD","MUL"} else V[t] for t in toks]
    return Example([V[t] for t in toks],states,ents,levels,deltas,edit,refinement)


def batch(exs, device):
    x=torch.tensor([e.ids for e in exs],dtype=torch.long,device=device)
    return x, {
        "state":torch.tensor([e.state_targets for e in exs],dtype=torch.long,device=device),
        "entity":torch.tensor([e.entity_ids for e in exs],dtype=torch.long,device=device),
        "level":torch.tensor([e.level_targets for e in exs],dtype=torch.long,device=device),
        "delta":torch.tensor([e.delta_targets for e in exs],dtype=torch.long,device=device),
        "edit":torch.tensor([e.edit_ids for e in exs],dtype=torch.long,device=device),
        "refine":torch.tensor([e.refinement_ids for e in exs],dtype=torch.long,device=device),
    }


class TinyAION(nn.Module):
    def __init__(self, d=48, layers=1, heads=4):
        super().__init__(); self.d=d
        self.emb=nn.Embedding(len(TOKENS),d); self.pos=nn.Embedding(64,d)
        enc=nn.TransformerEncoderLayer(d,heads,4*d,batch_first=True,norm_first=True)
        self.tr=nn.TransformerEncoder(enc,layers)
        self.norm=nn.LayerNorm(d); self.lm=nn.Linear(d,len(TOKENS),bias=False)
        self.state=nn.Linear(d,4); self.entity=nn.Linear(d,4); self.level=nn.Linear(d,4); self.delta=nn.Linear(d,2)
        self.apply(self._init)
    def _init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,0,.02)
        if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,x):
        b,s=x.shape; h=self.emb(x)+self.pos(torch.arange(s,device=x.device))[None,:,:]
        mask=torch.triu(torch.ones(s,s,device=x.device,dtype=torch.bool),1)
        h=self.norm(self.tr(h,mask=mask)); return {"h":h,"lm":self.lm(h),"state":self.state(h),"entity":self.entity(h),"level":self.level(h),"delta":self.delta(h)}


def ce(logits,target): return F.cross_entropy(logits.reshape(-1,logits.size(-1)),target.reshape(-1))

TECHS={
    "dynamics":"state",
    "entity":"entity",
    "hierarchy":"level",
    "refinement":"refine",
    "minimal_edit":"edit",
}


def train_variant(name, train, val, steps=60, device="cpu"):
    m=TinyAION().to(device); opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=.01)
    for step in range(steps):
        exs=random.sample(train, min(24,len(train))); x,t=batch(exs,device); o=m(x)
        # Standard next-token loss is always present.
        loss=ce(o["lm"][:,:-1],x[:,1:])
        if name in TECHS:
            key=TECHS[name]
            if key=="refine": loss=loss+0.7*ce(o["lm"],t["refine"])
            elif key=="edit": loss=loss+0.7*ce(o["lm"],t["edit"])
            else: loss=loss+0.7*ce(o[key],t[key])
        elif name=="combined":
            loss=loss+0.45*ce(o["state"],t["state"])+0.35*ce(o["entity"],t["entity"])+0.25*ce(o["level"],t["level"])+0.35*ce(o["delta"],t["delta"])+0.45*ce(o["lm"],t["refine"])+0.45*ce(o["lm"],t["edit"])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x,t=batch(val,device); o=m(x)
        metrics={"lm":float(ce(o["lm"][:,:-1],x[:,1:])),
                 "state":float((o["state"].argmax(-1)==t["state"]).float().mean()),
                 "entity":float((o["entity"].argmax(-1)==t["entity"]).float().mean()),
                 "level":float((o["level"].argmax(-1)==t["level"]).float().mean()),
                 "delta":float((o["delta"].argmax(-1)==t["delta"]).float().mean()),
                 "refine":float((o["lm"].argmax(-1)==t["refine"]).float().mean()),
                 "edit":float((o["lm"].argmax(-1)==t["edit"]).float().mean())}
    return metrics


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=250); ap.add_argument("--out",default="research_results.json"); args=ap.parse_args()
    rng=random.Random(SEED)
    all_ex=[make_program(rng) for _ in range(320)]
    train=all_ex[:240]; val=all_ex[240:]
    device="cuda" if torch.cuda.is_available() else "cpu"
    variants=["baseline","dynamics","entity","hierarchy","refinement","minimal_edit","combined"]
    results={"device":device,"steps":args.steps,"variants":{}}
    for v in variants:
        print("testing",v)
        results["variants"][v]=train_variant(v,train,val,args.steps,device)
        print(results["variants"][v])
    base=results["variants"]["baseline"]
    # Promotion rule: the technique must improve its targeted held-out metric by
    # at least 3 percentage points over baseline, and combined must not regress
    # general LM loss by >10%.
    promote=[]
    for v in variants[1:-1]:
        metric=TECHS[v] if v not in {"refinement","minimal_edit"} else ("refine" if v=="refinement" else "edit")
        gain=results["variants"][v][metric]-base[metric]
        lm_reg=results["variants"][v]["lm"]/base["lm"]-1
        if gain>=0.03 and lm_reg<=0.10: promote.append(v)
    combined=results["variants"]["combined"]
    results["promotion"]={"promoted":promote,"combined_lm_regression":(combined["lm"]/base["lm"]-1),"rule":"target metric >= baseline + 3 percentage points AND individual LM loss regression <= 10%; combined LM loss regression <= 10%"}
    Path(args.out).write_text(json.dumps(results,indent=2))
    print("PROMOTED",promote)

if __name__=="__main__": main()
