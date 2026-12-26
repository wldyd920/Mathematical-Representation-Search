"""Build contrast records after PDF verification. No model fitting."""
from collections import Counter
from decimal import Decimal
import hashlib
from papers import read,save
from annotations import ACON,MISH,SAT_MODELS
from formulas import EXPRESSIONS,export

# Task, metric, score direction, change location, formula and conditions locators.
DESIGN = {
 "swish":("image","accuracy_pct","up","activation","pp.6-7 §5.1","pp.4,7 §5.2"),
 "mish":("image","accuracy_pct","up","activation","p.4 Eq.3","p.7 §4.2"),
 "glu":("denoising","log_perplexity","down","ffn","pp.1-2 Eq.2,3,6","pp.2-3 §3.1-3.2"),
 "acon":("image","top1_error_pct","down","activation+channel_gate","pp.4-5 §3.1","pp.5-6 §4.1"),
 "sat":("image","top1_accuracy_pct","up","activation","pp.2-3 Eq.2,4","p.5 Table 1 and note 1"),
 "gate":("language","perplexity","down","mlp","pp.4-5 Eq.6 extension","pp.5-6,10 §4.1 A.1.2"),
 "linear":("forecast","MSE","down","extractor","pp.5,17 Table 1 and Alg.1","pp.4-5,17"),
 "norm":("forecast","MSE","down","training_loss","pp.4,11 §4.1 App.C","pp.4,11,16-17 App.C,G")
}
COLUMNS = ["task","metric","direction","site","dataset","split","model","budget",
           "lookback","horizon","batch","repeats","recipe","hardware","summary","uncertainty_type"]
USE = {"direct":"paired_candidate","bundle":"joint_change_only","background":"retrieval_only",
       "hold":"excluded"}
def benefit(a,b,direction):
    if "-" in (a,b):
        return ""
    assert direction in ("up","down")
    return str((Decimal(b)-Decimal(a)) if direction=="up" else (Decimal(a)-Decimal(b)))


def build():
    cells = {(c["paper"],c["table"],c["row"],c["column"]):c for c in read("cells")}
    pairs,duplicates,inputs,targets,groups = [],[],[],[],[]
    def get(p,t,row,col):
        return cells[p,str(t),row,col]
    def compare_copy(a,b):
        same = a["reported"]==b["reported"]
        config = a["auxiliary"]==b["auxiliary"]
        duplicates.append(dict(primary=a["cell"],other=b["cell"],paper=a["paper"],
            row=a["row"],column=a["column"],same_value=int(same),same_config=int(config),
            disposition="collapse" if same and config else "quarantine_revision"))
        return same and config

    def link(a,b,old,new,dataset,split,model,budget,grade,reason,**extra):
        p,t = a["paper"],a["table"]
        assert (p,t)==(b["paper"],b["table"])
        task,metric,direction,site,formula_ref,conditions = DESIGN[p]
        fields = dict(task=task,metric=metric,direction=direction,site=site,dataset=dataset,split=split,
                      model=model,budget=budget,lookback="",horizon="",batch="",repeats="",recipe="",
                      hardware="",summary="",uncertainty_type="")
        assert set(extra)<=fields.keys()
        fields.update(extra)
        if p=="mish" and t=="1":
            conditions = "pp.6-7 §4.1"
        s = a["reported"]
        y = b["reported"]
        diff = benefit(s,y,direction)
        key = "|".join(map(str,[p,t,dataset,split,model,fields["lookback"],fields["horizon"],budget,old,new]))
        rid = hashlib.sha256(key.encode()).hexdigest()[:12]
        family = ("loss_space" if p=="norm" else
                  "activation" if p in ("swish","mish","sat","gate","acon","glu") else "architecture")
        pair = dict(id=rid,paper=p,table=t,baseline_cell=a["cell"],changed_cell=b["cell"],
                    before=old,after=new,**fields,baseline=s,changed=y,benefit=diff,grade=grade,
                    allowed=USE[grade],reason=reason,formula_ref=formula_ref,context_ref=conditions,
                    training_seconds="",seed_ids="",pretraining="span fill" if p=="glu" else "",search_budget="")
        assert old in EXPRESSIONS and new in EXPRESSIONS
        if grade=="direct":
            assert diff!="" and reason in ("unchanged_training","matched_ffn","matched_gate",
                                          "shared_schedule","matched_loss")
            assert a["row"]==b["row"] or a["column"]==b["column"]
            assert (a["row"]==b["row"])==(p=="norm" or (p=="mish" and t=="2"))
            assert a["auxiliary"]==b["auxiliary"]
            assert all(fields[k] for k in ("split","model","budget"))
            inputs.append(dict(id=rid,**{k:fields[k] for k in COLUMNS if k not in
                              ("summary","uncertainty_type","repeats")},before=old,after=new))
            targets.append(dict(id=rid,baseline=s,changed=y,benefit=diff,
                                sign=(Decimal(diff)>0)-(Decimal(diff)<0)))
            groups.append(dict(id=rid,lineage=p,source=dataset,family=family,
                               base_family=EXPRESSIONS[old][0],changed_family=EXPRESSIONS[new][0]))
        pairs.append(pair)

    for t,ds in [(4,"CIFAR10"),(5,"CIFAR100")]:
        for label,model in [("ResNet","preact-ResNet164"),("WRN","WRN28-10"),("DenseNet","DenseNet100-12")]:
            for method,fn in [("Softplus","softplus"),("GELU","gelu"),("Swish-1","silu")]:
                link(get("swish",t,"ReLU",label),get("swish",t,method,label),"relu",fn,ds,"",model,
                     "original recipes","background","split_unclear",repeats=5,summary="median",
                     recipe="SGD momentum")
    for name,fn in [("Mish","mish"),("GELU","gelu"),("SoftPlus","softplus"),("TanH","tanh")]:
        link(get("mish",1,"ReLU","mean accuracy"),get("mish",1,name,"mean accuracy"),
             "relu",fn,"CIFAR10","test","SqueezeNet","50 epochs","direct","unchanged_training",
             repeats=23,recipe="Adam",summary="mean",uncertainty_type="SD test accuracy")
    for model,_ in MISH:
        link(get("mish",2,model,"ReLU"),get("mish",2,model,"Mish"),"relu","mish",
             "CIFAR10","test",model,"held fixed by authors","direct","unchanged_training")
    for steps in ("65536","524288"):
        for base,change,old,new,kind,grade,reason in [
          ("ReLU","GELU","ff_relu","ff_gelu","3072","direct","matched_ffn"),
          ("ReLU","Swish","ff_relu","ff_silu","3072","direct","matched_ffn"),
          ("ReGLU","GEGLU","gl_relu","gl_gelu","2048","direct","matched_gate"),
          ("ReGLU","SwiGLU","gl_relu","gl_silu","2048","direct","matched_gate"),
          ("ReLU","GEGLU","ff_relu","gl_gelu","3072 to 2048","bundle","width_and_gate"),
          ("ReLU","SwiGLU","ff_relu","gl_silu","3072 to 2048","bundle","width_and_gate")]:
            link(get("glu",1,base,steps),get("glu",1,change,steps),old,new,"C4","heldout",
                 "T5-like d_ff="+kind,steps+" steps",grade,reason,repeats=4 if steps=="65536" else "",
                 batch=128,recipe="Adafactor; span fill; no dropout",hardware="TPUv2 32 cores",
                 uncertainty_type="parentheses; inter-run variability" if steps=="65536" else "")
    for model,_ in ACON:
        a,b = [get("acon",2,model,m) for m in ("ReLU","meta-ACON")]
        matches = [compare_copy(c,get("acon_old",3,model,c["column"])) for c in (a,b)]
        conflict = not all(matches)
        link(a,b,"relu","meta_acon","ImageNet2012","",model,
             "600k iterations" if model.startswith("ResNet") else "referenced recipe",
             "hold" if conflict else "bundle","revision_conflict" if conflict else "gate_and_parameters",
             batch=256 if model.startswith("ResNet") else "",recipe="224x224")
    for model in SAT_MODELS:
        for src,dst,x,y in [("GELU","SGELU","gelu","sgelu"),("SiLU","SSiLU","silu","ssilu"),
                            ("Mish","SMish","mish","smish"),("ReLU","Swish","relu","swish_beta")]:
            other = get("sat",1,dst,model)
            if other["reported"]=="-":
                grade,reason = "hold","nonconvergence"
            elif model in ("ShuffleNet V2","SqueezeNet"):
                grade,reason = "background","model_not_in_setup_list"
            elif dst=="Swish":
                grade,reason = "background","beta_setting_unclear"
            else:
                grade,reason = "direct","shared_schedule"
            link(get("sat",1,src,model),other,x,y,"CIFAR100","test",model,"shared schedule; end unspecified",
                 grade,reason,recipe="SGD lr .1 /5 at epochs 50,120,160",uncertainty_type="unspecified +/-")
    for d in (12,24,48):
        a,b = [get("gate",2,m+" "+str(d),"perplexity") for m in ("GELU","xGELU")]
        link(a,b,"gelu","xgelu","OpenWebText2","","GPT depth "+str(d),"40000 steps",
             "background","split_unclear",hardware="A100",repeats=3,summary="mean of last five readings",
             recipe="AdamW cosine",uncertainty_type="SE over 3 seeds")
    for ds in ("ETTh1","ETTm1","ETTh2","ETTm2"):
        for name,fn,reason in [("RLinear","rlinear","backbone_and_pipeline"),
                               ("†PatchTST","patch_frozen","frozen_random_extractor")]:
            link(get("linear",1,"PatchTST",ds+" MSE"),get("linear",1,name,ds+" MSE"),"patch",fn,
                 ds,"test","PatchTST to "+name,"","bundle",reason,lookback=336,horizon=336,
                 hardware="V100 32GB",repeats=3)
    for t in (5,6,9,10):
        for ds in ("Electricity","Solar","Traffic"):
            for l,h in [(168,24),(504,24),(504,168),(504,504)]:
                row = f"{ds} {l}-{h}"
                a,b = [get("norm",t,row,"w/o affine "+m+" BP") for m in ("Standard","Normalized")]
                if t==6:
                    for c in (a,b):
                        assert compare_copy(c,get("norm",1,row,c["column"]))
                link(a,b,"mse","window_mse",ds,"test1" if t in (5,9) else "test2",
                     "PatchTST" if t<9 else "DLinear","1200 epochs","direct","matched_loss",
                     recipe="RevIN no affine; Adam lr 1e-5",summary="mean",
                     batch=64 if h>=168 else 256,repeats=1 if ds=="Traffic" and h>=168 else 5,
                     lookback=l,horizon=h)
    assert len({p["id"] for p in pairs})==len(pairs)
    used = {p[k] for p in pairs for k in ("baseline_cell","changed_cell")}
    assert used | {d["other"] for d in duplicates}=={c["cell"] for c in cells.values()}
    save("pairs",pairs)
    save("duplicates",duplicates)
    save("inputs",sorted(inputs,key=lambda r:r["id"]))
    save("targets",sorted(targets,key=lambda r:r["id"]))
    save("groups",groups)
    export()
    print(len(pairs),Counter(p["grade"] for p in pairs))
    print(Counter(p["paper"] for p in pairs if p["grade"]=="direct"))


if __name__=="__main__":
    build()
