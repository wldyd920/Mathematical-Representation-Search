"""Sensitivity to stricter metadata requirements and specific changes of context."""
from collections import defaultdict
from itertools import combinations
from decimal import Decimal
from papers import read,save


def sign(row):
    return int(Decimal(row["benefit"]).compare(Decimal(0)))


def summarize(tag,data):
    labels = [sign(r) for r in data]
    return dict(rule=tag,pairs=len(data),lineages=len({r["paper"] for r in data}),
                sources=len({r["dataset"] for r in data}),up=labels.count(1),
                tie=labels.count(0),down=labels.count(-1))


def run():
    d = [r for r in read("pairs") if r["grade"]=="direct"]
    quantified = [r for r in d if r["budget"].split()[-1] in ("epochs","steps")]
    repeated = [r for r in quantified if int(r["repeats"] or 0)>=2]
    save("quality",[summarize("direct",d),summarize("explicit_steps_or_epochs",quantified),
         summarize("explicit_budget_and_repeated",repeated),
         summarize("reported_paired_training_seconds",[r for r in d if r["training_seconds"]])])
    # Match reported effects within a paper, changing one named setting.
    # Do not infer causality. Repetition counts can change with the budget.
    matches = []
    keys = ["paper","dataset","split","model","lookback","horizon","budget","batch",
            "recipe","metric","direction","before","after","hardware","site"]
    for field in ("budget","model","split"):
        by = defaultdict(list)
        for r in d:
            by[tuple(r[k] for k in keys if k!=field)].append(r)
        for group in by.values():
            for a,b in combinations(group,2):
                assert a[field]!=b[field]
                s,t = sign(a),sign(b)
                matches.append(dict(field=field,paper=a["paper"],first=a["id"],second=b["id"],
                             setting1=a[field],setting2=b[field],first_benefit=a["benefit"],
                             second_benefit=b["benefit"],repeats1=a["repeats"],repeats2=b["repeats"],
                             result="reported_tie" if s*t==0 else "flip" if s*t<0 else "same"))
    save("context_changes",matches)
    support = []
    for source in sorted({r["dataset"] for r in d}):
        group = [r for r in d if r["dataset"]==source]
        support.append(dict(dataset=source,**summarize("by_dataset",group),
                            distinct_transforms=len({(r["before"],r["after"]) for r in group}),
                            models=len({r["model"] for r in group})))
    save("support",support)


if __name__=="__main__":
    run()
