"""Eight frozen follow-up datasets, separate manifest and original splits."""
from sources import prepare

EXTRA = dict(ArrowHead=11185163, CBF=11186181, Fish=11191141, Meat=11197742,
             OSULeaf=11197848, Plane=11197940, Symbols=11198322, SyntheticControl=11198330)


def files():
    for name, rid in EXTRA.items():
        for split in ("TRAIN", "TEST"):
            fn = f"{name}_{split}.ts"
            yield fn, f"https://zenodo.org/records/{rid}/files/{fn}"


if __name__ == "__main__":
    prepare(files, "extra_sources.csv")
