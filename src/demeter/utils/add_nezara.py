import random,shutil,sys
from pathlib import Path

src,out=Path(sys.argv[1]),Path(sys.argv[2])
COUNTS={"nymph": (30,8,12),"adult": (30,7,13)}
FOLDERS={"nymph": "Nymph","adult": "Adult"}
txt={p.stem: p for p in (src/"Annotations").rglob("*.txt")}

if any((out/"images").glob("*/NV*.jpg")):
    raise SystemExit("Nezara photos are already in the dataset")

plan,labels=[],{}
rng=random.Random(42)
for stage,counts in COUNTS.items():
    imgs=sorted(p for p in (src/"JPEGImages"/FOLDERS[stage]).glob("*") if p.suffix.lower() in (".jpg",".jpeg"))
    if len(imgs) != 50:
        raise SystemExit(f"{stage}: {len(imgs)} photos instead of 50")
    rng.shuffle(imgs)
    parts=[p for p,n in zip(("train","val","test"),counts) for _ in range(n)]
    for img,part in zip(imgs,parts):
        if img.stem not in txt:
            raise SystemExit(f"{img.stem}: no .txt label in Annotations")
        lines=[l.split() for l in txt[img.stem].read_text().splitlines() if l.strip()]
        if not lines or any(len(l)!=5 for l in lines):
            raise SystemExit(f"{img.stem}: empty or bad label")
        labels[img.stem]="".join(" ".join(["6"]+l[1:])+"\n" for l in lines)
        plan.append((img,stage,part))

for img,stage,part in plan:
    shutil.copy(img,out/"images"/part)
    (out/"labels"/part/f"{img.stem}.txt").write_text(labels[img.stem])
    with open(out/f"{part}.txt","a") as f:
        f.write(f"./images/{part}/{img.name}\n")

(out/"nezara_parts.csv").write_text("file,stage,part\n"+"".join(f"{i.stem},{s},{p}\n" for i,s,p in sorted(plan)))
print("added 100 photos: 60 train, 15 val, 25 test")