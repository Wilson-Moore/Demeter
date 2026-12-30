import random,shutil,sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from PIL import Image

CLASSES={"101": 0,"18": 1,"38": 2,"14": 3,"87": 4,"76": 5}
SEED,VAL=42,0.15
src,out=Path(sys.argv[1]),Path("dataset")
if out.exists():
    raise SystemExit("'dataset' already exists: rename or delete it first")

def read_ids(name):
    lines=(src/"ImageSets/Main"/name).read_text().splitlines()
    return [l.split()[0] for l in lines if l.strip()]

def read_boxes(i):
    root=ET.parse(src/"Annotations"/f"{i}.xml").getroot()
    W,H=(float(root.findtext(f"size/{k}")) for k in ("width","height"))
    if W<=0 or H<=0:
        W,H=Image.open(src/"JPEGImages"/f"{i}.jpg").size
    boxes=[]
    for o in root.findall("object"):
        c=o.findtext("name").strip()
        if c not in CLASSES: continue
        x1,y1,x2,y2=(float(o.findtext(f"bndbox/{k}")) for k in ("xmin","ymin","xmax","ymax"))
        x1,x2=max(0,x1),min(W,x2)
        y1,y2=max(0,y1),min(H,y2)
        if x2<=x1 or y2<=y1:
            print("invalid box skipped:",i); continue
        boxes.append((CLASSES[c],(x1+x2)/2/W,(y1+y2)/2/H,(x2-x1)/W,(y2-y1)/H))
    return boxes

test={i: b for i in read_ids("test.txt") if (b:=read_boxes(i))}
pool={i: b for i in read_ids("trainval.txt") if i not in test and (b:=read_boxes(i))}

count=lambda ids: Counter(box[0] for i in ids for box in pool[i])
total,got,val=count(pool),Counter(),set()
order=sorted(pool)
random.Random(SEED).shuffle(order)
for c in sorted(total,key=total.get):
    for i in order:
        k=sum(b[0] == c for b in pool[i])
        if i not in val and k and got[c]+k<=round(VAL*total[c]):
            val.add(i)
            got+=count([i])

splits={"train": {i: b for i,b in pool.items() if i not in val},"val": {i: pool[i] for i in val},"test": test}
for part,data in splits.items():
    for sub in ("images","labels"):
        (out/sub/part).mkdir(parents=True)
    for i,boxes in data.items():
        shutil.copy(src/"JPEGImages"/f"{i}.jpg",out/"images"/part)
        (out/"labels"/part/f"{i}.txt").write_text("".join("%d %.6f %.6f %.6f %.6f\n" % b for b in boxes))
    (out/f"{part}.txt").write_text("".join(f"./images/{part}/{i}.jpg\n" for i in sorted(data)))
    n=Counter(b[0] for bs in data.values() for b in bs)
    print(part,len(data),"images,boxes per class:",dict(sorted(n.items())))
