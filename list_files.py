import json, sys

d = json.load(sys.stdin)
for f in d["Data"]["Files"]:
    print(f["Path"], round(f.get("Size", 0) / 1e6, 1), "MB")

