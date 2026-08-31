import os
import json
in_path="/home/yuzh952h/workspaces/horse/yuzh952h-cb/data/openalex/T10411_works.json"
file=open(in_path, "r", encoding="utf-8")
works=json.load(file)
print(json.dumps(works[1], indent=4, ensure_ascii=False))
