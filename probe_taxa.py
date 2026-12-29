import requests, time

S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1"

CANDIDATES = [
    "Culex pipiens", "Culex quinquefasciatus", "Culex restuans",
    "Aedes japonicus", "Aedes vexans", "Aedes triseriatus", "Aedes koreicus",
    "Aedes cinereus", "Aedes canadensis", "Aedes sticticus",
    "Culiseta longiareolata", "Culiseta annulata",
    "Anopheles maculipennis", "Anopheles stephensi", "Anopheles quadrimaculatus",
    "Psorophora ferox", "Coquillettidia perturbans",
]


def best_match(name):
    r = S.get("https://api.inaturalist.org/v1/taxa",
              params={"q": name, "per_page": 10}, timeout=(15, 60))
    r.raise_for_status()
    for t in r.json()["results"]:
        n = (t.get("name") or "").lower()
        if n == name.lower() and t.get("rank") in ("species", "complex", "hybrid", "subspecies"):
            return t
    return None


for name in CANDIDATES:
    try:
        t = best_match(name)
        if t is None:
            print("%-30s NO-MATCH" % name)
            continue
        counts = {}
        for grade in ("research", None):
            params = {"taxon_id": t["id"], "geo": "true", "per_page": 1}
            if grade:
                params["quality_grade"] = grade
            r = S.get("https://api.inaturalist.org/v1/observations", params=params,
                      timeout=(15, 60))
            r.raise_for_status()
            counts["research" if grade else "all"] = r.json().get("total_results", 0)
        print("%-30s id=%-7s rank=%-10s research=%d all=%d" % (
            name, t["id"], t["rank"], counts["research"], counts["all"]))
    except Exception as e:
        print("%-30s ERR %r" % (name, e))
    time.sleep(1.2)
print("PROBE DONE")

