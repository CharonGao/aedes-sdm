import json, os, time
import requests

BASE = os.path.expanduser("~/aedes-sdm/data")
OUT = BASE + "/gbif"
S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1 (scientific SDM experiment)"


def resolve_taxon(name):
    r = S.get("https://api.inaturalist.org/v1/taxa",
              params={"q": name, "rank": "species", "per_page": 5}, timeout=(15, 60))
    r.raise_for_status()
    for t in r.json()["results"]:
        if t.get("name", "").lower() == name.lower() and t.get("rank") == "species":
            return t["id"], t["name"]
    raise RuntimeError("taxon not found: " + name)


def download(name, short):
    tid, tname = resolve_taxon(name)
    print(short, "taxon_id:", tid, "name:", tname, flush=True)
    out = os.path.join(OUT, short + "_inat.jsonl")
    page = 1
    n = 0
    total = None
    params = {"taxon_id": tid, "quality_grade": "research", "geo": "true",
              "acc_below": 10000, "order": "desc", "order_by": "observed_on",
              "per_page": 200}
    with open(out, "w", encoding="utf-8") as f:
        while True:
            params["page"] = page
            for attempt in range(12):
                try:
                    r = S.get("https://api.inaturalist.org/v1/observations",
                              params=params, timeout=(15, 90))
                    if r.status_code in (429, 403):
                        print(r.status_code, "rate-limited, sleep 90s ...", flush=True)
                        time.sleep(90)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception as e:
                    print("attempt", attempt, repr(e)[:100], flush=True)
                    time.sleep([5, 10, 20, 30, 45, 60, 75, 90, 110, 130, 150, 170][attempt])
            else:
                raise RuntimeError("giving up page %d" % page)
            if total is None:
                total = data.get("total_results", 0)
                print(short, "total_results:", total, flush=True)
            results = data.get("results", [])
            if not results:
                break
            for o in results:
                loc = o.get("location")
                lat = lon = None
                if loc and isinstance(loc, str) and "," in loc:
                    try:
                        lat, lon = [float(x) for x in loc.split(",")]
                    except Exception:
                        lat = lon = None
                if lat is None:
                    lat = o.get("latitude")
                    lon = o.get("longitude")
                if lat is None or lon is None:
                    continue
                rec = {"key": "inat-%d" % o["id"],
                       "decimalLatitude": float(lat),
                       "decimalLongitude": float(lon),
                       "year": int((o.get("observed_on") or "2000-01-01")[:4]),
                       "basisOfRecord": "HUMAN_OBSERVATION",
                       "coordinateUncertaintyInMeters": o.get("positional_accuracy"),
                       "countryCode": None,
                       "speciesKey": tid, "species": tname,
                       "datasetKey": "iNaturalist",
                       "occurrenceStatus": "PRESENT"}
                f.write(json.dumps(rec) + "\n")
                n += 1
            if page % 10 == 0:
                print(short, "page", page, "records", n, flush=True)
            f.flush()
            page += 1
            time.sleep(3.0)
    print(short, "DONE", n, flush=True)


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "albopictus"):
        download("Aedes albopictus", "albopictus")
    if which in ("all", "aegypti"):
        download("Aedes aegypti", "aegypti")
    print("INAT DONE", flush=True)

