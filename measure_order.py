import time, urllib.parse
import requests

base = {"taxonKey": "1651430", "hasCoordinate": "true", "hasGeospatialIssue": "false",
        "year": "1970,2026", "limit": "300", "offset": "0"}
GBIF = "https://api.gbif.org/v1"
for label, extra in [("default", {}), ("key-desc", {"orderBy": "key", "order": "desc"}),
                     ("key-asc", {"orderBy": "key", "order": "asc"}),
                     ("year-desc", {"orderBy": "year", "order": "desc"})]:
    params = dict(base, **extra)
    t0 = time.time()
    try:
        r = requests.get(GBIF + "/occurrence/search?" + urllib.parse.urlencode(params),
                         timeout=(15, 90), headers={"User-Agent": "aedes-sdm/0.1"})
        dt = time.time() - t0
        n = len(r.json().get("results", [])) if r.status_code == 200 else -1
        print(label, "status", r.status_code, "seconds", round(dt, 2), "results", n, flush=True)
    except Exception as e:
        print(label, "FAILED", repr(e)[:100], "seconds", round(time.time() - t0, 2), flush=True)
print("MEASURE DONE")

