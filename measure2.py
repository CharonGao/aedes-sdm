import threading, time, urllib.parse
import requests

GBIF = "https://api.gbif.org/v1"
base = {"taxonKey": "1651430", "hasCoordinate": "true", "hasGeospatialIssue": "false",
        "year": "1970,2026", "limit": "300"}


def page(offset, res):
    t0 = time.time()
    try:
        r = requests.get(GBIF + "/occurrence/search?" +
                         urllib.parse.urlencode(dict(base, offset=str(offset))),
                         timeout=(15, 120), headers={"User-Agent": "aedes-sdm/0.1"})
        res[offset] = (r.status_code, time.time() - t0)
    except Exception as e:
        res[offset] = ("ERR " + repr(e)[:60], time.time() - t0)


print("== GBIF 4-way parallel ==", flush=True)
res = {}
t0 = time.time()
ts = [threading.Thread(target=page, args=(o, res)) for o in (0, 300, 600, 900)]
for t in ts:
    t.start()
for t in ts:
    t.join()
print("wall seconds:", round(time.time() - t0, 2), res, flush=True)

print("== iNat reachability ==", flush=True)
try:
    r = requests.get("https://api.inaturalist.org/v1/observations",
                     params={"taxon_id": 62984, "per_page": 1, "order": "desc", "order_by": "observed_on"},
                     timeout=(15, 60), headers={"User-Agent": "aedes-sdm/0.1"})
    print("inat status", r.status_code, "total_results", r.json().get("total_results"), flush=True)
except Exception as e:
    print("inat FAILED", repr(e)[:120], flush=True)

print("MEASURE2 DONE")

