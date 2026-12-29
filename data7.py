import json, os, time
import urllib.parse
import requests

BASE = os.path.expanduser("~/aedes-sdm/data")
GBIF = "https://api.gbif.org/v1"
FIELDS = ("key,decimalLatitude,decimalLongitude,year,basisOfRecord,countryCode,"
          "coordinateUncertaintyInMeters,speciesKey,species,datasetKey,occurrenceStatus")


def get_json(url, timeout=(15, 60)):
    last = None
    for attempt in range(8):
        try:
            r = requests.get(url, timeout=timeout,
                             headers={"User-Agent": "aedes-sdm/0.1"})
            if r.status_code == 429:
                print("429 rate-limited, sleep 90s ...", flush=True)
                time.sleep(90)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            print("attempt", attempt, "failed:", repr(e)[:110], flush=True)
            time.sleep([3, 6, 10, 15, 20, 25, 30][min(attempt, 6)])
    raise RuntimeError("giving up: %s (%r)" % (url, last))


def run_species(name, short, cap=40000):
    out = BASE + "/gbif/" + short + ".jsonl"
    m = get_json(GBIF + "/species/match?name=" + urllib.parse.quote(name))
    key = m["usageKey"]
    print(short, "usageKey:", key, flush=True)
    base = {"taxonKey": key, "hasCoordinate": "true", "hasGeospatialIssue": "false",
            "year": "1970,2026", "fields": FIELDS, "limit": "300"}
    try:
        info = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(dict(base, limit="0")))
    except Exception:
        info = {}
    total = info.get("count", 0)
    n_cap = min(total, cap)
    print(short, "total:", total, "-> cap", n_cap, flush=True)

    # try recent-first ordering; fall back to default order
    order_kwargs = [{"orderBy": "year", "order": "desc"}, {}]
    ok_order = None
    for kw in order_kwargs:
        try:
            t = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(dict(base, offset="0", **kw)))
            if t.get("results"):
                ok_order = kw
                print(short, "using order:", kw or "default", flush=True)
                break
        except Exception as e:
            print("order", kw, "failed:", repr(e)[:100], flush=True)
    if ok_order is None:
        raise RuntimeError("no working order for " + short)

    n = 0
    offset = 0
    with open(out, "w", encoding="utf-8") as f:  # truncate, fresh ordering
        while offset < n_cap:
            params = dict(base, offset=str(offset), **ok_order)
            data = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(params))
            results = data.get("results", [])
            if not results:
                print(short, "no more results at offset", offset, flush=True)
                break
            for r in results:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(results)
            offset += 300
            if (offset // 300) % 10 == 0:
                print(short, "downloaded", n, "of", n_cap, flush=True)
            time.sleep(2.5)  # gentle pacing to avoid rate limits
    print(short, "DONE, total lines:", n, flush=True)


if __name__ == "__main__":
    run_species("Aedes albopictus", "albopictus", cap=40000)
    run_species("Aedes aegypti", "aegypti", cap=40000)
    print("DATA7 DONE", flush=True)

