import json, os, sys, time, zipfile
import urllib.parse
import requests

BASE = os.path.expanduser("~/aedes-sdm/data")
os.makedirs(BASE + "/gbif", exist_ok=True)
os.makedirs(BASE + "/env", exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1 (scientific SDM experiment)"


def get_json(url, timeout=120):
    last = None
    for attempt in range(10):
        try:
            r = S.get(url, timeout=timeout)
            if r.status_code == 429:
                print("429 rate-limited, sleep 45s ...", flush=True)
                time.sleep(45)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            print("attempt", attempt, "failed:", repr(e)[:130], flush=True)
            time.sleep(6 * (attempt + 1))
    raise RuntimeError("giving up: %s (%r)" % (url, last))


# --- 1) WorldClim (needed for everything downstream) ---
env_files = [
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip", "wc2.1_2.5m_bio.zip"),
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip", "wc2.1_2.5m_elev.zip"),
]
for url, fname in env_files:
    dest = BASE + "/env/" + fname
    if os.path.exists(dest):
        print(fname, "exists, skip", flush=True)
        continue
    print("downloading", url, flush=True)
    with S.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    sys.stdout.write("\r%s: %d/%d MB" % (fname, done >> 20, total >> 20))
                    sys.stdout.flush()
    print("\nextracting", fname, flush=True)
    with zipfile.ZipFile(dest) as z:
        z.extractall(BASE + "/env")
    print(fname, "done", flush=True)

# --- 2) GBIF: Aedes aegypti ---
GBIF = "https://api.gbif.org/v1"
FIELDS = ("key,decimalLatitude,decimalLongitude,year,basisOfRecord,countryCode,"
          "coordinateUncertaintyInMeters,speciesKey,species,datasetKey,occurrenceStatus")

m = get_json(GBIF + "/species/match?name=Aedes%20aegypti")
key = m["usageKey"]
print("aegypti usageKey:", key, m.get("scientificName"), flush=True)

base = {"taxonKey": key, "hasCoordinate": "true", "hasGeospatialIssue": "false",
        "year": "1970,2026", "fields": FIELDS}
info = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(dict(base, limit="0")))
total = info.get("count", 0)
cap = min(total, 99999)
print("aegypti total:", total, "-> cap", cap, flush=True)

out = BASE + "/gbif/aegypti.jsonl"
n = 0
offset = 0
with open(out, "a", encoding="utf-8") as f:
    while offset < cap:
        params = dict(base, limit="300", offset=str(offset))
        data = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(params))
        results = data.get("results", [])
        if not results:
            break
        for r in results:
            f.write(json.dumps(r) + "\n")
        n += len(results)
        offset += 300
        if (offset // 300) % 20 == 0:
            print("aegypti downloaded", n, "of", cap, flush=True)
        time.sleep(0.25)
print("aegypti DONE, saved", n, flush=True)
print("DATA2 DONE", flush=True)

