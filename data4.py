import json, os, sys, time, zipfile
import urllib.parse
import requests

BASE = os.path.expanduser("~/aedes-sdm/data")
os.makedirs(BASE + "/gbif", exist_ok=True)
os.makedirs(BASE + "/env", exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1 (scientific SDM experiment)"


def get_json(url, timeout=(10, 90)):
    last = None
    for attempt in range(12):
        try:
            r = S.get(url, timeout=timeout)
            if r.status_code == 429:
                print("429 rate-limited, sleep 60s ...", flush=True)
                time.sleep(60)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            print("attempt", attempt, "failed:", repr(e)[:130], flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("giving up: %s (%r)" % (url, last))


def download_file(url, dest, attempts=6):
    if os.path.exists(dest):
        try:
            with zipfile.ZipFile(dest) as z:
                if z.testzip() is None:
                    print(dest, "exists and OK, skip", flush=True)
                    return True
        except Exception:
            pass
        print(dest, "corrupt/incomplete, redownload", flush=True)
        os.remove(dest)
    for a in range(attempts):
        print("downloading %s (attempt %d)" % (url, a + 1), flush=True)
        try:
            with S.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            sys.stdout.write("\r  %d/%d MB" % (done >> 20, total >> 20))
                            sys.stdout.flush()
            print()
            with zipfile.ZipFile(dest) as z:
                if z.testzip() is not None:
                    raise RuntimeError("zip corrupt")
            return True
        except Exception as e:
            print("attempt", a, "failed:", repr(e)[:130], flush=True)
            try:
                os.remove(dest)
            except OSError:
                pass
            time.sleep(10 * (a + 1))
    raise RuntimeError("cannot download " + url)


# --- 1) WorldClim ---
env_files = [
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip", "wc2.1_2.5m_bio.zip"),
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip", "wc2.1_2.5m_elev.zip"),
]
for url, fname in env_files:
    dest = BASE + "/env/" + fname
    download_file(url, dest)
    print("extracting", fname, flush=True)
    with zipfile.ZipFile(dest) as z:
        z.extractall(BASE + "/env")
    print(fname, "done", flush=True)

# --- 2) GBIF with resume ---
GBIF = "https://api.gbif.org/v1"
FIELDS = ("key,decimalLatitude,decimalLongitude,year,basisOfRecord,countryCode,"
          "coordinateUncertaintyInMeters,speciesKey,species,datasetKey,occurrenceStatus")

for name, short in [("Aedes albopictus", "albopictus"), ("Aedes aegypti", "aegypti")]:
    out = BASE + "/gbif/" + short + ".jsonl"
    have = 0
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            have = sum(1 for _ in f)
    m = get_json(GBIF + "/species/match?name=" + urllib.parse.quote(name))
    key = m["usageKey"]
    print(short, "usageKey:", key, "| existing lines:", have, flush=True)
    base = {"taxonKey": key, "hasCoordinate": "true", "hasGeospatialIssue": "false",
            "year": "1970,2026", "fields": FIELDS}
    info = get_json(GBIF + "/occurrence/search?" + urllib.parse.urlencode(dict(base, limit="0")))
    total = info.get("count", 0)
    cap = min(total, 99999)
    print(short, "total:", total, "-> cap", cap, flush=True)
    offset = (have // 300) * 300
    n = have
    with open(out, "a", encoding="utf-8") as f:
        while offset < cap:
            params = dict(base, limit="300", offset=str(offset))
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
            if (offset // 300) % 20 == 0:
                print(short, "downloaded", n, "of", cap, flush=True)
            time.sleep(0.25)
    print(short, "DONE, total lines:", n, flush=True)

print("DATA4 DONE", flush=True)

