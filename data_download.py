import json, os, sys, time, urllib.request, urllib.parse, zipfile

BASE = os.path.expanduser("~/aedes-sdm/data")
os.makedirs(BASE + "/gbif", exist_ok=True)
os.makedirs(BASE + "/env", exist_ok=True)

GBIF = "https://api.gbif.org/v1"
FIELDS = "key,decimalLatitude,decimalLongitude,year,basisOfRecord,countryCode,coordinateUncertaintyInMeters,speciesKey,species,datasetKey,occurrenceStatus"


def fetch(url, tries=5, timeout=60):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aedes-sdm/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            print("  retry", i, url[:120], repr(e)[:120])
            time.sleep(3 * (i + 1))
    raise RuntimeError("failed: " + url)


def match(name):
    url = GBIF + "/species/match?" + urllib.parse.urlencode({"name": name})
    data = json.loads(fetch(url).decode())
    print(name, "-> usageKey:", data.get("usageKey"), "|", data.get("scientificName"), data.get("rank"))
    return data["usageKey"]


species = [("Aedes albopictus", "albopictus"), ("Aedes aegypti", "aegypti")]

for name, short in species:
    key = match(name)
    out = "%s/gbif/%s.jsonl" % (BASE, short)
    base = {"taxonKey": key, "hasCoordinate": "true", "hasGeospatialIssue": "false",
            "year": "1970,2026", "fields": FIELDS}
    info = json.loads(fetch(GBIF + "/occurrence/search?" + urllib.parse.urlencode(dict(base, limit="0"))).decode())
    total = info.get("count", 0)
    print(short, "total records:", total)
    n, offset, page = 0, 0, 300
    f = open(out, "a", encoding="utf-8")
    while offset < min(total, 100000):
        params = dict(base, limit=str(page), offset=str(offset))
        data = json.loads(fetch(GBIF + "/occurrence/search?" + urllib.parse.urlencode(params)).decode())
        results = data.get("results", [])
        if not results:
            break
        for r in results:
            f.write(json.dumps(r) + "\n")
        n += len(results)
        offset += page
        if (offset // page) % 20 == 0:
            print(short, "downloaded", n, "of", min(total, 100000))
        time.sleep(0.25)
    f.close()
    print(short, "DONE, saved", n)

env_files = [
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_bio.zip", "wc2.1_2.5m_bio.zip"),
    ("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip", "wc2.1_2.5m_elev.zip"),
]
for url, fname in env_files:
    dest = BASE + "/env/" + fname
    if os.path.exists(dest):
        print(fname, "exists, skip")
        continue
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "aedes-sdm/0.1"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write("\r%s: %d/%d MB" % (fname, done >> 20, total >> 20))
                sys.stdout.flush()
    print()
    with zipfile.ZipFile(dest) as z:
        z.extractall(BASE + "/env")
    print(fname, "extracted")

print("DATA DOWNLOAD DONE")

