import json, os, sys, threading, time, zipfile
import urllib.parse
import requests

BASE = os.path.expanduser("~/aedes-sdm/data")
os.makedirs(BASE + "/gbif", exist_ok=True)
os.makedirs(BASE + "/env", exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1 (scientific SDM experiment)"


def parallel_download(url, dest, n_threads=16, max_retries=40):
    if os.path.exists(dest):
        try:
            with zipfile.ZipFile(dest) as z:
                if z.testzip() is None:
                    print(dest, "exists and OK, skip", flush=True)
                    return
        except Exception:
            pass
        print(dest, "corrupt, redownload", flush=True)
        os.remove(dest)
    r = S.get(url, headers={"Range": "bytes=0-0"}, timeout=(15, 60))
    cr = r.headers.get("Content-Range", "")
    r.close()
    total = int(cr.split("/")[-1]) if cr else int(S.head(url, timeout=(15, 60)).headers.get("Content-Length", 0))
    print("total bytes:", total, flush=True)
    chunk = (total + n_threads - 1) // n_threads
    errors = []
    stop = threading.Event()

    def worker(i):
        start = i * chunk
        end = min(start + chunk, total) - 1
        if start >= total:
            return
        part = dest + ".part%d" % i
        a = 0
        while a < max_retries and not stop.is_set():
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have >= end - start + 1:
                return
            try:
                with S.get(url, headers={"Range": "bytes=%d-%d" % (start + have, end)},
                           timeout=(15, 120), stream=True) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError("status %d" % resp.status_code)
                    with open(part, "ab") as f:
                        for block in resp.iter_content(1 << 20):
                            f.write(block)
                return
            except Exception as e:
                print("worker", i, "attempt", a, repr(e)[:100], flush=True)
                a += 1
                time.sleep(5 * min(a, 6))
        errors.append(i)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        done = sum(os.path.getsize(dest + ".part%d" % i) for i in range(n_threads)
                   if os.path.exists(dest + ".part%d" % i))
        sys.stdout.write("\r%d/%d MB" % (done >> 20, total >> 20))
        sys.stdout.flush()
        time.sleep(2)
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("failed parts: %s" % errors)
    with open(dest, "wb") as out:
        for i in range(n_threads):
            p = dest + ".part%d" % i
            with open(p, "rb") as f:
                out.write(f.read())
            os.remove(p)
    print("\nassembled", dest, flush=True)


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


def get_zip(url, fname, n_threads=16):
    dest = BASE + "/env/" + fname
    parallel_download(url, dest, n_threads=n_threads)
    print("extracting", fname, flush=True)
    with zipfile.ZipFile(dest) as z:
        z.extractall(BASE + "/env")
    print(fname, "done", flush=True)


# --- 1) WorldClim 5 arc-min ---
get_zip("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_bio.zip",
        "wc2.1_5m_bio.zip", n_threads=16)
get_zip("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_elev.zip",
        "wc2.1_5m_elev.zip", n_threads=4)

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

print("DATA6 DONE", flush=True)

