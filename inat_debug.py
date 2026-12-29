import json, requests

S = requests.Session()
S.headers["User-Agent"] = "aedes-sdm/0.1"
params = {"taxon_id": 62984, "quality_grade": "research", "geo": "true",
          "acc_below": 10000, "order": "desc", "order_by": "observed_on",
          "per_page": 5, "page": 1}
r = S.get("https://api.inaturalist.org/v1/observations", params=params, timeout=(15, 60))
print("status", r.status_code, "total", r.json().get("total_results"))
results = r.json().get("results", [])
print("n results:", len(results))
if results:
    o = results[0]
    print("keys sample:", sorted(o.keys())[:30])
    print("latitude:", repr(o.get("latitude")), "longitude:", repr(o.get("longitude")))
    print("observed_on:", repr(o.get("observed_on")))
    loc = o.get("location")
    print("location:", loc)
    print("json dump first 600 chars:", json.dumps(o)[:600])

