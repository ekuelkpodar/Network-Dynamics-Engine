"""Ask OpenAlex whether an open copy of each registry source is listed.

Usage: uv run python scripts/source_access.py OUT.json
The result is copied into src/unde/registry/data/source_access.json (with the
retrieval date) and used by `unde status` to say why a model is not started.
Sends only the DOIs of the registry's sources.
"""
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request

import unde

reg = unde.load_registry()
dois = {}
for m in reg.models:
    s = (m.source or "").strip()
    if "doi.org/" in s:
        dois.setdefault(s.split("doi.org/", 1)[1].lower(), []).append(m.id)
print(len(reg.models), "rows,", len(dois), "distinct DOIs,", sum(1 for m in reg.models if "doi.org/" not in (m.source or "")), "rows without DOI", file=sys.stderr)
ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or "/root/.ccr/ca-bundle.crt")
out = {}
keys = sorted(dois)
for i in range(0, len(keys), 40):
    chunk = keys[i:i+40]
    url = "https://api.openalex.org/works?per-page=100&select=doi,open_access,best_oa_location,publication_year&filter=doi:" + urllib.parse.quote("|".join(chunk), safe="|:/")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "registry-source-check/1.0"}), context=ctx, timeout=60) as r:
                data = json.load(r)
            break
        except Exception as e:
            print("retry", e, file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    else:
        raise SystemExit("failed")
    for w in data["results"]:
        d = w["doi"].split("doi.org/", 1)[1].lower()
        loc = w.get("best_oa_location") or {}
        out[d] = {"oa_status": w["open_access"]["oa_status"], "is_oa": w["open_access"]["is_oa"],
                  "oa_url": w["open_access"].get("oa_url"), "version": loc.get("version"), "year": w.get("publication_year")}
    time.sleep(0.5)
missing = [k for k in keys if k not in out]
print("found", len(out), "missing", len(missing), missing[:10], file=sys.stderr)
json.dump({"dois": out, "missing": missing}, open(sys.argv[1], "w"), indent=1, sort_keys=True)
