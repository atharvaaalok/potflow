"""Downloads NASA's Common Research Model (wing-body-nacelle-pylon-tail, tail at 0 degrees) as STEP.

    python fetch.py        # output/cad/crm.stp, with its SHA-256 in output/cad/crm.json

The geometry is NASA's, from the CRM's site (commonresearchmodel.larc.nasa.gov, AIAA Drag
Prediction Workshop 4). It is downloaded, not kept in this repository.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile

from cases import HERE

URLS = [
    "https://commonresearchmodel.larc.nasa.gov/wp-content/uploads/sites/7/2013/05/"
    "DPW4_wbt_ih-0_n-p_v04.stp_.zip",
    "https://www.nasa.gov/wp-content/uploads/2013/05/DPW4_wbt_ih-0_n-p_v04.stp_1.zip",
]
DST = HERE / "output" / "cad" / "crm.stp"


def fetch() -> None:
    if DST.exists():
        return
    DST.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "potflow-examples"})
            data = urllib.request.urlopen(req, timeout=120).read()
            break
        except OSError as e:
            errors.append(f"{url}: {e}")
    else:
        raise SystemExit("could not download the CRM:\n" + "\n".join(errors))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".stp", ".step")))
        DST.write_bytes(z.read(name))
    digest = hashlib.sha256(DST.read_bytes()).hexdigest()
    DST.with_suffix(".json").write_text(json.dumps(dict(url=url, member=name, sha256=digest)))
    print(f"{DST} ({DST.stat().st_size / 1e6:.1f} MB) sha256 {digest}")


if __name__ == "__main__":
    fetch()
