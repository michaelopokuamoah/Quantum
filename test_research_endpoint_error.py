import requests
import json

payload = {
    "lat": 5.25,
    "lng": -2.00,
    "name": "Tarkwa Gold Mine diagnostic",
    "radius": 0.4,
    "date_start": "2017-01-01",
    "date_end": "2018-12-31"
}

try:
    r = requests.post(
        "http://localhost:5000/research/spectral-sample",
        json=payload,
        timeout=180
    )

    print()
    print("HTTP STATUS:", r.status_code)
    print()

    try:
        print(json.dumps(r.json(), indent=2))
    except Exception:
        print(r.text)

except Exception as e:
    print("REQUEST FAILED:", repr(e))
