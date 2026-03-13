import requests
headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}
url = "https://xeno-canto.org/explore?query=Turdus+merula+q:A"
r = requests.get(url, headers=headers)
print(f"Status: {r.status_code}")
print(f"Length: {len(r.text)}")
import re
ids = re.findall(r'/(\d+)[^0-9]', r.text)
print(f"IDs found: {len(ids)}")
if ids:
    print(f"First 5: {ids[:5]}")
else:
    print("No IDs found. Sample text:")
    print(r.text[:500])
