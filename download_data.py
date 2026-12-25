"""Download official files; verify their released hashes. No mirrors."""
import hashlib, json, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BASE = 'https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/'
ASSETS = [
 ('train.json', 'task1-training-v1', '621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b'),
 ('testp2.json', 'task1-phase2-v1', '755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139')]
for filename, release, expected in ASSETS:
    target = ROOT / 'data/task1' / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(BASE + release + '/' + filename, timeout=180) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Official download hash mismatch')
        temporary = target.with_suffix('.part')
        temporary.write_bytes(payload)
        temporary.replace(target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError('Local data hash mismatch')
    print(filename, 'verified')
