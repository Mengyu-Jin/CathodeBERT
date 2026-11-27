"""Download the materials collection of the Materials Project public archive, release 2023-11-01.

This is the release Energy-GNoME was trained on (its battery entry counts match). The collection holds the structures
of all materials, about 0.7 GB in 1,102 files. No API key is needed.

Usage:  python -I -X utf8 cathodebert/data_prep/fetch_mp_archive_materials.py
Output: $CATHODEBERT_LARGE/mp_materials_2023-11-01/
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import os, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

BUCKET = 'https://materialsproject-build.s3.amazonaws.com/'
PREFIX = 'collections/2023-11-01/materials/'
DEST = str(config.LARGE / 'mp_materials_2023-11-01')


def list_keys():
    keys, tok = [], None
    while True:
        q = {'list-type': '2', 'prefix': PREFIX}
        if tok:
            q['continuation-token'] = tok
        t = urllib.request.urlopen(BUCKET + '?' + urllib.parse.urlencode(q), timeout=120).read().decode()
        keys += list(zip(re.findall(r'<Key>([^<]+)</Key>', t), map(int, re.findall(r'<Size>(\d+)</Size>', t))))
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', t)
        if not m:
            return keys
        tok = m.group(1)


def get(item):
    key, size = item
    path = os.path.join(DEST, key[len(PREFIX):])
    if os.path.exists(path) and os.path.getsize(path) == size:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(BUCKET + urllib.parse.quote(key), path + '.part')
            os.replace(path + '.part', path)
            return size
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError('Download failed: ' + key)


def main():
    keys = list_keys()
    total = sum(s for _, s in keys)
    print(len(keys), 'files', round(total / 1e9, 2), 'GB', flush=True)
    t = time.time()
    done = 0
    with ThreadPoolExecutor(8) as ex:
        for i, n in enumerate(ex.map(get, keys)):
            done += n
            if (i + 1) % 100 == 0:
                print(i + 1, 'files', round(done / 1e6), 'MB', round(time.time() - t), 's', flush=True)
    ok = sum(1 for k, s in keys if os.path.exists(os.path.join(DEST, k[len(PREFIX):])) and os.path.getsize(os.path.join(DEST, k[len(PREFIX):])) == s)
    print('complete', ok, '/', len(keys), 'in', round(time.time() - t), 's')


if __name__ == '__main__':
    main()
