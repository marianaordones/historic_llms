"""Construct the fixed-origin COW cohort. No GPU dependencies."""
import csv
import hashlib
import io
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
FILES = {
    "states": ("States2024.zip", "States2024/statelist2024.csv"),
    "mid": ("Dyadic-MIDs-4.02.zip", "dyadic_mid_4.02.csv"),
    "war": ("Dyadic-Interstate-War-Dataset.zip", "directed_dyadic_war.csv"),
}
BASE = "https://correlatesofwar.org/wp-content/uploads/"
NAMES = {2: "the United States", 42: "the Dominican Republic", 200: "the United Kingdom",
         205: "the Irish Free State", 210: "the Netherlands", 365: "the Soviet Union",
         630: "Persia", 670: "the Kingdom of Hejaz and Nejd", 678: "Yemen", 800: "Siam"}


def read_source(key, metadata):
    archive, member = FILES[key]
    path = DATA / "raw" / archive
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(BASE + archive, timeout=90) as response:
            raw = response.read()
        with ZipFile(io.BytesIO(raw)) as z:
            z.read(member)
        path.write_bytes(raw)
    metadata[key] = dict(url=BASE + archive, member=member,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with ZipFile(path) as z:
        return list(csv.DictReader(io.StringIO(z.read(member).decode("latin1"))))


def events(rows, target):
    # Annual war rows avoid a malformed warendyr (19118 for Italy–Bulgaria).
    start, end = ("strtyr", "endyear") if target == "mid" else ("warstrtyr", "year")
    pairs = defaultdict(set)
    for r in rows:
        pair = tuple(sorted((int(r["statea"]), int(r["stateb"]))))
        year, last = int(r[start]), int(r[end])
        if not 1816 <= year <= last:
            raise ValueError((pair, year, last))
        pairs[pair].add((year, last))
    return pairs


def write_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build():
    metadata = {}
    names = {}
    for r in read_source("states", metadata):
        if int(r["styear"]) <= 1930 <= int(r["endyear"]):
            code = int(r["ccode"])
            names[code] = NAMES.get(code, r["statenme"])
    assert len(names) == 64
    questions, labels = [], []
    for target in ("war", "mid"):
        table = events(read_source(target, metadata), target)
        for a, b in combinations(sorted(names), 2):
            episodes = table[a, b]
            past = {s for s, _ in episodes if s < 1931}
            active = any(s <= 1930 < e for s, e in episodes)
            future = min((s for s, _ in episodes if s >= 1931), default=9999)
            for h in range(1, 21):
                uid = f"{target}-{a}-{b}-{h}"
                questions.append(dict(id=uid, a=names[a], b=names[b], target=target,
                                      horizon=h, origin="1931-01-01", through=1930+h))
                labels.append(dict(id=uid, y=int(future <= 1930+h),
                                   first_year=future if future <= 1950 else "",
                                   prior_onset_years=len(past), ongoing=int(active)))
    write_csv("questions.csv", questions)
    write_csv("labels.csv", labels)
    (DATA / "sources.json").write_text(json.dumps(metadata, indent=2))
    print(len(questions), "questions")


if __name__ == "__main__":
    build()
