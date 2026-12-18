"""Check every entry of the literature .bib files against arXiv and Crossref.

    uv run python scripts/fase3/check_references.py                     # docs/literature/**/*.bib
    uv run python scripts/fase3/check_references.py path/to/file.bib

Compares title, first author and year of each entry with the record its ``eprint`` (arXiv) or
``doi`` (Crossref, else DataCite) points to. Entries with neither are reported as unverifiable.
``--merge`` also writes the verified entries, without duplicates, to
``docs/literature/references.bib``. Exit code 1 if any entry fails.
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LITERATURE = ROOT / "docs" / "literature"
MERGED = LITERATURE / "references.bib"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
MIN_TITLE_MATCH = 0.85


def parse_bib(text: str) -> list[dict]:
    """Entries of a BibTeX file as dicts (``_type``, ``_key``, ``_raw`` and lower-case fields)."""
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        if m[1].lower() in ("comment", "string", "preamble"):
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[m.end() : i - 1]
        entry = {"_type": m[1].lower(), "_key": m[2], "_raw": text[m.start() : i]}
        for f in re.finditer(r"(\w+)\s*=\s*", body):
            rest = body[f.end() :]
            if rest.startswith("{"):
                depth, j = 1, 1
                while j < len(rest) and depth:
                    depth += {"{": 1, "}": -1}.get(rest[j], 0)
                    j += 1
                value = rest[1 : j - 1]
            elif rest.startswith('"'):
                value = rest[1 : rest.find('"', 1)]
            else:
                value = re.match(r"[^,\n]*", rest)[0]
            entry.setdefault(f[1].lower(), " ".join(value.split()))
        entries.append(entry)
    return entries


def plain(s: str) -> str:
    """Lower-case ASCII letters and digits, for comparisons (drops TeX commands and accents)."""
    s = re.sub(r"<[^>]+>", "", html.unescape(s))
    s = re.sub(r"\\[`'^\"~=.]\s*", "", s)
    s = re.sub(r"\\([a-zA-Z]+)", lambda m: m[1] if len(m[1]) <= 2 else " ", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower().replace("{", "").replace("}", "")).split())


def get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "reference-checker/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == tries - 1:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == tries - 1:
                raise
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def arxiv_records(ids: list[str]) -> dict[str, dict]:
    out = {}
    for s in range(0, len(ids), 40):
        chunk = ids[s : s + 40]
        query = urllib.parse.urlencode({"id_list": ",".join(chunk), "max_results": len(chunk)})
        feed = ET.fromstring(get(f"https://export.arxiv.org/api/query?{query}"))
        for e in feed.findall("a:entry", ATOM):
            found = re.search(r"abs/(.+?)(v\d+)?$", e.findtext("a:id", "", ATOM))
            if not found:
                continue
            out[found[1]] = {
                "title": e.findtext("a:title", "", ATOM),
                "authors": [a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)],
                "years": {
                    int(e.findtext(f"a:{k}", "0", ATOM)[:4]) for k in ("published", "updated")
                },
            }
        time.sleep(3)
    return out


def doi_record(doi: str) -> dict | None:
    quoted = urllib.parse.quote(doi)
    try:
        m = json.loads(get(f"https://api.crossref.org/works/{quoted}"))["message"]
        dates = ("published", "published-print", "published-online", "issued", "created")
        subtitle = " ".join(m.get("subtitle") or [])
        return {
            "title": (m.get("title") or [""])[0],
            "long_title": " ".join([*(m.get("title") or [""]), subtitle]).strip(),
            "authors": [
                f"{a.get('given', '')} {a.get('family', a.get('name', ''))}".strip()
                for a in m.get("author", [])
            ],
            "years": {m[d]["date-parts"][0][0] for d in dates if m.get(d)},
        }
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    try:
        m = json.loads(get(f"https://api.datacite.org/dois/{quoted}"))["data"]["attributes"]
    except urllib.error.HTTPError:
        return None
    return {
        "title": m["titles"][0]["title"],
        "authors": [a["name"] for a in m["creators"]],
        "years": {int(m["publicationYear"])},
    }


def first_surname(entry: dict) -> str:
    first = re.split(r"\s+and\s+", entry.get("author", ""))[0]
    return plain(first.split(",")[0] if "," in first else first.split(" ")[-1])


def compare(entry: dict, record: dict) -> list[str]:
    problems = []
    title = plain(entry.get("title", ""))
    ratio = max(
        difflib.SequenceMatcher(None, title, plain(record[k])).ratio()
        for k in ("title", "long_title")
        if k in record
    )
    if ratio < MIN_TITLE_MATCH:
        problems.append(f"title differs ({ratio:.2f}): source says {record['title']!r}")
    surname = first_surname(entry)
    if not record["authors"]:
        problems.append("the source lists no authors")
    elif not surname or surname.split()[-1] not in plain(record["authors"][0]).split():
        problems.append(f"first author differs: source says {record['authors'][0]!r}")
    year = re.search(r"\d{4}", entry.get("year", ""))
    # a preprint and its journal version may be a few years apart; a wrong decade is an error
    if not year or not any(-1 <= int(year[0]) - y <= 3 for y in record["years"]):
        problems.append(f"year {entry.get('year')} vs {sorted(record['years'])}")
    return problems


def arxiv_id(entry: dict) -> str | None:
    text = entry.get("eprint", "")
    if not re.search(r"\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7}", text):
        text = " ".join(entry.get(k, "") for k in ("url", "journal", "note", "doi"))
        if "arxiv" not in text.lower():
            return None
    found = re.search(r"\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7}", text)
    return found[0] if found else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    files = args.files or sorted(p for p in LITERATURE.rglob("*.bib") if p != MERGED)
    if not files and MERGED.exists():
        files = [MERGED]
    entries = [e | {"_file": f.name} for f in files for e in parse_bib(f.read_text())]
    arxiv = arxiv_records(sorted({i for e in entries if (i := arxiv_id(e))}))
    good, bad, seen = [], 0, {}
    for e in entries:
        ident, record = arxiv_id(e), None
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", e.get("doi", ""))
        if ident:
            record, source = arxiv.get(ident), f"arXiv:{ident}"
        elif doi:
            record, source = doi_record(doi), f"doi:{doi}"
        else:
            source = "no identifier"
        problems = compare(e, record) if record else [f"no record found ({source})"]
        if problems:
            bad += 1
            print(f"FAIL {e['_file']}:{e['_key']} [{source}]")
            for p in problems:
                print(f"     {p}")
            continue
        same = seen.setdefault(source.lower(), e["_key"])
        if same == e["_key"] and all(g["_key"] != same for g in good):
            good.append(e)
        elif same != e["_key"]:
            print(f"DUP  {e['_file']}:{e['_key']} is also {same}")
    print(f"{len(entries)} entries, {len(good)} distinct verified, {bad} with problems")
    if args.merge:
        body = "\n\n".join(e["_raw"] for e in sorted(good, key=lambda e: e["_key"].lower()))
        MERGED.write_text(body + "\n")
        print(f"wrote {MERGED.relative_to(ROOT)}")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
