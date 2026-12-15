#!/usr/bin/env python3
"""Fetch reproducible slices of public keyphrase extraction corpora directly from
Hugging Face raw JSONL files using Python stdlib only (no pip dependencies), clean
punctuation artifacts, and save them in `yake-next`'s JSONL format under `data/`.

Dense keyphrase corpora (used for supervised GBRT training & evaluation):
  - Inspec       (midas/inspec):      Academic/technical abstracts (~9–10 kps/doc)
  - DUC-2001     (midas/duc2001):     Real news articles (~8–10 dense kps/doc, split 60/20/20)
  - SemEval-2017 (midas/semeval2017): Dense scientific/engineering paragraphs (~15–20 kps/doc)
  - SemEval-2010 (midas/semeval2010): Dense CS/engineering papers (~14–16 kps/doc)

Sparse taxonomy / web-scrape corpora (used for background empirical IDF + OOD eval):
  - KPTimes      (midas/kptimes):     NYTimes 1–3 broad section tags/article
  - OpenKP       (midas/openkp):      Bing web scrapes with 1–3 query tags/page
"""

import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

TARGETS = [
    ("midas/inspec", "train.jsonl", 1000, "inspec_train.jsonl", "academic"),
    ("midas/inspec", "valid.jsonl", 500, "inspec_val.jsonl", "academic"),
    ("midas/inspec", "test.jsonl", 500, "inspec_test.jsonl", "academic"),
    ("midas/semeval2017", "train.jsonl", 500, "semeval2017_train.jsonl", "academic"),
    ("midas/semeval2017", "valid.jsonl", 200, "semeval2017_val.jsonl", "academic"),
    ("midas/semeval2017", "test.jsonl", 200, "semeval2017_test.jsonl", "academic"),
    ("midas/semeval2010", "train.jsonl", 200, "semeval2010_train.jsonl", "academic"),
    ("midas/semeval2010", "test.jsonl", 200, "semeval2010_test.jsonl", "academic"),
    ("midas/kptimes", "train.jsonl", 1000, "kptimes_train.jsonl", "news"),
    ("midas/kptimes", "valid.jsonl", 300, "kptimes_val.jsonl", "news"),
    ("midas/kptimes", "test.jsonl", 500, "kptimes_test.jsonl", "news"),
    ("midas/openkp", "train.jsonl", 1000, "openkp_train.jsonl", "generic"),
    ("midas/openkp", "valid.jsonl", 300, "openkp_val.jsonl", "generic"),
    ("midas/openkp", "test.jsonl", 500, "openkp_test.jsonl", "generic"),
]

NO_SPACE_BEFORE = {".", ",", ";", ":", "!", "?", ")", "]", "}", "%", "'s", "n't", "'re", "'ve", "'ll", "'m", "'d"}
NO_SPACE_AFTER = {"(", "[", "{", "$", "#"}
EDGE_PUNCT = " \t\n\r.,;:!?\"'()[]{}–—-"


def clean_text(s):
    s = s.replace("-LRB-", "(").replace("-RRB-", ")")
    s = s.replace("-LSB-", "[").replace("-RSB-", "]")
    s = s.replace("``", '"').replace("''", '"')
    return re.sub(r"\s+", " ", s).strip()


def clean_keyphrase(s):
    s = clean_text(s)
    s = s.strip(EDGE_PUNCT)
    return re.sub(r"\s+", " ", s).strip()


def detokenize(tokens):
    out = []
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
        elif tok in NO_SPACE_BEFORE or (out and out[-1] in NO_SPACE_AFTER):
            out.append(tok)
        else:
            out.append(" " + tok)
    return clean_text("".join(out))


def extract_keyphrases_from_bio(tokens, bio_tags):
    phrases = []
    seen = set()
    cur = []
    for tok, tag in zip(tokens, bio_tags):
        if tag in ("B-KEY", "B"):
            if cur:
                p = clean_keyphrase(detokenize(cur))
                pl = p.lower()
                if pl and len(pl) >= 2 and pl not in seen:
                    seen.add(pl)
                    phrases.append(p)
            cur = [tok]
        elif tag in ("I-KEY", "I"):
            if cur:
                cur.append(tok)
            else:
                cur = [tok]
        else:
            if cur:
                p = clean_keyphrase(detokenize(cur))
                pl = p.lower()
                if pl and len(pl) >= 2 and pl not in seen:
                    seen.add(pl)
                    phrases.append(p)
                cur = []
    if cur:
        p = clean_keyphrase(detokenize(cur))
        pl = p.lower()
        if pl and len(pl) >= 2 and pl not in seen:
            seen.add(pl)
            phrases.append(p)
    return phrases


def parse_row(row):
    """Handle both MIDAS `document`+`doc_bio_tags` format and raw `abstract`/`text`+`keyphrases` format."""
    if "document" in row and "doc_bio_tags" in row:
        tokens = row["document"]
        bio = row["doc_bio_tags"]
        if len(tokens) > 1200:
            tokens = tokens[:1200]
            bio = bio[:1200]
        return detokenize(tokens), extract_keyphrases_from_bio(tokens, bio)

    title = row.get("title", "") or ""
    body = row.get("abstract", "") or row.get("text", "") or ""
    if isinstance(body, list):
        body = detokenize(body[:1200])
    content = clean_text(f"{title}\n\n{body}") if title else clean_text(str(body))
    if len(content) > 8000:
        content = content[:8000]

    raw_kps = (
        row.get("extractive_keyphrases")
        or row.get("KeyPhrases")
        or row.get("keyphrases")
        or row.get("keyword")
        or []
    )
    if isinstance(raw_kps, str):
        raw_kps = [k.strip() for k in raw_kps.split(";") if k.strip()]
    keyphrases = []
    seen = set()
    for kp in raw_kps:
        if isinstance(kp, list):
            kp = detokenize(kp)
        s = clean_keyphrase(str(kp))
        sl = s.lower()
        if sl and len(sl) >= 2 and sl not in seen:
            seen.add(sl)
            keyphrases.append(s)
    return content, keyphrases


def fetch_records(dataset, remote_file, limit, source_type):
    url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{remote_file}"
    print(f"[stream] {url} (target={limit})")
    req = urllib.request.Request(url, headers={"User-Agent": "yake-next-benchmark/0.1"})
    records = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            row = json.loads(line)
            content, keyphrases = parse_row(row)
            if not keyphrases or len(content) < 30:
                continue
            records.append(
                {
                    "content": content,
                    "is_html": False,
                    "source_type": source_type,
                    "language_hint": "eng",
                    "keyphrases": keyphrases,
                }
            )
            if len(records) >= limit:
                break
    return records


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    avg_kps = sum(len(r["keyphrases"]) for r in records) / max(len(records), 1)
    print(f"  wrote {len(records)} docs (avg {avg_kps:.1f} kps/doc) -> {path}")


def clean_existing_jsonl(path):
    """Strip trailing punctuation / PTB bracket tokens from already-downloaded JSONL files."""
    if not os.path.exists(path):
        return
    cleaned = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["content"] = clean_text(rec["content"])
            seen = set()
            kps = []
            for kp in rec.get("keyphrases", []):
                c = clean_keyphrase(kp)
                cl = c.lower()
                if cl and len(cl) >= 2 and cl not in seen:
                    seen.add(cl)
                    kps.append(c)
            if kps and len(rec["content"]) >= 30:
                rec["keyphrases"] = kps
                cleaned.append(rec)
    write_jsonl(path, cleaned)


def fetch_split(dataset, remote_file, limit, out_name, source_type):
    out_path = os.path.join(DATA_DIR, out_name)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        clean_existing_jsonl(out_path)
        return
    records = fetch_records(dataset, remote_file, limit, source_type)
    write_jsonl(out_path, records)


def fetch_duc2001():
    """DUC-2001 ships as a single 308-article news benchmark with ~8-10 dense human
    keyphrases per article. Split deterministically 60% train / 20% val / 20% test."""
    tr_path = os.path.join(DATA_DIR, "duc2001_train.jsonl")
    va_path = os.path.join(DATA_DIR, "duc2001_val.jsonl")
    te_path = os.path.join(DATA_DIR, "duc2001_test.jsonl")
    if all(os.path.exists(p) and os.path.getsize(p) > 500 for p in (tr_path, va_path, te_path)):
        for p in (tr_path, va_path, te_path):
            clean_existing_jsonl(p)
        return

    records = fetch_records("midas/duc2001", "test.jsonl", 500, "news")
    n = len(records)
    n_tr = int(n * 0.60)
    n_va = int(n * 0.20)
    write_jsonl(tr_path, records[:n_tr])
    write_jsonl(va_path, records[n_tr : n_tr + n_va])
    write_jsonl(te_path, records[n_tr + n_va :])


def main():
    for dataset, remote_file, limit, out_name, source_type in TARGETS:
        try:
            fetch_split(dataset, remote_file, limit, out_name, source_type)
        except Exception as e:
            print(f"[warn] failed to fetch {dataset}/{remote_file}: {e}", file=sys.stderr)
    try:
        fetch_duc2001()
    except Exception as e:
        print(f"[warn] failed to fetch midas/duc2001: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
