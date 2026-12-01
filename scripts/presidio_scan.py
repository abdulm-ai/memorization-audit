"""Run Presidio's analyser, with its default recognisers and spaCy model, over a dataset's training rows.

Presidio needs spaCy, whose pins clash with the main environment, so it runs in its own one, and only here: the
detections are saved (small, gzipped) and `python -m memaudit mitigate scrub` applies them anywhere, Kaggle
included, without spaCy.

    python -m venv .venv-scrub
    .venv-scrub/Scripts/python -m pip install -r scripts/requirements-scrub.txt
    .venv-scrub/Scripts/python scripts/presidio_scan.py data/support/seed0 results/mitigations/presidio-support-s0.jsonl.gz

Output: one line per training row, {"id": ..., "found": [[start, end, entity_type, score], ...]}, every result
the default `AnalyzerEngine().analyze(text, language="en")` call returns (no score threshold; scores are kept so
one can be applied later).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path


def main(data: str, out: str) -> None:
    import presidio_analyzer
    from presidio_analyzer import AnalyzerEngine

    engine = AnalyzerEngine()
    rows = [json.loads(line) for line in (Path(data) / "train.jsonl").open(encoding="utf-8")]
    cache: dict[str, list] = {}
    t0 = time.perf_counter()
    with gzip.GzipFile(out, "wb", mtime=0) as gz:
        for i, r in enumerate(rows):
            if r["text"] not in cache:
                res = engine.analyze(text=r["text"], language="en")
                cache[r["text"]] = sorted([x.start, x.end, x.entity_type, round(x.score, 3)] for x in res)
            gz.write((json.dumps({"id": r["id"], "found": cache[r["text"]]}) + "\n").encode())
            if (i + 1) % 2000 == 0:
                print(f"{data}: {i + 1}/{len(rows)} rows, {time.perf_counter() - t0:.0f}s", flush=True)
    import spacy

    meta = {"presidio_analyzer": presidio_analyzer.__version__ if hasattr(presidio_analyzer, "__version__") else None,
            "spacy": spacy.__version__, "nlp": engine.nlp_engine.get_supported_languages(),
            "rows": len(rows), "unique_texts": len(cache), "seconds": round(time.perf_counter() - t0, 1)}
    Path(out).with_suffix("").with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main(*sys.argv[1:3])
