#!/usr/bin/env python
"""Benchmark the PP-StructureV3 pipeline on the sample documents.

Reports engine load time, per-document wall time, time/page, and throughput.
Reuses the same env-driven config as the server (ENGINE, DEVICE, MODEL_TIER, ...).

Usage:
    uv run python benchmark.py                     # all samples in samples/, 3 warm iters
    uv run python benchmark.py --iters 5           # more warm iterations
    uv run python benchmark.py --samples file.pdf   # specific files
    MODEL_TIER=small uv run python benchmark.py    # compare tiers via env

The results are printed as a table and saved to output/benchmark_<tag>.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings  # noqa: E402
from app.engine import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s %(name)s | %(message)s"
)
log = logging.getLogger("benchmark")

SAMPLES_DIR = Path(__file__).parent / "samples"
OUTPUT_DIR = Path(__file__).parent / "output"
SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def _md_text(res: object) -> str:
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        return str(md.get("markdown_texts", ""))
    return str(md) if md else ""


def run_one(engine, path: Path) -> tuple[int, float, int]:
    t0 = time.perf_counter()
    out = engine.predict(input=str(path))
    elapsed = time.perf_counter() - t0
    pages = 0
    total_chars = 0
    for res in out:
        txt = _md_text(res)
        total_chars += len(txt)
        pages += 1
    return pages, elapsed, total_chars


def fmt_ms(x: float) -> str:
    return f"{x * 1000:,.0f} ms"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", nargs="*", help="specific filenames under samples/")
    ap.add_argument(
        "--iters", type=int, default=3, help="warm iterations (excludes the 1 cold run)"
    )
    ap.add_argument("--no-cold", action="store_true", help="skip the cold-run row")
    args = ap.parse_args()

    if args.samples:
        files = [SAMPLES_DIR / s for s in args.samples]
    else:
        files = sorted(
            p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in SUPPORTED
        )
    files = [f for f in files if f.exists()]
    if not files:
        sys.exit(f"No sample files found in {SAMPLES_DIR}")

    print("=" * 78)
    print(f" ppocr-docscan benchmark")
    print(f"   engine      : {settings.engine}")
    print(f"   device      : {settings.device}")
    print(
        f"   model_tier  : {settings.model_tier}  ({settings.text_det_model} / {settings.text_rec_model})"
    )
    print(f"   lang        : {settings.lang}")
    print(f"   platform    : {platform.platform()} | {platform.machine()}")
    print(f"   python      : {sys.version.split()[0]}")
    print(f"   warm iters  : {args.iters}")
    print("=" * 78)

    t0 = time.perf_counter()
    engine = get_engine()
    load_s = time.perf_counter() - t0
    print(f"\n[engine load] {load_s:.2f} s\n")

    rows: list[dict] = []
    for f in files:
        # Cold run (also primes caches for this specific input).
        pages, cold_s, cold_chars = run_one(engine, f)

        warm_times: list[float] = []
        warm_chars = cold_chars
        for _ in range(args.iters):
            p, ws, wc = run_one(engine, f)
            warm_times.append(ws)
            warm_chars = wc
            pages = p

        warm_mean = statistics.mean(warm_times)
        warm_stdev = statistics.pstdev(warm_times) if len(warm_times) > 1 else 0.0
        warm_min = min(warm_times)
        per_page = warm_mean / pages if pages else float("nan")

        print(f"- {f.name}")
        print(f"    pages={pages}  chars={warm_chars:,}")
        if not args.no_cold:
            print(f"    cold     : {cold_s:7.2f} s  ({fmt_ms(cold_s / pages)}/page)")
        print(
            f"    warm mean: {warm_mean:7.2f} s ± {warm_stdev:.2f}  (min {warm_min:.2f})"
        )
        print(f"    per page : {fmt_ms(per_page)}")
        print(f"    throughput: {warm_chars / warm_mean:,.0f} chars/s\n")

        rows.append(
            {
                "file": f.name,
                "pages": pages,
                "chars": warm_chars,
                "cold_s": cold_s,
                "warm_mean_s": warm_mean,
                "warm_stdev_s": warm_stdev,
                "warm_min_s": warm_min,
                "per_page_ms": per_page * 1000,
                "chars_per_s": warm_chars / warm_mean,
                "warm_samples_s": warm_times,
            }
        )

    total_pages = sum(r["pages"] for r in rows)
    total_chars = sum(r["chars"] for r in rows)
    total_warm = sum(r["warm_mean_s"] for r in rows)
    print("-" * 78)
    print(f" totals: {len(rows)} files | {total_pages} pages | {total_chars:,} chars")
    print(
        f"         warm Σ {total_warm:.2f} s  |  avg {fmt_ms(total_warm / total_pages if total_pages else 0)}/page"
    )
    print("-" * 78)

    report = {
        "config": {
            "engine": settings.engine,
            "device": settings.device,
            "model_tier": settings.model_tier,
            "text_det_model": settings.text_det_model,
            "text_rec_model": settings.text_rec_model,
            "lang": settings.lang,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "warm_iters": args.iters,
        },
        "engine_load_s": load_s,
        "totals": {
            "files": len(rows),
            "pages": total_pages,
            "chars": total_chars,
            "warm_total_s": total_warm,
            "avg_per_page_ms": (total_warm / total_pages * 1000) if total_pages else 0,
        },
        "results": rows,
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    tag = f"{settings.engine}_{settings.model_tier}_{settings.device}".replace(":", "")
    json_path = OUTPUT_DIR / f"benchmark_{tag}.json"
    md_path = OUTPUT_DIR / f"benchmark_{tag}.md"
    json_path.write_text(json.dumps(report, indent=2))
    _write_md(md_path, report)
    print(f"\nSaved: {json_path}\nSaved: {md_path}")


def _write_md(path: Path, r: dict) -> None:
    c, tot = r["config"], r["totals"]
    lines = [
        "# ppocr-docscan benchmark",
        "",
        f"- **Engine**: `{c['engine']}` | **Device**: `{c['device']}` | **Tier**: `{c['model_tier']}`",
        f"- **Models**: `{c['text_det_model']}` / `{c['text_rec_model']}` | **Lang**: `{c['lang']}`",
        f"- **Platform**: {c['platform']} ({c['machine']}) | Python {c['python']}",
        f"- **Engine load**: {r['engine_load_s']:.2f} s | **Warm iters**: {c['warm_iters']}",
        "",
        "| File | Pages | Chars | Cold (s) | Warm mean (s) | ± stdev | Min (s) | ms/page | chars/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["results"]:
        lines.append(
            f"| {row['file']} | {row['pages']} | {row['chars']:,} | {row['cold_s']:.2f} | "
            f"{row['warm_mean_s']:.2f} | {row['warm_stdev_s']:.2f} | {row['warm_min_s']:.2f} | "
            f"{row['per_page_ms']:.0f} | {row['chars_per_s']:,.0f} |"
        )
    lines += [
        "| **TOTAL** | "
        f"{tot['pages']} | {tot['chars']:,} | — | {tot['warm_total_s']:.2f} | — | — | "
        f"{tot['avg_per_page_ms']:.0f} | — |",
        "",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
