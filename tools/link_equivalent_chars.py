#!/usr/bin/env python3
"""Give duplicate CJK code points the stroke data of their unified ideograph (and the other way round).

Unicode encodes many ideographs more than once: Kangxi radicals (⽊ U+2F4A = 木), CJK radical
supplement forms (⻢ U+2EE2 = 马), CJK strokes (㇐ U+31D0 = 一) and compatibility ideographs
(豈 U+F900 = 豈). The hanzi-writer data usually has only one of them. Candidate pairs come from the
Unicode data: EquivalentUnifiedIdeograph.txt (vendored in tools/equivalent_chars/), the NFKC
mapping of the Kangxi radicals and the canonical (NFC) mapping of the compatibility ideographs.

Equivalent is not always identical: ⻏ maps to 邑, ⺼ to 肉, and many compatibility ideographs keep a
glyph distinction (社 U+FA4C is drawn with 示, 社 with 礻). So a pair is only linked for a region if
the region's Noto CJK fonts draw both code points the same (raster IoU >= --min-iou in every one
of those fonts that has both):

    ""     (plain files)  Noto Sans/Serif CJK SC and TC
    "-jp"  (Japanese)     Noto Sans/Serif CJK JP
    "-ko"  (Korean)       Noto Sans/Serif CJK KR

Each variant is copied only to the same variant: X.json -> Y.json, X-jp.json -> Y-jp.json,
X-ko.json -> Y-ko.json. A plain file is never used to make a -jp/-ko file. Existing files are never
overwritten, except copies this script made earlier (recorded in tools/equivalent_chars/links.json)
that nobody has edited since: those are refreshed when their source changed, so re-running after a
dashboard Save keeps the duplicates in sync. Pairs whose files both exist but differ are reported.

    uv run python tools/link_equivalent_chars.py [--dry-run] [--refresh-glyphs] [--no-map]

Needs FontForge's Python module (found the same way as the dashboard does).
The exported glyphs are cached in data/equivalent_glyphs/; the report goes to
data/equivalent_glyphs/report.json. Afterwards it reruns the data repository's
generate_character_map.py so character-map.json lists the new files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from strokegen.fonts import font_spec  # noqa: E402
from strokegen.raster import iou, render  # noqa: E402
from strokegen.svg_io import load_svg_glyph  # noqa: E402
from tools.dashboard import _fontforge_python  # noqa: E402

HERE = os.path.join(ROOT, "tools", "equivalent_chars")
UCD_FILE = os.path.join(HERE, "EquivalentUnifiedIdeograph.txt")
LINKS_FILE = os.path.join(HERE, "links.json")
DATA_REPO = os.path.join(ROOT, "training_data", "hanzi-writer-data-youyin")
DATA = os.path.join(DATA_REPO, "data")
EXPORT_SCRIPT = os.path.join(ROOT, "training_data", "scripts", "export_glyphs.py")
CACHE = os.path.join(ROOT, "data", "equivalent_glyphs")

REGIONS: dict[str, list[str]] = {
    "": ["noto-sans-cjk-sc", "noto-serif-cjk-sc", "noto-sans-cjk-tc", "noto-serif-cjk-tc"],
    "-jp": ["noto-sans-cjk-jp", "noto-serif-cjk-jp"],
    "-ko": ["noto-sans-cjk-kr", "noto-serif-cjk-kr"],
}
COMPAT_RANGES = [(0x2F00, 0x2FDF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F)]


def candidate_pairs() -> dict[str, str]:
    """alias code point -> unified ideograph it is equivalent to."""
    pairs: dict[str, str] = {}
    with open(UCD_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            src, dst = (x.strip() for x in line.split(";"))
            lo, _, hi = src.partition("..")
            for cp in range(int(lo, 16), int(hi or lo, 16) + 1):
                pairs[chr(cp)] = chr(int(dst, 16))
    for lo, hi in COMPAT_RANGES:
        for cp in range(lo, hi + 1):
            c = chr(cp)
            d = unicodedata.normalize("NFKC", c)
            if d != c and len(d) == 1 and "CJK" in unicodedata.name(d, "") and c not in pairs:
                pairs[c] = d
    return pairs


def path_of(name: str) -> str:
    return os.path.join(DATA, name + ".json")


def sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def export_glyphs(chars: list[str], fonts: list[str], cache: str, refresh: bool) -> None:
    """Export the glyphs of `chars` from each font into cache/<font>/ (skipped when the cache is current)."""
    key = hashlib.sha256("".join(sorted(chars)).encode()).hexdigest()

    def one(font: str) -> None:
        out = os.path.join(cache, font)
        stamp = os.path.join(out, ".chars")
        if not refresh and os.path.exists(stamp) and open(stamp).read() == key:
            return
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        lst = os.path.join(out, ".chars.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("\n".join(chars) + "\n")
        r = subprocess.run([_fontforge_python(), "-I", EXPORT_SCRIPT, font_spec(font), lst, out],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"export failed for {font}:\n{r.stderr[-2000:]}")
        print(" ", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else font)
        with open(stamp, "w") as f:
            f.write(key)

    print(f"exporting {len(chars)} glyphs from {len(fonts)} fonts ...")
    with ThreadPoolExecutor(len(fonts)) as ex:
        list(ex.map(one, fonts))


_raster: dict[str, object] = {}


def glyph_raster(path: str):
    if path not in _raster:
        with open(path, encoding="utf-8") as f:
            _raster[path] = render(load_svg_glyph(f.read()), 256)
    return _raster[path]


def compare(a: str, c: str, fonts: list[str], cache: str) -> dict[str, float]:
    """IoU of the two glyphs in every font that has both."""
    out = {}
    for font in fonts:
        pa, pc = os.path.join(cache, font, a + ".svg"), os.path.join(cache, font, c + ".svg")
        if os.path.exists(pa) and os.path.exists(pc):
            same_file = open(pa, "rb").read() == open(pc, "rb").read()
            out[font] = 1.0 if same_file else round(iou(glyph_raster(pa), glyph_raster(pc)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only report what would be copied")
    ap.add_argument("--min-iou", type=float, default=0.97, help="glyphs at least this similar count as the same")
    ap.add_argument("--refresh-glyphs", action="store_true", help="re-export the font glyphs")
    ap.add_argument("--no-map", action="store_true", help="don't rerun generate_character_map.py")
    ap.add_argument("--report", default=os.path.join(CACHE, "report.json"))
    args = ap.parse_args()

    pairs = candidate_pairs()
    have = {n[:-5] for n in os.listdir(DATA) if n.endswith(".json")}
    # Only pairs where one side has data can produce a copy.
    live = {a: c for a, c in pairs.items() if any(x + s in have for x in (a, c) for s in REGIONS)}
    fonts = [f for group in REGIONS.values() for f in group]
    export_glyphs(sorted({ch for p in live.items() for ch in p}), fonts, CACHE, args.refresh_glyphs)

    links: dict[str, dict] = {}
    if os.path.exists(LINKS_FILE):
        with open(LINKS_FILE, encoding="utf-8") as f:
            links = json.load(f)

    verdicts: dict[tuple[str, str], tuple[bool | None, dict]] = {}
    for a, c in live.items():
        for s, group in REGIONS.items():
            scores = compare(a, c, group, CACHE)
            verdicts[(a, s)] = (min(scores.values()) >= args.min_iou if scores else None, scores)

    copied, refreshed, conflicts, rejected, unknown = [], [], [], [], []
    # Repeat so that a copy into a unified ideograph can feed its other aliases.
    changed = True
    while changed:
        changed = False
        for a, c in sorted(live.items()):
            for s in REGIONS:
                ok, scores = verdicts[(a, s)]
                na, nc = a + s, c + s
                ea, ec = na in have, nc in have
                if not (ea or ec):
                    continue
                if ok is not True:
                    entry = {"alias": na, "unified": nc, "iou": scores}
                    bucket = rejected if ok is False else unknown
                    if entry not in bucket:
                        bucket.append(entry)
                    continue
                if ea and ec:
                    for src, dst in ((nc, na), (na, nc)):
                        rec = links.get(dst)
                        if rec and rec["source"] == src and sha(path_of(dst)) == rec["sha256"] \
                                and sha(path_of(src)) != rec["sha256"]:
                            if not args.dry_run:
                                shutil.copyfile(path_of(src), path_of(dst))
                            links[dst] = {"source": src, "sha256": sha(path_of(src))}
                            refreshed.append(f"{src} -> {dst}")
                            changed = True
                            break
                    else:
                        if sha(path_of(na)) != sha(path_of(nc)) and links.get(na, {}).get("source") != nc \
                                and links.get(nc, {}).get("source") != na:
                            entry = {"alias": na, "unified": nc, "iou": scores}
                            if entry not in conflicts:
                                conflicts.append(entry)
                    continue
                src, dst = (nc, na) if ec else (na, nc)
                if not args.dry_run:
                    shutil.copyfile(path_of(src), path_of(dst))
                    links[dst] = {"source": src, "sha256": sha(path_of(dst))}
                have.add(dst)
                copied.append(f"{src} -> {dst}")
                changed = True
        if args.dry_run:
            break  # nothing was written, so a second pass would only repeat itself

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"copied": copied, "refreshed": refreshed, "conflicts": conflicts,
                   "different_glyphs": rejected, "no_font_has_both": unknown}, f, ensure_ascii=False, indent=1)
    if not args.dry_run:
        with open(LINKS_FILE, "w", encoding="utf-8") as f:
            json.dump(dict(sorted(links.items())), f, ensure_ascii=False, indent=1)
            f.write("\n")

    by_suffix = {s or "plain": sum(1 for x in copied if x.split(" -> ")[1].endswith(s) and
                                   (s or not x.endswith(("-jp", "-ko")))) for s in REGIONS}
    verb = "would copy" if args.dry_run else "copied"
    print(f"{len(live)} candidate pairs with data; {verb} {len(copied)} files {by_suffix}, refreshed {len(refreshed)}")
    print(f"skipped: {len(rejected)} different glyphs, {len(unknown)} not in the fonts, "
          f"{len(conflicts)} both present but different")
    print(f"report: {args.report}")

    if (copied or refreshed) and not args.dry_run and not args.no_map:
        subprocess.run([sys.executable, "generate_character_map.py"], cwd=DATA_REPO, check=True)
        print("regenerated character-map.json and character-map-chunks/")


if __name__ == "__main__":
    main()
