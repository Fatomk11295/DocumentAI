"""
test_heading_accuracy.py
────────────────────────
Two-mode heading extraction accuracy tester.

MODE A — Ground Truth Evaluation (when you know the correct headings)
─────────────────────────────────────────────────────────────────────
Define GROUND_TRUTH below for your specific file.
Computes Precision, Recall, F1-score, and Level Accuracy.

MODE B — Visual Inspection (works on ANY file with no labelling needed)
───────────────────────────────────────────────────────────────────────
Runs extraction and prints every detected heading with its full
evidence: font size ratio, bold flag, score breakdown, and the five
individual heuristic signals.  You can read through this and manually
judge correctness.

Usage
─────
    # Mode B (visual — no labels needed, works on any file)
    .venv/bin/python test_heading_accuracy.py doc-1.pdf

    # Mode A (ground truth — edit GROUND_TRUTH first)
    .venv/bin/python test_heading_accuracy.py doc-1.pdf --eval

    # Mode B + export CSV for manual labelling
    .venv/bin/python test_heading_accuracy.py doc-1.pdf --csv detections.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import textwrap
from dataclasses import dataclass, field


# ══════════════════════════════════════════════════════════════════════════════
#  GROUND TRUTH  —  edit this for your specific document
#
#  Each entry is the EXACT heading text as it appears in the document.
#  Level is optional (used for level-accuracy metric).
#  Leave this empty {} to skip Mode A.
# ══════════════════════════════════════════════════════════════════════════════

GROUND_TRUTH: dict[str, int | None] = {
    # "Exact Heading Text Here": level,   # level = 1/2/3/4 or None to skip level check
    # Examples (replace with headings from your actual document):
    # "Introduction":           1,
    # "Related Work":           1,
    # "Methodology":            1,
    # "2.1 Data Collection":    2,
    # "Results":                1,
    # "Conclusion":             1,
    # "References":             1,
}


# ── colour helpers ────────────────────────────────────────────────────────────

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

def g(s): return f"{GREEN}{s}{RESET}"
def r(s): return f"{RED}{s}{RESET}"
def y(s): return f"{YELLOW}{s}{RESET}"
def c(s): return f"{CYAN}{s}{RESET}"
def b(s): return f"{BOLD}{s}{RESET}"
def dim(s): return f"{DIM}{s}{RESET}"


# ── signal breakdown helper ───────────────────────────────────────────────────

def _explain_score(text: str, font_size: float, is_bold: bool, body_size: float) -> dict:
    """
    Re-run the five heuristics on a heading and return a breakdown dict
    showing exactly which signals fired and contributed to the score.
    """
    stop = {"a","an","the","and","but","or","for","nor","on","at","to","by","in","of","up","as","is"}
    words = re.findall(r"[A-Za-z']+", text)
    caps_req = [w for i, w in enumerate(words) if i == 0 or w.lower() not in stop]
    cap_ratio = (sum(1 for w in caps_req if w[0].isupper()) / len(caps_req)) if caps_req else 0
    is_title  = cap_ratio >= 0.75

    signals = {
        "large_font": (font_size > body_size * 1.05, 2,
                       f"size {font_size:.1f}pt  >  body {body_size:.1f}pt × 1.05"),
        "bold":       (is_bold, 2,
                       "bold flag / font name"),
        "short":      (len(text.split()) <= 12, 1,
                       f"{len(text.split())} words  ≤  12"),
        "no_punct":   (bool(text) and text[-1] not in ".,:;!?", 1,
                       f"last char '{text[-1] if text else '?'}' ∉ {{.,:;!?}}"),
        "cased":      (text.isupper() or is_title, 1,
                       f"ALL CAPS={text.isupper()}  TitleCase={is_title} ({cap_ratio:.0%})"),
    }

    score = sum(w for fired, w, _ in signals.values() if fired)
    return {"signals": signals, "score": score, "max": 7}


# ══════════════════════════════════════════════════════════════════════════════
#  MODE B — Visual Inspection
# ══════════════════════════════════════════════════════════════════════════════

def visual_inspection(file_path: str, export_csv: str | None = None) -> list[dict]:
    """
    Print every detected heading with full evidence: font-size ratio,
    bold flag, score breakdown, and individual signal verdicts.
    Returns the raw heading list for further use.
    """
    from file_handler      import handle_file
    from heading_extractor import extract_headings_from_metadata
    from statistics        import median as _median

    print(f"\n{b('═'*66)}")
    print(f"{b('  Visual Inspection — Heading Extraction')}")
    print(f"{b('═'*66)}\n")

    result   = handle_file(file_path)
    metadata = result["metadata"]
    ftype    = result["file_type"]

    headings = extract_headings_from_metadata(metadata, ftype)

    if not headings:
        print(r("  No headings detected."))
        return []

    # Compute body size for ratio display
    if ftype == "pdf":
        body_size = next(
            (s["body_font_size"] for s in metadata if "body_font_size" in s), 12.0
        )
    else:
        sizes = [p["font_size"] for p in metadata if p.get("font_size", 0) > 0]
        body_size = _median(sizes) if sizes else 12.0

    print(f"  File     : {result['filename']}")
    print(f"  Type     : {ftype.upper()}")
    print(f"  Metadata : {len(metadata)} blocks")
    print(f"  Body size: {body_size:.1f} pt  (document median)")
    print(f"  Headings : {b(str(len(headings)))} detected\n")
    print("─" * 66)

    csv_rows = []

    for i, h in enumerate(headings, 1):
        level     = h.get("level", "?")
        text      = h.get("text", "")
        font_size = h.get("font_size", 0.0)
        is_bold   = h.get("is_bold", False)
        page      = h.get("page")
        para      = h.get("para_index")
        score     = h.get("score", "—")
        location  = f"p.{page}" if page else f"¶{para}"

        # Heading banner
        level_colour = [GREEN, GREEN, CYAN, YELLOW, YELLOW][min(level if isinstance(level,int) else 4, 4)]
        print(f"\n  {b(f'#{i}')}"
              f"  {level_colour}{b(f'H{level}')}{RESET}"
              f"  {location}"
              f"  {dim(f'{font_size:.1f}pt')}"
              f"  {'BOLD' if is_bold else dim('    ')}")
        print(f"  {textwrap.fill(text, width=62, subsequent_indent='  ')}")

        if ftype == "pdf" and font_size and body_size:
            ratio = font_size / body_size
            bar   = "█" * int(ratio * 8)
            print(f"  ratio: {ratio:.2f}×  [{bar:<16}]  score: {score}/7")

            # Signal breakdown
            breakdown = _explain_score(text, font_size, is_bold, body_size)
            for sig_name, (fired, weight, note) in breakdown["signals"].items():
                tick  = g("✓") if fired else r("✗")
                pts   = g(f"+{weight}") if fired else dim(f" {weight}")
                label = f"{sig_name:<12}"
                print(f"    {tick} {pts}  {label}  {dim(note)}")

        elif ftype == "docx":
            style = h.get("style_name", "—")
            print(f"  style: '{style}'")

        # Collect for CSV
        csv_rows.append({
            "index":       i,
            "detected":    "YES",
            "level":       level,
            "text":        text,
            "font_size":   font_size,
            "is_bold":     is_bold,
            "location":    location,
            "score":       score,
            "correct":     "",   # to be filled manually
            "notes":       "",
        })

    print(f"\n{'─'*66}")

    # ── level distribution summary ────────────────────────────────────
    from collections import Counter
    level_counts = Counter(h.get("level") for h in headings)
    print(f"\n{b('Level Distribution:')}")
    for lvl in sorted(level_counts):
        bar = "█" * level_counts[lvl]
        label = "Title" if lvl == 0 else f"H{lvl}"
        print(f"  {label:<6} {level_counts[lvl]:>3}  {CYAN}{bar}{RESET}")

    # ── font size distribution of detected headings ───────────────────
    if ftype == "pdf":
        sizes = sorted(set(round(h.get("font_size", 0)) for h in headings if h.get("font_size")))
        print(f"\n{b('Distinct heading font sizes:')}  {sizes}")
        print(f"{b('Body font size (median):  ')}  {body_size:.1f} pt")
        print(f"{b('Smallest heading / body:  ')}  "
              f"{min(sizes)/body_size:.2f}× (threshold = 1.05×)" if sizes else "")

    # ── export CSV ────────────────────────────────────────────────────
    if export_csv:
        with open(export_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n{g('✅')} Exported {len(csv_rows)} detections → {export_csv}")
        print(f"   Fill in the 'correct' column (YES/NO) and 'notes',")
        print(f"   then re-run with --eval-csv {export_csv} for Precision/Recall.")

    return headings


# ══════════════════════════════════════════════════════════════════════════════
#  MODE A — Ground Truth Evaluation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    tp: list[str]          = field(default_factory=list)  # true positives
    fp: list[str]          = field(default_factory=list)  # false positives
    fn: list[str]          = field(default_factory=list)  # false negatives
    level_correct: int     = 0
    level_total:   int     = 0

    @property
    def precision(self) -> float:
        return len(self.tp) / (len(self.tp) + len(self.fp)) if (self.tp or self.fp) else 0.0

    @property
    def recall(self) -> float:
        return len(self.tp) / (len(self.tp) + len(self.fn)) if (self.tp or self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def level_accuracy(self) -> float:
        return self.level_correct / self.level_total if self.level_total else 0.0


def _normalise(text: str) -> str:
    """Normalise text for fuzzy matching — lowercase, collapse spaces."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _fuzzy_match(detected: str, ground_truth_keys: list[str], threshold: float = 0.6) -> str | None:
    """
    Find the best matching ground truth key for a detected heading.

    Uses character-level Jaccard similarity so small wording differences
    (e.g. numbering stripped from headings) still match.
    """
    d_norm = _normalise(detected)

    best_key   = None
    best_score = 0.0

    for gt in ground_truth_keys:
        g_norm = _normalise(gt)

        # Exact match wins immediately
        if d_norm == g_norm:
            return gt

        # Jaccard on word sets
        d_words = set(d_norm.split())
        g_words = set(g_norm.split())
        union   = d_words | g_words
        if not union:
            continue
        jaccard = len(d_words & g_words) / len(union)

        # Substring match bonus
        if g_norm in d_norm or d_norm in g_norm:
            jaccard = max(jaccard, 0.7)

        if jaccard > best_score:
            best_score = jaccard
            best_key   = gt

    return best_key if best_score >= threshold else None


def ground_truth_eval(file_path: str) -> EvalResult:
    """
    Compare extracted headings against GROUND_TRUTH and compute metrics.
    """
    from file_handler      import handle_file
    from heading_extractor import extract_headings_from_metadata

    if not GROUND_TRUTH:
        print(r("\n  GROUND_TRUTH is empty."))
        print("  Edit the GROUND_TRUTH dict at the top of this file,")
        print("  then re-run with --eval.\n")
        sys.exit(1)

    result   = handle_file(file_path)
    headings = extract_headings_from_metadata(result["metadata"], result["file_type"])

    detected_texts = [h.get("text", "") for h in headings]
    gt_keys        = list(GROUND_TRUTH.keys())
    matched_gt     = set()
    eval_result    = EvalResult()

    print(f"\n{b('═'*66)}")
    print(f"{b('  Ground Truth Evaluation')}")
    print(f"{b('═'*66)}\n")
    print(f"  Ground truth headings : {len(gt_keys)}")
    print(f"  Detected headings     : {len(detected_texts)}\n")
    print("─" * 66)

    # ── match detections to ground truth ─────────────────────────────
    print(f"\n{b('Detections:')}")
    for h in headings:
        text  = h.get("text", "")
        level = h.get("level")
        match = _fuzzy_match(text, gt_keys)

        if match and match not in matched_gt:
            matched_gt.add(match)
            eval_result.tp.append(text)

            # Level accuracy
            gt_level = GROUND_TRUTH.get(match)
            if gt_level is not None:
                eval_result.level_total += 1
                if level == gt_level:
                    eval_result.level_correct += 1
                    level_mark = g(f"level {level} ✓")
                else:
                    level_mark = r(f"level {level} ✗ (expected {gt_level})")
            else:
                level_mark = dim(f"level {level}")

            print(f"  {g('TP')}  {level_mark:<30}  {text[:55]}")
        else:
            eval_result.fp.append(text)
            print(f"  {r('FP')}  {dim('no match in ground truth'):<30}  {text[:55]}")

    # ── find missed ground truth headings ─────────────────────────────
    print(f"\n{b('Missed (False Negatives):')}")
    missed = [gt for gt in gt_keys if gt not in matched_gt]
    if missed:
        for gt in missed:
            eval_result.fn.append(gt)
            print(f"  {r('FN')}  {gt}")
    else:
        print(f"  {g('None — all ground truth headings were detected!')}")

    # ── print metrics ─────────────────────────────────────────────────
    _print_metrics(eval_result)
    return eval_result


def _print_metrics(ev: EvalResult) -> None:
    """Pretty-print all accuracy metrics."""
    print(f"\n{'═'*66}")
    print(f"{b('  Accuracy Metrics')}")
    print(f"{'═'*66}\n")

    def bar(score: float, width: int = 30) -> str:
        filled = int(score * width)
        colour = GREEN if score >= 0.8 else (YELLOW if score >= 0.5 else RED)
        return f"{colour}{'█'*filled}{'░'*(width-filled)}{RESET}"

    def fmt(score: float) -> str:
        colour = GREEN if score >= 0.8 else (YELLOW if score >= 0.5 else RED)
        return f"{colour}{b(f'{score:.1%}')}{RESET}"

    metrics = [
        ("True Positives  (TP)",  len(ev.tp),   "correctly detected headings"),
        ("False Positives (FP)",  len(ev.fp),   "detected but NOT in ground truth"),
        ("False Negatives (FN)",  len(ev.fn),   "missed — in ground truth but not detected"),
    ]

    for label, val, desc in metrics:
        colour = GREEN if label.startswith("True") else RED
        print(f"  {colour}{label:<26}{RESET}  {b(str(val)):>4}   {dim(desc)}")

    print()
    print(f"  {'Precision':<26}  {fmt(ev.precision)}  {bar(ev.precision)}")
    print(f"  {dim('  TP / (TP + FP)')}")
    print(f"  {dim('  Of all detected headings, what % were correct?')}\n")

    print(f"  {'Recall':<26}  {fmt(ev.recall)}  {bar(ev.recall)}")
    print(f"  {dim('  TP / (TP + FN)')}")
    print(f"  {dim('  Of all true headings, what % were found?')}\n")

    print(f"  {'F1 Score':<26}  {fmt(ev.f1)}  {bar(ev.f1)}")
    print(f"  {dim('  Harmonic mean of Precision and Recall')}\n")

    if ev.level_total > 0:
        print(f"  {'Level Accuracy':<26}  {fmt(ev.level_accuracy)}  {bar(ev.level_accuracy)}")
        print(f"  {dim(f'  {ev.level_correct}/{ev.level_total} headings assigned the correct H-level')}\n")
    else:
        print(f"  {dim('Level Accuracy: not evaluated (no level info in GROUND_TRUTH)')}\n")

    # Grade
    f1 = ev.f1
    if   f1 >= 0.90: grade = g("Excellent (A)")
    elif f1 >= 0.75: grade = g("Good (B)")
    elif f1 >= 0.60: grade = y("Acceptable (C)")
    elif f1 >= 0.40: grade = y("Needs tuning (D)")
    else:            grade = r("Poor (F) — check threshold")

    print(f"  {'Overall Grade':<26}  {grade}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  CSV-based evaluation (fill in the 'correct' column after --csv export)
# ══════════════════════════════════════════════════════════════════════════════

def eval_from_csv(csv_path: str) -> None:
    """
    Read a CSV previously exported with --csv, where you filled in
    the 'correct' column (YES / NO), and recompute Precision/Recall/F1.
    """
    if not csv_path or not __import__("os").path.exists(csv_path):
        print(r(f"\n  CSV file not found: {csv_path}"))
        sys.exit(1)

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    tp = [r for r in rows if r.get("correct","").strip().upper() == "YES"]
    fp = [r for r in rows if r.get("correct","").strip().upper() == "NO"]
    unlabelled = [r for r in rows if r.get("correct","").strip() == ""]

    if unlabelled:
        print(y(f"\n  ⚠  {len(unlabelled)} rows have no 'correct' label yet."))
        print(  f"     Fill in YES or NO in the CSV, then re-run.\n")

    ev = EvalResult(
        tp=[r["text"] for r in tp],
        fp=[r["text"] for r in fp],
        fn=[],   # FN not available without ground truth list
    )
    _print_metrics(ev)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test heading extraction accuracy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visual inspection (any file, no labels needed)
  .venv/bin/python test_heading_accuracy.py doc-1.pdf

  # Visual inspection + export CSV for manual labelling
  .venv/bin/python test_heading_accuracy.py doc-1.pdf --csv detections.csv

  # Ground truth evaluation (edit GROUND_TRUTH dict first)
  .venv/bin/python test_heading_accuracy.py doc-1.pdf --eval

  # Evaluate from a manually labelled CSV
  .venv/bin/python test_heading_accuracy.py doc-1.pdf --eval-csv detections.csv
        """,
    )
    parser.add_argument("file", help="Path to PDF or DOCX file")
    parser.add_argument("--eval",     action="store_true",
                        help="Run ground truth evaluation (edit GROUND_TRUTH dict first)")
    parser.add_argument("--csv",      metavar="FILE",
                        help="Export detections to CSV for manual labelling")
    parser.add_argument("--eval-csv", metavar="FILE",
                        help="Evaluate from a manually labelled CSV")

    args = parser.parse_args()

    if args.eval_csv:
        eval_from_csv(args.eval_csv)
    elif args.eval:
        ground_truth_eval(args.file)
    else:
        visual_inspection(args.file, export_csv=args.csv)
