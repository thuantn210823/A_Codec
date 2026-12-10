"""Diarization hypotheses -> Audacity label files, with speaker labels aligned across hypotheses.

Each hypothesis is a folder (scanned recursively) or a single file:
  *.rttm   (one or many recordings per file; duplicated lines, e.g. per-file RTTMs + all.rttm in
            the same folder, are read once)
  *.json   (as written by vibevoice_diar_infer*.py: {"uri", "segments": [{speaker, start, end}]});
           used only if the folder has no RTTM
Recordings are matched across hypotheses by RTTM uri (JSON: "uri", else the file name).

Speaker alignment (per recording; nothing is merged, every speaker keeps its own label)
  anchor  = the reference (--ref) if it has the recording, else the first hypothesis that has it.
            Reference speakers keep their names; first-hypothesis speakers become S1, S2, ... by onset.
  others  = Hungarian matching (max overlap in seconds, one-to-one) of each hypothesis' speakers
            to the label pool. A speaker matched with overlap > --min_overlap takes that label;
            every other speaker (a redundant / split / false speaker) gets a NEW label X1, X2, ...
            which joins the pool, so the same extra speaker in a later hypothesis gets the same X.
            Two speakers of one hypothesis never share a label.

Output (one folder per recording; File > Import > Labels... in Audacity, several files at once)
  <out_dir>/<uri>/ref.txt                      reference (if given)
  <out_dir>/<uri>/<hyp>.txt                    one label track per hypothesis
  <out_dir>/<uri>/<hyp>__<label>.txt           --split_speakers: one track per speaker instead
  <out_dir>/mapping.tsv                        uri, hypothesis, original speaker -> label, overlap
Label line: start <TAB> end <TAB> label   (seconds; overlapping labels are fine in Audacity)

Usage
    python diar_to_audacity.py out_offline/ out_sortformer/ out_stb/ --ref refs/ --out_dir labels/
    python diar_to_audacity.py offline=out_a/all.rttm stb=out_b/ --uri ES2004a --split_speakers
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

RES = 100                                    # frames per second for overlap computation (10 ms)

Segs = Dict[str, Dict[str, List[Tuple[float, float]]]]      # uri -> speaker -> [(start, end)]


# ============================================================
# Reading
# ============================================================
def _add(out, seen, uri: str, spk: str, start: float, end: float):
    key = (uri, spk, round(start, 3), round(end, 3))
    if end > start and key not in seen:
        seen.add(key)
        out[uri][spk].append((start, end))


def _read_rttm(path: Path, out, seen):
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                start = float(p[3])
                _add(out, seen, p[1], p[7], start, start + float(p[4]))


def _read_json(path: Path, out, seen):
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict) or "segments" not in d:
        return
    uri = d.get("uri", path.stem)
    for s in d["segments"]:
        _add(out, seen, uri, str(s["speaker"]), float(s["start"]), float(s["end"]))


def load(path: Path) -> Segs:
    out: Dict = defaultdict(lambda: defaultdict(list))
    seen: set = set()
    if path.is_dir():
        files = sorted(path.rglob("*.rttm")) or sorted(path.rglob("*.json"))
        if not files:
            print(f"warning: no .rttm / .json in {path}")
    elif path.is_file():
        files = [path]
    else:
        sys.exit(f"not found: {path}")
    for f in files:
        if f.suffix.lower() == ".rttm":
            _read_rttm(f, out, seen)
        elif f.suffix.lower() == ".json":
            _read_json(f, out, seen)
        else:
            print(f"warning: {f}: not .rttm / .json, skipped")
    return {u: {s: sorted(v) for s, v in d.items()} for u, d in out.items()}


# ============================================================
# Alignment
# ============================================================
def activity(spk_segs: Dict[str, List[Tuple[float, float]]], T: int) -> Tuple[List[str], np.ndarray]:
    """Speakers sorted by onset + their activity (S, T) on the RES grid."""
    names = sorted(spk_segs, key=lambda s: (spk_segs[s][0][0], s))
    act = np.zeros((len(names), T), np.float32)
    for i, s in enumerate(names):
        for a, b in spk_segs[s]:
            act[i, int(round(a * RES)):int(round(b * RES))] = 1.0
    return names, act


def match(pool_act: np.ndarray, act: np.ndarray, min_overlap: float) -> Dict[int, Tuple[int, float]]:
    """One-to-one max-overlap matching: hyp speaker j -> (pool index i, overlap s)."""
    from scipy.optimize import linear_sum_assignment
    if len(pool_act) == 0 or len(act) == 0:
        return {}
    ov = pool_act @ act.T / RES                                   # (P, H) seconds
    rows, cols = linear_sum_assignment(-ov)
    return {int(j): (int(i), float(ov[i, j])) for i, j in zip(rows, cols) if ov[i, j] > min_overlap}


# ============================================================
# Writing
# ============================================================
def _safe(name: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", name)


def write_labels(path: Path, items: List[Tuple[float, float, str]]):
    with open(path, "w") as f:
        for a, b, lab in sorted(items):
            f.write(f"{a:.6f}\t{b:.6f}\t{lab}\n")


def write_track(dst: Path, name: str, segs: Dict[str, List[Tuple[float, float]]],
                labels: Dict[str, str], split: bool, show_orig: bool) -> int:
    def text(s):
        return f"{labels[s]} ({s})" if show_orig and labels[s] != s else labels[s]
    if split:
        for s, ss in segs.items():
            write_labels(dst / f"{_safe(name)}__{_safe(labels[s])}.txt", [(a, b, text(s)) for a, b in ss])
        return len(segs)
    write_labels(dst / f"{_safe(name)}.txt", [(a, b, text(s)) for s, ss in segs.items() for a, b in ss])
    return 1


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hyps", nargs="+", help="hypothesis folders / files; NAME=PATH sets the track name "
                                            "(default: folder or file name). Order matters: see anchor")
    ap.add_argument("--ref", default=None, help="reference RTTM folder / file: anchor of the labels")
    ap.add_argument("--out_dir", default="audacity_labels")
    ap.add_argument("--uri", nargs="*", default=None, help="only these recordings")
    ap.add_argument("--min_overlap", type=float, default=0.0,
                    help="seconds of overlap needed to share a label (else a new X label)")
    ap.add_argument("--split_speakers", action="store_true", help="one label file (track) per speaker")
    ap.add_argument("--show_orig", action="store_true", help="label text 'S1 (spk3)': keep original name")
    args = ap.parse_args()

    hyps: List[Tuple[str, Segs]] = []
    used = set()
    for h in args.hyps:
        name, _, p = h.partition("=") if "=" in h and not Path(h).exists() else ("", "", h)
        path = Path(p)
        name = name or (path.name if path.is_dir() else path.stem)
        base, k = name, 2
        while name in used:                                # e.g. two folders both called "out"
            name, k = f"{base}{k}", k + 1
        used.add(name)
        hyps.append((name, load(path)))
        print(f"{name}: {path} ({len(hyps[-1][1])} recordings)")
    ref = load(Path(args.ref)) if args.ref else {}
    if args.ref:
        print(f"ref: {args.ref} ({len(ref)} recordings)")

    uris = sorted({u for _, h in hyps for u in h})
    if args.uri is not None:
        uris = [u for u in uris if u in set(args.uri)]
    if not uris:
        sys.exit("no recordings to write")
    out_dir = Path(args.out_dir)
    rows = ["uri\thypothesis\tspeaker\tlabel\tstatus\toverlap_s\tspeech_s"]

    for uri in uris:
        dst = out_dir / _safe(uri)
        dst.mkdir(parents=True, exist_ok=True)
        all_segs = [h[uri] for _, h in hyps if uri in h] + ([ref[uri]] if uri in ref else [])
        T = int(np.ceil(max(b for d in all_segs for ss in d.values() for _, b in ss) * RES)) + 1
        pool_names: List[str] = []
        pool_act = np.zeros((0, T), np.float32)
        n_tracks, n_extra, summary = 0, 0, []

        if uri in ref:                                     # anchor: the reference
            pool_names, pool_act = activity(ref[uri], T)
            n_tracks += write_track(dst, "ref", ref[uri], {s: s for s in pool_names},
                                    args.split_speakers, False)
            summary.append(f"ref {len(pool_names)} spk")

        for name, h in hyps:
            if uri not in h:
                continue
            names, act = activity(h[uri], T)
            speech = act.sum(1) / RES
            labels: Dict[str, str] = {}
            if len(pool_names) == 0:                       # anchor: the first hypothesis
                for j, s in enumerate(names):
                    labels[s] = f"S{j + 1}"
                    rows.append(f"{uri}\t{name}\t{s}\t{labels[s]}\tanchor\t\t{speech[j]:.2f}")
                pool_names, pool_act = [labels[s] for s in names], act
                summary.append(f"{name} {len(names)} spk (anchor)")
            else:
                m = match(pool_act, act, args.min_overlap)
                new = []
                for j, s in enumerate(names):              # onset order -> X numbering by onset
                    if j in m:
                        i, ov = m[j]
                        labels[s] = pool_names[i]
                        rows.append(f"{uri}\t{name}\t{s}\t{labels[s]}\tmatched\t{ov:.2f}\t{speech[j]:.2f}")
                    else:
                        n_extra += 1
                        labels[s] = f"X{n_extra}"
                        new.append(j)
                        rows.append(f"{uri}\t{name}\t{s}\t{labels[s]}\tnew\t0.00\t{speech[j]:.2f}")
                if new:                                    # extras join the pool for later hypotheses
                    pool_names += [labels[names[j]] for j in new]
                    pool_act = np.concatenate([pool_act, act[new]])
                summary.append(f"{name} {len(names)} spk ({len(names) - len(new)} matched, {len(new)} new)")
            n_tracks += write_track(dst, name, h[uri], labels, args.split_speakers, args.show_orig)
        print(f"{uri}: {n_tracks} label files | " + " | ".join(summary))

    with open(out_dir / "mapping.tsv", "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"label files in {out_dir}/<uri>/ (Audacity: File > Import > Labels...); mapping in {out_dir / 'mapping.tsv'}")
