"""SpeechLM diarization baseline: a re-implementation of

    J. Li, J. Tian, S. Watanabe, "Speech Language Models for Full-Meeting Speaker Diarization:
    Capabilities and Limitations", arXiv:2609.23114 (2026)

in its best setting: event-based output, single-stream organization, SAD -> OD -> SD chain,
VBx-style speaker linking across windows. Self-contained (PyTorch Lightning + HF transformers);
no ESPnet install needed, but the model follows ESPnet-SpeechLM's `ar_delay` core LM.

  input   30 s window -> 9 token streams per frame: 8 EnCodec codebooks (24 kHz model, 6 kbps,
          75 frames/s; ESPnet speechlm.sh default codec) + 1 WavLM Base+ k-means stream (the paper
          uses XEUS, which needs ESPnet to load; WavLM is trained on noisy and overlapped speech). The 9 tokens of a frame are embedded with one
          shared table and summed; the streams are delay-interleaved (stream q shifted q steps).
  model   decoder-only HF LM (default SmolLM2-1.7B: the paper's 1.7B size, 8k context, ESPnet-supported
          backbone), full fine-tuning. Text embeddings are replaced by the speech/task vocabulary;
          the output head is tied to it (ESPnet share_emb).
  output  one stream (the other 8 are padding):
            <start_sad> (<speech> <bot> <t0> <t1> <eot>)* <end_sad>
            <start_od>  (<overlap> <bot> <t0> <t1> <eot>)* <end_od>
            <start_sd>  (<spkN> <bot> <t0> <t1> <eot>)* <end_sd>
          timestamps <0.0> .. <30.0> (0.1 s), <spk1>..<spk5> by first appearance in the window
          (SPK_ID_SCOPE; the paper numbers speakers over the whole recording: "recording");
          an empty block is <sil> <bot> <0.0> <dur> <eot>.
  train   teacher-forced CE on the output tokens; AdamW (wd 1e-6), 4k warm-up, grad clip 1.0,
          time masking; the 3 best checkpoints by dev token accuracy are averaged.
          Stages: "sim" (simulated conversations, 25 epochs, lr 3e-4) -> "adapt" (real meetings,
          3 epochs, lr 2e-4 joint / 1e-4 single dataset), or "direct" (real only, 10 epochs).
  infer   non-overlapping 30 s windows, greedy decoding until <end_sd>, parse the SD tuples,
          cross-check with SAD, 11-frame median filter (0.1 s grid), then link the local speakers
          across windows with speaker embeddings + clustering (ReDimNet2 + AHC, the numpy port of
          pyannote used by vibevoice_diar_infer_vc_redimnet.py; the paper uses VBx + WeSpeaker),
          or "raw" (decoded ids used as they are).

Not specified in the paper (choices made here, all in the config block): SSL model / layer /
k-means size, label tokens for SAD/OD tuples, empty-block encoding, scheduler after warm-up
(ESPnet warmuplr), batch size, time-mask sizes, loss weights (1.0), median-filter grid.

Usage (settings are constants in the config block)
    python speechlm_diar_baseline.py train    --stage sim                 # then --stage adapt (or: --stage direct)
        `train` first prepares whatever is missing: k-means (KMEANS_SPLITS, default the stage's train
        splits), vocab.json, tokens of the stage's train AND dev splits (one process per GPU,
        resumable), then trains. --prepare_only stops after the data; --no_prepare skips the check.
    optional, the preparation steps on their own:
    python speechlm_diar_baseline.py kmeans   --splits ami_train          # fit SSL (WavLM) k-means
    python speechlm_diar_baseline.py tokenize --splits sim_train sim_dev ami_train ami_dev ...
        (N GPUs: run N processes with --shard 0/N .. --shard N-1/N, same --splits)
    python speechlm_diar_baseline.py infer    --manifest ami_test.jsonl --out_dir out_ami/
    python speechlm_diar_baseline.py infer    meeting.wav --out_dir out/ --linking raw

Needs: torch, torchaudio, pytorch_lightning, transformers, lhotse (data / manifests), scipy,
scikit-learn (k-means), the redimnet2 repo + checkpoint (AHC linking).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# OpenBLAS with one thread per core overflows its memory-region table on many-core machines
# ("BLAS: Bad memory unallocation" / "double free or corruption" in the k-means updates).
# Must be set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000                    # all audio is brought to 16 kHz first (EnCodec gets 16k -> 24k)
FPS = 100                              # frame rate of activity / RTTM handling (10 ms)
CODEC_RATE = 24000
N_CODEC, CODEC_SIZE = 8, 1024          # EnCodec 24 kHz @ 6 kbps: 8 codebooks of 1024, 75 frames/s
N_STREAMS = N_CODEC + 1                # + 1 SSL stream
MAX_SPK = 5                            # <spk1>..<spk5> (paper)
TIME_RES = 0.1                         # timestamp resolution (s)
MAX_WIN = 30.0                         # timestamp tokens cover one 30 s window
TASK_NAMES = ("sad", "od", "sd")


# ============================================================
# Vocabulary (one table for speech tokens, task markers and output tokens)
# ============================================================
def time_token(bins: int) -> str:
    return f"<{bins * TIME_RES:.1f}>"


class Vocab:
    """[task / modality tokens][output tokens][codec q0..q7 x 1024][ssl x K]. Saved next to the
    tokens (vocab.json) so training and inference use exactly the same ids."""

    def __init__(self, n_ssl: int, chain: Tuple[str, ...]):
        self.n_ssl, self.chain = int(n_ssl), tuple(chain)
        task = f"<{'_'.join(self.chain)}_task>"
        special = [task, "<features>", "<tokenizer>"]
        markers = [f"<{x}_{t}>" for t in TASK_NAMES for x in ("start", "end")]
        labels = ["<bot>", "<eot>", "<sil>", "<speech>", "<overlap>"] + [f"<spk{k + 1}>" for k in range(MAX_SPK)]
        times = [time_token(b) for b in range(int(round(MAX_WIN / TIME_RES)) + 1)]
        self.tokens = special + markers + labels + times
        self.out_lo, self.out_hi = len(special), len(self.tokens)          # output vocabulary
        self.marker_ids = set(range(len(special), len(special) + len(markers)))
        self.codec_off = len(self.tokens)
        self.tokens += [f"<c{q}_{i}>" for q in range(N_CODEC) for i in range(CODEC_SIZE)]
        self.ssl_off = len(self.tokens)
        self.tokens += [f"<ssl_{i}>" for i in range(self.n_ssl)]
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.task = self.idx[task]
        self.end_id = self.idx[f"<end_{self.chain[-1]}>"]                  # decoding stops here
        self.stream_off = np.array([self.codec_off + q * CODEC_SIZE for q in range(N_CODEC)] + [self.ssl_off],
                                   np.int64)

    def __len__(self):
        return len(self.tokens)

    def save(self, path: Path):
        json.dump({"n_ssl": self.n_ssl, "chain": list(self.chain), "size": len(self)}, open(path, "w"))

    @staticmethod
    def load(path: Path) -> "Vocab":
        d = json.load(open(path))
        v = Vocab(d["n_ssl"], tuple(d["chain"]))
        assert len(v) == d["size"], "vocab.json does not match this script's vocabulary layout"
        return v


# ============================================================
# Targets: event tuples, single-stream, coarse-to-fine chain
# ============================================================
def window_targets(segs: List[Tuple[int, float, float]], dur: float, V: Vocab) -> List[int]:
    """segs: [(speaker index 0..4, start s, end s)] relative to the window -> output token ids."""
    nb = max(1, int(round(dur / TIME_RES)))
    grid = np.zeros((MAX_SPK, nb), bool)
    for k, a, b in segs:
        grid[k, max(0, int(round(a / TIME_RES))):min(nb, int(round(b / TIME_RES)))] = True
    events = {"sd": [(a, f"<spk{k + 1}>", b) for k in range(MAX_SPK) for a, b in _runs(grid[k])],
              "sad": [(a, "<speech>", b) for a, b in _runs(grid.any(0))],
              "od": [(a, "<overlap>", b) for a, b in _runs(grid.sum(0) >= 2)]}
    toks: List[str] = []
    for task in V.chain:
        ev = sorted(events[task]) or [(0, "<sil>", nb)]                   # by start, then label
        toks.append(f"<start_{task}>")
        for a, lab, b in ev:
            toks += [lab, "<bot>", time_token(a), time_token(b), "<eot>"]
        toks.append(f"<end_{task}>")
    return [V.idx[t] for t in toks]


def parse_events(ids: List[int], V: Vocab, task: str, dur: float) -> List[Tuple[str, float, float]]:
    """Generated ids -> [(label, start s, end s)] of one task block (paper IV-B: tuples parsed,
    malformed ones skipped, times beyond the window truncated)."""
    toks = [V.tokens[i] for i in ids]
    s, e = f"<start_{task}>", f"<end_{task}>"
    if s not in toks:
        return []
    i = toks.index(s) + 1
    j = toks.index(e, i) if e in toks[i:] else len(toks)
    seq, out, p = toks[i:j], [], 0

    def is_t(t):
        return t.startswith("<") and t.endswith(">") and t[1:-1].replace(".", "", 1).isdigit()

    while p + 5 <= len(seq):
        lab, bot, t0, t1, eot = seq[p:p + 5]
        if bot == "<bot>" and eot == "<eot>" and is_t(t0) and is_t(t1) and not is_t(lab):
            a, b = float(t0[1:-1]), min(float(t1[1:-1]), dur)
            if b > a:
                out.append((lab, a, b))
            p += 5
        else:
            p += 1                                                          # resynchronise
    return out


# ============================================================
# Sequence layout (ESPnet-SpeechLM, ar_delay): [task][<features>][delayed 9-stream audio][<tokenizer>][targets]
# ============================================================
def build_prefix(tok: np.ndarray, V: Vocab) -> np.ndarray:
    """tok (n, 9) raw codebook / cluster ids (-1 = masked) -> (n + 8 + 3, 9) vocab ids, -1 = padding."""
    n = len(tok)
    seq = np.full((n + N_STREAMS - 1 + 3, N_STREAMS), -1, np.int64)
    seq[0, 0] = V.task
    seq[1, 0] = V.idx["<features>"]
    t = tok.astype(np.int64)
    vid = np.where(t >= 0, t + V.stream_off[None, :], -1)
    for q in range(N_STREAMS):                                              # delay: stream q shifted q steps
        seq[2 + q:2 + q + n, q] = vid[:, q]
    seq[-1, 0] = V.idx["<tokenizer>"]
    return seq


def build_sequence(tok: np.ndarray, tgt: List[int], V: Vocab) -> Tuple[np.ndarray, int]:
    prefix = build_prefix(tok, V)
    rows = np.full((len(tgt), N_STREAMS), -1, np.int64)
    rows[:, 0] = tgt                                                        # single stream
    return np.concatenate([prefix, rows]), len(prefix)


# ============================================================
# Audio tokenizer: EnCodec 24 kHz (8 x 1024 @ 75 Hz) + SSL (WavLM) k-means (one stream, mapped to 75 Hz)
# ============================================================
class AudioTokenizer:
    def __init__(self, encodec_tag: str, ssl_tag: str, ssl_layer: int, kmeans_path: Optional[str],
                 device: str, bandwidth: float = 6.0):
        from transformers import AutoFeatureExtractor, AutoModel, EncodecModel
        self.device = device
        self.codec = EncodecModel.from_pretrained(encodec_tag).eval().to(device)
        self.ssl = AutoModel.from_pretrained(ssl_tag).eval().to(device)      # WavLM / HuBERT / wav2vec2 family
        self.fe = AutoFeatureExtractor.from_pretrained(ssl_tag)
        self.layer, self.bandwidth = ssl_layer, bandwidth
        self.centroids = None
        if kmeans_path:
            self.centroids = torch.from_numpy(np.load(kmeans_path)).float().to(device)

    @torch.inference_mode()
    def ssl_features(self, wav16) -> torch.Tensor:
        """One wav -> (T50, D); a list of equal-length wavs -> (B, T50, D)."""
        x = self.fe(wav16, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(self.device)
        h = self.ssl(x, output_hidden_states=True).hidden_states[self.layer].float()
        return h if isinstance(wav16, list) else h[0]

    @torch.inference_mode()
    def batch(self, wavs: List[np.ndarray]) -> List[np.ndarray]:
        """Equal-length 16 kHz mono wavs -> per wav (frames at 75 Hz, 9) int16: 8 EnCodec codes + 1 SSL
        cluster. Every wav is encoded independently (no padding), so batching does not change the tokens."""
        import torchaudio
        wavs = [np.asarray(w, np.float32) for w in wavs]
        if len({len(w) for w in wavs}) != 1:
            raise ValueError("AudioTokenizer.batch needs equal-length wavs")
        x = torch.from_numpy(np.stack(wavs)).to(self.device)                # (B, T)
        x24 = torchaudio.functional.resample(x, SAMPLE_RATE, CODEC_RATE)
        codes = self.codec.encode(x24[:, None], bandwidth=self.bandwidth).audio_codes
        codes = codes.reshape(-1, *codes.shape[-3:])[0]                     # (chunks, B, 8, n) or (B, 8, n) -> (B, 8, n)
        if codes.shape[1] != N_CODEC:
            raise ValueError(f"EnCodec returned {codes.shape[1]} codebooks, expected {N_CODEC} (bandwidth)")
        n = codes.shape[2]
        h = self.ssl_features(wavs)                                         # (B, T50, D)
        ssl = torch.cdist(h, self.centroids[None]).argmin(-1)               # (B, T50)
        rate = h.shape[1] / max(n, 1)
        idx = torch.clamp((torch.arange(n, device=self.device) * rate).long(), max=h.shape[1] - 1)
        out = torch.cat([codes.transpose(1, 2), ssl[:, idx, None]], 2)      # (B, n, 9)
        return list(out.short().cpu().numpy())

    def __call__(self, wav16: np.ndarray) -> np.ndarray:
        """16 kHz mono -> (frames at 75 Hz, 9) int16."""
        return self.batch([wav16])[0]


# ============================================================
# Data: lhotse sessions -> 30 s windows (train: 10 s stride; eval: non-overlapping)
# ============================================================
def load_cut_audio(cut, mono: str = "ch0") -> np.ndarray:
    """Cut -> 16 kHz mono float32; reads only the first channel when possible (low RAM)."""
    import torchaudio
    rec = getattr(cut, "recording", None)
    ch = getattr(cut, "channel", None)
    if mono == "ch0" and rec is not None and ch is not None and not getattr(rec, "transforms", None):
        a = rec.load_audio(channels=ch[0] if isinstance(ch, list) else ch, offset=cut.start, duration=cut.duration)
    else:
        a = cut.load_audio()
    a = to_mono(a, mono)
    sr = int(cut.sampling_rate)
    if sr != SAMPLE_RATE:
        a = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(a)), sr, SAMPLE_RATE).numpy()
    return np.ascontiguousarray(a, np.float32)


def session_windows(cut, win: float, step: float, min_dur: float, scope: str) -> Tuple[List[Dict], int]:
    """Windows of one session with speaker segments relative to the window. scope "recording":
    speaker ids by first appearance in the whole recording; windows with a speaker beyond the
    first MAX_SPK are dropped (paper). scope "window": ids by first appearance in the window."""
    dur = float(cut.duration)
    sups = [(str(s.speaker), max(0.0, float(s.start)), min(dur, float(s.end))) for s in cut.supervisions]
    sups = [x for x in sups if x[2] > x[1]]
    first: Dict[str, float] = {}
    for spk, a, _ in sups:
        first[spk] = min(first.get(spk, a), a)
    rank = {s: i for i, s in enumerate(sorted(first, key=lambda s: (first[s], s)))}
    out, dropped = [], 0
    s0 = 0.0
    while s0 < dur - min_dur + 1e-6 or (s0 == 0.0 and dur > 0):
        d = min(win, dur - s0)
        segs = [(spk, max(a, s0) - s0, min(b, s0 + d) - s0) for spk, a, b in sups if b > s0 and a < s0 + d]
        segs = [x for x in segs if x[2] > x[1]]
        if scope == "window":
            loc: Dict[str, float] = {}
            for spk, a, _ in segs:
                loc[spk] = min(loc.get(spk, a), a)
            ids = {s: i for i, s in enumerate(sorted(loc, key=lambda s: (loc[s], s)))}
        else:
            ids = rank
        if any(ids[spk] >= MAX_SPK for spk, _, _ in segs):
            dropped += 1
        else:
            out.append(dict(start=round(s0, 3), dur=round(d, 3), segs=[(ids[spk], a, b) for spk, a, b in segs]))
        if s0 + d >= dur - 1e-6:
            break
        s0 += step
    return out, dropped


def load_cuts(manifests: List[str], audio_root: Optional[str]):
    from lhotse import CutSet
    cuts = []
    for p in manifests:
        cs = CutSet.from_file(p)
        if audio_root:
            cs = cs.with_recording_path_prefix(Path(audio_root))
        cuts.extend(cs)
    return cuts


def fit_kmeans(splits: Dict[str, Dict], names: List[str], cfg: Dict):
    """MiniBatchKMeans on SSL (WavLM) features of random windows (streamed, low memory)."""
    from sklearn.cluster import MiniBatchKMeans
    tz = AudioTokenizer(cfg["ENCODEC_TAG"], cfg["SSL_TAG"], cfg["SSL_LAYER"], None, cfg["DEVICE"])
    cuts = [c for n in names for c in load_cuts(splits[n]["manifests"], cfg["AUDIO_ROOT"])]
    random.Random(0).shuffle(cuts)
    km = MiniBatchKMeans(n_clusters=cfg["N_SSL"], batch_size=10000, random_state=0, n_init=3)
    buf, total, need = [], 0.0, cfg["KMEANS_HOURS"] * 3600
    for c in cuts:
        a = load_cut_audio(c, cfg["MONO"])
        for s0 in range(0, max(1, len(a) - SAMPLE_RATE), int(MAX_WIN * SAMPLE_RATE) * 4):   # every 4th window
            x = a[s0:s0 + int(MAX_WIN * SAMPLE_RATE)]
            if len(x) < SAMPLE_RATE:
                continue
            buf.append(tz.ssl_features(x)[::2].cpu().numpy())               # every 2nd frame
            total += len(x) / SAMPLE_RATE
            if sum(len(b) for b in buf) >= max(50000, 3 * cfg["N_SSL"]):
                km.partial_fit(np.concatenate(buf))
                buf = []
                print(f"  k-means: {total / 3600:.1f} / {cfg['KMEANS_HOURS']} h")
            if total >= need:
                break
        if total >= need:
            break
    if buf and sum(len(b) for b in buf) >= cfg["N_SSL"]:
        km.partial_fit(np.concatenate(buf))
    Path(cfg["KMEANS_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(cfg["KMEANS_PATH"], km.cluster_centers_.astype(np.float32))
    print(f"k-means ({cfg['N_SSL']} clusters, {total / 3600:.1f} h) -> {cfg['KMEANS_PATH']}")


def shard_files(d: Path, shard: Tuple[int, int]) -> Tuple[Path, Path]:
    """(index, tokens) file pair of one shard; one process: index.jsonl / tokens.bin."""
    k, n = shard
    sfx = "" if n == 1 else f".s{k}"
    return d / f"index{sfx}.jsonl", d / f"tokens{sfx}.bin"


def split_files(d: Path) -> List[Tuple[Path, Path]]:
    """All (index, tokens) pairs of a tokenized split (one per shard)."""
    return [(p, d / p.name.replace("index", "tokens", 1).replace(".jsonl", ".bin"))
            for p in sorted(d.glob("index*.jsonl"))]


def tokenize_split(name: str, spec: Dict, cfg: Dict, V: Vocab, tz: AudioTokenizer,
                   shard: Tuple[int, int] = (0, 1)):
    """Windows of one split -> <TOK_ROOT>/<name>/tokens[.sK].bin (int16, (frames, 9)) + index[.sK].jsonl
    (one line per window: offset, length, target ids). Resumable per session. Sessions are split
    round-robin over N shards (one process / GPU each); training reads every shard's files.
    Full-length windows are encoded TOK_BATCH at a time; the next session's audio loads meanwhile."""
    from concurrent.futures import ThreadPoolExecutor
    d = Path(cfg["TOK_ROOT"]) / name
    d.mkdir(parents=True, exist_ok=True)
    idx_p, bin_p = shard_files(d, shard)
    if idx_p.exists():                                                     # killed while writing the index:
        raw = open(idx_p).read()                                           # drop the cut-off session, redo it
        rows = raw.splitlines()
        try:
            if rows:
                json.loads(rows[-1])
            ok = raw == "" or raw.endswith("\n")
        except json.JSONDecodeError:
            ok = False
        if not ok:
            last = json.loads(rows[-2])["rec"] if len(rows) > 1 else None
            rows = [l for l in rows[:-1] if json.loads(l)["rec"] != last]
            with open(idx_p, "w") as f:
                f.write("".join(l + "\n" for l in rows))
            print(f"[{name}] {idx_p.name}: incomplete last session dropped (it is tokenized again)")
    done, off = set(), 0
    for ip, _ in split_files(d):                                           # sessions done by any shard
        for l in open(ip):
            r = json.loads(l)
            done.add(r["rec"])
            if ip == idx_p:
                off = max(off, r["off"] + r["n"])
    if bin_p.exists():                                                     # drop a half-written session
        with open(bin_p, "r+b") as f:
            f.truncate(off * N_STREAMS * 2)
    train = spec["mode"] == "train"
    step = cfg["TRAIN_STEP"] if train else MAX_WIN
    cuts = load_cuts(spec["manifests"], cfg["AUDIO_ROOT"])[shard[0]::shard[1]]
    todo, n_drop = [], 0
    for c in cuts:
        if c.id in done:
            continue
        wins, dropped = session_windows(c, MAX_WIN, step, cfg["MIN_WIN_SEC"], cfg["SPK_ID_SCOPE"])
        n_drop += dropped
        if wins:
            todo.append((c, wins))
    print(f"[{name}] shard {shard[0]}/{shard[1]}: {len(todo)} sessions to tokenize "
          f"({len(cuts) - len(todo)} done or empty)")
    bs = max(1, int(cfg["TOK_BATCH"]))
    n_win, t0, audio_sec = 0, time.time(), 0.0
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(load_cut_audio, todo[0][0], cfg["MONO"]) if todo else None
    with open(bin_p, "ab") as fb, open(idx_p, "a") as fi:
        for si, (c, wins) in enumerate(todo):
            audio = nxt.result()
            nxt = pool.submit(load_cut_audio, todo[si + 1][0], cfg["MONO"]) if si + 1 < len(todo) else None
            xs = []
            for w in wins:
                a = int(round(w["start"] * SAMPLE_RATE))
                xs.append(audio[a:a + int(round(w["dur"] * SAMPLE_RATE))])
            keep = [i for i, x in enumerate(xs) if len(x) >= SAMPLE_RATE // 2]
            toks: Dict[int, np.ndarray] = {}
            by_len: Dict[int, List[int]] = {}
            for i in keep:
                by_len.setdefault(len(xs[i]), []).append(i)
            for ids in by_len.values():                                    # equal lengths -> one batch
                for b in range(0, len(ids), bs):
                    chunk = ids[b:b + bs]
                    for i, t in zip(chunk, tz.batch([xs[i] for i in chunk])):
                        toks[i] = t
            lines = []
            for i in keep:                                                 # write in window order
                w, tok = wins[i], toks[i]
                fb.write(tok.astype(np.int16).tobytes())
                lines.append(json.dumps({"id": f"{c.id}_{w['start']:.1f}", "rec": c.id, "start": w["start"],
                                         "dur": w["dur"], "off": off, "n": len(tok),
                                         "tgt": window_targets(w["segs"], w["dur"], V)}))
                off += len(tok)
            fb.flush()
            fi.write("".join(l + "\n" for l in lines))                     # index after the tokens
            fi.flush()
            n_win += len(lines)
            audio_sec += len(audio) / SAMPLE_RATE
            if (si + 1) % 10 == 0 or si + 1 == len(todo):
                el = time.time() - t0
                print(f"  [{name}] {si + 1}/{len(todo)} sessions, {n_win} windows, {el:.0f} s "
                      f"({audio_sec / max(el, 1e-6):.0f}x real time)")
    pool.shutdown()
    print(f"[{name}] {n_win} new windows, {n_drop} dropped (speaker beyond <spk{MAX_SPK}>) -> {d}")


class WindowSet(torch.utils.data.Dataset):
    def __init__(self, names: List[str], cfg: Dict, V: Vocab, train: bool):
        self.items, self.files = [], []
        for n in names:
            d = Path(cfg["TOK_ROOT"]) / n
            pairs = split_files(d)
            if not pairs:
                raise FileNotFoundError(f"{d}/index*.jsonl: run `tokenize --splits {n}` first")
            for ip, bp in pairs:                                            # one pair per tokenize shard
                fid = len(self.files)
                self.files.append(bp)
                for l in open(ip):
                    r = json.loads(l)
                    self.items.append((fid, r["off"], r["n"], r["tgt"]))
        self.V, self.train = V, train
        self.mask_n, self.mask_w = cfg["TIME_MASK_N"], cfg["TIME_MASK_FRAMES"]
        self._mm: Dict[int, np.memmap] = {}

    def __len__(self):
        return len(self.items)

    def _tokens(self, fid, off, n):
        if fid not in self._mm:                                             # opened in each worker
            self._mm[fid] = np.memmap(self.files[fid], dtype=np.int16, mode="r").reshape(-1, N_STREAMS)
        return np.array(self._mm[fid][off:off + n])

    def __getitem__(self, i):
        fid, off, n, tgt = self.items[i]
        tok = self._tokens(fid, off, n).astype(np.int64)
        if self.train and self.mask_n:                                      # SpecAugment-style time masking
            for _ in range(self.mask_n):
                w = random.randint(0, self.mask_w)
                a = random.randint(0, max(0, n - w))
                tok[a:a + w] = -1
        seq, n_prefix = build_sequence(tok, tgt, self.V)
        return torch.from_numpy(seq), n_prefix


def collate(batch):
    L = max(s.shape[0] for s, _ in batch)
    seq = torch.full((len(batch), L, N_STREAMS), -1, dtype=torch.long)
    att = torch.zeros(len(batch), L, dtype=torch.long)
    bi, pi = [], []
    for b, (s, n_prefix) in enumerate(batch):
        seq[b, :len(s)] = s
        att[b, :len(s)] = 1
        p = torch.arange(n_prefix - 1, len(s) - 1)                         # positions that predict a target
        bi.append(torch.full_like(p, b))
        pi.append(p)
    bi, pi = torch.cat(bi), torch.cat(pi)
    return dict(seq=seq, att=att, bi=bi, pi=pi, labels=seq[bi, pi + 1, 0])


# ============================================================
# Model: HF decoder-only LM over summed multi-stream embeddings, tied output head
# ============================================================
class SpeechLMDiar(nn.Module):
    def __init__(self, hf_tag: str, vocab_size: int, grad_ckpt: bool = True, attn: str = "sdpa",
                 pretrained: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if pretrained:
            self.lm = AutoModel.from_pretrained(hf_tag, attn_implementation=attn, torch_dtype=torch.float32)
        else:                                                               # structure only (weights loaded later)
            self.lm = AutoModel.from_config(AutoConfig.from_pretrained(hf_tag), attn_implementation=attn)
        d = self.lm.config.hidden_size
        dummy = nn.Embedding(1, d)                                          # text embeddings are not used
        dummy.weight.requires_grad_(False)
        self.lm.set_input_embeddings(dummy)
        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        if grad_ckpt:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def embed(self, seq: torch.Tensor) -> torch.Tensor:
        m = (seq >= 0).unsqueeze(-1)
        return (self.emb(seq.clamp(min=0)) * m).sum(2)                      # sum over the 9 streams

    def hidden(self, seq, att=None, past=None, use_cache=False):
        out = self.lm(inputs_embeds=self.embed(seq), attention_mask=att, past_key_values=past, use_cache=use_cache)
        return out.last_hidden_state, out.past_key_values

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.emb.weight.t()                                     # tied head (ESPnet share_emb)


def warmup_lr(step: int, warmup: int) -> float:
    """ESPnet WarmupLR: linear warm-up to the peak at `warmup` steps, then ~ 1/sqrt(step)."""
    s = step + 1
    return warmup ** 0.5 * min(s ** -0.5, s * warmup ** -1.5)


def average_checkpoints(paths: List[str], out: Path):
    """Average the model weights of Lightning checkpoints (paper: 3 best by dev token accuracy)."""
    avg = None
    for p in paths:
        sd = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[len("model."):]: v.float() for k, v in sd.items() if k.startswith("model.")}
        if avg is None:
            avg = sd
        else:
            for k in avg:
                avg[k] += sd[k]
    avg = {k: (v / len(paths)).to(torch.bfloat16) for k, v in avg.items()}
    torch.save(avg, out)
    print(f"averaged {len(paths)} checkpoints -> {out}")


def load_weights(model: SpeechLMDiar, path: str):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in sd:                                                  # a Lightning checkpoint
        sd = {k[len("model."):]: v for k, v in sd["state_dict"].items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    missing = [k for k in missing if "embed_tokens" not in k]
    if missing or unexpected:
        raise RuntimeError(f"weights {path}: missing {missing[:5]}, unexpected {unexpected[:5]}")


# ============================================================
# Inference: decode one window -> local speaker activity
# ============================================================
class SpeechLMEngine:
    """run_window(16 kHz audio) -> (MAX_SPK, frames at 100 fps): row k = decoded <spk{k+1}>.
    Same interface as DiarEngine, so the VC linking pipeline is reused unchanged."""
    n_spk = MAX_SPK

    def __init__(self, model: SpeechLMDiar, tokenizer: AudioTokenizer, V: Vocab, device: str,
                 max_new_tokens: int = 768, sad_check: bool = True, median: int = 11):
        self.m, self.tz, self.V, self.device = model, tokenizer, V, device
        self.max_new, self.sad_check, self.median = max_new_tokens, sad_check, median
        mask = torch.full((len(V),), float("-inf"))
        mask[V.out_lo:V.out_hi] = 0.0                                       # only output tokens
        self.mask = mask.to(device)
        self.stats = dict(windows=0, no_end=0, tokens=0)

    @torch.inference_mode()
    def decode(self, tok: np.ndarray) -> List[int]:
        seq = torch.from_numpy(build_prefix(tok, self.V))[None].to(self.device)
        h, past = self.m.hidden(seq, use_cache=True)
        out = []
        for _ in range(self.max_new):
            nxt = int((self.m.logits(h[:, -1]).float() + self.mask).argmax(-1))     # greedy
            out.append(nxt)
            if nxt == self.V.end_id:
                break
            row = torch.full((1, 1, N_STREAMS), -1, dtype=torch.long, device=self.device)
            row[0, 0, 0] = nxt
            h, past = self.m.hidden(row, past=past, use_cache=True)
        self.stats["windows"] += 1
        self.stats["tokens"] += len(out)
        self.stats["no_end"] += int(out[-1:] != [self.V.end_id])
        return out

    def run_window(self, audio: np.ndarray) -> np.ndarray:
        F_out = int(math.ceil(len(audio) * FPS / SAMPLE_RATE))
        nz = np.flatnonzero(audio)                                          # strip zero padding of the last window
        n = max(int(nz[-1]) + 1 if len(nz) else 0, SAMPLE_RATE)
        x = audio[:n]
        dur = len(x) / SAMPLE_RATE
        ids = self.decode(self.tz(x))
        self.last_ids = ids
        nb = max(1, int(round(dur / TIME_RES)))
        grid = np.zeros((MAX_SPK, nb), bool)
        for lab, a, b in parse_events(ids, self.V, "sd", dur):
            if lab.startswith("<spk"):
                grid[int(lab[4:-1]) - 1, int(round(a / TIME_RES)):int(round(b / TIME_RES))] = True
        if self.sad_check and "sad" in self.V.chain:                         # SD must agree with SAD
            sad = np.zeros(nb, bool)
            for lab, a, b in parse_events(ids, self.V, "sad", dur):
                if lab == "<speech>":
                    sad[int(round(a / TIME_RES)):int(round(b / TIME_RES))] = True
            if sad.any():
                grid &= sad[None]
        if self.median > 1:
            from scipy.ndimage import median_filter
            grid = median_filter(grid.astype(np.uint8), size=(1, self.median), mode="nearest").astype(bool)
        act = np.repeat(grid, int(round(TIME_RES * FPS)), axis=1).astype(np.float32)
        out = np.zeros((MAX_SPK, F_out), np.float32)
        out[:, :min(F_out, act.shape[1])] = act[:, :F_out]
        return out


class RawDiarizer:
    """No linking: non-overlapping windows, decoded speaker ids used as recording-level ids."""

    def __init__(self, engine: SpeechLMEngine, win: float = MAX_WIN):
        self.e, self.win = engine, int(round(win * SAMPLE_RATE))

    def __call__(self, audio, num_speakers=None, min_speakers=None, max_speakers=None, thresholds=None):
        T = max(1, math.ceil(len(audio) * FPS / SAMPLE_RATE))
        act = np.zeros((MAX_SPK, T), np.float32)
        n = 0
        for a in range(0, len(audio), self.win):
            p = self.e.run_window(audio[a:a + self.win])
            f = a * FPS // SAMPLE_RATE
            act[:, f:f + p.shape[1]] = p[:, :T - f]
            n += 1
        res = (act, {"windows": n})
        return {t: res for t in thresholds} if thresholds else res


# ============================================================
# Copied from vibevoice_diar_infer_vc_redimnet.py: audio I/O, ReDimNet2 embeddings, pyannote-style
# AHC linking (numpy/scipy), post-processing, RTTM, DER, file / manifest inputs
# ============================================================
def to_mono(audio, mode: str = "ch0") -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        return a
    return a[0] if mode == "ch0" else a.mean(0)


def load_audio(path: str, mono: str = "ch0") -> np.ndarray:
    """Any file -> mono float32 at 16 kHz (channel 0 by default, as in training)."""
    import soundfile as sf
    import torchaudio
    data, sr = sf.read(path, dtype="float32", always_2d=True)       # (N, C)
    audio = to_mono(data.T, mono)
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, SAMPLE_RATE).numpy()
    return audio.astype(np.float32)


class ReDimNet2Embedding:
    """ReDimNet2 from a local clone of the repo. Weights: a local release .pt (offline), else the
    release file is downloaded once by the repo's load_custom (torch hub cache)."""

    def __init__(self, repo_dir: str, ckpt: Optional[str], model_name: str, train_type: str, dataset: str,
                 device: str):
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        if ckpt and Path(ckpt).is_dir():                                    # folder of release files
            hits = sorted(Path(ckpt).glob(f"*-{train_type}.pt"))
            if len(hits) != 1:
                raise FileNotFoundError(f"expected one '*-{train_type}.pt' in {ckpt}, found {[h.name for h in hits]}")
            ckpt = str(hits[0])
        elif ckpt and not Path(ckpt).exists():
            raise FileNotFoundError(f"ReDimNet2 checkpoint not found: {ckpt}")
        if ckpt:
            from redimnet2.redimnet2 import ReDimNet2Wrap
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            model = ReDimNet2Wrap(**sd["model_config"])
            model.load_state_dict(sd["state_dict"])                          # strict
            src = ckpt
        else:
            from redimnet2 import load_custom
            model = load_custom(model_name, train_type=train_type, dataset=dataset)
            src = f"{model_name}-{dataset}-{train_type}.pt (release download)"
        self.model = model.eval().to(device)
        self.device = device
        self.dim = int(model.embed_dim)
        print(f"[vc] ReDimNet2 {src}: {self.dim}-dim embeddings")

    @torch.inference_mode()
    def __call__(self, wavs: List[np.ndarray]) -> np.ndarray:
        """List of 1-D 16 kHz waveforms (any lengths) -> (n, dim). One forward per waveform: the
        model has no length masking, so padding inside a batch would change the embedding."""
        out = [self.model(torch.from_numpy(np.ascontiguousarray(w, np.float32))[None].to(self.device))
               .float().cpu().numpy()[0] for w in wavs]
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


def aggregate(scores: np.ndarray, starts: np.ndarray, T: int, average: bool, missing: float = 0.0) -> np.ndarray:
    """Overlap-add (C, F, K) window scores onto (T, K) frames; NaN = no contribution
    (Inference.aggregate, no hamming / warm-up)."""
    C, F, K = scores.shape
    out = np.zeros((T, K), np.float64)
    cnt = np.zeros((T, K), np.float64)
    seen = np.zeros((T, K), bool)
    for c in range(C):
        a = int(starts[c])
        b = min(T, a + F)
        if b <= a:
            continue
        s = scores[c, :b - a]
        m = ~np.isnan(s)
        out[a:b] += np.where(m, s, 0.0)
        cnt[a:b] += m
        seen[a:b] |= m
    if average:
        out = out / np.maximum(cnt, 1e-12)
    out[~seen] = missing
    return out


def speaker_count(binary: np.ndarray, starts: np.ndarray, T: int) -> np.ndarray:
    """Instantaneous number of speakers per frame (mean over windows, rounded)."""
    return np.rint(aggregate(binary.sum(-1, keepdims=True).astype(np.float64), starts, T, True)[:, 0]).astype(np.int64)


def to_diarization(clustered: np.ndarray, starts: np.ndarray, count: np.ndarray) -> np.ndarray:
    """(C, F, K) clustered window activity + (T,) count -> (T, K') binary: per frame the `count`
    clusters with the largest summed activity."""
    T = len(count)
    act = aggregate(clustered, starts, T, average=False)
    need = int(count.max()) if T else 0
    if act.shape[1] < need:
        act = np.pad(act, ((0, 0), (0, need - act.shape[1])))
    rank = np.argsort(np.argsort(-act, axis=1, kind="stable"), axis=1, kind="stable")
    return (rank < count[:, None]).astype(np.float32)


def filter_embeddings(E: np.ndarray, binary: np.ndarray, min_clean_frames: int):
    """(window, speaker) pairs used to build the clusters: valid embedding and enough solo speech."""
    single = binary.sum(-1, keepdims=True) == 1
    n_clean = (binary * single).sum(1)                                      # (C, S)
    valid = ~np.isnan(E).any(-1)
    ci, si = np.where((n_clean >= min_clean_frames) & valid)
    return E[ci, si], ci, si


def set_num_clusters(n_emb: int, num_clusters=None, min_clusters=None, max_clusters=None):
    min_clusters = num_clusters or min_clusters or 1
    min_clusters = max(1, min(n_emb, min_clusters))
    max_clusters = num_clusters or max_clusters or n_emb
    max_clusters = max(1, min(n_emb, max_clusters))
    if min_clusters > max_clusters:
        raise ValueError(f"min_clusters ({min_clusters}) > max_clusters ({max_clusters})")
    if min_clusters == max_clusters:
        num_clusters = min_clusters
    return num_clusters, min_clusters, max_clusters


def ahc_cluster(X: np.ndarray, threshold: float, min_cluster_size: int, min_clusters: int, max_clusters: int,
                num_clusters: Optional[int] = None) -> np.ndarray:
    """pyannote AgglomerativeClustering.cluster with method="centroid", metric="cosine":
    centroid linkage on unit-normalised embeddings (euclidean d = sqrt(2 - 2 cos)), cut at
    `threshold`, clusters smaller than min_cluster_size merged into the closest large one;
    the dendrogram is searched for another cut if the count is outside [min, max]."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import cdist
    n = len(X)
    min_cluster_size = min(min_cluster_size, max(1, round(0.1 * n)))
    if n == 1:
        return np.zeros(1, np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        Xn = X / np.linalg.norm(X, axis=-1, keepdims=True)
    Z = linkage(Xn, method="centroid", metric="euclidean")
    clusters = fcluster(Z, threshold, criterion="distance") - 1
    uniq, counts = np.unique(clusters, return_counts=True)
    large = uniq[counts >= min_cluster_size]
    n_large = len(large)
    if n_large < min_clusters:
        num_clusters = min_clusters
    elif n_large > max_clusters:
        num_clusters = max_clusters
    if num_clusters is not None and n_large != num_clusters:
        Zi = np.copy(Z)
        Zi[:, 2] = np.arange(n - 1)                                         # cut by merge index
        best_it, best_n = n - 1, 1
        for it in np.argsort(np.abs(Z[:, 2] - threshold)):
            if Zi[it, 3] < min_cluster_size:
                continue
            clusters = fcluster(Zi, it, criterion="distance") - 1
            uniq, counts = np.unique(clusters, return_counts=True)
            n_large = int((counts >= min_cluster_size).sum())
            if abs(n_large - num_clusters) < abs(best_n - num_clusters):
                best_it, best_n = it, n_large
            if n_large == num_clusters:
                break
        if best_n != num_clusters:
            clusters = fcluster(Zi, best_it, criterion="distance") - 1
        uniq, counts = np.unique(clusters, return_counts=True)
        large = uniq[counts >= min_cluster_size]
    if len(large) == 0:
        return np.zeros(n, np.int64)
    small = uniq[counts < min_cluster_size]
    if len(small):
        lc = np.vstack([Xn[clusters == k].mean(0) for k in large])
        sc = np.vstack([Xn[clusters == k].mean(0) for k in small])
        for si, li in enumerate(np.argmin(cdist(lc, sc, metric="cosine"), axis=0)):
            clusters[clusters == small[si]] = large[li]
    return np.unique(clusters, return_inverse=True)[1].astype(np.int64)


def assign_embeddings(E: np.ndarray, ci, si, train_clusters: np.ndarray, constrained: bool, inactive: np.ndarray):
    """Centroids = mean of the training embeddings of each cluster; every (window, speaker) goes
    to the most similar centroid (cosine). constrained: Hungarian per window, so two local
    speakers of one window never share a cluster (inactive speakers ranked last)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    C, S, D = E.shape
    K = int(train_clusters.max()) + 1
    train = E[ci, si]
    centroids = np.vstack([train[train_clusters == k].mean(0) for k in range(K)])
    soft = 2 - cdist(np.nan_to_num(E.reshape(-1, D)), centroids, metric="cosine").reshape(C, S, K)
    soft = np.nan_to_num(soft, nan=-1.0)
    if not constrained:
        return np.argmax(soft, axis=2).astype(np.int64), centroids
    soft[inactive] = soft.min() - 1.0
    hard = np.full((C, S), -2, np.int64)
    for c in range(C):
        rows, cols = linear_sum_assignment(soft[c], maximize=True)
        hard[c, rows] = cols
    return hard, centroids


class VCDiarizer:
    """pyannote speaker-diarization pipeline (as in DiariZen) with the VibeVoice activity model as
    local diarization model and ReDimNet2 embeddings, no pyannote dependency:

      1. local diarization: our model on windows of seg_duration s, one every seg_step s (the last
         window is zero-padded to full length, as pyannote's Inference does) -> (windows, frames, 8)
      2. binarize -> frame-level speaker count (mean over overlapping windows, rounded)
      3. one ReDimNet2 embedding per (window, local speaker) from that speaker's samples only;
         overlapped frames left out when >= emb_min_sec of solo speech remains (pyannote rule)
      4. agglomerative clustering of the (window, speaker) pairs with >= train_min_clean_sec solo
         speech (pyannote AHC: centroid linkage, threshold, min cluster size), then every pair is
         assigned to its closest centroid
      5. reconstruction: per window, local speaker -> cluster; overlap-add over windows; per frame
         keep the `count` most active clusters (pyannote to_diarization)

    No PLDA exists for ReDimNet2, so VBx is not used; AHC_THRESHOLD has to be tuned for these
    embeddings (see --sweep)."""

    def __init__(self, engine, embedding: ReDimNet2Embedding, seg_duration=60.0, seg_step=15.0,
                 seg_threshold=0.5, seg_median=1, exclude_overlap=True, emb_min_sec=0.5,
                 train_min_clean_sec=2.0, ahc_threshold=0.7045, min_cluster_size=12, constrained=True,
                 verbose=True):
        self.e, self.emb, self.S = engine, embedding, engine.n_spk
        self.win = int(round(seg_duration * SAMPLE_RATE))
        self.step = int(round(seg_step * SAMPLE_RATE))
        hop = SAMPLE_RATE // FPS
        if self.step % hop or self.win % hop:
            raise ValueError(f"seg_duration / seg_step must be multiples of {1 / FPS} s")
        if not 0 < self.step <= self.win:
            raise ValueError("seg_step must be in (0, seg_duration]")
        self.F = self.win // hop
        self.thr, self.median, self.exclude_overlap = seg_threshold, seg_median, exclude_overlap
        self.emb_min = int(round(emb_min_sec * SAMPLE_RATE))
        self.train_min_frames = int(round(train_min_clean_sec * FPS))
        self.ahc_threshold, self.min_cluster_size, self.constrained = ahc_threshold, min_cluster_size, constrained
        self.verbose = verbose
        print(f"[vc] windows {seg_duration:g} s every {seg_step:g} s | AHC threshold {ahc_threshold} "
              f"(cos {1 - ahc_threshold ** 2 / 2:.3f}), min cluster size {min_cluster_size} | exclude overlap "
              f"{exclude_overlap} | clustering uses (window, speaker) pairs with >= {train_min_clean_sec:g} s solo speech")

    # ---------------- 1. local diarization ----------------
    def _window(self, audio: np.ndarray, c: int) -> np.ndarray:
        x = audio[c * self.step:c * self.step + self.win]
        return np.pad(x, (0, self.win - len(x))) if len(x) < self.win else x

    def segment(self, audio: np.ndarray) -> np.ndarray:
        n = len(audio)
        num = 1 if n <= self.win else int(math.ceil((n - self.win) / self.step)) + 1
        data = np.zeros((num, self.F, self.S), np.float32)
        t0 = time.time()
        for c in range(num):
            p = self.e.run_window(self._window(audio, c))                  # (S, F)
            data[c, :min(self.F, p.shape[1])] = p[:, :self.F].T
            if self.verbose and (c + 1) % 20 == 0:
                print(f"  [vc] local diarization {c + 1}/{num} windows ({time.time() - t0:.0f} s)")
        if self.median > 1:
            from scipy.ndimage import median_filter
            data = median_filter(data, size=(1, self.median, 1), mode="reflect")
        return data

    # ---------------- 3. embeddings ----------------
    def embeddings(self, audio: np.ndarray, binary: np.ndarray) -> np.ndarray:
        C, F, S = binary.shape
        hop = SAMPLE_RATE // FPS
        clean = binary & (binary.sum(2, keepdims=True) < 2)
        E = np.full((C, S, self.emb.dim), np.nan, np.float32)
        t0 = time.time()
        for c in range(C):
            spk = [s for s in range(S) if binary[c, :, s].any()]
            if not spk:
                continue
            w = self._window(audio, c)
            wavs = []
            for s in spk:
                m = clean[c, :, s] if self.exclude_overlap and clean[c, :, s].sum() * hop >= self.emb_min \
                    else binary[c, :, s]
                x = w[np.repeat(m, hop)[:len(w)]]                           # that speaker's samples only
                if len(x) < self.emb_min:                                   # too short: repeat
                    x = np.tile(x, int(math.ceil(self.emb_min / max(len(x), 1))))[:self.emb_min]
                wavs.append(x)
            E[c, spk] = self.emb(wavs)
            if self.verbose and (c + 1) % 50 == 0:
                print(f"  [vc] embeddings {c + 1}/{C} windows ({time.time() - t0:.0f} s)")
        return E

    # ---------------- 4 + 5 ----------------
    def cluster_and_reconstruct(self, seg, binary, E, count, T, ahc_threshold=None, num_speakers=None,
                                min_speakers=None, max_speakers=None):
        info: Dict = {}
        inactive = binary.sum(1) == 0                                       # (C, S)
        train, ci, si = filter_embeddings(E, binary, self.train_min_frames)
        info["train_embeddings"] = int(len(train))
        if len(train) == 0:                                                 # nothing clean enough: use all
            train, ci, si = filter_embeddings(E, binary, 1)
        num, mn, mx = set_num_clusters(max(len(train), 1), num_speakers, min_speakers, max_speakers)
        if len(train) < 2 or mx < 2:
            labels = np.zeros(len(train), np.int64)
        else:
            labels = ahc_cluster(train, self.ahc_threshold if ahc_threshold is None else ahc_threshold,
                                 self.min_cluster_size, mn, mx, num)
        if len(train) == 0:
            return np.zeros((0, T), np.float32), info
        hard, _ = assign_embeddings(E, ci, si, labels, self.constrained, inactive)
        hard[inactive] = -2
        info["clusters"] = int(labels.max()) + 1
        info["unassigned_active"] = int(((hard == -2) & ~inactive).sum())
        K = int(hard.max()) + 1
        C, F, _ = seg.shape
        clustered = np.full((C, F, max(K, 1)), np.nan)
        for c in range(C):
            for k in np.unique(hard[c]):
                if k >= 0:
                    clustered[c, :, k] = seg[c][:, hard[c] == k].max(1)
        starts = np.arange(C) * (self.step // (SAMPLE_RATE // FPS))
        cap = num_speakers or max_speakers                                  # pyannote: count <= max_speakers
        cnt = np.minimum(count, cap) if cap else count
        if getattr(self, "last", None) is not None:
            self.last["hard_clusters"] = hard
        return to_diarization(clustered, starts, cnt).T, info

    def __call__(self, audio: np.ndarray, num_speakers=None, min_speakers=None, max_speakers=None,
                 thresholds: Optional[List[float]] = None):
        """-> (speakers, T) binary activity, info. With `thresholds`: a dict threshold -> result,
        reusing the local diarization and embeddings (threshold sweep)."""
        T = max(1, math.ceil(len(audio) * FPS / SAMPLE_RATE))
        seg = self.segment(audio)                                           # 1
        binary = seg > self.thr                                             # 2
        starts = np.arange(seg.shape[0]) * (self.step // (SAMPLE_RATE // FPS))
        count = speaker_count(binary, starts, T)
        base = {"windows": int(seg.shape[0]), "embeddings": int(binary.any(1).sum())}
        if count.max() == 0:
            empty = (np.zeros((0, T), np.float32), dict(base))
            return {t: empty for t in thresholds} if thresholds else empty
        E = self.embeddings(audio, binary)                                  # 3
        self.last = dict(segmentation=seg, embeddings=E, count=count)
        runs = {}
        for t in (thresholds or [None]):
            act, info = self.cluster_and_reconstruct(seg, binary, E, count, T, t, num_speakers,
                                                     min_speakers, max_speakers)
            runs[t] = (act, {**base, **info})
        return runs if thresholds else runs[None]


def _runs(x: np.ndarray) -> List[Tuple[int, int]]:
    d = np.diff(np.concatenate([[0], x.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def postprocess(probs: np.ndarray, threshold=0.5, median=1, min_dur=0.1, min_gap=0.1,
                min_spk_speech=0.5) -> Tuple[np.ndarray, List[Dict]]:
    """probs (S, T) -> binary activity (S', T) + segments; speakers renumbered by first onset."""
    act = probs > threshold
    if median > 1:
        from scipy.ndimage import median_filter
        act = median_filter(act.astype(np.uint8), size=(1, median)) > 0
    out = np.zeros_like(act)
    for s in range(act.shape[0]):
        runs = _runs(act[s])
        merged: List[List[int]] = []
        for a, b in runs:                                   # fill short gaps
            if merged and a - merged[-1][1] < min_gap * FPS:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for a, b in merged:                                 # drop short segments
            if b - a >= min_dur * FPS:
                out[s, a:b] = True
    keep = [s for s in range(out.shape[0]) if out[s].sum() >= min_spk_speech * FPS]
    keep.sort(key=lambda s: int(np.argmax(out[s])))
    out = out[keep] if keep else np.zeros((0, out.shape[1]), bool)
    segs = [{"speaker": f"spk{k}", "start": round(a / FPS, 2), "end": round(b / FPS, 2)}
            for k in range(out.shape[0]) for a, b in _runs(out[k])]
    segs.sort(key=lambda d: (d["start"], d["speaker"]))
    return out, segs


def write_rttm(path: Path, uri: str, segs: List[Dict]):
    with open(path, "w") as f:
        for d in segs:
            f.write(f"SPEAKER {uri} 1 {d['start']:.2f} {d['end'] - d['start']:.2f} "
                    f"<NA> <NA> {d['speaker']} <NA> <NA>\n")


def read_rttm(path: Path, uri: str, T: int) -> np.ndarray:
    rows = [l.split() for l in open(path) if l.startswith("SPEAKER")]
    if any(r[1] == uri for r in rows):
        rows = [r for r in rows if r[1] == uri]
    spks = sorted({r[7] for r in rows})
    ref = np.zeros((len(spks), T), bool)
    for r in rows:
        a = int(round(float(r[3]) * FPS))
        b = int(round((float(r[3]) + float(r[4])) * FPS))
        ref[spks.index(r[7]), max(a, 0):min(b, T)] = True
    return ref


def collar_mask(ref: np.ndarray, collar: float) -> np.ndarray:
    """(T,) frames that are scored: everything except +-collar seconds around every reference
    speaker-segment boundary (md-eval / dscore no-score collar)."""
    T = ref.shape[1]
    keep = np.ones(T, bool)
    c = int(round(collar * FPS))
    if c <= 0:
        return keep
    for row in ref:
        for a, b in _runs(row):
            keep[max(0, a - c):min(T, a + c)] = False
            keep[max(0, b - c):min(T, b + c)] = False
    return keep


def pit_der(hyp: np.ndarray, ref: np.ndarray, collar: float = 0.0) -> Dict[str, float]:
    """Frame DER after Hungarian speaker mapping (as vder_pit in training), overlap scored.
    collar > 0: +-collar s around reference boundaries are not scored (md-eval convention)."""
    from scipy.optimize import linear_sum_assignment
    S = max(hyp.shape[0], ref.shape[0], 1)
    T = ref.shape[1]
    h = np.zeros((S, T), bool)
    r = np.zeros((S, T), bool)
    h[:hyp.shape[0]] = hyp[:, :T]
    r[:ref.shape[0]] = ref
    if collar > 0:
        keep = collar_mask(ref, collar)
        h, r = h[:, keep], r[:, keep]
    ov = (h[:, None] & r[None]).sum(-1)
    rows, cols = linear_sum_assignment(-ov)
    ha = np.zeros_like(h)
    ha[cols] = h[rows]
    n_ref, n_sys = r.sum(0), ha.sum(0)
    n_cor = (ha & r).sum(0)
    ms = np.clip(n_ref - n_sys, 0, None).sum()
    fa = np.clip(n_sys - n_ref, 0, None).sum()
    cs = (np.minimum(n_ref, n_sys) - n_cor).sum()
    tot = max(int(n_ref.sum()), 1)
    return {"der": (ms + fa + cs) / tot, "ms": ms / tot, "fa": fa / tot, "cs": cs / tot,
            "ref_frames": tot, "n_ref_spk": int(ref.any(1).sum()), "n_hyp_spk": int(hyp.any(1).sum())}


AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".sph")


def collect_audio(inputs: List[str], recursive: bool = False) -> List[Tuple[Path, Path]]:
    """Files and/or directories -> sorted [(audio path, output name)]. The output name is the path
    relative to the given directory without the extension (so sub-folders are mirrored in out_dir);
    for a file given directly it is just its stem."""
    out, seen = [], set()
    for x in inputs:
        p = Path(x)
        if p.is_dir():
            found = p.rglob("*") if recursive else p.glob("*")
            for f in sorted(f for f in found if f.is_file() and f.suffix.lower() in AUDIO_EXTS):
                rel = f.relative_to(p)
                item = (f, rel.with_name(f.stem))
                if f.resolve() not in seen:
                    seen.add(f.resolve())
                    out.append(item)
        elif p.is_file():
            if p.resolve() not in seen:
                seen.add(p.resolve())
                out.append((p, Path(p.stem)))
        else:
            print(f"warning: {x} not found, skipped")
    return out


def find_ref(ref: Path, rel: Path, uri: str, n_files: int) -> Optional[Path]:
    """Reference RTTM for one recording: <ref>/<rel>.rttm or <ref>/<uri>.rttm for a directory;
    a single RTTM file is used if it has the uri (or if only one recording is scored)."""
    if ref.is_dir():
        for c in (ref / rel.parent / f"{uri}.rttm", ref / f"{uri}.rttm"):
            if c.exists():
                return c
        return None
    if not ref.exists():
        return None
    with open(ref) as f:
        has_uri = any(l.split()[1:2] == [uri] for l in f if l.startswith("SPEAKER"))
    return ref if has_uri or n_files == 1 else None


def segments_to_ref(segs: List[Tuple[str, float, float]], T: int) -> np.ndarray:
    """[(speaker, start s, end s)] -> (speakers, T) bool on the FPS grid (same rounding as read_rttm)."""
    spks = sorted({s for s, _, _ in segs})
    ref = np.zeros((len(spks), T), bool)
    for s, a, b in segs:
        ref[spks.index(s), max(int(round(a * FPS)), 0):min(int(round(b * FPS)), T)] = True
    return ref


def manifest_items(paths: List[str], audio_root: Optional[str], mono: str = "ch0",
                   uris: Optional[List[str]] = None, max_cuts: Optional[int] = None) -> List[Dict]:
    """Lhotse CutSet manifest(s) -> one item per cut, loaded as in training (v3): optional recording
    path prefix, cut.load_audio() (lhotse handles offsets / truncation), channel 0. The reference
    is the cut's supervisions (times relative to the cut, clipped to it). Audio is read only when
    the item is processed, so one session is in memory at a time."""
    from lhotse import CutSet                                                # only needed for --manifest
    cuts = []
    for p in paths:
        cs = CutSet.from_file(p)
        if audio_root:
            cs = cs.with_recording_path_prefix(Path(audio_root))
        cuts.extend(cs)
        print(f"loaded {len(cs)} cuts from {p}")
    rec_ids = [getattr(c, "recording_id", None) for c in cuts]
    items = []
    for c in cuts:
        rid = getattr(c, "recording_id", None)
        uri = rid if rid is not None and rec_ids.count(rid) == 1 else c.id   # several cuts per recording
        if uris and uri not in uris and c.id not in uris:
            continue
        segs = []
        for s in c.supervisions:
            a, b = max(0.0, float(s.start)), min(float(c.duration), float(s.end))
            if b > a:
                segs.append((str(s.speaker), a, b))
        srcs = [s.source for s in c.recording.sources if s.type == "file"] if getattr(c, "recording", None) else []

        def load(c=c, srcs=srcs, mono=mono):
            for src in srcs:
                if not Path(src).exists():
                    raise FileNotFoundError(f"{src} (set MANIFEST_AUDIO_ROOT / --audio_root to the folder "
                                            "that the manifest paths are relative to)")
            cc = c.resample(SAMPLE_RATE) if int(c.sampling_rate) != SAMPLE_RATE else c
            return to_mono(cc.load_audio(), mono)

        items.append(dict(uri=uri, rel=Path(uri), source=srcs[0] if srcs else c.id, load=load, ref_segs=segs,
                          channels=len(c.channel) if isinstance(getattr(c, "channel", 0), list) else 1))
        if max_cuts and len(items) >= max_cuts:
            break
    return items

# ============================================================
# Data preparation (k-means, vocab, tokens): run by `train` for whatever is missing
# ============================================================
class LazyTokenizer:
    """AudioTokenizer that loads EnCodec / WavLM only when a window has to be encoded
    (splits that are already tokenized cost no model loading)."""

    def __init__(self, cfg: Dict, device: str):
        self.cfg, self.device, self._tz = cfg, device, None

    def batch(self, wavs):
        if self._tz is None:
            c = self.cfg
            self._tz = AudioTokenizer(c["ENCODEC_TAG"], c["SSL_TAG"], c["SSL_LAYER"], str(c["KMEANS_PATH"]), self.device)
        return self._tz.batch(wavs)


def ensure_vocab(cfg: Dict) -> Vocab:
    vp = Path(cfg["TOK_ROOT"]) / "vocab.json"
    V = Vocab(cfg["N_SSL"], tuple(cfg["TASK_CHAIN"]))
    if vp.exists():
        old = Vocab.load(vp)
        if (old.n_ssl, old.chain) != (V.n_ssl, V.chain):
            sys.exit(f"{vp} was built with n_ssl={old.n_ssl}, chain={old.chain}: use another TOK_ROOT")
        return old
    vp.parent.mkdir(parents=True, exist_ok=True)
    tmp = vp.with_name(f"vocab.json.{os.getpid()}")                        # atomic: shards may start together
    V.save(tmp)
    os.replace(tmp, vp)
    return V


def _tokenize_worker(k: int, n: int, names: List[str], cfg: Dict):
    """One tokenize shard (sessions k, k+n, ...) on GPU k mod #GPUs."""
    dev = f"cuda:{k % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    V = Vocab.load(Path(cfg["TOK_ROOT"]) / "vocab.json")
    tz = LazyTokenizer(cfg, dev)
    for name in names:
        tokenize_split(name, cfg["SPLITS"][name], cfg, V, tz, shard=(k, n))


def prepare_data(names: List[str], kmeans_names: List[str], cfg: Dict):
    """k-means (if missing) -> vocab.json -> tokens of every split in `names`. Resumable: finished
    sessions are skipped, so this is cheap when everything is already there. Tokenizes on
    TOK_PROCS processes (0 = one per GPU)."""
    unknown = [n for n in names + kmeans_names if n not in cfg["SPLITS"]]
    if unknown:
        sys.exit(f"not in SPLITS: {', '.join(unknown)}")
    if not Path(cfg["KMEANS_PATH"]).exists():
        print(f"[prepare] k-means missing -> fitting on {', '.join(kmeans_names)}")
        fit_kmeans(cfg["SPLITS"], kmeans_names, cfg)
        torch.cuda.empty_cache()
    ensure_vocab(cfg)
    n = cfg["TOK_PROCS"] or max(1, torch.cuda.device_count())
    print(f"[prepare] tokenizing {', '.join(names)} ({n} process{'es' if n > 1 else ''}; finished sessions skipped)")
    if n == 1:
        _tokenize_worker(0, 1, names, cfg)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                                       # CUDA-safe
        procs = [ctx.Process(target=_tokenize_worker, args=(k, n, names, cfg)) for k in range(n)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [k for k, p in enumerate(procs) if p.exitcode != 0]
        if bad:
            sys.exit(f"[prepare] tokenize shard(s) {bad} failed (see their errors above); rerun to resume")
    torch.cuda.empty_cache()
    print("[prepare] data ready")


# ============================================================
# Training (one stage per launch)
# ============================================================
def run_train(stage: str, cfg: Dict, resume: bool, init_from: Optional[str]):
    import pytorch_lightning as L
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from pytorch_lightning.strategies import DDPStrategy

    st = dict(cfg["STAGES"][stage])
    V = Vocab.load(Path(cfg["TOK_ROOT"]) / "vocab.json")
    if V.chain != tuple(cfg["TASK_CHAIN"]):
        raise ValueError(f"tokens were built for chain {V.chain}, config has {cfg['TASK_CHAIN']}: re-tokenize")
    stage_dir = Path(cfg["OUT_ROOT"]) / stage
    train_set = WindowSet(st["train"], cfg, V, train=True)
    dev_set = WindowSet(st["dev"], cfg, V, train=False)
    print(f"[{stage}] train windows {len(train_set)} | dev windows {len(dev_set)}")
    dl = dict(collate_fn=collate, num_workers=cfg["NUM_WORKERS"], pin_memory=True,
              persistent_workers=cfg["NUM_WORKERS"] > 0)
    train_dl = torch.utils.data.DataLoader(train_set, batch_size=cfg["BATCH_SIZE"], shuffle=True, drop_last=True, **dl)
    dev_dl = torch.utils.data.DataLoader(dev_set, batch_size=cfg["BATCH_SIZE"], shuffle=False, **dl)

    class LitSpeechLM(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = SpeechLMDiar(cfg["HF_MODEL"], len(V), grad_ckpt=cfg["GRAD_CKPT"], attn=cfg["ATTN"])
            w = torch.full((len(V),), float(cfg["LAMBDA_OUT"]))
            w[list(V.marker_ids)] = float(cfg["LAMBDA_MOD"])                # task markers (paper Eq. 1)
            self.register_buffer("tok_w", w, persistent=False)

        def _step(self, b):
            h, _ = self.model.hidden(b["seq"], b["att"])
            logits = self.model.logits(h[b["bi"], b["pi"]]).float()        # target positions only
            ce = F.cross_entropy(logits, b["labels"], reduction="none")
            w = self.tok_w[b["labels"]]
            acc = (logits.argmax(-1) == b["labels"]).float().mean()
            return (ce * w).sum() / w.sum(), acc

        def training_step(self, b, i):
            loss, acc = self._step(b)
            self.log("tl", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log("tacc", acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            return loss

        def validation_step(self, b, i):
            loss, acc = self._step(b)
            n = b["labels"].numel()
            self.log("vl", loss, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=n)
            self.log("val_acc", acc, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=n)

        def configure_optimizers(self):
            params = [p for p in self.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=cfg["WEIGHT_DECAY"])
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_lr(s, cfg["WARMUP_STEPS"]))
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

    lit = LitSpeechLM()
    init = init_from or st.get("init_from")
    if init and not resume:
        if not Path(init).exists():
            raise FileNotFoundError(f"init weights not found: {init} (train the previous stage first)")
        load_weights(lit.model, init)
        print(f"[{stage}] initialised from {init}")
    ckpt_dir = stage_dir / "checkpoints"
    best = ModelCheckpoint(dirpath=str(ckpt_dir), filename="ep{epoch}-acc{val_acc:.4f}", monitor="val_acc",
                           mode="max", save_top_k=cfg["AVERAGE_TOP_K"], save_weights_only=True,
                           auto_insert_metric_name=False)
    callbacks = [best, LearningRateMonitor("step")]
    if cfg["SAVE_LAST_FULL"]:                                               # optimizer state too, for --resume
        callbacks.append(ModelCheckpoint(dirpath=str(ckpt_dir), save_top_k=0, save_last=True))
    n_gpu = torch.cuda.device_count()
    trainer = L.Trainer(accelerator="gpu", devices=max(1, n_gpu),
                        strategy=DDPStrategy(find_unused_parameters=False) if n_gpu > 1 else "auto",
                        precision=cfg["PRECISION"], max_epochs=st["epochs"],
                        accumulate_grad_batches=cfg["ACCUM"], gradient_clip_val=cfg["GRAD_CLIP"],
                        num_sanity_val_steps=0, log_every_n_steps=20, callbacks=callbacks,
                        logger=TensorBoardLogger(str(Path(cfg["OUT_ROOT"]) / "log"), name="speechlm_diar",
                                                 version=stage),
                        limit_train_batches=cfg["QUICK"] or None, limit_val_batches=cfg["QUICK"] or None)
    last = ckpt_dir / "last.ckpt"
    trainer.fit(lit, train_dl, dev_dl, ckpt_path=str(last) if resume and last.exists() else None)
    if trainer.is_global_zero:
        paths = sorted(best.best_k_models, key=lambda p: -float(best.best_k_models[p]))
        print(f"[{stage}] best checkpoints (dev token accuracy): "
              + ", ".join(f"{Path(p).name}" for p in paths))
        if paths:
            average_checkpoints(paths, stage_dir / "model_avg.pt")
            json.dump({"hf_model": cfg["HF_MODEL"], "chain": list(V.chain), "checkpoints": paths},
                      open(stage_dir / "model_avg.json", "w"), indent=1)


# ============================================================
# Config (paper settings where the paper states them; see the docstring for the others)
# ============================================================
OUT_ROOT = Path("/kaggle/working/speechlm_diar")
TOK_ROOT = OUT_ROOT / "tok"                     # tokens + vocab.json + k-means (built once, reused by all stages)
AUDIO_ROOT = None                               # prefix for recording paths in the manifests (None = as-is)
MONO = "ch0"                                    # channel 0 (AMI: give the IHM-Mix / SDM manifests you train on)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Datasets: name -> lhotse CutSet manifests (session-level cuts with speaker supervisions).
# mode "train": 30 s windows every 10 s; "eval": non-overlapping 30 s windows (paper III-B).
SPLITS = {
    # simulated 2-5 speaker conversations (paper: Switchboard + NIST SRE, 3304 h)
    "sim_train": dict(manifests=["/data/sim/cutset_train.jsonl"], mode="train"),
    "sim_dev": dict(manifests=["/data/sim/cutset_dev.jsonl"], mode="eval"),
    "ami_train": dict(manifests=["/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_train.jsonl"],
                      mode="train"),
    "ami_dev": dict(manifests=["/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_dev.jsonl"],
                    mode="eval"),
    "aishell4_train": dict(manifests=["/data/aishell4/aishell4_cutset_train.jsonl"], mode="train"),
    "aishell4_dev": dict(manifests=["/data/aishell4/aishell4_cutset_dev.jsonl"], mode="eval"),
    "alimeeting_train": dict(manifests=["/data/alimeeting/alimeeting_far_cutset_train.jsonl"], mode="train"),
    "alimeeting_dev": dict(manifests=["/data/alimeeting/alimeeting_far_cutset_eval.jsonl"], mode="eval"),
}
TRAIN_STEP = 10.0                               # training window stride (s)
MIN_WIN_SEC = 5.0                               # shortest window kept at the end of a recording
# speaker ids: "window" = by first appearance within each window (local; linking joins them across
# windows). "recording" = the paper's: by first appearance in the whole recording, windows with a
# 6th+ speaker dropped (AISHELL-4: 28% of windows, 6th/7th speakers never output)
SPK_ID_SCOPE = "window"
TASK_CHAIN = ("sad", "od", "sd")                # best in the paper (Table III); ("sd",) = SD only

# Audio tokens
# local folders of downloaded HF models (as MODEL_PATH for VibeVoice); nothing is downloaded
ENCODEC_TAG = "/home/voice/data/voice/voice-models/encodec_24khz"       # facebook/encodec_24khz: ESPnet default codec, 6 kbps = 8 codebooks
SSL_TAG = "/home/voice/data/voice/voice-models/wavlm-base-plus"        # microsoft/wavlm-base-plus: SSL stream (paper: XEUS)
SSL_LAYER = 8                                   # middle layer (hidden_states[0] = CNN features)
N_SSL = 1000                                    # k-means clusters
KMEANS_PATH = TOK_ROOT / f"{Path(SSL_TAG).name}_l{SSL_LAYER}_k{N_SSL}.npy"
KMEANS_HOURS = 20.0                             # audio used to fit the k-means
TOK_BATCH = 16                                  # 30 s windows per EnCodec / WavLM forward in `tokenize` (lower if OOM)
TOK_PROCS = 0                                   # tokenize processes run by `train` (0 = one per GPU)
KMEANS_SPLITS = None                            # splits `train` fits a missing k-means on (None = the stage's train splits)

# Model (paper: 1.7B decoder-only Transformer, delay head, full fine-tuning)
# HuggingFaceTB/SmolLM2-1.7B: 8k-position context (SmolLM v1 has 2k; one 30 s window is ~2.3k positions).
# ESPnet-supported backbones: SmolLM(2), Qwen2, Llama-3.1, OLMo, Pythia
HF_MODEL = "/home/voice/data/voice/voice-models/SmolLM2-1.7B"
ATTN = "sdpa"                                   # "flash_attention_2" if installed
GRAD_CKPT = True

# Optimisation (paper IV-A)
WEIGHT_DECAY = 1e-6
WARMUP_STEPS = 4000
GRAD_CLIP = 1.0
LAMBDA_MOD, LAMBDA_OUT = 1.0, 1.0               # loss weights of task markers / output tokens (not given)
BATCH_SIZE, ACCUM = 4, 4                        # windows per GPU x accumulation (paper: token batching, size not given)
TIME_MASK_N, TIME_MASK_FRAMES = 2, 30           # time masking: 2 spans of <= 0.4 s (75 frames/s)
PRECISION = "bf16-mixed"
NUM_WORKERS = 4
AVERAGE_TOP_K = 3                               # average the 3 best checkpoints by dev token accuracy
SAVE_LAST_FULL = True                           # also keep last.ckpt with optimizer state (large) for --resume
QUICK = 0                                       # > 0: only this many batches per epoch (dry run)

REAL_TRAIN = ["ami_train", "aishell4_train", "alimeeting_train"]
REAL_DEV = ["ami_dev", "aishell4_dev", "alimeeting_dev"]
STAGES = {
    # 1. simulated conversations (paper: 25 epochs)
    "sim": dict(train=["sim_train"], dev=["sim_dev"], epochs=25, lr=3e-4),
    # 2. adaptation to real meetings from the sim model (paper: 3 epochs; lr 2e-4 joint, 1e-4 one dataset)
    "adapt": dict(train=REAL_TRAIN, dev=REAL_DEV, epochs=3, lr=2e-4, init_from=str(OUT_ROOT / "sim" / "model_avg.pt")),
    # alternative: real data only, from the pretrained LM (paper main AMI run: 10 epochs, lr 3e-4)
    "direct": dict(train=REAL_TRAIN, dev=REAL_DEV, epochs=10, lr=3e-4),
}

# Inference
WEIGHTS = OUT_ROOT / "adapt" / "model_avg.pt"
MAX_NEW_TOKENS = 768                            # per window (AMI average ~80 for SAD+OD+SD, Table II)
SAD_CROSSCHECK = True                           # keep SD activity only where SAD found speech (paper IV-B)
MEDIAN_FRAMES = 11                              # median filter on the 0.1 s grid (paper: 11 frames; 1 = off)
LINKING = "ahc"                                 # "ahc" (speaker embeddings + clustering) or "raw"
REDIMNET_DIR = "/mnt/d/Research_Projects/LastDiar/code/redimnet2"
REDIMNET_CKPT = "/mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm"
REDIMNET_MODEL, REDIMNET_TRAIN_TYPE, REDIMNET_DATASET = "b6", "lm", "vb2+vox2+cnc2_v0"
EXCLUDE_OVERLAP, EMB_MIN_SEC, TRAIN_MIN_CLEAN_SEC = True, 0.5, 2.0
AHC_THRESHOLD = 0.7045                          # tune with --sweep (see vibevoice_diar_infer_vc_redimnet.py)
MIN_CLUSTER_SIZE = 2                            # 2 windows / minute here: keep small
AHC_SWEEP = [0.5, 0.6, 0.7, 0.7045, 0.8, 0.9, 1.0, 1.1]
CONSTRAINED_ASSIGNMENT = True
MIN_DURATION_OFF = 0.0
MIN_SPEAKERS = None
MAX_NUM_SPEAKERS = None
MANIFEST_AUDIO_ROOT = None
EVAL_COLLARS = (0.0, 0.25)                      # paper: collar 0, overlap scored
SEG_DURATION = SEG_STEP = MAX_WIN               # non-overlapping 30 s windows (paper)


def config() -> Dict:
    return {k: v for k, v in globals().items() if k.isupper()}


def check_model_dirs(names: List[str]):
    """Local HF model folders must exist (offline: no hub look-ups)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    bad = [f"{n} = {globals()[n]}" for n in names if not (Path(globals()[n]) / "config.json").exists()]
    if bad:
        sys.exit("model folder(s) not found (need config.json): " + "; ".join(bad))


# ============================================================
# Inference over files / directories / lhotse manifests (+ DER)
# ============================================================
def build_infer_diarizer(args):
    V = Vocab.load(Path(TOK_ROOT) / "vocab.json")
    weights = args.weights or str(WEIGHTS)
    model = SpeechLMDiar(HF_MODEL, len(V), grad_ckpt=False, attn=ATTN, pretrained=False)
    load_weights(model, weights)
    model = model.to(DEVICE, torch.bfloat16).eval()
    tz = AudioTokenizer(ENCODEC_TAG, SSL_TAG, SSL_LAYER, str(KMEANS_PATH), DEVICE)
    engine = SpeechLMEngine(model, tz, V, DEVICE, max_new_tokens=MAX_NEW_TOKENS, sad_check=SAD_CROSSCHECK,
                            median=MEDIAN_FRAMES)
    print(f"[speechlm] {weights} | chain {'->'.join(V.chain)} | linking {args.linking}")
    if args.linking == "raw":
        return engine, RawDiarizer(engine)
    embedding = ReDimNet2Embedding(REDIMNET_DIR, REDIMNET_CKPT, REDIMNET_MODEL, REDIMNET_TRAIN_TYPE,
                                   REDIMNET_DATASET, DEVICE)
    vc = VCDiarizer(engine, embedding, seg_duration=SEG_DURATION, seg_step=SEG_STEP, seg_threshold=0.5,
                    seg_median=1, exclude_overlap=EXCLUDE_OVERLAP, emb_min_sec=EMB_MIN_SEC,
                    train_min_clean_sec=TRAIN_MIN_CLEAN_SEC, ahc_threshold=AHC_THRESHOLD,
                    min_cluster_size=MIN_CLUSTER_SIZE, constrained=CONSTRAINED_ASSIGNMENT, verbose=not args.quiet)
    return engine, vc


def run_infer(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # ---------------- items: (uri, output name, source, audio loader, reference) ----------------
    items: List[Dict] = []
    if args.audio:
        files = collect_audio(args.audio, args.recursive)
        if not files and not args.manifest:
            sys.exit(f"no audio files ({' '.join(AUDIO_EXTS)}) in {args.audio}")
        for path, rel in files:
            items.append(dict(uri=rel.name, rel=rel, source=str(path), ref_segs=None,
                              load=lambda path=path: load_audio(str(path), MONO)))
    if args.manifest:
        items += manifest_items(args.manifest, args.audio_root or MANIFEST_AUDIO_ROOT, MONO, args.uri,
                                args.max_cuts)
    if not items:
        sys.exit("nothing to process")

    def get_ref(it: Dict, T: int) -> Optional[np.ndarray]:
        if it["ref_segs"] is not None:                                      # manifest supervisions
            return segments_to_ref(it["ref_segs"], T)
        if args.ref_rttm:
            rp = find_ref(Path(args.ref_rttm), it["rel"], it["uri"], len(items))
            if rp is None:
                print(f"  no reference RTTM for {it['uri']}")
                return None
            return read_rttm(rp, it["uri"], T)
        return None

    names = [it["rel"].name for it in items]
    dup = sorted({u for u in names if names.count(u) > 1})
    if dup:
        print(f"warning: same name for several recordings {dup[:5]}: their RTTM uris clash in all.rttm")

    engine, vc = build_infer_diarizer(args)
    sweep = sorted(set(AHC_SWEEP) | {AHC_THRESHOLD}) if args.sweep else None
    collars = list(EVAL_COLLARS)

    def new_tot():
        return dict(ms=0.0, fa=0.0, cs=0.0, ref=0.0, n=0, spk=0)

    def add(tot, m):
        for k in ("ms", "fa", "cs"):
            tot[k] += m[k] * m["ref_frames"]
        tot["ref"] += m["ref_frames"]
        tot["n"] += 1

    def fmt(tot):
        r = max(tot["ref"], 1)
        return (f"DER {100 * (tot['ms'] + tot['fa'] + tot['cs']) / r:.2f}% (MS {100 * tot['ms'] / r:.2f} "
                f"FA {100 * tot['fa'] / r:.2f} CS {100 * tot['cs'] / r:.2f})")

    tot = {c: new_tot() for c in collars}
    tot_sweep = {t: new_tot() for t in (sweep or [])}
    rows: List[List] = []                                                   # results.tsv
    (out_dir / "ref").mkdir(exist_ok=True)
    print(f"{len(items)} recording(s) -> {out_dir}")
    failed: List[str] = []
    t_all = time.time()
    for i, it in enumerate(items, 1):
        uri, rel = it["uri"], it["rel"]
        dst = out_dir / rel.parent
        rttm_path = dst / f"{uri}.rttm"
        try:
            dst.mkdir(parents=True, exist_ok=True)
            if it["ref_segs"] is not None:                                  # reference RTTM, for md-eval / dscore
                (out_dir / "ref" / rel.parent).mkdir(parents=True, exist_ok=True)
                write_rttm(out_dir / "ref" / rel.parent / f"{uri}.rttm", uri,
                           [{"speaker": s, "start": round(a, 3), "end": round(b, 3)}
                            for s, a, b in sorted(it["ref_segs"], key=lambda x: (x[1], x[0]))])
            if args.skip_existing and rttm_path.exists():
                print(f"[{i}/{len(items)}] {uri}: RTTM exists, not recomputed")
                info_p = dst / f"{uri}.json"
                dur = json.load(open(info_p))["duration"] if info_p.exists() else None
                if dur is None:
                    continue
                T = max(1, math.ceil(dur * FPS))
                act = read_rttm(rttm_path, uri, T)
                res, info, el = None, {}, 0.0
            else:
                print(f"\n[{i}/{len(items)}] {it['source']}")
                audio = it["load"]()
                dur = len(audio) / SAMPLE_RATE
                if it.get("channels", 1) > 1:
                    print(f"  {it['channels']} channels -> {MONO}, {dur:.1f} s")
                t0 = time.time()
                res = vc(audio, num_speakers=args.num_speakers, min_speakers=MIN_SPEAKERS,
                         max_speakers=MAX_NUM_SPEAKERS, thresholds=sweep)
                del audio
                probs, info = res[AHC_THRESHOLD] if sweep else res
                T = max(1, math.ceil(dur * FPS))
                # pyannote to_annotation: min_duration_on 0, min_duration_off 0 (its default)
                act, segs = postprocess(probs[:, :T], 0.5, 1, 0.0, MIN_DURATION_OFF, 0.0)
                el = time.time() - t0
                write_rttm(rttm_path, uri, segs)
                with open(dst / f"{uri}.json", "w") as f:
                    json.dump({"uri": uri, "audio": it["source"], "mode": f"speechlm-{args.linking}", "duration": round(dur, 2),
                               "info": info, "segments": segs}, f, indent=1)
                if args.save_npz and getattr(vc, "last", None) is not None:
                    np.savez_compressed(dst / f"{uri}_vc.npz",
                                        segmentation=vc.last["segmentation"].astype(np.float16),
                                        embeddings=vc.last["embeddings"], count=vc.last["count"],
                                        hard_clusters=vc.last.get("hard_clusters", np.zeros(0)),
                                        seg_duration=SEG_DURATION, seg_step=SEG_STEP)
                print(f"{uri}: {dur:.1f} s, {act.shape[0]} speakers, {len(segs)} segments, {el:.1f} s "
                      f"({el / max(dur, 1e-6):.2f} x real time) -> {rttm_path}")
                print(f"  windows {info.get('windows', 0)} | local speakers {info.get('embeddings', 0)} "
                      f"(used to train the clustering: {info.get('train_embeddings', 0)}) | clusters "
                      f"{info.get('clusters', 0)} | active local speakers left unassigned "
                      f"{info.get('unassigned_active', 0)}")
                if len(items) == 1:
                    for d in segs:
                        print(f"  {d['speaker']}  {d['start']:8.2f}  {d['end']:8.2f}")

            ref = get_ref(it, T)
            if ref is not None:
                row = [uri, round(dur, 2), int(ref.any(1).sum()), int(act.any(1).sum())]
                parts = []
                for c in collars:
                    m = pit_der(act, ref, c)
                    add(tot[c], m)
                    row += [round(100 * m[k], 2) for k in ("der", "ms", "fa", "cs")]
                    parts.append(f"collar {c:g}: DER {100 * m['der']:.2f}% (MS {100 * m['ms']:.2f} "
                                 f"FA {100 * m['fa']:.2f} CS {100 * m['cs']:.2f})")
                rows.append(row)
                print(f"  speakers ref {row[2]} hyp {row[3]} | " + " | ".join(parts))
            if sweep and res is not None:
                line = []
                for t in sweep:
                    a_t, _ = postprocess(res[t][0][:, :T], 0.5, 1, 0.0, MIN_DURATION_OFF, 0.0)
                    tot_sweep[t]["spk"] += a_t.shape[0]
                    if ref is not None:
                        m_t = pit_der(a_t, ref, collars[0])
                        add(tot_sweep[t], m_t)
                        line.append(f"{t:g}: {a_t.shape[0]} spk {100 * m_t['der']:.1f}%")
                    else:
                        line.append(f"{t:g}: {a_t.shape[0]} spk")
                print("  sweep  " + " | ".join(line))
        except Exception as ex:                               # one bad recording must not stop the run
            failed.append(it["source"])
            print(f"  FAILED {it['source']}: {type(ex).__name__}: {ex}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for sub in ("", "ref"):
        with open(out_dir / sub / "all.rttm", "w") as f:
            for it in items:
                p = out_dir / sub / it["rel"].parent / f"{it['uri']}.rttm"
                if p.exists():
                    f.write(p.read_text())
    if not any(it["ref_segs"] is not None for it in items):
        (out_dir / "ref" / "all.rttm").unlink(missing_ok=True)
        try:
            (out_dir / "ref").rmdir()
        except OSError:
            pass
    print(f"\ndone: {len(items) - len(failed)}/{len(items)} recordings in {time.time() - t_all:.0f} s")
    if rows:
        with open(out_dir / "results.tsv", "w") as f:
            f.write("\t".join(["uri", "duration", "ref_spk", "hyp_spk"] +
                              [f"{k}@{c:g}" for c in collars for k in ("der", "ms", "fa", "cs")]) + "\n")
            for r in rows:
                f.write("\t".join(map(str, r)) + "\n")
            for c in collars:
                f.write(f"# corpus collar {c:g}: {fmt(tot[c])}\n")
        n_ok = sum(r[2] == r[3] for r in rows)
        print(f"corpus over {len(rows)} recordings (per-recording speaker mapping, overlap scored, "
              f"weighted by reference speech):")
        for c in collars:
            print(f"  collar {c:<4g}: {fmt(tot[c])}")
        print(f"  speaker count correct in {n_ok}/{len(rows)} recordings -> {out_dir / 'results.tsv'}")
    if sweep:
        print(f"AHC threshold sweep (corpus, collar {collars[0]:g}; recordings recomputed in this run):")
        for t in sweep:
            st = tot_sweep[t]
            der = fmt(st) if st["n"] else "no reference"
            print(f"  threshold {t:<6g} (cos {1 - t * t / 2:+.3f}): {der} | speakers found {st['spk']}"
                  f"{'   <- AHC_THRESHOLD' if t == AHC_THRESHOLD else ''}")
    if failed:
        print(f"FAILED ({len(failed)}): " + ", ".join(failed))
    print(f"outputs in {out_dir}: <name>.rttm / <name>.json per recording + all.rttm"
          + (" | reference: ref/<name>.rttm + ref/all.rttm" if (out_dir / "ref").exists() else ""))
    st = engine.stats
    print(f"decoding: {st['windows']} windows, {st['tokens'] / max(st['windows'], 1):.0f} tokens / window, "
          f"{st['no_end']} without <end_{engine.V.chain[-1]}> (hit MAX_NEW_TOKENS)")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kmeans", help="fit the SSL (WavLM) k-means (SSL token stream)")
    p.add_argument("--splits", nargs="+", required=True, help=f"names from SPLITS: {', '.join(SPLITS)}")
    p = sub.add_parser("tokenize", help="windows -> 9-stream audio tokens + event targets")
    p.add_argument("--splits", nargs="+", required=True, help=f"names from SPLITS: {', '.join(SPLITS)}")
    p.add_argument("--shard", default="0/1", help="K/N: this process does sessions K, K+N, ... on GPU K "
                   "(run N processes, K = 0..N-1; always the same N for one split)")
    p = sub.add_parser("train", help="prepare whatever is missing (k-means, tokens of the stage's train + dev "
                       "splits), then train one stage (STAGES)")
    p.add_argument("--stage", required=True, choices=sorted(STAGES))
    p.add_argument("--no_prepare", action="store_true", help="skip the data check / preparation")
    p.add_argument("--prepare_only", action="store_true", help="prepare the stage's data, do not train")
    p.add_argument("--resume", action="store_true", help="continue from <stage>/checkpoints/last.ckpt")
    p.add_argument("--init_from", default=None, help="override the stage's init weights")
    p = sub.add_parser("infer", help="diarize audio files / directories / lhotse manifests, DER if references")
    p.add_argument("audio", nargs="*", help=f"audio file(s) and/or directories ({' '.join(AUDIO_EXTS)})")
    p.add_argument("--manifest", nargs="+", default=[], help="lhotse CutSet manifest(s): reference = supervisions")
    p.add_argument("--audio_root", default=None, help="folder the manifest's recording paths are relative to")
    p.add_argument("--uri", nargs="+", default=None, help="manifest: only these recording / cut ids")
    p.add_argument("--max_cuts", type=int, default=None, help="manifest: only the first N cuts")
    p.add_argument("--out_dir", default="diar_out_speechlm")
    p.add_argument("--weights", default=None, help=f"model weights (default {WEIGHTS})")
    p.add_argument("--linking", default=LINKING, choices=("ahc", "raw"))
    p.add_argument("--ref_rttm", default=None, help="audio files: RTTM file or directory of <name>.rttm")
    p.add_argument("--num_speakers", type=int, default=None, help="known number of speakers (oracle count)")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--sweep", action="store_true", help="also report the DER of every AHC_SWEEP threshold")
    p.add_argument("--save_npz", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    cfg = config()

    # DDP ranks > 0 re-run this script (Lightning launcher): only the first process prepares data
    rank0 = int(os.environ.get("LOCAL_RANK", 0)) == 0 and int(os.environ.get("NODE_RANK", 0)) == 0
    prep = args.cmd == "train" and not args.no_prepare and rank0
    check_model_dirs({"kmeans": ["ENCODEC_TAG", "SSL_TAG"], "tokenize": ["ENCODEC_TAG", "SSL_TAG"],
                      "train": ["ENCODEC_TAG", "SSL_TAG", "HF_MODEL"] if prep else ["HF_MODEL"],
                      "infer": ["ENCODEC_TAG", "SSL_TAG", "HF_MODEL"]}[args.cmd])
    if args.cmd == "kmeans":
        fit_kmeans(SPLITS, args.splits, cfg)
    elif args.cmd == "tokenize":
        Path(TOK_ROOT).mkdir(parents=True, exist_ok=True)
        if not Path(KMEANS_PATH).exists():
            sys.exit(f"{KMEANS_PATH} missing: run `kmeans --splits <train split>` first")
        V = ensure_vocab(cfg)
        try:
            k, n = (int(v) for v in args.shard.split("/"))
            assert 0 <= k < n
        except (ValueError, AssertionError):
            sys.exit(f"--shard must be K/N with 0 <= K < N, got {args.shard}")
        dev = DEVICE
        if n > 1 and torch.cuda.is_available():                             # shard K -> GPU K mod #GPUs
            dev = f"cuda:{k % torch.cuda.device_count()}"
        tz = AudioTokenizer(ENCODEC_TAG, SSL_TAG, SSL_LAYER, str(KMEANS_PATH), dev)
        for name in args.splits:
            tokenize_split(name, SPLITS[name], cfg, V, tz, shard=(k, n))
    elif args.cmd == "train":
        st = STAGES[args.stage]
        if prep:
            prepare_data(list(dict.fromkeys(st["train"] + st["dev"])), list(KMEANS_SPLITS or st["train"]), cfg)
        if not args.prepare_only:
            run_train(args.stage, cfg, args.resume, args.init_from)
    else:
        if not args.audio and not args.manifest:
            ap.error("give audio files / directories and/or --manifest")
        run_infer(args)
