"""SpeechLM diarization with activity-codec output: the approach of
vibevoice_diar_train_draft_full_v3.py moved onto the SpeechLM framework of speechlm_diar_baseline.py.

  input   (as the SpeechLM baseline, same token files) 30 s window -> 9 token streams per frame:
          8 EnCodec codebooks (24 kHz, 6 kbps, 75 frames/s) + 1 WavLM Base+ k-means stream, embedded
          with one shared table, summed, delay-interleaved (stream q shifted q steps).
  model   decoder-only HF LM (SmolLM2-1.7B), full fine-tuning. Text embeddings replaced by the
          speech / activity vocabulary.
  output  (as v3) the window's frame-level speaker activity (MAX_SPEAKERS = 8 rows at 100 fps, rows
          ordered by onset inside the window) encoded by the frozen activity RVQ codec
          (N_Q = 4 codebooks x CODEBOOK_SIZE = 128, stride 2**N_DOWN = 64 frames = 0.64 s):
          L = ceil(frames / 64) autoregressive steps (47 for 30 s), one step = the N_Q codes of
          0.64 s. Step input = sum of the N_Q code embeddings; N_Q linear heads predict the next
          step's codes in parallel (no delay, no EOS: L is known from the audio length).
            [task][<features>][delayed 9-stream audio][<tokenizer>][step 0][step 1] ... [step L-1]
          h(<tokenizer>) -> step 0, h(step t) -> step t+1.
  train   teacher-forced CE per codebook, with v3's exposure-bias fixes: input-code corruption
          (CODE_NOISE) and scheduled sampling (ss_*: a no-grad teacher-forced pass predicts every
          step, a ramped fraction of the input steps is replaced by those predictions).
          AdamW (wd 1e-6), ESPnet warm-up, grad clip 1.0, time masking of the audio tokens.
          Validation: loss / code accuracy + DER of free-running generation (decoded by the codec,
          rows matched by Hungarian assignment = vder_pit), also teacher-forced and codec-oracle DER;
          the 3 best checkpoints by vder_pit are averaged.
          Stages: "sim" (simulated) -> "adapt" (real), or "direct" (real only).
  infer   windows of 30 s every 15 s; each window: tokens -> L greedy steps -> codec decode ->
          local speaker activity (8 rows); speakers linked across windows with ReDimNet2 embeddings
          + AHC (as vibevoice_diar_infer_vc_redimnet.py).

Data: the token files are the SpeechLM baseline's (same TOK_ROOT layout, same index format): with
OUT_ROOT = the baseline's, its tokenized splits, vocab.json and k-means are reused as they are, and
splits tokenized here can be used by the baseline. Everything this script writes goes to
RUN_DIR = OUT_ROOT/activity (stage checkpoints, model_avg.pt, logs), never to the baseline's
OUT_ROOT/<stage>/; its weights are refused by this script and vice versa. The activity targets come
from the manifests' supervisions (TOK_ROOT/<split>/segs.npz, rebuilt when the manifests or the
windowing change; the windowing must stay the one the split was tokenized with). Windows were kept at tokenization only with <= 5 local
speakers (the baseline's <spk1>..<spk5>); with SPK_ID_SCOPE "window" that drops ~0.5% of real windows.

Not in v3 (token input instead of waveform input): no on-the-fly RIR / noise augmentation (the
simulated data carries its own); the LLM is fully fine-tuned (no frozen-backbone / LoRA stages).

Usage (settings are constants in the config block)
    python speechlm_diar_activity.py train --stage sim          # then --stage adapt (or: --stage direct)
        `train` first prepares whatever is missing: k-means, token files of the stage's train AND dev
        splits (one process per GPU, resumable), the activity segments; then trains.
        --prepare_only stops after the data; --no_prepare skips the check.
    python speechlm_diar_activity.py infer --manifest aishell4_cutset_test.jsonl --out_dir out_a4/ --sweep
    python speechlm_diar_activity.py infer meeting.wav --out_dir out/

Needs: torch, torchaudio, pytorch_lightning, transformers, lhotse, scipy, scikit-learn (k-means),
vector_quantize_pytorch (activity codec), the redimnet2 repo + checkpoint (linking).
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
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before CUDA init

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000                    # all audio is brought to 16 kHz first (EnCodec gets 16k -> 24k)
FPS = 100                              # frame rate of the activity / RTTM handling (10 ms)
CODEC_RATE = 24000
N_CODEC, CODEC_SIZE = 8, 1024          # EnCodec 24 kHz @ 6 kbps: 8 codebooks of 1024, 75 frames/s
N_STREAMS = N_CODEC + 1                # + 1 SSL stream
MAX_SPK = 5                            # token index: windows kept with <= 5 local speakers (baseline format)
TIME_RES = 0.1                         # token index: baseline event targets (kept for compatibility)
MAX_WIN = 30.0                         # window length (s)
TASK_NAMES = ("sad", "od", "sd")

# Activity codec (must match CODEC_CKPT)
MAX_SPEAKERS = 8                       # activity rows (codec input channels), onset-ordered
LATENT_DIM = 64
N_Q = 4
CODEBOOK_SIZE = 128
N_DOWN = 6                             # stride 2**N_DOWN = 64 frames (0.64 s)
T_MAX = int(round(MAX_WIN * FPS))      # activity frames of a full window (3000)


# ============================================================
# Token-index vocabulary: the SpeechLM baseline's (its event targets are stored in index.jsonl, so
# token files stay interchangeable with speechlm_diar_baseline.py). Not used by the model.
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


def window_targets(segs: List[Tuple[int, float, float]], dur: float, V: Vocab) -> List[int]:
    """Baseline event targets of one window (written to index.jsonl for compatibility only)."""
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



# ============================================================
# Model vocabulary: [task][<features>][<tokenizer>][codec q0..q7 x 1024][ssl x K][activity a0..a{N_Q-1} x K]
# ============================================================
class ActVocab:
    def __init__(self, n_ssl: int, n_q: int = N_Q, k: int = CODEBOOK_SIZE):
        self.n_ssl, self.n_q, self.K = int(n_ssl), int(n_q), int(k)
        self.tokens = ["<diar_activity_task>", "<features>", "<tokenizer>"]
        self.codec_off = len(self.tokens)
        self.tokens += [f"<c{q}_{i}>" for q in range(N_CODEC) for i in range(CODEC_SIZE)]
        self.ssl_off = len(self.tokens)
        self.tokens += [f"<ssl_{i}>" for i in range(self.n_ssl)]
        self.act_off = len(self.tokens)
        self.tokens += [f"<a{q}_{i}>" for q in range(self.n_q) for i in range(self.K)]
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.task = 0
        self.stream_off = np.array([self.codec_off + q * CODEC_SIZE for q in range(N_CODEC)] + [self.ssl_off],
                                   np.int64)
        self.act_stream_off = np.array([self.act_off + q * self.K for q in range(self.n_q)], np.int64)

    def __len__(self):
        return len(self.tokens)

    def meta(self) -> Dict:
        return {"n_ssl": self.n_ssl, "n_q": self.n_q, "K": self.K, "size": len(self)}


def build_prefix(tok: np.ndarray, V) -> np.ndarray:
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


def session_windows(cut, win: float, step: float, min_dur: float, scope: str,
                    max_spk: int = MAX_SPK) -> Tuple[List[Dict], int]:
    """Windows of one session with speaker segments relative to the window. scope "recording":
    speaker ids by first appearance in the whole recording; windows with a speaker beyond the
    first max_spk are dropped (paper). scope "window": ids by first appearance in the window."""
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
        if any(ids[spk] >= max_spk for spk, _, _ in segs):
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


# ============================================================
# Activity targets: per-window speaker segments from the manifests (TOK_ROOT/<split>/segs.npz)
# ============================================================
def segs_meta(spec: Dict, cfg: Dict) -> Dict:
    """What the segments of a split depend on: the manifests (path, size, mtime) and the windowing."""
    mf = []
    for m in spec["manifests"]:
        st_ = os.stat(m) if os.path.exists(m) else None
        mf.append([str(m), st_.st_size if st_ else None, int(st_.st_mtime) if st_ else None])
    return {"version": 1, "manifests": mf, "mode": spec["mode"], "max_win": MAX_WIN,
            "step": cfg["TRAIN_STEP"] if spec["mode"] == "train" else MAX_WIN, "min_win": cfg["MIN_WIN_SEC"]}


def read_segs(path: Path):
    z = np.load(path)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else None
    return z, meta


def build_segs(name: str, spec: Dict, cfg: Dict, force: bool = False) -> Path:
    """Speaker segments of every window of a split (same windows / ids as tokenize_split, no speaker
    limit), keyed by window id. Rebuilt when the manifests or the windowing changed (segs_meta);
    independent of the codec and of the tokens."""
    d = Path(cfg["TOK_ROOT"]) / name
    out = d / "segs.npz"
    meta = segs_meta(spec, cfg)
    if out.exists() and not force:
        if read_segs(out)[1] == meta:
            return out
        print(f"[{name}] manifests / windowing changed since {out} was built: rebuilding it")
    d.mkdir(parents=True, exist_ok=True)
    ids, off, seg, dur = [], [0], [], []
    for c in load_cuts(spec["manifests"], cfg["AUDIO_ROOT"]):
        wins, _ = session_windows(c, MAX_WIN, meta["step"], cfg["MIN_WIN_SEC"], cfg["SPK_ID_SCOPE"], max_spk=1 << 30)
        for w in wins:
            ids.append(f"{c.id}_{w['start']:.1f}")
            dur.append(w["dur"])
            seg += [(k, a, b) for k, a, b in w["segs"]]
            off.append(len(seg))
    tmp = d / f"segs.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.array(ids), off=np.array(off, np.int64), dur=np.array(dur, np.float64),
                 seg=np.array(seg, np.float32).reshape(-1, 3), meta=np.array(json.dumps(meta)))
    os.replace(tmp, out)
    print(f"[{name}] activity segments of {len(ids)} windows -> {out}")
    return out


def window_activity(seg: np.ndarray, n_frames: int) -> np.ndarray:
    """seg (m, 3) [speaker id, start s, end s] relative to the window -> (MAX_SPEAKERS, T_MAX) uint8,
    rows ordered by first active frame (v3 / codec convention), speakers beyond MAX_SPEAKERS dropped."""
    act = np.zeros((MAX_SPEAKERS, T_MAX), np.uint8)
    rows: Dict[int, List[Tuple[int, int]]] = {}
    for k, a, b in seg:
        fa, fb = max(0, int(round(a * FPS))), min(n_frames, int(round(b * FPS)))
        if fb > fa:
            rows.setdefault(int(k), []).append((fa, fb))
    order = sorted(rows, key=lambda k: (min(fa for fa, _ in rows[k]), k))[:MAX_SPEAKERS]
    for r, k in enumerate(order):
        for fa, fb in rows[k]:
            act[r, fa:fb] = 1
    return act


def n_window_frames(dur: float) -> int:
    return min(T_MAX, max(1, int(math.ceil(round(dur * FPS, 3)))))      # durations are stored to 1 ms


class ActWindowSet(torch.utils.data.Dataset):
    """Token windows (TOK_ROOT index files) joined with their activity (segs.npz) by window id."""

    def __init__(self, names: List[str], cfg: Dict, V: ActVocab, train: bool):
        self.files: List[Path] = []
        fid, off, n, s0, s1, dur, segs = [], [], [], [], [], [], []
        base = 0
        for name in names:
            d = Path(cfg["TOK_ROOT"]) / name
            pairs = split_files(d)
            if not pairs:
                raise FileNotFoundError(f"{d}/index*.jsonl: tokenize split {name} first")
            if not (d / "segs.npz").exists():
                raise FileNotFoundError(f"{d}/segs.npz missing: run `train` without --no_prepare")
            z, meta = read_segs(d / "segs.npz")
            if meta != segs_meta(cfg["SPLITS"][name], cfg):
                raise RuntimeError(f"[{name}] {d}/segs.npz was built from other manifests / windowing than "
                                   "the current SPLITS / TRAIN_STEP / MIN_WIN_SEC: run `train` without --no_prepare")
            where = {k: j for j, k in enumerate(z["ids"].tolist())}
            zoff, zdur, missing, moved = z["off"], z["dur"], 0, 0
            for ip, bp in pairs:                                            # one pair per tokenize shard
                f = len(self.files)
                self.files.append(bp)
                for l in open(ip):
                    r = json.loads(l)
                    j = where.get(r["id"])
                    if j is None:
                        missing += 1
                        continue
                    if abs(float(zdur[j]) - float(r["dur"])) > 1e-3:              # same id, other window
                        moved += 1
                        continue
                    fid.append(f), off.append(r["off"]), n.append(r["n"]), dur.append(r["dur"])
                    s0.append(base + zoff[j]), s1.append(base + zoff[j + 1])
            if missing or moved:
                raise RuntimeError(
                    f"[{name}] {missing + moved} token windows do not match {d}/segs.npz ({missing} unknown ids, "
                    f"{moved} with another duration): the token files were made from other manifests or "
                    "windowing (TRAIN_STEP / MIN_WIN_SEC / MAX_WIN) than the current config. Use the settings "
                    "the split was tokenized with, or re-tokenize it into another TOK_ROOT")
            segs.append(z["seg"])
            base += len(z["seg"])
            del where
        self.fid, self.off, self.n = np.array(fid, np.int32), np.array(off, np.int64), np.array(n, np.int32)
        self.s0, self.s1, self.dur = np.array(s0, np.int64), np.array(s1, np.int64), np.array(dur, np.float64)
        self.seg = np.concatenate(segs) if segs else np.zeros((0, 3), np.float32)
        self.V, self.train = V, train
        self.mask_n, self.mask_w = cfg["TIME_MASK_N"], cfg["TIME_MASK_FRAMES"]
        self._mm: Dict[int, np.memmap] = {}

    def __len__(self):
        return len(self.fid)

    def _tokens(self, f: int, off: int, n: int) -> np.ndarray:
        if f not in self._mm:                                               # opened in each worker
            self._mm[f] = np.memmap(self.files[f], dtype=np.int16, mode="r").reshape(-1, N_STREAMS)
        return np.array(self._mm[f][off:off + n])

    def __getitem__(self, i):
        n = int(self.n[i])
        tok = self._tokens(int(self.fid[i]), int(self.off[i]), n).astype(np.int64)
        if self.train and self.mask_n:                                      # SpecAugment-style time masking
            for _ in range(self.mask_n):
                w = random.randint(0, self.mask_w)
                a = random.randint(0, max(0, n - w))
                tok[a:a + w] = -1
        n_frames = n_window_frames(float(self.dur[i]))
        act = window_activity(self.seg[self.s0[i]:self.s1[i]], n_frames)
        return dict(seq=torch.from_numpy(build_prefix(tok, self.V)), act=torch.from_numpy(act), n_frames=n_frames)


def collate_act(batch: List[Dict], stride: int) -> Dict[str, torch.Tensor]:
    """Right-padded teacher-forcing batch (activity rows left as -1, filled on the GPU with the codes)
    + left-padded prefix-only copy for batched generation."""
    B = len(batch)
    P = [len(b["seq"]) for b in batch]
    n_steps = [int(math.ceil(b["n_frames"] / stride)) for b in batch]
    S_len, Lmax, P_max = max(p + k for p, k in zip(P, n_steps)), max(n_steps), max(P)
    seq = torch.full((B, S_len, N_STREAMS), -1, dtype=torch.long)
    att = torch.zeros((B, S_len), dtype=torch.long)
    act_pos = torch.zeros((B, Lmax), dtype=torch.long)
    tgt_pos = torch.zeros((B, Lmax), dtype=torch.long)
    gen_seq = torch.full((B, P_max, N_STREAMS), -1, dtype=torch.long)
    gen_att = torch.zeros((B, P_max), dtype=torch.long)
    for i, b in enumerate(batch):
        p, k = P[i], n_steps[i]
        seq[i, :p] = b["seq"]
        att[i, :p + k] = 1
        act_pos[i, :k] = torch.arange(p, p + k)
        tgt_pos[i, :k] = torch.arange(p - 1, p + k - 1)                    # h(<tokenizer>) -> a_0, h(a_t) -> a_{t+1}
        gen_seq[i, P_max - p:] = b["seq"]
        gen_att[i, P_max - p:] = 1
    return dict(seq=seq, att=att, act_pos=act_pos, tgt_pos=tgt_pos,
                n_steps=torch.tensor(n_steps, dtype=torch.long),
                n_frames=torch.tensor([b["n_frames"] for b in batch], dtype=torch.long),
                activity=torch.stack([b["act"] for b in batch]), gen_seq=gen_seq, gen_att=gen_att)


# ============================================================
# Activity codec (from v3; frozen): conv autoencoder with RVQ bottleneck
# ============================================================
def _channels(n_down: int) -> List[int]:
    # n_down=5 -> [16, 32, 64, 128, 256] (same as A_codec_train.py)
    return [16 * 2 ** i for i in range(n_down - 1)] + [256]


class Encoder(nn.Module):
    """(B, S, T) -> (B, 256, T / 2**n_down). T must be a multiple of 2**n_down."""
    def __init__(self, in_channels: int, n_down: int = 5):
        super().__init__()
        layers, c_in = [], in_channels
        for i, c_out in enumerate(_channels(n_down)):
            k, p = (5, 2) if i == 0 else (3, 1)
            layers += [nn.Conv1d(c_in, c_out, kernel_size=k, stride=2, padding=p), nn.SiLU()]
            c_in = c_out
        self.conv_block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)


class Decoder(nn.Module):
    """(B, 256, T / 2**n_down) -> logits (B, S, T). ConvTranspose(k=4, s=2, p=1) = exact 2x."""
    def __init__(self, out_channels: int, n_down: int = 5):
        super().__init__()
        self.input_norm = nn.Sequential(nn.LayerNorm(256), nn.SiLU())
        outs = list(reversed(_channels(n_down)[:-1])) + [16]       # n_down=5 -> 128,64,32,16,16
        layers, c_in = [], 256
        for c_out in outs:
            layers += [nn.ConvTranspose1d(c_in, c_out, kernel_size=4, stride=2, padding=1), nn.SiLU()]
            c_in = c_out
        layers += [
            nn.Conv1d(16, 16, kernel_size=5, stride=1, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, out_channels, kernel_size=3, stride=1, padding=1),
        ]
        self.deconv_block = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.input_norm(z.transpose(1, 2)).transpose(1, 2)
        return self.deconv_block(z)


class ActivityRVQCodec(nn.Module):
    def __init__(self, max_speakers: int = 4, latent_dim: int = 64,
                 n_q: int = 8, codebook_size: int = 1024, n_down: int = 5):
        super().__init__()
        from vector_quantize_pytorch import ResidualVQ
        self.max_speakers = max_speakers
        self.stride = 2 ** n_down
        self.encoder = Encoder(in_channels=max_speakers, n_down=n_down)
        self.pre_vq = nn.Conv1d(256, latent_dim, kernel_size=1)
        self.quantizer = ResidualVQ(
            num_quantizers=n_q, dim=latent_dim, codebook_size=codebook_size,
            kmeans_init=True,
            kmeans_iters=100,
            dead_code_threshold_ratio=0.1,
            decay=0.99,
            quantize_dropout=True,
            quantize_dropout_cutoff_index=0,
        )
        self.post_vq = nn.Conv1d(latent_dim, 256, kernel_size=1)
        self.decoder = Decoder(out_channels=max_speakers, n_down=n_down)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        pad = (-x.shape[-1]) % self.stride
        return F.pad(x, (0, pad)) if pad else x

    def _decode_latent(self, q: torch.Tensor, T: int) -> torch.Tensor:
        return self.decoder(self.post_vq(q.transpose(1, 2)))[..., :T]

    def forward(self, x: torch.Tensor):
        T = x.shape[-1]
        z = self.pre_vq(self.encoder(self._pad(x))).transpose(1, 2)        # (B, L, D)
        quantized, indices, commit_loss = self.quantizer(z)
        logits = self._decode_latent(quantized, T)
        return logits, indices, commit_loss.sum()

    def logits_from_indices(self, indices: torch.Tensor, T: int) -> torch.Tensor:
        """Codes (B, L, k<=n_q) -> logits (B, S, T); fewer codebooks = lower bit-rate."""
        return self._decode_latent(self.quantizer.get_output_from_indices(indices), T)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Activity (B, S, T) -> codes (B, L, n_q). Call in eval mode."""
        z = self.pre_vq(self.encoder(self._pad(x))).transpose(1, 2)
        _, indices, _ = self.quantizer(z)
        return indices

    @torch.no_grad()
    def decode(self, indices: torch.Tensor, T: Optional[int] = None) -> torch.Tensor:
        """Codes (B, L, n_q) -> activity probabilities (B, S, T)."""
        T = T if T is not None else indices.shape[1] * self.stride
        return torch.sigmoid(self.logits_from_indices(indices, T))


def load_codec(ckpt_path: str, **codec_kwargs) -> ActivityRVQCodec:
    codec = ActivityRVQCodec(**codec_kwargs)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    codec_state = {k[len("codec."):]: v for k, v in state.items() if k.startswith("codec.")} or state
    codec.load_state_dict(codec_state)
    return codec.eval()


# ============================================================
# Metrics (from v3): frame DER with aligned rows, onset ordering, Hungarian row matching
# ============================================================
def frame_der_stats(pred: torch.Tensor, ref: torch.Tensor):
    """Frame-level diarization errors with rows already aligned (no collar).

    pred, ref: (B, S, T) binary. Returns per-sample sums (ms, fa, cs, ref_speech), each (B,).
    """
    pred, ref = pred > 0.5, ref > 0.5
    n_ref = ref.sum(1).float()
    n_sys = pred.sum(1).float()
    n_cor = (pred & ref).sum(1).float()
    ms = (n_ref - n_sys).clamp(min=0).sum(-1)
    fa = (n_sys - n_ref).clamp(min=0).sum(-1)
    cs = (torch.minimum(n_ref, n_sys) - n_cor).sum(-1)
    return ms, fa, cs, n_ref.sum(-1)


def onset_sort(x: torch.Tensor) -> torch.Tensor:
    """Batched ``_order_rows_by_onset``: (B, S, T) bool -> rows sorted by first active frame
    (silent rows last). Replaces the 8! permutation search: prediction and reference are both
    onset-ordered, then compared row by row (an upper bound on the permutation-invariant DER)."""
    T = x.shape[-1]
    onset = torch.where(x.any(-1), x.float().argmax(-1), torch.full_like(x[..., 0], T, dtype=torch.long))
    order = torch.argsort(onset, dim=1, stable=True)
    return x.gather(1, order[..., None].expand_as(x))


def pit_align(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Permute the rows of pred (B, S, T) bool to best match ref: Hungarian assignment that
    maximises co-active frames (the md-eval speaker mapping). ~1 ms per sample on CPU."""
    from scipy.optimize import linear_sum_assignment
    # exact integer co-activity counts (an einsum under bf16 autocast returns bf16, which
    # .numpy() rejects and which rounds counts > 256)
    ov = (pred[:, :, None] & ref[:, None]).sum(-1).cpu().numpy()          # (B, S_pred, S_ref)
    out = torch.zeros_like(pred)
    for b in range(pred.shape[0]):
        rows, cols = linear_sum_assignment(-ov[b])
        out[b, torch.as_tensor(cols, device=pred.device)] = pred[b, torch.as_tensor(rows, device=pred.device)]
    return out


# ============================================================
# Model: HF decoder-only LM over summed multi-stream embeddings, N_Q activity heads
# ============================================================
class SpeechLMAct(nn.Module):
    """Prefix (9 audio streams per position) and activity steps (N_Q codes per position) share one
    embedding table; a position's tokens are embedded and summed. One linear head per codebook
    (K classes) predicts the next step's codes (v3's act_heads)."""

    def __init__(self, hf_tag: str, V: ActVocab, grad_ckpt: bool = True, attn: str = "sdpa",
                 pretrained: bool = True, head_hidden: int = 0, head_dropout: float = 0.0):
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
        self.V, self.n_q, self.K = V, V.n_q, V.K
        self.emb = nn.Embedding(len(V), d)
        nn.init.normal_(self.emb.weight, std=0.02)

        def head():
            if head_hidden <= 0:
                return nn.Linear(d, self.K)
            return nn.Sequential(nn.Linear(d, head_hidden), nn.GELU(), nn.Dropout(head_dropout),
                                 nn.Linear(head_hidden, self.K))
        self.heads = nn.ModuleList(head() for _ in range(self.n_q))
        self.register_buffer("act_off", torch.as_tensor(V.act_stream_off), persistent=False)
        if grad_ckpt:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def embed(self, seq: torch.Tensor) -> torch.Tensor:
        m = (seq >= 0).unsqueeze(-1)
        return (self.emb(seq.clamp(min=0)) * m).sum(2)                      # sum over the streams

    def head_logits(self, h: torch.Tensor) -> torch.Tensor:
        """h (..., d) -> logits (..., n_q, K) fp32."""
        h = h.to(next(self.heads.parameters()).dtype)
        return torch.stack([hd(h) for hd in self.heads], dim=-2).float()

    def step_row(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, n_q) -> one sequence position (B, 1, N_STREAMS) of vocab ids."""
        row = torch.full((codes.shape[0], 1, N_STREAMS), -1, dtype=torch.long, device=codes.device)
        row[:, 0, :self.n_q] = codes + self.act_off
        return row

    def forward(self, b: Dict[str, torch.Tensor], codes: torch.Tensor, zero_audio: bool = False) -> torch.Tensor:
        """Teacher forcing. codes (B, >=Lmax, n_q) input codes -> logits (B, Lmax, n_q, K)."""
        act_pos, tgt_pos, n_steps = b["act_pos"], b["tgt_pos"], b["n_steps"]
        Lmax = act_pos.shape[1]
        seq = b["seq"].clone()
        valid = torch.arange(Lmax, device=seq.device)[None] < n_steps[:, None]
        bi, ti = valid.nonzero(as_tuple=True)
        seq[bi, act_pos[bi, ti], :self.n_q] = codes[:, :Lmax].clamp(min=0)[bi, ti] + self.act_off
        if zero_audio:                                                      # diagnostic: no audio content
            audio = (seq >= self.V.codec_off) & (seq < self.V.act_off)
            seq = seq.masked_fill(audio, -1)
        h = self.lm(inputs_embeds=self.embed(seq), attention_mask=b["att"], use_cache=False).last_hidden_state
        h = h.gather(1, tgt_pos[..., None].expand(-1, -1, h.shape[-1]))
        return self.head_logits(h)

    @torch.no_grad()
    def generate(self, gen_seq: torch.Tensor, gen_att: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Left-padded prefixes -> greedy codes (B, n_steps, n_q). No EOS: exactly n_steps steps."""
        pos = (gen_att.long().cumsum(-1) - 1).clamp(min=0)
        out = self.lm(inputs_embeds=self.embed(gen_seq), attention_mask=gen_att, position_ids=pos, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        nxt, mask = pos[:, -1:] + 1, gen_att
        B = gen_seq.shape[0]
        codes = torch.zeros((B, n_steps, self.n_q), dtype=torch.long, device=gen_seq.device)
        for t in range(n_steps):
            step = self.head_logits(h).argmax(-1)                           # (B, n_q)
            codes[:, t] = step
            if t == n_steps - 1:
                break
            mask = torch.cat([mask, mask.new_ones(B, 1)], dim=1)
            out = self.lm(inputs_embeds=self.embed(self.step_row(step)), attention_mask=mask, position_ids=nxt,
                          past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
            nxt = nxt + 1
        return codes


def warmup_lr(step: int, warmup: int) -> float:
    """ESPnet WarmupLR: linear warm-up to the peak at `warmup` steps, then ~ 1/sqrt(step)."""
    s = step + 1
    return warmup ** 0.5 * min(s ** -0.5, s * warmup ** -1.5)


def average_checkpoints(paths: List[str], out: Path):
    """Average the model weights of Lightning checkpoints (the best by vder_pit)."""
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


def load_weights(model: SpeechLMAct, path: str):
    """Weights of this script's model (model_avg.pt or a Lightning checkpoint of it). Refuses the
    SpeechLM baseline's weights and weights trained with another activity codec layout."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in sd:                                                  # a Lightning checkpoint
        sd = {k[len("model."):]: v for k, v in sd["state_dict"].items() if k.startswith("model.")}
    heads = sorted({int(k.split(".")[1]) for k in sd if k.startswith("heads.")})
    if not heads:
        raise RuntimeError(f"{path} has no activity heads: not a speechlm_diar_activity.py model "
                           "(a speechlm_diar_baseline.py checkpoint?)")
    k_out = sd[f"heads.0.{'weight' if 'heads.0.weight' in sd else '3.weight'}"].shape[0]
    if len(heads) != model.n_q or k_out != model.K or sd["emb.weight"].shape[0] != model.emb.weight.shape[0]:
        raise RuntimeError(f"{path} was trained with {len(heads)} codebooks x {k_out} codes "
                           f"(vocabulary {sd['emb.weight'].shape[0]}); the config has N_Q={model.n_q}, "
                           f"CODEBOOK_SIZE={model.K} (vocabulary {model.emb.weight.shape[0]})")
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    missing = [k for k in missing if "embed_tokens" not in k]
    if missing or unexpected:
        raise RuntimeError(f"weights {path}: missing {missing[:5]}, unexpected {unexpected[:5]} "
                           "(HEAD_HIDDEN / HF_MODEL as in training?)")
    info = Path(path).with_suffix(".json")                                # model_avg.json next to model_avg.pt
    if info.exists():
        trained = json.load(open(info)).get("codec_ckpt")
        if trained and Path(trained).name != Path(str(CODEC_CKPT)).name:
            print(f"WARNING: {path} was trained on the codes of {trained}, CODEC_CKPT is {CODEC_CKPT}: "
                  "the codes only mean the same with the same codec")


@torch.no_grad()
def silence_codes(codec: "ActivityRVQCodec", device) -> torch.Tensor:
    """(n_q,) codes of an all-silent stretch (middle step: no edge effects)."""
    zeros = torch.zeros((1, codec.max_speakers, 8 * codec.stride), device=device)
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        c = codec.encode(zeros)
    return c[0, c.shape[1] // 2].clamp(min=0)


# ============================================================
# Inference: one window -> local speaker activity (MAX_SPEAKERS rows)
# ============================================================
class ActEngine:
    """run_window(16 kHz audio) -> (MAX_SPEAKERS, frames at 100 fps) activity probabilities.
    Same interface as DiarEngine, so the VC linking pipeline is reused unchanged."""
    n_spk = MAX_SPEAKERS

    def __init__(self, model: SpeechLMAct, tokenizer: "AudioTokenizer", V: ActVocab, codec: "ActivityRVQCodec",
                 device: str):
        self.m, self.tz, self.V, self.codec, self.device = model, tokenizer, V, codec, device
        self.stats = dict(windows=0, steps=0)

    @torch.inference_mode()
    def run_window(self, audio: np.ndarray) -> np.ndarray:
        F_out = int(math.ceil(len(audio) * FPS / SAMPLE_RATE))
        nz = np.flatnonzero(audio)                                          # strip zero padding of the last window
        n = max(int(nz[-1]) + 1 if len(nz) else 0, SAMPLE_RATE)
        x = audio[:n]
        T = n_window_frames(len(x) / SAMPLE_RATE)
        L = int(math.ceil(T / self.codec.stride))
        seq = torch.from_numpy(build_prefix(self.tz(x), self.V))[None].to(self.device)
        att = torch.ones(seq.shape[:2], dtype=torch.long, device=self.device)
        codes = self.m.generate(seq, att, L)
        with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            probs = self.codec.decode(codes, L * self.codec.stride)[0, :, :T].float().cpu().numpy()
        out = np.zeros((MAX_SPEAKERS, F_out), np.float32)
        k = min(T, F_out)
        out[:, :k] = probs[:, :k]
        self.stats["windows"] += 1
        self.stats["steps"] += L
        return out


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
# Data preparation (k-means, token files, activity segments): run by `train` for whatever is missing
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
    """The token index vocabulary (TOK_ROOT/vocab.json, shared with speechlm_diar_baseline.py)."""
    vp = Path(cfg["TOK_ROOT"]) / "vocab.json"
    V = Vocab(cfg["N_SSL"], tuple(cfg["TASK_CHAIN"]))
    if vp.exists():
        old = Vocab.load(vp)
        if (old.n_ssl, old.chain) != (V.n_ssl, V.chain):
            sys.exit(f"{vp} was built with n_ssl={old.n_ssl}, chain={old.chain}: set N_SSL / TASK_CHAIN to match")
        return old
    vp.parent.mkdir(parents=True, exist_ok=True)
    tmp = vp.with_name(f"vocab.json.{os.getpid()}")                        # atomic: shards may start together
    V.save(tmp)
    os.replace(tmp, vp)
    return V


def act_vocab(cfg: Dict) -> ActVocab:
    vp = Path(cfg["TOK_ROOT"]) / "vocab.json"
    if not vp.exists():
        raise FileNotFoundError(f"{vp} missing: run `train` without --no_prepare (it tokenizes first)")
    return ActVocab(Vocab.load(vp).n_ssl, cfg["N_Q"], cfg["CODEBOOK_SIZE"])


def _tokenize_worker(k: int, n: int, names: List[str], cfg: Dict):
    """One tokenize shard (sessions k, k+n, ...) on GPU k mod #GPUs."""
    dev = f"cuda:{k % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    V = Vocab.load(Path(cfg["TOK_ROOT"]) / "vocab.json")
    tz = LazyTokenizer(cfg, dev)
    for name in names:
        tokenize_split(name, cfg["SPLITS"][name], cfg, V, tz, shard=(k, n))


def prepare_data(names: List[str], kmeans_names: List[str], cfg: Dict):
    """k-means (if missing) -> vocab.json -> tokens of every split in `names` -> activity segments.
    Resumable: finished sessions are skipped, so this is cheap when everything is already there.
    Tokenizes on TOK_PROCS processes (0 = one per GPU)."""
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
    for name in names:
        build_segs(name, cfg["SPLITS"][name], cfg)
    print("[prepare] data ready")


# ============================================================
# Training (one stage per launch)
# ============================================================
DER_NAMES = ("gen", "pit", "tf", "oracle", "spk1", "spk2", "spk3p", "pit_spk1", "pit_spk2", "pit_spk3p")


def run_train(stage: str, cfg: Dict, resume: bool, init_from: Optional[str]):
    import functools
    import pytorch_lightning as L
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from pytorch_lightning.strategies import DDPStrategy
    from pytorch_lightning.utilities import rank_zero_info

    st = dict(cfg["STAGES"][stage])
    V = act_vocab(cfg)
    codec = load_codec(cfg["CODEC_CKPT"], max_speakers=cfg["MAX_SPEAKERS"], latent_dim=cfg["LATENT_DIM"],
                       n_q=cfg["N_Q"], codebook_size=cfg["CODEBOOK_SIZE"], n_down=cfg["N_DOWN"])
    stride = codec.stride
    stage_dir = Path(cfg["RUN_DIR"]) / stage
    train_set = ActWindowSet(st["train"], cfg, V, train=True)
    dev_set = ActWindowSet(st["dev"], cfg, V, train=False)
    print(f"[{stage}] train windows {len(train_set)} | dev windows {len(dev_set)} | activity {MAX_SPEAKERS} rows, "
          f"codec {cfg['N_Q']} x {cfg['CODEBOOK_SIZE']}, stride {stride} ({math.ceil(T_MAX / stride)} steps / window)")
    dl = dict(collate_fn=functools.partial(collate_act, stride=stride), num_workers=cfg["NUM_WORKERS"],
              pin_memory=True, persistent_workers=cfg["NUM_WORKERS"] > 0)
    train_dl = torch.utils.data.DataLoader(train_set, batch_size=cfg["BATCH_SIZE"], shuffle=True, drop_last=True, **dl)
    dev_dl = torch.utils.data.DataLoader(dev_set, batch_size=cfg["BATCH_SIZE"], shuffle=False, **dl)

    class LitAct(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = SpeechLMAct(cfg["HF_MODEL"], V, grad_ckpt=cfg["GRAD_CKPT"], attn=cfg["ATTN"],
                                     head_hidden=cfg["HEAD_HIDDEN"], head_dropout=cfg["HEAD_DROPOUT"])
            self.codec = codec
            for p in self.codec.parameters():
                p.requires_grad = False
            self.model.train()                                             # from_pretrained returns eval mode and
            self.codec.eval()                                              # Lightning keeps the modes it finds
            w = torch.ones(V.n_q) if cfg["CB_WEIGHTS"] is None else torch.tensor(list(cfg["CB_WEIGHTS"]), dtype=torch.float)
            assert w.numel() == V.n_q, "CB_WEIGHTS must have N_Q entries"
            self.register_buffer("cb_w", w / w.sum(), persistent=False)
            self._silence = None
            self._pit_ok = True
            self._total = 1

        def train(self, mode: bool = True):                                # frozen codec: no RVQ EMA updates
            super().train(mode)
            self.codec.eval()
            return self

        # ---------------- targets (v3) ----------------
        @torch.no_grad()
        def _targets(self, b):
            """codes (B, Lmax, n_q) ground truth; tgt = codes with steps >= n_steps set to -100."""
            with torch.autocast(device_type=self.device.type, enabled=False):   # exact fp32 RVQ codes
                codes = self.codec.encode(b["activity"].float())               # (B, L_grid, n_q)
            Lmax = int(b["act_pos"].shape[1])
            if codes.shape[1] < Lmax:
                codes = F.pad(codes, (0, 0, 0, Lmax - codes.shape[1]))
            codes = codes[:, :Lmax].clamp(min=0)
            is_code = torch.arange(Lmax, device=codes.device)[None] < b["n_steps"][:, None]
            return codes, codes.masked_fill(~is_code[..., None], -100)

        def _pad_silence(self, codes, n_steps):
            if self._silence is None:
                self._silence = silence_codes(self.codec, self.device)
            pad = torch.arange(codes.shape[1], device=codes.device)[None] >= n_steps[:, None]
            return torch.where(pad[..., None], self._silence.to(codes.device), codes)

        def _corrupt(self, codes):
            """Teacher-forcing inputs: each code replaced by a random one with prob CODE_NOISE."""
            p = float(cfg["CODE_NOISE"])
            if p <= 0:
                return codes
            flip = torch.rand(codes.shape, device=codes.device) < p
            return torch.where(flip, torch.randint_like(codes, V.K), codes)

        def _ss_prob(self) -> float:
            """0 until ss_start, linear ramp to ss_max at ss_end (fractions of the stage's steps)."""
            if st.get("ss_max", 0) <= 0:
                return 0.0
            prog = self.global_step / max(1, self._total)
            a, e = st["ss_start"], st["ss_end"]
            ramp = 1.0 if e <= a else (prog - a) / (e - a)
            return float(st["ss_max"]) * min(1.0, max(0.0, ramp))

        @torch.no_grad()
        def _scheduled_inputs(self, b, codes, p: float):
            """Replace a random fraction p of the input steps (all codebooks of a step together) with
            the model's own predictions; pass j predicts from the inputs mixed by pass j-1."""
            valid = torch.arange(codes.shape[1], device=codes.device)[None] < b["n_steps"][:, None]
            mask = (torch.rand(codes.shape[:2], device=codes.device) < p) & valid
            if not bool(mask.any()):
                return codes
            inp = codes
            for _ in range(max(1, int(st.get("ss_passes", 1)))):
                logits = self.model(b, inp)                                # logits[:, t] predicts a_t
                temp = float(st.get("ss_temperature", 0.0))
                pred = (torch.distributions.Categorical(logits=logits / temp).sample() if temp > 0
                        else logits.argmax(-1))
                inp = torch.where(mask[..., None], pred, codes)
            return inp

        def _loss(self, logits, tgt):
            per_cb = torch.stack([F.cross_entropy(logits[:, :, k].reshape(-1, V.K), tgt[:, :, k].reshape(-1),
                                                  ignore_index=-100) for k in range(V.n_q)])
            return (per_cb * self.cb_w).sum(), per_cb

        @torch.no_grad()
        def _acc(self, logits, tgt) -> torch.Tensor:
            pred, valid = logits.argmax(-1), tgt != -100
            return torch.stack([(pred[..., k][valid[..., k]] == tgt[..., k][valid[..., k]]).float().mean()
                                for k in range(V.n_q)])

        def training_step(self, b, i):
            codes, tgt = self._targets(b)
            p = self._ss_prob()
            inp = self._scheduled_inputs(b, codes, p) if p > 0 else codes
            logits = self.model(b, self._corrupt(inp))
            loss, _ = self._loss(logits, tgt)
            acc = self._acc(logits, tgt)
            self.log("tl", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log("tacc0", acc[0], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log("tacc", acc.mean(), on_step=True, on_epoch=True, sync_dist=True)
            if p > 0:
                self.log("ss_p", p, on_step=True, on_epoch=False, prog_bar=True)
            return loss

        # ---------------- validation (v3 diagnostics) ----------------
        def on_validation_epoch_start(self):
            self._der = torch.zeros(len(DER_NAMES), 4, device=self.device)     # [ms, fa, cs, ref]
            self._noaud = torch.zeros(3, device=self.device)                    # [correct audio, correct no-audio, n]

        @torch.no_grad()
        def _decode_der(self, codes, b, name: str, by_spk: bool = False):
            T_grid = b["activity"].shape[-1]
            L_ = codes.shape[1]
            codes = self._pad_silence(codes, b["n_steps"])
            with torch.autocast(device_type=self.device.type, enabled=False):
                logits = self.codec.logits_from_indices(codes, L_ * stride).float()
            T = min(T_grid, logits.shape[-1])
            logits = F.pad(logits[..., :T], (0, T_grid - T), value=-1.0)
            keep = (torch.arange(T_grid, device=logits.device)[None] < b["n_frames"][:, None])[:, None]
            raw = (logits > 0) & keep
            ref = onset_sort((b["activity"] > 0) & keep)
            stats = torch.stack(frame_der_stats(onset_sort(raw), ref), dim=-1)  # (B, 4)
            self._der[DER_NAMES.index(name)] += stats.sum(0)
            if not by_spk:
                return
            n_spk = ref.any(-1).sum(1)
            groups = (("spk1", n_spk <= 1), ("spk2", n_spk == 2), ("spk3p", n_spk >= 3))
            for nm, m in groups:
                self._der[DER_NAMES.index(nm)] += stats[m].sum(0)
            if self._pit_ok:
                try:
                    pit = torch.stack(frame_der_stats(pit_align(raw, ref), ref), dim=-1)
                except ImportError as err:
                    rank_zero_info(f"vder_pit disabled (scipy missing): {err}")
                    self._pit_ok = False
                    return
                self._der[DER_NAMES.index("pit")] += pit.sum(0)
                for nm, m in groups:
                    self._der[DER_NAMES.index("pit_" + nm)] += pit[m].sum(0)

        def validation_step(self, b, i):
            codes, tgt = self._targets(b)
            logits = self.model(b, codes)
            loss, _ = self._loss(logits, tgt)
            acc = self._acc(logits, tgt)
            n = int(b["n_steps"].sum())
            self.log("vl", loss, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=n)
            self.log("vacc", acc.mean(), on_epoch=True, sync_dist=True, batch_size=n)
            for k in range(V.n_q):
                self.log(f"vacc_cb{k}", acc[k], on_epoch=True, sync_dist=True, batch_size=n)
            if i < cfg["NOAUDIO_BATCHES"]:                                 # does the model use the audio?
                pn = self.model(b, codes, zero_audio=True).argmax(-1)
                valid = tgt != -100
                self._noaud += torch.stack([(logits.argmax(-1)[valid] == tgt[valid]).sum(),
                                            (pn[valid] == tgt[valid]).sum(), valid.sum()]).float()
            if i < max(1, cfg["VAL_GEN_BATCHES"]):
                self._decode_der(codes, b, "oracle")                          # codec upper bound
                self._decode_der(logits.argmax(-1), b, "tf")                  # teacher-forced argmax
                gen = self.model.generate(b["gen_seq"], b["gen_att"], int(b["n_steps"].max()))
                self._decode_der(gen, b, "gen", by_spk=True)                  # free-running
            return loss

        def on_validation_epoch_end(self):
            der = self.trainer.strategy.reduce(self._der, reduce_op="sum")
            noaud = self.trainer.strategy.reduce(self._noaud, reduce_op="sum")
            out = {}
            for j, name in enumerate(DER_NAMES):
                ms, fa, cs, ref = der[j].tolist()
                if ref <= 0:
                    continue
                out["vder" if name == "gen" else f"vder_{name}"] = 100 * (ms + fa + cs) / ref
                if name == "gen":
                    out.update(vms=100 * ms / ref, vfa=100 * fa / ref, vcs=100 * cs / ref)
            if "vder_pit" not in out:                                      # checkpoints monitor vder_pit
                out["vder_pit"] = out.get("vder", 100.0)
            ca, cn, nn_ = noaud.tolist()
            if nn_ > 0:
                out.update(vacc_audio=ca / nn_, vacc_noaudio=cn / nn_)
            for k, v in out.items():
                self.log(k, v, prog_bar=k in ("vder", "vder_pit"))

        def configure_optimizers(self):
            params = [p for p in self.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=cfg["WEIGHT_DECAY"])
            self._total = max(1, int(self.trainer.estimated_stepping_batches))   # scheduled-sampling ramp
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_lr(s, cfg["WARMUP_STEPS"]))
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

    lit = LitAct()
    n_train = sum(p.numel() for p in lit.parameters() if p.requires_grad)
    print(f"[{stage}] trainable parameters: {n_train:,}")
    init = init_from or st.get("init_from")
    if init and not resume:
        if not Path(init).exists():
            raise FileNotFoundError(f"init weights not found: {init} (train the previous stage first)")
        load_weights(lit.model, init)
        print(f"[{stage}] initialised from {init}")
    ckpt_dir = stage_dir / "checkpoints"
    best = ModelCheckpoint(dirpath=str(ckpt_dir), filename="ep{epoch}-st{step}-der{vder_pit:.2f}", monitor="vder_pit",
                           mode="min", save_top_k=cfg["AVERAGE_TOP_K"], save_weights_only=True,
                           auto_insert_metric_name=False)
    callbacks = [best, LearningRateMonitor("step")]
    if cfg["SAVE_LAST_FULL"]:                                               # optimizer state too, for --resume
        callbacks.append(ModelCheckpoint(dirpath=str(ckpt_dir), save_top_k=0, save_last=True))
    n_gpu = torch.cuda.device_count()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    trainer = L.Trainer(accelerator="gpu", devices=max(1, n_gpu),
                        strategy=DDPStrategy(find_unused_parameters=False) if n_gpu > 1 else "auto",
                        precision=cfg["PRECISION"], max_epochs=st["epochs"],
                        accumulate_grad_batches=cfg["ACCUM"], gradient_clip_val=cfg["GRAD_CLIP"],
                        val_check_interval=1.0 if cfg["QUICK"] else st.get("val_check_interval", 1.0),
                        num_sanity_val_steps=0, log_every_n_steps=20, callbacks=callbacks,
                        logger=TensorBoardLogger(str(Path(cfg["RUN_DIR"]) / "log"), name="speechlm_diar_act",
                                                 version=stage),
                        limit_train_batches=cfg["QUICK"] or None, limit_val_batches=cfg["QUICK"] or None)
    last = ckpt_dir / "last.ckpt"
    trainer.fit(lit, train_dl, dev_dl, ckpt_path=str(last) if resume and last.exists() else None)
    if trainer.is_global_zero:
        paths = sorted(best.best_k_models, key=lambda p: float(best.best_k_models[p]))
        print(f"[{stage}] best checkpoints (vder_pit): " + ", ".join(Path(p).name for p in paths))
        if paths:
            average_checkpoints(paths, stage_dir / "model_avg.pt")
            json.dump({"model": "speechlm-activity", "hf_model": cfg["HF_MODEL"], "vocab": V.meta(),
                       "codec_ckpt": str(cfg["CODEC_CKPT"]), "codec": {k: cfg[k] for k in (
                           "MAX_SPEAKERS", "LATENT_DIM", "N_Q", "CODEBOOK_SIZE", "N_DOWN")},
                       "head_hidden": cfg["HEAD_HIDDEN"], "checkpoints": paths},
                      open(stage_dir / "model_avg.json", "w"), indent=1)


# ============================================================
# Config
# ============================================================
# OUT_ROOT can be the SpeechLM baseline's: TOK_ROOT (token files, vocab.json, k-means) is then shared
# and reused, while everything this script writes (stage checkpoints, model_avg.pt, logs) goes to
# RUN_DIR, so the baseline's OUT_ROOT/<stage>/ folders are never touched.
OUT_ROOT = Path("/kaggle/working/speechlm_diar")                 # same as speechlm_diar_baseline.py
TOK_ROOT = OUT_ROOT / "tok"                                      # shared with the baseline (same format)
RUN_DIR = OUT_ROOT / "activity"                                  # this approach: <stage>/checkpoints, model_avg.pt, log/
AUDIO_ROOT = None                               # prefix for recording paths in the manifests (None = as-is)
MONO = "ch0"                                    # channel 0 (AMI: give the IHM-Mix / SDM manifests you train on)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Datasets: name -> lhotse CutSet manifests (session-level cuts with speaker supervisions).
# mode "train": 30 s windows every 10 s; "eval": non-overlapping 30 s windows. Keep the names /
# manifests / windowing of the baseline when TOK_ROOT is shared (the token files are found by name).
SPLITS = {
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
SPK_ID_SCOPE = "window"                         # token index: local speaker ids (the activity rows are onset-ordered anyway)
TASK_CHAIN = ("sad", "od", "sd")                # token index format (baseline); not used by this model

# Audio tokens (as the baseline; local folders of downloaded HF models, nothing is downloaded)
ENCODEC_TAG = "/home/voice/data/voice/voice-models/encodec_24khz"       # facebook/encodec_24khz, 6 kbps = 8 codebooks
SSL_TAG = "/home/voice/data/voice/voice-models/wavlm-base-plus"        # microsoft/wavlm-base-plus
SSL_LAYER = 8
N_SSL = 1000
KMEANS_PATH = TOK_ROOT / f"{Path(SSL_TAG).name}_l{SSL_LAYER}_k{N_SSL}.npy"
KMEANS_HOURS = 20.0
TOK_BATCH = 32                                  # 30 s windows per EnCodec / WavLM forward (lower if OOM)
TOK_PROCS = 3                                   # tokenize processes run by `train` (0 = one per GPU; >1 on one GPU overlaps audio decoding)
KMEANS_SPLITS = None                            # splits a missing k-means is fitted on (None = the stage's train splits)

# Activity codec checkpoint (A_codec_train*.py), trained with MAX_SPEAKERS / LATENT_DIM / N_Q / CODEBOOK_SIZE / N_DOWN above
CODEC_CKPT = "/kaggle/input/datasets/ngcthun/a-codec-ckpt/ActivityCodec-nq4-k128-down6.ckpt"

# Model
HF_MODEL = "/home/voice/data/voice/voice-models/SmolLM2-1.7B"          # HuggingFaceTB/SmolLM2-1.7B
ATTN = "sdpa"                                   # "flash_attention_2" if installed
GRAD_CKPT = False                               # B200 (192 GB): not needed at batch 16; True if OOM
HEAD_HIDDEN = 0                                 # 0 = linear heads (v3); e.g. 1024 = per-codebook MLP
HEAD_DROPOUT = 0.1

# Optimisation
WEIGHT_DECAY = 1e-6
WARMUP_STEPS = 4000
GRAD_CLIP = 1.0
BATCH_SIZE, ACCUM = 16, 1                       # windows per GPU x accumulation (8, 2 if OOM)
TIME_MASK_N, TIME_MASK_FRAMES = 2, 30           # time masking of the audio tokens: 2 spans of <= 0.4 s
PRECISION = "bf16-mixed"
NUM_WORKERS = 8
CB_WEIGHTS = None                               # loss weight per codebook (None = uniform)
CODE_NOISE = 0.1                                # prob. of replacing each teacher-forced input code by a random one
VAL_GEN_BATCHES = 20                            # dev batches decoded per validation (free-running / teacher-forced / oracle DER)
NOAUDIO_BATCHES = 4                             # dev batches re-run with the audio tokens removed (vacc_noaudio)
AVERAGE_TOP_K = 3                               # average the 3 best checkpoints by vder_pit
SAVE_LAST_FULL = True                           # also keep last.ckpt with optimizer state (large) for --resume
QUICK = 0                                       # > 0: only this many batches per epoch (dry run)

# Stages (one per launch). Scheduled sampling: ss_p ramps 0 -> ss_max between ss_start and ss_end
# (fractions of the stage's steps); ss_passes: no-grad prediction passes (2 = also compounded errors);
# ss_temperature: 0 = greedy (as at inference). val_check_interval: fraction of an epoch.
REAL_TRAIN = ["ami_train", "aishell4_train", "alimeeting_train"]
REAL_DEV = ["ami_dev", "aishell4_dev", "alimeeting_dev"]
STAGES = {
    # 1. simulated conversations
    "sim": dict(train=["sim_train"], dev=["sim_dev"], epochs=10, lr=3e-4, val_check_interval=0.25,
                ss_max=0.3, ss_start=0.2, ss_end=0.8, ss_passes=1, ss_temperature=0.0),
    # 2. real meetings from the sim model (stronger scheduled sampling from the start, as v3 stage 3)
    "adapt": dict(train=REAL_TRAIN, dev=REAL_DEV, epochs=3, lr=2e-4, val_check_interval=0.5,
                  init_from=str(RUN_DIR / "sim" / "model_avg.pt"),
                  ss_max=0.5, ss_start=0.0, ss_end=0.5, ss_passes=2, ss_temperature=0.0),
    # alternative: real data only, from the pretrained LM
    "direct": dict(train=REAL_TRAIN, dev=REAL_DEV, epochs=10, lr=3e-4, val_check_interval=0.5,
                   ss_max=0.3, ss_start=0.2, ss_end=0.8, ss_passes=1, ss_temperature=0.0),
}

# Inference
WEIGHTS = RUN_DIR / "adapt" / "model_avg.pt"
SEG_DURATION, SEG_STEP = MAX_WIN, 15.0          # local windows of 30 s every 15 s (the model's window length)
REDIMNET_DIR = "/mnt/d/Research_Projects/LastDiar/code/redimnet2"
REDIMNET_CKPT = "/mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm"
REDIMNET_MODEL, REDIMNET_TRAIN_TYPE, REDIMNET_DATASET = "b6", "lm", "vb2+vox2+cnc2_v0"
EXCLUDE_OVERLAP, EMB_MIN_SEC, TRAIN_MIN_CLEAN_SEC = True, 0.5, 2.0
AHC_THRESHOLD = 0.7045                          # tune with --sweep
MIN_CLUSTER_SIZE = 3                            # 4 windows / minute (as vibevoice_diar_infer_vc_redimnet.py)
AHC_SWEEP = [0.5, 0.6, 0.7, 0.7045, 0.8, 0.9, 1.0, 1.1]
CONSTRAINED_ASSIGNMENT = True
MIN_DURATION_OFF = 0.0
MIN_SPEAKERS = None
MAX_NUM_SPEAKERS = None
MANIFEST_AUDIO_ROOT = None
EVAL_COLLARS = (0.0, 0.25)


def config() -> Dict:
    """UPPERCASE settings only (not modules such as F, or functions): cfg is pickled for the
    tokenize processes."""
    import types
    return {k: v for k, v in globals().items()
            if k.isupper() and not isinstance(v, types.ModuleType) and not callable(v)}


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
    V = act_vocab(config())
    weights = args.weights or str(WEIGHTS)
    model = SpeechLMAct(HF_MODEL, V, grad_ckpt=False, attn=ATTN, pretrained=False, head_hidden=HEAD_HIDDEN)
    load_weights(model, weights)
    model = model.to(DEVICE, torch.bfloat16).eval()
    codec = load_codec(CODEC_CKPT, max_speakers=MAX_SPEAKERS, latent_dim=LATENT_DIM, n_q=N_Q,
                       codebook_size=CODEBOOK_SIZE, n_down=N_DOWN).to(DEVICE)
    tz = AudioTokenizer(ENCODEC_TAG, SSL_TAG, SSL_LAYER, str(KMEANS_PATH), DEVICE)
    engine = ActEngine(model, tz, V, codec, DEVICE)
    print(f"[speechlm-act] {weights} | codec {N_Q} x {CODEBOOK_SIZE}, stride {codec.stride}")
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
                    json.dump({"uri": uri, "audio": it["source"], "mode": "speechlm-activity", "duration": round(dur, 2),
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
    print(f"decoding: {st['windows']} windows, {st['steps'] / max(st['windows'], 1):.0f} steps / window")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kmeans", help="fit the SSL (WavLM) k-means (SSL token stream)")
    p.add_argument("--splits", nargs="+", required=True, help=f"names from SPLITS: {', '.join(SPLITS)}")
    p = sub.add_parser("tokenize", help="windows -> 9-stream audio tokens (baseline token format)")
    p.add_argument("--splits", nargs="+", required=True, help=f"names from SPLITS: {', '.join(SPLITS)}")
    p.add_argument("--shard", default="0/1", help="K/N: this process does sessions K, K+N, ... on GPU K "
                   "(run N processes, K = 0..N-1; always the same N for one split)")
    p = sub.add_parser("train", help="prepare whatever is missing (k-means, tokens of the stage's train + dev "
                       "splits, activity segments), then train one stage (STAGES)")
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
    p.add_argument("--out_dir", default="diar_out_speechlm_act")
    p.add_argument("--weights", default=None, help=f"model weights (default {WEIGHTS})")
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
