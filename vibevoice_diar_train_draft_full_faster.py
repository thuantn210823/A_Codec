"""VibeVoice-ASR -> activity-codec speaker diarization: full-precision (bf16) 2-stage training.

Self-contained (activity codec + data + model + training in one file), for strong GPUs
(A100 40GB / L40S 48GB / B200, multi-GPU DDP). No 4-bit quantization: VibeVoice-ASR is loaded in bf16.

The LLM hidden state of every autoregressive step is projected by one head per codebook
(K+1 classes, EOS = K, decided by head 0) onto the RVQ codes of the frozen activity codec;
step input embedding = sum_k E_k[code_(t,k)].

    stage 1: backbone frozen, train act_emb + heads (gradients pass through the frozen LLM)
    stage 2: + LoRA on the Qwen LM, initialised from the stage-1 weights

One stage per launch (robust with DDP):
    python train_full.py --stage 1
    python train_full.py --stage 2        # loads OUT_ROOT/stage1/diar_trainable.pt

Speed-ups vs. the previous version:
  * audio cache: every chunk is decoded / normalised / resampled ONCE (one sequential read
    per session file) into per-session float16 .npy files; training reads them via memmap
    (no per-sample truncate + seek + decode + resample -> no more GPU starvation)
  * prompt tokens memoised per (vae_tok_len, duration)
  * expandable CUDA segments (variable sequence lengths -> no allocator stalls)
  * per-stage gradient checkpointing switch and larger batches for big-memory GPUs
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before CUDA init

import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_info
from lhotse import CutSet
from vector_quantize_pytorch import ResidualVQ


# ============================================================
# Difficulty & DER helpers
# ============================================================
BUCKET_NAMES = ("easy", "med", "hard")


def activity_difficulty(x: torch.Tensor, fps: int):
    """x: (B, S, T) binary -> (n_speakers, overlap_ratio, transitions_per_second), each (B,)."""
    x = (x > 0.5).float()
    n_spk = (x.sum(-1) > 0).sum(1)
    count = x.sum(1)                                            # (B, T) active speakers per frame
    speech = (count > 0).sum(-1).float()
    overlap = (count >= 2).sum(-1).float()
    overlap_ratio = overlap / speech.clamp(min=1.0)
    transitions = (x[..., 1:] != x[..., :-1]).sum((1, 2)).float()
    tps = transitions / (x.shape[-1] / fps)
    return n_spk, overlap_ratio, tps


def difficulty_bucket(x: torch.Tensor, fps: int) -> torch.Tensor:
    """0 = easy (<=2 spk, overlap < 5%), 2 = hard (>=3 spk and (overlap >= 15% or >= 1 transition/s)), 1 = medium."""
    n_spk, ovl, tps = activity_difficulty(x, fps)
    bucket = torch.ones_like(n_spk)
    bucket[(n_spk <= 2) & (ovl < 0.05)] = 0
    bucket[(n_spk >= 3) & ((ovl >= 0.15) | (tps >= 1.0))] = 2
    return bucket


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


def _order_rows_by_onset(activity: torch.Tensor) -> torch.Tensor:
    """Reorder speaker rows by first active frame; silent rows go last."""
    S, T = activity.shape
    active = activity > 0
    onset = torch.where(active.any(dim=1), active.float().argmax(dim=1),
                        torch.full((S,), T, dtype=torch.long))
    order = torch.argsort(onset, stable=True)
    return activity[order]


# ============================================================
# Curriculum stages
# ============================================================
def stage_at(stages: Sequence[dict], epoch: int):
    """Return (stage, stage_index, density) for a global epoch (last stage repeats)."""
    start = 0
    for i, stage in enumerate(stages):
        n = int(stage["epochs"])
        if epoch < start + n or i == len(stages) - 1:
            k = min(max(epoch - start, 0), n - 1)
            d0, d1 = stage.get("density", (0.5, 0.5))
            density = d0 if n <= 1 else d0 + (d1 - d0) * k / (n - 1)
            return stage, i, float(density)
        start += n
    raise ValueError("STAGES is empty")


# ============================================================
# Real data: AMI / NOTSOFAR cut manifests -> chunks (mt-asr chunking)
# ============================================================
ALIGNMENT_PUNCTUATION = "!\"#$%&()*+,./:;<=>?@[\\]^_`'{|}~"
ALIGNMENT_TRANSLATOR = str.maketrans("", "", ALIGNMENT_PUNCTUATION)
CHUNK_EPS = 1e-5


def _normalize_alignment_symbol(symbol: str) -> str:
    """Lowercase a token and strip alignment punctuation (mt-asr normalization)."""
    return symbol.translate(ALIGNMENT_TRANSLATOR).lower()


@dataclass(frozen=True)
class _Word:
    symbol: str
    start: float
    end: float


@dataclass(frozen=True)
class _Turn:
    id: str
    source_id: str
    speaker: str
    gender: Optional[str]
    start: float
    end: float
    words: Tuple[_Word, ...]


@dataclass(frozen=True)
class _Chunk:
    id: str
    session_index: int
    session_id: str
    start: float
    end: float
    turns: Tuple[_Turn, ...]
    per_spk_flags: Dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class _Example:
    chunk: _Chunk
    speakers: Tuple[str, ...]          # speakers kept for this chunk (<= max_speakers)


def normalize_manifest_paths(
    manifest_path: Union[str, Path, Sequence[Union[str, Path]]]
) -> List[str]:
    """Normalize a manifest argument into an ordered list of manifest paths."""
    if isinstance(manifest_path, (str, Path)):
        raw = [manifest_path]
    elif isinstance(manifest_path, Sequence):
        raw = list(manifest_path)
    else:
        raise TypeError(
            "manifest_path must be a str, Path or a sequence of them, "
            f"got {type(manifest_path).__name__}"
        )
    if not raw:
        raise ValueError(
            "manifest_path sequence is empty; provide at least one manifest path"
        )
    paths: List[str] = []
    for item in raw:
        if not isinstance(item, (str, Path)):
            raise TypeError(
                "manifest_path elements must be str or Path, "
                f"got {type(item).__name__}"
            )
        path = str(item)
        if not path:
            raise ValueError("manifest_path contains an empty path string")
        paths.append(path)
    return paths


class MT_AMI_Activity_Dataset(torch.utils.data.Dataset):
    """Multi-speaker activity dataset backed by AMI/NOTSOFAR Lhotse cut manifests.

    One example per chunk (mt-asr chunking); item = turn-level activity of every
    kept speaker, shape (max_speakers, T). ``self.buckets`` holds each example's
    difficulty bucket (0 easy, 1 medium, 2 hard) for balanced sampling.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path, Sequence[Union[str, Path]]],
        audio_root: Optional[str] = None,
        fps: int = 100,
        chunk_seconds: float = 30.0,
        max_pause: float = 2.0,
        max_speakers: int = 4,
        random_offset: bool = False,
    ) -> None:
        if chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive.")
        if max_pause < 0:
            raise ValueError("max_pause must be non-negative.")
        if max_speakers <= 0:
            raise ValueError("max_speakers must be positive.")

        self.manifest_paths = normalize_manifest_paths(manifest_path)
        self.audio_root = str(audio_root) if audio_root is not None else None
        self.fps = int(fps)
        self.max_chunk_duration = float(chunk_seconds)
        self.num_frames = int(round(chunk_seconds * fps))
        self.max_pause = float(max_pause)
        self.max_speakers = int(max_speakers)
        self.random_offset = bool(random_offset)

        self.sessions = []
        for path in self.manifest_paths:
            cuts = CutSet.from_file(path)
            if self.audio_root:
                cuts = cuts.with_recording_path_prefix(Path(self.audio_root))
            sessions = list(cuts)
            self.sessions.extend(sessions)
            self._warn_missing_alignments(path, sessions)
            print(f"loaded {len(sessions)} cuts from {path}")

        self.chunks: List[_Chunk] = []
        self.examples: List[_Example] = []
        self.buckets: List[int] = []
        self.stats: Dict[str, int] = defaultdict(int)
        self._prepare_index()

    # ---------------- manifest parsing (unchanged) ----------------
    @staticmethod
    def _warn_missing_alignments(path: str, sessions: Sequence) -> None:
        total = 0
        missing = 0
        for session in sessions:
            for supervision in getattr(session, "supervisions", ()):
                total += 1
                alignment = getattr(supervision, "alignment", None) or {}
                if hasattr(alignment, "get"):
                    words = alignment.get("word")
                else:
                    words = getattr(alignment, "word", None)
                if not words:
                    missing += 1
        if missing:
            print(
                f"warning: {missing}/{total} supervisions in {path} have no "
                "word alignment (boundary-crossing turns without alignments "
                "are dropped by the chunker)"
            )

    @staticmethod
    def _alignment_words(supervision) -> Tuple[_Word, ...]:
        alignment = supervision.alignment or {}
        items = alignment.get("word", [])
        words: List[_Word] = []
        for item in items:
            if hasattr(item, "symbol"):
                symbol = str(item.symbol).strip()
                start = float(item.start)
                duration = float(item.duration)
            else:
                symbol = str(item[0]).strip()
                start = float(item[1])
                duration = float(item[2])
            if not _normalize_alignment_symbol(symbol):
                continue
            words.append(
                _Word(symbol=symbol, start=start, end=start + max(duration, 0.0))
            )
        return tuple(words)

    @classmethod
    def _turn_from_supervision(cls, supervision) -> _Turn:
        start = float(supervision.start)
        end = start + float(supervision.duration)
        return _Turn(
            id=str(supervision.id),
            source_id=str(supervision.id),
            speaker=str(supervision.speaker),
            gender=getattr(supervision, "gender", None),
            start=start,
            end=end,
            words=cls._alignment_words(supervision),
        )

    # ---------------- mt-asr chunking (unchanged) ----------------
    @staticmethod
    def _words_in_window(
        turn: _Turn, window_start: float, window_end: float
    ) -> List[_Word]:
        kept: List[_Word] = []
        for word in turn.words:
            if word.end > window_end:
                break
            if word.start >= window_start:
                kept.append(word)
        return kept

    @staticmethod
    def _renamed_member(turn: _Turn, index: int, position: int) -> _Turn:
        return replace(turn, id=f"{turn.id}-{index}-{position}")

    def _group_turns_by_pause(self, turns: Sequence[_Turn]) -> List[List[_Turn]]:
        groups: List[List[_Turn]] = []
        current: List[_Turn] = []
        running_end = float("-inf")
        for turn in sorted(turns, key=lambda item: (item.start, item.end, item.id)):
            if current and turn.start - running_end > self.max_pause:
                groups.append(current)
                current = []
                running_end = float("-inf")
            current.append(turn)
            running_end = max(running_end, turn.end)
        if current:
            groups.append(current)
        return groups

    def _split_pause_group(
        self, group: Sequence[_Turn]
    ) -> List[Tuple[List[Tuple[_Turn, int]], Dict[str, bool]]]:
        sups = sorted(group, key=lambda item: (item.start, item.end, item.id))
        max_len = self.max_chunk_duration
        group_span = max(turn.end for turn in sups) - sups[0].start
        if group_span < max_len:
            return [([(turn, index) for index, turn in enumerate(sups)], {})]

        results: List[Tuple[List[Tuple[_Turn, int]], Dict[str, bool]]] = []
        segment: List[Tuple[_Turn, int]] = [(self._renamed_member(sups[0], 0, 0), 0)]
        segment_flags: Dict[str, bool] = {}
        is_falling_back = False

        def window_end(start: float) -> float:
            return start + max_len - CHUNK_EPS

        def finalize(closer: Optional[Tuple[_Turn, int]]) -> Optional[int]:
            nonlocal segment, segment_flags, is_falling_back
            start_idx = segment[0][1]
            seg_start = segment[0][0].start
            w_end = window_end(seg_start)
            exceeding_tails: List[Tuple[int, List[_Word]]] = []
            for position, (turn, orig_idx) in enumerate(segment):
                segment_flags[turn.speaker] = False
                if turn.end - seg_start <= max_len:
                    continue
                kept = self._words_in_window(turn, seg_start, w_end)
                tail_words = [
                    word for word in turn.words if word.start >= seg_start and word.end > w_end
                ]
                exceeding_tails.append((orig_idx, tail_words))
                if kept:
                    segment_flags[turn.speaker] = True
                    segment[position] = (
                        replace(turn, end=kept[-1].end, words=tuple(kept)),
                        orig_idx,
                    )
                    self.stats["truncated_turns"] += 1
                else:
                    segment[position] = None
            members = [entry for entry in segment if entry is not None]
            if members:
                results.append(
                    (
                        members,
                        {
                            speaker: segment_flags[speaker]
                            for speaker in {entry[0].speaker for entry in members}
                        },
                    )
                )
            segment = []
            segment_flags = {}
            is_falling_back = False

            if not exceeding_tails:
                if closer is not None:
                    segment = [
                        (self._renamed_member(closer[0], closer[1], 0), closer[1])
                    ]
                return None
            min_exceeder = min(orig_idx for orig_idx, _ in exceeding_tails)
            if min_exceeder > start_idx and sups[min_exceeder].start > seg_start:
                is_falling_back = True
                return min_exceeder
            for orig_idx, tail_words in exceeding_tails:
                if tail_words and tail_words[0].start > seg_start:
                    original = sups[orig_idx]
                    segment.append(
                        (
                            replace(
                                original,
                                id=(
                                    f"{original.id}-{orig_idx}-tail-"
                                    f"{tail_words[0].start:.3f}"
                                ),
                                start=tail_words[0].start,
                                end=tail_words[-1].end,
                                words=tuple(tail_words),
                            ),
                            orig_idx,
                        )
                    )
                    self.stats["tail_continuations"] += 1
                else:
                    self.stats["dropped_boundary_turns"] += 1
            if closer is not None:
                segment.append(
                    (self._renamed_member(closer[0], closer[1], len(segment)), closer[1])
                )
            segment.sort(key=lambda entry: (entry[0].start, entry[0].end, entry[0].id))
            return None

        idx = 1
        while idx <= len(sups) or segment:
            sup = sups[idx] if idx < len(sups) else None
            if sup is not None and (
                not segment or sup.start - segment[0][0].start < max_len
            ):
                segment.append((self._renamed_member(sup, idx, len(segment)), idx))
                if is_falling_back and results:
                    previous_members, _ = results[-1]
                    for ovl_turn, ovl_idx in previous_members:
                        if not (ovl_turn.start <= sup.start < ovl_turn.end):
                            continue
                        if (
                            sup.source_id == ovl_turn.source_id
                            or ovl_turn.speaker == sup.speaker
                        ):
                            continue
                        original = sups[ovl_idx]
                        kept = self._words_in_window(
                            original, sup.start, window_end(sup.start)
                        )
                        if not kept:
                            continue
                        fragment = replace(
                            original,
                            id=f"{original.id}-{ovl_idx}-{len(segment)}_ovl",
                            start=kept[0].start,
                            end=kept[-1].end,
                            words=tuple(kept),
                        )
                        segment.append((fragment, ovl_idx))
                        self.stats["ovl_fragments"] += 1
                is_falling_back = False
                idx += 1
            else:
                if sup is None and not segment:
                    break
                closer = (sup, idx) if sup is not None else None
                rewind = finalize(closer)
                if rewind is not None:
                    idx = rewind
                else:
                    idx += 1
        return results

    def _make_chunks(
        self, session_index: int, session_id: str, turns: Sequence[_Turn]
    ) -> List[_Chunk]:
        chunks: List[_Chunk] = []
        for group in self._group_turns_by_pause(turns):
            for members, flags in self._split_pause_group(group):
                if not members:
                    continue
                chunk_turns = [turn for turn, _ in members]
                chunk_start = min(turn.start for turn in chunk_turns)
                chunk_end = max(turn.end for turn in chunk_turns)
                assert chunk_end - chunk_start <= self.max_chunk_duration
                start_sample = round(chunk_start * 16000)
                end_sample = round(chunk_end * 16000)
                chunks.append(
                    _Chunk(
                        id=f"{session_id}_{start_sample}-{end_sample}",
                        session_index=session_index,
                        session_id=session_id,
                        start=chunk_start,
                        end=chunk_end,
                        turns=tuple(
                            sorted(chunk_turns, key=lambda item: (item.start, item.end))
                        ),
                        per_spk_flags=flags,
                    )
                )
        return chunks

    # ---------------- index: one example per chunk ----------------
    @staticmethod
    def _rank_speakers_by_speech(turns: Sequence[_Turn]) -> List[str]:
        total: Dict[str, float] = defaultdict(float)
        for turn in turns:
            total[turn.speaker] += turn.end - turn.start
        return sorted(total, key=lambda speaker: (-total[speaker], speaker))

    def _prepare_index(self) -> None:
        for session_index, session in enumerate(self.sessions):
            turns = tuple(
                self._turn_from_supervision(supervision)
                for supervision in session.supervisions
                if supervision.speaker is not None
            )
            session_id = str(getattr(session.recording, "id", session.id))
            self.chunks.extend(self._make_chunks(session_index, session_id, turns))

        seen_chunk_ids: Dict[str, int] = {}
        for chunk in self.chunks:
            previous_session = seen_chunk_ids.get(chunk.id)
            if previous_session is not None:
                raise ValueError(
                    f"Duplicate chunk id {chunk.id!r} produced by sessions "
                    f"{previous_session} and {chunk.session_index}; each "
                    "manifest must contribute distinct recording ids (the "
                    "same manifest cannot be passed twice)."
                )
            seen_chunk_ids[chunk.id] = chunk.session_index

        for chunk in self.chunks:
            ranked = self._rank_speakers_by_speech(chunk.turns)
            kept = ranked[: self.max_speakers]
            self.stats["dropped_speakers_cap"] += len(ranked) - len(kept)
            self.stats[f"chunks_with_{min(len(ranked), self.max_speakers)}_spk"] += 1
            self.examples.append(_Example(chunk=chunk, speakers=tuple(kept)))

        # Difficulty bucket of every example (from its offset-0 activity)
        for example in self.examples:
            bucket = int(difficulty_bucket(self._activity(example)[None], self.fps)[0])
            self.buckets.append(bucket)
            self.stats[f"bucket_{BUCKET_NAMES[bucket]}"] += 1

        self.stats["sessions"] = len(self.sessions)
        self.stats["chunks"] = len(self.chunks)
        self.stats["examples"] = len(self.examples)

    # ---------------- activity ----------------
    def _activity(self, example: _Example, offset: float = 0.0) -> torch.Tensor:
        """Turn-level activity (as the original _stno), shape (max_speakers, T)."""
        chunk = example.chunk
        T = self.num_frames
        activity = torch.zeros(self.max_speakers, T)
        row = {speaker: i for i, speaker in enumerate(example.speakers)}
        for turn in chunk.turns:
            if turn.speaker not in row:
                continue
            start = int(round((turn.start - chunk.start + offset) * self.fps))
            end = int(round((turn.end - chunk.start + offset) * self.fps))
            start, end = max(0, start), min(T, end)
            if end > start:
                activity[row[turn.speaker], start:end] = 1.0
        return _order_rows_by_onset(activity)

    def __getitem__(self, index: int) -> torch.Tensor:
        example = self.examples[index]
        offset = 0.0
        if self.random_offset:
            slack = self.max_chunk_duration - (example.chunk.end - example.chunk.start)
            if slack > 0:
                offset = random.uniform(0.0, slack)
        return self._activity(example, offset)

    def __len__(self) -> int:
        return len(self.examples)


# ============================================================
# Simulated data: turn-taking conversation simulator with density control
# ============================================================
class ConversationSimulator(torch.utils.data.Dataset):
    """Simulates multi-speaker activity (max_speakers, T).

    ``density`` in [0, 1] interpolates between an easy regime (few speakers,
    rare overlap, long turns) and a hard one (3-4 speakers, frequent overlap,
    many backchannels, short fast exchanges, parallel side conversations):

        speaker-count weights   [.30,.40,.20,.10] -> [.05,.15,.35,.45]   (max_speakers = 4)
        overlapping transition  0.15 -> 0.40
        max backchannel rate    0.15 -> 0.50 /s
        median utterance        ~2.5 s -> ~1.2 s
        parallel conversation   0.0 -> 0.3
    """

    EASY_COUNT_W4 = (0.30, 0.40, 0.20, 0.10)
    HARD_COUNT_W4 = (0.05, 0.15, 0.35, 0.45)

    def __init__(self, num_samples: int, fps: int = 100, chunk_seconds: float = 30.0,
                 max_speakers: int = 4, density: float = 0.5,
                 min_segment: float = 0.1, seed: Optional[int] = None):
        super().__init__()
        self.num_samples = int(num_samples)
        self.fps = int(fps)
        self.chunk_seconds = float(chunk_seconds)
        self.num_frames = int(round(chunk_seconds * fps))
        self.max_speakers = int(max_speakers)
        self.min_segment = float(min_segment)
        self.seed = seed                       # None -> fresh randomness every item (training)
        self.set_density(density)

    def set_density(self, density: float) -> None:
        d = float(np.clip(density, 0.0, 1.0))
        self.density = d
        lerp = lambda a, b: a + (b - a) * d
        S = self.max_speakers
        if S == 4:
            easy, hard = np.array(self.EASY_COUNT_W4), np.array(self.HARD_COUNT_W4)
        else:
            k = np.arange(1, S + 1, dtype=np.float64)
            easy, hard = (S + 1 - k), k
            easy, hard = easy / easy.sum(), hard / hard.sum()
        w = lerp(easy, hard)
        self.speaker_count_weights = w / w.sum()
        self.p_overlap = lerp(0.15, 0.40)
        self.bc_rate_max = lerp(0.15, 0.50)
        self.utt_median = math.exp(lerp(math.log(2.5), math.log(1.2)))
        self.p_parallel = lerp(0.0, 0.3)

    # ---------------- generative process ----------------
    def _turn_taking(self, rng, speakers, dominance, median_utt, join, eff):
        """Floor-holder turn-taking among ``speakers``. Returns (segments, floor_spans)."""
        segments, floor_spans = [], []
        talkers = [k for k in speakers if dominance[k] > 0]
        if not talkers:
            return segments, floor_spans
        t = rng.exponential(0.5)                                   # leading silence
        current = None
        while t < eff:
            available = [k for k in talkers if join[k] <= t]
            if not available:
                pending = [join[k] for k in talkers if join[k] > t]
                if not pending:
                    break
                t = min(pending)
                continue

            if current is not None and len(available) > 1 and rng.random() > 0.15:
                candidates = [k for k in available if k != current]
            else:
                candidates = available
            p = dominance[candidates] / dominance[candidates].sum()
            speaker = int(rng.choice(candidates, p=p))

            duration = float(np.clip(rng.lognormal(np.log(median_utt[speaker]), 0.6), 0.2, 15.0))
            start, end = t, min(t + duration, eff)
            floor_spans.append((speaker, start, end))

            pos = start                                            # phrases + intra-turn pauses
            while pos < end:
                phrase_end = min(pos + rng.lognormal(np.log(1.2), 0.5), end)
                if phrase_end - pos >= self.min_segment:
                    segments.append((speaker, pos, phrase_end))
                pos = phrase_end + rng.uniform(0.1, 0.4)

            if speaker == current:
                gap = rng.uniform(0.3, 1.5)
            else:
                r = rng.random()
                if r < self.p_overlap:                             # overlapping start / interruption
                    gap = -rng.uniform(0.0, min(1.0, 0.5 * (end - start)))
                elif r < self.p_overlap + 0.65 * (1 - self.p_overlap):
                    gap = max(0.0, rng.normal(0.2, 0.15))          # normal short gap
                else:
                    gap = rng.exponential(2.0 * (1.0 - 0.5 * self.density))   # long silence
            current = speaker
            t = end + gap
        return segments, floor_spans

    def _simulate(self, rng: np.random.Generator) -> List[Tuple[int, float, float]]:
        if rng.random() < 0.01:
            return []                                              # fully silent chunk

        eff = self.chunk_seconds if rng.random() < 0.7 else rng.uniform(5.0, self.chunk_seconds)
        K = int(rng.choice(np.arange(1, self.max_speakers + 1), p=self.speaker_count_weights))

        dominance = rng.dirichlet([1.5] * K)
        median_utt = np.exp(rng.normal(np.log(self.utt_median), 0.4, K))
        bc_rate = rng.uniform(0.0, self.bc_rate_max, K)
        join = np.where(rng.random(K) < 0.15, rng.uniform(0.0, 0.7 * eff, K), 0.0)

        if K >= 2 and rng.random() < 0.1:                          # listener-only speaker
            k = int(rng.integers(K))
            dominance[k] = 0.0
            bc_rate[k] = rng.uniform(0.2, max(0.5, self.bc_rate_max))
            dominance = dominance / dominance.sum()

        # Parallel side conversation: two subgroups take turns independently
        groups = [list(range(K))]
        if K >= 3 and rng.random() < self.p_parallel:
            perm = list(rng.permutation(K))
            split = int(rng.integers(1, K))
            g1, g2 = perm[:split], perm[split:]
            if any(dominance[k] > 0 for k in g1) and any(dominance[k] > 0 for k in g2):
                groups = [g1, g2]
        for g in groups:                                           # someone talks from the start
            talkers = [k for k in g if dominance[k] > 0]
            if talkers:
                join[max(talkers, key=lambda k: dominance[k])] = 0.0

        segments: List[Tuple[int, float, float]] = []
        floor_spans: List[Tuple[int, float, float]] = []
        for g in groups:
            seg, spans = self._turn_taking(rng, g, dominance, median_utt, join, eff)
            segments += seg
            floor_spans += spans

        for holder, start, end in floor_spans:                     # backchannels from listeners
            for k in range(K):
                if k == holder or join[k] > start:
                    continue
                for _ in range(rng.poisson(bc_rate[k] * (end - start))):
                    bc_start = rng.uniform(start, end)
                    bc_end = min(bc_start + rng.uniform(0.2, 0.8), eff)
                    if bc_end - bc_start >= self.min_segment:
                        segments.append((k, bc_start, bc_end))
        return segments

    def _rasterize(self, segments: List[Tuple[int, float, float]]) -> torch.Tensor:
        T = self.num_frames
        activity = torch.zeros(self.max_speakers, T)
        for speaker, start, end in segments:
            s = max(0, int(round(start * self.fps)))
            e = min(T, int(round(end * self.fps)))
            if e > s:
                activity[speaker, s:e] = 1.0
        return _order_rows_by_onset(activity)

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = np.random.default_rng(None if self.seed is None else self.seed + index)
        return self._rasterize(self._simulate(rng))

    def __len__(self) -> int:
        return self.num_samples


# ============================================================
# Activity-mixing augmentation
# ============================================================
class MixAugment(torch.utils.data.Dataset):
    """With prob ``p_mix``, stack the active rows of a random partner sample onto
    this one (only if the total number of speakers fits in ``max_speakers``)."""

    def __init__(self, dataset: torch.utils.data.Dataset, p_mix: float, max_speakers: int,
                 tries: int = 5):
        super().__init__()
        self.dataset = dataset
        self.p_mix = float(p_mix)
        self.max_speakers = int(max_speakers)
        self.tries = int(tries)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> torch.Tensor:
        x = self.dataset[index]
        if random.random() >= self.p_mix:
            return x
        rows_x = x[x.sum(-1) > 0]
        k1 = rows_x.shape[0]
        if k1 >= self.max_speakers:
            return x
        for _ in range(self.tries):
            y = self.dataset[random.randrange(len(self.dataset))]
            rows_y = y[y.sum(-1) > 0]
            k2 = rows_y.shape[0]
            if 0 < k2 <= self.max_speakers - k1:
                out = torch.zeros_like(x)
                out[:k1] = rows_x
                out[k1:k1 + k2] = rows_y
                return _order_rows_by_onset(out)
        return x


# ============================================================
# Data module (rebuilds the train loader every epoch for the curriculum)
# ============================================================
def collate_activity(batch: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(batch, dim=0)                               # (B, max_speakers, T)


def _bucket_weights(buckets: Sequence[int], alpha: float) -> np.ndarray:
    """Per-example weights ∝ freq(bucket)^-alpha, normalised to sum 1."""
    b = np.asarray(buckets)
    counts = np.bincount(b, minlength=len(BUCKET_NAMES)).astype(np.float64)
    w = np.power(np.maximum(counts[b], 1.0), -float(alpha))
    return w / w.sum()


class ActivityData(L.LightningDataModule):
    def __init__(self, batch_size: int, train_manifests: Sequence[str], val_manifests: Sequence[str],
                 stages: Sequence[dict], simu_samples: int = 100_000, fps: int = 100,
                 chunk_seconds: float = 30.0, max_speakers: int = 4, num_workers: int = 2):
        super().__init__()
        for s in stages:
            if s["train_source"] not in {"both", "real", "simu"}:
                raise ValueError(f"train_source must be 'both', 'real' or 'simu', got {s['train_source']!r}")
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.stages = list(stages)
        self.simu_samples = int(simu_samples)
        self.common = dict(fps=fps, chunk_seconds=chunk_seconds, max_speakers=max_speakers)
        self.max_speakers = max_speakers

        self.real_train = None
        if any(s["train_source"] in {"both", "real"} for s in self.stages):
            self.real_train = MT_AMI_Activity_Dataset(train_manifests, random_offset=True, **self.common)
            print("real train stats:", dict(self.real_train.stats))
        self.val_dataset = MT_AMI_Activity_Dataset(val_manifests, random_offset=False, **self.common)
        print("real val stats:", dict(self.val_dataset.stats))

    def train_dataloader(self):
        epoch = self.trainer.current_epoch if self.trainer is not None else 0
        stage, stage_idx, density = stage_at(self.stages, epoch)
        source = stage["train_source"]

        parts, weights = [], []
        if source in {"both", "real"}:
            parts.append(self.real_train)
            weights.append(_bucket_weights(self.real_train.buckets, stage.get("alpha", 0.0)))
        if source in {"both", "simu"}:
            simu = ConversationSimulator(self.simu_samples, density=density, **self.common)
            parts.append(simu)
            weights.append(np.full(len(simu), 1.0 / len(simu)))

        # Mass of each part: stage['sim_share'] for the simulator, else its natural size proportion
        sizes = np.array([len(p) for p in parts], dtype=np.float64)
        shares = sizes / sizes.sum()
        if len(parts) == 2 and stage.get("sim_share") is not None:
            shares = np.array([1.0 - stage["sim_share"], stage["sim_share"]])
        sample_weights = np.concatenate([w * s for w, s in zip(weights, shares)])

        dataset = parts[0] if len(parts) == 1 else torch.utils.data.ConcatDataset(parts)
        if stage.get("p_mix", 0.0) > 0:
            dataset = MixAugment(dataset, stage["p_mix"], self.max_speakers)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(dataset), replacement=True)

        rank_zero_info(f"[epoch {epoch}] stage {stage_idx} '{stage.get('name', stage_idx)}': "
                       f"source={source} density={density:.2f} alpha={stage.get('alpha', 0.0)} "
                       f"p_mix={stage.get('p_mix', 0.0)} size={len(dataset)}")
        return torch.utils.data.DataLoader(dataset,
                                           batch_size=self.batch_size,
                                           sampler=sampler,
                                           num_workers=self.num_workers,
                                           collate_fn=collate_activity)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_dataset,
                                           batch_size=self.batch_size,
                                           shuffle=False,
                                           num_workers=self.num_workers,
                                           collate_fn=collate_activity)


# ============================================================
# Model: conv autoencoder with RVQ bottleneck (configurable downsampling)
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


# ============================================================
# Losses
# ============================================================
def boundary_overlap_weights(x: torch.Tensor, beta_boundary: float, beta_overlap: float,
                             boundary_frames: int) -> torch.Tensor:
    """w = 1 + beta_b * near_boundary + beta_o * overlap, shape (B, S, T). Detached."""
    with torch.no_grad():
        change = (x[..., 1:] != x[..., :-1]).float()                    # (B, S, T-1)
        edge = torch.maximum(F.pad(change, (1, 0)), F.pad(change, (0, 1)))   # frames on both sides
        k = int(boundary_frames)
        boundary = F.max_pool1d(edge, kernel_size=2 * k + 1, stride=1, padding=k) if k > 0 else edge
        overlap = (x.sum(1, keepdim=True) >= 2).float().expand_as(x)
        return 1.0 + beta_boundary * boundary + beta_overlap * overlap


# ============================================================
# Lightning module
# ============================================================
class ActivityCodecTask(L.LightningModule):
    def __init__(self, codec: ActivityRVQCodec, stages: Sequence[dict], fps: int = 100,
                 rec_loss: str = "bce", lambda_commit: float = 1.0, pos_weight: Optional[float] = None,
                 beta_boundary: float = 2.0, beta_overlap: float = 1.0, boundary_frames: int = 3,
                 focal_gamma: float = 0.0, lambda_count: float = 0.1,
                 lr: float = 1e-4, warmup_steps: int = 0, eval_nq: Sequence[int] = (2, 4)):
        super().__init__()
        if rec_loss not in {"bce", "mse"}:
            raise ValueError(f"rec_loss must be 'bce' or 'mse', got {rec_loss!r}")
        self.save_hyperparameters(ignore=["codec"])
        self.codec = codec
        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.tensor(float(pos_weight)), persistent=False)
        else:
            self.pos_weight = None
        n_q = len(self.codec.quantizer.layers)
        self.eval_nq = [k for k in eval_nq if 0 < k < n_q]
        self._nq_probe_ok = True
        # validation accumulator groups: total, easy, med, hard, spk1..spkS
        self._group_names = ["all"] + list(BUCKET_NAMES) + [f"spk{s}" for s in range(1, codec.max_speakers + 1)]

    # ---------------- helpers ----------------
    def _stage(self):
        return stage_at(self.hparams.stages, self.current_epoch)

    @staticmethod
    def _rng(*keys) -> random.Random:
        seed = 0
        for k in keys:
            seed = seed * 1_000_003 + int(k)
        return random.Random(seed)

    def _set_quantize_dropout(self, enabled: bool) -> None:
        if hasattr(self.codec.quantizer, "quantize_dropout"):
            self.codec.quantizer.quantize_dropout = bool(enabled)

    def _losses(self, logits: torch.Tensor, x: torch.Tensor, weighted: bool):
        hp = self.hparams
        probs = torch.sigmoid(logits)
        if hp.rec_loss == "bce":
            per_frame = F.binary_cross_entropy_with_logits(logits, x, pos_weight=self.pos_weight,
                                                           reduction="none")
        else:
            per_frame = (probs - x) ** 2
        if not weighted:
            return per_frame.mean(), torch.zeros((), device=x.device)

        if hp.focal_gamma > 0:
            p_t = probs * x + (1 - probs) * (1 - x)
            per_frame = per_frame * (1 - p_t).pow(hp.focal_gamma)
        w = boundary_overlap_weights(x, hp.beta_boundary, hp.beta_overlap, hp.boundary_frames)
        rec = (w * per_frame).sum() / w.sum()
        count = (probs.sum(1) - x.sum(1)).abs().mean()                # speaker-count consistency
        return rec, count

    @torch.no_grad()
    def _metrics(self, logits: torch.Tensor, x: torch.Tensor, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        pred = logits > 0
        target = x > 0.5
        tp = (pred & target).sum().float()
        fp = (pred & ~target).sum().float()
        fn = (~pred & target).sum().float()
        codes = indices[..., 0]
        usage = codes[codes >= 0].unique().numel() / self.codec.quantizer.codebook_size
        return {
            "acc": (pred == target).float().mean(),
            "f1": 2 * tp / (2 * tp + fp + fn + 1e-8),
            "use": torch.tensor(float(usage), device=logits.device),
        }

    # ---------------- train ----------------
    def training_step(self, batch, batch_idx):
        x = batch
        hp = self.hparams
        stage, stage_idx, _ = self._stage()
        # Same decision on every DDP rank (seeded by epoch/batch)
        qdrop = self._rng(self.current_epoch, batch_idx).random() < stage.get("qdrop_prob", 1.0)
        self._set_quantize_dropout(qdrop)

        weighted = bool(stage.get("weighted_loss", False))
        logits, indices, commit = self.codec(x)
        rec, count = self._losses(logits, x, weighted)
        loss = rec + hp.lambda_commit * commit + (hp.lambda_count * count if weighted else 0.0)

        m = self._metrics(logits, x, indices)
        self.log_dict({"tl": loss, "tf1": m["f1"]},
                      on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log_dict({"trec": rec, "tcount": count, "tc": commit, "tacc": m["acc"], "tuse": m["use"]},
                      on_step=True, on_epoch=True, logger=True, sync_dist=True)
        self.log_dict({"stage": float(stage_idx), "qdrop": float(qdrop)},
                      on_step=True, on_epoch=False, logger=True)
        return loss

    # ---------------- validation (DER by difficulty) ----------------
    def on_validation_epoch_start(self):
        self._set_quantize_dropout(True)          # needed to decode from a subset of codebooks
        n_levels = len(self.eval_nq) + 1          # probes + full model (last)
        self._val_acc = torch.zeros(n_levels, len(self._group_names), 4, device=self.device)

    def _accumulate(self, level: int, pred: torch.Tensor, x: torch.Tensor,
                    bucket: torch.Tensor, n_spk: torch.Tensor) -> None:
        stats = torch.stack(frame_der_stats(pred, x), dim=1)            # (B, 4): ms, fa, cs, ref
        acc = self._val_acc[level]
        acc[0] += stats.sum(0)
        for b in range(len(BUCKET_NAMES)):
            acc[1 + b] += stats[bucket == b].sum(0)
        for s in range(1, self.codec.max_speakers + 1):
            acc[len(BUCKET_NAMES) + s] += stats[n_spk == s].sum(0)

    def validation_step(self, batch, batch_idx):
        x = batch
        hp = self.hparams
        logits, indices, commit = self.codec(x)
        rec, count = self._losses(logits, x, weighted=False)
        loss = rec + hp.lambda_commit * commit
        m = self._metrics(logits, x, indices)
        self.log_dict({"vl": loss, "vf1": m["f1"]},
                      on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log_dict({"vrec": rec, "vc": commit, "vacc": m["acc"], "vuse": m["use"]},
                      on_step=False, on_epoch=True, logger=True, sync_dist=True)

        bucket = difficulty_bucket(x, hp.fps)
        n_spk, _, _ = activity_difficulty(x, hp.fps)
        self._accumulate(len(self.eval_nq), logits > 0, x, bucket, n_spk)

        if self._nq_probe_ok:
            for level, k in enumerate(self.eval_nq):
                try:
                    logits_k = self.codec.logits_from_indices(indices[..., :k], x.shape[-1])
                except Exception as err:          # API differences across vector_quantize_pytorch versions
                    rank_zero_info(f"n_q probe disabled: {err}")
                    self._nq_probe_ok = False
                    break
                self._accumulate(level, logits_k > 0, x, bucket, n_spk)
        return loss

    def on_validation_epoch_end(self):
        acc = self.trainer.strategy.reduce(self._val_acc, reduce_op="sum")
        full = acc[-1]

        def der(row):
            ms, fa, cs, ref = row.tolist()
            return None if ref <= 0 else (100 * (ms + fa + cs) / ref, 100 * ms / ref, 100 * fa / ref, 100 * cs / ref)

        total = der(full[0])
        if total is not None:
            d, ms, fa, cs = total
            self.log("vder", d, prog_bar=True, logger=True)
            self.log_dict({"vms": ms, "vfa": fa, "vcs": cs}, logger=True)
        for g, name in enumerate(self._group_names[1:], start=1):
            r = der(full[g])
            if r is not None:
                self.log(f"vder_{name}", r[0], logger=True)
        if self._nq_probe_ok:
            hard = 1 + BUCKET_NAMES.index("hard")
            for level, k in enumerate(self.eval_nq):
                for g, suffix in ((0, ""), (hard, "_hard")):
                    r = der(acc[level, g])
                    if r is not None:
                        self.log(f"vder{suffix}_nq{k}", r[0], logger=True)

    # ---------------- optimizer ----------------
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr, eps=1e-5)
        warmup = int(self.hparams.warmup_steps)

        # Linear warmup, then constant x per-stage lr_scale (dataset size varies per
        # stage, so total steps aren't known up-front for a decay schedule).
        def lr_lambda(step: int) -> float:
            warm = min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0
            return warm * float(self._stage()[0].get("lr_scale", 1.0))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


# ============================================================
# Progress bar
# ============================================================
class CustomProgressBar(TQDMProgressBar):
    def get_metrics(self, trainer, model):
        items = super().get_metrics(trainer, model)
        items.pop("v_num", None)
        return items

    def init_train_tqdm(self):
        bar = super().init_train_tqdm()
        bar.bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]'
        return bar

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]'
        return bar




import sys
sys.path.append('/kaggle/input/datasets/ngcthun/vibevoce-asr-helper/VibeVoice-main')
import hashlib
import multiprocessing as mp
from functools import partial
from itertools import permutations

import torchaudio

DIAR_SYSTEM_PROMPT = ("You are a helpful assistant that performs speaker diarization: "
                      "it converts audio input into the speech activity of every speaker.")
MODEL_SAMPLE_RATE = 24000          # fixed by the pretrained VibeVoice speech tokenizers
SPEECH_COMPRESS = 3200             # 24 kHz / 3200 = 7.5 speech tokens per second


# ============================================================
# Prompt (mirrors VibeVoiceASRProcessor._process_single_audio, diarization wording)
# ============================================================
class DiarPrompt:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        conv = tokenizer.convert_tokens_to_ids
        self.speech_start_id = getattr(tokenizer, "speech_start_id", None) or conv("<|vision_start|>")
        self.speech_end_id = getattr(tokenizer, "speech_end_id", None) or conv("<|vision_end|>")
        self.speech_pad_id = getattr(tokenizer, "speech_pad_id", None) or conv("<|vision_pad|>")
        self.eos_id = conv("<|endoftext|>")            # tokenizer.pad_id is -100 -> not usable as input
        self._sp_start = tokenizer.convert_ids_to_tokens(self.speech_start_id)
        self._sp_end = tokenizer.convert_ids_to_tokens(self.speech_end_id)
        self._sp_pad = tokenizer.convert_ids_to_tokens(self.speech_pad_id)
        system_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": DIAR_SYSTEM_PROMPT}], tokenize=False)
        self.system_tokens = tokenizer.encode(system_text)
        self.assistant_tokens = tokenizer.encode("<|im_start|>assistant\n")
        self._memo: Dict[Tuple[int, str], Tuple[List[int], List[int]]] = {}

    @staticmethod
    def _ids(out) -> List[int]:
        return list(out["input_ids"]) if isinstance(out, dict) or hasattr(out, "keys") else list(out)

    def __call__(self, vae_tok_len: int, duration: float):
        key = (int(vae_tok_len), f"{duration:.2f}")    # prompt depends only on these two
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        suffix = (f"This is a {duration:.2f} seconds audio, please output the speech "
                  f"activity of every speaker.")
        user = self._sp_start + self._sp_pad * vae_tok_len + self._sp_end + "\n" + suffix
        user_tokens = self._ids(self.tok.apply_chat_template([{"role": "user", "content": user}],
                                                             tokenize=True))
        ids = self.system_tokens + user_tokens + self.assistant_tokens
        acoustic = [1 if t == self.speech_pad_id else 0 for t in ids]
        assert sum(acoustic) == vae_tok_len, "speech pad count mismatch"
        self._memo[key] = (ids, acoustic)
        return ids, acoustic


def prepare_speech(audio_16k: np.ndarray, sample_rate: int, normalizer=None):
    """16 kHz (or `sample_rate`) mono -> normalised 24 kHz float32, vae_tok_len, duration."""
    audio = np.asarray(audio_16k, dtype=np.float32)
    if normalizer is not None and audio.size:
        audio = normalizer(audio).astype(np.float32)
    duration = len(audio) / sample_rate
    wav = torch.from_numpy(audio)
    if sample_rate != MODEL_SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sample_rate, MODEL_SAMPLE_RATE)
    vae_tok_len = max(1, math.ceil(wav.numel() / SPEECH_COMPRESS))
    return wav, vae_tok_len, duration


def _audio_normalizer():
    try:
        from vibevoice.processor.audio_utils import AudioNormalizer
        return AudioNormalizer()
    except Exception as err:  # pragma: no cover
        print(f"AudioNormalizer unavailable ({err}); audio is not normalised")
        return None


# ============================================================
# Audio cache: decode every chunk ONCE -> per-session float16 .npy (24 kHz, normalised)
# ============================================================
_CACHE_DS = None          # dataset visible to fork()ed cache-build workers


def _cache_one_session(job):
    """Read one session file once (sequentially) and process all of its chunks."""
    sess_idx, ex_ids, out_path = job
    torch.set_num_threads(1)
    ds = _CACHE_DS
    session = ds.sessions[sess_idx]
    sr = int(session.sampling_rate)
    if sr != ds.sample_rate:
        raise ValueError(f"cut {session.id} has sample rate {sr}; expected {ds.sample_rate}.")
    full = np.asarray(session.load_audio(), dtype=np.float32)
    if full.ndim == 2:
        full = full.mean(0)                       # (C, N) -> (N,)
    pieces, rows, off = [], [], 0
    for i in ex_ids:
        ch = ds.examples[i].chunk
        a = max(0, int(round((ch.start - float(session.start)) * sr)))
        b = a + int(round((ch.end - ch.start) * sr))
        speech, vae, dur = prepare_speech(full[a:b], sr, ds.normalizer)
        x = speech.numpy().astype(np.float16)
        pieces.append(x)
        rows.append((i, sess_idx, off, x.size, vae, dur))
        off += x.size
    tmp = out_path + ".tmp.npy"
    np.save(tmp, np.concatenate(pieces) if pieces else np.zeros(0, np.float16))
    os.replace(tmp, out_path)
    return rows


def build_audio_cache(ds, cache_dir, num_proc: int = 16) -> None:
    """Build (or reuse) the audio cache of ``ds`` in ``cache_dir``. meta.npz is written last,
    so an interrupted build is detected and redone; the key changes if the chunk list changes."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5("\n".join(e.chunk.id for e in ds.examples).encode()).hexdigest()
    meta_path = cache_dir / "meta.npz"
    if meta_path.exists():
        try:
            if str(np.load(meta_path)["key"]) == key:
                print(f"audio cache ok: {cache_dir}")
                return
        except Exception:
            pass
    by_sess: Dict[int, List[int]] = defaultdict(list)
    for i, e in enumerate(ds.examples):
        by_sess[e.chunk.session_index].append(i)
    jobs = [(s, ids, str(cache_dir / f"sess_{s}.npy")) for s, ids in sorted(by_sess.items())]
    total_h = sum(e.chunk.end - e.chunk.start for e in ds.examples) / 3600
    print(f"building audio cache {cache_dir}: {len(ds.examples)} chunks, {len(jobs)} sessions, "
          f"{total_h:.1f} h (~{total_h * 3600 * MODEL_SAMPLE_RATE * 2 / 1e9:.1f} GB)")

    global _CACHE_DS
    _CACHE_DS = ds
    meta = np.zeros((len(ds.examples), 4), dtype=np.int64)     # sess, offset, n_samples, vae_len
    dur = np.zeros(len(ds.examples), dtype=np.float64)
    with mp.get_context("fork").Pool(num_proc) as pool:
        for k, rows in enumerate(pool.imap_unordered(_cache_one_session, jobs), 1):
            for i, s, off, n, vae, d in rows:
                meta[i] = (s, off, n, vae)
                dur[i] = d
            if k % 20 == 0 or k == len(jobs):
                print(f"  cache {cache_dir.name}: {k}/{len(jobs)} sessions")
    _CACHE_DS = None
    np.savez(meta_path, meta=meta, dur=dur, key=key)
    print(f"audio cache written: {cache_dir}")


# ============================================================
# Data: chunks (mt-asr chunking) with audio + all-speaker activity
# ============================================================
class AudioActivityDataset(MT_AMI_Activity_Dataset):
    """Item: dict(speech (24 kHz), vae_tok_len, input_ids, acoustic_input_mask,
    activity (max_speakers, T_max), n_frames)."""

    def __init__(self, manifest_path, tokenizer, audio_root: Optional[str] = None,
                 sample_rate: int = 16000, fps: int = 100, max_chunk_duration: float = 30.0,
                 max_speakers: int = 4, min_chunk_seconds: float = 1.0):
        super().__init__(manifest_path, audio_root=audio_root, fps=fps,
                         chunk_seconds=max_chunk_duration, max_speakers=max_speakers,
                         random_offset=False)
        self.sample_rate = int(sample_rate)
        before = len(self.examples)
        self.examples = [e for e in self.examples
                         if e.chunk.end - e.chunk.start >= min_chunk_seconds]
        self.stats["dropped_short_chunks"] = before - len(self.examples)
        self.stats["examples"] = len(self.examples)
        self.prompt = DiarPrompt(tokenizer)
        self.normalizer = _audio_normalizer()
        self._cache_dir: Optional[str] = None
        self._mm: Dict[int, np.ndarray] = {}

    # ---------------- audio cache ----------------
    def attach_cache(self, cache_dir) -> None:
        m = np.load(Path(cache_dir) / "meta.npz")
        assert m["meta"].shape[0] == len(self.examples), "audio cache does not match the dataset"
        self._cache_dir, self._cmeta, self._cdur = str(cache_dir), m["meta"], m["dur"]
        self._mm = {}

    def __getstate__(self):                      # never pickle open memmaps
        state = self.__dict__.copy()
        state["_mm"] = {}
        return state

    def _cached_speech(self, index: int):
        s, off, n, vae = (int(v) for v in self._cmeta[index])
        arr = self._mm.get(s)
        if arr is None:                           # opened lazily inside each worker
            arr = self._mm[s] = np.load(f"{self._cache_dir}/sess_{s}.npy", mmap_mode="r")
        speech = torch.from_numpy(np.asarray(arr[off:off + n], dtype=np.float32))
        return speech, vae, float(self._cdur[index])

    def _load_region(self, session_index: int, start: float, end: float) -> np.ndarray:
        """Load [start, end] of a session as mono float32 (same as MT_AMI_Dataset._load_region).

        Supervision (turn/chunk) times are on the recording timeline, while
        ``truncate(offset=...)`` is relative to the cut, hence ``start - session.start``.
        """
        session = self.sessions[session_index]
        offset = start - float(session.start)
        cut = session.truncate(offset=offset, duration=end - start,
                               keep_excessive_supervisions=False)
        sample_rate = int(cut.sampling_rate)
        if sample_rate != self.sample_rate:
            raise ValueError(f"cut {cut.id} has sample rate {sample_rate}; "
                             f"expected {self.sample_rate}.")
        tensor = torch.as_tensor(cut.load_audio(), dtype=torch.float32)
        if tensor.ndim == 2:
            tensor = tensor.mean(dim=0)          # (C, N) -> (N,)
        elif tensor.ndim != 1:
            raise ValueError(f"Expected 1-D or 2-D audio, got {tuple(tensor.shape)}.")
        return tensor.numpy()

    def __getitem__(self, index: int) -> Dict:
        example = self.examples[index]
        chunk = example.chunk
        if self._cache_dir is not None:
            speech, vae_tok_len, duration = self._cached_speech(index)
        else:                                     # slow path (no cache)
            audio = self._load_region(chunk.session_index, chunk.start, chunk.end)
            speech, vae_tok_len, duration = prepare_speech(audio, self.sample_rate, self.normalizer)
        input_ids, acoustic = self.prompt(vae_tok_len, duration)
        n_frames = min(self.num_frames, max(1, math.ceil(duration * self.fps)))
        return {
            "speech": speech,
            "vae_tok_len": vae_tok_len,
            "input_ids": input_ids,
            "acoustic_input_mask": acoustic,
            "activity": self._activity(example, 0.0),   # (S, T_max), rows ordered by onset
            "n_frames": n_frames,
        }


def collate_diar(batch: List[Dict], stride: int, pad_id: int) -> Dict[str, torch.Tensor]:
    """Right-padded teacher-forcing batch + left-padded prompt-only copy for generation."""
    B = len(batch)
    n_steps = [math.ceil(b["n_frames"] / stride) for b in batch]
    P = [len(b["input_ids"]) for b in batch]
    S_len = max(p + n for p, n in zip(P, n_steps))
    Lmax = max(n_steps)

    input_ids = torch.full((B, S_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, S_len), dtype=torch.long)
    acoustic = torch.zeros((B, S_len), dtype=torch.bool)
    act_pos = torch.zeros((B, Lmax), dtype=torch.long)
    tgt_pos = torch.zeros((B, Lmax + 1), dtype=torch.long)

    P_max = max(P)
    gen_ids = torch.full((B, P_max), pad_id, dtype=torch.long)
    gen_mask = torch.zeros((B, P_max), dtype=torch.long)
    gen_acoustic = torch.zeros((B, P_max), dtype=torch.bool)

    max_wav = max(b["speech"].numel() for b in batch)
    max_vae = max(b["vae_tok_len"] for b in batch)
    speech = torch.zeros((B, max_wav), dtype=torch.float32)
    speech_masks = torch.zeros((B, max_vae), dtype=torch.bool)

    for i, b in enumerate(batch):
        p, n = P[i], n_steps[i]
        ids = torch.tensor(b["input_ids"], dtype=torch.long)
        am = torch.tensor(b["acoustic_input_mask"], dtype=torch.bool)
        input_ids[i, :p] = ids
        attention_mask[i, :p + n] = 1
        acoustic[i, :p] = am
        act_pos[i, :n] = torch.arange(p, p + n)
        tgt_pos[i, :n + 1] = torch.arange(p - 1, p + n)
        gen_ids[i, P_max - p:] = ids                     # left padding for generation
        gen_mask[i, P_max - p:] = 1
        gen_acoustic[i, P_max - p:] = am
        speech[i, :b["speech"].numel()] = b["speech"]
        speech_masks[i, :b["vae_tok_len"]] = True

    return {
        "input_ids": input_ids, "attention_mask": attention_mask, "acoustic_input_mask": acoustic,
        "act_pos": act_pos, "tgt_pos": tgt_pos,
        "n_steps": torch.tensor(n_steps, dtype=torch.long),
        "n_frames": torch.tensor([b["n_frames"] for b in batch], dtype=torch.long),
        "speech_tensors": speech, "speech_masks": speech_masks,
        "activity": torch.stack([b["activity"] for b in batch], dim=0),
        "gen_input_ids": gen_ids, "gen_attention_mask": gen_mask, "gen_acoustic_mask": gen_acoustic,
    }


class DiarData(L.LightningDataModule):
    def __init__(self, tokenizer, batch_size: int, train_manifests: Sequence[str],
                 val_manifests: Sequence[str], stride: int, audio_root: Optional[str] = None,
                 sample_rate: int = 16000, fps: int = 100, max_chunk_duration: float = 30.0,
                 max_speakers: int = 4, min_chunk_seconds: float = 1.0, num_workers: int = 2,
                 prefetch_factor: int = 4, val_num_workers: Optional[int] = None,
                 cache_dir: Optional[str] = None, cache_workers: int = 16):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_num_workers = num_workers if val_num_workers is None else val_num_workers
        self.prefetch_factor = prefetch_factor
        common = dict(tokenizer=tokenizer, audio_root=audio_root, sample_rate=sample_rate, fps=fps,
                      max_chunk_duration=max_chunk_duration, max_speakers=max_speakers,
                      min_chunk_seconds=min_chunk_seconds)
        self.train_dataset = AudioActivityDataset(train_manifests, **common)
        print("train stats:", dict(self.train_dataset.stats))
        self.val_dataset = AudioActivityDataset(val_manifests, **common)
        print("val stats:", dict(self.val_dataset.stats))
        if cache_dir:
            for name, ds in (("train", self.train_dataset), ("val", self.val_dataset)):
                d = Path(cache_dir) / name
                build_audio_cache(ds, d, num_proc=cache_workers)
                ds.attach_cache(d)
        else:
            print("WARNING: no audio cache -> audio is decoded per sample (slow)")
        self.collate = partial(collate_diar, stride=stride, pad_id=self.train_dataset.prompt.eos_id)

    def _loader(self, dataset, shuffle: bool, workers: int):
        # persistent workers: no worker restart around every validation / epoch (stalls);
        # 1 CPU thread per worker
        extra = dict(persistent_workers=True, prefetch_factor=self.prefetch_factor,
                     worker_init_fn=_worker_init) if workers > 0 else {}
        return torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                                           num_workers=workers, collate_fn=self.collate,
                                           pin_memory=torch.cuda.is_available(), **extra)

    def train_dataloader(self):
        return self._loader(self.train_dataset, True, self.num_workers)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False, self.val_num_workers)


def _worker_init(_worker_id: int) -> None:
    """Avoid CPU oversubscription: each loader worker uses one intra-op thread."""
    torch.set_num_threads(1)


def benchmark_loader(loader, n_batches: int) -> None:
    """Time n train batches without the model: shows whether data loading is the bottleneck."""
    import time
    times, t0 = [], time.perf_counter()
    for i, _ in enumerate(loader):
        t1 = time.perf_counter()
        times.append(t1 - t0)
        t0 = t1
        if i + 1 >= n_batches:
            break
    w = np.array(times[1:] or times)        # drop the first batch (worker start-up)
    print(f"[loader bench] {len(times)} batches: first {times[0]:.2f}s | mean {w.mean():.3f}s "
          f"| p95 {np.percentile(w, 95):.3f}s | max {w.max():.3f}s per batch")


def check_alignment(dataset: AudioActivityDataset, n: int = 4,
                    out_dir: str = "/kaggle/working/align_check", seed: int = 0) -> None:
    """Sanity check that loaded audio and activity labels cover the same region.

    For n random chunks: prints timing info and the mean frame energy (dB) on
    frames where some speaker is active vs. frames where nobody is (active should
    be clearly louder), and dumps chunk_i.wav + chunk_i.png for listening/viewing.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    hop = dataset.sample_rate // dataset.fps
    for j, i in enumerate(idx):
        ex = dataset.examples[int(i)]
        ch = ex.chunk
        sess = dataset.sessions[ch.session_index]
        audio = dataset._load_region(ch.session_index, ch.start, ch.end)
        act = dataset._activity(ex, 0.0).numpy()                        # (S, T_max)
        T = min(act.shape[1], len(audio) // hop)
        frames = audio[: T * hop].reshape(T, hop)
        db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
        any_act = act[:, :T].max(axis=0) > 0.5
        a_db = float(db[any_act].mean()) if any_act.any() else float("nan")
        s_db = float(db[~any_act].mean()) if (~any_act).any() else float("nan")
        flag = "" if not (a_db <= s_db + 3.0) else "   <-- WARNING: possible misalignment"
        print(f"[align {j}] {ch.session_id} cut.start={float(sess.start):.2f} "
              f"cut.dur={float(sess.duration):.1f} "
              f"chunk=[{ch.start:.2f},{ch.end:.2f}] audio={len(audio) / dataset.sample_rate:.2f}s "
              f"act_frames={int(math.ceil((ch.end - ch.start) * dataset.fps))} "
              f"active={a_db:.1f}dB silent={s_db:.1f}dB{flag}")
        try:
            import soundfile as sf
            sf.write(str(out / f"chunk_{j}.wav"), audio, dataset.sample_rate)
        except Exception as err:  # pragma: no cover
            print(f"  (wav not written: {err})")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            t = np.arange(T) / dataset.fps
            fig, axes = plt.subplots(2, 1, figsize=(14, 4), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1]})
            axes[0].plot(t, db, lw=0.6)
            axes[0].set_ylabel("frame dB")
            axes[1].imshow(act[:, :T], aspect="auto", interpolation="nearest", cmap="Greys",
                           extent=(0, T / dataset.fps, act.shape[0] - 0.5, -0.5))
            axes[1].set_ylabel("speaker")
            axes[1].set_xlabel("seconds (from chunk start)")
            fig.suptitle(f"{ch.session_id} [{ch.start:.2f}, {ch.end:.2f}]")
            fig.tight_layout()
            fig.savefig(out / f"chunk_{j}.png", dpi=100)
            plt.close(fig)
        except Exception as err:  # pragma: no cover
            print(f"  (png not written: {err})")
    print(f"alignment check written to {out}")


import argparse
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy


# ============================================================
# Model: VibeVoice-ASR backbone (full precision, no quantization) + activity embeddings / heads
# ============================================================
class VibeVoiceDiarizer(nn.Module):
    """Unquantized (bf16) VibeVoice-ASR with the text head replaced by activity heads.

    Starts with the backbone frozen (stage 1: act_emb + heads); ``enable_lora`` adds
    LoRA adapters to the Qwen LM (stage 2). ``head_hidden > 0``: per-codebook MLP
    heads (H -> head_hidden -> K+1); ``head_hidden == 0``: linear heads (H -> K+1).
    """

    def __init__(self, model_path: str, n_q: int, codebook_size: int,
                 torch_dtype: torch.dtype = torch.bfloat16, speech_enc_fp32: bool = False,
                 gradient_checkpointing: bool = True, head_hidden: int = 1024,
                 head_dropout: float = 0.0, attn_implementation: str = "sdpa"):
        super().__init__()
        from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration

        self.n_q = n_q
        self.codebook_size = codebook_size
        self.eos_class = codebook_size
        self.freeze_backbone = True
        self.speech_enc_fp32 = speech_enc_fp32
        self.gradient_checkpointing = gradient_checkpointing

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        on_gpu = torch.cuda.is_available()
        device = f"cuda:{local_rank}" if on_gpu else "cpu"
        vv = VibeVoiceASRForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch_dtype, attn_implementation=attn_implementation,
            device_map={"": local_rank} if on_gpu else None)
        vv.lm_head = nn.Identity()                       # text head unused
        for p in vv.parameters():
            p.requires_grad = False
        if speech_enc_fp32:
            for name in ("acoustic_tokenizer", "semantic_tokenizer",
                         "acoustic_connector", "semantic_connector"):
                getattr(vv.model, name).float()
            vv.config.torch_dtype = torch.float32        # encode_speech casts audio to this dtype
        self.vv = vv
        self._enable_checkpointing()                     # backprop through the LLM (act_emb / LoRA)

        H = vv.config.decoder_config.hidden_size
        emb_std = float(vv.get_input_embeddings().weight.float().std())
        self.act_emb = nn.ModuleList(nn.Embedding(codebook_size, H) for _ in range(n_q))
        for e in self.act_emb:
            nn.init.normal_(e.weight, std=emb_std / math.sqrt(n_q))   # sum over n_q ~ token scale

        def _head():   # one projection per codebook, K+1 classes (EOS = K)
            if head_hidden <= 0:
                return nn.Linear(H, codebook_size + 1)
            return nn.Sequential(nn.Linear(H, head_hidden), nn.GELU(), nn.Dropout(head_dropout),
                                 nn.Linear(head_hidden, codebook_size + 1))
        self.act_heads = nn.ModuleList(_head() for _ in range(n_q))
        self.act_emb.to(device)                          # fp32 trainable params under bf16 autocast
        self.act_heads.to(device)

    def _enable_checkpointing(self):
        if self.gradient_checkpointing:
            self.vv.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

    def enable_lora(self, r: int = 32, alpha: int = 64, dropout: float = 0.05):
        """Stage 2: wrap the Qwen LM with trainable LoRA adapters (base weights stay frozen)."""
        if not self.freeze_backbone:
            return
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        self.vv.model.language_model = get_peft_model(self.vv.model.language_model, cfg)
        self.freeze_backbone = False
        self._enable_checkpointing()

    # ---------------- pieces ----------------
    @property
    def lm(self):
        return self.vv.model.language_model

    @property
    def device(self) -> torch.device:
        return self.act_emb[0].weight.device

    def _embed_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, L, n_q) in [0, K) -> (B, L, H)."""
        return sum(self.act_emb[k](codes[..., k]) for k in range(self.n_q))

    def _heads(self, h: torch.Tensor) -> torch.Tensor:
        """h (..., H) -> logits (..., n_q, K+1) in fp32."""
        h = h.float()
        return torch.stack([head(h) for head in self.act_heads], dim=-2).float()

    def _prompt_embeds(self, input_ids, acoustic_mask, speech_tensors, speech_masks):
        embeds = self.vv.get_input_embeddings()(input_ids).clone()
        # frozen speech encoders: no graph; fp32 encoders must run outside autocast
        with torch.no_grad(), torch.autocast(device_type=embeds.device.type,
                                             enabled=not self.speech_enc_fp32):
            feats = self.vv.encode_speech(speech_tensors=speech_tensors, speech_masks=speech_masks)
        embeds[acoustic_mask] = feats.to(embeds.dtype)
        return embeds

    # ---------------- teacher forcing ----------------
    def forward(self, batch: Dict[str, torch.Tensor], codes: torch.Tensor) -> torch.Tensor:
        """codes: (B, >=Lmax, n_q) ground-truth codes. Returns logits (B, Lmax+1, n_q, K+1)."""
        act_pos, tgt_pos, n_steps = batch["act_pos"], batch["tgt_pos"], batch["n_steps"]
        Lmax = act_pos.shape[1]
        embeds = self._prompt_embeds(batch["input_ids"], batch["acoustic_input_mask"],
                                     batch["speech_tensors"], batch["speech_masks"])
        steps = torch.arange(Lmax, device=embeds.device)[None]
        valid = steps < n_steps[:, None]                                       # (B, Lmax)
        codes_in = codes[:, :Lmax].clamp(min=0)
        act = self._embed_codes(codes_in).to(embeds.dtype)                     # carries grad
        bi, ti = valid.nonzero(as_tuple=True)
        embeds[bi, act_pos[bi, ti]] = act[bi, ti]
        hidden = self.lm(inputs_embeds=embeds, attention_mask=batch["attention_mask"],
                         use_cache=False, return_dict=True).last_hidden_state
        h = hidden.gather(1, tgt_pos[..., None].expand(-1, -1, hidden.shape[-1]))
        return self._heads(h)

    # ---------------- greedy generation ----------------
    @torch.no_grad()
    def generate(self, gen_input_ids, gen_attention_mask, gen_acoustic_mask,
                 speech_tensors, speech_masks, max_steps: int):
        """Left-padded prompts -> codes (B, max_steps, n_q) and lengths (B,) (steps before EOS)."""
        embeds = self._prompt_embeds(gen_input_ids, gen_acoustic_mask, speech_tensors, speech_masks)
        mask = gen_attention_mask
        pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
        out = self.lm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                      use_cache=True, return_dict=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        next_pos = pos[:, -1:] + 1

        B = embeds.shape[0]
        codes = torch.zeros((B, max_steps, self.n_q), dtype=torch.long, device=embeds.device)
        lengths = torch.full((B,), max_steps, dtype=torch.long, device=embeds.device)
        done = torch.zeros(B, dtype=torch.bool, device=embeds.device)
        for t in range(max_steps + 1):
            logits = self._heads(h)                                   # (B, n_q, K+1)
            is_eos = logits[:, 0].argmax(-1) == self.eos_class        # head 0 decides the end
            newly = is_eos & ~done
            lengths[newly] = t
            done |= is_eos
            if t == max_steps or bool(done.all()):
                break
            step = logits[..., :self.codebook_size].argmax(-1)       # EOS masked out of codes
            codes[:, t] = step
            e = self._embed_codes(step[:, None]).to(embeds.dtype)
            mask = torch.cat([mask, mask.new_ones(B, 1)], dim=1)
            out = self.lm(inputs_embeds=e, attention_mask=mask, position_ids=next_pos,
                          past_key_values=past, use_cache=True, return_dict=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
            next_pos = next_pos + 1
        return codes, lengths

    # ---------------- unlimited-length inference ----------------
    @torch.no_grad()
    def diarize(self, audio: np.ndarray, codec: ActivityRVQCodec, prompt: DiarPrompt,
                sample_rate: int = 16000, fps: int = 100, normalizer=None) -> torch.Tensor:
        """Mono audio of any length -> activity probabilities (max_speakers, T), T = ceil(dur*fps)."""
        device = self.device
        speech, vae_len, duration = prepare_speech(audio, sample_rate, normalizer)
        ids, acoustic = prompt(vae_len, duration)
        T = max(1, math.ceil(duration * fps))
        max_steps = math.ceil(T / codec.stride)
        codes, lengths = self.generate(
            torch.tensor([ids], device=device), torch.ones((1, len(ids)), dtype=torch.long, device=device),
            torch.tensor([acoustic], dtype=torch.bool, device=device), speech[None].to(device),
            torch.ones((1, vae_len), dtype=torch.bool, device=device), max_steps)
        probs = codec.decode(codes, max_steps * codec.stride)[0, :, :T]
        probs[:, int(lengths[0]) * codec.stride:] = 0.0                # after EOS -> silence
        return probs


def load_trainable(task: L.LightningModule, path: str) -> None:
    """Load trainable weights (.pt from trainable_state_dict, or a Lightning .ckpt) into the task."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {(k if k.startswith("diar.") else f"diar.{k}"): v for k, v in state.items()}
    missing, unexpected = task.load_state_dict(state, strict=False)
    miss_act = [k for k in missing if k.startswith("diar.act_")]
    print(f"loaded {path}: {sum(k.startswith('diar.act_') for k in state)} act_* tensors, "
          f"{sum('lora_' in k for k in state)} lora tensors, {len(unexpected)} unexpected")
    if miss_act:
        raise RuntimeError(f"act_* weights missing from {path}: {miss_act[:4]} ...")


# ============================================================
# Metrics
# ============================================================
def pit_der_stats(pred: torch.Tensor, ref: torch.Tensor):
    """Frame DER stats with the best speaker permutation per sample. (B, S, T) -> 4 x (B,)."""
    S = pred.shape[1]
    best = None
    for perm in permutations(range(S)):
        ms, fa, cs, n_ref = frame_der_stats(pred[:, list(perm)], ref)
        err = ms + fa + cs
        if best is None:
            best = [err, ms, fa, cs, n_ref]
        else:
            better = err < best[0]
            for j, v in enumerate((err, ms, fa, cs, n_ref)):
                best[j] = torch.where(better, v, best[j])
    return best[1], best[2], best[3], best[4]


# ============================================================
# Lightning module
# ============================================================
class VibeVoiceDiarTask(L.LightningModule):
    def __init__(self, diar: VibeVoiceDiarizer, codec: ActivityRVQCodec,
                 cb_weights: Optional[Sequence[float]] = None, lr_head: float = 1e-3,
                 lr_lora: float = 1e-4, warmup_steps: int = 100, val_gen_batches: int = 2,
                 eval_nq: Sequence[int] = (2, 4)):
        super().__init__()
        self.save_hyperparameters(ignore=["diar", "codec"])
        self.strict_loading = False                     # checkpoints hold trainable weights only
        self.diar = diar
        self.codec = codec
        for p in self.codec.parameters():
            p.requires_grad = False
        n_q = diar.n_q
        w = torch.ones(n_q) if cb_weights is None else torch.tensor(list(cb_weights), dtype=torch.float)
        assert w.numel() == n_q, "CB_WEIGHTS must have n_q entries"
        self.register_buffer("cb_weights", w / w.sum(), persistent=False)
        self.eval_nq = [k for k in eval_nq if 0 < k < n_q]
        self._nq_probe_ok = True

    # keep frozen parts in eval mode (no RVQ EMA / k-means updates, no dropout in tokenizers)
    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.eval()
        m = self.diar.vv.model
        for name in ("acoustic_tokenizer", "semantic_tokenizer",
                     "acoustic_connector", "semantic_connector"):
            getattr(m, name).eval()
        # the LLM follows `mode`: HF gradient checkpointing only runs in train mode
        # (Qwen2 dropout is 0, so train mode changes nothing else)
        return self

    # ---------------- targets ----------------
    @torch.no_grad()
    def _targets(self, batch):
        with torch.autocast(device_type=self.device.type, enabled=False):    # exact fp32 RVQ codes
            codes = self.codec.encode(batch["activity"].float())             # (B, L_grid, n_q)
        n_steps = batch["n_steps"]
        Lmax = int(batch["act_pos"].shape[1])
        if codes.shape[1] < Lmax:
            codes = F.pad(codes, (0, 0, 0, Lmax - codes.shape[1]))
        codes = codes[:, :Lmax].clamp(min=0)
        B = codes.shape[0]
        tgt = torch.full((B, Lmax + 1, self.diar.n_q), -100, dtype=torch.long, device=codes.device)
        steps = torch.arange(Lmax + 1, device=codes.device)[None]
        is_code = steps[:, :Lmax] < n_steps[:, None]
        tgt[:, :Lmax][is_code] = codes[is_code]
        tgt[torch.arange(B, device=codes.device), n_steps] = self.diar.eos_class
        return codes, tgt

    def _loss(self, logits, tgt):
        K1 = logits.shape[-1]
        per_cb = torch.stack([
            F.cross_entropy(logits[:, :, k].reshape(-1, K1), tgt[:, :, k].reshape(-1), ignore_index=-100)
            for k in range(self.diar.n_q)])
        return (per_cb * self.cb_weights).sum(), per_cb

    @torch.no_grad()
    def _acc(self, logits, tgt, prefix: str) -> Dict[str, torch.Tensor]:
        pred = logits.argmax(-1)
        valid = tgt != -100
        out = {}
        for k in range(self.diar.n_q):
            v = valid[..., k]
            out[f"{prefix}acc_cb{k}"] = (pred[..., k][v] == tgt[..., k][v]).float().mean()
        eos = tgt[..., 0] == self.diar.eos_class
        out[f"{prefix}eos_acc"] = (pred[..., 0][eos] == self.diar.eos_class).float().mean()
        return out

    # ---------------- train ----------------
    def training_step(self, batch, batch_idx):
        codes, tgt = self._targets(batch)
        logits = self.diar(batch, codes)
        loss, per_cb = self._loss(logits, tgt)
        self.log("tl", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        acc = self._acc(logits, tgt, "t")
        self.log_dict(acc, on_step=True, on_epoch=True, logger=True, sync_dist=True)
        self.log("tacc0", acc["tacc_cb0"], prog_bar=True, logger=False)
        return loss

    # ---------------- validation ----------------
    def on_validation_epoch_start(self):
        # rows: full n_q, then eval_nq probes; cols: ms, fa, cs, ref, |len err|, n
        self._val_acc = torch.zeros(1 + len(self.eval_nq), 6, device=self.device)

    def _decode_der(self, codes, lengths, batch, level: int, k: Optional[int] = None):
        stride = self.codec.stride
        T_grid = batch["activity"].shape[-1]
        L = codes.shape[1]
        use = codes if k is None else codes[..., :k]
        with torch.autocast(device_type=self.device.type, enabled=False):
            pred = self.codec.logits_from_indices(use, L * stride) > 0
        T = min(T_grid, pred.shape[-1])
        pred = F.pad(pred[..., :T], (0, T_grid - T))
        frames = torch.arange(T_grid, device=pred.device)[None]
        keep = (frames < (lengths * stride)[:, None]) & (frames < batch["n_frames"][:, None])
        pred = pred & keep[:, None]
        ref = (batch["activity"] > 0.5) & (frames < batch["n_frames"][:, None])[:, None]
        ms, fa, cs, n_ref = pit_der_stats(pred, ref)
        acc = self._val_acc[level]
        acc[0] += ms.sum(); acc[1] += fa.sum(); acc[2] += cs.sum(); acc[3] += n_ref.sum()
        acc[4] += (lengths - batch["n_steps"]).abs().sum().float()
        acc[5] += float(lengths.numel())

    def validation_step(self, batch, batch_idx):
        codes, tgt = self._targets(batch)
        logits = self.diar(batch, codes)
        loss, _ = self._loss(logits, tgt)
        self.log("vl", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log_dict(self._acc(logits, tgt, "v"), on_step=False, on_epoch=True, logger=True, sync_dist=True)

        if batch_idx < self.hparams.val_gen_batches:
            max_steps = int(batch["n_steps"].max())
            gen_codes, lengths = self.diar.generate(
                batch["gen_input_ids"], batch["gen_attention_mask"], batch["gen_acoustic_mask"],
                batch["speech_tensors"], batch["speech_masks"], max_steps)
            self._decode_der(gen_codes, lengths, batch, level=0)
            if self._nq_probe_ok:
                for level, k in enumerate(self.eval_nq, start=1):
                    try:
                        self._decode_der(gen_codes, lengths, batch, level=level, k=k)
                    except Exception as err:   # vector_quantize_pytorch API differences
                        rank_zero_info(f"n_q probe disabled: {err}")
                        self._nq_probe_ok = False
                        break
        return loss

    def on_validation_epoch_end(self):
        acc = self.trainer.strategy.reduce(self._val_acc, reduce_op="sum")
        names = [""] + [f"_nq{k}" for k in self.eval_nq]
        for level, suffix in enumerate(names):
            ms, fa, cs, ref, len_err, n = acc[level].tolist()
            if ref <= 0:
                continue
            self.log(f"vder{suffix}", 100 * (ms + fa + cs) / ref, prog_bar=(suffix == ""), logger=True)
            if suffix == "":
                self.log_dict({"vms": 100 * ms / ref, "vfa": 100 * fa / ref, "vcs": 100 * cs / ref,
                               "vlen_err": len_err / max(n, 1.0)}, logger=True)

    # ---------------- checkpoint: trainable weights only ----------------
    def _keep_key(self, key: str) -> bool:
        return key.startswith("diar.act_") or "lora_" in key

    def on_save_checkpoint(self, checkpoint):
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if self._keep_key(k)}

    def trainable_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if self._keep_key(k)}

    # ---------------- optimizer ----------------
    def configure_optimizers(self):
        head, lora = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (lora if "lora_" in name else head).append(p)
        groups = [{"params": head, "lr": self.hparams.lr_head}]
        if lora:
            groups.append({"params": lora, "lr": self.hparams.lr_lora})
        rank_zero_info(f"trainable params: heads/emb {sum(p.numel() for p in head):,}, "
                       f"lora {sum(p.numel() for p in lora):,}")
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warmup = min(int(self.hparams.warmup_steps), max(1, total // 10))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def load_codec(ckpt_path: str, **codec_kwargs) -> ActivityRVQCodec:
    codec = ActivityRVQCodec(**codec_kwargs)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    codec_state = {k[len("codec."):]: v for k, v in state.items() if k.startswith("codec.")} or state
    codec.load_state_dict(codec_state)
    return codec.eval()


if __name__ == "__main__":
    # ---------------- config ----------------
    MODEL_PATH = "/home/voice/data/voice/voice-models/VibeVoice-ASR-7B"   # local VibeVoice-ASR-7B
    # tokenizer: taken from MODEL_PATH if it has tokenizer_config.json, else from QWEN_TOKENIZER
    # (a local Qwen2.5-7B folder, or the hub name "Qwen/Qwen2.5-7B" which downloads it)
    QWEN_TOKENIZER = "/home/voice/data/voice/voice-models/Qwen/Qwen2.5-7B"   # local Qwen2.5-7B
    CODEC_CKPT = "/kaggle/input/datasets/ngcthun/a-codec-ckpt/ActivityCodecBal-epoch19-vder4.3460.ckpt"
    AUDIO_ROOT = None                  # prefix for recording paths in the manifests (None = as-is)
    OUT_ROOT = Path("/kaggle/working/vvdiar_full")   # per-stage checkpoints / final weights, logs, align check

    # Audio cache: put it on a FAST LOCAL disk (NVMe), never on a network mount like /kaggle/input.
    # ~173 MB per hour of audio (24 kHz float16). Built once (first launch), reused by stage 2.
    # None = old behaviour (decode every sample on the fly; slow).
    AUDIO_CACHE = str(OUT_ROOT / "audio_cache")
    CACHE_WORKERS = 16                 # processes used to build the cache (one session per process)

    # Data
    SAMPLE_RATE = 16000                # processing rate; resampled to 24 kHz for the tokenizers
    MAX_CHUNK_DURATION = 30.0          # training chunk length (mt-asr chunking); inference is unlimited
    MIN_CHUNK_SECONDS = 1.0
    FPS = 100
    MAX_SPEAKERS = 8
    NUM_WORKERS = 8                    # train loader workers (with the cache, 4-8 is plenty)
    VAL_NUM_WORKERS = 4
    PREFETCH_FACTOR = 4                # batches buffered per worker

    # Activity codec (must match CODEC_CKPT)
    LATENT_DIM = 64
    N_Q = 4
    CODEBOOK_SIZE = 1024
    N_DOWN = 8                 # stride 2**N_DOWN

    # Model (full precision, no 4-bit)
    TORCH_DTYPE = torch.bfloat16
    SPEECH_ENC_FP32 = False
    HEAD_HIDDEN = 0                    # 0 = linear heads (as in the draft); e.g. 1024 = per-codebook MLP
    HEAD_DROPOUT = 0.1
    LORA_R, LORA_ALPHA, LORA_DROPOUT = 32, 64, 0.05

    # Shared training settings
    CB_WEIGHTS = None                  # None = uniform over codebooks
    VAL_GEN_BATCHES = 20               # validation batches decoded autoregressively (DER)
    EVAL_NQ = (2, 4)
    ALIGN_CHECK = 4                    # stage 1: dump/inspect this many val chunks (0 = off)
    DEVICES = "auto"                   # all visible GPUs
    DDP_FIND_UNUSED = False            # set True if DDP reports unused parameters
    QUICK = False                      # dry run: a few batches per stage
    BENCH_LOADER = 0                   # >0: time this many train batches (no model) and exit
    PROFILER = None                    # "simple": Lightning prints where time goes after fit
    SEED = 42

    # Stages: one per launch (--stage 1, then --stage 2)
    # Tuned for a single B200 (192 GB): no gradient checkpointing (saves ~30% compute),
    # batch 16 x accum 1 (same effective batch 16 as before). If you run out of memory,
    # set grad_ckpt=True or go back to batch_size=8, accum=2.
    DEFAULT_STAGE = 1
    STAGES = {
        1: dict(name="stage1", lora=False, epochs=3, lr_head=5e-4, lr_lora=0.0,
                warmup_steps=500, batch_size=16, accum=1, grad_ckpt=False,
                val_check_interval=0.5, init_from=None),
        2: dict(name="stage2", lora=True, epochs=5, lr_head=2e-4, lr_lora=1e-4,
                warmup_steps=500, batch_size=16, accum=1, grad_ckpt=False,
                val_check_interval=0.5,
                init_from=str(OUT_ROOT / "stage1" / "diar_trainable.pt")),
    }

    TRAIN_MANIFESTS = [
        '/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_train.jsonl',
        '/kaggle/input/datasets/ngcthun/mt-notsofar/data/manifests/notsofar1/notsofar1_sdm_train_set_240825.1_train_cutset.jsonl',
        '/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_dev.jsonl',
        '/kaggle/input/datasets/ngcthun/mt-notsofar/data/manifests/notsofar1/notsofar1_sdm_dev_set_240825.1_dev1_cutset.jsonl',
    ]
    VAL_MANIFESTS = [
        '/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_test.jsonl',
        '/kaggle/input/datasets/ngcthun/mt-notsofar/data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl',
    ]

    # ---------------- run one stage ----------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=DEFAULT_STAGE, choices=sorted(STAGES))
    parser.add_argument("--init_from", type=str, default=None,
                        help="override the stage's init weights (.pt from trainable_state_dict or .ckpt)")
    args, _ = parser.parse_known_args()
    cfg = dict(STAGES[args.stage])
    if args.init_from is not None:
        cfg["init_from"] = args.init_from
    stage_dir = OUT_ROOT / cfg["name"]

    L.seed_everything(SEED, workers=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from vibevoice.modular.modular_vibevoice_text_tokenizer import VibeVoiceASRTextTokenizerFast
    tok_src = MODEL_PATH if (Path(MODEL_PATH) / "tokenizer_config.json").exists() else QWEN_TOKENIZER
    print(f"tokenizer from: {tok_src}")
    tokenizer = VibeVoiceASRTextTokenizerFast.from_pretrained(tok_src)

    codec = load_codec(CODEC_CKPT, max_speakers=MAX_SPEAKERS, latent_dim=LATENT_DIM,
                       n_q=N_Q, codebook_size=CODEBOOK_SIZE, n_down=N_DOWN)

    # Data first: the audio cache is built (once) before the 7B model is loaded
    data = DiarData(tokenizer, cfg["batch_size"], TRAIN_MANIFESTS, VAL_MANIFESTS,
                    stride=codec.stride, audio_root=AUDIO_ROOT, sample_rate=SAMPLE_RATE, fps=FPS,
                    max_chunk_duration=MAX_CHUNK_DURATION, max_speakers=MAX_SPEAKERS,
                    min_chunk_seconds=MIN_CHUNK_SECONDS, num_workers=NUM_WORKERS,
                    prefetch_factor=PREFETCH_FACTOR, val_num_workers=VAL_NUM_WORKERS,
                    cache_dir=AUDIO_CACHE, cache_workers=CACHE_WORKERS)
    if BENCH_LOADER:
        benchmark_loader(data.train_dataloader(), BENCH_LOADER)
        sys.exit(0)
    if args.stage == 1 and ALIGN_CHECK and int(os.environ.get("LOCAL_RANK", 0)) == 0:
        check_alignment(data.val_dataset, n=ALIGN_CHECK, out_dir=str(OUT_ROOT / "align_check"))

    diar = VibeVoiceDiarizer(MODEL_PATH, n_q=N_Q, codebook_size=CODEBOOK_SIZE, torch_dtype=TORCH_DTYPE,
                             speech_enc_fp32=SPEECH_ENC_FP32,
                             gradient_checkpointing=cfg["grad_ckpt"],
                             head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT)
    if cfg["lora"]:
        diar.enable_lora(LORA_R, LORA_ALPHA, LORA_DROPOUT)

    model = VibeVoiceDiarTask(diar, codec, cb_weights=CB_WEIGHTS, lr_head=cfg["lr_head"],
                              lr_lora=cfg["lr_lora"], warmup_steps=cfg["warmup_steps"],
                              val_gen_batches=VAL_GEN_BATCHES, eval_nq=EVAL_NQ)
    if cfg["init_from"]:
        if not Path(cfg["init_from"]).exists():
            raise FileNotFoundError(f"stage {args.stage} init weights not found: {cfg['init_from']} "
                                    "(run stage 1 first, or set init_from / --init_from)")
        load_trainable(model, cfg["init_from"])

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{cfg['name']}] trainable parameters: {n_train:,}")

    checkpoint_callback = ModelCheckpoint(dirpath=str(stage_dir / "checkpoints"),
                                          save_top_k=3, monitor="vder", mode="min", save_last=True,
                                          filename="VVDiar-{epoch}-{step}-{vder:.4f}")
    logger = TensorBoardLogger(str(OUT_ROOT / "log"), name="VibeVoiceDiarFull", version=cfg["name"])

    trainer = L.Trainer(accelerator="gpu",
                        devices=DEVICES,
                        strategy=DDPStrategy(find_unused_parameters=DDP_FIND_UNUSED),
                        precision="bf16-mixed",
                        callbacks=[checkpoint_callback, CustomProgressBar(),
                                   LearningRateMonitor(logging_interval="step")],
                        max_epochs=1 if QUICK else cfg["epochs"],
                        limit_train_batches=20 if QUICK else 1.0,
                        limit_val_batches=4 if QUICK else 1.0,
                        val_check_interval=1.0 if QUICK else cfg["val_check_interval"],
                        accumulate_grad_batches=cfg["accum"],
                        gradient_clip_val=1.0,
                        num_sanity_val_steps=0,
                        profiler=PROFILER,
                        logger=logger)
    trainer.fit(model, data)

    if trainer.is_global_zero:
        stage_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.trainable_state_dict(), stage_dir / "diar_trainable.pt")
        if cfg["lora"]:
            model.diar.lm.save_pretrained(str(stage_dir / "lora"))
        print(f"[{cfg['name']}] saved trainable weights to {stage_dir}")
