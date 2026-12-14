"""Data-only part of vibevoice_diar_train_draft_full_v3.py: build the chunk indexes and the audio
caches WITHOUT loading the model, so the training launch finds them ready.

The dataset code is copied unchanged from v3, so it writes exactly what v3 looks for. The cache
builder is a low-memory rewrite (same files, same values): chunks are written straight into the
session .npy instead of being collected in RAM, and the worker count follows the free RAM:
  * chunk index   INDEX_CACHE/index_<key>.npz    (key: manifests + chunking parameters)
  * audio cache   AUDIO_CACHE/{train,val,sim_val}/sess_<i>.npy + meta.npz (meta.npz written last;
                  an interrupted build is redone, a finished one is skipped)
  * RIR / noise header scans  INDEX_CACHE/aug_*.json (only if RIR_MANIFEST / NOISE_MANIFEST set)
Keep the config block below IDENTICAL to the one in v3 (paths, chunking, MAX_SPEAKERS, MONO, ...):
any difference gives other keys and training builds its own index / cache again.

Self-contained: no model, no tokenizer, no GPU, no VibeVoice / transformers / pytorch_lightning /
vector_quantize_pytorch. Needs torch, torchaudio, numpy, lhotse (soundfile, matplotlib for --check).
VibeVoice's AudioNormalizer (pure numpy) is copied below; if the VibeVoice source happens to be
importable, the copy is checked against it at start-up and the script stops on any difference.

Usage
    python vibevoice_diar_precache.py                       # train + val (+ sim_val if set)
    python vibevoice_diar_precache.py --splits train        # one split
    python vibevoice_diar_precache.py --index_only          # chunk indexes + stats only
"""
import os
import sys
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import random
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from lhotse import CutSet

# ============================================================
# Speaker-row order (copied from v3)
# ============================================================
def _order_rows_by_onset(activity: torch.Tensor) -> torch.Tensor:
    """Reorder speaker rows by first active frame; silent rows go last."""
    S, T = activity.shape
    active = activity > 0
    onset = torch.where(active.any(dim=1), active.float().argmax(dim=1),
                        torch.full((S,), T, dtype=torch.long))
    order = torch.argsort(onset, stable=True)
    return activity[order]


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
    kept speaker, shape (max_speakers, T). Used only to BUILD the compact chunk index of
    ``AudioActivityDataset`` (first launch); later launches reload that index instead.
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
# Prompt / audio helpers (copied from v3)
# ============================================================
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


def to_mono(audio, mode: str = "ch0") -> np.ndarray:
    """(C, N) or (N,) -> (N,). "ch0": first channel (safe for mic arrays); "mean": channel average."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        return a
    if a.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D audio, got {a.shape}.")
    return a[0] if mode == "ch0" else a.mean(0)


class AudioNormalizer:
    """Copy of vibevoice.processor.audio_utils.AudioNormalizer (used by training via v3's
    _audio_normalizer): scale to target_dB_FS RMS, then scale down if the peak exceeds 1."""

    def __init__(self, target_dB_FS: float = -25, eps: float = 1e-6):
        self.target_dB_FS = target_dB_FS
        self.eps = eps

    def tailor_dB_FS(self, audio: np.ndarray) -> tuple:
        rms = np.sqrt(np.mean(audio**2))
        scalar = 10 ** (self.target_dB_FS / 20) / (rms + self.eps)
        normalized_audio = audio * scalar
        return normalized_audio, rms, scalar

    def avoid_clipping(self, audio: np.ndarray, scalar: Optional[float] = None) -> tuple:
        if scalar is None:
            max_val = np.max(np.abs(audio))
            if max_val > 1.0:
                scalar = max_val + self.eps
            else:
                scalar = 1.0
        return audio / scalar, scalar

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        audio, _, _ = self.tailor_dB_FS(audio)
        audio, _ = self.avoid_clipping(audio)
        return audio


def _audio_normalizer():
    return AudioNormalizer()


def check_normalizer_matches_vibevoice(vibevoice_src: Optional[str] = None) -> None:
    """If the VibeVoice source is importable, the copy must give identical output to the
    original (else the cache would not match training). Skipped when it is not available."""
    if vibevoice_src and vibevoice_src not in sys.path:
        sys.path.append(vibevoice_src)
    try:
        from vibevoice.processor.audio_utils import AudioNormalizer as Original
    except Exception as err:
        print(f"normalizer: built-in copy (VibeVoice not importable here: {type(err).__name__})")
        return
    rng = np.random.default_rng(0)
    for x in (rng.normal(0, 0.05, 48000), rng.normal(0, 3.0, 16000), np.zeros(1600), rng.uniform(-1, 1, 7)):
        x = x.astype(np.float32)
        if not np.array_equal(AudioNormalizer()(x), Original()(x)):
            sys.exit("the copied AudioNormalizer differs from VibeVoice's: update the copy")
    print("normalizer: built-in copy, verified identical to VibeVoice's AudioNormalizer")


# ============================================================
# Training augmentation: RIR reverb + additive noise (NeMo manifests: audio_filepath, duration)
# ============================================================
class Augmentor:
    """Reverb / noise on 24 kHz speech; output has the same length (labels stay aligned).

    At init every RIR / noise file header is read (soundfile.info, no audio): native sample
    rate and channels are recorded, missing files and files below ``min_sr`` are dropped and a
    sample-rate summary is printed. At use time each file is resampled from ITS OWN rate.
    """

    def __init__(self, rir_manifest: Optional[str] = None, noise_manifest: Optional[str] = None,
                 p_rir: float = 0.5, p_noise: float = 0.5, snr_range=(0.0, 20.0),
                 min_sr: int = 16000, max_rir_seconds: float = 2.0, normalizer=None,
                 target_sr: int = MODEL_SAMPLE_RATE, cache_dir: Optional[str] = None):
        self.rirs = self._scan(rir_manifest, "rir", min_sr, cache_dir) if rir_manifest else []
        self.noises = self._scan(noise_manifest, "noise", min_sr, cache_dir) if noise_manifest else []
        self.p_rir = p_rir if self.rirs else 0.0
        self.p_noise = p_noise if self.noises else 0.0
        self.snr_range = (float(snr_range[0]), float(snr_range[1]))
        self.max_rir_seconds = max_rir_seconds
        self.normalizer = normalizer
        self.target_sr = target_sr
        self._resamplers: Dict[int, torch.nn.Module] = {}

    @property
    def active(self) -> bool:
        return self.p_rir > 0 or self.p_noise > 0

    @staticmethod
    def _scan(manifest: str, name: str, min_sr: int,
              cache_dir: Optional[str] = None) -> List[Tuple[str, int, int]]:
        """Header scan (sample rate / channels / frames) of every file, cached in cache_dir."""
        cache = None
        if cache_dir:
            key = hashlib.md5(json.dumps([_file_sig(manifest), min_sr]).encode()).hexdigest()
            cache = Path(cache_dir) / f"aug_{name}_{key}.json"
            if cache.exists():
                saved = json.loads(cache.read_text())
                print(saved["summary"] + " (header scan cached)")
                return [tuple(x) for x in saved["items"]]
        import soundfile as sf
        base = Path(manifest).parent
        items: List[Tuple[str, int, int]] = []
        srs: Dict[int, int] = defaultdict(int)
        chans: Dict[int, int] = defaultdict(int)
        missing = low = 0
        with open(manifest) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                fp = json.loads(line)["audio_filepath"]
                if not os.path.isabs(fp) and not os.path.exists(fp):
                    fp = str(base / fp)                     # relative to the manifest
                try:
                    info = sf.info(fp)
                except Exception:
                    missing += 1
                    continue
                sr = int(info.samplerate)
                srs[sr] += 1
                chans[int(info.channels)] += 1
                if sr < min_sr:
                    low += 1
                    continue
                items.append((fp, sr, int(info.frames)))
        summary = (f"[augment] {name}: {len(items)} usable files from {manifest} | sample rates "
                   f"{dict(sorted(srs.items()))} | channels {dict(sorted(chans.items()))} | "
                   f"dropped: {missing} missing/unreadable, {low} below {min_sr} Hz")
        print(summary)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(dict(summary=summary, items=items)))
            os.replace(tmp, cache)
        if not items:
            print(f"[augment] WARNING: no usable {name} files -> {name} augmentation disabled")
        return items

    def _resample(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.target_sr:
            return x
        rs = self._resamplers.get(sr)
        if rs is None:
            rs = self._resamplers[sr] = torchaudio.transforms.Resample(sr, self.target_sr)
        return rs(x)

    @staticmethod
    def _read(fp: str, start: int = 0, frames: int = -1) -> torch.Tensor:
        import soundfile as sf
        x, _ = sf.read(fp, start=start, frames=frames, dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(x[:, 0]))        # channel 0

    def _reverb(self, x: torch.Tensor) -> torch.Tensor:
        fp, sr, n = random.choice(self.rirs)
        rir = self._resample(self._read(fp, 0, min(n, int(self.max_rir_seconds * sr))), sr)
        if rir.numel() == 0 or float(rir.abs().max()) == 0.0:
            return x
        rir = rir / rir.norm()
        peak = int(rir.abs().argmax())                 # direct path -> no shift vs. the labels
        n_fft = x.numel() + rir.numel() - 1
        y = torch.fft.irfft(torch.fft.rfft(x, n_fft) * torch.fft.rfft(rir, n_fft), n_fft)
        return y[peak: peak + x.numel()]

    def _noise(self, x: torch.Tensor) -> torch.Tensor:
        fp, sr, n = random.choice(self.noises)
        need = int(math.ceil(x.numel() * sr / self.target_sr)) + 16
        if n >= need:
            noise = self._read(fp, random.randint(0, n - need), need)
        else:                                          # short file -> loop it
            noise = self._read(fp)
            noise = noise.repeat(int(math.ceil(need / max(1, noise.numel()))))[:need]
        noise = self._resample(noise, sr)[: x.numel()]
        if noise.numel() < x.numel():
            noise = F.pad(noise, (0, x.numel() - noise.numel()))
        p_s, p_n = float(x.pow(2).mean()), float(noise.pow(2).mean())
        if p_s <= 0 or p_n <= 0:
            return x
        snr = random.uniform(*self.snr_range)
        return x + noise * math.sqrt(p_s / (p_n * 10 ** (snr / 10)))

    def __call__(self, speech: torch.Tensor) -> torch.Tensor:
        x = speech.float()
        changed = False
        if self.p_rir > 0 and random.random() < self.p_rir:
            x, changed = self._reverb(x), True
        if self.p_noise > 0 and random.random() < self.p_noise:
            x, changed = self._noise(x), True
        if not changed:
            return speech
        if self.normalizer is not None:                # same level as non-augmented samples
            x = torch.from_numpy(self.normalizer(x.numpy()).astype(np.float32))
        return x


# ============================================================
# Audio cache: decode every chunk ONCE -> per-session float16 .npy (24 kHz, normalised)
# Same files as v3's build_audio_cache (sess_<i>.npy + meta.npz, same layout / values), but
# built with bounded memory: chunks are written straight into the .npy (memmap) instead of
# being collected and concatenated, and the number of workers is limited by the free RAM.
# ============================================================
_CACHE_DS = None          # dataset visible to fork()ed cache-build workers
_WORKER_OVERHEAD = 0.5e9  # bytes per worker besides the session audio (torch, buffers)


def _resampled_len(n: int, sr: int) -> int:
    """Length of torchaudio.functional.resample(x[n], sr, MODEL_SAMPLE_RATE) (same formula)."""
    if sr == MODEL_SAMPLE_RATE or n == 0:
        return n
    g = math.gcd(sr, MODEL_SAMPLE_RATE)
    return int(math.ceil((MODEL_SAMPLE_RATE // g) * n / (sr // g)))


def _cache_one_session(job):
    """Read one session file once (sequentially); every chunk is resampled and written into the
    session's .npy at its offset, so only the session audio + one chunk are in memory."""
    sess_idx, ex_ids, out_path = job
    torch.set_num_threads(1)
    ds = _CACHE_DS
    session = ds.sessions[sess_idx]
    sr = int(session.sampling_rate)
    if sr != ds.sample_rate:
        raise ValueError(f"cut {session.id} has sample rate {sr}; expected {ds.sample_rate}.")
    full = to_mono(session.load_audio(), ds.mono)
    spans = []
    for i in ex_ids:
        start, end = float(ds.ex_start[i]), float(ds.ex_end[i])
        a = max(0, int(round((start - float(session.start)) * sr)))
        b = a + int(round((end - start) * sr))
        spans.append((i, a, b, _resampled_len(len(full[a:b]), sr)))
    total = sum(n for *_, n in spans)
    tmp = out_path + ".tmp.npy"
    rows, off = [], 0
    if total == 0:
        np.save(tmp, np.zeros(0, np.float16))
    else:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total,))
        for i, a, b, n in spans:
            speech, vae, dur = prepare_speech(full[a:b], sr, ds.normalizer)
            if speech.numel() != n:
                raise RuntimeError(f"{session.id}: resampled length {speech.numel()} != expected {n}")
            out[off:off + n] = speech.numpy().astype(np.float16)
            rows.append((i, sess_idx, off, n, vae, dur))
            off += n
            del speech
        out.flush()
        del out
    del full
    os.replace(tmp, out_path)
    return rows


def _available_ram() -> float:
    """Bytes of RAM this process can still use: MemAvailable, capped by a container (cgroup) limit."""
    avail = float("inf")
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    for lim_f, use_f in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                          "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            lim = open(lim_f).read().strip()
            if lim != "max" and int(lim) < 1 << 60:
                avail = min(avail, int(lim) - int(open(use_f).read().strip()))
            break
        except (OSError, ValueError):
            continue
    return avail


def _auto_workers(ds, sess_ids: List[int], max_workers: int, ram_fraction: float) -> Tuple[int, float]:
    """Workers so that n x (largest session audio x 2 + overhead) fits in ram_fraction of free RAM.
    x 2: lhotse's decoded array (all channels, float32) + the mono copy / decoder buffers."""
    biggest = 0.0
    for s in sess_ids:
        c = ds.sessions[s]
        ch = int(getattr(c, "num_channels", 1) or 1)
        biggest = max(biggest, float(c.duration) * int(c.sampling_rate) * ch * 4)
    per_worker = 2 * biggest + _WORKER_OVERHEAD
    avail = _available_ram()
    if not math.isfinite(avail):
        return max_workers, per_worker
    return max(1, min(max_workers, int(ram_fraction * avail // per_worker))), per_worker


def build_audio_cache(ds, cache_dir, num_proc: int = 16, ram_fraction: float = 0.7) -> None:
    """Build (or reuse) the audio cache of ``ds`` in ``cache_dir``. meta.npz is written last,
    so an interrupted build is detected and redone; the key changes if the chunk list changes.
    The cache always holds CLEAN speech: RIR / noise are added on the fly in __getitem__.
    num_proc is an upper bound: fewer workers are used if the free RAM is too small."""
    assert getattr(ds, "augment", None) is None, \
        "build the audio cache before attaching the Augmentor (the cache must stay clean)"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key, accepted = ds.audio_cache_keys()
    meta_path = cache_dir / "meta.npz"
    if meta_path.exists():
        try:
            if str(np.load(meta_path)["key"]) in accepted:
                print(f"audio cache ok: {cache_dir}")
                return
        except Exception:
            pass
    by_sess: Dict[int, List[int]] = defaultdict(list)
    for i, sidx in enumerate(ds.ex_sess.tolist()):
        by_sess[sidx].append(i)
    jobs = [(sidx, ids, str(cache_dir / f"sess_{sidx}.npy")) for sidx, ids in sorted(by_sess.items())]
    total_h = float((ds.ex_end - ds.ex_start).sum()) / 3600
    print(f"building audio cache {cache_dir}: {len(ds)} chunks, {len(jobs)} sessions, "
          f"{total_h:.1f} h (~{total_h * 3600 * MODEL_SAMPLE_RATE * 2 / 1e9:.1f} GB on disk)")

    global _CACHE_DS
    _ = ds.sessions                         # load the manifests ONCE here; forked workers share them
    n_proc, per_worker = _auto_workers(ds, list(by_sess), num_proc, ram_fraction)
    print(f"  workers: {n_proc} (max {num_proc}; ~{per_worker / 1e9:.2f} GB each for the longest session, "
          f"free RAM {_available_ram() / 1e9:.1f} GB)")
    _CACHE_DS = ds
    meta = np.zeros((len(ds), 4), dtype=np.int64)               # sess, offset, n_samples, vae_len
    dur = np.zeros(len(ds), dtype=np.float64)
    # maxtasksperchild: recycle workers so freed-but-fragmented memory goes back to the OS
    with mp.get_context("fork").Pool(n_proc, maxtasksperchild=8) as pool:
        for k, rows in enumerate(pool.imap_unordered(_cache_one_session, jobs), 1):
            for i, sidx, off, n, vae, d in rows:
                meta[i] = (sidx, off, n, vae)
                dur[i] = d
            if k % 20 == 0 or k == len(jobs):
                print(f"  cache {cache_dir.name}: {k}/{len(jobs)} sessions "
                      f"(free RAM {_available_ram() / 1e9:.1f} GB)")
    _CACHE_DS = None
    np.savez(meta_path, meta=meta, dur=dur, key=key)
    print(f"audio cache written: {cache_dir}")


# ============================================================
# Data: chunks (mt-asr chunking) with audio + all-speaker activity
# ============================================================
INDEX_VERSION = 1
MAX_OPEN_MEMMAPS = 256      # per loader worker; bounded (an unbounded dict of ~400k memmaps
                            # exhausts vm.max_map_count and slows every worker down)


def _file_sig(path: str) -> list:
    st = os.stat(path)
    return [os.path.abspath(path), int(st.st_size), int(st.st_mtime)]


class AudioActivityDataset(torch.utils.data.Dataset):
    """Item: dict(speech (24 kHz), vae_tok_len, input_ids, acoustic_input_mask,
    activity (max_speakers, T_max), n_frames).

    The chunk list is a compact numpy index (no per-chunk Python objects):
      * built once with the mt-asr chunker (MT_AMI_Activity_Dataset) and saved to
        ``index_dir``; later launches reload it in seconds (key: manifest path / size / mtime
        + chunking parameters), instead of re-parsing every manifest and re-chunking;
      * forked loader workers share the arrays without copy-on-read memory growth;
      * lhotse sessions are loaded lazily, only when audio must be decoded (cache build,
        no-cache path, alignment check) - never in a cached training run.
    Speaker rows of every chunk are stored already ordered by onset.
    """

    def __init__(self, manifest_path, tokenizer, audio_root: Optional[str] = None,
                 sample_rate: int = 16000, fps: int = 100, max_chunk_duration: float = 30.0,
                 max_speakers: int = 4, min_chunk_seconds: float = 1.0, mono: str = "ch0",
                 index_dir: Optional[str] = None, chunking: str = "window",
                 chunk_shift: Optional[float] = None):
        if mono not in ("ch0", "mean"):
            raise ValueError(f"mono must be 'ch0' or 'mean', got {mono!r}")
        if chunking not in ("window", "pause"):
            raise ValueError(f"chunking must be 'window' or 'pause', got {chunking!r}")
        self.chunking = chunking
        # window mode: windows of max_chunk_duration seconds, one every chunk_shift seconds
        self.chunk_shift = float(chunk_shift if chunk_shift is not None else max_chunk_duration)
        if chunking == "window" and not 0 < self.chunk_shift <= max_chunk_duration:
            raise ValueError("chunk_shift must be in (0, max_chunk_duration]")
        self.manifest_paths = normalize_manifest_paths(manifest_path)
        self.audio_root = str(audio_root) if audio_root is not None else None
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.max_speakers = int(max_speakers)
        self.max_chunk_duration = float(max_chunk_duration)
        self.num_frames = int(round(max_chunk_duration * fps))
        self.mono = mono
        self._sessions = None
        params = dict(manifests=[_file_sig(p) for p in self.manifest_paths], audio_root=self.audio_root,
                      fps=self.fps, chunk=self.max_chunk_duration, max_speakers=self.max_speakers,
                      min_chunk=float(min_chunk_seconds), version=INDEX_VERSION, chunking=chunking,
                      shift=self.chunk_shift if chunking == "window" else None)
        key = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = Path(index_dir) / f"index_{key}.npz" if index_dir else None
        if path is not None and path.exists():
            self._load_index(path)
        else:
            self._build_index(float(min_chunk_seconds))
            if path is not None:
                self._save_index(path)
        # precache: tokenizer=None (the prompt is not part of the cache or the index key)
        self.prompt = DiarPrompt(tokenizer) if tokenizer is not None else None
        self.normalizer = _audio_normalizer()
        self._cache_dir: Optional[str] = None
        self._mm: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.augment: Optional["Augmentor"] = None      # training set only

    # ---------------- index ----------------
    _ARRAYS = ("ex_sess", "ex_start", "ex_end", "seg", "seg_ptr", "session_ids")

    def _load_sessions(self) -> list:
        sessions = []
        for p in self.manifest_paths:
            cuts = CutSet.from_file(p)
            if self.audio_root:
                cuts = cuts.with_recording_path_prefix(Path(self.audio_root))
            sessions.extend(cuts)
            print(f"loaded {len(cuts) if hasattr(cuts, '__len__') else '?'} cuts from {p}")
        return sessions

    def _pause_items(self, min_chunk_seconds: float):
        """mt-asr chunking: split at pauses > 2 s, long groups split at max_chunk_duration
        (turns crossing a boundary are dropped when the manifest has no word alignments)."""
        base = MT_AMI_Activity_Dataset(self.manifest_paths, audio_root=self.audio_root, fps=self.fps,
                                       chunk_seconds=self.max_chunk_duration,
                                       max_speakers=self.max_speakers)
        self._sessions = base.sessions
        ex = [e for e in base.examples if e.chunk.end - e.chunk.start >= min_chunk_seconds]
        stats = dict(base.stats)
        stats["dropped_short_chunks"] = len(base.examples) - len(ex)
        T, items = self.num_frames, []
        for e in ex:
            c = e.chunk
            pos = {spk: r for r, spk in enumerate(e.speakers)}
            rows: List[List[Tuple[int, int]]] = [[] for _ in e.speakers]
            for turn in c.turns:
                if turn.speaker not in pos:
                    continue
                a = max(0, int(round((turn.start - c.start) * self.fps)))
                b = min(T, int(round((turn.end - c.start) * self.fps)))
                if b > a:
                    rows[pos[turn.speaker]].append((a, b))
            items.append((c.session_index, c.start, c.end, c.id, rows))
        return items, stats

    def _window_items(self, min_chunk_seconds: float):
        """Fixed windows: max_chunk_duration long, one every chunk_shift seconds (e.g. 60 s / 30 s
        -> 50% overlap); the last window ends exactly at the session end, sessions shorter than a
        window give one window. Every turn is clipped to the window (no alignments needed, nothing
        dropped); silence stays in. Speakers ranked by speech inside the window, top max_speakers
        kept. Times are on the same timeline as the pause chunker (audio offset = t - cut.start)."""
        self._sessions = self._load_sessions()
        W, H, fps, T = self.max_chunk_duration, self.chunk_shift, self.fps, self.num_frames
        stats: Dict[str, int] = defaultdict(int)
        items = []
        for si, cut in enumerate(self._sessions):
            s0, dur = float(cut.start), float(cut.duration)
            sid = str(getattr(cut.recording, "id", cut.id))
            turns = [(float(sp.start), float(sp.start) + float(sp.duration), str(sp.speaker))
                     for sp in cut.supervisions if sp.speaker is not None]
            if dur <= W:
                offsets = [0.0]
            else:
                offsets = [k * H for k in range(int((dur - W) // H) + 1)]
                if offsets[-1] + W < dur - 1e-3:
                    offsets.append(dur - W)                      # flush with the session end
            for o in offsets:
                a, b = s0 + o, min(s0 + o + W, s0 + dur)
                stats["chunks"] += 1
                if b - a < min_chunk_seconds:
                    stats["dropped_short_chunks"] += 1
                    continue
                per_spk: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
                speech: Dict[str, float] = defaultdict(float)
                for ts, te, spk in turns:
                    cs, ce = max(ts, a), min(te, b)
                    if ce <= cs:
                        continue
                    fa = max(0, int(round((cs - a) * fps)))
                    fb = min(T, int(round((ce - a) * fps)))
                    if fb > fa:
                        per_spk[spk].append((fa, fb))
                        speech[spk] += ce - cs
                ranked = sorted(speech, key=lambda k: (-speech[k], k))
                kept = ranked[: self.max_speakers]
                stats["dropped_speakers_cap"] += len(ranked) - len(kept)
                stats[f"chunks_with_{len(kept)}_spk"] += 1
                items.append((si, a, b, f"{sid}_{round(a * 16000)}-{round(b * 16000)}",
                              [per_spk[k] for k in kept]))
        stats["sessions"] = len(self._sessions)
        return items, dict(stats)

    def _build_index(self, min_chunk_seconds: float) -> None:
        if self.chunking == "window":
            items, self.stats = self._window_items(min_chunk_seconds)
        else:
            items, self.stats = self._pause_items(min_chunk_seconds)
        self.stats["examples"] = len(items)
        self.stats["hours"] = round(sum(b - a for _, a, b, _, _ in items) / 3600, 2)

        seg: List[Tuple[int, int, int]] = []
        ptr = [0]
        for _, _, _, _, rows in items:
            # same order as _order_rows_by_onset: by first active frame, ties by row; silent rows last
            order = sorted((min(a for a, _ in r), r_i) for r_i, r in enumerate(rows) if r)
            for new_row, (_, r_i) in enumerate(order):
                seg.extend((new_row, a, b) for a, b in rows[r_i])
            ptr.append(len(seg))

        self.ex_sess = np.array([it[0] for it in items], dtype=np.int64)
        self.ex_start = np.array([it[1] for it in items], dtype=np.float64)
        self.ex_end = np.array([it[2] for it in items], dtype=np.float64)
        self.seg = np.asarray(seg, dtype=np.int32).reshape(-1, 3)
        self.seg_ptr = np.asarray(ptr, dtype=np.int64)
        self.session_ids = np.array([str(getattr(x.recording, "id", x.id)) for x in self._sessions])
        # audio-cache keys (same formulas as before -> existing pause-mode caches are reused)
        joined = "\n".join(it[3] for it in items)
        single_channel = all(int(getattr(x, "num_channels", 1) or 1) == 1 for x in self._sessions)
        legacy = hashlib.md5(joined.encode()).hexdigest()              # _faster.py (channel mean)
        self.cache_keys = {m: hashlib.md5((joined + f"|mono={m}").encode()).hexdigest()
                           for m in ("ch0", "mean")}
        self.legacy_keys = {"mean": legacy, "ch0": legacy if single_channel else ""}

    def _save_index(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        meta = json.dumps(dict(stats=self.stats, cache_keys=self.cache_keys, legacy_keys=self.legacy_keys))
        np.savez(tmp, meta=np.array(meta), **{k: getattr(self, k) for k in self._ARRAYS})
        os.replace(tmp, path)
        print(f"chunk index saved: {path}")

    def _load_index(self, path: Path) -> None:
        z = np.load(path)
        for k in self._ARRAYS:
            setattr(self, k, z[k])
        meta = json.loads(str(z["meta"]))
        self.stats, self.cache_keys, self.legacy_keys = meta["stats"], meta["cache_keys"], meta["legacy_keys"]
        print(f"chunk index loaded: {path} ({len(self.ex_sess)} chunks, {len(self.session_ids)} sessions)")

    @property
    def sessions(self):
        """lhotse cuts, loaded on first use only (same order as when the index was built)."""
        if self._sessions is None:
            sessions = self._load_sessions()
            if len(sessions) != len(self.session_ids):
                raise RuntimeError("manifests changed since the chunk index was built; delete the index")
            self._sessions = sessions
        return self._sessions

    def audio_cache_keys(self):
        """(key written with a new audio cache, keys accepted when reusing an existing one)."""
        key = self.cache_keys[self.mono]
        return key, {key, self.legacy_keys.get(self.mono, "")} - {""}

    def __len__(self) -> int:
        return len(self.ex_sess)

    def _activity(self, index: int) -> torch.Tensor:
        """(max_speakers, T_max) activity, rows ordered by onset."""
        a = torch.zeros(self.max_speakers, self.num_frames)
        for r, s, t in self.seg[self.seg_ptr[index]:self.seg_ptr[index + 1]].tolist():
            a[r, s:t] = 1.0
        return a

    # ---------------- audio cache ----------------
    def attach_cache(self, cache_dir) -> None:
        m = np.load(Path(cache_dir) / "meta.npz")
        assert m["meta"].shape[0] == len(self), "audio cache does not match the dataset"
        self._cache_dir, self._cmeta, self._cdur = str(cache_dir), m["meta"], m["dur"]
        self._mm = OrderedDict()

    def __getstate__(self):                      # never pickle open memmaps / lhotse sessions
        state = self.__dict__.copy()
        state["_mm"] = OrderedDict()
        state["_sessions"] = None
        return state

    def _cached_speech(self, index: int):
        s, off, n, vae = (int(v) for v in self._cmeta[index])
        arr = self._mm.get(s)
        if arr is None:                           # opened lazily inside each worker, LRU-bounded
            arr = np.load(f"{self._cache_dir}/sess_{s}.npy", mmap_mode="r")
            self._mm[s] = arr
            if len(self._mm) > MAX_OPEN_MEMMAPS:
                self._mm.popitem(last=False)
        else:
            self._mm.move_to_end(s)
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
        return to_mono(cut.load_audio(), self.mono)

    def __getitem__(self, index: int) -> Dict:
        if self._cache_dir is not None:
            speech, vae_tok_len, duration = self._cached_speech(index)
        else:                                     # slow path (no cache)
            audio = self._load_region(int(self.ex_sess[index]), float(self.ex_start[index]),
                                      float(self.ex_end[index]))
            speech, vae_tok_len, duration = prepare_speech(audio, self.sample_rate, self.normalizer)
        if self.augment is not None:
            # on the fly: a new RIR / noise / SNR draw on every access (the cache holds clean
            # speech); same length -> vae_tok_len / prompt unchanged
            speech = self.augment(speech)
        input_ids, acoustic = self.prompt(vae_tok_len, duration) if self.prompt else (None, None)
        n_frames = min(self.num_frames, max(1, math.ceil(duration * self.fps)))
        return {
            "speech": speech,
            "vae_tok_len": vae_tok_len,
            "input_ids": input_ids,
            "acoustic_input_mask": acoustic,
            "activity": self._activity(index),          # (S, T_max), rows ordered by onset
            "n_frames": n_frames,
        }


def dump_augmented(dataset: AudioActivityDataset, n: int, out_dir: str, seed: int = 0) -> None:
    """Write n training chunks (clean + augmented, 24 kHz) to listen for reverb / noise and
    to check there is no time shift against the labels."""
    if dataset.augment is None:
        return
    import soundfile as sf
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    aug, dataset.augment = dataset.augment, None
    try:
        for j, i in enumerate(rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)):
            clean = dataset[int(i)]["speech"]
            noisy = aug(clean)
            sf.write(str(out / f"train_{j}_clean.wav"), clean.numpy(), MODEL_SAMPLE_RATE)
            sf.write(str(out / f"train_{j}_aug.wav"), noisy.numpy(), MODEL_SAMPLE_RATE)
    finally:
        dataset.augment = aug
    print(f"augmentation examples written to {out}")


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
        i = int(i)
        s_idx = int(dataset.ex_sess[i])
        c_start, c_end = float(dataset.ex_start[i]), float(dataset.ex_end[i])
        sess_id = str(dataset.session_ids[s_idx])
        sess = dataset.sessions[s_idx]
        audio = dataset._load_region(s_idx, c_start, c_end)
        act = dataset._activity(i).numpy()                              # (S, T_max)
        T = min(act.shape[1], len(audio) // hop)
        frames = audio[: T * hop].reshape(T, hop)
        db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
        any_act = act[:, :T].max(axis=0) > 0.5
        a_db = float(db[any_act].mean()) if any_act.any() else float("nan")
        s_db = float(db[~any_act].mean()) if (~any_act).any() else float("nan")
        flag = "" if not (a_db <= s_db + 3.0) else "   <-- WARNING: possible misalignment"
        print(f"[align {j}] {sess_id} cut.start={float(sess.start):.2f} "
              f"cut.dur={float(sess.duration):.1f} "
              f"chunk=[{c_start:.2f},{c_end:.2f}] audio={len(audio) / dataset.sample_rate:.2f}s "
              f"act_frames={int(math.ceil((c_end - c_start) * dataset.fps))} "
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
            fig.suptitle(f"{sess_id} [{c_start:.2f}, {c_end:.2f}]")
            fig.tight_layout()
            fig.savefig(out / f"chunk_{j}.png", dpi=100)
            plt.close(fig)
        except Exception as err:  # pragma: no cover
            print(f"  (png not written: {err})")
    print(f"alignment check written to {out}")



# ============================================================
# Checks
# ============================================================
def check_cache(ds: AudioActivityDataset, name: str, n: int = 3, seed: int = 0) -> None:
    """Cached speech of n random chunks vs. decoding them again from the manifests (float16
    rounding only), plus length / token-count consistency."""
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(ds), size=min(n, len(ds)), replace=False).tolist():
        speech, vae, dur = ds._cached_speech(i)
        audio = ds._load_region(int(ds.ex_sess[i]), float(ds.ex_start[i]), float(ds.ex_end[i]))
        ref, ref_vae, ref_dur = prepare_speech(audio, ds.sample_rate, ds.normalizer)
        n_cmp = min(speech.numel(), ref.numel())
        err = float((speech[:n_cmp] - ref[:n_cmp]).abs().max()) if n_cmp else 0.0
        ok = speech.numel() == ref.numel() and vae == ref_vae and abs(dur - ref_dur) < 1e-6 and err < 1e-2
        print(f"  [{name} check] chunk {i}: {dur:.2f} s, {speech.numel()} samples, vae_tok_len {vae}, "
              f"max |cache - fresh| {err:.1e} -> {'OK' if ok else 'MISMATCH'}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # ---------------- config (keep IDENTICAL to vibevoice_diar_train_draft_full_v3.py) ----------------
    # optional: only used to verify the copied AudioNormalizer if this path exists (None = skip)
    VIBEVOICE_SRC = "/kaggle/input/datasets/ngcthun/vibevoce-asr-helper/VibeVoice-main"
    AUDIO_ROOT = None                  # prefix for recording paths in the manifests (None = as-is)
    OUT_ROOT = Path("/content/vvdiar_real")
    AUDIO_CACHE = str(OUT_ROOT / "audio_cache_win30_shift15")
    CACHE_WORKERS = 16                 # MAX processes building the cache (one session per process)
    RAM_FRACTION = 0.7                 # workers are reduced so they fit in this share of the free RAM
    INDEX_CACHE = str(OUT_ROOT / "index_cache")

    # Data
    SAMPLE_RATE = 16000
    CHUNKING = "window"
    MAX_CHUNK_DURATION = 30.0
    CHUNK_SHIFT = 15.0
    VAL_CHUNK_SHIFT = None             # None = CHUNK_SHIFT
    MIN_CHUNK_SECONDS = 1.0
    FPS = 100
    MAX_SPEAKERS = 8
    MONO = "ch0"

    # Augmentation manifests: only their header scans are cached here (augmentation itself is
    # applied on the fly during training, never cached)
    RIR_MANIFEST = None
    NOISE_MANIFEST = None
    P_RIR = 0.5
    P_NOISE = 0.5
    SNR_RANGE = (0.0, 20.0)
    MIN_AUG_SR = 16000

    SIM_VAL_MANIFESTS = None           # e.g. ["/data/sim/cutset_heldout.jsonl"]

    TRAIN_MANIFESTS = [
        'data/manifests/ami/ami-sdm_cutset_train.jsonl.gz',
        'data/manifests/notsofar1/notsofar1_sdm_train_set_240825.1_train_cutset.jsonl.gz',
        # 'data/manifests/notsofar1/notsofar1_sdm_train_set_240825.1_train_cutset.jsonl.gz',
        'data/manifests/aishell4/aishell4_cutset_train_L.jsonl.gz',
        'data/manifests/aishell4/aishell4_cutset_train_M.jsonl.gz',
        'data/manifests/aishell4/aishell4_cutset_train_S.jsonl.gz',
        'data/manifests/ali_meeting/alimeeting-sdm_cutset_train.jsonl.gz'
        # 'data/manifests/ami/ami-sdm_cutset_dev.jsonl',
        # 'data/manifests/notsofar1/notsofar1_sdm_dev_set_240825.1_dev1_cutset.jsonl',
    ]
    VAL_MANIFESTS = [
        # '/kaggle/input/datasets/ngcthun/mt-ami/data/manifests/ami/ami-sdm_cutset_test.jsonl',
        # '/kaggle/input/datasets/ngcthun/mt-notsofar/data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl',
        'data/manifests/ami/ami-sdm_cutset_dev.jsonl.gz',
        'data/manifests/notsofar1/notsofar1_sdm_dev_set_240825.1_dev1_cutset.jsonl.gz', 
        'data/manifests/aishell4/aishell4_cutset_test.jsonl.gz',
        'data/manifests/ali_meeting/alimeeting-sdm_cutset_eval.jsonl.gz'
    ]

    # ---------------- what to build ----------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "sim_val"],
                    choices=["train", "val", "sim_val"], help="sim_val only if SIM_VAL_MANIFESTS is set")
    ap.add_argument("--index_only", action="store_true", help="chunk indexes + stats, no audio cache")
    ap.add_argument("--check", action="store_true",
                    help="after building: compare a few cached chunks with fresh decoding, and write "
                         "the audio/label alignment check (wav + png) of the val set")
    args = ap.parse_args()

    if not args.index_only:
        check_normalizer_matches_vibevoice(VIBEVOICE_SRC)

    if RIR_MANIFEST or NOISE_MANIFEST:                 # header scans -> INDEX_CACHE/aug_*.json
        Augmentor(RIR_MANIFEST, NOISE_MANIFEST, p_rir=P_RIR, p_noise=P_NOISE, snr_range=SNR_RANGE,
                  min_sr=MIN_AUG_SR, normalizer=None, cache_dir=INDEX_CACHE)

    # same dataset arguments as DiarData in v3
    common = dict(tokenizer=None, audio_root=AUDIO_ROOT, sample_rate=SAMPLE_RATE, fps=FPS,
                  max_chunk_duration=MAX_CHUNK_DURATION, max_speakers=MAX_SPEAKERS,
                  min_chunk_seconds=MIN_CHUNK_SECONDS, mono=MONO, index_dir=INDEX_CACHE, chunking=CHUNKING)
    val_shift = CHUNK_SHIFT if VAL_CHUNK_SHIFT is None else VAL_CHUNK_SHIFT
    splits = {"train": (TRAIN_MANIFESTS, CHUNK_SHIFT), "val": (VAL_MANIFESTS, val_shift)}
    if SIM_VAL_MANIFESTS:
        splits["sim_val"] = (SIM_VAL_MANIFESTS, val_shift)
    elif "sim_val" in args.splits:
        print("SIM_VAL_MANIFESTS is None: sim_val skipped")

    t_all = time.time()
    for name in [s for s in args.splits if s in splits]:
        manifests, shift = splits[name]
        t0 = time.time()
        print(f"\n===== {name} =====")
        ds = AudioActivityDataset(manifests, chunk_shift=shift, **common)
        print(f"{name} stats:", dict(ds.stats))
        if args.index_only:
            continue
        d = Path(AUDIO_CACHE) / name
        build_audio_cache(ds, d, num_proc=CACHE_WORKERS, ram_fraction=RAM_FRACTION)
        ds.attach_cache(d)
        size = sum(f.stat().st_size for f in d.glob("sess_*.npy")) / 1e9
        print(f"{name}: {len(ds)} chunks cached in {d} ({size:.1f} GB, {time.time() - t0:.0f} s)")
        if args.check:
            check_cache(ds, name)
            if name == "val":
                check_alignment(ds, n=4, out_dir=str(OUT_ROOT / "align_check"))
    print(f"\ndone in {time.time() - t_all:.0f} s. Training (v3) with the same config reuses "
          f"{INDEX_CACHE}" + ("" if args.index_only else f" and {AUDIO_CACHE}"))
