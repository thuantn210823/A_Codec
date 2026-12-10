"""VibeVoice-ASR activity-codec diarization: inference (offline or streaming).

Self-contained (no lightning / lhotse). Loads the weights saved by
vibevoice_diar_train_draft_full_v3.py (``diar_trainable.pt`` or a Lightning ``.ckpt``).

Modes
  offline    the whole recording in one pass (trained on windows <= 60 s: longer audio still
             runs, but is outside the training distribution)
  streaming  Speaker-tracing buffer (STB, Xue et al. 2020, "Online end-to-end neural
             diarization with speaker-tracing buffer", arXiv:2006.02616). Every step sees
                 [ speaker-tracing buffer | chunk | right context ]
             and emits the chunk only. The buffer keeps earlier blocks with the outputs they
             received before. The model's rows are re-identified each step by matching
             (correlation + Hungarian) their outputs on the buffer to the stored ones, so the
             model does NOT have to keep arrival order on stitched input (unlike
             vibevoice_diar_infer.py, the Sortformer speaker-cache version). The right context
             is predicted and discarded (redone as part of the next chunk). Works on 0.4 s audio
             blocks (3 speech tokens), since our input is audio.

Usage
    python vibevoice_diar_infer_stb.py meeting.wav --mode streaming --out_dir out/
    python vibevoice_diar_infer_stb.py a.wav b.flac --mode offline --ref_rttm refs/   # + PIT DER
    python vibevoice_diar_infer_stb.py /data/wavs/ --mode streaming --out_dir out/ --ref_rttm /data/rttm/
        # every audio file in the directory -> out/<name>.rttm + out/all.rttm (+ corpus DER)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vector_quantize_pytorch import ResidualVQ

# Fixed by the training pipeline / pretrained tokenizers (not settings). Model paths, codec and
# streaming settings are pinned in the config block under ``if __name__ == "__main__"``.
SAMPLE_RATE = 16000               # processing rate (as in training); resampled to 24 kHz inside
FPS = 100                          # activity frames per second
MODEL_SAMPLE_RATE = 24000          # VibeVoice speech tokenizers
SPEECH_COMPRESS = 3200             # 24 kHz / 3200 = 7.5 speech tokens per second
BLOCK_SEC = 0.4                    # streaming unit: 3 speech tokens, 40 activity frames
BLOCK_SAMPLES = int(round(BLOCK_SEC * SAMPLE_RATE))
FRAMES_PER_BLOCK = int(round(BLOCK_SEC * FPS))
DIAR_SYSTEM_PROMPT = ("You are a helpful assistant that performs speaker diarization: "
                      "it converts audio input into the speech activity of every speaker.")


# ============================================================
# Activity codec (copied from v3)
# ============================================================
def _channels(n_down: int) -> List[int]:
    return [16 * 2 ** i for i in range(n_down - 1)] + [256]


class Encoder(nn.Module):
    def __init__(self, in_channels: int, n_down: int = 5):
        super().__init__()
        layers, c_in = [], in_channels
        for i, c_out in enumerate(_channels(n_down)):
            k, p = (5, 2) if i == 0 else (3, 1)
            layers += [nn.Conv1d(c_in, c_out, kernel_size=k, stride=2, padding=p), nn.SiLU()]
            c_in = c_out
        self.conv_block = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv_block(x)


class Decoder(nn.Module):
    def __init__(self, out_channels: int, n_down: int = 5):
        super().__init__()
        self.input_norm = nn.Sequential(nn.LayerNorm(256), nn.SiLU())
        outs = list(reversed(_channels(n_down)[:-1])) + [16]
        layers, c_in = [], 256
        for c_out in outs:
            layers += [nn.ConvTranspose1d(c_in, c_out, kernel_size=4, stride=2, padding=1), nn.SiLU()]
            c_in = c_out
        layers += [nn.Conv1d(16, 16, kernel_size=5, stride=1, padding=2), nn.SiLU(),
                   nn.Conv1d(16, out_channels, kernel_size=3, stride=1, padding=1)]
        self.deconv_block = nn.Sequential(*layers)

    def forward(self, z):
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
        self.quantizer = ResidualVQ(num_quantizers=n_q, dim=latent_dim, codebook_size=codebook_size,
                                    kmeans_init=True, kmeans_iters=100, dead_code_threshold_ratio=0.1,
                                    decay=0.99, quantize_dropout=True, quantize_dropout_cutoff_index=0)
        self.post_vq = nn.Conv1d(latent_dim, 256, kernel_size=1)
        self.decoder = Decoder(out_channels=max_speakers, n_down=n_down)

    @torch.no_grad()
    def decode(self, indices: torch.Tensor, T: Optional[int] = None) -> torch.Tensor:
        """Codes (B, L, n_q) -> activity probabilities (B, S, T)."""
        T = T if T is not None else indices.shape[1] * self.stride
        q = self.quantizer.get_output_from_indices(indices)
        return torch.sigmoid(self.decoder(self.post_vq(q.transpose(1, 2)))[..., :T])


def load_codec(ckpt_path: str, **codec_kwargs) -> ActivityRVQCodec:
    codec = ActivityRVQCodec(**codec_kwargs)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    codec_state = {k[len("codec."):]: v for k, v in state.items() if k.startswith("codec.")} or state
    codec.load_state_dict(codec_state)
    return codec.eval()


# ============================================================
# Prompt / audio (copied from v3)
# ============================================================
class DiarPrompt:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        conv = tokenizer.convert_tokens_to_ids
        self.speech_start_id = getattr(tokenizer, "speech_start_id", None) or conv("<|vision_start|>")
        self.speech_end_id = getattr(tokenizer, "speech_end_id", None) or conv("<|vision_end|>")
        self.speech_pad_id = getattr(tokenizer, "speech_pad_id", None) or conv("<|vision_pad|>")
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
        key = (int(vae_tok_len), f"{duration:.2f}")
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
    """16 kHz mono -> normalised 24 kHz float32, vae_tok_len, duration."""
    import torchaudio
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
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        return a
    return a[0] if mode == "ch0" else a.mean(0)


def _audio_normalizer():
    try:
        from vibevoice.processor.audio_utils import AudioNormalizer
        return AudioNormalizer()
    except Exception as err:  # pragma: no cover
        print(f"AudioNormalizer unavailable ({err}); audio is not normalised")
        return None


def load_audio(path: str, mono: str = "ch0") -> np.ndarray:
    """Any file -> mono float32 at 16 kHz (channel 0 by default, as in training)."""
    import soundfile as sf
    import torchaudio
    data, sr = sf.read(path, dtype="float32", always_2d=True)       # (N, C)
    audio = to_mono(data.T, mono)
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, SAMPLE_RATE).numpy()
    return audio.astype(np.float32)


# ============================================================
# Model (inference subset of v3's VibeVoiceDiarizer)
# ============================================================
class VibeVoiceDiarizer(nn.Module):
    def __init__(self, model_path: str, n_q: int, codebook_size: int, head_hidden: int = 0,
                 torch_dtype: torch.dtype = torch.bfloat16, device: str = "cuda:0",
                 attn_implementation: str = "sdpa"):
        super().__init__()
        from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
        self.n_q, self.codebook_size = n_q, codebook_size
        dev = torch.device(device)
        vv = VibeVoiceASRForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch_dtype, attn_implementation=attn_implementation,
            device_map={"": dev.index or 0} if dev.type == "cuda" else None)
        vv.lm_head = nn.Identity()
        for p in vv.parameters():
            p.requires_grad = False
        self.vv = vv.eval()
        H = vv.config.decoder_config.hidden_size
        self.act_emb = nn.ModuleList(nn.Embedding(codebook_size, H) for _ in range(n_q))

        def _head():
            if head_hidden <= 0:
                return nn.Linear(H, codebook_size)
            return nn.Sequential(nn.Linear(H, head_hidden), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(head_hidden, codebook_size))
        self.act_heads = nn.ModuleList(_head() for _ in range(n_q))
        self.act_emb.to(dev)
        self.act_heads.to(dev)

    def enable_lora(self, r: int, alpha: int):
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        self.vv.model.language_model = get_peft_model(self.vv.model.language_model, cfg)

    def merge_lora(self):
        self.vv.model.language_model = self.vv.model.language_model.merge_and_unload()

    @property
    def lm(self):
        return self.vv.model.language_model

    @property
    def device(self) -> torch.device:
        return self.act_emb[0].weight.device

    def _embed_codes(self, codes):
        return sum(self.act_emb[k](codes[..., k]) for k in range(self.n_q))

    def _heads(self, h):
        h = h.float()
        return torch.stack([head(h) for head in self.act_heads], dim=-2).float()

    def _prompt_embeds(self, input_ids, acoustic_mask, speech_tensors, speech_masks):
        embeds = self.vv.get_input_embeddings()(input_ids).clone()
        feats = self.vv.encode_speech(speech_tensors=speech_tensors, speech_masks=speech_masks)
        embeds[acoustic_mask] = feats.to(embeds.dtype)
        return embeds

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, acoustic_mask, speech_tensors, speech_masks,
                 n_steps: int) -> torch.Tensor:
        """Greedy decoding of exactly n_steps steps -> codes (B, n_steps, n_q)."""
        embeds = self._prompt_embeds(input_ids, acoustic_mask, speech_tensors, speech_masks)
        mask = attention_mask
        pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
        out = self.lm(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                      use_cache=True, return_dict=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        next_pos = pos[:, -1:] + 1
        B = embeds.shape[0]
        codes = torch.zeros((B, n_steps, self.n_q), dtype=torch.long, device=embeds.device)
        for t in range(n_steps):
            step = self._heads(h).argmax(-1)
            codes[:, t] = step
            if t == n_steps - 1:
                break
            e = self._embed_codes(step[:, None]).to(embeds.dtype)
            mask = torch.cat([mask, mask.new_ones(B, 1)], dim=1)
            out = self.lm(inputs_embeds=e, attention_mask=mask, position_ids=next_pos,
                          past_key_values=past, use_cache=True, return_dict=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
            next_pos = next_pos + 1
        return codes


def _strip(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    state = state.get("state_dict", state)
    return {(k[len("diar."):] if k.startswith("diar.") else k): v for k, v in state.items()}


class DiarEngine:
    """Loads model + codec once; ``run_window`` = one forward window (audio -> activity probs)."""

    def __init__(self, model_path: str, tokenizer_path: str, weights: str, codec_ckpt: str,
                 n_q: int, codebook_size: int, head_hidden: int, lora: bool, lora_r: int,
                 lora_alpha: int, codec_kwargs: Dict, vibevoice_src: Optional[str] = None,
                 torch_dtype: torch.dtype = torch.bfloat16, device: str = "cuda:0"):
        if vibevoice_src and vibevoice_src not in sys.path:
            sys.path.append(vibevoice_src)
        from vibevoice.modular.modular_vibevoice_text_tokenizer import VibeVoiceASRTextTokenizerFast
        tok_src = model_path if (Path(model_path) / "tokenizer_config.json").exists() else tokenizer_path
        self.prompt = DiarPrompt(VibeVoiceASRTextTokenizerFast.from_pretrained(tok_src))
        self.normalizer = _audio_normalizer()

        self.diar = VibeVoiceDiarizer(model_path, n_q=n_q, codebook_size=codebook_size,
                                      head_hidden=head_hidden, torch_dtype=torch_dtype, device=device)
        if lora:
            self.diar.enable_lora(r=lora_r, alpha=lora_alpha)
        state = _strip(torch.load(weights, map_location="cpu", weights_only=False))
        missing, unexpected = self.diar.load_state_dict(state, strict=False)
        bad = [k for k in missing if k.startswith("act_") or "lora_" in k]
        if bad or unexpected:      # settings above do not match the trained model
            raise RuntimeError(f"{weights} does not match N_Q / CODEBOOK_SIZE / HEAD_HIDDEN / LORA "
                               f"settings: missing {bad[:4]}, unexpected {unexpected[:4]}")
        if lora:
            self.diar.merge_lora()
        self.diar.eval()
        print(f"loaded {weights}: {sum(k.startswith('act_') for k in state)} act_* tensors, "
              f"{sum('lora_' in k for k in state)} lora tensors")

        self.codec = load_codec(codec_ckpt, n_q=n_q, codebook_size=codebook_size,
                                **codec_kwargs).to(self.diar.device)
        self.n_spk = self.codec.max_speakers

    @torch.no_grad()
    def run_window(self, audio: np.ndarray) -> np.ndarray:
        """Mono 16 kHz audio -> activity probabilities (S, T), T = ceil(duration * FPS)."""
        dev = self.diar.device
        speech, vae_len, duration = prepare_speech(audio, SAMPLE_RATE, self.normalizer)
        ids, acoustic = self.prompt(vae_len, duration)
        T = max(1, math.ceil(duration * FPS))
        L = math.ceil(T / self.codec.stride)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            codes = self.diar.generate(
                torch.tensor([ids], device=dev), torch.ones((1, len(ids)), dtype=torch.long, device=dev),
                torch.tensor([acoustic], dtype=torch.bool, device=dev), speech[None].to(dev),
                torch.ones((1, vae_len), dtype=torch.bool, device=dev), L)
        probs = self.codec.decode(codes, L * self.codec.stride)[0, :, :T]
        return probs.float().cpu().numpy()


# ============================================================
# Streaming with a speaker-tracing buffer (Xue et al. 2020, arXiv:2006.02616)
# ============================================================
SELECTIONS = ("weighted", "topk", "uniform", "fifo")
TALK_FRAMES = 10                   # 0.1 s: a row counts as speaking


def _blocks(sec: float, name: str) -> int:
    n = int(round(sec / BLOCK_SEC))
    if abs(n * BLOCK_SEC - sec) > 1e-6:
        print(f"[streaming] {name}={sec} s rounded to {n * BLOCK_SEC:.1f} s ({BLOCK_SEC} s blocks)")
    return n


class STBStreamingDiarizer:
    """Speaker-tracing buffer (STB) on 0.4 s audio blocks.

    Every step sees  [ buffer | chunk | right context ]  and emits the chunk only.
      1. The buffer holds earlier blocks (audio, in time order) with the outputs they got in the
         previous step, already in GLOBAL speaker order.
      2. Speaker permutation: the model's rows on the buffer region are matched to the stored
         outputs, phi = argmax_phi sum_t sum_g A_g(t) B_phi(g)(t). This is the paper's correlation
         of the flattened matrices (mean and variance do not depend on phi). Hungarian gives the
         exact maximum; 8! permutations would be too many.
         Rows with no evidence in the buffer (a speaker new in the chunk) go to unused global ids.
      3. The chunk output is permuted with phi and emitted; the right context is discarded.
      4. Buffer update: candidates are buffer + chunk blocks, with this pass's permuted outputs.
         If there are more than buffer_len, keep buffer_len blocks by `selection`:
           weighted  sample blocks with probability ~ delta (the paper's best)
           topk      the highest delta blocks (the paper's deterministic selection)
           uniform   uniform random sampling
           fifo      the latest blocks
         delta = mean over the block of (top-1 minus top-2 speaker probability), which is
         the paper's |p1 - p2| generalised to S speakers. It is high for one speaker alone,
         and low for silence or overlap.
         Extension (min_blocks_per_spk > 0; 0 = paper): before the selection, reserve each
         known speaker's best blocks (active, most solo first), so no speaker drops out of
         the buffer. A speaker
         that drops out cannot be matched when it returns.

    Unlike the Sortformer cache this does not rely on the model keeping arrival order on
    stitched input: rows may come out in any order, and the buffer re-identifies them."""

    def __init__(self, engine: DiarEngine, chunk_len=27.2, right_context=3.2, buffer_len=29.6,
                 max_context=60.0, selection="weighted", min_blocks_per_spk=2, seed=0, verbose=True):
        if selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}")
        self.e, self.S = engine, engine.n_spk
        self.chunk_b = _blocks(chunk_len, "chunk_len")
        self.rc_b = _blocks(right_context, "right_context")
        self.buf_b = _blocks(buffer_len, "buffer_len")
        if self.chunk_b < 1:
            raise ValueError("chunk_len must be >= one block (0.4 s)")
        total = (self.buf_b + self.chunk_b + self.rc_b) * BLOCK_SEC
        if total > max_context + 1e-6:
            raise ValueError(f"buffer+chunk+right_context = {total:.1f} s > max_context "
                             f"{max_context} s (the trained window length)")
        if self.S * min_blocks_per_spk > self.buf_b:
            raise ValueError(f"buffer_len={buffer_len} s cannot reserve {min_blocks_per_spk} blocks for "
                             f"{self.S} speakers: need >= {self.S * min_blocks_per_spk * BLOCK_SEC:.1f} s")
        self.selection, self.min_per_spk, self.seed = selection, min_blocks_per_spk, seed
        self.verbose = verbose
        print(f"[streaming/STB] buffer {self.buf_b * BLOCK_SEC:.1f} s ({selection}, reserve "
              f"{min_blocks_per_spk * BLOCK_SEC:.1f} s/spk) | chunk {self.chunk_b * BLOCK_SEC:.1f} s | "
              f"right ctx {self.rc_b * BLOCK_SEC:.1f} s | input <= {total:.1f} s | latency "
              f"{(self.chunk_b + self.rc_b) * BLOCK_SEC:.1f} s")
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.pos = 0                                       # start sample of the next chunk
        self.stb_idx = np.zeros(0, np.int64)               # block start samples, time order
        self.stb_p = np.zeros((0, self.S, FRAMES_PER_BLOCK), np.float32)   # outputs, global order
        self.seen = np.zeros(self.S, bool)                 # global ids already emitted
        self.rng = np.random.default_rng(self.seed)
        self.out: List[np.ndarray] = []
        self.n_steps = 0
        self._events: List[str] = []
        self._lost: List[int] = []
        self.diag = dict(steps_matched=0, steps_permuted=0, new_speakers=0, low_conf_matches=0,
                         no_evidence_matches=0, steps_spk_lost=0)

    # ---------------- public API ----------------
    def feed(self, audio: np.ndarray) -> np.ndarray:
        """Append 16 kHz mono samples; run every step whose chunk + right context is available."""
        self.buf = np.concatenate([self.buf, np.asarray(audio, np.float32)])
        need = (self.chunk_b + self.rc_b) * BLOCK_SAMPLES
        while self.pos + need <= len(self.buf):
            self._step()
        return self.probs()

    def flush(self) -> np.ndarray:
        """End of stream: process the rest (right context truncated)."""
        while self.pos < len(self.buf):
            self._step()
        return self.probs()

    def probs(self) -> np.ndarray:
        return np.concatenate(self.out, 1) if self.out else np.zeros((self.S, 0), np.float32)

    # ---------------- internals ----------------
    @staticmethod
    def _talks(p: np.ndarray) -> np.ndarray:
        """(S, T) -> rows with >= 0.1 s above 0.5 (ignores single-frame blips; a speaker who starts
        in the last 0.4 s of a chunk must already count, or it gets a second id next step)."""
        return (p > 0.5).sum(1) >= TALK_FRAMES

    def _step(self):
        B, Fb = BLOCK_SAMPLES, FRAMES_PER_BLOCK
        c0 = self.pos
        c1 = min(c0 + self.chunk_b * B, len(self.buf))
        r1 = min(c1 + self.rc_b * B, len(self.buf))
        nb = len(self.stb_idx)
        parts = [self.buf[s:s + B] for s in self.stb_idx] + [self.buf[c0:r1]]
        raw = self.e.run_window(np.concatenate(parts))                    # (S, T), model row order

        off = nb * Fb
        n_out = math.ceil((c1 - c0) * FPS / SAMPLE_RATE)
        perm = self._match(raw[:, :off], raw[:, off:off + n_out])           # global g <- row perm[g]
        glob = raw[perm]
        chunk_p = glob[:, off:off + n_out]
        if chunk_p.shape[1] < n_out:
            chunk_p = np.pad(chunk_p, ((0, 0), (0, n_out - chunk_p.shape[1])))
        self.out.append(chunk_p)
        self.seen |= self._talks(chunk_p)

        # buffer update: candidates = buffer + the chunk's full blocks, this pass's outputs
        n_chunk_b = (c1 - c0) // B
        n_cand = min(nb + n_chunk_b, glob.shape[1] // Fb)
        cand_p = glob[:, :n_cand * Fb].reshape(self.S, n_cand, Fb).transpose(1, 0, 2)
        cand_idx = np.concatenate([self.stb_idx, c0 + np.arange(n_chunk_b, dtype=np.int64) * B])[:n_cand]
        self.stb_idx, self.stb_p = self._select(cand_idx, np.ascontiguousarray(cand_p))
        sec = self._buffered()
        self._lost = [int(g) for g in np.flatnonzero(self.seen) if sec[g] == 0]
        self.diag["steps_spk_lost"] += bool(self._lost)
        self.pos = c1
        self.n_steps += 1
        if self.verbose:
            self._log(c0, c1)

    def _match(self, buf_new: np.ndarray, chunk_new: np.ndarray) -> np.ndarray:
        """Permutation of the model rows onto global ids (perm[g] = model row)."""
        from scipy.optimize import linear_sum_assignment
        S, d, ev = self.S, self.diag, []
        talks = self._talks(chunk_new)                                      # rows speaking in the chunk
        if len(self.stb_idx) == 0 or buf_new.shape[1] == 0:
            A = np.zeros((S, 0), np.float32)
        else:
            A = self.stb_p.transpose(1, 0, 2).reshape(S, -1)                # stored, global order
        M = A @ buf_new[:, :A.shape[1]].T if A.shape[1] else np.zeros((S, S))   # (G, R) correlation
        # tie-breaks for rows without buffer evidence: a speaking row -> an unused id; then identity
        score = M + 1e-3 * (~self.seen)[:, None] * talks[None, :] + 1e-6 * np.eye(S)
        g_idx, r_idx = linear_sum_assignment(-score)
        perm = np.empty(S, np.int64)
        perm[g_idx] = r_idx

        if A.shape[1]:
            d["steps_matched"] += 1
            d["steps_permuted"] += bool((perm != np.arange(S))[self.seen].any())
            nA = np.linalg.norm(A, axis=1)
            nB = np.linalg.norm(buf_new[:, :A.shape[1]], axis=1)
            for g in range(S):
                r = perm[g]
                if not talks[r]:
                    continue
                has_ev = (buf_new[r, :A.shape[1]] > 0.5).sum() >= TALK_FRAMES
                if not has_ev:
                    if self.seen[g]:                 # speaks now, absent from the buffer, but given an old id
                        d["no_evidence_matches"] += 1
                        ev.append(f"row{r}->spk{g}?")
                    continue
                cos = M[g, r] / max(nA[g] * nB[r], 1e-9)
                if cos < 0.5:
                    d["low_conf_matches"] += 1
                    ev.append(f"row{r}->spk{g}(cos {cos:.2f})")
                elif r != g:
                    ev.append(f"row{r}->spk{g}")
        new = [g for g in range(S) if talks[perm[g]] and not self.seen[g]]
        d["new_speakers"] += len(new)
        ev += [f"new spk{g}" for g in new]
        self._events = ev
        return perm

    def _select(self, idx: np.ndarray, p: np.ndarray):
        """Keep at most buf_b blocks (time order preserved)."""
        n = len(idx)
        if n <= self.buf_b:
            return idx, p
        srt = np.sort(p, axis=1)                                            # over speakers, per frame
        delta = (srt[:, -1] - srt[:, -2]).mean(-1)                          # (n,)  |p1 - p2| for S = 2
        keep = np.zeros(n, bool)
        if self.min_per_spk > 0:
            bp = p.mean(-1)
            for g in np.flatnonzero(self.seen):
                c = np.flatnonzero(bp[:, g] > 0.5)              # blocks where g is active,
                solo = bp[c, g] - np.delete(bp[c], g, axis=1).max(1)   # most solo first
                keep[c[np.argsort(-solo, kind="stable")[:self.min_per_spk]]] = True
        rest = self.buf_b - int(keep.sum())
        free = np.flatnonzero(~keep)
        if rest > 0:
            if self.selection == "fifo":
                pick = free[-rest:]
            elif self.selection == "uniform":
                pick = self.rng.choice(free, rest, replace=False)
            elif self.selection == "topk":
                pick = free[np.argsort(-delta[free], kind="stable")[:rest]]
            else:                                                           # weighted
                w = delta[free] + 1e-6
                pick = self.rng.choice(free, rest, replace=False, p=w / w.sum())
            keep[pick] = True
        return idx[keep], p[keep]

    # ---------------- diagnostics (do not change the output) ----------------
    def _buffered(self) -> np.ndarray:
        """Seconds of speech (blocks active, overlap included) per global speaker in the buffer."""
        if len(self.stb_p) == 0:
            return np.zeros(self.S)
        return (self.stb_p.mean(-1) > 0.5).sum(0) * BLOCK_SEC

    def report(self) -> Dict[str, float]:
        d = dict(self.diag)
        d["permuted_rate"] = d["steps_permuted"] / max(d["steps_matched"], 1)
        return d

    def _log(self, c0: int, c1: int):
        sec = self._buffered()
        per_spk = " ".join(f"{g}:{sec[g]:.1f}" for g in range(self.S) if sec[g] > 0)
        ev = self._events + [f"spk{g} not in buffer" for g in self._lost]
        print(f"[step {self.n_steps}] chunk {c0 / SAMPLE_RATE:7.1f}-{c1 / SAMPLE_RATE:7.1f} s | buffer "
              f"{len(self.stb_idx) * BLOCK_SEC:4.1f} s | buffered s/spk {per_spk or '-'} | "
              f"{' '.join(ev) if ev else 'identity'}")

# ============================================================
# Post-processing, RTTM, DER
# ============================================================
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


def pit_der(hyp: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Frame DER (no collar) after Hungarian speaker mapping (as vder_pit in training)."""
    from scipy.optimize import linear_sum_assignment
    S = max(hyp.shape[0], ref.shape[0], 1)
    T = ref.shape[1]
    h = np.zeros((S, T), bool)
    r = np.zeros((S, T), bool)
    h[:hyp.shape[0]] = hyp[:, :T]
    r[:ref.shape[0]] = ref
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
            "n_ref_spk": int(ref.any(1).sum()), "n_hyp_spk": int(hyp.any(1).sum())}


def best_shift(hyp: np.ndarray, ref: np.ndarray, max_shift: float = 1.0, step: float = 0.05):
    """Constant time offset check: PIT DER of hyp shifted by -max_shift..+max_shift seconds.
    Returns (best shift in s, DER at that shift); > 0 means the hypothesis is late."""
    T = ref.shape[1]
    best = (0.0, pit_der(hyp, ref)["der"])
    for k in range(-int(round(max_shift / step)), int(round(max_shift / step)) + 1):
        sh = int(round(k * step * FPS))
        if sh == 0:
            continue
        h = np.zeros_like(hyp)
        if sh > 0:                         # hypothesis late -> move it earlier
            h[:, :T - sh] = hyp[:, sh:T]
        else:
            h[:, -sh:] = hyp[:, :T + sh]
        der = pit_der(h, ref)["der"]
        if der < best[1]:
            best = (sh / FPS, der)
    return best


AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".sph")      # formats read by soundfile (libsndfile)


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


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    # ---------------- config (must match the trained model, as in vibevoice_diar_train_draft_full_v3.py) ----------------
    MODEL_PATH = "/home/voice/data/voice/voice-models/VibeVoice-ASR-7B"   # local VibeVoice-ASR-7B
    # tokenizer: taken from MODEL_PATH if it has tokenizer_config.json, else from QWEN_TOKENIZER
    QWEN_TOKENIZER = "/home/voice/data/voice/voice-models/Qwen/Qwen2.5-7B"
    VIBEVOICE_SRC = "/kaggle/input/datasets/ngcthun/vibevoce-asr-helper/VibeVoice-main"  # added to sys.path
    CODEC_CKPT = "/kaggle/input/datasets/ngcthun/a-codec-ckpt/ActivityCodecBal-epoch19-vder4.3460.ckpt"
    WEIGHTS = "/kaggle/working/vvdiar_full/stage3_ss/diar_trainable.pt"   # diar_trainable.pt or a .ckpt
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    TORCH_DTYPE = torch.bfloat16

    # Activity codec (must match CODEC_CKPT)
    MAX_SPEAKERS = 8
    LATENT_DIM = 64
    N_Q = 4
    CODEBOOK_SIZE = 1024
    N_DOWN = 8                         # stride 2**N_DOWN frames = 2.56 s

    # Model heads / LoRA (must match WEIGHTS)
    HEAD_HIDDEN = 0                    # 0 = linear heads; e.g. 1024 = per-codebook MLP
    LORA = True                        # False for stage-1 weights (no LoRA)
    LORA_R, LORA_ALPHA = 32, 64

    # Audio
    MONO = "ch0"                       # multi-channel -> "ch0" (first mic, as in training) or "mean"
    MAX_CONTEXT = 60.0                 # trained window length (s)

    # Streaming with a speaker-tracing buffer (seconds; rounded to 0.4 s blocks).
    # Same chunk / right context as the Sortformer version (Nemotron "very high latency"); the
    # buffer takes the rest of the 60 s trained window. For a 30 s model, e.g. 12.8 / 2.0 / 15.2.
    CHUNK_LEN = 27.2
    RIGHT_CONTEXT = 3.2                # predicted, then discarded (latency = CHUNK_LEN + RIGHT_CONTEXT)
    BUFFER_LEN = 29.6                  # BUFFER_LEN + CHUNK_LEN + RIGHT_CONTEXT <= MAX_CONTEXT
    SELECTION = "weighted"             # weighted (paper's best) | topk | uniform | fifo
    MIN_BLOCKS_PER_SPK = 2             # reserve each known speaker's 2 best blocks (0.8 s); 0 = paper
    SEED = 0                           # for weighted / uniform sampling (reproducible output)

    # Post-processing
    THRESHOLD = 0.5                    # speaker active if prob > THRESHOLD (= logits > 0 in validation)
    MEDIAN = 1                         # median filter width in frames (1 = off)
    MIN_DUR = 0.1                      # drop segments shorter than this (s)
    MIN_GAP = 0.1                      # fill gaps shorter than this (s)
    MIN_SPK_SPEECH = 0.5               # drop speakers with less total speech (s)

    # ---------------- inputs / outputs / mode ----------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", help="audio file(s) and/or directories of audio "
                    f"({' '.join(AUDIO_EXTS)})")
    ap.add_argument("--recursive", action="store_true", help="also scan sub-directories "
                    "(their structure is mirrored in out_dir)")
    ap.add_argument("--skip_existing", action="store_true", help="skip files whose RTTM exists "
                    "(resume an interrupted run)")
    ap.add_argument("--mode", choices=("offline", "streaming"), default="streaming")
    ap.add_argument("--out_dir", default="diar_out")
    ap.add_argument("--ref_rttm", default=None, help="RTTM file (all recordings) or directory of <name>.rttm: PIT DER")
    ap.add_argument("--save_probs", action="store_true", help="also save activity probabilities (.npy)")
    ap.add_argument("--quiet", action="store_true", help="no per-step streaming log")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = DiarEngine(MODEL_PATH, QWEN_TOKENIZER, WEIGHTS, CODEC_CKPT, n_q=N_Q,
                        codebook_size=CODEBOOK_SIZE, head_hidden=HEAD_HIDDEN, lora=LORA,
                        lora_r=LORA_R, lora_alpha=LORA_ALPHA,
                        codec_kwargs=dict(max_speakers=MAX_SPEAKERS, latent_dim=LATENT_DIM, n_down=N_DOWN),
                        vibevoice_src=VIBEVOICE_SRC, torch_dtype=TORCH_DTYPE, device=DEVICE)
    files = collect_audio(args.audio, args.recursive)
    if not files:
        sys.exit(f"no audio files ({' '.join(AUDIO_EXTS)}) in {args.audio}")
    names = [r.name for _, r in files]
    dup = sorted({u for u in names if names.count(u) > 1})
    if dup:
        print(f"warning: same file name in several folders {dup[:5]}: their RTTM uris clash in all.rttm")
    print(f"{len(files)} audio file(s) -> {out_dir}")
    tot = dict(ms=0.0, fa=0.0, cs=0.0, ref=0.0, n=0)       # corpus-level DER (reference-time weighted)
    failed: List[str] = []
    t_all = time.time()
    for i, (path, rel) in enumerate(files, 1):
        uri = rel.name
        dst = out_dir / rel.parent
        rttm_path = dst / f"{uri}.rttm"
        if args.skip_existing and rttm_path.exists():
            print(f"[{i}/{len(files)}] {uri}: RTTM exists, skipped")
            continue
        print(f"\n[{i}/{len(files)}] {path}")
        try:
            dst.mkdir(parents=True, exist_ok=True)
            audio = load_audio(str(path), MONO)
            dur = len(audio) / SAMPLE_RATE
            t0 = time.time()
            if args.mode == "offline":
                if dur > MAX_CONTEXT:
                    print(f"[offline] {uri}: {dur:.1f} s > {MAX_CONTEXT} s trained window "
                          "(runs, but outside the training distribution; consider --mode streaming)")
                probs = engine.run_window(audio)
            else:
                sd = STBStreamingDiarizer(engine, CHUNK_LEN, RIGHT_CONTEXT, BUFFER_LEN, MAX_CONTEXT,
                                          SELECTION, MIN_BLOCKS_PER_SPK, SEED, verbose=not args.quiet)
                sd.feed(audio)                     # a live source would call feed() per arriving piece
                probs = sd.flush()
                r = sd.report()
                print(f"[streaming/STB] rows re-ordered in {r['steps_permuted']}/{r['steps_matched']} steps "
                      f"({100 * r['permuted_rate']:.0f}%) | new speakers {r['new_speakers']} | "
                      f"low-confidence matches {r['low_conf_matches']} | speaking rows without buffer "
                      f"evidence given an old id {r['no_evidence_matches']} | steps with a speaker "
                      f"missing from the buffer {r['steps_spk_lost']}")
            T = max(1, math.ceil(dur * FPS))
            probs = probs[:, :T]
            act, segs = postprocess(probs, THRESHOLD, MEDIAN, MIN_DUR, MIN_GAP, MIN_SPK_SPEECH)
            el = time.time() - t0
            write_rttm(rttm_path, uri, segs)
            with open(dst / f"{uri}.json", "w") as f:
                json.dump({"uri": uri, "audio": str(path), "mode": args.mode, "duration": round(dur, 2),
                           "segments": segs}, f, indent=1)
            if args.save_probs:
                np.save(dst / f"{uri}_probs.npy", probs)
            print(f"{uri}: {dur:.1f} s, {act.shape[0]} speakers, {len(segs)} segments, "
                  f"{el:.1f} s ({el / max(dur, 1e-6):.2f} x real time) -> {rttm_path}")
            if len(files) == 1:
                for d in segs:
                    print(f"  {d['speaker']}  {d['start']:8.2f}  {d['end']:8.2f}")
            if args.ref_rttm:
                ref_path = find_ref(Path(args.ref_rttm), rel, uri, len(files))
                if ref_path is None:
                    print(f"  no reference RTTM for {uri}")
                else:
                    ref = read_rttm(ref_path, uri, T)
                    m = pit_der(act, ref)
                    n_ref = float(ref.sum())
                    for k in ("ms", "fa", "cs"):
                        tot[k] += m[k] * max(n_ref, 1)
                    tot["ref"] += max(n_ref, 1)
                    tot["n"] += 1
                    print(f"  PIT DER {100 * m['der']:.2f}% (MS {100 * m['ms']:.2f} FA {100 * m['fa']:.2f} "
                          f"CS {100 * m['cs']:.2f}) | speakers ref {m['n_ref_spk']} hyp {m['n_hyp_spk']}")
                    sh, der_sh = best_shift(act, ref)
                    print(f"  offset check: best constant shift {sh:+.2f} s (hyp {'late' if sh > 0 else 'early' if sh < 0 else 'aligned'})"
                          f" -> PIT DER {100 * der_sh:.2f}%")
        except Exception as ex:                               # one bad file must not stop the run
            failed.append(str(path))
            print(f"  FAILED {path}: {type(ex).__name__}: {ex}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # all recordings in one RTTM (for dscore / pyannote.metrics / md-eval), skipped ones included
    with open(out_dir / "all.rttm", "w") as f:
        for _, rel in files:
            p = out_dir / rel.parent / f"{rel.name}.rttm"
            if p.exists():
                f.write(p.read_text())
    print(f"\ndone: {len(files) - len(failed)}/{len(files)} files in {time.time() - t_all:.0f} s")
    if tot["n"]:
        print(f"corpus PIT DER over {tot['n']} files: {100 * (tot['ms'] + tot['fa'] + tot['cs']) / tot['ref']:.2f}% "
              f"(MS {100 * tot['ms'] / tot['ref']:.2f} FA {100 * tot['fa'] / tot['ref']:.2f} "
              f"CS {100 * tot['cs'] / tot['ref']:.2f}; per-file speaker mapping, no collar)")
    if failed:
        print(f"FAILED ({len(failed)}): " + ", ".join(failed))
    print(f"outputs in {out_dir}: <name>.rttm / <name>.json per file + all.rttm")
