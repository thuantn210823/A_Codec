"""VibeVoice-ASR activity-codec diarization: EEND-VC inference with ReDimNet2 embeddings
(pyannote / DiariZen pipeline, WITHOUT the pyannote library).

    local diarization -> speaker embeddings -> clustering

  1. local diarization: the trained VibeVoice model (as in vibevoice_diar_infer.py offline mode)
     on overlapping windows of SEG_DURATION s (its training length), one every SEG_STEP s
  2. speaker embeddings: ReDimNet2 (local clone of PalabraAI/redimnet2), one per (window, local
     speaker), computed on that speaker's samples only (overlapped speech left out when possible)
  3. clustering: pyannote's agglomerative clustering (centroid linkage, threshold, min cluster
     size; numpy/scipy port) + assignment of every (window, speaker) to its closest centroid,
     then pyannote's reconstruction (overlap-add over windows + per-frame speaker count)
Same pipeline as vibevoice_diar_infer_vc.py (pyannote community-1 version) except: ReDimNet2
instead of ResNet34, and AHC instead of VBx (VBx needs a PLDA trained for the embedding model;
none exists for ReDimNet2). Tune AHC_THRESHOLD with --sweep --ref_rttm on dev data.

Needs: torch, torchaudio, numpy, scipy (no pyannote).

Usage
    python vibevoice_diar_infer_vc_redimnet.py meeting.wav --out_dir out/
    python vibevoice_diar_infer_vc_redimnet.py /data/dev_wavs/ --ref_rttm /data/rttm/ --sweep   # tune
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
# Speaker embeddings: ReDimNet2 (PalabraAI/redimnet2; raw 16 kHz waveform in, embedding out)
# ============================================================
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


# ============================================================
# Clustering + reconstruction: numpy/scipy ports of pyannote.audio 4 (pipelines/clustering.py:
# BaseClustering + AgglomerativeClustering; pipelines/utils/diarization.py: speaker_count,
# to_diarization; core/inference.py: aggregate)
# ============================================================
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

    def __init__(self, engine: DiarEngine, embedding: ReDimNet2Embedding, seg_duration=60.0, seg_step=15.0,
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
    # ---------------- config (model: must match the trained model, as in v3) ----------------
    MODEL_PATH = "/home/voice/data/voice/voice-models/VibeVoice-ASR-7B"   # local VibeVoice-ASR-7B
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
    N_DOWN = 8

    # Model heads / LoRA (must match WEIGHTS)
    HEAD_HIDDEN = 0
    LORA = True
    LORA_R, LORA_ALPHA = 32, 64

    MONO = "ch0"

    # ReDimNet2 speaker embeddings (local clone of PalabraAI/redimnet2). REDIMNET_CKPT: a release .pt
    # (offline); if it does not exist, the release file for (MODEL, TRAIN_TYPE, DATASET) is downloaded
    # once into the torch hub cache. b6 / lm / vb2+vox2_v0: best far-field results in the README
    # (VOICES 2.55% EER); "vb2+vox2+cnc2_v0" (b3 / b6; used here) adds CN-Celeb: much better on
    # Chinese (CN-Celeb 3.59% vs 7.49%, e.g. AISHELL-4) for a small loss on English far-field.
    REDIMNET_DIR = "/mnt/d/Research_Projects/LastDiar/code/redimnet2"
    # a release .pt, or a folder of them (the "*-<REDIMNET_TRAIN_TYPE>.pt" file is used); None = download
    REDIMNET_CKPT = "/mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm"
    REDIMNET_MODEL, REDIMNET_TRAIN_TYPE, REDIMNET_DATASET = "b6", "lm", "vb2+vox2+cnc2_v0"   # only for download

    # 1. local diarization windows. SEG_DURATION = the model's training window (60 s; 30 s model ->
    # 30.0). pyannote / DiariZen slide by 10% of the window (SEG_STEP = 6 s here): every frame is
    # then seen by 10 windows, which costs 10 model passes per window length of audio. 15 s = 4 views
    # per frame (enough for a robust speaker count), 2.5x cheaper.
    SEG_DURATION = 60.0
    SEG_STEP = 15.0
    SEG_THRESHOLD = 0.5                # local speaker active if prob > SEG_THRESHOLD
    SEG_MEDIAN = 1                     # median filter on local activity in frames (1 = off; DiariZen: on)
    # 2. embeddings (pyannote embedding_exclude_overlap: solo speech only, if >= EMB_MIN_SEC of it)
    EXCLUDE_OVERLAP = True
    EMB_MIN_SEC = 0.5                  # shorter inputs are repeated up to this length
    # 3. clustering (pyannote AgglomerativeClustering, centroid linkage on unit vectors). The
    # threshold is a euclidean distance between unit vectors: d = sqrt(2 - 2 cos) (0.7045 <-> cos 0.75).
    # 0.7045 / 12 are pyannote 3.1's values, tuned for ITS embeddings: tune for ReDimNet2 with
    # --sweep --ref_rttm on dev data (lower = more speakers).
    AHC_THRESHOLD = 0.7045
    MIN_CLUSTER_SIZE = 12
    AHC_SWEEP = [0.5, 0.6, 0.7, 0.7045, 0.8, 0.9, 1.0, 1.1]
    CONSTRAINED_ASSIGNMENT = True      # 2 local speakers of one window never share a cluster
    # pyannote trains the clustering on (window, speaker) pairs with >= 20% of a 10 s window of solo
    # speech (= 2 s); kept in seconds for our longer windows
    TRAIN_MIN_CLEAN_SEC = 2.0
    MIN_DURATION_OFF = 0.0             # fill gaps shorter than this (s); pyannote default 0
    MIN_SPEAKERS = None                # None = 1 (pyannote default)
    MAX_NUM_SPEAKERS = None            # None = unbounded (pyannote default); --num_speakers overrides both

    # ---------------- inputs / outputs ----------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", help="audio file(s) and/or directories of audio "
                    f"({' '.join(AUDIO_EXTS)})")
    ap.add_argument("--out_dir", default="diar_out_vc_redimnet")
    ap.add_argument("--ref_rttm", default=None, help="RTTM file (all recordings) or directory of <name>.rttm: PIT DER")
    ap.add_argument("--num_speakers", type=int, default=None, help="known number of speakers (oracle count)")
    ap.add_argument("--recursive", action="store_true", help="also scan sub-directories")
    ap.add_argument("--skip_existing", action="store_true", help="skip files whose RTTM exists")
    ap.add_argument("--sweep", action="store_true",
                    help="also cluster with every AHC_SWEEP threshold (embeddings computed once) and report "
                         "the corpus DER of each (needs --ref_rttm); RTTMs use AHC_THRESHOLD")
    ap.add_argument("--save_npz", action="store_true",
                    help="also save local diarization, embeddings, clusters, count (<name>_vc.npz)")
    ap.add_argument("--quiet", action="store_true", help="no per-window progress")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = collect_audio(args.audio, args.recursive)
    if not files:
        sys.exit(f"no audio files ({' '.join(AUDIO_EXTS)}) in {args.audio}")
    engine = DiarEngine(MODEL_PATH, QWEN_TOKENIZER, WEIGHTS, CODEC_CKPT, n_q=N_Q,
                        codebook_size=CODEBOOK_SIZE, head_hidden=HEAD_HIDDEN, lora=LORA,
                        lora_r=LORA_R, lora_alpha=LORA_ALPHA,
                        codec_kwargs=dict(max_speakers=MAX_SPEAKERS, latent_dim=LATENT_DIM, n_down=N_DOWN),
                        vibevoice_src=VIBEVOICE_SRC, torch_dtype=TORCH_DTYPE, device=DEVICE)
    embedding = ReDimNet2Embedding(REDIMNET_DIR, REDIMNET_CKPT, REDIMNET_MODEL, REDIMNET_TRAIN_TYPE,
                                   REDIMNET_DATASET, DEVICE)
    vc = VCDiarizer(engine, embedding, seg_duration=SEG_DURATION, seg_step=SEG_STEP, seg_threshold=SEG_THRESHOLD,
                    seg_median=SEG_MEDIAN, exclude_overlap=EXCLUDE_OVERLAP, emb_min_sec=EMB_MIN_SEC,
                    train_min_clean_sec=TRAIN_MIN_CLEAN_SEC, ahc_threshold=AHC_THRESHOLD,
                    min_cluster_size=MIN_CLUSTER_SIZE, constrained=CONSTRAINED_ASSIGNMENT, verbose=not args.quiet)
    sweep = sorted(set(AHC_SWEEP) | {AHC_THRESHOLD}) if args.sweep else None
    if args.sweep and not args.ref_rttm:
        print("note: --sweep without --ref_rttm only reports the number of clusters per threshold")
    tot_sweep = {t: dict(ms=0.0, fa=0.0, cs=0.0, ref=0.0, n=0, spk=0) for t in (sweep or [])}

    names = [r.name for _, r in files]
    dup = sorted({u for u in names if names.count(u) > 1})
    if dup:
        print(f"warning: same file name in several folders {dup[:5]}: their RTTM uris clash in all.rttm")
    print(f"{len(files)} audio file(s) -> {out_dir}")
    tot = dict(ms=0.0, fa=0.0, cs=0.0, ref=0.0, n=0)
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
            res = vc(audio, num_speakers=args.num_speakers, min_speakers=MIN_SPEAKERS,
                     max_speakers=MAX_NUM_SPEAKERS, thresholds=sweep)
            probs, info = res[AHC_THRESHOLD] if sweep else res
            T = max(1, math.ceil(dur * FPS))
            # pyannote to_annotation: min_duration_on 0, min_duration_off 0 (its default)
            act, segs = postprocess(probs[:, :T], 0.5, 1, 0.0, MIN_DURATION_OFF, 0.0)
            el = time.time() - t0
            write_rttm(rttm_path, uri, segs)
            with open(dst / f"{uri}.json", "w") as f:
                json.dump({"uri": uri, "audio": str(path), "mode": "vc", "duration": round(dur, 2),
                           "info": info, "segments": segs}, f, indent=1)
            if args.save_npz and getattr(vc, "last", None) is not None:
                np.savez_compressed(dst / f"{uri}_vc.npz", segmentation=vc.last["segmentation"].astype(np.float16),
                                    embeddings=vc.last["embeddings"], count=vc.last["count"],
                                    hard_clusters=vc.last.get("hard_clusters", np.zeros(0)),
                                    seg_duration=SEG_DURATION, seg_step=SEG_STEP)
            print(f"{uri}: {dur:.1f} s, {act.shape[0]} speakers, {len(segs)} segments, {el:.1f} s "
                  f"({el / max(dur, 1e-6):.2f} x real time) -> {rttm_path}")
            print(f"  windows {info.get('windows', 0)} | local speakers {info.get('embeddings', 0)} "
                  f"(used to train the clustering: {info.get('train_embeddings', 0)}) | clusters "
                  f"{info.get('clusters', 0)} | active local speakers left unassigned "
                  f"{info.get('unassigned_active', 0)}")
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
            if sweep:
                line = []
                ref = None
                if args.ref_rttm:
                    rp = find_ref(Path(args.ref_rttm), rel, uri, len(files))
                    ref = read_rttm(rp, uri, T) if rp is not None else None
                for t in sweep:
                    a_t, _ = postprocess(res[t][0][:, :T], 0.5, 1, 0.0, MIN_DURATION_OFF, 0.0)
                    st = tot_sweep[t]
                    st["spk"] += a_t.shape[0]
                    if ref is not None:
                        m_t = pit_der(a_t, ref)
                        n_ref = max(float(ref.sum()), 1)
                        for k in ("ms", "fa", "cs"):
                            st[k] += m_t[k] * n_ref
                        st["ref"] += n_ref
                        st["n"] += 1
                        line.append(f"{t:g}: {a_t.shape[0]} spk {100 * m_t['der']:.1f}%")
                    else:
                        line.append(f"{t:g}: {a_t.shape[0]} spk")
                print("  sweep  " + " | ".join(line))
        except Exception as ex:                               # one bad file must not stop the run
            failed.append(str(path))
            print(f"  FAILED {path}: {type(ex).__name__}: {ex}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
    if sweep:
        print("AHC threshold sweep (corpus):")
        for t in sweep:
            st = tot_sweep[t]
            der = f"PIT DER {100 * (st['ms'] + st['fa'] + st['cs']) / st['ref']:.2f}% (CS {100 * st['cs'] / st['ref']:.2f})" \
                if st["n"] else "no reference"
            print(f"  threshold {t:<6g} (cos {1 - t * t / 2:+.3f}): {der} | speakers found {st['spk']}"
                  f"{'   <- AHC_THRESHOLD' if t == AHC_THRESHOLD else ''}")
    if failed:
        print(f"FAILED ({len(failed)}): " + ", ".join(failed))
    print(f"outputs in {out_dir}: <name>.rttm / <name>.json per file + all.rttm")
