"""Speaker diarization with VibeVoice-ASR generating activity-codec tokens.

VibeVoice-ASR (speech tokenizers -> connectors -> Qwen2.5-7B) normally projects its
hidden states to text tokens. Here the text head is replaced by n_q activity heads:
at every autoregressive step the LLM hidden state is projected, by one MLP per
codebook (H -> HEAD_HIDDEN -> K+1), onto the RVQ codes of the frozen activity codec (A_codec_train_balanced.py).
Each head has codebook_size + 1 classes; the last class is EOS (end of activity).
Decoding the generated codes with the codec gives (max_speakers, T) speech activity.

Sequence:
    [system][user: <speech_start> <speech_pad>*N <speech_end> + instruction][<|im_start|>assistant\n] a_0 .. a_{L-1}
    targets:                                                          a_0   a_1 ..   EOS
    input embedding of step a_t = sum_k E_k[code_{t,k}]

FREEZE_BACKBONE=True: all VibeVoice weights frozen; act_emb + act_heads are trained
(gradients for act_emb flow back through the frozen 4-bit LLM). False: + LoRA.

Training: sessions are cut into chunks of <= MAX_CHUNK_DURATION (mt-asr chunking).
Inference (``VibeVoiceDiarizer.diarize``): audio of any length.
Audio is processed at 16 kHz and resampled to 24 kHz for the VibeVoice tokenizers.
"""
import math
import os
import sys
from functools import partial
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_info

# ---------------- paths (edit for Kaggle) ----------------
VIBEVOICE_ROOT = os.environ.get("VIBEVOICE_ROOT", "/kaggle/input/vibevoice/VibeVoice-main")
CODEC_SRC_DIR = os.environ.get("CODEC_SRC_DIR", str(Path(__file__).resolve().parent))
for _p in (VIBEVOICE_ROOT, CODEC_SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from A_codec_train_balanced import (  # noqa: E402
    MT_AMI_Activity_Dataset,
    ActivityRVQCodec,
    frame_der_stats,
    CustomProgressBar,
)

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

    @staticmethod
    def _ids(out) -> List[int]:
        return list(out["input_ids"]) if isinstance(out, dict) or hasattr(out, "keys") else list(out)

    def __call__(self, vae_tok_len: int, duration: float):
        suffix = (f"This is a {duration:.2f} seconds audio, please output the speech "
                  f"activity of every speaker.")
        user = self._sp_start + self._sp_pad * vae_tok_len + self._sp_end + "\n" + suffix
        user_tokens = self._ids(self.tok.apply_chat_template([{"role": "user", "content": user}],
                                                             tokenize=True))
        ids = self.system_tokens + user_tokens + self.assistant_tokens
        acoustic = [1 if t == self.speech_pad_id else 0 for t in ids]
        assert sum(acoustic) == vae_tok_len, "speech pad count mismatch"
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
                 max_speakers: int = 4, min_chunk_seconds: float = 1.0, num_workers: int = 2):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        common = dict(tokenizer=tokenizer, audio_root=audio_root, sample_rate=sample_rate, fps=fps,
                      max_chunk_duration=max_chunk_duration, max_speakers=max_speakers,
                      min_chunk_seconds=min_chunk_seconds)
        self.train_dataset = AudioActivityDataset(train_manifests, **common)
        print("train stats:", dict(self.train_dataset.stats))
        self.val_dataset = AudioActivityDataset(val_manifests, **common)
        print("val stats:", dict(self.val_dataset.stats))
        self.collate = partial(collate_diar, stride=stride, pad_id=self.train_dataset.prompt.eos_id)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train_dataset, batch_size=self.batch_size,
                                           shuffle=True, num_workers=self.num_workers,
                                           collate_fn=self.collate)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_dataset, batch_size=self.batch_size,
                                           shuffle=False, num_workers=self.num_workers,
                                           collate_fn=self.collate)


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


# ============================================================
# Model: VibeVoice-ASR backbone + activity embeddings / heads
# ============================================================
class VibeVoiceDiarizer(nn.Module):
    def __init__(self, model_path: str, n_q: int, codebook_size: int,
                 freeze_backbone: bool = True, load_in_4bit: bool = True,
                 speech_enc_fp32: bool = False, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, gradient_checkpointing: bool = True,
                 head_hidden: int = 1024, head_dropout: float = 0.0):
        super().__init__()
        from transformers import BitsAndBytesConfig
        from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration

        self.n_q = n_q
        self.codebook_size = codebook_size
        self.eos_class = codebook_size
        self.freeze_backbone = freeze_backbone
        self.speech_enc_fp32 = speech_enc_fp32

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        kwargs = dict(torch_dtype=torch.float16, attn_implementation="sdpa",
                      device_map={"": local_rank})
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_skip_modules=["acoustic_tokenizer", "semantic_tokenizer",
                                       "acoustic_connector", "semantic_connector", "lm_head"])
        vv = VibeVoiceASRForConditionalGeneration.from_pretrained(model_path, **kwargs)
        vv.lm_head = nn.Identity()                       # text head unused (~1 GB saved)
        for p in vv.parameters():
            p.requires_grad = False
        if speech_enc_fp32:
            for name in ("acoustic_tokenizer", "semantic_tokenizer",
                         "acoustic_connector", "semantic_connector"):
                getattr(vv.model, name).float()
            vv.config.torch_dtype = torch.float32        # encode_speech casts audio to this dtype

        if not freeze_backbone:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                  bias="none",
                                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                  "gate_proj", "up_proj", "down_proj"])
            vv.model.language_model = get_peft_model(vv.model.language_model, lora_cfg)
        if gradient_checkpointing:   # frozen or LoRA: backprop through the LLM either way
            vv.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.vv = vv

        H = vv.config.decoder_config.hidden_size
        emb_std = float(vv.get_input_embeddings().weight.float().std())
        self.act_emb = nn.ModuleList(nn.Embedding(codebook_size, H) for _ in range(n_q))
        for e in self.act_emb:
            nn.init.normal_(e.weight, std=emb_std / math.sqrt(n_q))   # sum over n_q ~ token scale
        # act_emb is always trained: its gradient flows back through the (frozen) LLM
        def _mlp():   # one MLP projection per codebook: H -> head_hidden -> K+1 (EOS = K)
            return nn.Sequential(nn.Linear(H, head_hidden), nn.GELU(), nn.Dropout(head_dropout),
                                 nn.Linear(head_hidden, codebook_size + 1))
        self.act_heads = nn.ModuleList(_mlp() for _ in range(n_q))
        self.act_emb.to(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        self.act_heads.to(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ---------------- pieces ----------------
    @property
    def lm(self):
        return self.vv.model.language_model

    def _embed_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, L, n_q) in [0, K) -> (B, L, H)."""
        return sum(self.act_emb[k](codes[..., k]) for k in range(self.n_q))

    def _heads(self, h: torch.Tensor) -> torch.Tensor:
        """h (..., H) -> logits (..., n_q, K+1) in fp32."""
        h = h.float()
        return torch.stack([head(h) for head in self.act_heads], dim=-2).float()

    def _prompt_embeds(self, input_ids, acoustic_mask, speech_tensors, speech_masks):
        embeds = self.vv.get_input_embeddings()(input_ids).clone()
        # frozen speech encoders: no graph; fp32 encoders must run outside fp16 autocast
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
        # grad enabled even with a frozen backbone, so act_emb is trained through the LLM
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
        """Mono audio of any length -> activity probabilities (max_speakers, T), T = ceil(dur*fps).

        Speech features stream in 60 s segments (encode_speech); the codec is fully
        convolutional. Practical limit: the LLM context (~10.6 tokens/s with 32k positions).
        """
        device = self.act_heads[0][0].weight.device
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
    SMOKE = True                       # quick Kaggle smoke test
    MODEL_PATH = "microsoft/VibeVoice-ASR"
    QWEN_TOKENIZER = "Qwen/Qwen2.5-7B"
    CODEC_CKPT = "/kaggle/working/checkpoint_balanced/last.ckpt"   # A_codec_train_balanced.py checkpoint
    AUDIO_ROOT = None                  # prefix for recording paths in the manifests (None = as-is)

    # Data
    SAMPLE_RATE = 16000                # processing rate; resampled to 24 kHz for the tokenizers
    MAX_CHUNK_DURATION = 30.0          # training chunk length (mt-asr chunking); inference is unlimited
    MIN_CHUNK_SECONDS = 1.0
    FPS = 100
    MAX_SPEAKERS = 4

    # Activity codec (must match CODEC_CKPT)
    LATENT_DIM = 64
    N_Q = 8
    CODEBOOK_SIZE = 1024
    N_DOWN = 5

    # Backbone
    FREEZE_BACKBONE = True             # True: backbone frozen, act_emb + heads trained (grads pass through the LLM)
    GRADIENT_CHECKPOINTING = True      # activation memory of the LLM backward
    LOAD_IN_4BIT = True                # 2x T4
    SPEECH_ENC_FP32 = False            # set True if the fp16 speech tokenizers give NaNs
    LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
    HEAD_HIDDEN = 1024                 # hidden size of each per-codebook MLP head
    HEAD_DROPOUT = 0.0

    # Optimisation
    BATCH_SIZE = 2
    ACCUM = 8
    LR_HEAD = 1e-3
    LR_LORA = 1e-4
    WARMUP_STEPS = 200
    MAX_EPOCHS = 3
    CB_WEIGHTS = None                  # e.g. [2, 1.5, 1, 1, 1, 1, 1, 1]; None = uniform
    VAL_GEN_BATCHES = 4                # validation batches decoded autoregressively (DER)
    EVAL_NQ = (2, 4)
    ALIGN_CHECK = 4                    # dump/inspect this many val chunks before training (0 = off)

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

    L.seed_everything(42, workers=True)

    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
    processor = VibeVoiceASRProcessor.from_pretrained(MODEL_PATH, language_model_pretrained_name=QWEN_TOKENIZER)

    codec = load_codec(CODEC_CKPT, max_speakers=MAX_SPEAKERS, latent_dim=LATENT_DIM,
                       n_q=N_Q, codebook_size=CODEBOOK_SIZE, n_down=N_DOWN)
    diar = VibeVoiceDiarizer(MODEL_PATH, n_q=N_Q, codebook_size=CODEBOOK_SIZE,
                             freeze_backbone=FREEZE_BACKBONE, load_in_4bit=LOAD_IN_4BIT,
                             speech_enc_fp32=SPEECH_ENC_FP32, lora_r=LORA_R,
                             lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                             gradient_checkpointing=GRADIENT_CHECKPOINTING,
                             head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT)
    model = VibeVoiceDiarTask(diar, codec, cb_weights=CB_WEIGHTS, lr_head=LR_HEAD, lr_lora=LR_LORA,
                              warmup_steps=WARMUP_STEPS, val_gen_batches=VAL_GEN_BATCHES,
                              eval_nq=EVAL_NQ)
    data = DiarData(processor.tokenizer, BATCH_SIZE, TRAIN_MANIFESTS, VAL_MANIFESTS,
                    stride=codec.stride, audio_root=AUDIO_ROOT, sample_rate=SAMPLE_RATE, fps=FPS,
                    max_chunk_duration=MAX_CHUNK_DURATION, max_speakers=MAX_SPEAKERS,
                    min_chunk_seconds=MIN_CHUNK_SECONDS)
    if ALIGN_CHECK and int(os.environ.get("LOCAL_RANK", 0)) == 0:
        check_alignment(data.val_dataset, n=ALIGN_CHECK)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train:,}")

    checkpoint_callback = ModelCheckpoint(dirpath='/kaggle/working/checkpoint_vvdiar',
                                          save_top_k=5, monitor='vder', mode='min', save_last=True,
                                          filename='VVDiar-{epoch}-{vder:.4f}')
    logger = TensorBoardLogger("/kaggle/working/log", name="VibeVoiceDiar", version='version_0')

    trainer = L.Trainer(accelerator="gpu",
                        callbacks=[checkpoint_callback, CustomProgressBar()],
                        enable_checkpointing=True,
                        max_epochs=1 if SMOKE else MAX_EPOCHS,
                        limit_train_batches=20 if SMOKE else 1.0,
                        limit_val_batches=4 if SMOKE else 1.0,
                        val_check_interval=1.0 if SMOKE else 0.25,
                        precision='16-mixed',
                        accumulate_grad_batches=1 if SMOKE else ACCUM,
                        gradient_clip_val=1.0,
                        logger=logger,
                        strategy='ddp_find_unused_parameters_true',
                        num_sanity_val_steps=0,
                        devices=[0, 1])
    trainer.fit(model, data)

    if trainer.is_global_zero:
        out_dir = Path('/kaggle/working/vvdiar_final')
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.trainable_state_dict(), out_dir / "diar_heads.pt")
        if not FREEZE_BACKBONE:
            model.diar.lm.save_pretrained(str(out_dir / "lora"))
        print(f"saved trainable weights to {out_dir}")
