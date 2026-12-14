# A_Codec

Neural audio codec and diarization training code for the LastDiar project,
built on PyTorch Lightning: SoundStream and EnCodec pipelines for waveform
codecs, a multi-speaker speech-activity codec (conv autoencoder + RVQ), and a
VibeVoice-ASR pipeline that emits activity-codec tokens.

## Layout

| Path | Description |
| --- | --- |
| `soundstream_train.py` | SoundStream encoder / RVQ / decoder plus waveform and STFT discriminators, trained with a GAN objective (manual optimization, 24 kHz). |
| `encodec_train.py` | EnCodec model and multi-scale STFT discriminator with a balancer, trained with the EnCodec loss (24 kHz, 1 s segments). |
| `encodec_train_noadv.py` | Same EnCodec model trained without adversarial losses (time L1 + multi-scale mel + commitment only). |
| `soundstream_train_encodecloss.py` | SoundStream model trained with the EnCodec objective (time L1 + mel, MS-STFT hinge, feature matching, balancer). |
| `A_codec_train.py` | Multi-speaker speech-activity codec (conv AE + RVQ) over `(max_speakers, T)` activity grids from AMI/NOTSOFAR Lhotse cuts or a turn-taking simulator. |
| `A_codec_train_balanced.py` | Same model plus difficulty-balanced training: frame-level DER by difficulty/speaker count, difficulty-weighted sampling, MixAugment, boundary-weighted/focal losses, curriculum stages. |
| `vibevoice_diar_train*.py` | VibeVoice-ASR speaker diarization emitting activity-codec tokens; `_full` variants use bf16 two-stage training (frozen backbone + heads, then LoRA), `_draft*` are notebook (`%%writefile`) snapshots. |
| `vibevoice_diar_infer*.py` | Inference for the trained diarizer: offline + streaming variants (Sortformer-style speaker cache/FIFO, and a speaker-tracing buffer / STB). `_vc` is the EEND-VC pipeline (windowed local diarization → pyannote community-1 embeddings → VBx clustering). |
| `vibevoice_diar_precache.py` | Data-only part of the `_full_v3` training: builds chunk indexes and audio caches (memory-friendly) without loading the model. |
| `diar_to_audacity.py` | Convert diarization RTTM/JSON hypotheses to Audacity label tracks, aligning speaker labels across hypotheses (recording + overlap matching). |
| `docs/SoundStream-main/` | Reference SoundStream implementation (architecture and original training loop). |
| `docs/encodec-main/` | Reference EnCodec implementation from Meta. |
| `docs/snac-main/` | Reference SNAC implementation. |
| `docs/Ultra-Sortformer-main/` | Reference Ultra-Sortformer (extends NVIDIA Sortformer to N speakers via SVD-orthogonal head growth + split-LR fine-tuning). |

## Requirements

```
torch
torchaudio
pytorch-lightning
vector-quantize-pytorch
numpy
lhotse
transformers
peft
tqdm
```

## Data

The waveform codec scripts (`soundstream_*`, `encodec_*`) expect LibriTTS
(`train-clean-100` for training, `dev-clean` for validation) and read audio
with `torchaudio`.

The speech-activity codecs (`A_codec_train*.py`) read real AMI / NOTSOFAR
Lhotse cut manifests (mt-asr chunking) and/or a turn-taking conversation
simulator that generates the `(max_speakers, T)` activity grids.

The VibeVoice diarization scripts (`vibevoice_diar_train*.py`) additionally
load the pretrained VibeVoice-ASR checkpoint and reuse the activity codec from
`A_codec_train_balanced.py`.

Two example Lhotse cut manifests are committed for reference: `cutset.jsonl`
(small simulated AMI set) and `aishell4_cutset_test.jsonl` (AISHELL-4 test
recordings).

Dataset paths are hard-coded for the Kaggle environment and should be
adjusted for local runs. Data and checkpoints are otherwise not included in
this repository.

## Usage

```bash
python soundstream_train.py
python encodec_train.py
python encodec_train_noadv.py
python soundstream_train_encodecloss.py
python A_codec_train.py
python A_codec_train_balanced.py
python vibevoice_diar_train.py
python vibevoice_diar_train_full.py
```

## Third-party code

The upstream reference implementations under `docs/` keep their original
licenses: EnCodec (MIT), SNAC (MIT), Ultra-Sortformer (Apache-2.0), and the
SoundStream implementation it was derived from. `docs/COLAB_CLI_GUIDE.md` is a
local guide, not upstream code.
