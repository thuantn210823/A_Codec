# Google Colab CLI (`google-colab-cli`) Guide

A practical reference for installing, authenticating, syncing code, mounting Google Drive, and running GPU training jobs on Google Colab from WSL/Linux using `google-colab-cli`.

---

## 1. Overview & Prerequisites

- **Package:** `google-colab-cli` (v0.8.1+, requires **Python >= 3.12**)
- **CLI Binary:** `colab`
- **Recommended Auth on WSL:** Application Default Credentials (`--auth adc`) via `gcloud`
- **Environment Note:** If you have both a `uv` tool install (`~/.local/bin/colab`) and a Conda `(base)` install (`~/miniconda3/bin/colab`), whichever appears first on `PATH` is used. Both share `~/.config/python_keyring/keyringrc.cfg` and `~/.config/colab-cli/`.

---

## 2. Installation & WSL Setup

### Install via `uv` (Recommended)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install --python 3.12 --with keyrings.alt google-colab-cli
```

*(If you also use `colab` inside a Conda environment, install `keyrings.alt` there too: `pip install keyrings.alt`.)*

### Configure Keyring Persistence (WSL)

WSL does not run a desktop Secret Service daemon (`gnome-keyring-daemon`). Without a file-backed keyring, `colab` warns that it cannot save OAuth tokens and prompts you on every command.

Create `~/.config/python_keyring/keyringrc.cfg`:

```ini
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
```

```bash
mkdir -p ~/.config/python_keyring
cat <<'EOF' > ~/.config/python_keyring/keyringrc.cfg
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
EOF
```

### Optional: Auto-Open Auth URLs in Windows Browser

`xdg-open` fails in WSL when no Linux browser is installed. Create a lightweight wrapper so `colab` opens OAuth/Drive URLs directly in your default Windows browser:

```bash
cat <<'EOF' > ~/.local/bin/wsl-open
#!/usr/bin/env bash
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command "Start-Process '$1'"
EOF
chmod +x ~/.local/bin/wsl-open
echo 'export BROWSER="$HOME/.local/bin/wsl-open"' >> ~/.bashrc
source ~/.bashrc
```

---

## 3. Authentication

### Method A: `--auth adc` via `gcloud` (Recommended for WSL)

Avoids manual URL copy-paste truncation and PKCE `invalid_grant` errors:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

Then pass `--auth adc` to `colab` commands, or add an alias to `~/.bashrc`:

```bash
echo "alias colab='colab --auth adc'" >> ~/.bashrc
source ~/.bashrc
```

*(Examples below include `--auth adc` explicitly; omit it if you set the alias.)*

### Method B: Default `--auth oauth2`

If using the default OAuth2 flow without `--auth adc`:
- Open the **entire** printed URL (widen your terminal so the trailing `code_challenge` parameters are not cut off).
- Complete sign-in and paste the fresh authorization code immediately (codes are single-use and short-lived).
- Sign out anytime with `colab logout`.

---

## 4. Session Lifecycle

| Action | Command |
| :--- | :--- |
| **Create CPU session** | `colab --auth adc new` |
| **Create GPU session** | `colab --auth adc new --gpu T4` *(or `L4`, `G4`, `A100`, `H100`)* |
| **Create high-RAM session** | `colab --auth adc new --gpu A100 --high-mem` |
| **Create named session** | `colab --auth adc new --gpu L4 -s my-train` |
| **Create TPU session** | `colab --auth adc new --tpu V5E1` *(or `V6E1`)* |
| **List active sessions** | `colab --auth adc sessions` |
| **Check session status** | `colab --auth adc status -s <session_id>` |
| **Check compute unit balance & rate** | `colab --auth adc usage` |
| **Get browser URL for session** | `colab --auth adc url -s <session_id>` |
| **Restart kernel** | `colab --auth adc restart-kernel -s <session_id>` |
| **Stop one session** | `colab --auth adc stop -s <session_id>` |
| **Stop ALL sessions** | `colab --auth adc stop --all` |

> **Tip:** Always run `colab --auth adc stop -s <session_id>` when finished so you don't burn Compute Units on an idle VM.

---

## 5. SSH & Syncing Code

### First-Time SSH Key Setup

Generate an SSH key if you don't already have `~/.ssh/id_ed25519`:

```bash
ssh-keygen -t ed25519
# Press Enter 3 times (default path, empty passphrase, confirm)
```

### Connect via SSH

```bash
# Interactive shell in /content
colab --auth adc ssh -s <session_id>

# Force-kill stale sshd connections first (fixes HTTP 429 on reconnect)
colab --auth adc ssh -s <session_id> --force

# Run a single remote command without opening an interactive shell
colab --auth adc ssh -s <session_id> -- nvidia-smi
```

### Single-File Transfer & File Management

```bash
# Upload local file to /content/<remote>
colab --auth adc upload -s <session_id> train.py content/train.py

# Download remote file to local path
colab --auth adc download -s <session_id> content/output.log ./output.log

# List or remove files on the VM
colab --auth adc ls -s <session_id> content
colab --auth adc rm -s <session_id> content/old_file.py
```

### Whole-Folder Sync with `rsync` (Recommended)

One-liner from your local project directory:

```bash
rsync -avz --exclude='.git' \
  -e "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ProxyCommand='colab --auth adc ssh -s <session_id> --proxy-mode'" \
  ./ root@colab:/content/code/
```

#### Shortcut via `~/.ssh/config`

Add a host block to `~/.ssh/config` (update `-s <session_id>` when you spin up a new runtime):

```sshconfig
Host colab
  User root
  IdentityFile ~/.ssh/id_ed25519
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  ProxyCommand colab --auth adc ssh -s <session_id> --proxy-mode
```

With that configured, `rsync`, `scp`, `ssh`, and **VS Code Remote-SSH** all work directly:

```bash
# Push code
rsync -avz --exclude='.git' ./ colab:/content/code/

# Pull checkpoints/results back
rsync -avz colab:/content/code/checkpoints/ ./checkpoints/

# Open shell
ssh colab
```

---

## 6. Running Jobs & Mounting Google Drive

### Execute Code & Install Packages

```bash
# Run inline Python
echo "import torch; print(torch.cuda.get_device_name(0))" | colab --auth adc exec -s <session_id>

# Run a local script on a fresh VM, then auto-stop the VM when done
colab --auth adc run my_script.py

# Install packages on the active VM (uses uv if available, falls back to pip)
colab --auth adc install -s <session_id> torchmetrics soundfile
colab --auth adc install -s <session_id> -r requirements.txt

# Interactive Python REPL attached to the VM kernel
colab --auth adc repl -s <session_id>
```

### Mount Google Drive

```bash
colab --auth adc drivemount -s <session_id>
```

- Mounts at `/content/drive` by default (your files are under `/content/drive/MyDrive`).
- **Important:** Open the **full** printed URL in your browser, check **all** Drive permission boxes, and click **Continue/Allow** *before* pressing `Enter` in the terminal. Pressing `Enter` early causes `ValueError: mount failed`.
- Google requires this one-time Drive authorization per new VM (`authorize-for-drive-credentials-ephem`).
- **For 100% unattended runs across VMs:** use `rclone` (upload `~/.config/rclone/rclone.conf` to the VM) or a Google Cloud Storage bucket (`gcloud storage` / `gsutil`).

### Long Training Best Practices

1. **Use `tmux` inside `colab ssh`** so a dropped WSL/SSH connection doesn't kill your training process:
   ```bash
   tmux new -s train
   python3 /content/code/train.py
   # Detach: Ctrl+b, then d | Reattach: tmux attach -t train
   ```
2. **Persist outputs:** `/content` is wiped when a VM stops. Save checkpoints to `/content/drive/MyDrive/...` or sync them back with `rsync`.

---

## 7. GPU & Session Lifetime Reference

### Session Wall-Clock Limits

| Tier | Max Session Lifetime | Idle Timeout | Background Execution |
| :--- | :--- | :--- | :--- |
| **Free** | ~12 hours | ~90 minutes | No |
| **Colab Pro** | ~24 hours (dynamic) | Extended | Limited |
| **Colab Pro+** | ~24 hours | Extended | Yes (while CUs > 0) |

### GPU Comparison (`colab new --gpu <TYPE>`)

| GPU | Hardware / Arch | VRAM | Mem Bandwidth | Key Precisions | Approx. Burn Rate* | ~Hours / 100 CUs ($10) | `--high-mem` | Typical Tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T4** | Tesla T4 (Turing) | 15–16 GB GDDR6 | ~320 GB/s | FP32, FP16 *(no BF16)* | ~1.6–2.0 CU/hr | ~50–62 hrs | Supported | Free, Pro, Pro+ |
| **L4** | NVIDIA L4 (Ada) | 24 GB (22.5 usable) | ~300 GB/s | BF16, FP16, FP8 | ~3.0–4.8 CU/hr | ~20–33 hrs | Ignored (fixed) | Pro, Pro+ |
| **G4** | RTX PRO 6000 (Blackwell) | **96 GB GDDR7** | ~1.6–1.8 TB/s | BF16, FP16, FP8, FP4 | ~6.4–6.7 CU/hr | ~15 hrs | Fixed | Pro / Pro+ (limited) |
| **A100** | A100 (Ampere) | 40 GB HBM2e *(80 GB rare)* | ~1.55–2.0 TB/s | BF16, TF32, FP16 | ~10.6–15.0 CU/hr | ~6.5–9.5 hrs | Supported | Pro, Pro+ |
| **H100** | H100 (Hopper) | 80 GB HBM3 | ~3.35 TB/s | BF16, FP8, TF32 | ~18.0+ CU/hr | ~5–5.5 hrs | Fixed | Pro+ (limited) |

*\*Compute Unit (CU) rates vary dynamically by region/demand. Check your live rate with `colab --auth adc usage`.*

### Which GPU Should You Pick?

- **`T4`:** Quick debugging, data prep, sanity checks. Avoid for BF16 or FlashAttention-2 workloads.
- **`L4`:** Best budget training workhorse (native BF16, FlashAttention-2, ~22.5 GB VRAM).
- **`G4` (RTX PRO 6000 Blackwell):** Best VRAM-per-CU value (**96 GB** at ~6.4–6.7 CU/hr — over 2× A100 VRAM at ~half the CU cost). Ideal for long audio/LLM sequences; requires recent PyTorch/CUDA wheels (`cu128+`) for custom kernels.
- **`A100`:** Mature compatibility and high HBM2e bandwidth when `G4` isn't available or a custom kernel lacks Blackwell support.
- **`H100`:** Maximum speed (FP8, FlashAttention-3, 3.35 TB/s) for final full-scale runs after your pipeline is already tuned.

---

## 8. Troubleshooting

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `Could not save the OAuth token to the OS keyring` | No Secret Service daemon in WSL | Install `keyrings.alt` and set `default-keyring=keyrings.alt.file.PlaintextKeyring` in `~/.config/python_keyring/keyringrc.cfg`. |
| `InvalidGrantError: (invalid_grant) Bad Request` | Truncated OAuth URL, expired/reused code, or clock skew | Use `--auth adc` via `gcloud`, or copy the full non-wrapped URL and paste the fresh code promptly. |
| `Multiple active sessions found. Specify one with -s` | 2+ runtimes are running | Run `colab --auth adc sessions`, then pass `-s <id>` (or `stop` unused sessions). |
| `drivemount` throws `ValueError: mount failed` | Pressed `Enter` before finishing browser consent, or unchecked Drive permissions | Re-run `colab --auth adc drivemount -s <id>`, approve **all** checkboxes in browser first, then press `Enter`. |
| `xdg-open: no method available` | No Linux browser in WSL | Copy-paste the URL manually, or set up `wsl-open` + `BROWSER` in `~/.bashrc`. |
| SSH fails with HTTP 429 on reconnect | Stale `sshd` process from a dropped connection | Run `colab --auth adc ssh -s <id> --force`. |
