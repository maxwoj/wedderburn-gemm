# Running `wedderburn-gemm` CUDA on Cloud NVIDIA GPUs with Your Google Account

> **Goal:** Compile and benchmark `wedderburn-gemm`'s Phase 5B portable CUDA / WMMA Tensor Core backend (`make test-cuda`, `tests/test_cuda_parity.cu`) on real NVIDIA GPUs (`T4 sm_75`, `L4 sm_89`, `A100 sm_80`, `H100 sm_90`) using only your existing **Google Account** — zero local NVIDIA hardware required.

---

## Which Option Should You Pick?

| Option | Cost | Setup Time | Available GPUs | Best For |
| :--- | :--- | :---: | :--- | :--- |
| **Option A: Google Colab** | **Free** (`T4`) / ~\$10/mo (`L4`, `A100`) | **2 min** | `T4` (`sm_75`), `L4` (`sm_89`), `A100` (`sm_80`) | Fast `nvcc` verification & cuBLAS benchmark right now |
| **Option B: Google Cloud (GCP) VM** | **\$300 free credit** (new accounts) or **~\$0.22/hr** Spot `L4` | **10 min** | `L4` (`sm_89`), `A100` (`sm_80`), `H100` (`sm_90`) | Full SSH terminal, `CirnoMars` multi-hour CUDA training, persistent disks |

---

## Option A — Google Colab (Fastest: 2 Minutes, Zero Billing Setup)

### Step 1: Open Colab & Attach an NVIDIA GPU
1. Go to [https://colab.research.google.com](https://colab.research.google.com) and sign in with your Google Account.
2. Click **New Notebook**.
3. In the top menu: **Runtime → Change runtime type → Hardware accelerator → T4 GPU** (free tier) or **L4 GPU / A100 GPU** (Colab Pro / Pay-As-You-Go) → **Save**.

### Step 2: Check GPU & `nvcc` in Cell 1
Run this cell:
```bash
!nvidia-smi
!nvcc --version
```
You should see e.g. `Tesla T4` (`sm_75`) or `NVIDIA L4` (`sm_89`) and CUDA `12.x`.

### Step 3: Get `wedderburn-gemm` onto the Colab Machine (Private Repo Safe!)
Because `wedderburn-gemm` is a **private repository**, choose **one** of these two safe methods (never paste your GitHub password into a notebook!):

- **Method 1 (Simplest — Zip Upload from your Mac, no GitHub token needed):**
  On your Mac terminal:
  ```bash
  cd ~/Projects/CirnoBrain/wedderburn-gemm
  git archive -o /tmp/wedderburn-gemm.zip HEAD
  ```
  In Colab, open the **Files** sidebar (folder icon on the left), upload `/tmp/wedderburn-gemm.zip`, then run in Cell 2:
  ```bash
  !mkdir -p wedderburn-gemm && unzip -q /content/wedderburn-gemm.zip -d wedderburn-gemm
  ```
- **Method 2 (GitHub Fine-Grained Read-Only Token via Colab Secrets):**
  In Colab's left sidebar, click the **key icon (Secrets)** → add `GH_PAT` (a GitHub fine-grained PAT scoped read-only to `wedderburn-gemm`), then run:
  ```python
  from google.colab import userdata
  token = userdata.get('GH_PAT')
  !git clone https://{token}@github.com/maxwoj/wedderburn-gemm.git
  ```

### Step 4: Compile & Run Phase 5B CUDA Verification + cuBLAS Benchmark (Cell 3)
```bash
%cd /content/wedderburn-gemm
!mkdir -p build
!g++ -std=c++20 -O3 -o build/wb_compile src/wb_compile.cpp
!./build/wb_compile build/gen_cuda --all --with-radical --cuda
!nvcc -O3 -std=c++20 -arch=native tests/test_cuda_parity.cu -lcublas -o build/test_cuda_parity
!./build/test_cuda_parity
```
*(If `nvcc` complains about `-arch=native` on an older CUDA 11.x image, replace `-arch=native` with `-arch=sm_75` for T4, `-arch=sm_89` for L4, `-arch=sm_80` for A100, or `-arch=sm_90` for H100.)*

### Step 5: Disconnect When Done
Menu **Runtime → Disconnect and delete runtime** so you don't burn compute units!

---

## Option B — Google Cloud Platform (GCP) Compute Engine (Full SSH + `L4` / `A100` / `H100`)

Best when you want a real Linux SSH terminal, `make test-cuda`, or multi-hour `CirnoMars` CUDA training.

### Step 1: Activate GCP & Set a Hard Billing Alert (Do This First!)
1. Go to [https://console.cloud.google.com](https://console.cloud.google.com) and sign in with your Google Account.
   - First-time GCP users receive **\$300 in free trial credits** (valid 90 days) — note that free trial accounts require upgrading to a paid billing account (still spending free credits first) to unlock GPU quota.
2. Create a project (e.g., `cirno-cuda-lab`).
3. **Safety Guardrail:** Go to **Billing → Budgets & alerts → Create Budget** and set a small alert (e.g., `\$20/month` with alerts at `50%`, `90%`, `100%`).
4. Request GPU quota if needed: **IAM & Admin → Quotas & System Limits** → filter `NVIDIA_L4_GPUS` (usually 1 GPU in `us-central1` or `europe-west4` approves in minutes; for Spot VMs filter `PREEMPTIBLE_NVIDIA_L4_GPUS`).

### Step 2: Install `gcloud` on Your Mac (or Use Browser Cloud Shell)
- **Zero-install option:** Click the **`>_` Activate Cloud Shell** button at the top right of the GCP Console — `gcloud` is already installed and authenticated!
- **Or on your Mac:** `brew install --cask google-cloud-sdk && gcloud init`

### Step 3: Launch a Cheap Spot NVIDIA L4 VM (`sm_89`, 24 GB VRAM, ~\$0.22/hr)
Uses Google's official **Deep Learning VM** image (CUDA drivers, `nvcc`, `cuBLAS`, `g++` pre-installed!).

```bash
export PROJECT_ID="cirno-cuda-lab"
export ZONE="europe-west4-a"     # or us-central1-a (pick a zone with L4 availability)
export VM_NAME="wb-cuda-l4"

gcloud config set project "$PROJECT_ID"

gcloud compute instances create "$VM_NAME" \
  --zone="$ZONE" \
  --machine-type=g2-standard-4 \
  --accelerator=type=nvidia-l4,count=1 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-family=common-cu124-ubuntu-2204 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=60GB \
  --metadata="install-nvidia-driver=True"
```
*(Remove `--provisioning-model=SPOT --instance-termination-action=STOP` if you want an on-demand VM that won't be preempted, ~\$0.70/hr. First boot takes ~2–3 minutes while the NVIDIA driver initializes.)*

### Step 4: Copy Repo Over SSH & Run `make test-cuda`
From your Mac (or Cloud Shell):
```bash
# Archive & copy wedderburn-gemm cleanly via gcloud scp (no GitHub credentials stored on VM!)
cd ~/Projects/CirnoBrain/wedderburn-gemm
git archive -o /tmp/wedderburn-gemm.zip HEAD
gcloud compute scp /tmp/wedderburn-gemm.zip "$VM_NAME":~ --zone="$ZONE"

# SSH in
gcloud compute ssh "$VM_NAME" --zone="$ZONE"
```
Inside the VM:
```bash
nvidia-smi
mkdir -p ~/wedderburn-gemm && unzip -q ~/wedderburn-gemm.zip -d ~/wedderburn-gemm
cd ~/wedderburn-gemm
make build/wb_compile CXX=g++
make test-cuda
```

### Step 5: ALWAYS Stop or Delete the VM When Done!
Running GPUs bill per second while `RUNNING`; stopped VMs only bill a few cents/day for the 60 GB boot disk; deleted VMs cost **\$0.00**:
```bash
# Stop (keeps disk/files for tomorrow):
gcloud compute instances stop "$VM_NAME" --zone="$ZONE"

# Or delete completely ($0/month):
gcloud compute instances delete "$VM_NAME" --zone="$ZONE"
```

---

## NVIDIA Architecture Quick Reference (`-arch=` Flag)

| GPU | Architecture | `-arch=` Flag | Tensor Core FP16 Peak | Typical Cloud Tier |
| :--- | :--- | :---: | :---: | :--- |
| **NVIDIA T4** | Turing | `sm_75` | `65 TFLOP/s` | Google Colab Free |
| **NVIDIA L4** | Ada Lovelace | `sm_89` | `121 TFLOP/s` (dense) | Colab Pro / GCP `g2-standard-4` |
| **NVIDIA A100** | Ampere | `sm_80` | `312 TFLOP/s` (dense) | Colab Pro+ / GCP `a2-highgpu-1g` |
| **NVIDIA H100** | Hopper | `sm_90` | `989 TFLOP/s` (dense) | GCP `a3-highgpu-1g` |

---

## Appendix — What About an External GPU (eGPU) on a ~5-Year-Old Lenovo ThinkPad T14?

A ~5-year-old ThinkPad T14 is either **Gen 1 (2020)** or **Gen 2 (2021)**, and eGPU support depends strictly on the CPU variant:

1. **Intel T14 Gen 1 / Gen 2 (`i5`/`i7` 10th/11th Gen) → YES (with caveats):**
   - Look next to the left-side USB-C port for the tiny **⚡ Thunderbolt lightning bolt** icon (Thunderbolt 3 on Gen 1, Thunderbolt 4 on Gen 2).
   - Works with a Thunderbolt eGPU enclosure (e.g., Razer Core X or ADT-Link UT3G) + desktop NVIDIA GPU on Linux or Windows.
   - Bandwidth is capped at PCIe 3.0 x4 (`~22–32 Gbps`), which adds `~15–25%` host↔device transfer overhead (fine for kernel dev and compute-bound GEMMs, slower for multi-GPU/streaming).
2. **AMD Ryzen T14 Gen 1 / Gen 2 (`Ryzen 4000`/`5000`) → NO:**
   - These models only have **USB-C 3.2 Gen 2** without Thunderbolt or USB4 PCIe tunneling, so a USB-C eGPU will **not** be detected. (AMD ThinkPads only gained USB4/eGPU support starting with Gen 3/4 Ryzen 6000/7000.)
3. **Cost Reality Check:** Even on an Intel T14, an enclosure + mid-range NVIDIA RTX GPU costs `\$500–\$1,200+` plus power/noise — whereas **Option A (Colab)** or **Option B (GCP Spot L4 at ~\$0.22/hr)** gives you **1,000+ hours of 24 GB `sm_89` L4 compute** for a fraction of the price and zero hardware hassle.
