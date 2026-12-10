# 🐱🐶 Pet Breed Classifier: Full Fine-Tuning vs QLoRA

This project fine-tunes two Vision Transformers, **DeiT-Small** and **DeiT-Base**, on the
[Oxford-IIIT Pet](https://huggingface.co/datasets/timm/oxford-iiit-pet) dataset (37 cat and dog breeds).
Each model is trained in two ways:

- **Full fine-tuning**: every weight in the model is updated.
- **QLoRA**: the pretrained weights are frozen and stored in 4-bit (NF4). Only small low-rank adapter
  matrices (LoRA, rank 16) and the classification head are trained.

That gives **4 trained models**. We compare them on accuracy, training speed, GPU memory, and checkpoint
size. A **Gradio web app** (`app.py`) runs all 4 side by side on any photo you upload.

---

## Setup

### Requirements
- **An NVIDIA GPU with CUDA.** QLoRA uses `bitsandbytes` 4-bit layers, which only run on CUDA GPUs.
  `app.py` exits with an error if no GPU is found.
- An NVIDIA driver recent enough for **CUDA 13.0** (driver 580 or newer). Check with `nvidia-smi`.
- **Python 3.10+**
- About 1 GB of disk space for the dataset and ~450 MB for the 4 trained models.

### 1. Open a terminal in the project folder
Unzip the project (if needed), then go into the folder that contains `app.py`:
```bash
cd path/to/project-folder
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install PyTorch with CUDA first, then everything else
The order matters: installing `requirements.txt` first can pull in a CPU-only PyTorch.
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

### 4. Check that the GPU is visible
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
It should print `True` and your GPU name.

---

## Project structure

The code is split into modules, each with one job. The notebook and the app only *import* from
the modules, so the data handling and training logic are written once and reused.

```
.
├── data_pipeline.py        # Data: loading, splitting, transforms, Dataset class
├── engine.py               # Training: train loop, evaluation, Optuna objectives, QLoRA model builder
├── training.ipynb          # Experiments: tuning, training the 4 runs, plots and comparisons
├── app.py                  # Demo: Gradio web app that serves the 4 trained models
├── requirements.txt        # Python packages
├── requirements-cuda.txt   # PyTorch + torchvision built for CUDA
│
├── trained_models/         # (created by the notebook) saved weights, history, test predictions
├── figures/                # (created by the notebook) training curves and comparison plots
├── optuna.db               # (created by the notebook) Optuna tuning studies (SQLite)
├── data/                   # (auto-downloaded) Hugging Face dataset cache
├── breed_thumbs/           # (created by app.py on first run) one sample image per breed
└── examples/               # (optional) example .jpg/.png photos shown in the app
```

### How the files depend on each other

```mermaid
graph TD
    DP[data_pipeline.py<br/>data loading + transforms]
    EN[engine.py<br/>training + evaluation]
    NB[training.ipynb<br/>experiments]
    APP[app.py<br/>Gradio demo]
    TM[(trained_models/)]

    DP --> NB
    EN --> NB
    NB -->|saves| TM
    DP --> APP
    TM -->|loads| APP
```

---

## Running the app (`app.py`)

`app.py` needs the 4 folders in `trained_models/`. Train them with the notebook first, or copy them
in if you already have them.

```bash
python app.py
```

On start-up it:
1. Builds one thumbnail per breed into `breed_thumbs/` (first run only).
2. Loads the 4 models. Full models load directly; QLoRA models load the 4-bit base DeiT and then attach
   the saved adapter.
3. Runs a short GPU warm-up so the first timing is not misleading.
4. Opens **http://127.0.0.1:7860** in your browser.

### Using it
1. **Upload** a cat or dog photo, or click one of the examples (if you put images in `examples/`).
   Prediction runs automatically; you can also press **Classify**.
2. Each of the 4 models shows its **top-5 breeds** with probability bars.
3. **Hover over a breed name** to see a sample training image of that breed.
4. The table at the bottom compares each model's top-1 breed, confidence, and **inference time**
   (average of 10 forward passes), and says whether all 4 models agree.

The orange box at the top lists the breeds the models know. Photos of other animals or breeds will
still get a prediction, but it will be one of these 37 breeds.

To add example photos, put `.jpg` or `.png` files in an `examples/` folder next to `app.py`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ERROR: no NVIDIA GPU found by PyTorch` | You have a CPU-only PyTorch, or no CUDA driver. Run `pip uninstall torch torchvision`, then `pip install -r requirements-cuda.txt`. Check `nvidia-smi` works. |
| `torch.cuda.is_available()` is `False` but `nvidia-smi` works | Your driver may be too old for CUDA 13.0. Update the driver, or change the index URL in `requirements-cuda.txt` to an older build (e.g. `cu126`). |
| `bitsandbytes` errors on import | Make sure you are on a CUDA GPU and have a recent `bitsandbytes` (`pip install -U bitsandbytes`). |
| `OSError: ... trained_models/deit_..._seed42` | The trained models are missing. Run `training.ipynb` first. |
| SSL / certificate errors when downloading the dataset | `app.py` already points `SSL_CERT_FILE` to `certifi`. For the notebook, run `pip install -U certifi` or set `SSL_CERT_FILE` the same way. |
| CUDA out of memory during training | Lower the batch size in `get_data(batch_size=32)` in the notebook. |
| Port 7860 already in use | Close the other Gradio app, or change `demo.launch(server_port=7861)`. |

---

## Tech stack
PyTorch · Hugging Face Transformers · PEFT (LoRA) · bitsandbytes (4-bit NF4) · Optuna · Hugging Face Datasets · Gradio · scikit-learn · Matplotlib / Plotly

---

## Results

Test set: 3,669 images. Training: 10 epochs, bf16, seed 42, learning rate tuned with Optuna.

| Model | Method | Test acc | Top-5 acc | Trainable params | Train time | Peak train mem | Checkpoint |
|---|---|---|---|---|---|---|---|
| DeiT-Small | Full  | 92.8% | 99.5% | 21.7 M (100%)  | 128 s | 1.58 GB | 86.7 MB |
| DeiT-Small | QLoRA | 93.7% | 99.6% | 1.34 M (10.8%) | 186 s | 1.56 GB | **5.4 MB** |
| DeiT-Base  | Full  | 93.7% | 99.6% | 85.8 M (100%)  | 204 s | 3.69 GB | 343.3 MB |
| DeiT-Base  | QLoRA | **94.4%** | **99.8%** | 2.68 M (5.8%) | 306 s | 3.09 GB | 10.8 MB |

**Takeaways**
- QLoRA matched or beat full fine-tuning on both model sizes while training only 6–11% of the parameters.
- QLoRA checkpoints are **16–32× smaller** because only the adapters are saved.
- QLoRA trained **slower** per epoch, since the 4-bit weights must be de-quantized on every forward pass.

Plots for every run are saved in `figures/` by the notebook.
