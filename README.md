# RVL-CDIP-Classifier: zero-training document classification with a vision LLM

How far can an off-the-shelf vision model get at sorting scanned documents into the 16 [RVL-CDIP](https://adamharley.com/rvl-cdip/) classes (invoice, memo, letter, budget and so on) with no training at all, only a prompt, and what does it cost? This repository is the prompt-engineering study that answers that, plus the toolkit behind it.

**Result:** prompt v11.8 on `qwen3.7-flash` through OpenRouter scored **82.6% exact match (925 of 1,120 images)** on a seeded, class-balanced slice of 70 images per class, at about $0.0004 per image. On an 800-image slice, the untuned v0 prompt scored 66.1% and v11.8 scored 83.1%, so the prompt work is worth about 17 points there.

**Read the numbers with care.** The 99.4% on the 160-image slice is a tuning number: I read the misses on that slice and wrote rules for them. The 1,120-image slice shares at least 320 images with the 800-image slice, and its overlap with the tuning slice was not checked, so 82.6% is a better estimate than the tuning score, not a clean held-out test. Every run is logged in [`docs/experiments/experiment_log.md`](docs/experiments/experiment_log.md) (the 1,120-image run is `qwen3.7-flash_v11.8_reasoning_1600_balanced_1120`).

- **Case study:** [exios66.github.io/resume/projects/rvl-cdip-classifier.html](https://exios66.github.io/resume/projects/rvl-cdip-classifier.html)
- **Research site** (manuscript, methods, experiment logs, interactive tools): [hosted on Posit Connect Cloud](https://019fd440-9bbf-1a22-cf30-a36183d9c7d4.share.connect.posit.cloud/)
- **Team:** Jack J. Burleson with co-author Grant Mooslin ([upstream repository](https://github.com/grantmooslin/AI-classification-rvl-cdip)), advised by Siddharth Suresh. Dataset: RVL-CDIP (Harley, Ufkes and Derpanis, 2015).

## How it works

The model gets a 1024×1024 grayscale page image and a long written prompt. The prompt names the 16 classes, then walks through an ordered list of checks so that a page is judged by what it does rather than what it is about. Each prompt version is kept, append-only, in [`src/prompts.py`](src/prompts.py) (29 registered versions, v0 to v19), and every version is scored the same way, so each change traces to a number.

```bash
pip install -r requirements-dev.txt                   # library, scripts and the test suite
cp .env.example .env                                  # then set OPENROUTER_API_KEY
python src/openrouter_classifier.py path/to/page.png  # classify one image
python -m pytest -q                                   # tests
```

Tesseract and Poppler are needed for the preprocessing tools; full set-up is below.

## What's Included

**Core library (`src/`)**
- `document_processor.py` — Convert TIFF/PDF pages to 300 DPI grayscale PNGs and run OCR with bounding boxes.
- `openrouter_classifier.py` — Send a document image to an OpenRouter vision model for one of 16 class predictions.
- `prompts.py` — Versioned classification prompts (v1 → v17.2) with disambiguation rules.
- `constants.py`, `image_utils.py`, `openrouter_utils.py`, `env_utils.py`, `cli_utils.py` — Shared helpers.

**Scripts (`scripts/`)**
- `datasets/` — `create_balanced_dataset.py`, `create_fixed_size_dataset.py`, `run_tiff_processing.py` — data acquisition and preprocessing.
- `eda/` — `eda_analysis.py`, `eda_dimensions_summary.py` — exploratory data analysis.
- `braintrust/` — `create_braintrust_800_dataset.py`, `braintrust_openrouter_input.py`, `braintrust_report.py`, `braintrust_metrics_visual.py`, `summarize_braintrust_experiment.py` — Braintrust evaluation and reporting.
- `openrouter/` — `estimate_openrouter_cost.py` — extrapolate token usage/cost for 800, 25,000, and 320,000 images.

**Documentation (`docs/`)**
- `experiments/` — Experiment log and all experiment results (confusion matrices, misclassification reasoning, cost projections).
- `prompt_rules_provenance.md` — Sources and validation status of prompt rules across versions.
- `document_processor.md` — `document_processor.py` module reference.
- `README.md` — Index of the documentation tree.

**Generated output (`reports/`)**
- `dimensions_summary.json` — EDA dimension summary. Confusion-matrix PNGs/heatmaps and `report_*.md` also land here.

**Other**
- `requirements.txt` — Python dependencies.
- `.env.example` — Template for API key environment variable.
- `archive/` — Deprecated one-off scripts and large raw caches, kept for reference but not part of the active pipeline.

## Setup

1. Install system dependencies:
   - [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
   - [Poppler](https://github.com/oschwartz10612/poppler-windows) (for `pdf2image`)

2. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your OpenRouter API key:

   ```bash
   cp .env.example .env
   ```

   Edit `.env`:

   ```text
   OPENROUTER_API_KEY=sk-or-v1-...
   ```

## Usage Workflow

1. **Download the dataset** (legacy Kaggle downloader — archived; use the streaming `create_braintrust_*.py` slice builders instead)

   ```bash
   python archive/datasets/download_dataset.py
   ```

2. **Create a balanced subset**

   ```bash
   python scripts/datasets/create_balanced_dataset.py
   ```

3. **Run EDA**

   ```bash
   python scripts/eda/eda_analysis.py
   ```

4. **Process TIFF pages to PNGs**

   ```bash
   python scripts/datasets/run_tiff_processing.py
   ```

5. **Estimate OpenRouter cost for a model**

   Edit `MODEL` in `scripts/openrouter/estimate_openrouter_cost.py`, then run:

   ```bash
   python scripts/openrouter/estimate_openrouter_cost.py
   ```

   This updates `docs/experiments/1pic_cost_estimation.md` automatically.

6. **Classify a single image**

   ```bash
   python src/openrouter_classifier.py path/to/page.png [--model openai/gpt-4o]
   ```

   The image (PNG, JPEG or TIFF) is normalised the same way as the dataset slices (grayscale,
   1024×1024, white padding, PNG) before it is sent. The key is read from `OPENROUTER_API_KEY`,
   in the environment or in `.env` at the repository root.

## Security Notes

- **Never commit `.env` or any file containing your API key.** `.env` is excluded by `.gitignore`.
- `.env.example` is safe to commit because it contains a placeholder value only.
- Generated images/datasets are excluded from version control by `.gitignore`; `reports/` and `website/` artifacts are committed intentionally (the site renders from them).

## Notes

- The scripts contain example `__main__` blocks with hardcoded paths for local testing. Update the `*_PATH` variables in each script to match your environment before running.
- Cost projections are linear extrapolations from a single representative image per model. Actual costs may vary with image size, content, and OpenRouter pricing changes.
