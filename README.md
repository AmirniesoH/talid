<div align="center">

# TALiD: A Two-Stage Method for Text and Line Detection

**Amir-Hosein Komeili<sup>1</sup> · Boshra Rajaei<sup>1</sup> · Jean-Michel Morel<sup>2</sup>**

<sup>1</sup> Computer Engineering, Sadjad University, Iran<br/>
<sup>2</sup> Division of Industrial Data Science, Lingnan University, Hong Kong

<!-- TODO: point the Paper badge at the article once published. -->
[![Paper](https://img.shields.io/badge/Paper-IPOL%20(in%20publication)-b31b1b)](https://www.ipol.im/)
[![Demo](https://img.shields.io/badge/Online%20Demo-IPOL-1f6feb)](https://ipolcore.ipol.im/demo/clientApp/demo.html?id=77777000536)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-ee4c2c?logo=pytorch&logoColor=white)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-2da44e)](LICENSE)

[Overview](#overview) •
[Results](#visual-results) •
[Demo](#paper-and-online-demo) •
[Installation](#installation) •
[Usage](#usage) •
[Parameters](#parameters) •
[Dataset](#dataset) •
[Citation](#citation) •
[License](#license)

</div>

<p align="center">
  <img src="assets/figures/pipeline.gif" width="850" alt="Animation of the TALiD pipeline on three pages: input page, raw text regions, final text regions, and text lines">
</p>

TALiD is a two-stage pipeline that detects **text regions** and **text lines** in document images. It is designed as a front-end to OCR, particularly for historical and degraded documents.

Both stages use the same real-time detector family, [RTMDet](https://arxiv.org/abs/2212.07784), which ensures architectural consistency, reduces cascading errors, and simplifies deployment. Both are fine-tuned on the [OCR Berrutti dataset](#dataset).

## Overview

<p align="center">
  <img src="assets/figures/overview.svg" width="100%" alt="TALiD overview: the input page goes through Stage 1, which finds the text regions; the regions are kept on a white canvas and the rest of the page is blanked; Stage 2 then detects each text line. Stage 1 steps: RTMDet with NMS disabled, out-of-bounds removal, IoU clustering and merging, boundary tightening, redundancy filtering. Stage 2 steps: RTMDet with NMS, out-of-bounds removal, mask conflict filtering.">
</p>

1. **Stage 1: text-region detection.** NMS is disabled (threshold 1.0) so that no relevant region is suppressed early. Overlapping candidates are clustered and merged instead, then tightened around the text and filtered for redundancy.
2. **Stage 2: text-line detection.** The refined regions are placed on a white canvas of the same size as the page, and a second RTMDet model detects the lines. After NMS, masks that overlap other masks too heavily or cover several lines are removed.

### Main outputs

| Output | What you get | Saved as |
| --- | --- | --- |
| **Text regions** | One bounding box per text region | `postprocessed_texts.png` |
| **Text lines** | One mask per text line | `postprocessed_lines_with_masks.png` |

## Visual Results

| Input page | Text regions (Stage 1) | Text lines (Stage 2) |
| :---: | :---: | :---: |
| <img src="assets/examples/page1/input.png" width="270" alt="Example 1: input page"> | <img src="assets/examples/page1/regions.png" width="270" alt="Example 1: text regions"> | <img src="assets/examples/page1/lines.png" width="270" alt="Example 1: text lines"> |
| <img src="assets/examples/page2/input.png" width="270" alt="Example 2: input page"> | <img src="assets/examples/page2/regions.png" width="270" alt="Example 2: text regions"> | <img src="assets/examples/page2/lines.png" width="270" alt="Example 2: text lines"> |
| <img src="assets/examples/page3/input.png" width="270" alt="Example 3: input page"> | <img src="assets/examples/page3/regions.png" width="270" alt="Example 3: text regions"> | <img src="assets/examples/page3/lines.png" width="270" alt="Example 3: text lines"> |

<sub>Page images: <a href="https://github.com/camilomarino/ocr_berrutti_dataset">OCR Berrutti Dataset</a>, © Universidad de la República, Uruguay, licensed under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. Cropped, resized, and overlaid with TALiD detections; box outlines are thickened for display. These adapted images and the animation above are shared under the same license.</sub>

## Paper and Online Demo

- **Paper:** *A Two-Stage Method for Text and Line Detection*, accepted at [Image Processing On Line (IPOL)](https://www.ipol.im/) and currently in the publication process.
- **Online demo:** **[try TALiD on IPOL](https://ipolcore.ipol.im/demo/clientApp/demo.html?id=77777000536)**. Upload a document image and run the full pipeline in your browser, with no installation.

The article link and DOI will be added here when the paper is published.

## Installation

### Requirements

- Python 3.11
- Linux x86_64
- About 510 MB of disk space for the model weights

### 1. Clone the repository

```bash
git clone https://github.com/AmirniesoH/Text_Analysis.git
cd Text_Analysis
```

### 2. Create an environment and install

Choose **one** of the two methods. Run the commands in order: MMDetection needs PyTorch to be installed first.

#### Option A: uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you do not have it.

```bash
# Environment
uv venv --python 3.11
source .venv/bin/activate

# PyTorch (CPU)
uv pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu

# Other dependencies
uv pip install -r requirements.txt

# Bundled MMDetection
uv pip install "setuptools>=64,<70" wheel
uv pip install --no-build-isolation -e ./mmdetection
```

#### Option B: pip

```bash
# Environment
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# PyTorch (CPU)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu

# Other dependencies
pip install -r requirements.txt

# Bundled MMDetection
pip install "setuptools>=64,<70" wheel
pip install --no-build-isolation -e ./mmdetection
```

### 3. Download the model weights

```bash
mkdir -p models

# Text-region detector (Stage 1)
curl -L -o models/TextDetector.pth "https://www.dropbox.com/scl/fi/5o5f64gs9ofa3tzcp3krf/TextDetector.pth?rlkey=kuqhfqf5s4ubismt4fqs2dqax&st=6suq6o4d&dl=1"

# Text-line detector (Stage 2)
curl -L -o models/LineDetector.pth "https://www.dropbox.com/scl/fi/zokwpfc88dshr69fj95oq/LineDetector.pth?rlkey=7qvh3lit71o0pfx1d242gpfsw&st=0uh7ut7x&dl=1"
```

### 4. Verify the installation

```bash
python -c "import torch, mmcv, mmdet; print(torch.__version__, mmcv.__version__, mmdet.__version__)"
ls models
```

Expected versions are PyTorch `2.1.0` (possibly with a suffix such as `+cpu`), MMCV `2.1.0`, and MMDetection `3.3.0`. The `models` folder should contain both `.pth` files.

## Usage

Run the pipeline with the recommended parameter values:

```bash
python main.py --input /path/to/your/image.jpg \
               --text_confidence_threshold 0.3 \
               --text_iou_threshold 0.5 \
               --text_variance_threshold 0.01 \
               --text_overlap_threshold 0.8 \
               --line_confidence_threshold 0.3 \
               --line_iou_threshold 0.3 \
               --line_overlap_threshold 0.7
```

Results are written to the **current directory** and overwrite earlier results:

| File | Content |
| --- | --- |
| `raw_texts.png` | Raw text-region candidates |
| `filtered_texts_by_nms.png` | Candidates after standard NMS, for comparison only |
| `postprocessed_texts.png` | **Final text regions** |
| `postprocessed_lines_with_masks.png` | **Final text lines**, as masks |
| `postprocessed_lines_with_bboxes.png` | **Final text lines**, as bounding boxes |
| `stdout.txt` | Execution time |

A log is also written to `logs/app.log`.

## Parameters

Several command-line defaults differ from the values in the [Usage](#usage) command. To use those values, pass them explicitly.

| Parameter | Symbol | Default | Description |
| --- | :---: | :---: | --- |
| `--input` | | – | Path to the input image. **Required.** |
| `--device` | | `cpu` | Inference device. |
| **Stage 1: text regions** | | | |
| `--text_confidence_threshold` | $\tau_{conf}^{text}$ | 0.3 | Minimum confidence for a region proposal. Lower values keep faint or low-contrast text. |
| `--text_iou_threshold` | $\tau_{IoU}^{text}$ | 0.4 | IoU above which region boxes are clustered and merged. |
| `--text_variance_threshold` | $\tau_{var}$ | 0.01 | Stopping criterion for boundary tightening. Larger values give tighter boxes. |
| `--text_overlap_threshold` | $\tau_{overlap}$ | 0.85 | Fraction of a smaller region that must be covered by a larger one for it to be removed. |
| **Stage 2: text lines** | | | |
| `--line_confidence_threshold` | $\tau_{conf}^{line}$ | 0.1 | Minimum confidence for a line prediction. Lower values keep faint lines. |
| `--line_iou_threshold` | $\tau_{IoU}^{line}$ | 0.5 | IoU threshold for line NMS. Lower values suppress more duplicates. |
| `--line_overlap_threshold` | $\tau_{mask}$ | 0.8 | Maximum fraction of a line mask that may overlap other masks before it is removed. |

See the paper for the sensitivity analysis behind these values.

## Dataset

Both TALiD models are fine-tuned on the **[OCR Berrutti Dataset](https://github.com/camilomarino/ocr_berrutti_dataset)**. It was created by the Instituto de Ingeniería Eléctrica (IIE), Facultad de Ingeniería, Universidad de la República (Uruguay), together with Centre Borelli, ENS Paris-Saclay (France). It contains 175 digitized pages from the Berrutti Archive, a microfilm collection from Uruguay's military dictatorship, with full-text transcriptions and line-level bounding boxes. The line boxes were first produced with Tesseract OCR, then corrected by hand and reviewed by at least two annotators.

The GitHub repository linked above is the dataset's documentation page. The data itself is downloaded from the IIE website after you accept the terms of use.

The dataset is not distributed in this repository. Its annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and its images under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the full terms of use ([English](https://github.com/camilomarino/ocr_berrutti_dataset/blob/main/docs/license_en.pdf), [Spanish](https://github.com/camilomarino/ocr_berrutti_dataset/blob/main/docs/license_es.pdf)). No endorsement by Universidad de la República is implied.

## Citation

If you use TALiD in your research, please cite:

<!-- TODO: add volume, pages, and DOI once the article is published. -->
```bibtex
@article{komeili2026talid,
  title   = {A Two-Stage Method for Text and Line Detection},
  author  = {Komeili, Amir-Hosein and Rajaei, Boshra and Morel, Jean-Michel},
  journal = {Image Processing On Line},
  year    = {2026},
  note    = {To appear}
}
```

## Acknowledgements

We sincerely thank Zahra Rajaei for her valuable assistance during this research, particularly for her contributions to the related work review and the preparation of the paper's introduction.

We thank the [OCR Berrutti Dataset](#dataset) team at the Instituto de Ingeniería Eléctrica, Universidad de la República, and Centre Borelli, ENS Paris-Saclay, for making the dataset available and for its line-level annotations.

This project builds on [MMDetection](https://github.com/open-mmlab/mmdetection) and [RTMDet](https://arxiv.org/abs/2212.07784) from OpenMMLab.

## License

The components of this repository are licensed separately:

- **Source code.** The TALiD application code is licensed under the [Apache License 2.0](LICENSE). You may use, modify, and redistribute it under those terms.
- **Model weights and dataset-derived images.** The model weights, the animation `assets/figures/pipeline.gif`, and the example images in `assets/examples/` are derived from the [OCR Berrutti Dataset](#dataset), so they follow its terms. Commercial use is not permitted, and adaptations must be shared under the same license.

| Component | License |
| --- | --- |
| TALiD source code | [Apache License 2.0](LICENSE) |
| Model weights | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Example images (`assets/examples/`) and animation (`assets/figures/pipeline.gif`) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), page images © Universidad de la República |
| OCR Berrutti Dataset (not included) | Annotations [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), images [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Bundled [MMDetection](mmdetection/) | [Apache License 2.0](mmdetection/LICENSE) |
