# Class-Aware Expansion with Prototype-Centered Augmentation for Long-Tailed Conversational Emotion Recognition

Kaizhao Lin, Yiyang Fang, Xingyue Zhao, Bin Yang, Mang Ye.

<p align="center">
  <a href="docs/SupplementaryMaterial.pdf">
    <img src="https://img.shields.io/badge/Supplementary_Material-PDF-blue" alt="Supplementary Material">
  </a>
</p>

<p align="center">
  <img src="image/framework.svg" alt="CAE-PA framework" width="100%">
</p>

## Abstract

Multimodal Emotion Recognition in Conversations (MERC) datasets often exhibit long-tailed emotion distributions, leaving rare classes sparsely represented in overlapping feature spaces. A plausible approach is to expand tail-class variation according to class frequency; however, our controlled analysis shows that raw expansion can shift recognition toward majority classes and, under severe imbalance, substantially degrade tail-class discrimination. We refer to this empirically observed failure mode as *Boundary Encroachment*. We therefore propose **Class-Aware Expansion with Prototype-Centered Augmentation (CAE-PA)**. CAE bounds expansion using power-law-smoothed class counts, while PA augments sparse tail classes around learned prototypes via a detached sampling path. Under controlled imbalance on IEMOCAP and natural imbalance on MELD, CAE-PA improves Macro-F1 and aggregate tail performance over controlled long-tail baselines, yielding a better tail–head trade-off. Results with bc-LSTM, DialogueRNN, and MMGCN demonstrate its effectiveness with both recurrent and graph-based conversational encoders. CAE-PA adds no trainable parameters to the matched Gaussian head and requires no test-time generation.

## Preparation

1. Clone the repository and create the environment

```bash
git clone https://github.com/KaizhaoLin/CAE-PA.git
cd CAE-PA
conda env create -f environment.yml
conda activate caepa
```

Tested with Python 3.10.19 and PyTorch 2.5.1 (CUDA 12.1) on Linux.

2. Download the dataset features

- **IEMOCAP:** Download `IEMOCAP_features_raw.pkl.zip` from [multimodal-sentiment-analysis](https://github.com/soujanyaporia/multimodal-sentiment-analysis/tree/master/dataset/iemocap/raw), extract it into `data/IEMOCAP_features/`, and use the features directly.
- **MELD:** Download our ready-to-use features from [Google Drive](https://drive.google.com/file/d/1G57FIG2cOooK-ssV9Lc8yyqML9mMdEpT/view) and place `train.pkl`, `dev.pkl`, and `test.pkl` in `data/MELD_features/`. No additional feature extraction is needed. Alternatively, download the original features from [MM-Align](https://github.com/declare-lab/MM-Align#meld-dataset) and run the preprocessing step below.

For MMGCN or preprocessing the original MELD features, download `train_sent_emo.csv`, `dev_sent_emo.csv`, and `test_sent_emo.csv` from the [official MELD repository](https://github.com/declare-lab/MELD/tree/master/data/MELD) and place them in `data/MELD_metadata/`. These CSVs are not needed for bc-LSTM or DialogueRNN when using our ready-to-use features.

Arrange the files as follows:

```text
data/
├── IEMOCAP_features/IEMOCAP_features_raw.pkl
├── MELD_features/
│   ├── train.pkl
│   ├── dev.pkl
│   └── test.pkl
└── MELD_metadata/             # Official CSVs for preprocessing and MMGCN
    ├── train_sent_emo.csv
    ├── dev_sent_emo.csv
    └── test_sent_emo.csv
```

If using the original MM-Align features, place its `train/dev/test.pkl` files in `data/MELD_original/` and the official MELD CSVs in `data/MELD_metadata/`, then run:

```bash
python -m pip install -r requirements-preprocess.txt
python scripts/preprocess_meld_roberta.py \
  --input-dir ./data/MELD_original \
  --metadata-dir ./data/MELD_metadata \
  --output-dir ./data/MELD_features
```

Skip this step when using our ready-to-use MELD features.

Download the model checkpoints [here](https://drive.google.com/file/d/1pYyOfCFGBXUr-rYxPBfYqdTNSbGoXXgj/view).

## Usage

Train CAE-PA with bc-LSTM:

```bash
bash scripts/train_bclstm.sh iemocap caepa --data-root ./data
bash scripts/train_bclstm.sh meld caepa --data-root ./data
```

Train CAE-PA with DialogueRNN or MMGCN on MELD. All experiments use a single GPU.

```bash
bash scripts/train_dialoguernn.sh meld caepa --data-root ./data
bash scripts/train_mmgcn.sh meld caepa --data-root ./data --metadata ./data/MELD_metadata
```

The default seed is 42; IEMOCAP uses IR100. Logs, checkpoints, and final metrics (`results.json`) are saved under `outputs/`. Archived paper logs are kept in `logs/`.

<details>
<summary>Additional experiments</summary>

**Component ablations:** Fixed, Raw Expansion, CAE-only, PA-only, and CAE-PA.

```bash
bash scripts/run_ablation.sh iemocap --data-root ./data
bash scripts/run_ablation.sh meld --data-root ./data
```

**Imbalance ratios:** Compare Fixed and CAE-PA on IEMOCAP at IR10/50/100.

```bash
for ir in 10 50 100; do
  bash scripts/train_bclstm.sh iemocap fixed --ir "$ir" --data-root ./data
  bash scripts/train_bclstm.sh iemocap caepa --ir "$ir" --data-root ./data
done
```

**Long-tail losses:** LA, Balanced Softmax, CB-Focal, and Class-Weighted Focal. The IEMOCAP script also includes Fixed and CAE-PA.

```bash
bash scripts/run_longtail.sh 100 --data-root ./data  # IEMOCAP; use 10 or 50 for other IRs
bash scripts/run_longtail.sh meld --data-root ./data
```

</details>

## Acknowledge

We referred to [conv-emotion](https://github.com/declare-lab/conv-emotion) when developing our bc-LSTM and DialogueRNN implementations, and to the [MMGCN repository](https://github.com/hujingwen6666/MMGCN) for our MMGCN implementation. We thank the authors for sharing their code.
