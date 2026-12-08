<p align="right"><a href="./README.md">中文</a> | <strong>English</strong></p>

# Speech Atlas

A self-study path for automatic speech recognition (ASR).

> A 12-week study plan for automatic speech recognition (ASR), with a place to keep a daily learning log.
> The companion text, *ASR 技术基础知识培训文档* (*ASR Fundamentals*), has eight chapters and an appendix.

---

## 📌 What’s in the repository

- **Roadmap.** A week-by-week plan covering speech signal processing through to large models.
- **Daily logs.** Keep one Markdown file each day. Record what you learned, where you got stuck, and what you plan to do next so you can look back on your progress.
- **Progress tracker.** A single table shows your overall progress and milestones.

## 🗂️ Repository layout

```text
asr-learning-path/
├── README.md              # Overview of the learning path
├── ROADMAP.md             # Detailed 12-week study plan
├── PROGRESS.md            # Overall progress tracker
├── templates/
│   └── daily-log-template.md   # Copy this template for each new entry
└── daily-logs/
    ├── 2026-07-02.md      # Example daily log
    └── ...                # One file for each subsequent day
```

---

## 🧭 The 12-week roadmap

| Stage | Week | Topics | Companion text |
| --- | --- | --- | --- |
| **Introduction** | W1 | ASR overview, evaluation metrics, and history | Chapter 1 |
| **Signal processing** | W2 | Speech signal processing and feature extraction (MFCCs and filter banks) | Chapter 2 |
| **Classical acoustic models** | W3 | HMM-GMM and HMM-DNN | Sections 3.1–3.2 |
| **Deep acoustic models** | W4 | CNNs, RNNs, LSTMs, and TDNNs | Sections 3.3–3.4 |
| **Common architectures** | W5 | Transformer and Conformer | Section 3.5 |
| **Self-supervised learning** | W6 | Pretraining with wav2vec 2.0 and HuBERT | Section 3.6 |
| **Language models** | W7 | N-grams, neural language models (NNLMs), and LLM fusion | Chapter 4 |
| **End-to-end ASR I** | W8 | CTC and LAS | Sections 5.1–5.3 |
| **End-to-end ASR II** | W9 | RNN-T and hybrid architectures | Sections 5.4–5.5 |
| **Decoding** | W10 | Viterbi, beam search, and WFSTs | Chapter 6 |
| **Engineering practice** | W11 | Data, training, streaming, and deployment | Chapter 7 |
| **Recent developments and a project** | W12 | Multimodal models and large speech models. Reproduce a baseline. | Chapter 8 |

> Aim for five study days and one review day each week, and keep a daily log.

## 🛠️ Recommended tools and resources

- **Frameworks.** WeNet, ESPnet, FunASR, SpeechBrain, and Kaldi for classical WFST decoding.
- **Datasets.** LibriSpeech (English), AISHELL-1 and WenetSpeech (Chinese), and GigaSpeech.
- **Pretrained models.** Whisper, wav2vec 2.0, HuBERT, and Paraformer.
- **Compute.** A single GPU is enough to get started. For Conformer training, aim for at least one A100 or use a small subset of the data.

## ✅ Keep a daily log

1. Copy `templates/daily-log-template.md`.
2. Save the copy under the current date as `daily-logs/YYYY-MM-DD.md`.
3. Fill in your goals for today, what you studied, coding practice, problems you encountered, and tomorrow’s plan.
4. Commit the entry to the repository to build up a record of your work.

## 🎯 Milestones

- [ ] M1 (end of W2) Implement MFCC and filter bank feature extraction from scratch.
- [ ] M2 (end of W4) Explain the fundamental difference between HMM-DNN and end-to-end ASR.
- [ ] M3 (end of W6) Fine-tune a wav2vec 2.0 model.
- [ ] M4 (end of W9) Train a CTC/Conformer baseline and calculate word and character error rates (WER and CER).
- [ ] M5 (end of W12) Deliver a working end-to-end ASR demo and write a retrospective.

---

*Study a little each day. Over 12 weeks, the pieces add up to a working understanding of ASR.*
