<p align="right"><strong>中文</strong> | <a href="./README_EN.md">English</a></p>

# 听径 · Speech Atlas

语音识别学习路线

> 一份面向自动语音识别（ASR）方向的系统化学习路线 + 每日学习记录仓库。
> 配套教材：《ASR 技术基础知识培训文档》（8 章 + 附录）。

---

## 📌 这个仓库是什么

- **学习路线（roadmap）**：把 ASR 从信号处理到大模型的完整知识体系，拆成 12 周可执行的学习计划。
- **每日学习记录（daily-logs）**：每天一份 Markdown，记录"今天学了什么 / 遇到什么坑 / 明天做什么"，坚持打卡形成可追溯的成长轨迹。
- **进度追踪（progress）**：用一张总表看清整体进度与里程碑。

## 🗂️ 目录结构

```text
asr-learning-path/
├── README.md              # 本文件：学习路线总纲
├── ROADMAP.md             # 12 周详细学习计划
├── PROGRESS.md            # 进度追踪总表
├── templates/
│   └── daily-log-template.md   # 每日记录模板（复制即用）
└── daily-logs/
    ├── 2026-07-02.md      # 每日学习记录（示例）
    └── ...                # 后续每天一份
```

---

## 🧭 学习路线总览（12 周）

| 阶段 | 周次 | 主题 | 对应教材章节 |
| --- | --- | --- | --- |
| **入门** | W1 | ASR 概览、评价指标、发展史 | 第1章 |
| **信号基础** | W2 | 语音信号处理、特征提取（MFCC/FBank） | 第2章 |
| **经典声学模型** | W3 | HMM-GMM、HMM-DNN | 第3.1–3.2 |
| **深度声学模型** | W4 | CNN / RNN / LSTM / TDNN | 第3.3–3.4 |
| **主流架构** | W5 | Transformer / Conformer | 第3.5 |
| **自监督** | W6 | Wav2Vec2.0 / HuBERT 预训练 | 第3.6 |
| **语言模型** | W7 | N-gram / NNLM / LLM 融合 | 第4章 |
| **端到端(1)** | W8 | CTC / LAS | 第5.1–5.3 |
| **端到端(2)** | W9 | RNN-T / 混合架构 | 第5.4–5.5 |
| **解码** | W10 | Viterbi / Beam Search / WFST | 第6章 |
| **工程实践** | W11 | 数据/训练/流式/部署 | 第7章 |
| **前沿+项目** | W12 | 多模态/语音大模型 + 复现一个 baseline | 第8章 |

> 建议节奏：每周 5 个学习日 + 1 个复盘日；每天写一份 daily-log。

## 🛠️ 推荐工具链

- **框架**：WeNet / ESPnet / FunASR / SpeechBrain / Kaldi（经典 WFST）
- **数据集**：LibriSpeech（英）、AISHELL-1/WenetSpeech（中）、GigaSpeech
- **预训练模型**：Whisper、Wav2Vec2.0、HuBERT、Paraformer
- **算力**：单卡即可入门；Conformer 训练建议 ≥1×A100 或用小数据子集

## ✅ 如何使用每日打卡

1. 每天复制 `templates/daily-log-template.md`；
2. 重命名为当天日期 `daily-logs/YYYY-MM-DD.md`；
3. 填写「今日目标 / 学习内容 / 代码实践 / 遇到的坑 / 明日计划」；
4. 提交（commit）到本仓库，日积月累即成学习轨迹。

## 🎯 里程碑（Milestones）

- [ ] M1（W2 末）能手写 MFCC/FBank 提取流程
- [ ] M2（W4 末）讲清 HMM-DNN 与端到端的本质区别
- [ ] M3（W6 末）跑通一个 Wav2Vec2.0 微调
- [ ] M4（W9 末）训练一个 CTC/Conformer baseline 并算出 WER/CER
- [ ] M5（W12 末）完成一个可运行的端到端 ASR demo + 复盘报告

---

*学习贵在坚持——每天进步一点点，12 周后你会拥有完整的 ASR 知识体系。*
