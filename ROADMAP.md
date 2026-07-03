# 📅 ASR 12 周详细学习计划（ROADMAP）

> 每周 = 5 学习日（Day1–Day5）+ 1 复盘日。每天完成后填写对应 daily-log。

---

## Week 1｜ASR 概览与评价指标（教材第1章）
- **Day1** 什么是 ASR、在 AI 中的定位、典型应用场景
- **Day2** 四个时代：模板匹配 → 统计模型 → 深度学习 → 大模型
- **Day3** 评价指标：WER / CER 计算、S/I/D 三类错误
- **Day4** RTF、Perplexity、延迟指标（首字/尾字/流式）
- **Day5** 动手：用 `jiwer` 计算一段识别结果的 WER/CER
- **复盘** 画一张"ASR 技术演进时间轴"

## Week 2｜语音信号处理（教材第2章）
- **Day1** 声波物理特性、采样定理、量化编码、音频格式
- **Day2** 预处理：预加重、分帧加窗、VAD
- **Day3** STFT 与语谱图、梅尔刻度
- **Day4** MFCC 完整提取流程 vs FBank
- **Day5** 动手：librosa/torchaudio 提取 Mel-spectrogram 并可视化
- **复盘** 对比 MFCC 与 FBank，写清为何深度学习偏好 FBank

## Week 3｜经典声学模型 HMM-GMM / HMM-DNN（教材第3.1–3.2）
- **Day1** HMM 三大基本问题、状态转移/观测概率
- **Day2** GMM 观测模型、Baum-Welch(EM) 训练
- **Day3** 单音素→三音素、决策树状态绑定
- **Day4** HMM-DNN 混合架构、后验转似然
- **Day5** 阅读：Hinton 2012《Deep Neural Networks for Acoustic Modeling》
- **复盘** HMM-GMM vs HMM-DNN 对比表

## Week 4｜深度声学模型 CNN/RNN/LSTM/TDNN（教材第3.3–3.4）
- **Day1** CNN 在频谱上的局部建模、TDNN
- **Day2** RNN 时序建模与梯度消失/爆炸
- **Day3** LSTM 三门 + 细胞状态推导
- **Day4** BiLSTM、GRU、残差/Highway LSTM
- **Day5** 动手：PyTorch 搭一个 BiLSTM 声学编码器
- **复盘** LSTM vs GRU 对比

## Week 5｜Transformer 与 Conformer（教材第3.5）
- **Day1** Self-Attention 与多头注意力
- **Day2** 位置编码、Transformer 在 ASR 的流式挑战
- **Day3** Conformer：卷积模块 + MHSA + Macaron FFN
- **Day4** 变体 Branchformer / Emformer / EfficientConformer
- **Day5** 动手：实现一个 Conformer Block（见教材附录A.3）
- **复盘** 为何 Conformer 成为工业界标配

## Week 6｜自监督预训练（教材第3.6）
- **Day1** 为何需要自监督、对比学习思想
- **Day2** Wav2Vec2.0：特征提取器 + 上下文网络 + 量化码本
- **Day3** InfoNCE 损失、HuBERT 离散隐状态预测
- **Day4** wav2vec2 vs HuBERT 方法论对比
- **Day5** 动手：HuggingFace 上微调一个 Wav2Vec2.0（M3 里程碑）
- **复盘** 自监督如何降低标注依赖

## Week 7｜语言模型（教材第4章）
- **Day1** LM 作用、与声学模型联合解码（LM 权重 λ）
- **Day2** N-gram、Kneser-Ney 平滑、回退与插值
- **Day3** RNN-LM / LSTM-LM / Transformer-LM
- **Day4** 浅融合/深融合/冷融合、ILME
- **Day5** LLM 融合、Whisper、后处理纠错与 ITN
- **复盘** N-gram vs 神经 LM 对比

## Week 8｜端到端(1) CTC / LAS（教材第5.1–5.3）
- **Day1** 端到端动机、CTC 空白符与对齐
- **Day2** CTC 损失（前向-后向）、条件独立假设的代价
- **Day3** CTC 贪婪解码 vs 前缀束搜索
- **Day4** LAS：Listener-Attend-Speller、注意力类型
- **Day5** 动手：跑通一个 CTC baseline（WeNet/ESPnet）
- **复盘** CTC vs Attention 的对齐差异

## Week 9｜端到端(2) RNN-T / 混合（教材第5.4–5.5）
- **Day1** RNN-T：Encoder + Prediction + Joint 网络
- **Day2** RNN-T 为何天然流式、显存坑
- **Day3** Transformer-Transducer、CTC-Attention 混合损失
- **Day4** MoChA 流式注意力
- **Day5** 动手：训练一个小规模 Conformer-CTC，算 WER/CER（M4 里程碑）
- **复盘** CTC vs Attention vs RNN-T 全维度对比表

## Week 10｜解码与搜索（教材第6章）
- **Day1** 解码问题定义、搜索空间
- **Day2** 维特比算法与复杂度
- **Day3** 束搜索、长度归一化、覆盖度惩罚
- **Day4** WFST：H/C/L/G 与 HCLG 组合
- **Day5** 动手：用 Kaldi/OpenFST 理解一个 HCLG
- **复盘** N-best 重打分与置信度估计

## Week 11｜工程实践（教材第7章）
- **Day1** 数据集、清洗、TN/ITN、发音字典
- **Day2** 数据增强：速度扰动、加噪、SpecAugment
- **Day3** 训练策略：Noam 调度、混合精度、分布式
- **Day4** 流式识别：因果卷积、chunk、<300ms 延迟
- **Day5** 部署优化：量化/剪枝/蒸馏、ONNX/TensorRT
- **复盘** 流式 vs 离线权衡

## Week 12｜前沿 + 综合项目（教材第8章）
- **Day1** 多模态视听 ASR
- **Day2** 语音大模型、音频 Token 化（EnCodec/RVQ）
- **Day3** 低资源与跨语言、语码切换
- **Day4** 隐私保护、联邦学习、端侧部署
- **Day5** 综合项目：搭建一个可运行的端到端 ASR demo（M5 里程碑）
- **复盘** 写一份 12 周学习总结 + 后续研究方向

---

## 📚 每周固定动作
1. 读教材对应章节 + 至少 1 篇核心论文
2. 至少 1 次代码实践（能跑通、能改）
3. 每天写 daily-log；周末写复盘
4. 更新 `PROGRESS.md` 里的进度勾选
