# 结果评估与顶会路线 — Reward-Posterior TTA (emg2qwerty)

*deep-research skill, focused full mode, 2026-06-16. 每条结论附引用；矛盾与不确定已标注。*

## 0. Bottom line
- **不要把"reward-posterior TTA 在 emg2qwerty 上恢复 CER"当作主线** —— 它在理论上就注定失败，不是一个"surprising"的负结果。
- **Phase 0.5 KILL 是可被文献预测的**:q_R ∝ p·exp(τR) 与 KL 蒸馏都是对 supp(p_θ0) 的**重加权**,无法把概率质量放到 N-best 之外(Levine 2018, arXiv:1805.00909;Peters & Schaal 2007;AWR arXiv:1910.00177)。"RL/重排不能超越 base 模型可采样的范围"已是共识(Yue et al. NeurIPS 2025, arXiv:2504.13837;TTRL arXiv:2504.16084)。
- **Phase 0.6 的 AUC 0.994 本身并不新** —— 双臂腕带判"哪只手在动"接近能量/体侧判别,SplashNet 整个设计就建立在双侧对称上(arXiv:2506.12356)。单独卖 0.99 会被审稿人秒看穿。
- **真正能上顶会的,是把两者合成的"建设性转向":粗粒度生物信号证据跨用户可迁移 → 用它在解码前自适应编码器**,而不是在解码后重排。

## 1. 当前结果的对抗式评估

| 结果 | 强度 | 文献判定 |
|---|---|---|
| Phase 0.5: oracle N-best CER ≈ 51%, 无 headroom | 方法论上扎实(等于 emg2qwerty 论文 51.78% 锚点) | **预期内**。重排/蒸馏的 oracle 是硬上限(MBR/N-best 综述 arXiv:2510.19471);失败可被理论预测,不"surprising" |
| Phase 0.6: 跨用户手部证据 AUC 0.994 | 数值强,统计样本大(60k 帧/8 用户) | **不令人意外**:侧别判别易;双侧结构已被 SplashNet 利用(arXiv:2506.12356)。新意在"对比"与"用作奖励",不在 AUC |
| "首个 emg2qwerty 上 label-free 跨用户结果" | 可成立 | **新**,但必须严格限定到 emg2qwerty/序列解码。EMG 手势分类已有 source-free 个性化(EMG-UP, arXiv:2509.21589),别说"首个 label-free EMG 个性化" |

**关键张力(story seed,且文献支持):** 细粒度序列解码跨用户崩溃(~51% CER),粗粒度运动证据(手别)近乎完美迁移。肌肉协同文献区分"人群通用"vs"个体特异"成分(PMC7435387, PMC3151158),EEG/BCI 有 coarse-to-fine 跨被试(Springer 2024)——**"粗迁移、细不迁移"有类比支撑,但还没人把它当作一个干净的、被量化的 law 提出**。这对新意有利。

## 2. reward-posterior 方向还能救吗?——能,但要换层级

文献给出明确出路:**纯重排不行,但解码前的特征/归一化自适应能改变 p(y|x)、从而"制造" headroom**:
- TENT(ICLR 2021, arXiv:2006.10726)、AdaBN(arXiv:1603.04779)、MEMO(NeurIPS 2022, arXiv:2110.09506)都更新网络本身;
- **SUTA(Interspeech 2022, arXiv:2203.14222)**直接证明对 **CTC ASR** 做 source-free 单句 TTA 能降 WER —— 这正是 emg2qwerty 的解码器类型,是最贴近的先例。
- 解码侧也能开 headroom:更大/diverse beam、lattice rescoring(arXiv:2111.10157)、生成式纠错(N-best T5, arXiv:2303.00456 能输出 N-best 里没有的 token、甚至超过 oracle)。

**含义:** 把 R_bio 从"N-best 重排器"改成"编码器自适应的 label-free 监督信号"。这把 Phase 0.5 的负结果**变成新方法的动机**,而非项目的死亡。

## 3. 四个故事 → venue → 证据门槛 → 风险(及我的取舍)

| 故事 | 最佳 venue | 证据门槛 | 风险 | 我的判断 |
|---|---|---|---|---|
| **(d) 转向:解码前自适应编码器(R_bio 作为 label-free 监督)** | NeurIPS/ICLR main 或 ICASSP(正向方法paper) | 跑赢 self-training/MEMO/TENT/AdaBN bake-off;恢复一定比例 zero-shot→personalized gap;+第二数据集;消融证明"生物信号粗结构"是增益来源 | TTA 文献拥挤,需证明生物特异 insight 才是增益来源,否则"yet another TTA" | **首选**。把现有失败+0.6 转成正向贡献,新意=R_bio 驱动的 pre-decode 自适应 |
| **(a) 特征化:"细失败、粗迁移"+ oracle-headroom 诊断** | **NeurIPS Evaluations & Datasets track**(2026 新;emg2qwerty 本就是该 track 数据集;"need not beat a baseline") | ≥2 个 sEMG cohort;label 粒度→可迁移性的"阶梯";机制探针;可复用的 oracle-headroom 诊断 | 单数据集/单现象会被读成 anecdotal | **次选/可与(d)合并**。风险低、与现有结果最契合 |
| **(c) 纯负结果:"reward TTA 何时帮不上 biosignal 解码"** | NeurIPS main *Negative Results* / ICLR(高门槛);ICBINB workshop 兜底 | 必须"surprising + 机制 + 可操作"(NeurIPS 2026 审稿指南明确:不能只是"实验没成功") | **失败的 KILL 本就可预测 → 不 surprising → 易被 desk-reject** | **不建议单独做**。文献已知重排受 support 限制 |
| **(b) 手部证据迁移作为主贡献** | IEEE TNSRE / J. Neural Eng.(或 EMBC/ICASSP) | 多被试统计;对比 invariant-representation baselines;下游效用 | "哪只手"信息量太低,审稿人问"so what / 能驱动什么" | **不要单独做**;作为(d)的组件 |

负结果的可接受模板(controlled experiment + 机制 + 可操作 takeaway):Deep RL that Matters(arXiv:1709.06560)、Are GANs Created Equal(arXiv:1711.10337)、Do ImageNet Classifiers Generalize(arXiv:1902.10811)。迁移性研究模板:Taskonomy(CVPR 2018)、Transferability across NLP Tasks(arXiv:2005.00770)。

## 4. 最能抬高天花板的实验(按性价比排序)

1. **Pre-decode 自适应 bake-off(决定性)**:在冻结 backbone 上跑 AdaBN / TENT / SUTA(CTC 版)/ MEMO,**先看 zero-shot CER 是否下降、oracle N-best headroom 是否被打开**。若打开 → 整个 reward-posterior 在新 N-best 上重测;若不开 → 强化"细不可迁移"的特征化故事。这是把项目从 KILL 拉回 GO 的唯一杠杆。
2. **R_bio 作为自适应损失**:用可迁移的 hand-evidence(及 timing)作为 label-free 目标,自适应 norm/adapter,衡量 recovery fraction vs §1 baselines。这是(d)的核心。
3. **oracle-gap 全量刻画**:把 oracle/top1 CER 在全部 108 用户、随 beam/diverse/lattice 设置铺开 → 产出"oracle-headroom 诊断"这一可复用 artifact(故事(a)的卖点)。
4. **机制探针**:hand-evidence head 到底读什么(能量/体侧?各通道贡献?),证明"粗结构=被试无关解剖/时序"。
5. **第二数据集**(把单现象升成规律):EMGBench(arXiv:2410.23625)/ emg2pose(arXiv:2412.02725)/ 本项目 facial-sEMG(closed-set 即可)。顶会与 workshop 的分水岭就在"复制+机制"。

## 5. 推荐路线
**合并 (d)+(a) 投 NeurIPS E&D 或 main:** 主线=「跨用户 sEMG 存在 label 粒度的可迁移性阶梯:粗运动证据跨被试存活、细序列解码崩溃;据此(i)给出 oracle-headroom 诊断解释为何 post-hoc reward 重排注定受限,(ii)提出用可迁移的粗生物信号在**解码前**自适应编码器的 label-free 方法,在 emg2qwerty(+第二数据集)上恢复 X% 的个性化 gap」。R_bio 是贯穿(i)(ii)的生物信号新意,优化器(q_R/KL 或直接 self-training)刻意不作为卖点 —— 与原 EXPERIMENT_PLAN 的 novelty boundary 一致。

## 6. Devil's advocate / 风险
- **实验1可能也失败**:若 AdaBN/TENT/SUTA 都打不开 headroom,则跨用户 shift 太大,连 pre-decode 自适应都不够 → 退守纯特征化(a)+ ICBINB,或加监督少样本对照说明"label-free 上限"。
- **新意被 SplashNet 蚕食**:其 per-hand split 已隐含"手别结构";必须把 R_bio 明确区分为**测试期 label-free 自适应信号**,而非训练期架构先验。
- **E&D track 太新(2026 首办)**,审稿文化未知;ICBINB / TNSRE 作为兜底。
- **"label-free 首次"措辞**:务必限定 emg2qwerty/序列解码,否则被 EMG-UP 反驳。

## 7. 本评估的局限
- Phase 0.6 的 0.994 是内部结果,未经外部复核;venue(b) 全押其统计稳健性。
- 部分来源为预印本(arXiv);RLVR"sharpening vs expanding"的**幅度**有争议(arXiv:2506.14245 vs 2504.13837),但"不能超出 support"无争议——这正是本项目的承重结论。
- arXiv:2511.18213(*Typing Reinvented*)数字无法核实,未采用。

## 引用(load-bearing,已核实)
Levine 1805.00909 · Peters&Schaal ICML2007 · AWR 1910.00177 · Yue NeurIPS2025 2504.13837 · TTRL 2504.16084 · TENT 2006.10726 · AdaBN 1603.04779 · MEMO 2110.09506 · SUTA 2203.14222 · MBR-ASR 2510.19471 · N-best T5 2303.00456 · emg2qwerty 2410.20081 · SplashNet 2506.12356 · EMGBench 2410.23625 · EMG-UP 2509.21589 · emg2pose 2412.02725 · Meta neuromotor Nature 2025 s41586-025-09255-w · NeurIPS2026 E&D CfP · ICBINB 2025 · Deep RL that Matters 1709.06560 · Are GANs Equal 1711.10337 · ImageNet Generalize 1902.10811 · Taskonomy CVPR2018.

*AI 辅助研究披露:本评估由多智能体 deep-research 流程(3 路并行文献检索+对抗式综合)生成,引用经独立核实,不确定项已标注。*
