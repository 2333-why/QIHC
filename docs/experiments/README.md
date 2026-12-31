# 实验总索引

2026-11-15 [E005-1.15 规模退化和控制干预实验](E005_posttraining/E005-1.15_record.md)已准备，四卡、9组×780题，服务器待运行。

2026-11-15 准备[E005-1.14 四卡建模与控制后训练](E005_posttraining/E005-1.14_record.md)。CPU准备、四卡并行训练和推理、CPU评分，计划12组×780题。服务器待启动。

2026-11-14：准备[E005-1.13：p-bit建模/控制后训练单独及组合比较](E005_posttraining/E005-1.13_record.md)，3×3对照、每组780题；本地验证完成，服务器训练与效果待返回。[CPU/GPU/续跑](../../experiments/pbit_joint_v1/README.md)。

2026-11-13：新增[E005-1.12：扩充控制数据并直接780题全量](E005_posttraining/E005-1.12_record.md)，90训练题×16状态上限1440对，七组5460条评测；独立结果目录，服务器结果待返回。

汇报用精简表格版：[QIHC 核心实验结果汇报（2026-11-03）](CORE_RESULTS_BRIEF_20261103.md)，汇集正式基准、反馈对比、成本、失败与结论边界。

最新实验：[E004_2.1 公开数据主动反馈](E004_feedback/E004_2.1_plan.md)；代码已交付，NLCO900题＋CP-Bench10题，主测480、规模300、7组主对照，最多26060调用；四卡、第二模型关闭、服务器未运行。

自 2026-10-28 起按“大实验类型 → 类型内迭代”归档，替代每轮建立日期目录的旧方式。
设置、代码、预算、运行记录、失败、结果和结论均按 [记录模板](TEMPLATE.md) 保存。

已核实的核心正式结果统一汇总至 [核心正式实验结论汇编](CORE_EXPERIMENT_RESULTS.md)，每项按“实验目的、实验设置、实验结果、结果分析”记录，后续结果持续追加。各大实验目录继续保存详细证据。

## 编号约定

- 大实验按类型编号：E001、E002、E003……。
- 当前 prompt、建模接口、分步建模和语义纠错统一归入 **E001（prompt）**。
- 迭代从 **E001-1.1** 开始，依次为 **E001-1.2、E001-1.3**；同类改动不增加大实验号。
- 不同类型的新实验使用新的大实验号；E002 已分配给共享 LLM 建模的求解器比较，首轮为 **E002-1.1**。
- 同类迭代直接保存到大实验目录的 `E001-1.4_record.md` 等文件，不新建日期/版本文档目录。同配置续跑和新结果快照沿用原迭代号，保留旧证据。
- 文档编号与历史代码版本、run-id 建立映射；归档不重命名正在运行的入口、工作树和服务器结果。

## 大实验

| 大实验 | 主题 | 已登记迭代 | 记录 |
|---|---|---|---|
| E001 | prompt：自然语言建模提示、接口、分步组装与语义纠错 | E001-1.1、E001-1.2、E001-1.3 | [大实验索引](E001_prompt/README.md) |
| E002 | 冻结相同 LLM 模型后的求解器能力比较 | E002-1.1 | [大实验索引](E002_solver_comparison/README.md) |
| E003 | 独立公开基准：标准模型与冻结 LLM 模型双轨求解器比较 | E003-1.1 | [大实验索引](E003_public_solvers/README.md) |
| E004 | 反馈机制：温度、条件钳制、惩罚响应、语义分歧与自适应组合 | E004-1.1（部分结果执行问题已定位）；E004-1.2（18 题筛查 72/72 完成，未显示反馈 p-bit 额外收益）；E004-1.3（主动语义反例设计）；E004-1.4（108/108 处理终结，建模无完整修复；图机制覆盖不足，交叉缓存误标已恢复）；E004-1.5（服务器依赖导入失败）；E004-1.6（36/36 完成并复核；P/X/M 各修复同一道 MVC，未显示 p-bit 独有优势） | [大实验索引](E004_feedback/README.md) |

历史日期目录仅保留 Markdown 旧链接入口；完整记录和证据已经统一迁入 `E001_prompt/`。历史失败和未完成状态保持原证据口径，不因归档变成已完成。

2026-10-28：E001-1.2 已归档完整部分结果包并完成逐题复算，进度仍为 134/1500；见 [快照 002 分析](E001_prompt/E001-1.2_analysis_20261028_archive_002.md)。

2026-10-31：E003-1.1 canonical 轨道完成 94500/94500，LLM 求解轨道尚为 0/94500；已归档原包并逐条复算，见 [结果分析](E003_public_solvers/E003-1.1_analysis_20261031.md)。

2026-11-01：E003-1.1 双轨 189000/189000 已全部完成，结果经复核并补充至核心结论；见 [完整双轨分析](E003_public_solvers/E003-1.1_analysis_20261101.md)。

最新重启迭代：[E004_2.2](E004_feedback/E004_2.2_record.md)，统一格式规范化、来源项预算与开发门槛；保留E004_2.1证据。

2026-11-07：新增 [E005 后训练](E005_posttraining/README.md)，[E005-1.1 方案](E005_posttraining/E005-1.1_plan.md)已制定；独立分支codex/e005-posttraining，未启动训练，不改变E004反馈实验。

2026-11-07：[E005-1.2](E005_posttraining/E005-1.2_plan.md)替代未执行的E005-1.1，删除Metropolis-DPO，加入近期后训练方法对照；仅方案修订，反馈实验不变。

2026-11-07：[E005-1.3 P-VCD方法方案](E005_posttraining/E005-1.3_plan.md)结合p-bit主动反例、验证门控与结构化蒸馏；仅设计，尚无实验结果。

2026-11-07：[E005-1.4](E005_posttraining/E005-1.4_record.md)在独立分支实现四组后训练，与E004_2.2主测480题同题比较，尚无服务器训练结果。

[E005-1.5 反例来源 CPU 诊断](E005_posttraining/E005-1.5_record.md)已归档，覆盖 NLCO 验证划分的受控模型错误。
[E005-1.6](E005_posttraining/E005-1.6_plan.md) 计划用 p-bit 采样轨迹训练能量修订策略，尚未运行。
[E005-1.7](E005_posttraining/E005-1.7_record.md)合并八组，沿用 E004 独立题目与种子规模。

[E005-1.8](E005_posttraining/E005-1.8_record.md) 基于两包结果设计选择性反馈与双向能量偏好。

[E004_2.3](E004_feedback/E004_2.3_execution.md) 与 [E005-1.8](E005_posttraining/E005-1.8_execution.md)双作业已准备，沿用公开910题比较。

2026-11-12：E005-1.8后训练五组汇总日志返回，10900条评价计数齐全，逐题与训练信号审计待原始包。见[结果分析](E005_posttraining/E005-1.8_analysis_20261112_001.md)。

2026-11-12：准备[E005-1.9 P-VCD双向闭环验证](E005_posttraining/E005-1.9_record.md)，六组对照、正式13080条评价，服务器未运行。

2026-11-12后续：E005-1.9 pilot144/144完成，四个新组94次修复均未验证正确，formal被门槛阻止；见[pilot分析](E005_posttraining/E005-1.9_analysis_20261112_pilot_001.md)，待逐轮训练trace诊断。

2026-11-12：新增[E005-1.10](E005_posttraining/E005-1.10_record.md)，相同单种子训练预算的P-VCD/已验证正样本/可解释反馈对照，pilot后单种子screen，服务器未运行。
# E005-1.11 控制求解过程

2026-11-12：新增[E005-1.11](E005_posttraining/E005-1.11_record.md)，分段轨迹控制后训练，固定数学模型、七组对照；实现与本地验证完成，服务器结果待返回。

2026-11-12：[反馈、后训练与传统基线汇总](FEEDBACK_POSTTRAINING_COMPARISON_20261112.md)，按780题等权比较并保留480/300分项、成本、失败及已有基线完成范围。

2026-11-14：[E005-1.10 / E005-1.12汇总结果](E005_posttraining/E005-1.12_analysis_20261114_001.md)返回，两轮预定覆盖完成；建模收益有限、控制器未超过固定降温。汇总证据已归档，逐题审计待返回。

2026-11-15 [E005-1.14完成9360条评测](E005_posttraining/E005-1.14_analysis_20261115_001.md)。

2026-11-16 [E005-1.15](E005_posttraining/E005-1.15_analysis_20261116_001.md)完成7020条评测，规模配对诊断已归档，净损失集中于MIS/MVC。

2026-11-16 [E005-1.16 DCP-Bench Open 外部评测](E005_posttraining/E005-1.16_record.md) 选定 v0.3.0，15 个接入实例中 14 个取得 SCIP 最优证明；两组冻结模型各完成 14 题，均取得 5 个可行解、命中 3 个最优解。

2026-11-16 [E005-1.17 DCP-Bench 大规模外测设计](E005_posttraining/E005-1.17_record.md) 235/235 个优化实例原题参考全部核验，159 题独立报告；四卡代码与续跑命令已就绪，创智正式结果待返回。

2026-11-27 [E005-1.19 双数据集第二阶段](E005_posttraining/E005-1.19_improved_analysis_20261127.md)完成 42,640/42,640 条累计评分。固定降温 p-bit 的最高命中为 NLCO 296/780、DCP-Bench 25/235，DCP 主测 13/159。

2026-11-27 [E005-1.20 DCP 跨模板后训练与反馈](E005_posttraining/E005-1.20_record.md) 已准备四卡实验。DCP 留出 210 题，单列原 159 主测，并复测 NLCO 780 题。正式结果待返回。

2026-11-29 [E005-1.20 结果](E005_posttraining/E005-1.20_analysis_20261129.md) 已完成 9,600/9,600 条评分。DCP 留出 210 题，主测 159 题；NLCO 780 题。混合建模加新反馈未超过旧最佳。

2026-11-29 [E005-1.21 题面见证判别与 p-bit 副本交换](E005_posttraining/E005-1.21_record.md) 完成本地验证。复用 NLCO 780、DCP 留出 210（含 159 主测），四卡正式评分待返回。

2026-12-18 [E005-1.31 反馈复核](E005_posttraining/E005-1.31_record.md) 与 [E005-1.32 搜索控制](E005_posttraining/E005-1.32_record.md) 完成既有 990 题的探索性回放。[联合分析](E005_posttraining/E005-1.32_analysis_20261218.md)

2026-12-18 [E005-1.33](E005_posttraining/E005-1.33_record.md)、[E005-1.34](E005_posttraining/E005-1.34_record.md)、[E005-1.35](E005_posttraining/E005-1.35_record.md) 的反馈、搜索与联合消融已通过创智 CPU 验证，在公共科研项目合并提交，正式结果待返回。

2026-12-18 21:34:18（北京时间）　[E005-1.33](E005_posttraining/E005-1.33_record.md)、[E005-1.34](E005_posttraining/E005-1.34_record.md)、[E005-1.35](E005_posttraining/E005-1.35_record.md) 已成功完成 990 题并核对报告。真实反馈与两对照持平，大模型选对未稳定超过固定修复。[联合分析和逐题核查](E005_posttraining/E005-1.35_analysis_20261218.md)

[E005-1.36](E005_posttraining/E005-1.36_record.md)、[E005-1.37](E005_posttraining/E005-1.37_record.md) 在公共科研项目合并提交 `why-witness-lns-136-137-1219`。1×H100，请求 4，平台分配 NORMAL（20）。2026-12-19 00:14（北京时间）　调度器起初报告资源不足，00:14:16 分配节点 qb-prod-gpu024，00:14:34 启动 PyTorch 容器，00:14:57 回查 RUNNING。正式指标待返回。

2026-12-22　[E005-1.36](E005_posttraining/E005-1.36_record.md)、[E005-1.37](E005_posttraining/E005-1.37_record.md) 已成功完成并核验 990/990 题。真实分歧反馈未稳定优于题面比较。NLCO 大模型选块显著低于固定局部修复，同池选块未显示独立增益。[联合分析](E005_posttraining/E005-1.37_analysis_20261222.md)

[E005-1.38](E005_posttraining/E005-1.38_record.md) 和 [E005-1.39](E005_posttraining/E005-1.39_record.md) 在公共科研项目合并提交 `why-feedback-route-138-139-1222`。1×H100，申请 4，平台分配 NORMAL（20）。2026-12-22 18:43（北京时间）　18:43:12 获分配节点 qb-prod-gpu433，18:43:22 启动 PyTorch 容器，回查 RUNNING。开发集策略筛选通过，正式结果待返回。

2026-12-22　[E005-1.40](E005_posttraining/E005-1.40_record.md)、[E005-1.41](E005_posttraining/E005-1.41_record.md) 分别在公共科研项目提交，各 1×H100。两项均申请 4、实际 NORMAL（20）。2026-12-22 19:04（北京时间）E005-1.40 回查 QUEUING，调度事件提示暂无满足资源要求的节点，保留原排队位置。正式指标待返回。 2026-12-22 19:04（北京时间）E005-1.41 回查 QUEUING，调度事件提示暂无满足资源要求的节点，保留原排队位置。正式指标待返回。

2026-12-23　E005-1.38 至 E005-1.41 均完成 990/990 题并核验。反馈未稳定胜过错配，五选一控制损失明显，试跑统计有弱信号，轮换仍更高。[分析](E005_posttraining/E005-1.41_analysis_20261223.md)

2026-12-23　[E005-1.30 后训练](E005_posttraining/E005-1.30_record.md) 补录完成。[E005-1.42](E005_posttraining/E005-1.42_record.md)、[E005-1.43](E005_posttraining/E005-1.43_record.md)、[E005-1.44](E005_posttraining/E005-1.44_record.md)、[E005-1.45](E005_posttraining/E005-1.45_record.md) 均于 10:13 前成功结束，分别核验 990/990 题。145 的同日程对照只落后模型 3 次，尚未确认反馈或控制独立有效。[联合分析](E005_posttraining/E005-1.45_analysis_20261223.md) · [正式验证方案草案](E005_posttraining/E005_formal_plan_20261223.md)

2026-12-23　[E005-1.46 后训练主比较](E005_posttraining/E005-1.46_record.md)、[E005-1.47 推理反馈消融](E005_posttraining/E005-1.47_record.md)、[E005-1.48 搜索控制消融](E005_posttraining/E005-1.48_record.md)、[E005-1.49 跨模板、跨规模模型与系统迁移](E005_posttraining/E005-1.49_record.md) 确认及迁移实验。前三项共用六类 1200 道新生成题，另用 180 道改写模板新题、139 张 MUTAG 图和 4B 对照。CPU 已核验 1519 道参考，146–148 已提交公共科研项目，149 在准备第二模型，分数待返回。

2026-12-23 19:28（北京时间）E005-1.46 至 E005-1.49 四项创智作业均已回查 RUNNING。公共科研项目共 5×H100，最高申请 4，实际 NORMAL（20）。1519 道题 SCIP 和 CP-SAT 最优值全部一致。[输入与评测核验](E005_posttraining/E005-1.49_validation_20261223.md)。模型指标待返回。

2026-12-25　E005-1.46 至 E005-1.49 已恢复全部评分报告。原 GPU 作业在汇总阶段 FAILED，CPU 核验后完成前三项各 1200/1200 题、迁移 319/319 题。当前建模器超过 SFT，未超过等权组的显著性门槛。真实试跑信息优于隐藏和错配，未胜过同日程规则。[四项报告与分析](E005_posttraining/E005-1.49_analysis_20261225.md)

2026-12-26　[E005-1.50 p-bit 更新顺序](E005_posttraining/E005-1.50_record.md)、[E005-1.51 可行性反馈与温度](E005_posttraining/E005-1.51_record.md)、[E005-1.52 热浴副本交换](E005_posttraining/E005-1.52_record.md)、[E005-1.53 零样本控制 p-bit 仿真](E005_posttraining/E005-1.53_record.md)、[E005-1.54 训练模型选择采样策略](E005_posttraining/E005-1.54_record.md) 准备完成。创智登录待授权，平台任务和成绩待返回。

2026-12-28　[E005-1.55 推理结构反馈](E005_posttraining/E005-1.55_record.md) 与 [E005-1.56 去重与搜索控制](E005_posttraining/E005-1.56_record.md) 开始准备。复用原始预测，结果待返回。

2026-12-28　[E005-1.55](E005_posttraining/E005-1.55_record.md) 和 [E005-1.56](E005_posttraining/E005-1.56_record.md) 回放完成。912 题两项主比较分别提高 8.41 和 2.12 个百分点。[配对分析](E005_posttraining/E005-1.56_analysis_20261228.md)。[E005-1.57](E005_posttraining/E005-1.57_record.md) 交叉消融与 [E005-1.58](E005_posttraining/E005-1.58_record.md) 条件更新准备中。

2026-12-28　[E005-1.57](E005_posttraining/E005-1.57_record.md) 与 [E005-1.58](E005_posttraining/E005-1.58_record.md) 完成，主比较分别 +4.68 与 +6.32 个百分点。[分析](E005_posttraining/E005-1.58_analysis_20261228.md)。[E005-1.59](E005_posttraining/E005-1.59_record.md) 全因子对照开始准备。

2026-12-28　[E005-1.59](E005_posttraining/E005-1.59_record.md) 1519 题完成。[三因素分析](E005_posttraining/E005-1.59_analysis_20261228.md)。[E005-1.60](E005_posttraining/E005-1.60_record.md) 准备公开题回放。

2026-12-28　[E005-1.60](E005_posttraining/E005-1.60_record.md) 公开 NLCO 回放 780 题完成，[三项消融](E005_posttraining/E005-1.60_analysis_20261228.md)。[E005-1.61](E005_posttraining/E005-1.61_record.md) 关系极性和 [E005-1.62](E005_posttraining/E005-1.62_record.md) 块热浴准备中。

2026-12-28　[E005-1.61](E005_posttraining/E005-1.61_record.md)、[E005-1.62](E005_posttraining/E005-1.62_record.md) 完成，[分析](E005_posttraining/E005-1.62_analysis_20261228.md)。[E005-1.63](E005_posttraining/E005-1.63_record.md) 完整策略准备中。

2026-12-28　[E005-1.63](E005_posttraining/E005-1.63_record.md) 完整策略与同温消融开始准备。

2026-12-28　[E005-1.63](E005_posttraining/E005-1.63_record.md) 完成，[三因素结果](E005_posttraining/E005-1.63_analysis_20261228.md)。[E005-1.64](E005_posttraining/E005-1.64_record.md) 条件读出准备中。

2026-12-28　[E005-1.64](E005_posttraining/E005-1.64_record.md) 完成，2299/2299。[条件读出与三因素消融](E005_posttraining/E005-1.64_analysis_20261228.md)。

2026-12-28　[E005-1.65](E005_posttraining/E005-1.65_record.md) 准备中，固定条件读出后改变链的状态转移。

2026-12-29　[E005-1.65](E005_posttraining/E005-1.65_record.md) 已完成，2299/2299。[固定读出的四种转移对照](E005_posttraining/E005-1.65_analysis_20261229.md)。

2026-12-29　[E005-1.66](E005_posttraining/E005-1.66_record.md) 同宽同步更新的位置干预准备中。

2026-12-29　[E005-1.66](E005_posttraining/E005-1.66_record.md) 已完成。[同宽位置置换](E005_posttraining/E005-1.66_analysis_20261229.md)。

2026-12-29　[E005-1.67](E005_posttraining/E005-1.67_record.md) 分阶段交叉对照和多边界修复准备中。

2026-12-29　[E005-1.67](E005_posttraining/E005-1.67_record.md) 完成。[采样和修复交叉分析](E005_posttraining/E005-1.67_analysis_20261229.md)。

2026-12-29　[E005-1.68](E005_posttraining/E005-1.68_record.md) 新的 MSRC_21 图集求解器验证准备中。

2026-12-29　[E005-1.68](E005_posttraining/E005-1.68_record.md) 完成。[新图前缀对照及全部 563 个最优性证明情况](E005_posttraining/E005-1.68_analysis_20261229.md)。

2026-12-29　[E005-1.69](E005_posttraining/E005-1.69_record.md) 准备从强启发式和热浴解重组点覆盖。

2026-12-29　[E005-1.69](E005_posttraining/E005-1.69_record.md) 完成。[热浴与最小度候选重组](E005_posttraining/E005-1.69_analysis_20261229.md)。

2026-12-29 07:43　[E005-1.70](E005_posttraining/E005-1.70_record.md) 准备计时，另测额外 9 步的采样对照。

2026-12-29 07:39 复核　[E005-1.50](E005_posttraining/E005-1.50_record.md) 至 [E005-1.54](E005_posttraining/E005-1.54_record.md) 原运行窗口已结束，未提交，无正式分数。保留预检结果。

2026-12-29 07:55　[E005-1.70](E005_posttraining/E005-1.70_record.md) 已完成 1,350 道可联合更新题的四分支计时和 1,692 道主评测的公式核查。[条件读出、延长采样及原题迁移](E005_posttraining/E005-1.70_analysis_20261229.md)

2026-12-29 11:27　[E005-1.71 Qwen3-32B 主实验](E005_posttraining/E005-1.71_record.md)、[E005-1.72 Llama-3.1-8B-Instruct](E005_posttraining/E005-1.72_record.md)、[E005-1.73 Qwen2.5-7B-Instruct](E005_posttraining/E005-1.73_record.md)、[E005-1.74 Gemma-3-27B-it](E005_posttraining/E005-1.74_record.md)、[E005-1.75 GLM-4-32B-0414](E005_posttraining/E005-1.75_record.md)、[E005-1.76 Qwen3-4B](E005_posttraining/E005-1.76_record.md) 准备中，432 道新题及 COIL-DEL 72 道拓扑迁移。

2026-12-29 11:39　[E005-1.71](E005_posttraining/E005-1.71_record.md) 至 [E005-1.76](E005_posttraining/E005-1.76_record.md) 已提交公共科研项目五个单卡作业，申请 4、实配 NORMAL（20），等待调度。[E005-1.77](E005_posttraining/E005-1.77_record.md) 登记 Metropolis 和两种输入的 HiGHS 对照。

2026-12-29 11:48　171–176 五个作业均已进入运行。登记 [E005-1.78](E005_posttraining/E005-1.78_record.md) 的 Qwen3-4B 三种子对照，按空闲资源启动。

2026-12-29 11:59　[E005-1.79](E005_posttraining/E005-1.79_record.md) 与 [E005-1.80](E005_posttraining/E005-1.80_record.md) 登记整个 Gset 的条件读出与设温、扩展读出对照。

2026-12-29 12:09　[E005-1.79](E005_posttraining/E005-1.79_analysis_20261229.md) 和 [E005-1.80](E005_posttraining/E005-1.80_analysis_20261229.md) 已完成全部 71 张 Gset 图。创智和本地所有位串、切值和步号一致。

2026-12-29 12:11　[E005-1.81](E005_posttraining/E005-1.81_record.md) 登记最有利块内更新顺序与条件最优读出的历史和新题比较。

2026-12-29 12:17　[E005-1.81 历史组](E005_posttraining/E005-1.81_analysis_20261229.md) 已完成 1913 题，171 新题仍在运行。

2026-12-29 12:18　[E005-1.82](E005_posttraining/E005-1.82_record.md) 准备覆盖优先的成块更新对照，在 180 的 71 张图上探索。

2026-12-29 12:22　[E005-1.82](E005_posttraining/E005-1.82_analysis_20261229.md) 完成，71 图两机一致，严格配平块宽的比较为 355 胜 0 负。

2026-12-29 12:24　[E005-1.83](E005_posttraining/E005-1.83_record.md) 和 [E005-1.84](E005_posttraining/E005-1.84_record.md) 登记 Biq Mac 178 图上 37 轮与 400 轮两种预算迁移检验。

2026-12-29 12:29　[E005-1.83](E005_posttraining/E005-1.83_analysis_20261229.md) 与 [E005-1.84](E005_posttraining/E005-1.84_analysis_20261229.md) 两种预算均完成 178/178 图，冻结决策和报告在两主机一致。

- 2026-12-29 12:33　[E005-1.85](E005_posttraining/E005-1.85_record.md) 检验最长等待优先能否迁移到生成的约束程序，锁定新题六个配对检验及三组历史回放，待运行。

- 2026-12-29 12:38　[E005-1.85 历史回放](E005_posttraining/E005-1.85_analysis_20261229.md) 完成 1913 题图，等待优先减少遗漏，完整调度在合成题提高 2.13 点，在 NLCO 变化 −0.28 点。前瞻组待返回。

- 2026-12-29 12:41　[186](E005_posttraining/E005-1.86_record.md)、[187](E005_posttraining/E005-1.87_record.md)、[188](E005_posttraining/E005-1.88_record.md) 登记 [GraphArena hard 300 题共同方案](E005_posttraining/E005-1.86_protocol_20261229.md)，核心对照、两种零样本迁移与缺行反馈实验待执行。

- 2026-12-29 12:47　[186–188 数据核验](E005_posttraining/E005-1.86_record.md#输入与复核) 确认 300/300 个 GraphArena 难题的最优值。四标签离线预检通过。

- 2026-12-29 12:52　[E005-1.89](E005_posttraining/E005-1.89_record.md) 和 [E005-1.90](E005_posttraining/E005-1.90_record.md) 登记训练证据的穷举可达上界、压缩等价核验与按父题的四来源比较。

- 2026-12-29 12:58　[189](E005_posttraining/E005-1.89_analysis_20261229.md) 与 [190](E005_posttraining/E005-1.90_analysis_20261229.md) 完成。17,845,248 个训练赋值，10,172 条证据均正确。归档教师 5403→530 条保持每个 token 权重，单边探测四来源比较未见显著差异。

- 2026-12-29 13:00　[E005-1.91](E005_posttraining/E005-1.91_record.md) 登记定向见证探测的二乘二同预算比较，训练数据内的方法探索。

- 2026-12-29 13:04　[191 已完成](E005_posttraining/E005-1.91_analysis_20261229.md)。记录每个候选时，34 份真实草稿的热浴覆盖 98.30%，定向热浴 94.25%。指定缺失行无额外优势。

- 2026-12-29 13:05　[E005-1.92 训练侧](E005_posttraining/E005-1.92_record.md)与 [E005-1.93 SFT 独立诊断](E005_posttraining/E005-1.93_record.md)锁定，比较最后状态、实际到访与全部已评分候选。

- 2026-12-29 13:10　[171 的 fresh 504/504](E005_posttraining/E005-1.71_analysis_20261229.md)，新题 81.48%，三个完整消融均通过校正。SFT、等权和基座待返回。[181](E005_posttraining/E005-1.81_analysis_20261229.md) 历史与新题回放均已完成，432 新题最终较最优位序 +2.01 点。

- 2026-12-29 13:11　[185 已完成](E005_posttraining/E005-1.85_analysis_20261229.md) 新题 504/504，等待优先在 432 题前缀 +2.93 点，未截宽最终 +0.62 点没有通过校正。同宽最终 +1.70 点。

- 2026-12-29 13:13　[194](E005_posttraining/E005-1.94_record.md) 登记只恢复无歧义变量三元组的格式，不改 171–176 的原始结果。

- 2026-12-29 13:14　[174 首次评测](E005_posttraining/E005-1.74_record.md)已返回。[178](E005_posttraining/E005-1.78_record.md)第一张训练卡已提交。[192](E005_posttraining/E005-1.92_analysis_20261229.md) 完成，193 等 SFT 冻结。

- 2026-12-29 13:17　[194 部分回放](E005_posttraining/E005-1.94_record.md)显示 Gemma 仅修复语法后仍受模型内容限制，[195](E005_posttraining/E005-1.95_record.md)登记同题五模型的通用二元紧凑输出消融。

- 2026-12-29 13:23　[173](E005_posttraining/E005-1.73_analysis_20261229.md)和 [174](E005_posttraining/E005-1.74_analysis_20261229.md)完整评分，[176](E005_posttraining/E005-1.76_record.md)生成中。[194](E005_posttraining/E005-1.94_record.md)已回放 3 标签。[195](E005_posttraining/E005-1.95_record.md)五模型通过 CPU 预检。[196](E005_posttraining/E005-1.96_record.md)登记三种子后训练验证。

2026-12-29 13:32　[E005-1.75](E005_posttraining/E005-1.75_analysis_20261229.md) 原接口 504 份评分完成，适配问题另列。[E005-1.78](E005_posttraining/E005-1.78_record.md) 两个训练种子已提，第三个待提交。[E005-1.96](E005_posttraining/E005-1.96_record.md) 三组教师掩码准备完成。

2026-12-29 13:41　[E005-1.97](E005_posttraining/E005-1.97_record.md) 登记单容量决策读出。[E005-1.98](E005_posttraining/E005-1.98_record.md) 登记 KPLIB 两个规模共 2600 题的外部求解对照。

2026-12-29 13:46　[E005-1.72](E005_posttraining/E005-1.72_analysis_20261229.md) Llama 原格式完成。[E005-1.78](E005_posttraining/E005-1.78_record.md) 三个训练种子已提交。

2026-12-29 13:58　[E005-1.97](E005_posttraining/E005-1.97_analysis_20261229.md) 完成冻结 504 题开发诊断。[E005-1.98](E005_posttraining/E005-1.98_analysis_20261229.md) 完成 R01000 全部 2600 题求解验证。

2026-12-29 13:59　[E005-1.99](E005_posttraining/E005-1.99_record.md) 和 [E005-1.100](E005_posttraining/E005-1.100_record.md) 固定容量价格读出及 2398 道去重外部题。

2026-12-29 14:10　[E005-1.99](E005_posttraining/E005-1.99_analysis_20261229.md) 两个开发组和 [E005-1.100](E005_posttraining/E005-1.100_analysis_20261229.md) 去重后 2398 题均完成。[E005-1.101](E005_posttraining/E005-1.101_record.md) 登记 Llama 同监督后训练。

### 2026-12-29 18:20　新题完整主对照与跨模型核验

[E005-1.71](E005_posttraining/E005-1.71_analysis_20261229.md) 四项主检验完成，完整程序 1056/1296，另有未适配 32B 基座待返回。[E005-1.72](E005_posttraining/E005-1.72_record.md)、[E005-1.73](E005_posttraining/E005-1.73_record.md)、[E005-1.74](E005_posttraining/E005-1.74_record.md)、[E005-1.75](E005_posttraining/E005-1.75_record.md)、[E005-1.76](E005_posttraining/E005-1.76_record.md) 已完成，见[快照 006](E005_posttraining/E005-1.71_summary_20261229_006.json)。[E005-1.78](E005_posttraining/E005-1.78_record.md) 三次训练已结束，CPU 评分中。[E005-1.86](E005_posttraining/E005-1.86_record.md)、[E005-1.87](E005_posttraining/E005-1.87_record.md) 外部题已提交三条，[E005-1.101](E005_posttraining/E005-1.101_record.md) Llama 训练已提交。

### 2026-12-29 18:27　补充直接答题

[E005-1.102](E005_posttraining/E005-1.102_record.md) 复用同一 504 题，8 个检查点按题直接交二元决策。方法与统计已确定，结果待返回。

### 2026-12-29 18:32　直接求解对照

[E005-1.103](E005_posttraining/E005-1.103_record.md) 在真实程序与同一预测程序上运行 CP-SAT、HiGHS、SCIP、模拟退火、并行回火、遗传算法、禁忌搜索及原主方法。已登记，待回放。

### 2026-12-29 18:47　容量分支的两个匹配对照

[E005-1.104](E005_posttraining/E005-1.104_record.md) 复用同一批预测，补充带相同容量策略的遗传与禁忌搜索。[E005-1.105](E005_posttraining/E005-1.105_record.md) 新的 288 题协议已经锁定。结果待返回。

### 2026-12-29 18:59　新题与直接求解

[E005-1.71](E005_posttraining/E005-1.71_summary_20261229_007.json)、[E005-1.77](E005_posttraining/E005-1.77_record.md)、[E005-1.78](E005_posttraining/E005-1.78_analysis_20261229.md)、[E005-1.93](E005_posttraining/E005-1.93_record.md)、[E005-1.94](E005_posttraining/E005-1.94_record.md) 全部完成。[E005-1.103](E005_posttraining/E005-1.103_analysis_20261229.md) 直接给定程序和写出程序都已完成经典求解。[E005-1.104](E005_posttraining/E005-1.104_analysis_20261229.md) 完成 32B 和 4B，Llama 待返回。[E005-1.105](E005_posttraining/E005-1.105_record.md) 已通过 288 题双重精确验证。[E005-1.102](E005_posttraining/E005-1.102_record.md) 已完成三个 32B 标签。[E005-1.106](E005_posttraining/E005-1.106_record.md) 登记两轮直接作答与独立载荷核验。

2026-12-29 19:13　[E005-1.107](E005_posttraining/E005-1.107_record.md) 固定草稿，复用 203 全部纠正解后测八种算法的反馈增益。[E005-1.108](E005_posttraining/E005-1.108_record.md) 在新 288 题解码前确定相同检验，两检查点分别评分。均为 CPU 复核，待运行。

2026-12-29 19:18　[E005-1.107](E005_posttraining/E005-1.107_record.md) 的八个后端全部提高。登记 [E005-1.109](E005_posttraining/E005-1.109_record.md) 与 [E005-1.110](E005_posttraining/E005-1.110_record.md)，分别验证 432 道主问题与预锁定 288 道复验题的选解上下界。现阶段均待计算。

2026-12-29 19:27　[E005-1.109 完成](E005_posttraining/E005-1.109_analysis_20261229.md)，432 组全部给出证书，原程序正确命中范围 321–387，反馈后 415–418。初次超时及等价修复已留档。[E005-1.110](E005_posttraining/E005-1.110_record.md) 等待新组。

2026-12-29 19:42　[E005-1.87](E005_posttraining/E005-1.87_record.md) 与 [E005-1.88](E005_posttraining/E005-1.88_record.md) 的 Gemma 子组评分完成，命中 18/900，未见明确收益。其余标签待回传。[E005-1.102](E005_posttraining/E005-1.102_record.md) 最后一批两个直接作答模型已提交。

2026-12-29 19:51　[E005-1.111](E005_posttraining/E005-1.111_record.md) 回看四格配对结果，检验反馈对结构搜索边际收益的影响，保留四面板共十二项比较。

2026-12-29 19:57　[E005-1.112](E005_posttraining/E005-1.112_record.md) 在各检查点内部比较直接作答与写程序，区分可行和最优，固定外部求解器后逐题分析。

2026-12-29 20:04　[E005-1.104](E005_posttraining/E005-1.104_record.md) 完成三个模型的共享容量分支回放。[E005-1.105](E005_posttraining/E005-1.105_record.md) 已提交 32B。[E005-1.106](E005_posttraining/E005-1.106_analysis_20261229.md) 两轮推导全组完成。[E005-1.111](E005_posttraining/E005-1.111_record.md) 已核对 Qwen3 两个规模。[E005-1.112](E005_posttraining/E005-1.112_record.md) 已核对六个单轮检查点及一个两轮对照。

2026-12-29 20:15　[E005-1.113](E005_posttraining/E005-1.113_record.md) 与 [E005-1.114](E005_posttraining/E005-1.114_record.md) 通过独立全空间枚举核对最优集，统计集合相等和均匀选择命中率。

2026-12-29 20:20　[E005-1.113 全空间核验](E005_posttraining/E005-1.113_analysis_20261229.md) 已完成全部 432 题，正确处理并列选择的最优集合由 293 份增至 413 份。E005-1.114 等待前置结果。

2026-12-29　[E005-1.115](E005_posttraining/E005-1.115_record.md) 登记同一检查点直接作答、两轮推导与程序求解的 token 比较，复用封存预测，CPU 复核中。

2026-12-29　[E005-1.116](E005_posttraining/E005-1.116_record.md) 增补近等总 token 的两轮直接解答对照，锁定第一轮 662 个新 token、末轮 256 个。

2026-12-29　[E005-1.86](E005_posttraining/E005-1.86_record.md) 与 [E005-1.111](E005_posttraining/E005-1.111_record.md) 完整返回。[E005-1.88](E005_posttraining/E005-1.88_record.md) 3/4，[E005-1.101](E005_posttraining/E005-1.101_record.md) 2/3。[E005-1.115](E005_posttraining/E005-1.115_record.md) 432 题 token 比较、逐轮核对和 19 个训练阶段返回。新增 288 题另计。

2026-12-29　[E005-1.102](E005_posttraining/E005-1.102_record.md) 八个检查点 4032 份单轮答案齐备，[E005-1.106](E005_posttraining/E005-1.106_record.md) 独立审计通过，[E005-1.112](E005_posttraining/E005-1.112_record.md) 九条件比较完成。[E005-1.116](E005_posttraining/E005-1.116_record.md) 在公共科研项目 H200 上运行中。

2026-12-29　[E005-1.117](E005_posttraining/E005-1.117_record.md) 登记单次推理先答再改，研究去掉笔记重读后的 token 与命中差。

2026-12-29　[E005-1.118](E005_posttraining/E005-1.118_record.md) 用 1200 题历史记录分离程序生成与控制器用量，CPU 核查中。

2026-12-29　[E005-1.105](E005_posttraining/E005-1.105_record.md) 2×288 程序、[E005-1.108](E005_posttraining/E005-1.108_record.md) 八种求解器、[E005-1.110](E005_posttraining/E005-1.110_record.md) 证书和 [E005-1.114](E005_posttraining/E005-1.114_record.md) 枚举全部完成。[E005-1.115](E005_posttraining/E005-1.115_record.md) 新题长度、[E005-1.116](E005_posttraining/E005-1.116_record.md) 近等预算直接推理和 [E005-1.118](E005_posttraining/E005-1.118_record.md) 1200 题搜索控制成本全部核查通过。[E005-1.117](E005_posttraining/E005-1.117_record.md) 及 [E005-1.95](E005_posttraining/E005-1.95_record.md) 的两个模型正在运行。

- [E005-1.119](E005_posttraining/E005-1.119_record.md)　32B 历史训练序列长度复核，已登记，结果待返回。

- [E005-1.119](E005_posttraining/E005-1.119_record.md)　32B 训练日程复核完毕，1,350 步日志。完整路径 900 步，学生 2,198,335 个位置、冻结参考另 1,105,800。[分析](E005_posttraining/E005-1.119_analysis.md)

- [E005-1.101](E005_posttraining/E005-1.101_record.md)　Llama-3.1-8B 三个训练检查点 3×504 题全部完成。New 上 SFT 740、等权 718、继续训练 691/1296。去反馈和局部两项校正显著。[分析](E005_posttraining/E005-1.101_analysis.md)

- [E005-1.120](E005_posttraining/E005-1.120_record.md)　输入与输出权重、二轮读入折扣、每次命中成本和紧凑接口用量。已登记。

- [E005-1.120](E005_posttraining/E005-1.120_record.md) 已完成未适配 32B 三种回答方式的权重敏感性，单轮修订和紧凑格式待封存。另 [E005-1.96](E005_posttraining/E005-1.96_record.md) 本晚仅数据预检，未提交 GPU。

- [E005-1.121](E005_posttraining/E005-1.121_record.md) 未适配 Qwen3-32B 在预定分层题组上复验紧凑二元表示，已登记。

- [E005-1.95](E005_posttraining/E005-1.95_record.md) 与 [E005-1.120](E005_posttraining/E005-1.120_record.md) 已完成两种未适配小模型各 504 题的格式与长度配对。New 总量分别下降 69.97%、65.77%，引导命中增加 7.79、11.50 点。Llama 仍在执行。[E005-1.121](E005_posttraining/E005-1.121_record.md) 已启动 32B 分层复验。

- [E005-1.86](E005_posttraining/E005-1.86_analysis.md)、[E005-1.87](E005_posttraining/E005-1.87_analysis.md)、[E005-1.88](E005_posttraining/E005-1.88_analysis.md) 全 4×300 份完成。32B 的反馈与引导提升分别为 26.22、4.56 点。两个适配检查点距离规则优于关系投票。[最终快照](E005_posttraining/E005-1.86_summary_20261229_003.json)

- [E005-1.117](E005_posttraining/E005-1.117_record.md)　单轮修订 432 题已完成。22/432，输出 732,322。程序加引导和 HiGHS 命中分别增加 34.34 与 46.30 点。输出节省 45.11%，总量节省区间含零。[分析](E005_posttraining/E005-1.117_analysis.md)

2026-12-29 22:49　[E005-1.122](E005_posttraining/E005-1.122_record.md) 在原始执行记录上复核每命中一个原题最优解所需的推理 token。CPU 准备中。

2026-12-29 22:52　[E005-1.122](E005_posttraining/E005-1.122_record.md) 全部 18 份报告核对完成。[逐项分析](E005_posttraining/E005-1.122_analysis.md)。同一继续训练检查点下，反馈引导较原稿局部的每次命中用量下降 40.81% 至 45.30%，每次生成总量不变。

2026-12-29 23:12　[E005-1.121](E005_posttraining/E005-1.121_record.md) 事先登记主组 144 题完成，[诊断](E005_posttraining/E005-1.121_analysis.md) 复核 576 条结构记录。紧凑格式在未适配 32B 上节省总量但降低命中率。

2026-12-29 23:21　晚间 GPU 窗口已关闭。[E005-1.95](E005_posttraining/E005-1.95_record.md) 完成 4B、7B 各 504 题，Llama 480/504 未封存，另外两项未启动。[E005-1.121](E005_posttraining/E005-1.121_record.md) A 144/144 完成，B 96、C 48 条保留，扩展组不评分。[E005-1.120](E005_posttraining/E005-1.120_record.md) 单列截止时存储和失败范围，完成 [双向核对和用量分析](E005_posttraining/E005-1.120_analysis.md)。

2026-12-29 23:25　[E005-1.95](E005_posttraining/E005-1.95_record.md) 和 [E005-1.121](E005_posttraining/E005-1.121_record.md) 只准备同配置续跑，校验截至 23:20 的原始批次。没有新的 GPU 提交。

2026-12-29 23:29　[续跑检查清单](E005_posttraining/E005-1.95_resume_20261229_001.json) 在独立目录两次一致。[E005-1.95](E005_posttraining/E005-1.95_record.md) 剩余 24 题，[E005-1.121](E005_posttraining/E005-1.121_record.md) B、C 剩余 48 和 96 题。仅完成 CPU 预检，未续跑 GPU，原始成绩和时限不变。

2026-12-29 23:33　[E005-1.115 同模型 token](E005_posttraining/E005-1.115_analysis.md)、[E005-1.116 相近用量](E005_posttraining/E005-1.116_analysis.md)、[E005-1.118 在线控制器](E005_posttraining/E005-1.118_analysis.md) 已核验。单次生成、训练用量、每次命中用量和存储清点各自单列。62 项相关测试本机与服务器全部通过。

2026-12-30 06:36　[E005-1.95](E005_posttraining/E005-1.95_record.md) 与 [E005-1.121](E005_posttraining/E005-1.121_record.md) 补齐原始批次，已提交 3 个独立 H200 作业至公共科研项目，平台回查 NORMAL（20）。

2026-12-30 06:38　[E005-1.123](E005_posttraining/E005-1.123_record.md) 登记反馈时机对照，保持原始预算和种子，测量先搜索再重排的上界。属于对既有实验的机制分析。

2026-12-30 06:44　[E005-1.124](E005_posttraining/E005-1.124_record.md) 登记等更新步数的原题重放对照。32B 复用旧适配器，4B 从三个相同桥接检查点逐步替换变体。

2026-12-30 06:54　[E005-1.125](E005_posttraining/E005-1.125_record.md) 登记同图改问的机制复验。从未参与旧题的关系图中按来源、规模分层，四个请求共享图与随机流。题单待预检，尚未生成。

2026-12-30 06:59　[E005-1.123 机制复核](E005_posttraining/E005-1.123_analysis.md) 全六检查点完成。32B 局部轨迹覆盖 772 次，完整方法命中 1056 次。[E005-1.124](E005_posttraining/E005-1.124_record.md) 与 [E005-1.125](E005_posttraining/E005-1.125_record.md) 均已提交公共科研项目，申请 4，回查 NORMAL（20）。[E005-1.95](E005_posttraining/E005-1.95_record.md) Llama 已补齐 504 题并评分。

2026-12-30 07:02　[E005-1.126](E005_posttraining/E005-1.126_record.md) 对照原稿、结构修正与原始系数，复核最大割和其他任务的训练增益来自哪些字段。复用已有预测，不提交额外 GPU。

2026-12-30　[E005-1.126](E005_posttraining/E005-1.126_record.md) 10 个检查点共 4320 份程序及 9 个检验核对完成。[分析](E005_posttraining/E005-1.126_analysis.md)给出最大割二次项与修正的逐题对应。

2026-12-30　[E005-1.125](E005_posttraining/E005-1.125_record.md) 已完成 72 图 288 题，四项预定检验均通过。[整图统计与误差来源](E005_posttraining/E005-1.125_analysis.md)。

2026-12-30　[E005-1.127](E005_posttraining/E005-1.127_record.md) 准备中。用 72 张额外图和 12 对新表述检验可行性反馈对任务混淆的作用。

2026-12-30　[E005-1.124](E005_posttraining/E005-1.124_record.md) 全部四组完成，[分析](E005_posttraining/E005-1.124_analysis.md)给出等步数对照。[E005-1.121](E005_posttraining/E005-1.121_record.md) A+B+C 全量扩展完成，[分析](E005_posttraining/E005-1.121_analysis.md)保留 A 为主组。[E005-1.95](E005_posttraining/E005-1.95_record.md) 已完成 Llama 续跑和三模型[分析](E005_posttraining/E005-1.95_analysis.md)，Gemma 与 GLM 紧凑组未运行。

2026-12-30　[E005-1.128](E005_posttraining/E005-1.128_record.md) 准备进行 CPU 回放，单独改变后继状态并复核计费候选。

2026-12-30　[E005-1.128](E005_posttraining/E005-1.128_record.md) 两题单 2160 个搜索位置已完成，原轨迹严格计费指示逐位不变。[条件读出固定时的状态对照](E005_posttraining/E005-1.128_analysis.md)。

2026-12-30　[E005-1.129](E005_posttraining/E005-1.129_record.md) 准备复用 GraphArena 原始带名字的 300 题四份草稿，检验题面变化后覆盖和漏选的分解。

2026-12-30　[E005-1.129](E005_posttraining/E005-1.129_record.md) 原始关系描述四组 1200 份程序已复核，[提前纠错与晚重排](E005_posttraining/E005-1.129_analysis.md)列出逐模型结果。

2026-12-30　[E005-1.127](E005_posttraining/E005-1.127_record.md) 144 份草稿、4 臂共 1,728 个位置全部完成。[可行性核验与选项偏好](E005_posttraining/E005-1.127_analysis.md)显示判断一个方案导致错误改写，后续检验选项对称性。

2026-12-30　[E005-1.130](E005_posttraining/E005-1.130_record.md) 准备新图复核。沿用同一写程序的模型，对齐交换顺序后的两项分数，检查额外问答的可靠性。

2026-12-30　[E005-1.131](E005_posttraining/E005-1.131_record.md) 准备使用已经封存的三套轨迹检查原题最优解在写出程序中的最佳可达分数。

2026-12-30　[E005-1.131](E005_posttraining/E005-1.131_record.md) 三题单 48,960 个位置的分数诊断完成。[原题全部最优解和程序排序](E005_posttraining/E005-1.131_analysis.md)。

2026-12-30　[E005-1.132](E005_posttraining/E005-1.132_record.md) 准备在固定修正读出与修复下检验转移场，New 和 Paired 最大割各 72 题，CPU 回放。

2026-12-30　[E005-1.132](E005_posttraining/E005-1.132_record.md) 两组最大割全部完成，追加 16 个随机流。保留原场时修正读出与修复已取得大部分净增益。[分析](E005_posttraining/E005-1.132_analysis.md)

2026-12-30　[E005-1.133](E005_posttraining/E005-1.133_record.md) 准备核对最大割上全部原稿候选、任意块内顺序和条件最优的可达性。

2026-12-30　[E005-1.133](E005_posttraining/E005-1.133_record.md) 2,736 个位置全部复核。相同原稿随机状态下，修正条件读出超过可看全部排列的原题选择上界。[分析](E005_posttraining/E005-1.133_analysis.md)

2026-12-30　[E005-1.116](E005_posttraining/E005-1.116_record.md) 补充同题双方可行性和[命中分解](E005_posttraining/E005-1.116_analysis.md)。[E005-1.111](E005_posttraining/E005-1.111_record.md) 的 12 项交互检验及 [E005-1.131](E005_posttraining/E005-1.131_record.md) 的 New 全部最优集合已独立复核。

2026-12-30　[E005-1.130](E005_posttraining/E005-1.130_record.md) 两项单卡 H200 均成功，4,320 条回放全部核验。72 张新图，结构 654、当前规则置首 705、双序对齐 660，分母 864。置首的净增集中在开设站点的措辞。[分析](E005_posttraining/E005-1.130_analysis.md)

2026-12-30　[E005-1.134](E005_posttraining/E005-1.134_record.md) 准备中。独立的 72 张图，预先固定相同随机轨迹上修正读出对任意更新顺序的比较，并对照 SFT。结果待返回。

2026-12-30　[E005-1.134](E005_posttraining/E005-1.134_record.md) 完成。新图固定链检验 72 图、144 份程序、2,304 个计分位置。继续训练版修正读出 1,047/1,152，任意顺序上界 1,002，45 胜 0 负。SFT 修正读出 948。[三项预设检验与符号诊断](E005_posttraining/E005-1.134_analysis.md)。

2026-12-31　[E005-1.135](E005_posttraining/E005-1.135_record.md)　相同单核时间下的最大割求解，公开图开发对照，准备中。

2026-12-31　[E005-1.135](E005_posttraining/E005-1.135_record.md) 公开九图 99 次开发对照完成，SCIP 有提前结束，未用于正式结论。[分析](E005_posttraining/E005-1.135_analysis.md)。

2026-12-31　[E005-1.136](E005_posttraining/E005-1.136_record.md)　同一份预测扩大到万点后的固定时限求解，准备中。

2026-12-31　[E005-1.137](E005_posttraining/E005-1.137_record.md)　公开有符号最大割的独立来源复核，准备中。

2026-12-31　[E005-1.136](E005_posttraining/E005-1.136_record.md) 两分片运行中。[E005-1.137](E005_posttraining/E005-1.137_record.md) 全部公开图已校验，待上一批完成后运行。

2026-12-31　[E005-1.138](E005_posttraining/E005-1.138_record.md)　固定随机链，利用两份割的一致边改进读出，准备中。

2026-12-31　[E005-1.136](E005_posttraining/E005-1.136_record.md) 已完成 6,912 次并封存。[分析](E005_posttraining/E005-1.136_analysis.md) 区分通用与专用对照、紧时限和 2 秒结果。[E005-1.137](E005_posttraining/E005-1.137_record.md) 两分片已启动。

2026-12-31　[E005-1.139](E005_posttraining/E005-1.139_record.md)　更大图上计入初解和建图的短时限验证，准备中。

2026-12-31　[E005-1.137](E005_posttraining/E005-1.137_record.md) [公开有符号图分析](E005_posttraining/E005-1.137_analysis.md)　71/71 图，共 1,704 次，已封存并复核。两秒比通用最佳 +4.16 点，比专用最佳 −0.006 点。

2026-12-31　[E005-1.138](E005_posttraining/E005-1.138_record.md) [开发分析](E005_posttraining/E005-1.138_analysis.md)　完成 108 次。两秒定期双侧读出平均 +0.0533 点，集中在少数稀疏图。

2026-12-31　[E005-1.140](E005_posttraining/E005-1.140_record.md)　固定各点正负度数的大图条件补全验证，准备中。

2026-12-31　[E005-1.139](E005_posttraining/E005-1.139_record.md) [分析](E005_posttraining/E005-1.139_analysis.md) 完成。重排 1,024 倍图 1,944 次，主预算含准备 25 ms。对专用三选一 +0.599 点，对含同宽逐点的七选一 −0.267 点。补全优于同链采样 172 次，33 次超过全部按时块内更新顺序的上界。

2026-12-31　[E005-1.141](E005_posttraining/E005-1.141_record.md) 准备中。仅用已封存的 72 份原稿和放大图返回位串，计算原稿全局最优解的真实割值上界。

2026-12-31　[E005-1.141](E005_posttraining/E005-1.141_record.md) [分析](E005_posttraining/E005-1.141_analysis.md) 已完成。144 份整数证书、1,080 个既有位串复核通过。四种放大倍数下，同 11 个模板三次返回都严格高过原稿任一最优解的割值上限。

2026-12-31　[E005-1.140](E005_posttraining/E005-1.140_record.md) [分析](E005_posttraining/E005-1.140_analysis.md) 已完成。32 对 65,536 点图、2,688 次计时。两秒时方格上分块热浴加双侧补全比九种原方法取优高 0.193 点，对普通热浴高 0.360 点，等度重接线后对普通热浴低 0.140 点。

2026-12-31　[E005-1.142](E005_posttraining/E005-1.142_record.md) 准备中。独立生成 32 张同规模方格，把一致边的双侧补全同样交给循环逐点热浴和 Metropolis。

2026-12-31　[E005-1.142](E005_posttraining/E005-1.142_record.md) [分析](E005_posttraining/E005-1.142_analysis.md) 已完成。32 张新图，768 次调用。分块热浴加补全再次胜过循环逐点 Metropolis 原版 0.195 点。两者均配备补全后，循环逐点 Metropolis 高 0.077 点。
