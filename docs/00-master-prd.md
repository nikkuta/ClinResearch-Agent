# 00. 商业产品总览 PRD（Master PRD）

> 状态：**商业级 PRD 总览（已补齐 RBAC、回退规则、埋点与 M1~M6 分模块详设）**
> 最后更新：2026-12-18
> 关联文档：[01-product-definition.md](./01-product-definition.md) | [02-user-flow-and-state-machine.md](./02-user-flow-and-state-machine.md) | [03-architecture-and-contracts.md](./03-architecture-and-contracts.md) | [04-eval-baseline.md](./04-eval-baseline.md) | [05-metrics-and-rbac.md](./05-metrics-and-rbac.md) | [06-commercial-upgrade-v1.1.md](./06-commercial-upgrade-v1.1.md) | [07-v1.2-research-modeling.md](./07-v1.2-research-modeling.md) | [08-v1.3-mpr-3d-qc-report.md](./08-v1.3-mpr-3d-qc-report.md) | [09-v1.4-14b-evals-and-polish.md](./09-v1.4-14b-evals-and-polish.md) | [10-v1.5-skill-registry-and-extensions.md](./10-v1.5-skill-registry-and-extensions.md) | [11-v1.6-vram-roi-combat-ux.md](./11-v1.6-vram-roi-combat-ux.md) | [12-v1.7-real-imaging-backends.md](./12-v1.7-real-imaging-backends.md)
> 分模块详设：[M1](./modules/m1-cohort-batch.md) | [M2](./modules/m2-qc-desensitize.md) | [M3](./modules/m3-intent-model-dispatch.md) | [M4](./modules/m4-roi-review-refine.md) | [M5](./modules/m5-stats-plot-chat.md) | [M6](./modules/m6-audit-export.md)

---

## 1. 产品定位与商业目标

- **产品定位**：面向临床医生与青年 PI 的科室级**非诊断**医学影像科研 AI Agent 工作台（本地化数据不出科、免接 HIS/PACS、适配单卡 `RTX 4060` 8GB 显存，卡位 1~20 万科室科研预算）。
- **核心商业标准（Commercial-Grade MVP）**：不做“一次性跑通脚本的 Demo”，必须具备**状态持久化与断点续传、跨批次大队列治理、全站内闭环 ROI 修订、方法学反迎合护栏、严格非诊断合规拦截、可复现科研工程包导出**。

---

## 2. 用户角色与核心使用场景（Personas & Scenarios）

| 角色 | 典型画像 | 核心诉求 | 在本产品中的主要操作 |
| :--- | :--- | :--- | :--- |
| **主研究者（青年 PI / 临床医生）** | 胸外科 / 呼吸科 / 影像科医生，有临床科研与发论文需求，不懂复杂 Python/组学脚本 | 快速把杂乱的回顾性 CT + 临床表变成可发表的定量统计结果与 300/600 dpi 图表，且经得起审稿人方法学质疑 | 1. 提出自然语言科研意图<br>2. 审核质控异常与修复方案（HITL-1）<br>3. 勾选开源影像模型（HITL-2）<br>4. 站内审核/修正病灶 ROI<br>5. 追问增量重算 & 在 `chat_explain` 讨论统计方法<br>6. 导出审计溯源包 |
| **科研助理 / 规培生（数据协作者）** | 协助 PI 整理数百例医院导出的 DICOM 与随访/基线 Excel | 大批量数据分批导入、去重、脱敏不泄密，中间中断能断点续传 | 1. 新建研究队列（Cohort）<br>2. 分批导入 DICOM（如每批 50 例）与临床 CSV<br>3. 处理基础缺序列/格式错误并提交 PI 复核 |

---

## 3. 全局信息架构（IA）与 6 大核心模块地图

```mermaid
flowchart LR
    M1["M1: 队列与批次管理中心 (Cohort 1:N Batch)"] --> M2["M2: 深度脱敏与质控中心 (QC-First)"]
    M2 --> M3["M3: 科研意图与模型调度台 (Model Registry HITL)"]
    M3 --> M4["M4: 站内 ROI 审核与修订台 (剔除假阳/单点补漏)"]
    M4 --> M5["M5: 确定性统计、出图与反迎合讨论台 (chat_explain)"]
    M5 --> M6["M6: 可复现审计包导出中心 (audit_manifest)"]
    M5 -.->|"追问修改条件 (命中缓存)"| M5
```

---

## 4. 分模块核心需求与商业级验收标准

### M1. 队列与批次管理中心
- **核心功能**：创建/切换研究队列（`Cohort`）、锁定队列级模型版本与 **Cohort 级临床总表 CSV**（支持随时上传/更新，不强求每批单独拆表）、支持分批导入本地 DICOM 目录（`Batch`）、断点续传与进度查看、显式触发“全队列合并进入统计”。
- **商业级验收**：500 例分 10 批导入时，Batch 2~10 质控通过后**自动复用 Batch 1 锁定的模型管道**（不重复勾选模型），只对新增病例推理，合并时统一对齐全队列。

### M2. 深度脱敏与质控中心（已实现底层工具 `dicom_qc.py`）
- **核心功能**：过滤 `DERIVED\SECONDARY` 二次截图/剂量报告、剥离私有标签与 PII、使用**本地随机生成盐值（严禁硬编码入仓）**生成不可逆 `pseudo_id`、检查跨批次重复患者、检测扫描仪/层厚/卷积核 Batch Effect、与 Cohort 级临床 CSV 对齐（单批仅提示本批命中率，全量完整性校验在 `COHORT_MERGE_QC` 执行）；LLM 将错误码翻译为人话引导研究者确认修复（HITL-1）。
- **商业级验收**：脏数据 100% 拦截，未通过质控绝不放行下游；原始 DICOM 只读不修改；转标准 `.nii.gz` 后默认清理中间脱敏 DICOM 切片以控制 512GB 硬盘占用；PII 绝不进入 LLM 上下文。

### M3. 科研意图与模型调度台
- **核心功能**：LLM 结合干净队列画像拆解科研意图，生成结构化分析计划并从 `Model Registry` 推荐开源影像模型；前端以勾选框展示模型用途、预计显存与耗时，研究者确认后通过全局 `gpu_mutex` 串行子进程执行（HITL-2）。支持已有外部 Mask（`.nii.gz`）跳过分割直接定量。
- **商业级验收**：JSON Schema 校验通过，8GB 显存下 LLM 与影像模型绝不并发 OOM，子进程跑完即释放显存；支持部署级硬开关 `PRIVACY_MODE=LOCAL_ONLY`（医院交付版默认开启，底层物理阻断任何外部 API 请求）。

### M4. 站内病灶 ROI 审核与修订台（HITL-3）
- **核心功能**：
  1. **批量审核与多发结节靶病灶指定**：展示检测模型输出的候选结节缩略图 + 物理指标（体积、最大径、HU 值、肺叶标签）+ 物理异常标红，支持一键勾选保留 / 剔除假阳；针对**单患者多发结节**场景，明确指定“患者-结节映射策略”（默认 **Target/Index Nodule 靶病灶策略**：每例患者由研究者指定 1 个主目标结节，或默认取最大体积结节，防止后续统计违背样本独立性假设）。
  2. **站内单点补漏与微调**：针对漏检或边界偏差病例，在 2D 切片浏览器点击结节中心坐标，CPU 秒级 3D 区域生长生成 Mask，配合阈值/松紧滑块微调；肺叶标签支持下拉修正。
  3. **局部特征重算**：修改某例 ROI 后自动更新 `roi_mask_hash`，仅重算该病例 `PyRadiomics` 特征。
- **商业级验收**：全程站内闭环（无需跳出至 3D Slicer），单点补漏 `< 1 秒` 响应，严禁输出任何良恶性定性或诊疗建议。

### M5. 确定性统计、出图与方法学讨论台
- **核心功能**：
  1. **双模式确定性统计与出图**：
     - **模式 A（描述性定量模式，无 CSV 或无分组列）**：输出全队列结节定量汇总表（体积、最大径、HU、肺叶分布）与分布直方图/箱线图；
     - **模式 B（队列组间对比模式，有 CSV 分组列）**：按患者级靶病灶策略执行正态性/方差齐性前置检验、强制 BH-FDR 多重比较校正、患者级 `GroupKFold` 防泄露交叉验证、生成基线 Table 1 与 `300/600 dpi` 期刊级图表。
  2. **追问增量重算**：医生自然语言调整筛选条件（如“剔除层厚 > 3mm 病例”），100% 复用特征缓存秒级重算统计。
  3. **独立反迎合讨论轨（`chat_explain`）**：医生质疑统计方法时，仅结合前置检验事实解释，严禁顺从篡改；仅在明确确认风险强制覆盖后重算并打 `[研究者强制指定]` 审计标记。
- **商业级验收**：零数值幻觉（文本数值与确定性输出 100% 一致），非诊断化合规词拦截 100%。

### M6. 可复现审计包导出中心
- **核心功能**：一键打包导出 ZIP 科研工程包，包含统计结果表、高清图表、脱敏队列与质控剔除清单、`audit_manifest.json`（记录 `llm_model_name`、`prompt_version`、`imaging_model_version`、`target_nodule_policy`、统计与校正方法、强制覆盖标记、`privacy_mode`）。
- **商业级验收**：所有学术产出可 100% 溯源复现。

---

## 5. Phase 1 商业级 MVP 研发路线图（Roadmap）

| 里程碑 | 目标范围 | 对应核心模块 | 阶段验收标准 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Milestone 1：数据治理与持久化底座** | 工程骨架、契约、`dicom_qc`、SQLite+Parquet 缓存与 `Cohort 1:N Batch` 状态机 | M1 + M2 底层 | 合成 DICOM + 脏数据/跨批次重复单测 100% 通过 | **进行中**（`dicom_qc` 已完成） |
| **Milestone 2：确定性影像与统计流水线** | `Model Registry` 子进程调度、`gpu_mutex`、`roi_refiner`、`PyRadiomics`、`stats_engine` 与 `audit_export` | M3 底层 + M4 底层 + M5 底层 + M6 | 公开 LIDC-IDRI 样本跑通端到端确定性 CLI 闭环 | 待启动 |
| **Milestone 3：Agent 大脑与安全护栏** | `llm_client` (Ollama/DeepSeek)、`planner`、`qc_explainer`、`chat_explain` 反迎合轨、`guardrails` | M2/M3/M5 智能层 | 离线 Evals 跑通反迎合、零数值幻觉与合规拦截 | 待启动 |
| **Milestone 4：商业级 Web 工作台与评测** | FastAPI 接口 + 轻量单页前端（含 2D 切片点选 ROI 交互）+ 五维小模型选型矩阵实测（`04-eval-baseline.md`） | M1~M6 全栈联调 | 本地 `RTX 4060` 8GB 完整端到端演示与评测报告 | 待启动 |
