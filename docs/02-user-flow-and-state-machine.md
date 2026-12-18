# 02. 核心用户流程、状态机与 PRD 交互细则

> 状态：**已对齐（Phase 0 Step 2）**
> 最后更新：2026-12-10
> 定位标准：**最小可商业化产品（Commercial-Grade MVP）**——具备完整状态持久化、异常恢复、HITL 门控、合规护栏与可复现审计交付能力。

---

## 1. 已拍板的核心流程决策

1. **QC-First 流程顺序**：先执行 DICOM 深度脱敏 + 元数据质控 + Cohort 级 CSV 对齐，将干净队列画像（有效病例数、层厚/设备分布、缺失项）交给 LLM 生成分析计划与模型推荐，避免对脏数据开空头支票。
2. **交互载体**：`FastAPI`（状态机与任务编排后端） + 轻量单页 Web 工作台（支持模型勾选确认、质控修复卡片、站内 2D 切片 ROI 审核与单点补漏、统计图表预览与审计包下载）。
3. **跨批次队列机制（`Cohort 1 : N Batch`）与 Cohort 级 CSV**：
   - 临床总表 CSV 挂在 **Cohort 级**（支持随时上传/更新，不要求每批拆表），单批质控仅提示本批命中率，全量完整性校验在 `COHORT_MERGE_QC` 统一执行；
   - Batch 1 经 `PLAN_AND_MODEL_CONFIRM` 锁定模型管道后，Batch 2~N 质控通过**自动复用已锁定模型**直入 `IMAGING_SEG`，无需重复勾选模型。
4. **站内 ROI 审核闭环（M4 / HITL-3）**：将 GPU 影像分割与 CPU 组学提取解耦，中间插入 `ROI_REVIEW_AND_REFINE` 节点，支持假阳剔除、单点补漏微调与多发结节靶病灶（Target/Index Nodule）指定。

---

## 2. 端到端核心用户流程（Commercial-Grade MVP）

```mermaid
stateDiagram-v2
    [*] --> COHORT_INIT: "新建/打开研究队列 (Cohort + 可选总临床CSV)"
    COHORT_INIT --> BATCH_INGEST: "导入 DICOM 批次 (Batch)"
    BATCH_INGEST --> QC_AND_ALIGN: "确定性深度脱敏 & 元数据质控 & Cohort CSV命中检查"

    QC_AND_ALIGN --> QC_RECOVERY: "发现脏数据 / 层厚或设备混杂 / 跨批次重复PatientID"
    QC_RECOVERY --> QC_AND_ALIGN: "研究者确认剔除/重采样/修复后复检 (HITL-1)"
    QC_AND_ALIGN --> PLAN_AND_MODEL_CONFIRM: "Batch 1 质控通过 (尚未锁定模型)"
    QC_AND_ALIGN --> IMAGING_SEG: "Batch 2~N 质控通过 (自动复用Cohort锁定模型)"

    PLAN_AND_MODEL_CONFIRM --> IMAGING_SEG: "研究者勾选确认开源影像模型与参数并锁定 (HITL-2)"
    PLAN_AND_MODEL_CONFIRM --> PLAN_AND_MODEL_CONFIRM: "研究者调整研究意图/模型勾选"

    IMAGING_SEG --> ROI_REVIEW_AND_REFINE: "GPU子进程串行分割完成，生成候选ROI缩略图"
    ROI_REVIEW_AND_REFINE --> FEATURE_EXTRACT: "研究者审核确认: 剔除假阳/单点补漏/指定靶病灶 (HITL-3)"
    ROI_REVIEW_AND_REFINE --> ROI_REVIEW_AND_REFINE: "站内点击种子点3D区域生长/滑块微调"

    FEATURE_EXTRACT --> BATCH_CACHED: "CPU多核PyRadiomics提取完成，按cache_key落盘"
    BATCH_CACHED --> BATCH_INGEST: "继续导入下一批 (新Batch仅跑新增病例)"
    BATCH_CACHED --> COHORT_MERGE_QC: "显式触发：合并全队列并进入统计"

    COHORT_MERGE_QC --> QC_RECOVERY: "发现跨批次重复PatientID / 全局Batch Effect / CSV对齐异常"
    COHORT_MERGE_QC --> STAT_AND_PLOT: "全队列校验通过 (模式A描述性定量 / 模式B组间对比)"

    STAT_AND_PLOT --> REPORT_READY: "生成客观统计表、300/600dpi图表与审计清单"

    REPORT_READY --> INCREMENTAL_RECOMPUTE: "追问修改筛选/分组条件 (HITL确认)"
    INCREMENTAL_RECOMPUTE --> STAT_AND_PLOT: "命中特征缓存，跳过GPU推理直接重算"

    REPORT_READY --> CHAT_EXPLAIN: "医生质疑统计方法/特征/结果"
    CHAT_EXPLAIN --> REPORT_READY: "基于前置检验事实解释，维持原方案 (反迎合)"
    CHAT_EXPLAIN --> STAT_AND_PLOT: "医生明确下达强制覆盖指令并确认风险 (打审计标记)"

    REPORT_READY --> AUDIT_EXPORT: "导出可复现科研工程包"
    AUDIT_EXPORT --> [*]
```

---

## 3. 核心状态与 HITL 门控细则

| 状态节点 | 执行主体 | 核心动作与商业化要求 | 异常/拦截与退出条件 |
| :--- | :--- | :--- | :--- |
| **`COHORT_INIT`** | 确定性后端 | 创建持久化 `cohort_id`，挂载可选 **Cohort 级临床总表 CSV**，初始化模型版本锁（首次确认后锁定）与本地随机脱敏盐值引用。 | 队列不存在或版本锁冲突时阻止写入。 |
| **`BATCH_INGEST`** | 确定性后端 | 接收本地目录路径或上传压缩包，创建 `batch_id`；记录原始文件校验和（原始 DICOM 只读不改）。 | 空目录、非 DICOM 文件占比过高时直接报错拦截。 |
| **`QC_AND_ALIGN`** | 确定性工具 | 1. **深度脱敏**：剥离私有标签，过滤 `DERIVED\SECONDARY`（烧录截图/剂量报告）；用本地随机盐值生成 `pseudo_id`；转 `.nii.gz` 后默认清理中间脱敏 DICOM 释放硬盘。<br>2. **影像质控**：检查序列完整性、`SliceThickness`、`Manufacturer`、`ConvolutionKernel`。<br>3. **Cohort CSV 命中检查**：报告本批命中总表比例（不因总表含未导入患者而报错）。 | 任一项质控不达标即进入 `QC_RECOVERY`；**质控未通过绝不放行下游**。 |
| **`QC_RECOVERY` (HITL-1)** | LLM + 研究者 | LLM 将结构化质控错误码翻译为临床人话，给出可选修复动作（剔除 / 重采样 / 分层标记），**必须研究者点选确认**。 | 研究者未确认前，状态机挂起，禁止继续。 |
| **`PLAN_AND_MODEL_CONFIRM` (HITL-2)** | LLM + 研究者 | 仅在 Batch 1（模型尚未锁定时）触发。LLM 结合科研问题与干净队列画像，输出结构化分析计划与 `Model Registry` 推荐列表；**研究者增删勾选模型并确认锁定**（或选择导入已有外部 Mask 跳过分割）。 | LLM 输出非法 JSON 或推荐不存在的模型时触发校验重试/降级；越界诊断诉求由合规护栏直接拦截。 |
| **`IMAGING_SEG`** | 确定性子进程 | 按锁定的分割模型列表，**GPU 推理采用独立子进程串行加载→推理→释放显存**（严禁与本地 LLM 同时常驻 8GB 显存）；输出候选结节 3D Mask、物理指标与最大截面缩略图。 | 单例推理失败隔离并记录清单，不中断整批；显存不足时安全退出并返回 `ERR_VRAM_OOM`。 |
| **`ROI_REVIEW_AND_REFINE` (HITL-3)** | 研究者 + CPU 工具 | 1. **假阳剔除**：缩略图卡片 + 物理异常标红，一键剔除假阳性候选框；<br>2. **站内单点补漏与微调**：漏检或边界偏离时，在 2D 切片点选结节中心坐标，CPU `SimpleITK` 秒级 3D 区域生长 + 滑块微调；肺叶标签支持下拉修正；<br>3. **多发结节靶病灶策略**：单患者多发结节时指定 1 个主目标结节（或默认最大体积结节），保证后续统计独立性。 | 若某病例无保留 ROI，标记为“未检出-移出统计队列”并写入审计剔除清单；全批无有效 ROI 时阻止进入特征提取。 |
| **`FEATURE_EXTRACT`** | CPU 并行工具 | 对通过审核的 ROI 执行 `PyRadiomics` CPU 多核特征提取，按 `cache_key`（含 `roi_mask_hash`）落盘 Parquet 缓存。后续修改单例 ROI 仅重算该病例特征。 | 掩码与图像几何不一致时返回 `ERR_MASK_IMAGE_GEOMETRY_MISMATCH`。 |
| **`COHORT_MERGE_QC`** | 确定性工具 | 合并当前 `Cohort` 下所有 `Batch` 的缓存特征：<br>1. **跨批次去重**：拦截同一 `PatientID` 在不同批次重复导入；<br>2. **全局 Batch Effect 复检**：跨全队列检查设备/层厚分布差异；<br>3. **全队列 CSV 完整性校验**与模型版本锁一致性核验。 | 发现重复患者或严重 Batch Effect 时退回 `QC_RECOVERY` 让研究者确认剔除或分层策略。 |
| **`STAT_AND_PLOT`** | 确定性统计引擎 | 纯确定性计算（`scipy` / `scikit-learn` / `lifelines`），支持双模式：<br>- **模式 A（无 CSV / 无分组列）**：描述性定量汇总表（体积、最大径、HU、肺叶分布）+ 分布图；<br>- **模式 B（有 CSV 分组列）**：按患者级靶病灶执行正态性/方差齐性前置检验 → 自动匹配参数/非参数检验 → 强制 BH-FDR 多重校正 → 患者级 `GroupKFold` AUC → Table 1 与 `300/600 dpi` 图表。 | 模式 B 下某组样本量 `< 5` 或存在患者级泄露时中止出图并返回明确统计学报错。 |
| **`REPORT_READY`** | LLM + 合规校验器 | LLM 仅基于确定性统计 JSON 生成**客观文字汇总**；发送给前端前经过**数值一致性校验**（确保零数值幻觉）与**非诊断化合规词过滤**。 | 检测到文本数值冲突或含诊断/治疗建议词时拦截并重写。 |
| **`INCREMENTAL_RECOMPUTE`** | LLM + 确定性引擎 | 研究者追问修改条件（如“剔除层厚 > 3mm 病例”）：LLM 解析为结构化过滤指令 → 经研究者确认后，**100% 复用 `FEATURE_EXTRACT` 缓存**，仅重跑 `STAT_AND_PLOT`。 | 若修改涉及更换影像模型，提示无法命中缓存，需解锁并退回 `IMAGING_SEG`。 |
| **`CHAT_EXPLAIN` (反迎合轨)** | LLM + 前置事实 | 研究者质疑统计方法或结果时：<br>1. **默认只解释、不改结果**：引用确定性前置检验事实与 FDR 规则客观回复；<br>2. **强制覆盖协议**：仅当 PI 明确下达覆盖指令并勾选风险确认后，才重跑 `STAT_AND_PLOT` 并在报告与审计清单中打上 **`[研究者强制指定]`** 不可消除标记。 | 严禁 LLM 迎合质疑私自篡改检验方法或隐藏校正结果。 |
| **`AUDIT_EXPORT`** | 确定性后端 | 打包导出可复现科研工程包（ZIP）：统计结果表、高清图表、脱敏队列与质控剔除日志、`audit_manifest.json`（含模型版本、`target_nodule_policy`、校正方法、强制覆盖标记、`privacy_mode`）。 | 校验清单完整性，缺项禁止标记为“可复现已归档”。 |

---

## 4. 商业级非功能与合规硬约束（UI/交互层必含）

1. **全局非诊断免责声明**：Web 工作台顶部常驻且导出报告首页固定声明——“本工具仅用于医学影像科研定量分析与统计学辅助，不提供任何临床诊断、良恶性定性或治疗建议；学术结论由研究者自负”。
2. **数据不出科硬开关（`PRIVACY_MODE=LOCAL_ONLY`）**：医院商业交付版默认开启，代码底层物理阻断任何外部公网 API 请求，前端顶部常驻“纯本地离线模式”徽章。
3. **任务可断点续传与硬盘控制**：`IMAGING_SEG` / `FEATURE_EXTRACT` 按病例落盘持久化，中断重启可断点续传；转 `.nii.gz` 后默认清理中间脱敏 DICOM 切片，适配 512GB 硬盘工作站。
4. **显存与并发保护**：后端调度器全局持有单 GPU 互斥锁（`gpu_mutex`），确保同一时间最多 1 个 GPU 进程占用显存。

---

## 5. 已决与待定事项

- **已决**：
  - QC-First 流程顺序、FastAPI + 极简 Web 工作台载体、`Cohort 1:N Batch` 显式合并统计机制、完整状态机与 HITL/反迎合/增量重算/审计导出规则。
- **待定（第 3 步 `docs/03-architecture-and-contracts.md` 拍板）**：
  - Web 前端具体技术栈（如 Streamlit vs FastAPI + 原生轻量 HTML/JS）；
  - `Model Registry` 首批肺结节开源影像模型具体选型；
  - `RTX 4060` 8GB 本地 LLM 选型与轻量 API 备选方案；
  - 确定性工具的 JSON Schema、错误码字典与缓存 Key 规范。
