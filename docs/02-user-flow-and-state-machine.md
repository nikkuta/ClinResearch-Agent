# 02. 核心用户流程、状态机与 PRD 交互细则

> 状态：**已对齐（Phase 0 Step 2）**
> 最后更新：2026-12-10
> 定位标准：**最小可商业化产品（Commercial-Grade MVP）**——具备完整状态持久化、异常恢复、HITL 门控、合规护栏与可复现审计交付能力。

---

## 1. 已拍板的核心流程决策

1. **QC-First 流程顺序**：先执行 DICOM 深度脱敏 + 元数据质控 + CSV 患者级对齐，将干净队列画像（有效病例数、层厚/设备分布、缺失项）交给 LLM 生成分析计划与模型推荐，避免对脏数据开空头支票。
2. **交互载体**：`FastAPI`（状态机与任务编排后端） + 极简 Web 工作台（支持模型勾选确认、质控修复卡片、统计图表预览与审计包下载）。
3. **跨批次队列机制（`Cohort 1 : N Batch`）**：支持大队列分批导入（如每批 50 例或指定本地目录），逐批完成脱敏与特征提取缓存；全部批次导入后由研究者**显式触发“合并队列并进入统计”**，统一执行跨批次去重、Batch Effect 检查与全队列统计出图。

---

## 2. 端到端核心用户流程（Commercial-Grade MVP）

```mermaid
stateDiagram-v2
    [*] --> COHORT_INIT: "新建/打开研究队列 (Cohort)"
    COHORT_INIT --> BATCH_INGEST: "导入 DICOM 批次 + 临床 CSV"
    BATCH_INGEST --> QC_AND_ALIGN: "确定性深度脱敏 & 元数据质控 & CSV对齐"

    QC_AND_ALIGN --> QC_RECOVERY: "发现脏数据 / 层厚或设备混杂 / ID不对齐"
    QC_RECOVERY --> QC_AND_ALIGN: "研究者确认剔除/重采样/修复后复检 (HITL-1)"
    QC_AND_ALIGN --> PLAN_AND_MODEL_CONFIRM: "单批质控通过"

    PLAN_AND_MODEL_CONFIRM --> IMAGING_EXEC: "研究者勾选确认开源影像模型与参数 (HITL-2)"
    PLAN_AND_MODEL_CONFIRM --> PLAN_AND_MODEL_CONFIRM: "研究者调整研究意图/模型勾选"

    IMAGING_EXEC --> BATCH_CACHED: "显存隔离串行推理完成，特征落盘缓存"
    BATCH_CACHED --> BATCH_INGEST: "继续导入下一批 (新Batch仅跑新增病例)"
    BATCH_CACHED --> COHORT_MERGE_QC: "显式触发：合并全队列并进入统计"

    COHORT_MERGE_QC --> QC_RECOVERY: "发现跨批次重复PatientID或全局Batch Effect风险"
    COHORT_MERGE_QC --> STAT_AND_PLOT: "全队列校验通过 (患者级防泄露 + 多重校正)"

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
| **`COHORT_INIT`** | 确定性后端 | 创建持久化 `cohort_id`，绑定研究名称、唯一 `imaging_model_version` 锁（防止同一队列前后批次混用不同模型版本）。 | 队列不存在或版本锁冲突时阻止写入。 |
| **`BATCH_INGEST`** | 确定性后端 | 接收本地目录路径或上传压缩包，创建 `batch_id`；记录原始文件校验和（不修改原始 DICOM）。 | 空目录、非 DICOM 文件占比过高时直接报错拦截。 |
| **`QC_AND_ALIGN`** | 确定性工具 | 1. **深度脱敏**：剥离私有标签，过滤 `DERIVED\SECONDARY`（烧录截图/剂量报告）；生成本地不可逆/受控 `pseudo_id` 映射。<br>2. **影像质控**：检查序列完整性、层厚 `SliceThickness`、扫描仪 `Manufacturer`、卷积核 `ConvolutionKernel`。<br>3. **CSV 对齐**：按 `PatientID` 检查影像与临床分组表交集、缺失值与分组样本量。 | 任一项不达标即进入 `QC_RECOVERY`；**质控未通过绝不放行下游**。 |
| **`QC_RECOVERY` (HITL-1)** | LLM + 研究者 | LLM 将结构化质控错误码翻译为临床人话（如“发现 4 例二次截图已自动隔离；12 例层厚为 5mm，与其余 38 例 1mm 存在混杂风险”），给出可选修复动作（剔除 / 重采样 / 分层标记），**必须研究者点选确认**。 | 研究者未确认前，状态机挂起，禁止继续。 |
| **`PLAN_AND_MODEL_CONFIRM` (HITL-2)** | LLM + 研究者 | LLM 结合科研问题与干净队列画像，输出结构化分析计划：<br>1. 从 `Model Registry` 推荐开源影像模型（界面以勾选框展示模型名称、适用范围、预计显存与耗时）；<br>2. 预设统计检验与多重校正方案（如 BH-FDR）。<br>**研究者可增删勾选模型并确认执行**。 | 若 LLM 输出非法 JSON 或推荐不存在的模型，触发 Schema 校验重试/降级报错；若用户提出越界诊断诉求，合规护栏直接拦截并说明边界。 |
| **`IMAGING_EXEC`** | 确定性子进程 | 按研究者勾选的模型列表，**GPU 推理采用独立子进程串行加载→推理→释放显存**（严禁与本地 LLM 同时常驻 `RTX 4060` 8GB 显存）；CPU 特征提取（如 `PyRadiomics`）可多核并行。结果按 `(pseudo_id, model_version, params_hash)` 落盘缓存。 | 单例推理失败记录失败清单并隔离，不中断整批；显存不足时触发安全退出并记录错误码。 |
| **`COHORT_MERGE_QC`** | 确定性工具 | 合并当前 `Cohort` 下所有 `Batch` 的缓存特征：<br>1. **跨批次去重**：拦截同一 `PatientID` 在不同批次重复导入导致的患者级数据泄露；<br>2. **全局 Batch Effect 复检**：跨 500 例整体检查设备/层厚分布差异；<br>3. **特征对齐**：校验所有批次模型版本与参数哈希一致。 | 发现重复患者或严重 Batch Effect 时退回 `QC_RECOVERY` 让研究者确认剔除或分层策略。 |
| **`STAT_AND_PLOT`** | 确定性统计引擎 | 纯确定性计算（`scipy` / `scikit-learn` / `lifelines`）：<br>1. 正态性/方差齐性前置检验 → 自动匹配参数/非参数检验；<br>2. 强制执行多重比较校正（Benjamini-Hochberg FDR）；<br>3. 交叉验证必须按 `PatientID` 分组（GroupKFold），严禁切片/结节级混洗；<br>4. 生成基线 Table 1 与 `300/600 dpi` 期刊级图表（ROC、箱线图等）。 | 样本量不足（如某组 < 5 例）或标签缺失时中止出图并返回明确统计学报错。 |
| **`REPORT_READY`** | LLM + 合规校验器 | LLM 仅基于确定性统计 JSON 生成**客观文字汇总**；发送给前端前经过**数值一致性校验**（正则/结构化比对，确保零数值幻觉）与**非诊断化合规词过滤**。 | 若检测到文本数值与工具输出不一致或含诊断/治疗建议词，拦截并重写。 |
| **`INCREMENTAL_RECOMPUTE`** | LLM + 确定性引擎 | 研究者追问修改条件（如“剔除层厚 > 3mm 的病例重跑统计”或“只看实性结节组”）：LLM 解析为结构化过滤/重算指令 → 经研究者确认后，**直接复用 `IMAGING_EXEC` 特征缓存**，仅重跑 `STAT_AND_PLOT`（秒级响应）。 | 若修改涉及更换影像模型或分割参数，提示无法命中缓存，需退回 `IMAGING_EXEC` 重跑对应模型。 |
| **`CHAT_EXPLAIN` (反迎合轨)** | LLM + 前置事实 | 研究者对统计方法或结果提出质疑（如“为什么不用 t 检验？”、“能不能把未校正 p<0.05 的特征也放进结论？”）：<br>1. **默认只解释、不改结果**：引用确定性前置检验事实（如 Shapiro-Wilk 正态性检验 `p=0.002`、FDR 校正规则）客观回复；<br>2. **强制覆盖协议**：仅当研究者明确下达覆盖指令并勾选“已知晓统计学前提风险并强制指定”后，才重跑 `STAT_AND_PLOT` 并在报告与审计清单中打上 **`[研究者强制指定]`** 不可消除标记。 | 严禁 LLM 为迎合用户质疑而私自篡改检验方法或隐藏校正结果。 |
| **`AUDIT_EXPORT`** | 确定性后端 | 打包导出可复现科研工程包（ZIP）：包含统计结果表（CSV/XLSX）、300/600 dpi 图表、脱敏队列清单、质控剔除日志、`audit_manifest.json`（`llm_model_name`、`prompt_version`、`imaging_model_version`、统计与校正方法、强制覆盖标记）。 | 校验清单完整性，缺项禁止标记为“可复现已归档”。 |

---

## 4. 商业级非功能与合规硬约束（UI/交互层必含）

1. **全局非诊断免责声明**：Web 工作台顶部常驻且导出报告首页固定声明——“本工具仅用于医学影像科研定量分析与统计学辅助，不提供任何临床诊断、良恶性定性或治疗建议；学术结论由研究者自负”。
2. **任务可断点续传**：`IMAGING_EXEC` 跑大批量（如 500 例）时，每个病例完成即落盘持久化；意外中断后重启工作台可从断点继续，不浪费已完成 GPU 推理。
3. **显存与并发保护**：后端调度器全局持有单 GPU 互斥锁（`gpu_mutex`），确保同一时间最多 1 个 GPU 进程（LLM 或影像模型）占用显存。

---

## 5. 已决与待定事项

- **已决**：
  - QC-First 流程顺序、FastAPI + 极简 Web 工作台载体、`Cohort 1:N Batch` 显式合并统计机制、完整状态机与 HITL/反迎合/增量重算/审计导出规则。
- **待定（第 3 步 `docs/03-architecture-and-contracts.md` 拍板）**：
  - Web 前端具体技术栈（如 Streamlit vs FastAPI + 原生轻量 HTML/JS）；
  - `Model Registry` 首批肺结节开源影像模型具体选型；
  - `RTX 4060` 8GB 本地 LLM 选型与轻量 API 备选方案；
  - 确定性工具的 JSON Schema、错误码字典与缓存 Key 规范。
