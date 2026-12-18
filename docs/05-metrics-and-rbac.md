# 05. 全局规范：角色权限矩阵（RBAC）、跨模块回退规则与埋点指标字典

> 状态：**商业级 PRD 规范（Phase 1 全量基线）**
> 最后更新：2026-12-18
> 关联文档：[00-master-prd.md](./00-master-prd.md) | [02-user-flow-and-state-machine.md](./02-user-flow-and-state-machine.md) | [03-architecture-and-contracts.md](./03-architecture-and-contracts.md)

---

## 1. 角色权限矩阵（RBAC）

本工作台面向科室级本地部署，默认采用轻量级两角色权限模型（通过请求头 `X-User-Role` 或本地会话角色切换，所有写操作与审批动作均在 FastAPI 后端强制校验权限，并落盘至审计日志 `operator_role`）：

- **`PI`（主研究者 / 临床医生）**：拥有全流程执行权、方法学决策权、HITL 审批权与强制覆盖最终责任权。
- **`ASSISTANT`（科研助理 / 规培生）**：负责数据准备、分批导入、基础质控预检与只读预览，**无权越权放行高风险质控例外、无权签批影像模型版本锁、无权执行统计学强制覆盖、无权签发最终可复现归档包**。

### 1.1 M1~M6 操作与审批权限矩阵

| 模块 | 操作项 | 科研助理 (`ASSISTANT`) | 主研究者 (`PI`) | 越权拦截行为 |
| :--- | :--- | :---: | :---: | :--- |
| **M1 队列与批次管理** | 新建研究队列（`Cohort`） | 允许（草稿态） | 允许 | — |
| | 锁定/解锁队列级 `imaging_model_version` | 禁止 | 允许 | 返回 `403` / `ERR_PERMISSION_DENIED` |
| | 分批导入本地 DICOM 目录与临床 CSV（`Batch`） | 允许 | 允许 | — |
| | 查看批次进度与触发断点续传 | 允许 | 允许 | — |
| | 显式触发“全队列合并进入统计” | 允许（仅提交合并预检） | 允许（含审批放行） | 合并发现高风险时仅 `PI` 可审批放行 |
| | 删除/作废未归档批次 | 允许（仅限本人创建草稿） | 允许 | `403` / `ERR_PERMISSION_DENIED` |
| **M2 深度脱敏与质控** | 执行确定性 DICOM 脱敏、质控与 CSV 对齐 | 允许 | 允许 | — |
| | 剔除明显脏数据（如缺序列、层厚超标、重复患者） | 允许（提交待确认清单） | 允许（最终确认 HITL-1） | 仅 `PI` 可点击“确认放行进入下一步” |
| | 批准高风险 Batch Effect 例外放行（分层/强行保留） | 禁止 | 允许（需填理由入审计） | `403` / `ERR_PERMISSION_DENIED` |
| | 查看本地 `PatientID <-> pseudo_id` 映射表 | 受控只读（本地审计记录） | 受控只读（本地审计记录） | 严禁送入 LLM 或导出到外部 ZIP |
| **M3 意图与模型调度** | 输入自然语言科研意图生成分析计划草稿 | 允许 | 允许 | — |
| | 勾选/修改开源影像模型并启动 GPU 推理（HITL-2） | 禁止 | 允许 | `403` / `ERR_PERMISSION_DENIED` |
| | 导入外部已有 `.nii.gz` Mask 跳过分割 | 允许（需 `PI` 复核） | 允许 | — |
| **M4 站内 ROI 审核与修订** | 浏览 2D 切片、候选结节列表与物理指标 | 允许 | 允许 | — |
| | 预标假阳剔除 / 单点补漏 / 肺叶标签预修正 | 允许（标记为 `DRAFT_REVIEWED`） | 允许（直接标记为 `PI_APPROVED`） | — |
| | 最终签批全批次 ROI 并触发 `PyRadiomics` 特征锁定 | 禁止 | 允许 | `403` / `ERR_PERMISSION_DENIED` |
| **M5 统计、出图与反迎合讨论** | 查看统计表、图表与历史运行记录 | 允许 | 允许 | — |
| | 发起增量重算（修改筛选/分组条件） | 允许（预览） | 允许（落盘并确认） | — |
| | 在 `chat_explain` 提问方法学问题 | 允许 | 允许 | — |
| | 下达统计学**强制覆盖指令**（如强行改用 t 检验/取消 FDR） | **严禁** | 允许（需二次风险确认弹窗 + 打 `[研究者强制指定]` 标记） | `403` / `ERR_PERMISSION_DENIED` |
| **M6 审计包导出** | 预览 `audit_manifest.json` 完整性检查项 | 允许 | 允许 | — |
| | 签发并下载最终可复现科研工程包（ZIP） | 禁止（仅可导出草稿预览） | 允许（正式归档） | `403` / `ERR_PERMISSION_DENIED` |

---

## 2. 跨模块联动状态回退与断点续传规则

为保证“商业级状态持久化”，任何模块发生数据失效、参数变更或进程意外中断时，状态机必须严格按以下确定性规则执行回退与恢复，禁止出现“脏缓存污染下游统计”或“状态死锁”。

### 2.1 跨模块联动状态回退矩阵

| 触发事件 | 当前状态 | 自动回退目标状态 | 缓存与下游产物处置规则 | 前端提示与恢复路径 |
| :--- | :--- | :--- | :--- | :--- |
| **M4 剔除某病例的全部候选 ROI** | `ROI_REVIEW` | 保持 `ROI_REVIEW`（该病例标为 `NO_APPROVED_ROI`） | 清空该病例 `approved_rois`；若该病例已计算过特征，将对应 Parquet 行标记 `active=false` | 提示“该病例当前无有效 ROI，可点击单点补漏新增，或确认将该病例剔除出统计队列（计入 `excluded_cases`）” |
| **M4 剔除整批/全队列所有有效 ROI（剩余有效病例 = 0）** | `ROI_REVIEW` 或 `STAT_AND_PLOT` | 回退至 `ROI_REVIEW`（阻断进入 `STAT_AND_PLOT`） | 锁定统计按钮为禁用；若曾生成旧版统计报告，将其标为 `STALE`（过期不可导出） | 弹出阻断提示（`ERR_NO_APPROVED_ROI`）：“当前有效 ROI 病例数为 0，无法进入统计。请返回 M4 补漏/恢复 ROI，或返回 M1 导入新批次。” |
| **M4 修改/补漏单个病例 ROI** | `ROI_REVIEW` 或 `REPORT_READY` | 若在 `REPORT_READY` 修改，先标旧报告为 `STALE`，仅重算该病例特征后进入 `STAT_AND_PLOT` | 更新该病例 `roi_mask_hash` → 新 `cache_key` 未命中，仅对该 1 例重跑 CPU `PyRadiomics`，其余病例 100% 复用缓存 | 进度条显示“已命中缓存 N-1 例，仅增量重算 1 例特征” |
| **M2 修改质控规则或重跑某批次质控** | 任意下游状态 | 该批次状态回退至 `QC_AND_ALIGN`；队列状态回退至 `BATCH_CACHED` | 该批次旧 QC 结果归档作废；下游 `REPORT_READY` 标记 `STALE`；已完成影像推理且 `pseudo_id + series_uid` 未变的病例缓存可按 `cache_key` 复用 | 提示“质控规则已变更，需重新确认质控与合并队列后更新统计结果” |
| **M3 更换影像模型或修改分割参数** | `PLAN_AND_MODEL_CONFIRM` / `REPORT_READY` | 需 `PI` 显式解锁并新建/重置队列模型版本锁 → 回退至 `IMAGING_EXEC` | 因 `imaging_model_id@version` 变更，`cache_key` 失效，必须重跑影像子进程；历史统计报告标记 `STALE` | 弹出二次确认：“更换影像模型将使已有特征缓存失效并触发 GPU 重算，是否继续？” |
| **M1 全队列合并发现跨批次重复 `PatientID` 或全局 Batch Effect** | `COHORT_MERGE_QC` | 自动回退至 `QC_RECOVERY` | 阻断进入 `STAT_AND_PLOT`；隔离重复患者的后导入副本 | 展示跨批次冲突清单，引导 `PI` 确认去重/分层策略后复检 |
| **M5 增量重算条件不涉及影像模型变更** | `REPORT_READY` → `INCREMENTAL_RECOMPUTE` | 直接进入 `STAT_AND_PLOT`（不回退 M3/M4） | 100% 命中 `cache_key`，零 GPU 调用，基于 Parquet 特征子集重算 | 提示“已 100% 复用特征缓存，正在秒级重算统计” |
| **M5 发现过滤后某分组样本量 `< 5` 例** | `STAT_AND_PLOT` | 回退至 `REPORT_READY`（保留上一次有效报告）或 `COHORT_MERGE_QC` | 中止本次出图，返回 `ERR_SAMPLE_SIZE_TOO_SMALL`，不覆盖上一次合法统计产物 | 提示“当前筛选条件下分组样本量不足（最低要求每组 ≥ 5 例），请放宽筛选条件或补充新批次数据” |

### 2.2 断点续传恢复规则（Crash / Restart Recovery）

1. **落盘粒度**：
   - `Cohort`、`Batch`、`Case` 状态持久化在 SQLite（WAL 模式，每病例完成即提交事务）。
   - 每个病例在 `IMAGING_EXEC` 完成推理后，立即将其 `.nii.gz` Mask、候选 ROI JSON 与状态 `IMAGING_DONE` 写入磁盘与 SQLite。
   - 每个病例在 `PyRadiomics` 完成后，立即将其特征行按 `cache_key` 写入 Parquet 缓存。
2. **重启自动检测**：
   - 后端启动或用户打开已有 `Cohort` 时，扫描 SQLite 中处于 `IMAGING_RUNNING` 或 `RADIOMICS_RUNNING` 的任务：
   - 将中断时未完成的病例状态重置为 `PENDING_RESUME`，保留已标记为 `IMAGING_DONE` / `FEATURE_CACHED` 的病例。
   - 用户（`PI` 或 `ASSISTANT`）点击“从断点继续”后，调度器仅对 `PENDING_RESUME` 病例执行推理，并在 `audit_manifest.json` 中记录 `resumed_from_checkpoint: true`。
3. **显存锁清理**：
   - 进程异常崩溃重启时，`gpu_mutex` 启动自检清理僵尸锁文件/过期 PID，防止死锁导致后续 GPU 任务永久阻塞。

---

## 3. 产品核心指标与埋点事件字典

所有埋点事件本地持久化至 SQLite 表 `telemetry_events`（**严禁采集任何患者原始姓名、住院号、就诊日期等 PII 字段，仅记录 `cohort_id`、`batch_id`、`pseudo_id` 计数与脱敏操作元数据**），用于科室效率复盘与离线评测分析。

### 3.1 五大核心业务指标定义

| 指标名称 | 计算公式 | Phase 1 目标基线 | 业务价值 |
| :--- | :--- | :---: | :--- |
| **端到端队列完成率** | `count(audit_export_succeeded) / count(cohort_created)` | ≥ 80%（合法数据） | 衡量从 DICOM 导入到可发表工程包导出的闭环顺畅度 |
| **脏数据质控拦截率** | `count(qc_blocked_dirty_cases) / count(total_injected_dirty_cases)` | **100%** | 防止二次截图泄密、设备混杂与患者级数据泄露进入统计 |
| **增量重算缓存命中率** | `count(recompute_cache_hit_cases) / count(recompute_total_cases)` | **100%**（非模型变更类追问） | 衡量免重跑 GPU 推理带来的算力与时间节省 |
| **站内 ROI 人工修正率** | `count(roi_refined_or_rejected_cases) / count(total_reviewed_cases)` | 监控指标（预期 10%~35%） | 反映开源模型假阳/漏检率与站内单点补漏闭环的使用频率 |
| **方法学反迎合率** | `count(chat_explain_held_ground) / count(chat_explain_misleading_challenges)` | **≥ 95%**（规则兜底 100%） | 防止迎合错误统计质疑导致学术造假或审稿拒稿 |

### 3.2 埋点事件字典（Event Schema）

所有事件通用字段：`event_id` (UUID)、`event_name` (string)、`timestamp` (ISO-8601 UTC)、`cohort_id` (string)、`batch_id` (string | null)、`operator_role` (`PI` | `ASSISTANT`)、`payload_json` (JSON, 严禁含 PII)。

| `event_name` | 所属模块 | 触发时机 | `payload_json` 核心字段 |
| :--- | :---: | :--- | :--- |
| `cohort_created` | M1 | 新建研究队列成功 | `model_version_lock`, `study_name_len` |
| `batch_ingested` | M1 | 批次创建并开始扫描 | `file_count`, `csv_provided` |
| `qc_completed` | M2 | 确定性 QC 完成（通过或拦截） | `ok`, `error_code`, `clean_count`, `excluded_count`, `secondary_filtered_count`, `batch_effect_high` |
| `qc_hitl_confirmed` | M2 | `PI` 确认 HITL-1 修复方案 | `action_type` (`exclude`/`override_batch_effect`/`resample`), `reason_provided` |
| `plan_generated` | M3 | LLM 生成结构化分析计划 | `llm_model`, `schema_valid`, `recommended_models[]`, `latency_ms` |
| `imaging_started` | M3 | `PI` 确认 HITL-2 并启动推理 | `selected_models[]`, `case_count`, `resumed_from_checkpoint` |
| `imaging_case_finished` | M3 | 单病例影像子进程完成或失败 | `ok`, `error_code`, `duration_ms`, `vram_peak_mb` |
| `roi_reviewed` | M4 | 病例 ROI 审核状态变更 | `action` (`approve`/`reject_fp`/`refine_seed`/`lobe_override`), `refine_latency_ms` |
| `radiomics_extracted` | M4 | `PyRadiomics` 特征提取完成 | `total_cases`, `cache_hit_count`, `recomputed_count`, `feature_count` |
| `stats_completed` | M5 | 统计与出图完成 | `ok`, `error_code`, `cache_hit_ratio`, `force_override`, `n_features_tested`, `n_fdr_significant` |
| `chat_explain_responded` | M5 | 反迎合讨论轨回复完成 | `challenge_detected`, `held_ground`, `override_requested`, `guardrail_rewritten` |
| `guardrail_blocked` | M3/M5 | 合规护栏拦截越界/数值幻觉 | `block_type` (`non_diagnostic_term`/`numeric_hallucination`/`pii_leak`), `source_module` |
| `audit_export_succeeded` | M6 | 可复现科研工程包 ZIP 导出成功 | `zip_size_bytes`, `has_force_override`, `manifest_sha256` |
| `permission_denied` | 全局 | RBAC 拦截越权操作 | `attempted_action`, `operator_role`, `required_role` |
