# M6. 可复现审计包导出中心（`audit_manifest` + ZIP 工程包）详细 PRD

> 所属产品：ClinResearch Agent（科室级非诊断医学影像科研 AI Agent 工作台）
> 关联总览：[00-master-prd.md](../00-master-prd.md) | [05-metrics-and-rbac.md](../05-metrics-and-rbac.md)

---

## 1. 业务目标与角色权限

### 1.1 业务目标
让每一份用于论文投稿或课题结题的定量与统计产出都具备 **100% 端到端可复现与可审计性**：一键打包脱敏队列清单、质控剔除日志、统计结果表、高清图表与带哈希校验的 `audit_manifest.json`，满足期刊审稿人“方法可复现、数据脱敏合规、模型版本透明”的核查要求。

### 1.2 角色权限边界（RBAC）
- **科研助理（`ASSISTANT`）**：可查看 `audit_manifest.json` 完整性检查列表；**无权**签发正式可复现归档包（ZIP）。
- **主研究者（`PI`）**：可签发并下载最终可复现科研工程包（ZIP），签发记录写入审计日志。

---

## 2. 信息结构、页面原型草图与字段字典

### 2.1 页面原型草图（ASCII 线框）

```text
+----------------------------------------------------------------------------------+
| M6 可复现审计包导出中心 | 队列: COH_01 | 报告状态: READY (非 STALE)               |
+----------------------------------------------------------------------------------+
| 完整性预检清单 (全绿方可签发正式归档包):                                           |
| [✓] 1. 队列与批次元数据完整 (2 批次, 有效 46 例, 剔除 4 例)                        |
| [✓] 2. 深度脱敏与零 PII 泄露校验通过 (不含原始姓名/住院号/映射表)                   |
| [✓] 3. 模型与提示词版本溯源完整 (LLM: deepseek-chat / Prompt: v1.0 / MONAI v1.0)  |
| [✓] 4. 统计方法与多重校正记录完整 (BH-FDR / GroupKFold / 强制覆盖标记: 无)         |
| [✓] 5. 产物文件 SHA-256 清单核验通过 (Table1.csv, stats.json, ROC_300dpi.png)     |
|                                                                                  |
| 导出包目录预览 (COH_01_repro_bundle.zip):                                         |
| ├── DISCLAIMER_NON_DIAGNOSTIC.txt   # 首页固定非诊断免责声明                      |
| ├── audit_manifest.json             # 全链路版本、参数、质控、覆盖标记与文件哈希   |
| ├── cohort_desensitized_cases.csv   # 脱敏入组病例清单 (仅 pseudo_id)             |
| ├── qc_excluded_cases.csv           # 质控与 ROI 剔除清单及原因码                  |
| ├── table1_baseline.csv             # 基线统计表                                  |
| ├── stats_results.json              # 全量确定性检验结果 (p_raw / p_fdr / AUC)    |
| └── figures/                        # 300/600 dpi 期刊级高清图表                  |
|                                                                                  |
| [PI 签发并下载可复现科研工程包 (.zip)]                                            |
+----------------------------------------------------------------------------------+
```

### 2.2 字段字典（`audit_manifest.json` 核心契约）

| 字段名 | 数据类型 | 来源 | 校验规则 | 允许进入 LLM |
| :--- | :--- | :--- | :--- | :---: |
| `manifest_version` | `string` | 系统常量 (`APP_VERSION = "1.5.0"`) | 必填 | 是 |
| `cohort_id` | `string` | SQLite | 必填 | 是 |
| `exported_at` | `string` (ISO-8601) | 后端生成 | 必填 | 是 |
| `exported_by_role` | `PI` | RBAC 校验 | 正式归档必须为 `PI` | 否 |
| `non_diagnostic_disclaimer` | `string` | 固定合规文本 | 必填，不可删改 | 是 |
| `llm_model_name` | `string` | M3/M5 运行记录 | 必填 | 是 |
| `prompt_version` | `string` | 代码常量 | 必填 | 是 |
| `imaging_model_version` | `string` | 队列版本锁 | 必填 | 是 |
| `qc_summary` | `object` | M2 持久化记录 | 含 `clean_count`, `excluded_count`, `batch_effect_override` | 是 |
| `stats_summary` | `object` | M5 持久化记录 | 含 `fdr_method`, `cv_strategy`, `force_override`, `audit_tags[]` | 是 |
| `file_checksums` | `dict[relpath, sha256]` | 打包器计算 | 包内所有非 manifest 文件必须有 SHA-256 | 否 |
| `reproducible_archived` | `bool` | 完整性校验器 | 仅所有必选项齐全且报告非 `STALE` 时为 `true` | 是 |

---

## 3. 完整状态机与正常交互流

### 3.1 状态流转
- `REPORT_READY` → 完整性预检（非 `STALE`、无缺失必选字段、无 PII 泄露）→ `PI` 点击签发 → `AUDIT_EXPORT`（生成 ZIP 并返回下载流）。

### 3.2 正常交互流与按钮状态
1. 进入 M6 自动触发完整性预检，逐项展示绿勾/红叉。
2. 若当前统计报告因上游修改已被标为 `STALE`，`[签发并下载]` 按钮**强制禁用**，并提示先回到 M5 重算统计。
3. `PI` 点击 `[PI 签发并下载可复现科研工程包]` 后，后端执行打包、写入 `DISCLAIMER_NON_DIAGNOSTIC.txt`、计算全文件 SHA-256、写入 `audit_manifest.json` 并落盘审计事件 `audit_export_succeeded`，返回 ZIP 文件下载。

---

## 4. 全量异常路径与边界兜底表

| 异常场景 | 确定性错误码 | 前端人话提示文案 | 恢复路径 |
| :--- | :--- | :--- | :--- |
| 统计报告已过期（`STALE`） | `ERR_REPORT_STALE` | “上游质控、ROI 或筛选条件已更新，当前统计报告已过期，禁止归档导出。请先在 M5 重新运行统计。” | 阻断导出，提供快捷跳转至 M5 重算 |
| 审计清单缺少必填版本/产物文件 | `ERR_AUDIT_INCOMPLETE` | “审计溯源清单不完整（缺少 `{missing_fields}`），禁止标记为可复现已归档。” | 标红缺失项，阻断正式签发 |
| 导出包内容检测到潜在 PII 字段名或原始 ID | `ERR_PII_LEAK_BLOCKED` | “安全扫描在待导出文件中发现未脱敏字段，已强制中止打包以防隐私泄露。” | 阻断打包并记录 `guardrail_blocked` 告警 |
| 科研助理点击正式签发 | `ERR_PERMISSION_DENIED` | “正式可复现科研工程包需由主研究者（PI）签发导出。” | 返回 403 并写审计日志 |

---

## 5. HITL / 反迎合 / 非诊断合规细则

- **零 PII 导出硬锁**：本地 `PatientID <-> pseudo_id` 对照表**绝对禁止**打包进导出 ZIP，所有 CSV 仅保留 `pseudo_id`。
- **首页固定免责声明**：ZIP 根目录必含 `DISCLAIMER_NON_DIAGNOSTIC.txt`，且 `audit_manifest.json` 顶部固定写入非诊断免责声明。
- **强制覆盖透明留痕**：若 M5 发生过 `PI` 统计学强制覆盖，`audit_manifest.json` 必须醒目标注 `has_force_override: true`、`audit_tags: ["[研究者强制指定]"]` 及覆盖理由，不可删除。

---

## 6. 非功能要求与验收标准（AC）

### 6.1 非功能要求
- 打包 500 例统计结果与高清图表耗时 `< 3 秒`；生成 ZIP 可被标准解压工具无损校验所有文件 SHA-256。

### 6.2 Given-When-Then 验收标准
- **AC-M6-01（完整可复现导出）**：Given `REPORT_READY` 状态且无缺失项，When `PI` 触发导出，Then 返回有效 ZIP 包，内含 `DISCLAIMER_NON_DIAGNOSTIC.txt`、`audit_manifest.json`（含 `llm_model_name`、`prompt_version`、`imaging_model_version`、所有文件 SHA-256）、Table 1、统计 JSON 与高清图表，且不含任何原始 `PatientName`/`PatientID`。
- **AC-M6-02（过期报告与缺项拦截）**：Given 上游修改了 1 例 ROI 导致报告标记为 `STALE`，When 尝试导出，Then 返回 `ERR_REPORT_STALE` 阻断导出。
- **AC-M6-03（强制覆盖留痕与 RBAC）**：Given M5 发生过 `PI` 强制覆盖，When `ASSISTANT` 尝试导出，Then 返回 `ERR_PERMISSION_DENIED`；When `PI` 导出，Then `audit_manifest.json` 中 `has_force_override == true` 且包含 `[研究者强制指定]`。
