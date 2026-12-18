# M2. 深度脱敏与质控中心（QC-First）详细 PRD

> 所属产品：ClinResearch Agent（科室级非诊断医学影像科研 AI Agent 工作台）
> 关联总览：[00-master-prd.md](../00-master-prd.md) | [05-metrics-and-rbac.md](../05-metrics-and-rbac.md)

---

## 1. 业务目标与角色权限

### 1.1 业务目标
落实 **QC-First** 与 **医疗影像防泄密/防混杂** 铁律：在任何 AI 模型或统计分析介入之前，通过确定性程序完成深度 DICOM 脱敏（剔除二次截图/剂量报告与私有标签）、层厚/设备 Batch Effect 检测与临床 CSV 患者级对齐；当出现脏数据时，由 LLM 将结构化错误码翻译为临床人话，引导研究者在 HITL-1 明确确认修复策略。

### 1.2 角色权限边界（RBAC）
- **科研助理（`ASSISTANT`）**：可执行确定性扫描与脱敏、查看脏数据明细、预览 LLM 人话修复建议、勾选待剔除脏数据草稿；**无权**最终确认 HITL-1 放行进入下游、**无权**批准高风险 Batch Effect 例外放行。
- **主研究者（`PI`）**：可最终确认 HITL-1 修复策略（剔除/重采样/分层标记）、批准高风险 Batch Effect 例外（需填理由入审计）。

---

## 2. 信息结构、页面原型草图与字段字典

### 2.1 页面原型草图（ASCII 线框）

```text
+----------------------------------------------------------------------------------+
| M2 深度脱敏与质控中心 | 批次: BAT_02 | 状态: QC_RECOVERY (待 PI 确认 HITL-1)       |
+----------------------------------------------------------------------------------+
| [脱敏安全汇总] 原始文件: 540 | 自动隔离二次截图: 4 | 私有标签已剥离: 100% | PII泄露:0 |
+----------------------------------------------------------------------------------+
| 质控异常卡片 (ERR_BATCH_EFFECT_HIGH)          | LLM 临床人话解读与修复建议          |
| - 有效序列: 46 例 | 已自动剔除: 4 例          | “本次导入发现 SIEMENS (34例, 1mm) |
| - 厂商分布: SIEMENS(34), GE(12)              |  与 GE (12例, 2.8mm) 层厚与扫描仪 |
| - 层厚分布: 1.00mm(34), 2.80mm(12)           |  混杂。直接合并可能导致模型把设备  |
| - CSV对齐: 匹配 46 | 仅影像 0 | 仅CSV 2      |  差异误当成病灶特征。建议方案：    |
|                                              |  1) 仅保留 1mm 序列；              |
| [待确认修复操作 (仅 PI 可提交)]              |  2) 标记分层变量并在统计中检查。”  |
| ( ) 方案A：剔除异常层厚/跨厂商少数子集        |                                    |
| ( ) 方案B：允许分层保留并记录 Batch Effect    | [理由输入框: 若选方案B必填]        |
| [重新执行确定性复检]  [PI 确认放行进入 M3]    |                                    |
+----------------------------------------------------------------------------------+
```

### 2.2 字段字典

| 字段名 | 数据类型 | 来源 | 校验规则 | 允许进入 LLM |
| :--- | :--- | :--- | :--- | :---: |
| `raw_patient_id` | `string` | DICOM `(0010,0020)` / CSV | 仅在确定性内存中哈希，严禁落盘至 LLM 上下文 | **严禁** |
| `patient_name` / `birth_date` / `institution` | `string` | DICOM 原始标签 | 脱敏输出中强制置空 `""` | **严禁** |
| `pseudo_id` | `string` (`SUBJ_<12hex>`) | `sha256(salt:raw_pid)` | 不可逆伪匿名 ID | 是 |
| `patient_hash` | `string` (64 hex) | `sha256(salt:raw_pid)` | 用于跨批次去重 | 否（仅聚合计数） |
| `manufacturer` | `string` | DICOM `(0008,0070)` | 缺失则填 `"UNKNOWN"` | 是（仅汇总分布） |
| `slice_thickness_mm` | `float \| null` | DICOM `(0018,0050)` | 必须 `<= max_slice_thickness_mm`（默认 3.0mm） | 是（仅汇总分布） |
| `convolution_kernel` | `string` | DICOM `(0018,1210)` | 缺失则填 `"UNKNOWN"` | 是（仅汇总分布） |
| `slice_count` | `int` | 序列切片计数 | 必须 `>= min_slices_per_series`（默认 10） | 是（仅汇总） |
| `batch_effect_report` | `object` | 确定性聚合 | `is_high_risk`, `manufacturers`, `slice_thickness_distribution`, `reasons[]` | 是 |
| `csv_alignment` | `object` | 确定性对齐 | `matched_pseudo_ids[]`, `group_counts{}`, `csv_only_count` | 是（不含原始 ID） |

---

## 3. 完整状态机与正常交互流

### 3.1 状态流转
- `BATCH_INGEST` → `QC_AND_ALIGN`（执行 `run_dicom_qc`）。
- 若 `ToolResult.ok == True` → `PLAN_AND_MODEL_CONFIRM`（M3）。
- 若 `ToolResult.ok == False` → `QC_RECOVERY`（挂起并调用 `qc_explainer` 生成临床人话建议）。
- 在 `QC_RECOVERY` 中，仅当 `PI` 提交修复决策并重新通过确定性复检后，方可离开 `QC_RECOVERY` 进入 `PLAN_AND_MODEL_CONFIRM`。

### 3.2 正常交互流与按钮状态
1. 触发质控后，确定性工具自动过滤 `DERIVED\SECONDARY` 截图与剂量报告，剥离所有私有标签与 18 项 PII 标签，将脱敏 DICOM 写入独立工作目录。
2. 若全部通过：展示绿色“质控通过”汇总卡片，自动解锁 `[进入 M3 意图与模型调度]` 按钮。
3. 若发现异常：`[进入 M3]` 按钮**强制禁用**；展示确定性异常表格 + LLM 人话修复建议；`PI` 选择修复方案并点击 `[重新执行确定性复检]` 后，重新校验通过才放行。

---

## 4. 全量异常路径与边界兜底表

| 异常场景 | 确定性错误码 | 前端人话提示文案 | 恢复路径 |
| :--- | :--- | :--- | :--- |
| 目录空或不存在 | `ERR_EMPTY_INPUT` | “输入目录为空或不可访问，未发现任何文件。” | 返回 M1 重新指定目录 |
| 仅有二次截图/剂量报告 | `ERR_SECONDARY_SCREENSHOT_ONLY` | “仅检测到含潜在烧录文字的二次截图/剂量报告，已自动拦截以防隐私泄露，无有效原始 CT。” | 补充原始轴位 CT 序列后重检 |
| 无有效 CT 序列（如全为 MR/非 DICOM/全部超层厚） | `ERR_NO_VALID_CT` | “未检测到满足层厚与切片数要求的有效 CT 序列。” | 核查模态或由 `PI` 调整质控阈值后复检 |
| 扫描仪/层厚混杂高风险 | `ERR_BATCH_EFFECT_HIGH` | “检测到多厂商扫描仪或层厚跨度过大（Batch Effect 风险），直接统计可能引入设备混杂偏倚。” | `PI` 选择剔除少数子集，或填写分层理由并确认放行（记入审计） |
| CSV 缺少 PatientID 列或交集为 0 | `ERR_CSV_ID_MISMATCH` | “临床表与影像序列的患者 ID 匹配失败（交集为 0 或列名不存在），请检查 PatientID 列。” | 重新上传/指定正确 CSV 与列名后复检 |
| CSV 缺少分组列或匹配病例有缺失分组 | `ERR_MISSING_GROUP_LABEL` | “匹配病例中存在分组标签缺失或未找到指定分组列，无法进行后续分组统计。” | 补齐 CSV 分组标签或剔除缺失病例后复检 |
| 跨批次重复患者 | `ERR_DUPLICATE_PATIENT_ACROSS_BATCH` | “检测到与历史批次重复的患者，已自动隔离以防患者级数据泄露。” | `PI` 确认保留先入组版本并剔除重复副本后复检 |

---

## 5. HITL / 反迎合 / 非诊断合规细则

- **质控硬门控**：`ok == False` 时后端状态机绝对禁止跃迁至 `PLAN_AND_MODEL_CONFIRM` 或 `IMAGING_EXEC`。
- **HITL-1 强制放行 Batch Effect 弹窗文案（仅 `PI`）**：
  > “警告：当前队列存在扫描仪或层厚混杂风险（`{reasons}`）。强行放行将把该风险写入最终可复现审计报告，并建议在统计阶段进行分层或敏感性分析。请填写科研说明理由并勾选：`[ ] 本人（主研究者）确认知晓 Batch Effect 混杂风险并承担学术解释责任`。”
- **PII 零外泄铁律**：送入 `qc_explainer` LLM 的输入 JSON 经确定性白名单裁剪，绝对不包含 `raw_patient_id`、`PatientName`、文件路径中的姓名或医院名。
- **审计字段**：`qc_rules_snapshot`, `clean_count`, `excluded_cases[]`, `secondary_filtered_count`, `batch_effect_report`, `batch_effect_override_by_pi`, `batch_effect_override_reason`。

---

## 6. 非功能要求与验收标准（AC）

### 6.1 非功能要求
- 单批次 50 例（每例 200 切片）脱敏与元数据扫描在 CPU 多核下 `< 15 秒`；0 GPU 显存占用。
- 原始 DICOM 目录权限只读，不产生任何就地写入。

### 6.2 Given-When-Then 验收标准
- **AC-M2-01（深度脱敏完整性）**：Given 含 `PatientName`、`PatientBirthDate`、`InstitutionName`、私有标签 `(0011,1001)` 的合成 CT，When 执行 `run_dicom_qc`，Then 输出 DICOM 中上述 PII 均为空字符串、私有标签已移除、`PatientID` 替换为 `SUBJ_*`、原文件哈希未变。
- **AC-M2-02（二次截图拦截）**：Given 仅含 `DERIVED\SECONDARY` 截图的目录，When 执行 `run_dicom_qc`，Then 返回 `ok=False`、`ERR_SECONDARY_SCREENSHOT_ONLY`，且禁止进入 M3。
- **AC-M2-03（Batch Effect HITL-1 门控）**：Given 同时含 SIEMENS 1mm 与 GE 2.8mm 的批次，When 首次执行质控，Then 返回 `ERR_BATCH_EFFECT_HIGH` 进入 `QC_RECOVERY`；只有 `PI` 提交理由并确认覆盖（或剔除少数子集）复检后才返回 `ok=True`。
