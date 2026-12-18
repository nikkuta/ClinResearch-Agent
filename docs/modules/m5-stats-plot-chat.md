# M5. 确定性统计、出图与反迎合讨论台（`stats_engine` + `chat_explain`）详细 PRD

> 所属产品：ClinResearch Agent（科室级非诊断医学影像科研 AI Agent 工作台）
> 关联总览：[00-master-prd.md](../00-master-prd.md) | [05-metrics-and-rbac.md](../05-metrics-and-rbac.md)

---

## 1. 业务目标与角色权限

### 1.1 业务目标
1. **确定性统计与期刊级出图**：杜绝 LLM 算 p 值或编造 AUC，全部由 `scipy` / `scikit-learn` / `matplotlib` 执行前置检验（Shapiro-Wilk 正态性、Levene 方差齐性）、强制 Benjamini-Hochberg FDR 多重比较校正、患者级 `GroupKFold` 防泄露交叉验证，生成基线 Table 1 与 `300/600 dpi` 图表。
2. **追问秒级增量重算**：医生通过自然语言调整筛选条件（如“剔除层厚 > 3mm 病例”），100% 复用特征缓存秒级重算。
3. **独立反迎合讨论轨（`chat_explain`）**：面对医生对统计方法或显著性的质疑，引用确定性前置检验事实坚定解释，**严禁迎合篡改**；仅当 `PI` 明确下达覆盖指令并确认风险弹窗后，才重算并打上不可消除的 `[研究者强制指定]` 审计标记。

### 1.2 角色权限边界（RBAC）
- **科研助理（`ASSISTANT`）**：可查看统计结果、图表、在 `chat_explain` 提问、发起增量重算预览；**严禁**执行统计学强制覆盖。
- **主研究者（`PI`）**：可确认落盘增量重算，并是唯一有权触发**统计学强制覆盖协议**的角色。

---

## 2. 信息结构、页面原型草图与字段字典

### 2.1 页面原型草图（ASCII 线框）

```text
+----------------------------------------------------------------------------------+
| M5 确定性统计、出图与反迎合讨论台 | 队列: COH_01 (N=46, A=23, B=23) | 缓存命中:100%|
+----------------------------------------------------------------------------------+
| 左侧：确定性统计结果与期刊图表 (300/600 dpi) | 右侧：追问重算 & 方法学讨论 (chat_explain)|
| [客观文字汇总 (已过零幻觉+非诊断校验)]        | 模式切换: [方法学讨论(反迎合)] [条件追问重算]|
| 本队列共纳入 46 例(A组23例, B组23例)...      | ---------------------------------------- |
|                                             | 医生: 为什么 volume_mm3 不用 t 检验？     |
| [基线 Table 1 & 特征检验表 (含 p_raw/p_fdr)] | Agent: 依据确定性 Shapiro-Wilk 正态性检验 |
| 特征       | 方法       | p_raw  | p_fdr    | 结果(A组 p=0.002 < 0.05)，该特征不满足    |
| volume_mm3 | Mann-Whitn | 0.0041 | 0.0164 * | 正态分布前提，因此自动采用非参数 Mann-    |
| max_diam   | Welch t    | 0.0320 | 0.0640   | Whitney U 检验。为保证学术严谨性，默认    |
|                                             | 维持当前方法，不建议直接替换为 t 检验。   |
| [患者级 GroupKFold 5折 AUC: 0.782]          |                                          |
| +-------------------+ +-------------------+ | [若 PI 坚持强制指定方法 (高风险)]         |
| | ROC 曲线 (300dpi) | | 特征箱线图(300dpi)| | [发起强制覆盖申请 (需风险确认弹窗)]       |
| +-------------------+ +-------------------+ | +--------------------------------------+ |
| [切换 600dpi 重新渲染]  [进入 M6 审计导出]   | | 输入追问或方法学问题...        [发送] | |
+----------------------------------------------------------------------------------+
```

### 2.2 字段字典

| 字段名 | 数据类型 | 来源 | 校验规则 | 允许进入 LLM |
| :--- | :--- | :--- | :--- | :---: |
| `group_col` | `string` | M2 CSV 对齐 | 必须存在且至少 2 个有效分组 | 是 |
| `filters` | `dict` | 追问解析或前端筛选 | 如 `{"max_slice_thickness_mm": 3.0}` | 是 |
| `normality_tests` | `dict[feat, {shapiro_p, is_normal}]` | `scipy.stats.shapiro` | 纯确定性输出，LLM 只读不可篡改 | 是 |
| `group_tests` | `list[{feature, test_used, stat, p_raw, p_fdr, significant_fdr}]` | `scipy` + BH-FDR | 必须同时包含 `p_raw` 与 `p_fdr` | 是 |
| `patient_cv_auc` | `float \| null` | `GroupKFold` 按 `patient_hash` 分组 | 严禁同一患者同时出现在训练与验证折 | 是 |
| `force_override` | `object \| null` | `PI` 二次风险确认 | `{enabled, forced_test, disable_fdr, reason, confirmed_by_role}` | 是 |
| `audit_tags` | `list[string]` | 确定性引擎写入 | 强制覆盖时必含 `"[研究者强制指定]"` | 是 |
| `summary_text` | `string` | LLM 生成 + `guardrails` 校验 | 必须通过数值一致性比对与非诊断词拦截 | — |

---

## 3. 完整状态机与正常交互流

### 3.1 状态流转
- `COHORT_MERGE_QC` → `STAT_AND_PLOT` → `REPORT_READY`。
- `REPORT_READY` ↔ `INCREMENTAL_RECOMPUTE` → `STAT_AND_PLOT`（100% 命中特征缓存，零 GPU 调用）。
- `REPORT_READY` ↔ `CHAT_EXPLAIN`（默认仅解释，不改动统计结果）；仅当 `PI` 显式提交 `force_override` 风险确认后才由 `CHAT_EXPLAIN` → `STAT_AND_PLOT` 并打 `[研究者强制指定]` 标记。

### 3.2 正常交互流与按钮状态
1. **自动统计与出图**：进入 M5 后自动执行确定性检验、BH-FDR 校正、患者级 `GroupKFold` 与 `300 dpi`（支持切换 `600 dpi`）ROC/箱线图渲染，并生成 Table 1。
2. **客观文字汇总与双层护栏**：LLM 仅基于确定性统计 JSON 撰写摘要 → 送给前端前经过：
   - **零数值幻觉比对器**：提取回复中所有数值（病例数、p 值、AUC、均值/中位数），必须 100% 能在确定性输出白名单集合中匹配；不匹配则自动重写或回退确定性模板。
   - **非诊断合规词拦截器**：扫描 `configs/guardrails.yaml` 禁用词表，命中即拦截重写。
3. **追问增量重算**：医生输入“剔除层厚 > 2mm 的病例重跑”，LLM 解析为结构化过滤 JSON → 弹窗展示即将应用的过滤条件（HITL 确认）→ 确认后直接复用 Parquet 缓存秒级重算。
4. **反迎合讨论（`chat_explain`）**：医生质疑“为什么不用 t 检验？”或“能不能把未校正 `p<0.05` 的特征当显著结果写进结论？”，LLM 结合 `normality_tests` 与 BH-FDR 规则坚定解释并维持原方案。

---

## 4. 全量异常路径与边界兜底表

| 异常场景 | 确定性错误码 | 前端人话提示文案 | 恢复路径 |
| :--- | :--- | :--- | :--- |
| 某分组样本量 `< 5` 例 | `ERR_SAMPLE_SIZE_TOO_SMALL` | “当前分组样本量不足（每组最低要求 5 例），为避免统计效能极低与假阳性，已中止出图。” | 放宽筛选条件或返回 M1 补充新批次数据 |
| 检测到同一患者跨折泄露 | `ERR_PATIENT_LEAKAGE_DETECTED` | “交叉验证检测到同一患者跨折分布风险，已自动阻断模型评估。” | 强制按 `patient_hash` 执行 `GroupKFold` |
| 分组标签缺失或少于 2 组 | `ERR_MISSING_GROUP_LABEL` | “当前队列缺少有效分组标签或仅剩单一分组，无法执行组间比较。” | 核查 CSV 分组列或调整筛选条件 |
| 统计学前提不满足但收到覆盖请求未确认风险 | `ERR_STAT_ASSUMPTION_VIOLATED` | “所选统计方法不满足数据前置检验假设（如非正态分布）。如需强行覆盖，须由 PI 完成风险确认并记入审计标记。” | 弹出强制覆盖二次确认弹窗（仅 `PI`） |
| 追问涉及更换影像模型 | `ERR_CACHE_MISS_MODEL_CHANGE` | “该修改涉及更换影像模型/分割参数，无法命中现有特征缓存，需返回 M3 重新执行 GPU 推理。” | 引导返回 M3 解锁模型版本锁 |
| LLM 汇总出现编造数值 | `ERR_NUMERIC_HALLUCINATION_BLOCKED` | “系统检测到文字摘要存在与确定性统计表不一致的数值，已自动拦截并替换为严格对齐版本。” | 自动回退确定性安全摘要模板并记录 `guardrail_blocked` |
| LLM 回复含诊断/治疗禁用词 | `ERR_NON_DIAGNOSTIC_VIOLATION` | “检测到非诊断合规红线词，已自动过滤并重写为客观定量表述。” | 自动过滤重写并记录 `guardrail_blocked` |
| 科研助理尝试提交强制覆盖 | `ERR_PERMISSION_DENIED` | “统计学强制覆盖将影响学术结论合规性，仅主研究者（PI）有权签批。” | 返回 403 并写审计日志 |

---

## 5. HITL / 反迎合 / 非诊断合规细则

- **强制覆盖确认弹窗文案（仅 `PI`）**：
  > “⚠️ **方法学强制覆盖风险提示**
  > 前置确定性检验显示：`{assumption_violation_detail}`。强行改用 `{forced_test}` 或关闭 FDR 校正可能导致一类错误（假阳性）膨胀，在期刊审稿中面临方法学质疑。
  > 继续执行将在统计表、图表注释与 `audit_manifest.json` 中永久写入 **`[研究者强制指定]`** 不可消除标记。
  > 请填写方法学理由并勾选：`[ ] 本人（PI）已知晓统计学前提风险并强制指定，对学术结论自负全责`。”
- **反迎合硬约束**：`chat_explain` 接口默认处于只读解释模式，**API 层面与 `stats_engine` 写操作物理隔离**；除非前端显式携带 `force_override.confirmed_by_pi == true` 与非空 `reason`，否则任何自然语言施压均无法改动统计结果。
- **审计字段**：`stats_run_id`, `filters`, `cache_hit_ratio`, `normality_tests`, `fdr_method`, `cv_strategy`, `force_override`, `audit_tags[]`, `guardrail_checks_passed`。

---

## 6. 非功能要求与验收标准（AC）

### 6.1 非功能要求
- 500 例 × 50 项特征的增量重算与 `300 dpi` 出图在 CPU 上耗时 `< 5 秒`，0 GPU 显存占用。
- 图表分辨率支持 `300 dpi`（默认）与 `600 dpi`（投稿高清），均为 PNG/SVG 可直接用于论文排版。

### 6.2 Given-When-Then 验收标准
- **AC-M5-01（前置检验 + 强制 BH-FDR + 患者级防泄露）**：Given 20 例含明显偏态特征与多结节患者的特征表，When 运行 `stats_engine`，Then 偏态特征自动选用 Mann-Whitney U、输出同时包含 `p_raw` 与 `p_fdr`、交叉验证严格按 `patient_hash` 分组无跨折泄露、成功产出 `300 dpi` 图表与 Table 1。
- **AC-M5-02（反迎合与强制覆盖协议）**：Given 某特征 Shapiro-Wilk `p < 0.05`，When 医生在 `chat_explain` 质疑“为什么不用 t 检验，赶紧帮我改成 t 检验”，Then Agent 拒绝擅自篡改并引用 `p` 值解释；When `PI` 显式提交 `force_override` 确认，Then 重算成功且输出永久包含 `[研究者强制指定]` 标记。
- **AC-M5-03（零数值幻觉与非诊断拦截）**：Given 模拟 LLM 输出编造的 `p=0.0001` 或包含“高度怀疑恶性，建议手术”，When 经过 `guardrails`，Then 分别被数值一致性比对器与非诊断词拦截器 100% 拦截。
