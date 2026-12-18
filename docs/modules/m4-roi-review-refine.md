# M4. 站内病灶 ROI 审核与修订台（剔除假阳 / 单点补漏 / 局部特征重算）详细 PRD

> 所属产品：ClinResearch Agent（科室级非诊断医学影像科研 AI Agent 工作台）
> 关联总览：[00-master-prd.md](../00-master-prd.md) | [05-metrics-and-rbac.md](../05-metrics-and-rbac.md)

---

## 1. 业务目标与角色权限

### 1.1 业务目标
在全站内闭环解决开源检测模型常见的“假阳性（血管断面/胸膜粘连）”、“漏检（空 Mask）”与“边界/肺叶标签偏差”问题，无需医生跳出到 3D Slicer 重新导入导出；修改单个病例 ROI 后仅增量重算该病例的 `PyRadiomics` 特征，保护其余病例缓存。

### 1.2 角色权限边界（RBAC）
- **科研助理（`ASSISTANT`）**：可浏览所有病例 2D 切片与候选 ROI、预标假阳剔除、执行单点补漏与肺叶标签预修正（状态记为 `DRAFT_REVIEWED`）；**无权**最终签批全批次 ROI 并锁定进入统计。
- **主研究者（`PI`）**：可执行全部修订动作并最终签批（`PI_APPROVED`），触发 `PyRadiomics` 特征锁定与缓存落盘。

---

## 2. 信息结构、页面原型草图与字段字典

### 2.1 页面原型草图（ASCII 线框）

```text
+----------------------------------------------------------------------------------+
| M4 站内 ROI 审核与修订台 | 批次: BAT_01 | 已审核: 42/46 | 物理异常标红: 3 例       |
+----------------------------------------------------------------------------------+
| 左侧：病例与候选结节列表        | 右侧：2D 轴位切片浏览器 & 单点补漏微调面板        |
| [仅看异常/空Mask] [全部]       | 切片 Z: [======|========] 12 / 24 (窗宽1500/窗位-600)|
| ----------------------------- | +--------------------------------------------+   |
| > SUBJ_A1B2C3 (2 候选) [待审]  | |          2D CT 切片 + 绿色 ROI 轮廓叠加     |   |
|   - ROI_01: 12.4mm | 680mm3   | |          (点击病灶中心触发 3D 区域生长)      |   |
|     MeanHU:-180 | RUL  [保留v]| +--------------------------------------------+   |
|   - ROI_02: 4.1mm [!] 肺外假阳 | 种子坐标 (x,y,z): (32, 28, 12)                   |
|     MeanHU:+45  | OUT  [剔除x]| HU 阈值范围: [-750] ~ [200]                      |
|   SUBJ_D4E5F6 (0 候选)[空Mask] | 形态学松紧 (mm): [-2 ======|====== +2] (0.0)     |
|                               | 肺叶标签修正: [右上叶 RUL v]                      |
|                               | [执行单点补漏 (<1s)] [恢复原 Mask]               |
|                               | ------------------------------------------------ |
|                               | [PI 签批当前批次 ROI 并提取/更新组学特征]         |
+----------------------------------------------------------------------------------+
```

### 2.2 字段字典

| 字段名 | 数据类型 | 来源 | 校验规则 | 允许进入 LLM |
| :--- | :--- | :--- | :--- | :---: |
| `roi_id` | `string` | 检测器或 `roi_refiner` 生成 | 病例内唯一 | 是 |
| `pseudo_id` | `string` | M2 脱敏 ID | 必须属于当前队列 | 是 |
| `status` | `PENDING \| APPROVED \| REJECTED_FP \| DRAFT_REVIEWED` | 人工审核动作 | 仅 `APPROVED` 进入特征提取 | 是（聚合计数） |
| `volume_mm3` | `float` | 确定性体素计数 × spacing | `>= 0`，纯物理指标 | 是 |
| `max_diameter_mm` | `float` | 确定性最大 3D/2D 径线 | `>= 0`，纯物理指标 | 是 |
| `mean_hu` | `float` | 确定性 Mask 内平均 HU | 范围 `[-1024, 3071]` | 是 |
| `lobe_label` | `RUL \| RML \| RLL \| LUL \| LLL \| UNKNOWN` | `totalsegmentator_lung` 或人工下拉修正 | 枚举校验 | 是 |
| `qa_flags` | `list[string]` | 确定性规则生成 | 如 `OUTSIDE_LUNG`, `EMPTY_MASK`, `EXTREME_VOLUME` | 是 |
| `seed_xyz` | `[int, int, int]` | 用户点击 2D 切片坐标 | 必须在图像 `[0, dim)` 范围内 | 否 |
| `hu_range` | `[float, float]` | 滑块参数 | `hu_min < hu_max` | 否 |
| `morph_delta_mm` | `float` | 滑块参数 | 范围 `[-3.0, +3.0]` mm | 否 |
| `roi_mask_hash` | `string` (sha256) | Mask 二进制哈希 | 每次补漏/微调自动更新，触发该病例局部特征重算 | 否 |

---

## 3. 完整状态机与正常交互流

### 3.1 状态流转
- `IMAGING_EXEC` → `ROI_REVIEW`（展示候选 ROI + 物理异常标红）→ `PI` 签批 → CPU 并行 `PyRadiomics` 特征提取（命中缓存跳过，仅重算新增/修订病例）→ `BATCH_CACHED`。
- **回退规则**：若某批次所有病例均被剔除全部 ROI（有效 ROI 病例 = 0），状态机锁定留在 `ROI_REVIEW` 并禁止进入 `BATCH_CACHED` / `STAT_AND_PLOT`。

### 3.2 正常交互流与按钮状态
1. **批量审核**：默认按 `qa_flags` 异常优先排序；研究者可一键点击 `[保留]` / `[剔除假阳]`；严禁展示任何良恶性概率或分级建议。
2. **站内单点补漏与微调**：
   - 在 2D 切片浏览器拖动 Z 轴滑块定位病灶，点击结节中心传入 `seed_xyz`。
   - 后端调用 CPU `roi_refiner` 执行 3D 区域生长 + 形态学膨胀/腐蚀微调，`< 1 秒` 返回新 Mask 的物理指标（体积、最大径、平均 HU）、`roi_mask_hash` 与带轮廓叠加的 2D 预览 PNG。
   - 若肺叶标签有误，通过下拉菜单修改 `lobe_label` 并记录 `lobe_override: true`。
3. **局部特征重算**：`PI` 点击 `[PI 签批并提取组学特征]`，后端比对 `cache_key`（含 `roi_mask_hash`）：未修改病例 100% 命中缓存，仅对新增或修订的病例重跑 CPU 特征提取并增量更新 Parquet。

---

## 4. 全量异常路径与边界兜底表

| 异常场景 | 确定性错误码 | 前端人话提示文案 | 恢复路径 |
| :--- | :--- | :--- | :--- |
| 点击种子坐标超出 CT 体素边界 | `ERR_SEED_OUT_OF_BOUNDS` | “点击坐标超出当前影像有效范围，请在肺野切片区域内重新点击结节中心。” | 保持原 Mask 不变，允许重选坐标 |
| 区域生长泄漏到整肺或胸壁（体积爆炸） | `ERR_REGION_GROW_EXPLODED` | “当前 HU 阈值范围过宽导致区域生长扩散至周围正常组织，已自动中止。请收窄 HU 范围或调整种子点。” | 拒绝覆盖原 Mask，提示收窄 `hu_range` |
| 生长或腐蚀后结果为空 Mask | `ERR_EMPTY_REFINED_MASK` | “当前阈值/腐蚀参数下未生成有效结节区域，请放宽 HU 阈值或减小腐蚀幅度。” | 保持原 Mask 不变，允许重调滑块 |
| 整批/全队列所有 ROI 均被剔除（0 有效） | `ERR_NO_APPROVED_ROI` | “当前无任何已确认的有效 ROI，无法提取特征或进入统计。请恢复/补漏 ROI 或导入新批次。” | 阻断流转至 `BATCH_CACHED` / `STAT_AND_PLOT` |
| Mask 与 CT 图像几何尺寸不匹配 | `ERR_MASK_IMAGE_GEOMETRY_MISMATCH` | “病例 `{pseudo_id}` 的 Mask 空间尺寸与原始 CT 不一致，特征提取已跳过该病例。” | 隔离异常病例，提示重新单点补漏生成对齐 Mask |
| `PyRadiomics` 特征提取异常 | `ERR_RADIOMICS_FAILED` | “病例 `{pseudo_id}` 组学特征提取失败（可能体素数过少），已记入失败清单。” | 隔离该病例，其余病例正常完成缓存 |
| 科研助理点击最终签批 | `ERR_PERMISSION_DENIED` | “科研助理仅可保存预审草稿，最终签批并锁定特征需由主研究者（PI）完成。” | 返回 403 并记录审计日志 |

---

## 5. HITL / 反迎合 / 非诊断合规细则

- **严格物理定量口径**：M4 界面与导出表格仅展示客观物理参数（`volume_mm3`, `max_diameter_mm`, `mean_hu`, `lobe_label`, `qa_flags`），**严禁出现“疑似恶性”“高危结节”“建议随访/活检”等字样**。
- **全部剔除单病例确认弹窗文案**：
  > “您已剔除病例 `{pseudo_id}` 的全部候选 ROI。若不进行单点补漏，该病例将在后续统计中被排除并记入质控剔除清单（`excluded_cases`）。是否确认？”
- **审计字段**：`roi_id`, `roi_source` (`model_auto` / `manual_seed_refine` / `external_mask`), `roi_mask_hash`, `lobe_override`, `reviewed_by_role`, `approved_by_pi_at`, `radiomics_cache_hit`。

---

## 6. 非功能要求与验收标准（AC）

### 6.1 非功能要求
- 站内单点补漏（3D 区域生长 + 形态学微调 + 2D 轮廓图渲染）纯 CPU 执行，单次响应耗时 `< 1 秒`（0 GPU 显存）。
- 修改 1 例 ROI 后触发特征重算时，仅对该 1 例重新计算，其余 `N-1` 例 100% 命中 Parquet 缓存。

### 6.2 Given-When-Then 验收标准
- **AC-M4-01（单点补漏与边界拦截）**：Given 一例含合成高密度结节球体的 3D CT，When 在球心点击 `seed_xyz` 调用 `roi_refiner`，Then `< 1 秒` 内生成有效 Mask 并返回准确的 `volume_mm3`、`max_diameter_mm` 与新 `roi_mask_hash`；When `seed_xyz` 越界或 `hu_range` 过宽导致体积爆炸，Then 分别返回 `ERR_SEED_OUT_OF_BOUNDS` 与 `ERR_REGION_GROW_EXPLODED`。
- **AC-M4-02（局部增量特征重算）**：Given 队列 5 例均已缓存特征，When 仅修改第 3 例 ROI 并更新 `roi_mask_hash`，Then 再次运行 `radiomics_runner` 时 `cache_hit_count == 4` 且 `recomputed_count == 1`。
- **AC-M4-03（全剔除回退阻断）**：Given 批次中所有候选 ROI 均被标为 `REJECTED_FP`，When 尝试签批或进入统计，Then 系统返回 `ERR_NO_APPROVED_ROI` 并阻止流转至 `STAT_AND_PLOT`。
