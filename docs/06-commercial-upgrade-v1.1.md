# 06. 商业级 v1.1 升级规范：三栏联动阅片工作台、异步任务流与 6 项商业缺口补齐

> 状态：**已对齐（对标 Aether.Imaging · 汇智灵曦 + 补齐远端 `4e32c61` 6 项商业规范）**
> 最后更新：2026-12-18
> 关联文档：[00-master-prd.md](./00-master-prd.md) | [02-user-flow-and-state-machine.md](./02-user-flow-and-state-machine.md) | [03-architecture-and-contracts.md](./03-architecture-and-contracts.md) | [05-metrics-and-rbac.md](./05-metrics-and-rbac.md)

---

## 1. 升级目标（对标竞品补短板 + 守住差异化护城河）

对标 Aether.Imaging（汇智灵曦）的“三栏联动阅片 + 对话步骤流 + 产物归档”商业体验，同时落地远端 `4e32c61` 拍板的 6 项科室商业交付硬要求：

1. **三栏同屏联动工作台（Dialogue + Viewer + Outputs）**：淘汰开发者 6-Tab 表单，实现“AI 看的那一帧，医生看同一帧”，阅片台当前 `pseudo_id / slice_z / roi_id / 窗宽窗位` 实时回写对话上下文。
2. **后台异步任务队列（Async Job Queue）**：`IMAGING_EXEC` 升级为非阻塞后台任务，前端实时轮询进度（已完成/总病例/当前步骤/耗时）并支持随时取消，彻底解决 300~500 例大队列 HTTP 超时。
3. **6 项商业交付硬规范全量落盘代码**：
   - **动态随机盐值**：首次运行通过 `secrets.token_hex(32)` 生成并写入 `.local_secret`（gitignored）或读取 `CLINRESEARCH_SALT`，彻底消除硬编码盐值彩虹表风险。
   - **数据不出科硬开关（`PRIVACY_MODE`）**：支持 `LOCAL_ONLY`（默认商业交付模式，代码底层物理阻断一切外部公网 LLM HTTP 调用）与 `HYBRID_DEV`（开发/评测对照模式），前端顶部常驻隐私模式徽章，写入 `audit_manifest.json`。
   - **Cohort 级统一临床 CSV**：支持在 `Cohort` 层级挂载总临床表，多批次导入自动对齐同一份基线表。
   - **多结节聚合策略（`target_nodule_policy`）**：ROI 新增 `is_target_nodule` 靶病灶标记；`stats_engine` 支持 `user_selected`（优先用户标星靶病灶，回退最大体积）与 `largest_volume`（按最大体积），严格保证患者级 1-Patient-1-Row 防泄露。
   - **双统计模式（`analysis_mode`）**：支持 `descriptive`（无临床分组 CSV 时执行基线定量描述统计与分布直方图/箱线图）与 `group_compare`（有分组列时执行前置检验 + 强制 BH-FDR + 患者级 `GroupKFold` ROC）。
   - **真 `dcm2niix` 适配 + 512GB 硬盘保护 + 图像级伪影质控**：优先调用本机 `dcm2niix` 二进制（未安装时按 `ImagePositionPatient` / `InstanceNumber` 确定性回退）；转 `.nii.gz` 后支持自动清理中间脱敏 DICOM 切片；新增 CT 图像级信噪比/运动伪影质控评分。

---

## 2. 三栏联动工作台原型（ASCII 线框）

```text
+---------------------------------------------------------------------------------------------------+
| [非诊断免责声明] 仅用于医学影像科研定量分析，不提供临床诊断或治疗建议 | [🔒 纯本地离线模式] | [PI v] |
+---------------------------+----------------------------------------+------------------------------+
| 左栏：对话与执行步骤流     | 中栏：同步阅片台 (VIEWER)               | 右栏：队列与产物中心(OUTPUTS) |
| (DIALOGUE)                | [窗宽窗位: 肺窗|纵隔窗|骨窗] [Mask开关]  | 队列: COH_01 [新建/切换]     |
|                           | +------------------------------------+ | 批次导入 & 异步进度条:        |
| [上下文同步徽章]           | |   2D CT 轴位切片 (滚轮翻层 / 缩放)  | | [████████░░] 42/50 [取消]    |
| 病例: SUBJ_A1B2 | Z=12    | |   + 半透明绿色 ROI 轮廓叠加        | | ---------------------------- |
| 焦点ROI: ROI_01 ★靶病灶   | |   (点击病灶中心触发 <1s 单点补漏)   | | 交付产物归档:                |
|                           | +------------------------------------+ | - [QC 质控与伪影报告]        |
| [步骤流 Timeline]         | Z 切片: [====|====] 12/24 | 缩放: 1.0x | - [Table 1 基线统计表]       |
| ✓ M1/M2 脱敏与质控通过    | 种子:(12,16,5) HU:[-300~200] [单点补漏]| - [300/600dpi 高清图表预览]  |
| ✓ M3 异步影像推理完成     |                                      | - [PI 强制覆盖弹窗入口]      |
| ● M4 站内 ROI 审核中      | 候选 ROI 列表 (标星靶病灶/保留/剔除):  | - [PI 签发可复现 ZIP 工程包] |
|                           | ★ ROI_01 | 680mm3 | RUL [保留][剔除]  |                              |
| [自然语言输入框]          |                                      |                              |
| "剔除层厚>2mm重跑" /      | [PI 签批批次 ROI 并提取组学特征]       |                              |
| "为什么不用t检验？" [发送]|                                      |                              |
+---------------------------+----------------------------------------+------------------------------+
```

---

## 3. 新增核心接口与错误码契约

| 接口 / 能力 | 方法与路径 | 核心参数 / 返回 | 错误码与约束 |
| :--- | :--- | :--- | :--- |
| **Cohort 绑定总临床表** | `POST /api/cohorts/{cid}/clinical-csv` | `csv_path`, `patient_id_col`, `group_col` | 仅落盘本地路径，严禁进 LLM |
| **异步影像推理任务** | `POST /api/cohorts/{cid}/batches/{bid}/imaging-exec-async` | 返回 `job_id`, `status: "QUEUED"` | 仅 `PI` 可触发（403 `ERR_PERMISSION_DENIED`） |
| **查询异步进度** | `GET /api/jobs/{job_id}` | `status`, `completed`, `total`, `current_pseudo_id`, `steps[]` | 实时轮询，不阻塞 HTTP |
| **取消异步任务** | `POST /api/jobs/{job_id}/cancel` | 设置取消标记，已完成病例缓存保留 | 安全退出，可断点续传 |
| **阅片台 2D 切片渲染** | `GET /api/cohorts/{cid}/cases/{pid}/slice` | 新增 `window_width`, `window_level`, `show_mask`, `mask_alpha` | 返回 PNG + 切片数 `X-Slice-Count` 响应头 |
| **标记靶病灶（多结节）** | `POST /api/cohorts/{cid}/rois/{rid}/review` | 新增 `is_target_nodule: bool` | 同病例仅允许 1 个靶病灶，自动互斥 |
| **隐私模式物理拦截** | `LLMClient.chat()` | `PRIVACY_MODE=LOCAL_ONLY` 拒绝非 localhost 外部 API | 返回 `ERR_PRIVACY_MODE_BLOCKED` |

---

## 4. Given-When-Then 验收标准（v1.1 新增）

- **AC-V11-01（动态盐值安全）**：Given 未设置 `CLINRESEARCH_SALT` 且无 `.local_secret`，When 首次调用 `get_or_create_desensitize_salt()`，Then 自动生成 64 位随机十六进制盐值并持久化到 `.local_secret`，后续调用返回一致盐值。
- **AC-V11-02（`LOCAL_ONLY` 物理阻断）**：Given `PRIVACY_MODE=LOCAL_ONLY` 且配置 `deepseek_api`，When 调用 `LLMClient.chat()`，Then 底层直接拒绝外部 HTTP 请求并返回 `privacy_mode_blocked`，绝不外发网络请求。
- **AC-V11-03（双统计模式 + 多结节聚合）**：Given 同一患者有 2 个已签批 ROI（1 个标为 `is_target_nodule=True`），When 以 `analysis_mode="descriptive"` 或 `analysis_mode="group_compare"` 运行 `stats_engine`，Then 严格按 1-Patient-1-Row 聚合选中靶病灶，无分组表时 `descriptive` 模式正常产出 Table 1 与分布图。
- **AC-V11-04（异步影像任务与取消）**：Given `PI` 调用 `imaging-exec-async`，Then 立即返回 `job_id`，轮询 `/api/jobs/{job_id}` 可观测进度直至 `COMPLETED`，且兼容断点续传。
- **AC-V11-05（三栏同步阅片与上下文回写）**：Given 医生在中间阅片台切换肺窗/纵隔窗、滚轮切换 `slice_z` 并选中 `roi_id`，Then 左侧对话栏实时显示当前阅片上下文徽章，且点击阅片区即可触发 `<1s` 单点补漏。
