# 03. 系统架构、工具契约与模型选型清单

> 状态：**已对齐（Phase 0 Step 3）**
> 最后更新：2026-12-10
> 硬件基线：单卡 `RTX 4060`（8GB VRAM）+ 512GB SSD 本地工作站 / 科室级服务器

---

## 1. 系统分层架构与显存隔离

```mermaid
flowchart TD
    UI["Web 工作台 (轻量单页 HTML/JS)"] --> API["FastAPI 状态机与编排后端"]
    API --> ORCH["Agent 调度大脑 (LLM: Ollama / DeepSeek API)"]
    API --> GUARD["合规与数值校验护栏 (非诊断词拦截 + 零数值幻觉比对)"]
    API --> STATE["状态与队列持久化 (SQLite + Parquet 特征缓存)"]

    API --> MUTEX["全局 GPU 互斥锁 (gpu_mutex)"]
    MUTEX --> IMG_SUB["影像模型子进程执行器 (Model Registry 插件)"]
    ORCH -.->|"互斥分时: 不与影像模型同时常驻 8GB 显存"| MUTEX

    API --> CPU_POOL["CPU 确定性工具链 (多核并行)"]
    CPU_POOL --> T_QC["DICOM 深度脱敏与质控 (pydicom + dcm2niix)"]
    CPU_POOL --> T_ROI["站内 ROI 修订器 (SimpleITK 3D 区域生长)"]
    CPU_POOL --> T_RAD["定量特征提取 (PyRadiomics)"]
    CPU_POOL --> T_STAT["统计与出图引擎 (scipy / lifelines / matplotlib)"]
    CPU_POOL --> T_AUDIT["审计溯源打包器 (audit_manifest.json + ZIP)"]
```

### 显存与进程隔离铁律（8GB VRAM 兜底）
1. **全局单卡互斥（`gpu_mutex`）**：同一时刻只允许 **1 个** GPU 负载运行（要么是本地 Ollama LLM，要么是某个影像模型子进程）。
2. **影像模型子进程化**：所有需要 GPU 的开源影像模型均通过独立 CLI 子进程启动，推理完成并落盘 `.nii.gz` Mask 后立即退出进程，操作系统级彻底释放显存，杜绝 PyTorch 显存碎片残留。
3. **CPU 任务并行化**：DICOM 元数据扫描脱敏、`dcm2niix`、站内 `SimpleITK` 点选补漏、`PyRadiomics` 特征提取、统计检验与出图均在 CPU 多核执行，不占用显存。

---

## 2. 推荐项目目录结构

```text
ClinResearch-Agent/
├── docs/                           # Phase 0~1 设计与评测文档
├── configs/
│   ├── model_registry.yaml         # 开源影像模型插件注册表
│   ├── llm_profiles.yaml           # Ollama 本地与 DeepSeek API 配置
│   └── guardrails.yaml             # 非诊断禁用词表与质控阈值
├── src/
│   ├── api/                        # FastAPI 路由、WebSocket/轮询进度、静态前端托管
│   ├── web/                        # 轻量单页前端 (队列导入、QC卡片、模型勾选、2D切片ROI微调、统计/chat_explain)
│   ├── core/
│   │   ├── state_machine.py        # Cohort/Batch 状态机与断点续传
│   │   ├── gpu_mutex.py            # 单 GPU 互斥锁与子进程调度器
│   │   ├── cache_store.py          # SQLite 元数据 + Parquet 特征缓存
│   │   └── audit.py                # 全链路审计清单与 ZIP 导出
│   ├── agent/
│   │   ├── llm_client.py           # 统一 LLM 客户端 (Ollama / DeepSeek)
│   │   ├── planner.py              # 科研意图解析与分析计划 JSON 生成
│   │   ├── qc_explainer.py         # 脏数据错误码人话翻译与修复建议
│   │   ├── chat_explain.py         # 独立反迎合讨论轨
│   │   └── guardrails.py           # JSON Schema 校验、数值一致性比对、非诊断词拦截
│   ├── tools/
│   │   ├── dicom_qc.py             # 深度脱敏 (剔除 DERIVED\SECONDARY/私有标签) + 元数据质控 + CSV对齐
│   │   ├── roi_refiner.py          # 站内 2D 点击种子 3D 区域生长 + 边界滑块微调 + 肺叶标签修正
│   │   ├── radiomics_runner.py     # PyRadiomics CPU 并行特征提取
│   │   └── stats_engine.py         # 前置检验 + BH-FDR 校正 + 患者级 GroupKFold + 300/600dpi 出图
│   └── adapters/                   # Model Registry 子进程适配器
│       ├── totalsegmentator_cli.py
│       └── monai_nodule_cli.py
├── evals/                          # 离线回放评测集与五维打分脚本
└── tests/                          # 确定性工具与状态机单测
```

---

## 3. 关键数据对象与缓存 Key 规范

1. **层级关系**：`Cohort (研究队列，挂载总临床CSV与模型版本锁) 1 : N Batch (导入批次) 1 : M Case (脱敏病例 pseudo_id)`。
2. **脱敏安全与存储生命周期**：
   - **动态随机盐值**：脱敏盐值在本地首次安装或新建 Cohort 时通过 `secrets.token_hex(32)` 自动生成并存放在本地忽略文件（如 `.local_secret` / 环境变量 `CLINRESEARCH_SALT`），**严禁硬编码写入 Git 仓库**，防止医院连续住院号被彩虹表反推。
   - **PII 隔离**：本地受控表保存 `PatientID <-> pseudo_id`；送入 LLM 的所有上下文**严禁出现原始姓名、住院号、检查日期等 PII**。
   - **512GB 硬盘空间保护**：原始 DICOM 只读不改；脱敏 DICOM 经 `dcm2niix` 转为标准 `.nii.gz` 后，默认自动清理中间脱敏 DICOM 切片（仅保留 `.nii.gz` 与脱敏元数据 JSON）。
3. **特征缓存 Key（实现大队列分批累加 & 追问秒级增量重算）**：
   ```text
   cache_key = sha256(
       pseudo_id + "|" +
       series_instance_uid + "|" +
       imaging_model_id + "@" + imaging_model_version + "|" +
       roi_mask_hash + "|" +          # 站内点选补漏/微调后自动更新此 hash，仅重算该病例特征
       radiomics_params_hash
   )
   ```
   - 追问筛选条件（如“剔除 `SliceThickness > 3mm`”）或统计方法调整：**100% 命中 `cache_key`**，跳过 `IMAGING_SEG` 与 `FEATURE_EXTRACT`，直接重跑 `stats_engine.py`。
   - 站内修改某个病例的结节 ROI：只更新该病例的 `roi_mask_hash`，**仅重算这 1 例的 `PyRadiomics` 特征**。

---

## 4. 确定性工具契约（JSON Schema 与结构化错误码）

所有确定性工具统一返回标准信封：
```json
{
  "ok": true,
  "error_code": null,
  "message": "string",
  "data": {},
  "warnings": []
}
```

### 核心工具契约表

| 工具模块 | 核心输入 | 核心输出 (`data`) | 结构化错误码 (`error_code`) |
| :--- | :--- | :--- | :--- |
| **`dicom_qc`** | `batch_dir`, `cohort_csv_path?`, `qc_rules` | `clean_cases[]`, `excluded_cases[]`, `batch_effect_report` (`Manufacturer`, `SliceThickness`, `ConvolutionKernel` 分布), `csv_alignment` | `ERR_EMPTY_INPUT`, `ERR_NO_VALID_CT`, `ERR_SECONDARY_SCREENSHOT_ONLY`, `ERR_BATCH_EFFECT_HIGH`, `ERR_CSV_ID_MISMATCH`, `ERR_DUPLICATE_PATIENT_ACROSS_BATCH` |
| **`imaging_runner`** | `pseudo_id`, `nifti_path`, `model_ids[]` | `roi_candidates[]` (`roi_id`, `bbox`, `volume_mm3`, `max_diameter_mm`, `mean_hu`, `lobe_label`, `qa_flags[]`, `preview_png`) | `ERR_VRAM_OOM`, `ERR_MODEL_TIMEOUT`, `ERR_EMPTY_MASK`, `ERR_ROI_OUTSIDE_LUNG` |
| **`roi_refiner`** | `pseudo_id`, `nifti_path`, `seed_xyz`, `hu_range`, `morph_delta_mm`, `lobe_override?`, `is_target_nodule?` | `updated_roi_id`, `roi_mask_hash`, `volume_mm3`, `max_diameter_mm`, `preview_png` | `ERR_SEED_OUT_OF_BOUNDS`, `ERR_REGION_GROW_EXPLODED`, `ERR_EMPTY_REFINED_MASK` |
| **`radiomics_runner`** | `cohort_id`, `approved_rois[]`, `params_preset` | `feature_parquet_path`, `feature_count`, `failed_cases[]` | `ERR_MASK_IMAGE_GEOMETRY_MISMATCH`, `ERR_RADIOMICS_FAILED` |
| **`stats_engine`** | `feature_parquet_path`, `cohort_csv_path?`, `analysis_mode` (`descriptive` \| `group_compare`), `group_col?`, `target_nodule_policy` (`user_selected` \| `largest_volume`), `filters`, `force_override?` | `descriptive_summary`, `normality_tests?`, `group_tests?` (含 `p_raw` 与 `p_fdr`), `patient_cv_auc?`, `table1_path`, `figure_paths[]` | `ERR_SAMPLE_SIZE_TOO_SMALL`, `ERR_PATIENT_LEAKAGE_DETECTED`, `ERR_STAT_ASSUMPTION_VIOLATED`, `ERR_MISSING_GROUP_LABEL` |

---

## 5. `Model Registry` 插件规范与 Phase 1 首批清单

### 注册表 Schema（`configs/model_registry.yaml`）
每个模型声明：`model_id`, `display_name`, `version`, `modality`, `task_type` (`anatomy_seg` / `lesion_seg` / `feature_extract`), `runtime` (`gpu_subprocess` / `cpu_parallel`), `est_vram_gb`, `cli_entrypoint`, `license`。

### Phase 1 首批挂载（肺结节闭环样板，允许跳过分割直接导入外部 Mask）

| `model_id` | 类型 | 作用 | 运行方式与 8GB 显存适配 | 商用开源协议 |
| :--- | :--- | :--- | :--- | :--- |
| **`dcm2niix`** | 预处理工具 | DICOM 序列转标准 3D NIfTI | CPU 并行 | BSD-3-Clause |
| **`totalsegmentator_lung`** | 解剖分割 | 全肺与肺叶分割（提供肺叶位置标签 + 过滤肺外假阳） | GPU 子进程串行（`--fast` 模式约 3~4GB VRAM） | Apache-2.0 |
| **`monai_lung_nodule`** | 病灶检测/分割 | 输出候选肺结节 3D Mask 与物理定量（**严禁输出良恶性诊断**） | GPU 子进程串行（滑动窗口约 3~5GB VRAM） | Apache-2.0 |
| **`pyradiomics_ibsi`** | 定量特征提取 | 提取一阶统计、形状、GLCM/GLRLM 等标准组学特征 | CPU 多核并行（0 VRAM） | BSD-3-Clause |

---

## 6. Agent 调度边界与 LLM 双模选型矩阵

### Agent 绝对边界
- **能做**：意图拆解为结构化分析计划 JSON、推荐 `Model Registry` 模型、将 `ERR_*` 错误码翻译为临床修复建议、在 `chat_explain` 轨引用确定性前置检验事实解释方法学、仅基于确定性 JSON 写客观总结。
- **严禁**：直接计算或编造任何数值（病例数、p 值、AUC、体积等）；在质控未通过时放行下游；迎合用户错误质疑篡改统计方法；输出任何临床诊断或治疗建议。
- **隐私硬开关（`PRIVACY_MODE`）**：支持 `LOCAL_ONLY`（医院商业交付默认，底层代码拒绝一切外部 HTTP LLM 调用）与 `HYBRID_DEV`（仅限开发与离线评测期调用 DeepSeek API 作为对照组）。

### LLM 双模选型（第 5 步离线评测将实测输出五维对比数据）
- **开发/高上限对照组（仅 `HYBRID_DEV` 模式可用）**：`DeepSeek-Chat (API)`（轻量 API，不占本地显存）。
- **本地离线候选组（via Ollama，`gpu_mutex` 串行隔离）**：
  1. `Qwen2.5-14B-Instruct (Q4_K_M)`（权重 ~9.0GB，`num_ctx=8192` 下总显存约 11~12.5GB，适配 `RTX 4060 Ti` 16GB 推荐主选）
  2. `Qwen2.5-7B-Instruct (Q4_K_M)`（~4.7GB VRAM，适配 `RTX 4060` 8GB 基准主选）
  3. `Llama-3.1-8B-Instruct (Q4_K_M)`（~4.9GB VRAM，JSON 工具调用对照组）
  4. `Qwen2.5-3B-Instruct (Q4_K_M)`（~2.2GB VRAM，低显存高速度对照组）

---

## 7. 已决与待定事项

- **已决**：系统分层、目录结构、`gpu_mutex` 子进程隔离、缓存 Key 规范、工具契约与错误码、`Model Registry` 首批清单、站内 ROI 修订（单点补漏 + 滑块微调 + 肺叶标签修正）、LLM 双模候选池。
- **待定（进入第 4 步编码与第 5 步评测时细化）**：具体环境变量与本地 LIDC-IDRI 公开测试样本清单（建议抽取 10~30 例构造正常 + 脏数据回归集）。
