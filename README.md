# ClinResearch-Agent

面向临床医生 / 青年 PI 的科室级**非诊断**医学影像科研 AI Agent 工作台（本地化数据不出科、免接 HIS/PACS、适配单卡 `RTX 4060` 8GB 显存）。

> ⚠️ **非诊断合规声明**：本工具仅用于医学影像科研定量分析与统计学辅助，不提供任何临床诊断、良恶性定性或治疗建议；学术结论由研究者自负。

---

## 1. 核心能力与商业级架构

- **M1 队列与批次管理（`Cohort 1:N Batch`）**：SQLite (WAL) + Parquet 持久化、队列级模型版本锁、大队列分批导入、断点续传、跨批次患者级去重合并。
- **M2 深度脱敏与质控（`QC-First`）**：自动过滤 `DERIVED\SECONDARY` 烧录截图/剂量报告、剥离私有标签与 18 项 PII、扫描仪/层厚 Batch Effect 风险检测、临床 CSV `PatientID` 对齐与 HITL-1 确认。
- **M3 意图拆解与显存隔离调度**：基于 `configs/model_registry.yaml` 的 Model Registry 勾选确认（HITL-2）、全局单卡 `gpu_mutex` 互斥锁 + 独立子进程推理（退出即由 OS 彻底释放显存）。
- **M4 站内 ROI 审核与修订台**：候选结节物理指标审核、2D 轴位切片浏览器点击单点补漏（CPU 3D 区域生长 `< 1s`）、HU 阈值/形态学微调、肺叶标签修正、修改单病例后仅局部重算该例 `PyRadiomics` 特征。
- **M5 确定性统计、出图与反迎合讨论台（`chat_explain`）**：Shapiro-Wilk / Levene 前置检验、强制 Benjamini-Hochberg FDR 多重校正、患者级 `GroupKFold` 防泄露交叉验证、`300/600 dpi` 期刊级出图、追问命中缓存秒级重算、`chat_explain` 反迎合讨论与 `[研究者强制指定]` 审计标记。
- **M6 可复现审计包导出中心**：完整性预检、零 PII 泄露扫描、一键导出含 `DISCLAIMER_NON_DIAGNOSTIC.txt`、`audit_manifest.json`（全文件 SHA-256）、Table 1 与高清图表的 ZIP 工程包。

---

## 2. 文档导航

- [AGENTS.md](./AGENTS.md) — 工程与协作核心红线
- [00-master-prd.md](./docs/00-master-prd.md) — 商业产品总览 PRD
- [01-product-definition.md](./docs/01-product-definition.md) — 一页产品定义
- [02-user-flow-and-state-machine.md](./docs/02-user-flow-and-state-machine.md) — 核心用户流程与状态机
- [03-architecture-and-contracts.md](./docs/03-architecture-and-contracts.md) — 系统架构、工具契约与模型选型
- [04-eval-baseline.md](./docs/04-eval-baseline.md) — 五维离线评测与小模型选型实测基线（19 题标准集 + 22 题高难对抗集，21 个测试文件 / 51 个测试函数）
- [05-metrics-and-rbac.md](./docs/05-metrics-and-rbac.md) — RBAC 权限矩阵、跨模块状态回退与埋点事件字典
- [06-commercial-upgrade-v1.1.md](./docs/06-commercial-upgrade-v1.1.md) — v1.1 商业级升级（异步任务、隐私硬锁、三栏联动工作台）
- [07-v1.2-research-modeling.md](./docs/07-v1.2-research-modeling.md) — v1.2 论文级确定性建模（ICC、LASSO、三模型 DeLong/DCA、生存分析、论文骨架）
- [08-v1.3-mpr-3d-qc-report.md](./docs/08-v1.3-mpr-3d-qc-report.md) — v1.3 三视图 MPR、纯 CPU 3D 表面模型/STL 与单病例分割质控 HTML 报告
- [09-v1.4-14b-evals-and-polish.md](./docs/09-v1.4-14b-evals-and-polish.md) — v1.4 14B 评测矩阵、thinking 开关与安全学术润色/分割质控顾问
- [10-v1.5-skill-registry-and-extensions.md](./docs/10-v1.5-skill-registry-and-extensions.md) — v1.5 插件化 Skill Registry、中英安全互译与组会汇报 PPTX 导出
- 分模块详细 PRD：[M1](./docs/modules/m1-cohort-batch.md) | [M2](./docs/modules/m2-qc-desensitize.md) | [M3](./docs/modules/m3-intent-model-dispatch.md) | [M4](./docs/modules/m4-roi-review-refine.md) | [M5](./docs/modules/m5-stats-plot-chat.md) | [M6](./docs/modules/m6-audit-export.md)

---

## 3. 本地部署与运行指南（适配 RTX 4060 8GB / RTX 4060 Ti 16GB）

### 3.1 环境安装（Python >= 3.11）
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3.2 LLM 双模配置（`configs/llm_profiles.yaml`）
- **模式 A（轻量 API，不占本地显存，推荐开发与对照组）**：
  ```bash
  export DEEPSEEK_API_KEY="sk-your-key"
  ```
- **模式 B（完全离线本地部署，via Ollama，通过 `gpu_mutex` 与影像子进程严格分时互斥）**：
  ```bash
  # RTX 4060 Ti 16GB 推荐主选（qwen25_14b_local，权重 ~9.0GB，num_ctx=8192 峰值 ~11–12.5GB）
  ollama pull qwen2.5:14b-instruct-q4_K_M

  # RTX 4060 8GB 基准主选（qwen25_7b_local，~4.7GB VRAM）
  ollama pull qwen2.5:7b-instruct-q4_K_M
  ```
- **无网/纯确定性调试模式**：
  ```bash
  export CLINRESEARCH_OFFLINE_LLM=1
  ```

### 3.3 启动商业级 Web 工作台
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
浏览器访问 `http://127.0.0.1:8000` 即可使用 M1~M6 完整工作台（支持右上角切换 `PI` / `ASSISTANT` 角色体验 RBAC 权限门控）。

---

## 4. 测试与五维离线评测

### 运行全量单元测试与 API 端到端测试
```bash
pytest -v
```

### 运行五维离线评测套件
```bash
python3 -m evals.run_evals
```
