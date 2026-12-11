# 基于 ReChorus 的 MGDCF 复现

机器学习理论课第 26 号选题。在官方 ReChorus 2.0 的通用 Top-K 推荐任务中实现 Hetero-MGDCF，与框架随附的 BPRMF 和 LightGCN 比较。两个数据集分别是官方拆分的 Grocery 和按 ReChorus Top-K 流程处理的全量 MIND-Large。

## 算法与实现

MGDCF 由马尔可夫图扩散编码器和 InfoBPR 排序目标组成。实现将训练点击构造成二值无向用户—物品二部图，加入自环后做对称度归一化。用户与物品的初始向量按标准差 $1/\sqrt{d}$ 随机初始化。令归一化邻接为 $\hat A$，初始嵌入为 $X$。从 $H^{(0)}=X$ 起，每步计算 $H^{(k)}=\beta\hat A H^{(k-1)}+\alpha X$，最后用 $\Gamma=\beta^K+\alpha\sum_{j=0}^{K-1}\beta^j$ 归一化。编码器逐批使用当前权重扩散，评估时每个拆分只扩散一次。用户向量和候选物品向量通过内积打分。

InfoBPR 对每行的一个正物品和多个负物品用交叉熵联合归一化，正物品在第 0 列。单负例时，它等价于 BPR。MGDCF 将正则化施加在完整的扩散输出表上，排除框架保留的两个 ID 0，训练使用与作者代码同尺度的批均值目标。训练负例按 ReChorus 口径在目录内均匀抽取、有放回，并排除该用户的训练点击。作者 PyTorch 源码中的 dropout、学习率衰减和 300 个训练负例属于其原数据配置。本项目采用固定学习率和 32 个训练负例，保留扩散和 InfoBPR 的数学定义。

LightGCN 沿用 ReChorus 的无自环图、零阶至最高阶的均值聚合及原损失。BPRMF 沿用 ReChorus 原模型。两个图模型共用 CSR 邻接存储，用图的对称性计算稠密向量的反向传播。两种基线均使用单训练负例。三个模型共用 ReChorus Reader、训练 Runner 和排序评价。全量实验按块采样和组装批次，候选列与逐行组装一致。

## 数据

- **Grocery** 使用官方仓库提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5` 的完整 `train.csv`、`dev.csv` 和 `test.csv`。原文件中部分评估记录的 99 个负例位置有重复物品，保留原始候选及顺序。下载脚本统一使用 Windows 实验初次读取的 CRLF 换行符，使各平台生成的文件哈希一致。 [ReChorus Grocery](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food)
- **MIND-Large** 使用 Recommenders 项目提供的完整带标签 `MINDlarge_train.zip`、`MINDlarge_dev.zip`。预处理依照 ReChorus Notebook 对点击做迭代 5-core，前六个自然日作为训练。后续曝光按时间排序并从中间划分验证和测试，两份原始档案中的曝光记录用独立标识，时间相同的曝光按输入顺序排序。验证和测试保留训练中出现过的用户和物品。每条评估点击配 99 个不重复的负例，排除该用户在三份拆分中的已知正例。验证和测试的候选生成种子分别为 1 和 2。 [MIND 数据页](https://msnews.github.io/) · [原始档案](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89) · [ReChorus 预处理 Notebook](https://github.com/THUwangcy/ReChorus/blob/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/MIND_Large/MIND-large.ipynb)

数据脚本会校验原始文件 SHA-256，生成每份拆分的行数、用户数、物品数、哈希及候选审计记录。实验脚本在训练前再次验证拆分文件的哈希。原始数据和处理后的交互表均保留在本机，MIND 的数据使用遵循微软研究许可。 [微软研究许可](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf)

MIND 的 5-core 用户数和物品数与官方 Notebook 的历史输出一致。复查 Notebook 的连续曝光计数逻辑时，时间相同的点击会打散同一曝光，用快排复算得到 2 个跨验证集和测试集的曝光。这里让每次曝光在切分前只计数一次，核查结果为零重叠。原始档案、5-core、前六天训练和按时间划分两个评估集均沿用原协议。 [完整 MIND 审计](results/data/MINDTOPK.json)

## 环境与运行

本地配置为 Windows、Python 3.12、PyTorch 2.8.0 + CUDA 12.8 和 RTX 4060 Laptop GPU（8 GB）。先用所选 Python 创建并激活虚拟环境，再从项目根目录执行以下命令。

在代码仓库根目录运行。实验脚本会记录源代码版本、完整训练参数和数据文件哈希。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/prepare_data.py grocery
.\.venv\Scripts\python.exe scripts/prepare_data.py mind
.\.venv\Scripts\python.exe scripts/run_experiments.py --output .scratch/reproduction/runs
.\.venv\Scripts\python.exe scripts/summarize_results.py --runs .scratch/reproduction/runs --output .scratch/reproduction
```

`prepare_data.py` 会使用 Python 标准库的 HTTP 代理配置。如果已下载压缩包，在运行预处理前将两份 MIND 档案放到 `data/MIND_Large/raw/`。仅运行某组时给实验脚本添加 `--dataset grocery --model MGDCF`，数据集可选 `grocery` 或 `mind`，模型可选 `BPRMF`、`LightGCN` 或 `MGDCF`。CPU 可用 `--gpu cpu --output .scratch/cpu`。在新目录重跑 Grocery 损失消融时，添加 `--dataset grocery --model MGDCF --mg-loss multibpr --output .scratch/reproduction/ablation`。

## 实验协议与结果文件

三个模型使用相同的用户—物品拆分、固定候选、64 维嵌入、Adam 优化器、学习率 0.003 和随机种子 2024。两种图模型均为四阶，MGDCF 的 $\alpha=0.1$、$\beta=0.9$。Grocery 批量为 2,048，最多 80 轮。MIND 批量为 32,768，最多 50 轮。以验证集 NDCG@10 选择检查点，平分取最早轮次，并使用 ReChorus 的早停规则。测试指标在选模后计算。每条记录用一个正物品和 99 个预存负例计算 HR@5、HR@10、NDCG@5 和 NDCG@10，分数相同时沿用 ReChorus 的保守名次规则。

种子控制模型初始化、候选采样与批次顺序。CUDA 稀疏运算的浮点累积顺序可能受设备和内核版本影响。

| 数据集 | 模型 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Grocery | BPRMF | 0.3351 | 0.4348 | 0.2321 | 0.2645 |
| Grocery | LightGCN | **0.3943** | **0.5205** | **0.2728** | **0.3140** |
| Grocery | MGDCF | 0.3823 | 0.5000 | 0.2652 | 0.3035 |
| 全量 MIND Top-K | BPRMF | 0.0913 | 0.1542 | 0.0565 | 0.0767 |
| 全量 MIND Top-K | LightGCN | 0.0808 | 0.1349 | 0.0492 | 0.0665 |
| 全量 MIND Top-K | MGDCF | **0.0952** | **0.1582** | **0.0607** | **0.0810** |

六组主实验均在 RTX 4060 上实际完成。在 Grocery 上 LightGCN 的四项指标最高，在全量 MIND Top-K 上 MGDCF 的四项指标最高。Grocery 固定图传播和 32 个负例后，InfoBPR 在 @5 指标略高，MultiBPR 在 @10 指标略高。表中指标来自训练源码版本 `d2ef081` 的六组实测。 [实测结果](results/main_results.csv) · [实验环境](results/environment.json)

| 路径 | 内容 |
| --- | --- |
| `src/` | 官方 ReChorus 框架与本组 MGDCF 实现 |
| `scripts/` | 数据准备、主实验和消融配置、结果汇总 |
| `results/data/` | 数据划分和 SHA-256 校验信息 |
| `requirements.txt` | Python 依赖版本 |
| `tests/` | 算法和采样检查 |

运行后将在指定目录生成配置、训练日志和测试指标。

## 拓展实验：度数自适应回注

课程报告第 6 节是独立验证实验，不属于六组冻结测试。保持完整 train/dev、同一候选和模型设置，不读取测试文件。对每个数据集依次比较种子 2024、2025、2026。准备数据和安装依赖仍按上文，从项目根目录执行：

~~~powershell
foreach ($data in 'grocery', 'mind') {
  foreach ($seed in 2024, 2025, 2026) {
    python experiments/degree_extension/run.py --dataset $data --seed $seed --amplitude 0 --device cuda
    python experiments/degree_extension/run.py --dataset $data --seed $seed --amplitude 0.05 --device cuda
  }
}
python experiments/degree_extension/paired_summary.py
~~~

单次运行写入本机 `.scratch/degree_extension`，不覆盖主实验；相同配置重复运行前，请将先前的本机实验目录另存。仓库内 [配对汇总](results/degree_extension/paired_summary.json)来自实际运行，不附原始数据、逐用户预测或模型权重。CPU 可用 `--device cpu`，但建议 GPU。Grocery 的低活跃组排序得分小幅改善，MIND 没有重现这项分层优势。

## 引用与许可

- Hu, J., Hooi, B., Qian, S., Fang, Q., & Xu, C. (2024). *MGDCF: Distance Learning via Markov Graph Diffusion for Neural Collaborative Filtering*. IEEE Transactions on Knowledge and Data Engineering. [论文](https://arxiv.org/abs/2204.02338) · [DOI](https://doi.org/10.1109/TKDE.2023.3348537)
- 作者 PyTorch 实现用于核对公式、初始化及正则化。 [Torch-MGDCF a8755e5](https://github.com/CrawlScript/Torch-MGDCF/tree/a8755e5456d6d7aabd26907e6bb89efd835ff0a5)
- Li, J. et al. (2024). *ReChorus2.0: A Modular and Task-Flexible Recommendation Library*. ACM RecSys, 454–464. [ReChorus 源码](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) · [论文](https://arxiv.org/abs/2405.18058)

项目保留 ReChorus 的 MIT 许可证和版权声明。 [LICENSE](LICENSE)
