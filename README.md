# MGDCF 复现与自适应回注

机器学习理论课第 26 组。我们在 ReChorus 2.0 中复现了异构 MGDCF，用 Grocery 和 MIND-Large 比较 MGDCF、LightGCN 和 BPRMF。

原版 MGDCF 对所有用户使用相同的回注比例。我们按训练期交互过的不同物品数调整这个比例，比较了改动前后不同活跃度用户的推荐结果。Grocery 测试集上，低活跃组的 NDCG@10 平均提高 0.100 个百分点，其余用户平均下降 0.060 个百分点。

![用户与物品交互图、四步图扩散与候选排序](docs/mgdcf.svg)

## 复算报告表格

在仓库根目录运行下列命令即可从已有结果复算表 1 至表 5，只用到 Python 标准库。

~~~shell
python scripts/report_tables.py
~~~

| 报告内容 | 结果与复算依据 |
| --- | --- |
| 表 1　数据规模 | [Grocery](results/data/Grocery_and_Gourmet_Food.json) · [MIND](results/data/MINDTOPK.json) |
| 表 2　六组测试指标 | [配置和指标](results/main) · [汇总表](results/main_results.csv) · [环境](results/environment.json) |
| 图 3、表 3　损失消融 | [逐轮记录](results/supplement/curves.csv) · [InfoBPR 与 MultiBPR](results/supplement/grocery.json) |
| 表 4　两套数据的验证集分组结果 | [三个种子的配对结果](results/degree_extension/paired_summary.json) |
| 表 5　Grocery 测试集分组结果 | [配对指标和区间](results/supplement/grocery.json) · [统计脚本](scripts/collect_grocery.py) |

## 主实验

三个模型共用数据划分和候选集，嵌入维度为 64，优化器为 Adam，学习率为 0.003，随机种子为 2024。Grocery 的批量为 2,048，最多训练 80 轮。MIND 的批量为 32,768，最多训练 50 轮。按验证集 NDCG@10 选模，若有并列则取最早的轮次。每条测试记录含一个正例和 99 个负例，打分相同时将负例排在正例之前。

| 数据集 | 模型 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Grocery | BPRMF | 0.3351 | 0.4348 | 0.2321 | 0.2645 |
| Grocery | LightGCN | **0.3943** | **0.5205** | **0.2728** | **0.3140** |
| Grocery | MGDCF | 0.3823 | 0.5000 | 0.2652 | 0.3035 |
| 全量 MIND Top-K | BPRMF | 0.0913 | 0.1542 | 0.0565 | 0.0767 |
| 全量 MIND Top-K | LightGCN | 0.0808 | 0.1349 | 0.0492 | 0.0665 |
| 全量 MIND Top-K | MGDCF | **0.0952** | **0.1582** | **0.0607** | **0.0810** |

LightGCN 在 Grocery 上四项指标最高。MIND 上 MGDCF 的 NDCG@10 比 LightGCN 高 1.45 个百分点，训练耗时约为 343 秒和 178 秒。两种基线各用一个训练负例，MGDCF 用 32 个。Grocery 的损失消融固定了四阶图传播和 32 个负例。相较于 MultiBPR，InfoBPR 在前五名多命中 38 条，在第六至十名少命中 116 条。

## 自适应回注

[原版 MGDCF](src/models/general/MGDCF.py) 在四步传播中使用固定回注比例 0.1。[自适应版](experiments/degree_extension/run.py) 对用户度数取 log(1+d)，减去中位数后用 tanh 压缩，再中心化并限制幅度。低活跃用户的邻域权重较高，活跃用户保留的初始信息较多。用户平均传播系数和物品传播系数均为 0.9。

Grocery 低活跃组含 6,724 人，训练期内最多与 4 件商品发生交互。该组占用户的 45.8%，贡献了验证集净增益的 92.0%。测试结果如下，数值为自适应版相对原版的 NDCG@10 增量，单位为百分点。

| 用户组 | 2024 | 2025 | 2026 | 三次平均 | 95% 置信区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 低活跃组 | +0.073 | +0.128 | +0.099 | **+0.100** | [−0.003, +0.206] |
| 其余用户 | −0.030 | −0.132 | −0.017 | −0.060 | [−0.147, +0.027] |
| 全部用户 | +0.017 | −0.013 | +0.036 | +0.013 | [−0.056, +0.082] |

低活跃组的增量比其余用户高 0.159 个百分点，组间差的 95% 置信区间为 [0.026, 0.297]。计算时先对每名用户的三个配对差取平均，固定种子 26，按用户进行 2,000 次有放回抽样。组间比较在各组内独立抽样，区间反映这三对模型下用户抽样的波动。MIND 验证集中，低活跃组和高活跃组分别提高 0.012 和 0.014 个百分点。

## 算法与实现

MGDCF 只用训练集构建用户与物品的二部图。合并重复边、加入自环并对称归一化后得到 $\hat A$。初始嵌入 $X$ 按标准差 $1/\sqrt{d}$ 做正态初始化。原版取 $\alpha=0.1$、$\beta=0.9$，由 $H^{(0)}=X$ 出发迭代四次。

$$
H^{(k)}=\beta\hat A H^{(k-1)}+\alpha X
$$

每个训练批次按当前权重重新扩散，评估时在同一拆分内复用扩散结果。用户和物品向量的内积作为排序分数。InfoBPR 对一条记录的正例及全部负例做联合 softmax，MultiBPR 对每个正负对分别计算 BPR 损失后取平均。训练负例从物品目录有放回抽取，排除用户的训练正例。输出正则化排除框架保留的两个 0 号节点。

LightGCN 沿用框架的无自环图，对零至四阶表示取平均。两个图模型共用 CSR 存储和[稀疏乘法](src/utils/graph.py)。BPRMF 直接使用框架实现。

## 数据

- **Grocery** 使用官方仓库提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5` 的完整 `train.csv`、`dev.csv` 和 `test.csv`。原文件中部分评估记录的 99 个负例位置有重复物品，保留原始候选及顺序。下载脚本统一使用 Windows 实验初次读取的 CRLF 换行符，使各平台生成的文件哈希一致。 [ReChorus Grocery](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food)
- **MIND-Large** 使用 Recommenders 项目提供的完整带标签 `MINDlarge_train.zip`、`MINDlarge_dev.zip`。预处理依照 ReChorus Notebook 对点击做迭代 5-core，前六个自然日作为训练。后续曝光按时间排序并从中间划分验证和测试，两份原始档案中的曝光记录用独立标识，时间相同的曝光按输入顺序排序。验证和测试保留训练中出现过的用户和物品。每条评估点击配 99 个不重复的负例，排除该用户在三份拆分中的已知正例。验证和测试的候选生成种子分别为 1 和 2。 [MIND 数据页](https://msnews.github.io/) · [原始档案](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89) · [ReChorus 预处理 Notebook](https://github.com/THUwangcy/ReChorus/blob/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/MIND_Large/MIND-large.ipynb)

数据脚本会校验原始文件 SHA-256，生成每份拆分的行数、用户数、物品数、哈希及候选审计记录。实验脚本在训练前再次验证拆分文件的哈希。仓库仅提供数据处理脚本和统计结果，MIND 数据按微软研究许可使用。 [微软研究许可](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf)

MIND 的 5-core 用户数和物品数与官方 Notebook 的历史输出一致。复查 Notebook 的连续曝光计数逻辑时，时间相同的点击会打散同一曝光，用快排复算得到 2 个跨验证集和测试集的曝光。这里让每次曝光在切分前只计数一次，核查结果为零重叠。原始档案、5-core、前六天训练和按时间划分两个评估集均沿用原协议。 [MIND 划分统计](results/data/MINDTOPK.json)

## 环境和运行

下载 ZIP 解压或通过 Git 克隆后，在项目根目录执行命令。以下是 Windows PowerShell 示例。主实验采用 Python 3.12.14、PyTorch 2.8.0、CUDA 12.8 和 RTX 4060 Laptop GPU。历史配置的本地版本号为 d2ef081，对应的公开实现见 [7eecfb5](https://github.com/xiaoyh56-cyber/MGDCF-ReChorus/tree/7eecfb533e5706803b4a9c398d2ecf01b6f57a92)。从 ZIP 运行时也会记录训练源码的 SHA-256。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
~~~

补充实验采用 Python 3.14.3 和 PyTorch 2.12.0 CPU。单独使用 CPU 环境时，在项目根目录另建虚拟环境。

~~~powershell
python -m venv .venv-cpu
$py = ".\.venv-cpu\Scripts\python.exe"
& $py -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-cpu.txt
& $py -m unittest discover -s tests -v
~~~

### 1. 准备数据与主实验

仅运行 Grocery 时只需执行第一条数据准备命令。MIND 数据也可提前放入 data/MIND_Large/raw/。脚本核验原始档案及各拆分的哈希值。

~~~powershell
& $py scripts/prepare_data.py grocery
& $py scripts/prepare_data.py mind
& $py scripts/run_experiments.py --output .scratch/reproduction/runs
& $py scripts/summarize_results.py --runs .scratch/reproduction/runs --output .scratch/reproduction
~~~

单独运行一个模型时添加 `--dataset grocery --model MGDCF`，CPU 运行主实验时再添加 `--gpu cpu`。六组主实验随附最终指标与配置。汇总脚本可直接用已有指标绘制柱状图，重跑生成六份 train.log 后还会绘制逐轮曲线。

### 2. 重跑 Grocery 消融和测试集配对实验

使用 CPU 环境运行。配对实验按验证集选模，载入最佳权重后再读取测试候选。中间结果写入 .scratch，汇总只输出聚合指标和七条逐轮曲线。

~~~powershell
& $py scripts/run_experiments.py --dataset grocery --model MGDCF --mg-loss multibpr --gpu cpu --output .scratch/reproduction/ablation
foreach ($seed in 2024, 2025, 2026) {
  foreach ($amp in "0", "0.05") {
    & $py experiments/degree_extension/run.py --dataset grocery --seed $seed --amplitude $amp --device cpu --evaluate-test
  }
}
& $py scripts/collect_grocery.py
& $py scripts/plot_loss.py --folder .scratch/supplement --out .scratch/loss.svg
~~~

执行 `& $py scripts/plot_loss.py` 可直接用仓库中的 `curves.csv` 重画图 3。中文图形需要微软雅黑、思源黑体、黑体或苹方等相应字体。补充实验的七次训练共记录 238 轮，包含一个 MultiBPR 模型以及三对原版和自适应模型。

### 3. 重跑两套验证集实验

使用 GPU 环境运行，不传 `--evaluate-test` 时只读训练和验证文件。已有配对结果会保留，重复训练前请先另存上次的 .scratch/degree_extension 或 .scratch/heldout 目录。

~~~powershell
foreach ($data in "grocery", "mind") {
  foreach ($seed in 2024, 2025, 2026) {
    foreach ($amp in "0", "0.05") {
      & $py experiments/degree_extension/run.py --dataset $data --seed $seed --amplitude $amp --device cuda
    }
  }
}
& $py experiments/degree_extension/paired_summary.py
~~~

## 引用与许可

- Hu, J., Hooi, B., Qian, S., Fang, Q., & Xu, C. (2024). *MGDCF: Distance Learning via Markov Graph Diffusion for Neural Collaborative Filtering*. IEEE Transactions on Knowledge and Data Engineering. [论文](https://arxiv.org/abs/2204.02338) · [DOI](https://doi.org/10.1109/TKDE.2023.3348537)
- 作者 PyTorch 实现用于核对公式、初始化及正则化。 [Torch-MGDCF a8755e5](https://github.com/CrawlScript/Torch-MGDCF/tree/a8755e5456d6d7aabd26907e6bb89efd835ff0a5)
- Li, J. et al. (2024). *ReChorus2.0: A Modular and Task-Flexible Recommendation Library*. ACM RecSys, 454–464. [ReChorus 源码](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) · [论文](https://arxiv.org/abs/2405.18058)

项目保留 ReChorus 的 MIT 许可证和版权声明。 [LICENSE](LICENSE)
