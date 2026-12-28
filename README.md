# FineWeb-Edu · 300k 分词器 · 50M 模型

本目录保留了最近一轮官方 `sample-10BT` 去重训练所用的文件，以及自采 `sample-520BT` 的采样和去重脚本。两份数据来源不同。所有命令从本目录开始，沿用容器中的 Python 环境。

## 官方 10BT 去重训练

将官方 14 个 Parquet 分片放到本目录的 `fineweb-edu/sample-10BT/`。容器上的原始分片位于 `~/pretraining/fineweb-edu/sample-10BT/`。已有去重分片时，可直接将它们放到 `fineweb-edu/sample-10BT-dedup/` 并跳过去重。目录中没有打包训练数据。

**1. 按文档全文做 SHA-256 去重**

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/.venvs/fineweb-edu-prepare/bin/python nanoGPT/data/fineweb_edu/dedup_10BT.py
```

输出目录由脚本创建。原实验用 14 个进程，9,672,101 篇文档保留 9,268,156 篇。

**2. 分词并生成训练文件**

```bash
(
  cd nanoGPT
  export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
  ~/.venvs/fineweb-edu-prepare/bin/python data/fineweb_edu/sample-10BT-dedup/300k/prepare.py
)
```

`prepare.py` 相对工作目录读取数据和 `tokenizers/o200k-split-300k/tokenizer.json`。打乱种子为 2357，验证集比例为 0.0005，每篇末尾追加 EOS 1。输出与脚本同目录，已有同名 bin 会被覆盖。原实验的 `train.bin` 和 `val.bin` 分别有 8,756,992,082 和 4,553,748 个 uint32 token。训练读取的 `meta.pkl` 已随包保留，词表大小为 300,000。

**3. 训练**

```bash
bash train.sh
```

`train.sh` 根据首轮启动命令整理，使用容器环境 `fineweb50m`、GPU 3–6、seed 1337 和离线 W&B。它检查两个 bin 的字节数并创建新的输出目录，已有同名目录时停止。直接使用原配置文件会默认指向早期 520BT 数据，因此启动命令通过 `configurator.py` 覆盖数据路径、输出目录和运行名。

`nanoGPT/train_300k.py` 加载 `nanoGPT/model.py` 和 `nanoGPT/config/train_fineweb_50m_300k_lr2e-2.py`。模型为 16 层、8 头、512 维，约 50M 非嵌入参数。每步 524,288 个 token，共 19,209 步。日志、逐步指标、检查点及离线 W&B 写入 `nanoGPT/out-fineweb-10BT-dedup-50m-300k-lr2e-2/`。

## 独立的 520BT 采样与去重

`sample.py` 从 `fineweb-edu/data/*/*.parquet` 按文档采样，rate 为 0.4，seed 为 42，128 个任务、32 个 worker。输出到 `fineweb-edu/sample-520BT/`。`dedup.py` 使用 32 个进程，输出到 `fineweb-edu/sample-520BT-dedup/`。这两步不生成官方 10BT 子集。

```bash
~/.venvs/fineweb-edu-sample/bin/python nanoGPT/data/fineweb_edu/sample.py
~/.venvs/fineweb-edu-prepare/bin/python nanoGPT/data/fineweb_edu/dedup.py
```

## 原环境的主要版本

| 环节 | 环境 |
|---|---|
| 采样 | Python 3.14.10、DataTrove 0.11.0、PyArrow 27.0.0、NumPy 2.5.5 |
| 去重与分词 | Python 3.11.18、PyArrow 26.0.1、NumPy 2.4.6、datasets 5.2.0、transformers 5.27.1、tokenizers 0.23.3、tqdm 4.70.1 |
| 训练 | Python 3.11.18、PyTorch 2.9.1+cu128、NumPy 2.4.6、wandb 0.31.3 |

原 Python 文件未改动。10BT 去重脚本取自原运行目录 `.runs/dedup-10BT.P8zR64HR/dedup.py`，在此改名为 `dedup_10BT.py`。保留原目录层级以兼容相对路径。未包含其他分词器、分析脚本、环境本体、缓存和训练产物。
