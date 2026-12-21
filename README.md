<p align="center">
  <img src="assets/gridgt.svg" width="320" alt="GridGT">
</p>

<p align="center">
  <a href="#quick-start"><img src="assets/start.svg" alt="Quick start"></a>
  <a href="https://github.com/PowerGraph-Datasets/PowerGraph-Node"><img src="assets/data.svg" alt="PowerGraph-Node"></a>
  <a href="https://huggingface.co/Ethan-Bei/GridGT-Checkpoints"><img src="assets/weights.svg" alt="Hugging Face"></a>
</p>

GridGT is a physics-informed graph transformer for power flow (PF) and optimal power flow (OPF) prediction.

## <img src="assets/code.svg" width="32" height="26" alt="">Codebase

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/github-dark.svg">
    <img src="assets/github.svg" width="21" alt="GitHub"></picture>&nbsp;
  This repository includes the <a href="gridgt.py">GridGT model</a>, <a href="data.py">data loader</a>, and scripts for <a href="train.py">training</a> and <a href="evaluate.py">evaluation</a>.
</p>

<p>
  <img src="assets/huggingface.svg" width="21" alt="Hugging Face">&nbsp;
  We provide pretrained checkpoints on <a href="https://huggingface.co/Ethan-Bei/GridGT-Checkpoints">Hugging Face</a>.
</p>

## <img src="assets/rocket.svg" width="32" height="26" alt="">Quick start

### <img src="assets/package.svg" width="28" height="22" alt="">Install

The commands below use Python 3.10 and CUDA 12.4. For CPU, set `BUILD=cpu` and omit `--device cuda:0`.

```bash
git clone https://github.com/YuanchenBei/GridGT.git
cd GridGT
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

BUILD=cu124
python -m pip install torch==2.5.1 --index-url "https://download.pytorch.org/whl/$BUILD"
python -m pip install torch-scatter==2.1.2 --only-binary=:all: \
    -f "https://data.pyg.org/whl/torch-2.5.1+$BUILD.html"
python -m pip install -r requirements.txt
```

### <img src="assets/download.svg" width="28" height="22" alt="">Download the data

Download [PowerGraph-Node](https://github.com/PowerGraph-Datasets/PowerGraph-Node) from [Figshare](https://ndownloader.figshare.com/files/46619152).

```bash
mkdir -p dataset
curl -fL --retry 3 -o dataset/dataset_pf_opf.zip https://ndownloader.figshare.com/files/46619152
for grid in ieee24 ieee39 ieee118 uk; do
    mkdir -p "dataset/$grid/raw"
    unzip -jnq dataset/dataset_pf_opf.zip "$grid/$grid/raw/*.mat" -d "dataset/$grid/raw"
done
```

### <img src="assets/chip.svg" width="28" height="22" alt="">Train

Choose a grid (`ieee24`, `ieee39`, `ieee118`, `uk`) and a task (`pf`, `opf`).
For example, the following command trains GridGT for power flow prediction on IEEE24.

```bash
python train.py --grid ieee24 --task pf --device cuda:0
```

This run saves `best.pth`, `run.json` and `result.json` in `runs/ieee24_pf/`.

### <img src="assets/chart.svg" width="28" height="22" alt="">Evaluate

To evaluate a trained model, keep `run.json` alongside `best.pth`.

```bash
python evaluate.py --grid ieee24 --task pf --weights runs/ieee24_pf/best.pth
```

To skip training, download a checkpoint from [Hugging Face](https://huggingface.co/Ethan-Bei/GridGT-Checkpoints).

```bash
curl -fL --retry 3 -O https://huggingface.co/Ethan-Bei/GridGT-Checkpoints/resolve/main/ieee24_pf.pth
python evaluate.py --grid ieee24 --task pf --weights ieee24_pf.pth
```
