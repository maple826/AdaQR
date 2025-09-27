<div align="center">

# Your Dense Retriever is Secretly an Expeditious Reasoner

<em></em>

<!-- BADGES -->
<!-- local repository, no metadata badges. -->

<!-- <a href="https://huggingface.co/TongSearch">
    <img alt="Model" src="https://img.shields.io/badge/🤗%20HuggingFace-TongSearch-blue">
</a>
<a href="https://bigai-nlco.notion.site/TongSearch-QR-Reinforced-Query-Reasoning-for-Retrieval-Tasks-1d6df56b182c80349d71ebfca4c55c1d">
	<img alt="Paper" src="https://img.shields.io/badge/Website-TongSearch-yellow.svg">
</a>
<a href="https://arxiv.org/abs/2506.11603">
	<img alt="Paper" src="https://img.shields.io/badge/Arxiv-2506.11603-red.svg">
</a>
<a href="https://github.com/bigai-nlco/TongSearch-QR/blob/main/LICENSE">
	<img alt="License" src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT">
</a> -->
</div>

<p align="center">
  <img src="assets/overview.jpg" width="80%">
</p>

## 💥 Highlights

In this work, we propose **Adaptive Query Reasoning (AdaQR)** , a hybrid query rewriting framework based on the observation that **for part of queries, the semantic transformation induced by LLM reasoning manifest as systematic, structured transformation in the embedding**. Within this framework, a **Reasoner Router** dynamically directs each query to either fast dense reasoning or deep LLM reasoning. The dense reasoning is achieved by the **Dense Reasoner**, which performs LLM-style reasoning directly in the embedding space, enabling a controllable trade-off between efficiency and accuracy. Experiments on large-scale retrieval benchmarks BRIGHT show that AdaQR reduces reasoning cost by **28%** while preserving—or even improving—retrieval performance by **7%** across 17 widely-used LLMs and 5 embedding models.

<p align="center">
   <img src="assets/mainres.jpg" width="59%">
   <img src="assets/pca3d.jpg" width="35%">
</p>

## 🎯 Usage

### Installation

Install dependencies:
```bash
❯ git clone https://github.com/maple826/AdaQR
❯ cd AdaQR
❯ conda env create -f environment.yml
❯ conda activate AdaQR
```

### Download Models and Datasets

```bash
# Download Embdding Models, take BGE-M3 as an example.
> huggingface-cli download --resume-download BAAI/bge-m3 --local-dir ./bge-m3
# Download BRIGHT Benchmark Datasets
> huggingface-cli download --repo-type dataset --resume-download xlangai/BRIGHT --local-dir ./BRIGHT
```
You can download our queries rewritten by 17 widely-used LLMs in BEIGHT and StackExchange from [BRIGHT_reasoned](https://drive.google.com/file/d/1pX311L5u86q5FSNnx7WP3CELp7qGokhh/view?usp=sharing) and [StackExchange_reasoned](https://drive.google.com/file/d/1OvWKqAJTzFck-xLt7TWIrRQYo-QCRUzd/view?usp=sharing) and place them in the `AdaQR/BRIGHT` directory after unzipping.

### Run Dense Retriever
Including both pre-training and fine-tuning stage
```bash
> python run_DenseReasoner.py --rewrite_llm deepseekr1 --embedding_model bge-m3
```

### Run AdaQR
Train Dense Reasoner first and then run AdaQR
```
> python run_DenseReasoner.py --rewrite_llm deepseekr1 --embedding_model bge-m3
> python run_AdaQR.py --rewrite_llm deepseekr1 --embedding_model bge-m3 --dataset BRIGHT --threshold 
```

### Arguments
|||
|-|-|
| rewrite_llm | The name of the LLM to be used for query rewriting. Currently, we support 17 widely-used LLMs:["deepseekr1", "deepseekv3", "glm4", "glmz1", "kimi", "llama8b", "llama70b", "mixtral7b", "mixtral8x7b" "qwen4b", "qwen8b", "qwen14b", "qwen32b", "r1_llama70b", "r1_qwen7b", "r1_qwen14b", "r1_qwen32b"]|
| embedding_model | The name of the embedding model to be used for query embedding. Currently, we support 5 embedding models: ["bge-large-en-v1.5", "bge-m3", "Qwen3-Embedding-0.6B", "Qwen3-Embedding-4B", 'ReasonIR-8B"]|
| threshold | The threshold for Router Reasoner in AdaQR. We set 0.75 for BGE-Large, 0.7 for BGE-M3 and ReasonIR-8B, 0.6 for Qwen3-Embedding-0.6B and Qwen3-Embedding-4B|

## Acknowledgements
We follow the implementation of [xlang-ai/BRIGHT](https://github.com/xlang-ai/BRIGHT) for evaluation.
## Citation
If you find our work helpful, please cite us:
```citation

```