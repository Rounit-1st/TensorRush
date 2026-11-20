# TensorRush

A lightweight LLM inference engine inspired by vLLM, built to understand and optimize large language model inference.

## Features

- Continuous batching and request scheduling
- KV cache management and prefix caching
- Tensor parallelism
- CUDA graph optimization
- PyTorch compilation
- Efficient GPU memory utilization

## Installation

```bash
git clone https://github.com/Rounit-1st/TensorRush
cd TensorRush
pip install -e .
```

## Model Setup

Download the Qwen3-0.6B model weights:

```bash
hf download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B
```

## Usage

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/model",
    enforce_eager=True,
    tensor_parallel_size=1
)

params = SamplingParams(
    temperature=0.6,
    max_tokens=256
)

outputs = llm.generate(["Hello, world!"], params)

print(outputs[0]["text"])
```

## Benchmarking

```bash
python bench.py
```

Performance is evaluated based on inference throughput, execution time and GPU memory utilization.

## Tech Stack

Python, PyTorch, CUDA, Triton.

## Reference

[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)