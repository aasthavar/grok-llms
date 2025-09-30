# grok-llms

A personal research log to learn and implement the core concepts behind large language models (LLMs): Pre-training, Continual Pre-training, Fine-tuning, Distillation, RLHF, Evaluation, and Inference.

This repository is structured as topic-wise mini research projects. Each folder is self-contained with experiments, results, and notes. The goal is to build a strong applied research foundation.

## Repo Structure

- `01-context-engineering/` → prompting strategies  
- `02-pretrain/` → train GPT-2, LLaMA, Mistral from scratch, deepseek experiments  
- `03-continual-pretrain/` → experiments like Low-resource behavior simulation, knowledge cutoff sensitivity  
- `04-finetune/` → domain adaptation, catastrophic forgetting  
- `05-distill/` → distillation techniques and experiments  
- `06-rlhf/` → preference ranking, critique + revision  
- `07-evaluate/` → metrics, benchmarks, evaluation pipelines  
- `08-inference/` → sampling strategies, multi-framework inference (vLLM, SGLang, TensorRT-LLM)  
- `docs/` → Meta notes: experiment tracking, reproducibility, roadmap  

---

## Goals

- Learn by building: reimplement, test, and extend core algorithms.  
- Track experiments systematically with configs, results, and logs.  
- Practice applied research workflow: hypothesis → experiment → result → reflection.  

---

## Workflow

1. Pick a topic (for example, `02-pretrain/gpt2`).  
2. Explore using notebooks.  
3. Formalize experiments into scripts.  
4. Save configs and results in the topic folder.  
5. Document insights in `notes.md`.
