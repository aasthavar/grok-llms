# Experiment Tracking

This document outlines how experiments are logged, tracked, and reproduced across topics.

## Structure

- Each topic has its own `results/` folder.  
- Each experiment should have:
  - Config file (hyperparameters, dataset info)
  - Script or notebook that ran the experiment
  - Logs and metrics saved in `results/`
  - Notes in `notes.md`

## Guidelines

1. Name experiment folders consistently, e.g., `exp001_gpt2_small`.  
2. Include all hyperparameters in config files for reproducibility.  
3. Track performance metrics over training steps.  
4. Keep detailed notes on observations, failures, and lessons learned.
