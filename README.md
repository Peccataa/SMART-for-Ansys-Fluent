# SMART-for-Ansys-Fluent

Self-learning Mesh Adaptation by Reinforcement Training (SMART) is a reinforcement learning (RL) based framework for adaptive mesh refinement (AMR) in computational fluid dynamics (CFD) simulations building upon the [pyfluent](https://github.com/ansys/pyfluent) and [pytorch](https://github.com/pytorch/pytorch). It autonomously learns a mesh refinement strategy that balances simulation accuracy, numerical stability, and computational efficiency. SMART is especially designed for a CFD-DEM framework using Ansys Fluent coupled with EDEM and to generalize across different scales and operating conditions.

SMART 是一个基于[pyfluent](https://github.com/ansys/pyfluent)和[pytorch](https://github.com/pytorch/pytorch)构建的强化学习（RL）自适应网格（AMR）框架，用于计算流体力学（CFD）仿真设计。它能够自主学习网格加密策略，在保证仿真精度和数值稳定性的同时优化计算效率。SMART 专为采用Ansys Fluent与EDEM耦合的CFD-DEM框架设计，并可在不同尺度和操作条件下实现泛化能力。

# Key Features | 功能特点

Reinforcement Learning Agent：智能体自主学习 AMR 策略，无需人工阈值

Adaptive Mesh Refinement (AMR)：动态优化网格分布，提高精度与效率

CFD Solver Integration：与 Fluent 求解器实时耦合

Statistical Robustness：基于统计流场特征进行决策，减少瞬时扰动影响

# File Description | 文件说明

model.bin - A pretrained model specifically trained for the dense-phase region of supercritical water fluidized bed reactors (SCWFBR). It can be directly used for evaluation or fine-tuning.

model.bin - 一个预训练模型案例，专门为超临界水流化床（SCWFBR）的密相区数值计算训练

runthis.py - The main source code. Supports two modes: train for training a new RL agent, and eval for evaluating a pretrained model. Parameters can be customized within the script.

runthis.py - 源代码主文件，支持 train（训练智能体）和 eval（评估预训练模型）两种模式，参数可在脚本内自定义。


This repository contains the source code and pre-trained models used in the following study.

本仓库提供了以下研究所使用的源代码及预训练模型。

Su, H., Zhang, J., Jin, H., & Guo, L. (2027). Deep reinforcement learning-driven mesh adaptation for supercritical water fluidized bed simulations. *Chemical Engineering Science*, 338, 125053.

https://doi.org/10.1016/j.ces.2026.125053
