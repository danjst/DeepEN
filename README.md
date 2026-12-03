# DeepEN: Deep Reinforcement Learning for Personalized Enteral Nutrition in Critical Care

This repository contains the implementation of DeepEN, a deep reinforcement learning framework for personalized enteral nutrition (EN) recommendations in critically ill patients.

DeepEN leverages offline reinforcement learning to optimize the administration of calories, protein, and water based on patient-specific clinical states. Developed and evaluated using the MIMIC-IV database, the framework aims to improve clinical outcomes by learning personalized nutrition strategies from retrospective ICU data.

Repository Structure

The main/ directory contains the core implementation:

File	Description
dataset_discrete.py	Data loading and preprocessing for discrete patient trajectories and treatment actions.
train_main.py	Main entry point for training the DeepEN model.
trainer.py	Training procedures and optimization logic.
policy_main.py	Policy implementation and generation of treatment recommendations.
importance_sampling_eval.py	Off-policy evaluation using importance sampling methods.
setting.py	Model configurations and hyperparameter settings.
utils_main.py	Utility functions supporting training and evaluation.

Methodology

DeepEN employs a deep reinforcement learning framework to learn personalized nutrition policies from retrospective ICU trajectories.

* State space: Patient demographics, physiological measurements, laboratory results, and clinical characteristics.
* Action space: Discretized combinations of calorie, protein, and water administration.
* Reward function: Incorporates clinical outcomes and intermediate physiological indicators.
* Evaluation: Off-policy evaluation and retrospective outcome analyses.

Usage

The primary scripts for model training, policy generation, and evaluation are:

python main/train_main.py
python main/policy_main.py
python main/importance_sampling_eval.py

Data preprocessing and configuration may be required before execution. Access to the MIMIC-IV dataset is subject to PhysioNet credentialing and data-use requirements.

Citation

If you use this code in your research, please cite the corresponding DeepEN publication in the Journal of Biomedical Informatics.

Disclaimer

This repository is intended for academic research purposes only. The proposed treatment recommendations have not been prospectively validated and should not be used for clinical decision-making.
