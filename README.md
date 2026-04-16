# EmoHealth-Barriers

**Emotional and social barriers to online health information seeking: A cross-platform analysis using the GoEmotions taxonomy**

## Overview

This repository contains the data processing, emotion detection, and analysis pipeline for studying how fear, stigma, mistrust, and other emotional states precede health information seeking behavior in online communities. The project uses a corpus of 2M+ health-related posts from multiple platforms (Reddit, Healthboards, etc.) and the GoEmotions 27-label taxonomy to quantify emotional barriers.

## Research Goal

Identify which emotional barriers are most common before users ask health questions online, and how these barriers vary across platforms and topics. Findings will inform the design of empathic AI systems for health communication.

## Key Components

- `data/` – Scripts for collecting, cleaning, and combining posts from multiple platforms
- `emotion_model/` – Fine-tuning BERT/RoBERTa/MentalBERT on GoEmotions (27 emotion labels)
- `analysis/` – Frequency ranking, cross-platform comparison, emotion co-occurrence, response correlation
- `results/` – Figures, tables, and emotion prevalence rankings

## Emotion Labels (GoEmotions)

_admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise_

## Required Datasets

| Dataset | Purpose |
| :--- | :--- |
| GoEmotions (58k Reddit comments) | Training emotion classifier |
| Dreaddit (187k posts) | Domain adaptation (stress/mental health) |
| Reddit Mental Health Dataset | Additional pre-training |
| Our 2M health posts (private) | Target analysis |

## Models Evaluated

- BERT / DistilBERT
- RoBERTa
- MentalBERT / MentalRoBERTa (recommended for health domain)

## Key Analyses

- Emotion frequency ranking in information-seeking posts
- Cross-platform emotion comparisons
- Emotion co-occurrence networks
- Correlation between poster emotion and response quality

## License

MIT (for code). Data under original terms.

## Citation

If you use this code or approach, please cite: (to be added)

## Running the project 
1- In terminal , run pip install pandas pyarrow   
2-In terminal  , run python process_goemotions.py
3-In terminal  , run python preprocess_goemotions.py