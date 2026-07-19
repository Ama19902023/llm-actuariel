# 🤖 LLM Actuariel — Fine-tuning Mistral 7B

Premier LLM open source spécialisé en actuariat français.
Fine-tuning de **Mistral 7B** avec **LoRA** sur un dataset IFRS 17 / Solvency II / ALM.

## 🎯 Objectif
Créer un modèle de langage spécialisé qui maîtrise :
- IFRS 17 (CSM, BEL, RA, BBA, PAA, VFA)
- Solvency II (SCR, MCR, ORSA, Piliers 1/2/3)
- ALM (Duration, Gap, Immunisation)
- Provisions techniques (PM, PSAP, IBNR)
- Embedded Value (VIF, MCEV, NBV)
- Code Python actuariel

## 🛠️ Stack technique
- **Modèle base** : Mistral 7B v0.1
- **Fine-tuning** : LoRA (PEFT) — 4-bit quantization
- **Dataset** : 20+ paires Q/R actuarielles (extensible)
- **GPU** : NVIDIA RTX 5060 8Go VRAM
- **Libs** : transformers, peft, trl, bitsandbytes

## 📊 Dataset
Dataset actuariel custom en français couvrant :
- Définitions et calculs IFRS 17
- Formule standard Solvency II
- Calculs ALM et duration
- Code Python actuariel (BEL, duration, SCR)

## 🚀 Installation
```bash
git clone https://github.com/Ama19902023/llm-actuariel.git
cd llm-actuariel
pip install -r requirements.txt

# Créer le dataset
python src/dataset.py

# Lancer le fine-tuning
python src/finetune.py
```

## 📈 Résultats
Comparaison avant/après fine-tuning sur questions actuarielles techniques.

## 🤗 Modèle sur HuggingFace
Disponible sur : huggingface.co/Ama19902023/mistral-actuariel

## 👤 Auteur
Amine Meddour — Actuaire Senior | IFRS 17 | Solvency II | IA