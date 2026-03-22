# LECTagger: LLM-Enhanced Two-Stage Contrastive Learning for Rapid Recognition of Chinese HPO Terms

This repository contains the implementation of **LECTagger**, an end-to-end framework for automatic recognition and normalization of Human Phenotype Ontology (HPO) terms from Chinese clinical texts.

## Repository Structure
```
LecTagger/
├── data/
│   ├── ehr_texts/          # Clinical text data (training/test sets)
│   ├── hpo_terms/          # HPO/CHPO ontology files
│   └── training_data/      # Generated training data for contrastive learning
├── ori_data/               # Raw data backups
├── ori_models/             # Pre-trained or baseline models
├── saved_models/           # Trained LECTagger models
├── src/
│   ├── Simcse/             # Contrastive learning implementation
│   └── Tagger/             # Dictionary processing, data generation, and inference
└── requirements.txt        # Python dependencies
```

## Setup

Create and activate the Conda environment:
```bash
conda create -n lec_test python=3.10
conda activate lec_test
pip install -r requirements.txt
```

## Data Preparation

### Step 1: Extract HPO/CHPO Information

Process the ontology data to build the initial and LLM-enhanced dictionaries:
```bash
cd LecTagger/src/Tagger
python HPOProcessor.py
```

### Step 2: Generate Stage I Training Data

Create contrastive learning triplets for the coarse-grained stage:
```bash
python DatasetBuilder.py --step 1 --neg_num_1 10 --split_ratio_1 0.9
```
**Arguments:**
- `--step 1`: Stage I data generation
- `--neg_num_1`: Number of negative samples per positive pair
- `--split_ratio_1`: Train/validation split ratio

## Model Training

### Stage I: Coarse-grained Contrastive Learning

Train the initial model using the SimCSE architecture:
```bash
cd LecTagger/src/Simcse
CUDA_VISIBLE_DEVICES=0 nohup python simcse_sup.py --epoch 1 --lr 1e-4 > train_step1.log 2>&1 &
tail -f train_step1.log
```

**Configuration:**
- Epochs: 1
- Learning rate: 1e-4
- Batch size: 128 (default in script)

### Hard Negative Mining

Use Stage I model to generate candidate predictions and construct fine-grained training data:

```bash
cd LecTagger/src/Tagger
# Run inference on training data
CUDA_VISIBLE_DEVICES=0 python test_model.py \
--thresholds 0.8 \
--model_dir bert-base-chinese-step1-coarse \
--model_name simcse_sup_epoch0_batchfinal  \
--data_file ../../data/ehr_texts/pedehr/train_data.json \
--output_dir ../../outputs/rarebench/train/

# Enhance with LLM-based hard negative filtering
python ClinicalEnhancer.py

# Generate Stage II training data
python DatasetBuilder.py --step 2 --neg_num_2 5  --split_ratio_2 1.0
```

**Arguments:**
- `--step 2`: Stage II data generation
- `--neg_num_2`: Number of negative samples
- `--split_ratio_2`: Train/validation split

### Stage II: Fine-grained Contrastive Learning

Fine-tune the model on hard negative samples:

```bash
cd LecTagger/src/Simcse
CUDA_VISIBLE_DEVICES=0 nohup python simcse_sup.py --epoch 5  --lr 1e-5 > train_step2.log 2>&1 &
tail -f train_step2.log
```

## Inference
After training, run inference on test data:
```bash
cd LecTagger/src/Tagger
CUDA_VISIBLE_DEVICES=0 python test_model.py \
--thresholds 0.95 0.96 0.97 \
--model_dir bert-base-chinese-step2-fine \
--model_name simcse_sup_epoch4_batchfinal \
--data_file ../../data/ehr_texts/pedehr/test_data.json \
--output_dir ../../outputs/results/
```

## Results

LECTagger achieves state-of-the-art performance on both the PedEHR dataset (900 real-world pediatric EHRs) and the RareBench benchmark:

| Dataset | Micro-F1 | Macro-F1 |
|---------|----------|----------|
| PedEHR  | 76.75%   | 77.41%   |
| RareBench | 52.11% | 51.46% |

For detailed experimental results and ablation studies, please refer to our paper.

## License
This project includes code adapted from the following open-source repository:

- **SimCSE-Chinese** (jjljkjljk, https://github.com/jjljkjljk/SimCSE-Chinese): MIT License
