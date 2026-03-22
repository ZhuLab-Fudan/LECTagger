# -*- coding: utf-8 -*-

import argparse
import os
import torch
from datetime import datetime
from HPOProcessor import HPOProcessor
from DictLoader import DictLoader
from transformers import BertTokenizer
from SimcseModel import SimcseModel
from configs import MODEL_DIR, BERT, SAVE_DIR, POOLING
from HybridTagger import HybridTagger
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", default=[0.95])
    # parser.add_argument("--pattern", type=str, default="")
    parser.add_argument("--model_dir", type=str, default="bert-base-chinese-step2-refined")
    parser.add_argument("--model_name", type=str, default="simcse_sup_epoch4_batchfinal")
    parser.add_argument("--data_file", type=str, default="../../data/ehr_texts/rarebench/test_data.json")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="../../outputs/rarebench/test/")
    parser.add_argument("--max_cache", type=int, default=50000)
    return parser.parse_args()


def test_model(args):
    model_path = str(os.path.join(MODEL_DIR, BERT))
    save_path = str(os.path.join(SAVE_DIR, args.model_dir))
    CHECK_POINT = [model for model in os.listdir(save_path) if args.model_name in model][0]
    MODEL_FILE = os.path.join(save_path, CHECK_POINT)
    CACHE_DIR = os.path.join(save_path, "cache", f"{args.model_name.replace('simcse_sup_', '')}")
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    bert_tokenizer = BertTokenizer.from_pretrained(model_path)
    bert_model = SimcseModel(pretrained_model=model_path, pooling=POOLING)
    bert_model.to(DEVICE)
    bert_model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE), strict=False)
    bert_model.eval()

    hpo_processor = HPOProcessor()
    tagger = HybridTagger(hpo2id_dict=hpo_processor.ori_chpo2id_dict.data,
                          abbr2id_dict=hpo_processor.invert_abbr_dict.data,
                          batch_size=args.batch_size, tokenizer=bert_tokenizer, model=bert_model,
                          device=DEVICE, cache_dir=CACHE_DIR, max_cache=args.max_cache)

    test_data = DictLoader(args.data_file).data
    all_keys, all_texts = [], []
    for threshold in args.thresholds:
        for key, info in test_data.items():
            all_keys.append(key)
            all_texts.append(info["text"])
        if 'wo_all' in args.output_dir:
            results = tagger.batch_tagging(all_texts, sim_threshold=threshold, neg=False, nested=False)
        elif 'wo_neg' in args.output_dir:
            results = tagger.batch_tagging(all_texts, sim_threshold=threshold, neg=False, nested=True)
        elif 'wo_nested' in args.output_dir:
            results = tagger.batch_tagging(all_texts, sim_threshold=threshold, neg=True, nested=False)
        else:
            results = tagger.batch_tagging(all_texts, sim_threshold=threshold, neg=True, nested=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        step = "step1" if "step1" in args.model_dir else "step2"
        output = DictLoader(
            os.path.join(args.output_dir, step, f"{args.model_name}_{threshold}/output_{timestamp}.json"))
        for key, result in zip(all_keys, results):
            output.data[key] = result
        output.save()
        print(f"Threshold {threshold} done.")


if __name__ == '__main__':
    test_model(parse_args())
