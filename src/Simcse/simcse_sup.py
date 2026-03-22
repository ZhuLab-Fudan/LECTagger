# -*- encoding: utf-8 -*-
import argparse
import os
from typing import List
from datetime import datetime

import jsonlines
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from configs import POOLING, BERT, MODEL_DIR, SAVE_DIR, TRAIN_DIR
from Dataset import TrainDataset, TestDataset
from SimcseModel import SimcseModel

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------- 基本参数 ----------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--model_name", type=str, default="simcse_sup_epoch0_batchfinal")  # for step2
    return parser.parse_args()


# ---------------- 工具函数 ----------------
def get_save_path(epoch, model_dir, batch_idx):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = str(os.path.join(SAVE_DIR, model_dir))
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    return os.path.join(save_dir, f"simcse_sup_epoch{epoch}_batch{batch_idx}_{timestamp}.pt")


def load_data(name: str, path: str) -> List:
    def load_tuple_data(path):
        with jsonlines.open(path, 'r') as f:
            return [(line['origin'], line['pos'], line['neg']) for line in f]

    def load_lqcmc_data(path):
        with open(path, 'r', encoding='utf8') as f:
            return [line.strip().split('\t')[0] for line in f]

    def load_sts_data(path):
        with open(path, 'r', encoding='utf8') as f:
            return [(line.split("||")[0], line.split("||")[1], line.split("||")[2].strip('\n')) for line in f]

    assert name in ["snli", "lqcmc", "hpo", "sts"]
    if name == 'snli' or name == 'hpo':
        return load_tuple_data(path)
    return load_lqcmc_data(path) if name == 'lqcmc' else load_sts_data(path)


# ---------------- 损失函数 ----------------
def simcse_sup_loss(y_pred: torch.Tensor) -> torch.Tensor:
    y_true = torch.arange(y_pred.shape[0], device=DEVICE)
    use_row = torch.where((y_true + 1) % 3 != 0)[0]
    y_true = (use_row - use_row % 3 * 2) + 1
    sim = F.cosine_similarity(y_pred.unsqueeze(1), y_pred.unsqueeze(0), dim=-1)
    sim = sim - torch.eye(y_pred.shape[0], device=DEVICE) * 1e12
    sim = torch.index_select(sim, 0, use_row)
    sim /= 0.05
    loss = F.cross_entropy(sim, y_true)
    return loss


# ---------------- 评估函数 ----------------
def eval_dev(model, dataloader) -> float:
    model.eval()
    sim_tensor = torch.tensor([], device=DEVICE)
    label_array = np.array([])
    with torch.no_grad():
        for source, target, label in dataloader:
            source_input_ids = source['input_ids'].squeeze(1).to(DEVICE)
            source_attention_mask = source['attention_mask'].squeeze(1).to(DEVICE)
            source_token_type_ids = source['token_type_ids'].squeeze(1).to(DEVICE)
            source_pred = model(source_input_ids, source_attention_mask, source_token_type_ids)
            target_input_ids = target['input_ids'].squeeze(1).to(DEVICE)
            target_attention_mask = target['attention_mask'].squeeze(1).to(DEVICE)
            target_token_type_ids = target['token_type_ids'].squeeze(1).to(DEVICE)
            target_pred = model(target_input_ids, target_attention_mask, target_token_type_ids)
            sim = F.cosine_similarity(source_pred, target_pred, dim=-1)
            sim_tensor = torch.cat((sim_tensor, sim), dim=0)
            label_array = np.append(label_array, np.array(label))
    return spearmanr(label_array, sim_tensor.cpu().numpy()).correlation


# ---------------- 训练函数 ----------------
def train(model, train_dl, dev_dl, optimizer, epoch):
    model.train()
    global best
    early_stop_batch = 0
    scaler = torch.cuda.amp.GradScaler()  # 混合精度
    for batch_idx, source in enumerate(train_dl, start=1):
        real_batch_num = source.get('input_ids').shape[0]
        input_ids = source.get('input_ids').view(real_batch_num * 3, -1).to(DEVICE)
        attention_mask = source.get('attention_mask').view(real_batch_num * 3, -1).to(DEVICE)
        token_type_ids = source.get('token_type_ids').view(real_batch_num * 3, -1).to(DEVICE)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            out = model(input_ids, attention_mask, token_type_ids)
            loss = simcse_sup_loss(out)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if batch_idx % 80 == 0:
            logger.info(f'loss: {loss.item():.4f}')
            corrcoef = eval_dev(model, dev_dl)
            model.train()
            logger.info(f"corrcoef: {corrcoef:.4f} in batch: {batch_idx}")
            # if best < corrcoef:
            #     early_stop_batch = 0
            #     best = corrcoef
            #     save_path = get_save_path(epoch, batch_idx)
            #     torch.save(model.state_dict(), save_path)
            #     logger.info(f"higher corrcoef: {best:.4f} in batch: {batch_idx}, save model")
            #     continue
            # early_stop_batch += 1
            # if early_stop_batch == 10:
            #     logger.info(f"early stop at batch {batch_idx}")


def main(args):
    os.makedirs(SAVE_DIR, exist_ok=True)

    model_path = str(os.path.join(MODEL_DIR, BERT))
    logger.info(f'device: {DEVICE}, pooling: {POOLING}, model path: {model_path}')
    tokenizer = BertTokenizer.from_pretrained(model_path)
    if args.step == 1:
        HPO_TRAIN = os.path.join(TRAIN_DIR, 'step1', 'hpo_train.txt')
        HPO_DEV = os.path.join(TRAIN_DIR, 'step1', 'hpo_dev.txt')
        model_dir = "bert-base-chinese-step1-coarse"
    else:
        HPO_TRAIN = os.path.join(TRAIN_DIR, 'step2', 'hpo_train.txt')
        HPO_DEV = os.path.join(TRAIN_DIR, 'step1', 'hpo_dev.txt')  # 用 step 1 的验证集，确保分数不下降
        model_dir = "bert-base-chinese-step2-refined"
    # load data
    train_data = TrainDataset(load_data('hpo', HPO_TRAIN), tokenizer)
    dev_data = TestDataset(load_data('sts', HPO_DEV), tokenizer)
    train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    dev_dataloader = DataLoader(dev_data, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    # load model
    model = SimcseModel(pretrained_model=model_path, pooling=POOLING)
    model.to(DEVICE)
    if args.step == 2:
        save_path = str(os.path.join(SAVE_DIR, "bert-base-chinese-step1-coarse"))
        CHECK_POINT = [model for model in os.listdir(save_path) if args.model_name in model][0]
        model.load_state_dict(torch.load(os.path.join(save_path, CHECK_POINT), map_location=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epoch):
        logger.info(f'epoch: {epoch}')
        train(model, train_dataloader, dev_dataloader, optimizer, epoch)
        torch.save(model.state_dict(), get_save_path(epoch, model_dir, 'final'))
    logger.info(f'train is finished')


if __name__ == '__main__':
    best = 0
    main(parse_args())
'''
CUDA_VISIBLE_DEVICES=0 nohup python simcse_sup.py > train_step1.log 2>&1 &
tail -f train_step1.log
'''