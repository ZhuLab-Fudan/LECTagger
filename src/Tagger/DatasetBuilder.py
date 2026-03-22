# -*- encoding: utf-8 -*-
import argparse
import os
import jsonlines
import random
from tqdm import tqdm
from configs import TRAIN_DIR, ROOT_NODES
from DictLoader import DictLoader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=0.8)
    parser.add_argument("--model_name", type=str, default="simcse_sup_epoch0_batchfinal")
    parser.add_argument("--neg_num_1", type=int, default=10)
    parser.add_argument("--neg_num_2", type=int, default=5)
    parser.add_argument("--split_ratio_1", type=float, default=0.9)
    parser.add_argument("--split_ratio_2", type=float, default=1.0)
    return parser.parse_args()


class DataBuilder:
    def __init__(self, args, processor):
        self.args = args
        self.processor = processor
        self.distance_dict = DictLoader(os.path.join(TRAIN_DIR, "distance_dict.json"))
        self.step1_dir = os.path.join(TRAIN_DIR, "step1")
        self.step2_dir = os.path.join(TRAIN_DIR, "step2")
        self.depths = self.compute_depths()

    def compute_depths(self):
        return {k: len(v) - 1 for k, v in self.processor.ancestors_dict.data.items()}

    def lca_distance(self, c1, c2):
        depths = self.depths
        set1 = set(self.processor.ancestors_dict.data[c1])
        set2 = set(self.processor.ancestors_dict.data[c2])
        common = set1 & set2
        if not common:
            return depths[c1] + depths[c2]
        lca = max(common, key=lambda x: depths[x])
        return depths[c1] + depths[c2] - 2 * depths[lca]

    def build_distance_dict(self, max_len=5):
        all_ids = list(self.processor.ancestors_dict.data.keys())
        n = len(all_ids)
        distance_dict = {}
        for i in tqdm(range(n)):
            c1 = all_ids[i]
            for j in range(i, n):
                c2 = all_ids[j]
                if c2 in self.processor.ancestors_dict.data[c1] or c2 in self.processor.descendants_dict.data[
                    c1]: continue
                dist = self.lca_distance(c1, c2)
                if dist > max_len: continue
                distance_dict[f"{c1}|{c2}"] = dist
                if c1 != c2: distance_dict[f"{c2}|{c1}"] = dist
        self.distance_dict.save(distance_dict)

    def generate_step1_tuples(self):
        step1_tuples = set()
        all_ids = list(self.processor.enhanced_id2chpo_dict.data.keys())
        for hpo_id, syns in tqdm(self.processor.enhanced_id2chpo_dict.data.items()):
            if hpo_id in ROOT_NODES: continue
            anchor = self.processor.ori_chpo_dict.data[hpo_id].get("name_cn")
            if not anchor: anchor = syns[0]
            for syn in syns:
                if syn == anchor: continue
                count = 0
                while count < self.args.neg_num_1:
                    neg_id = random.choice(all_ids)
                    if neg_id in self.processor.ancestors_dict.data[hpo_id] + self.processor.descendants_dict.data[
                        hpo_id]:
                        continue
                    if self.depths[hpo_id] > 5 and f"{hpo_id}|{neg_id}" in self.distance_dict.data:
                        continue
                    neg = self.processor.ori_chpo_dict.data[neg_id].get("name_cn")
                    if not neg: continue
                    sample = (anchor, syn, neg)
                    if neg not in syns and sample not in step1_tuples:
                        step1_tuples.add(sample)
                        count += 1
        data = [{'origin': p[0], 'pos': p[1], 'neg': p[2]} for p in step1_tuples]
        print("Length of tuples: ", len(step1_tuples))
        if not os.path.exists(self.step1_dir): os.mkdir(self.step1_dir)
        with jsonlines.open(os.path.join(self.step1_dir, 'tuples.jsonl'), 'w') as writer:
            writer.write_all(data)

    def generate_step2_tuples(self):
        from ClinicalEnhancer import ClinicalEnhancer
        from utils import get_list_result
        step2_tuples = set()
        all_ids = list(self.processor.enhanced_id2chpo_dict.data.keys())
        clinical_enhancer = ClinicalEnhancer(self.args)

        for label in tqdm(clinical_enhancer.llm_poslabels.data):
            for pair in get_list_result(label):
                if pair['LABEL'] == 'POSITIVE':
                    term, hpo = pair['PAIR'][1:-1].split(',')
                    term, hpo = term.strip(), hpo.strip()
                    if term.endswith('史') or ' ' in term:
                        continue
                    if hpo not in self.processor.ori_chpo2id_dict.data: continue
                    count = 0
                    while count < self.args.neg_num_2:
                        neg_id = random.choice(all_ids)

                        if any(neg_id in self.processor.ancestors_dict.data[hpo_id] +
                               self.processor.descendants_dict.data[hpo_id]
                               for hpo_id in self.processor.ori_chpo2id_dict.data[hpo]): continue
                        neg = self.processor.ori_chpo_dict.data[neg_id].get("name_cn")
                        if not neg: continue
                        step2_tuples.add((hpo, term, neg))
                        count += 1
        print("Length of tuples: ", len(step2_tuples))
        for label in tqdm(clinical_enhancer.llm_completes.data):
            for pair in get_list_result(label):
                chpo, neg_list = pair['CHPO'], pair['NEG']
                if chpo not in self.processor.ori_chpo2id_dict.data: continue
                hpo_list = self.processor.ori_chpo2id_dict.data[chpo]
                for hpo_id in hpo_list:
                    syns = self.processor.enhanced_id2chpo_dict.data[hpo_id]
                    for syn in syns:
                        if syn == chpo or syn.endswith('史') or ' ' in syn: continue
                        for neg in neg_list:
                            if neg in syns: continue
                            step2_tuples.add((chpo, syn, neg))
        data = [{'origin': p[0], 'pos': p[1], 'neg': p[2]} for p in step2_tuples]
        print("Length of tuples: ", len(step2_tuples))
        if not os.path.exists(self.step2_dir): os.mkdir(self.step2_dir)
        with jsonlines.open(os.path.join(self.step2_dir, f'tuples.jsonl'), 'w') as writer:
            writer.write_all(data)

    def split_data(self, step):
        all_data = []
        if step.lower() in ['step1', 'step 1', 'step_1', '1']:
            pairs_dir = self.step1_dir
            ratio = self.args.split_ratio_1
        else:
            pairs_dir = self.step2_dir
            ratio = self.args.split_ratio_2
        with jsonlines.open(os.path.join(pairs_dir, f'tuples.jsonl'), 'r') as reader:
            for line in tqdm(reader): all_data.append(line)
        random.shuffle(all_data)
        if ratio >= 1.0:
            train_data = all_data
        else:
            train_end = int(len(all_data) * ratio)
            train_data, dev_data = all_data[:train_end], all_data[train_end:]
            print(f'train:{len(train_data)}, dev:{len(dev_data)}')
            dev = ""
            for data in dev_data:
                dev += f"{data['origin']}||{data['pos']}||1\n"
                dev += f"{data['origin']}||{data['neg']}||0\n"
            with open(os.path.join(pairs_dir, f'hpo_dev.txt'), 'w', encoding='utf-8') as writer:
                writer.write(dev)
        with jsonlines.open(os.path.join(pairs_dir, f'hpo_train.txt'), 'w') as writer:
            writer.write_all(train_data)


if __name__ == "__main__":
    from HPOProcessor import HPOProcessor

    data_builder = DataBuilder(args=parse_args(), processor=HPOProcessor())
    # data_builder.build_distance_dict()
    # data_builder.generate_step1_tuples()
    # data_builder.split_data(step='1')
    # data_builder.generate_step2_tuples()
    data_builder.split_data(step='2')
    data_builder.generate_step2_tuples()

    '''
    Length of total tuples:  46181
    Length of pos tuples:  8535
    Length of neg tuples:  37649
    '''