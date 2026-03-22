import argparse
import itertools
import json
import os
import random
import re
from tqdm import tqdm

from configs import SPLIT_EN_REFINED, SPLIT_CN_REFINED, GPT_KEY, GPT_BASE, EHR_DIR
from DictLoader import DictLoader
from LLM import GPTClient
from prompts import NEGATIVE_SYSTEM_PROMPT, negative_prompt, NEG_COMPLETE_SYSTEM_PROMPT, neg_complete_prompt, \
    POS_COMPLETE_SYSTEM_PROMPT, pos_complete_prompt
from test_model import test_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=0.8)
    parser.add_argument("--model_name", type=str, default="simcse_sup_epoch0_batchfinal")
    parser.add_argument("--outdir", type=str, default="../../outputs/pedehr/train/step1/")
    parser.add_argument("--llm_name", type=str, default="gpt-4o")
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--retest", type=bool, default=False)
    return parser.parse_args()


def get_str_example(ori_dict, filter_list):
    filtered_dict = {}
    for span, infos in ori_dict.items():
        if span in filter_list: continue
        curinfo = {}
        for info in infos:
            if not curinfo or len(info["SENTENCE"]) < len(curinfo["SENTENCE"]): curinfo = info
        filtered_dict[span] = {"SENTENCE": curinfo["SENTENCE"], "HPO": curinfo["HPO"], "CHPO": curinfo["CHPO"],
                               "SCORE": curinfo["SCORE"]}
    return filtered_dict


def get_current_sentence(result, sentences, offsets):
    current_sentence = ""
    for sentence, offset in zip(sentences, offsets):
        if result['span'] in sentence and result['begin'] - offset < len(sentence):
            current_sentence = sentence
            break
    return current_sentence


class ClinicalEnhancer:
    def __init__(self, args, ori_id2hpo_dict=None, ori_id2chpo_dict=None, enhanced_chpo2id_dict=None,
                 split_en_refined=None, split_cn_refined=None):
        self.args = args
        self.ori_id2hpo_dict = ori_id2hpo_dict
        self.ori_id2chpo_dict = ori_id2chpo_dict
        self.enhanced_chpo2id_dict = enhanced_chpo2id_dict
        self.split_en_refined = SPLIT_EN_REFINED if split_en_refined is None else split_en_refined
        self.split_cn_refined = SPLIT_CN_REFINED if split_cn_refined is None else split_cn_refined

        outdir = f"{args.model_name}_{args.threshold}"
        self.train_data = DictLoader(os.path.join(EHR_DIR, "pedehr", "train_data.json")).data
        self.positive_cadidates = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "positive_cadidates.json"))
        self.negative_cadidates = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "negative_cadidates.json"))
        self.llm_poslabels = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "llm_poslabels.json"))
        self.llm_neglabels = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "llm_neglabels.json"))
        self.llm_completes = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "llm_completes.json"))
        self.all_pos_pairs = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "all_pos_pairs.json"))
        self.all_neg_pairs = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "all_neg_pairs.json"))
        self.all_com_results = DictLoader(os.path.join(EHR_DIR, "pedehr", outdir, "all_com_results.json"))

    def split_sentence(self, sentences, language):
        if language == 'en':
            pattern = re.compile(self.split_en_refined)
        else:
            pattern = re.compile(self.split_cn_refined)
        sentences = pattern.split(sentences)
        offsets = [0] + list(itertools.accumulate([len(s) + 1 for s in sentences]))[:-1]
        return sentences, offsets

    def get_tagging_results(self, language="cn"):
        outdir = os.path.join(self.args.outdir, f"{self.args.model_name}_{self.args.threshold}")
        if not os.listdir(outdir) or self.args.retest: test_model(self.args)
        ori_positive_dict, ori_negative_dict = {}, {}

        for filename in os.listdir(outdir):
            if filename.endswith(".json") and "output" in filename:
                output_dict = DictLoader(os.path.join(outdir, filename))
                for key, info in output_dict.data.items():
                    labels, text = self.train_data[key]['labels'], self.train_data[key]['text']
                    sentences, offsets = self.split_sentence(text, language=language)
                    for result in info['results']:
                        span, score = result['span'], result['score']
                        if '、' in span or score >= 1.0: continue
                        if span in self.enhanced_chpo2id_dict.keys(): continue
                        hpo_list = result["hpo_list"]
                        cur_sentence = get_current_sentence(result, sentences, offsets)
                        for hpo_id in hpo_list:
                            hpo, chpo = self.ori_id2hpo_dict[hpo_id][0], self.ori_id2chpo_dict[hpo_id][0]
                            tmp_dict = {"SENTENCE": cur_sentence, "HPO": hpo, "CHPO": chpo, "SCORE": score}
                            if hpo_id in labels:
                                ori_positive_dict.setdefault(span, []).append(tmp_dict)
                            else:
                                ori_negative_dict.setdefault(span, []).append(tmp_dict)
        filtered_positive = get_str_example(ori_positive_dict, [])
        filtered_negative = get_str_example(ori_negative_dict, list(ori_positive_dict.keys()))
        print('Positive candidates:', len(filtered_positive))
        print('Negative candidates:', len(filtered_negative))
        self.positive_cadidates.save(filtered_positive)
        self.negative_cadidates.save(filtered_negative)

    def chat_pair_batch(self, llm, temperature, prompt_func, data, save_file, save_step=10, group='neg'):
        count = 0
        # llm_labels = []
        llm_labels = save_file.data
        if group == 'neg':
            all_pairs = self.all_neg_pairs.data
        else:
            all_pairs = self.all_pos_pairs.data
        tmp_data_num = 0
        candidate_list = []
        for i in tqdm(range(len(data))):
            candidate = json.loads(data[i])
            if f"({candidate['SPAN']}, {candidate['CHPO']})" in all_pairs: continue
            candidate_list.append(data[i])
            tmp_data_num += 1
            if tmp_data_num == self.args.batch_size:
                prompt = prompt_func(candidate_list)
                tmp_data_num = 0
                candidate_list = []
                try:
                    completion = llm.chat_completions_create(
                        model=self.args.llm_name,
                        messages=[{'role': 'assistant', 'content': prompt}],
                        temperature=temperature
                    )
                    if completion:
                        result = completion['choices'][0]['message']['content'].strip()
                        print(result)
                        llm_labels.append(result)
                        count += 1
                        if count % save_step == 0: save_file.save(llm_labels)
                except Exception as e:
                    print(f"[Error]: {e}")
        if candidate_list:
            prompt = prompt_func(candidate_list)
            try:
                completion = llm.chat_completions_create(
                    model=self.args.llm_name,
                    messages=[{'role': 'assistant', 'content': prompt}],
                    temperature=temperature
                )
                if completion:
                    result = completion['choices'][0]['message']['content'].strip()
                    print(result)
                    llm_labels.append(result)
                    count += 1
                    if count % save_step == 0: save_file.save(llm_labels)
            except Exception as e:
                print(f"[Error]: {e}")
        # print(len(candidate_list))
        # print(tmp_data_num)
        save_file.save(llm_labels)

    def get_llm_labels(self, group='neg'):
        llm = GPTClient(api_key=GPT_KEY, base_url=GPT_BASE, system_prompt=NEGATIVE_SYSTEM_PROMPT)
        print(NEGATIVE_SYSTEM_PROMPT)
        if group == 'pos':
            data = self.positive_cadidates.data
            save_file = self.llm_poslabels
        else:
            data = self.negative_cadidates.data
            save_file = self.llm_neglabels
        data = [json.dumps({"SPAN": k, "HPO": v["HPO"], "CHPO": v["CHPO"]}, ensure_ascii=False)
                for k, v in data.items()]
        random.shuffle(data)
        self.chat_pair_batch(llm=llm, temperature=0.0, prompt_func=negative_prompt, data=data, save_file=save_file,
                             group=group)

    def chat_com_batch(self, llm, temperature, prompt_func, data, save_file, save_step=10):
        count = 0
        # llm_labels = []
        # all_com_results = []
        llm_labels = save_file.data
        all_com_results = self.all_com_results.data
        for i in tqdm(range(0, len(data), self.args.batch_size)):
            if i in self.all_com_results.data: continue
            candidate_list = data[i:i + self.args.batch_size]
            prompt = prompt_func(candidate_list)
            try:
                completion = llm.chat_completions_create(
                    model=self.args.llm_name,
                    messages=[{'role': 'assistant', 'content': prompt}],
                    temperature=temperature
                )
                if completion:
                    result = completion['choices'][0]['message']['content'].strip()
                    print(result)
                    llm_labels.append(result)
                    count += 1
                    all_com_results.append(i)
                    if count % save_step == 0:
                        save_file.save(llm_labels)
                        self.all_com_results.save(all_com_results)
            except Exception as e:
                print(f"[Error]: {e}")
        save_file.save(llm_labels)
        self.all_com_results.save(all_com_results)

    def complete_neg_terms(self, group='neg'):
        from utils import get_list_result
        if group == 'neg':
            llm = GPTClient(api_key=GPT_KEY, base_url=GPT_BASE, system_prompt=NEG_COMPLETE_SYSTEM_PROMPT)
            complete_prompt = neg_complete_prompt
            print(NEG_COMPLETE_SYSTEM_PROMPT)
        else:
            llm = GPTClient(api_key=GPT_KEY, base_url=GPT_BASE, system_prompt=POS_COMPLETE_SYSTEM_PROMPT)
            complete_prompt = pos_complete_prompt
            print(POS_COMPLETE_SYSTEM_PROMPT)
        data = []
        for label in self.llm_neglabels.data:
            for pair in get_list_result(label):
                if pair['LABEL'] == 'NEGATIVE':
                    span, chpo = pair['PAIR'].strip('()').split(', ')
                    hpo = self.negative_cadidates.data[span]["HPO"]
                    data.append(json.dumps({"SPAN": span, "HPO": hpo, "CHPO": chpo}, ensure_ascii=False))
                elif pair['LABEL'] == 'UNRELATED':
                    span, chpo = pair['PAIR'].strip('()').split(', ')
                    if span not in chpo: continue
                    hpo = self.negative_cadidates.data[span]["HPO"]
                    data.append(json.dumps({"SPAN": span, "HPO": hpo, "CHPO": chpo}, ensure_ascii=False))
        print(len(data))
        self.chat_com_batch(llm=llm, temperature=0.2, prompt_func=complete_prompt, data=data,
                            save_file=self.llm_completes)


if __name__ == "__main__":
    from HPOProcessor import HPOProcessor
    from SuppProcessor import AntonymProcessor
    from utils import get_list_result

    hpo_processor = HPOProcessor()
    antonym_processor = AntonymProcessor()
    clinical_enhancer = ClinicalEnhancer(parse_args(),
                                         ori_id2hpo_dict=hpo_processor.ori_id2hpo_dict.data,
                                         ori_id2chpo_dict=hpo_processor.ori_id2chpo_dict.data,
                                         enhanced_chpo2id_dict=hpo_processor.enhanced_chpo2id_dict.data)
    clinical_enhancer.get_tagging_results()
    clinical_enhancer.get_llm_labels(group='pos')
    clinical_enhancer.get_llm_labels(group='neg')
    clinical_enhancer.complete_neg_terms(group='neg')

    # all_neg_pairs = []
    # for label in clinical_enhancer.llm_neglabels.data:
    #     for res in get_list_result(label):
    #         all_neg_pairs.append(str(res['PAIR']))
    # clinical_enhancer.all_neg_pairs.save(all_neg_pairs)
    # print(len(all_neg_pairs))
    # all_pos_pairs = []
    # for label in clinical_enhancer.llm_poslabels.data:
    #     for res in get_list_result(label):
    #         all_pos_pairs.append(str(res['PAIR']))
    # clinical_enhancer.all_pos_pairs.save(all_pos_pairs)
    # print(len(all_pos_pairs))
