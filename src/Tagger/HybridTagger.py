import os
import pickle
import re
import jieba
import threading
import time
import torch
import torch.nn.functional as F
from tqdm import tqdm
from cachetools import LFUCache, cachedmethod

from Dataset import TestDataset
from DictTagger import DictTagger
from configs import MAXLEN, N_GRAM
from torch.utils.data import DataLoader
from utils import contain_chinese, contain_english

CACHE_LOCK = threading.Lock()


def clean_query(query):
    results = []
    pattern = re.compile(r'[^ \u4e00-\u9fa5a-zA-Z]{4,}')
    last_end = 0
    for m in pattern.finditer(query):
        if m.start() > last_end:
            results.append((query[last_end:m.start()], last_end))
        last_end = m.end()
    if last_end < len(query):
        results.append((query[last_end:], last_end))
    return results


def n_gram_filter(query, language):
    if not query.strip():
        return False
    if language == "cn":
        if not contain_chinese(query): return False
        if not (query[0].isalpha() or '\u4e00' <= query[0] <= '\u9fa5'): return False
        if query[-1] in [' ', '/', '.', '、'] or query[-1].isdigit(): return False
        if ('(' in query) != (')' in query) or ('（' in query) != ('）' in query): return False
        return True
    if language == "en":
        if not contain_english(query): return False
        if not query[0].isalpha(): return False
        if query[-1] in [' ', '(', '/', '.'] or query[-1].isdigit(): return False
        return True


class HybridTagger(DictTagger):
    CACHE_SAVE_INTERVAL = 300
    CACHE_SAVE_DELTA = 500

    def __init__(self, hpo2id_dict, abbr2id_dict, cache_dir, max_cache, device, batch_size,
                 neg_detect_range=8, tokenizer=None, model=None,
                 split_en_coarse=None, split_cn_coarse=None, split_en_refined=None, split_cn_refined=None,
                 prefix_neg=None, suffix_neg=None, except_neg=None):
        super().__init__(
            hpo2id_dict=hpo2id_dict, abbr2id_dict=abbr2id_dict,
            neg_detect_range=neg_detect_range, prefix_neg=prefix_neg, suffix_neg=suffix_neg, except_neg=except_neg,
            split_en_coarse=split_en_coarse, split_cn_coarse=split_cn_coarse, split_en_refined=split_en_refined,
            split_cn_refined=split_cn_refined
        )
        self.hpo2id_dict = hpo2id_dict
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.cache_dir = cache_dir
        self.norm_hpo_vecs = None
        self.hpo_list = None
        self.load_hpo_cache()
        self.term_cache = self.load_term_cache(max_cache)

        self._last_cache_save_time = time.time()
        self._last_cache_size = len(self.term_cache)

    def load_hpo_cache(self):
        cache_path = os.path.join(self.cache_dir, "hpo.pt")
        if os.path.exists(cache_path):
            cache = torch.load(cache_path, map_location=self.device)
        else:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache = self.build_and_save_hpo_cache(cache_path)
        self.norm_hpo_vecs = F.normalize(cache["hpo_vecs"].to(self.device), p=2, dim=1)
        self.hpo_list = cache["hpo_list"]

    def build_and_save_hpo_cache(self, cache_path):
        hpo_list = list(self.hpo2id_dict.keys())
        hpo_dataset = TestDataset([(hpo, hpo, 0) for hpo in hpo_list], self.tokenizer)
        hpo_loader = DataLoader(hpo_dataset, batch_size=self.batch_size)
        hpo_vecs = []
        print("Building hpo vectors...")
        with torch.no_grad():
            for source, _, _ in tqdm(hpo_loader):
                input_ids = source['input_ids'].squeeze(1).to(self.device)
                attention_mask = source['attention_mask'].squeeze(1).to(self.device)
                token_type_ids = source['token_type_ids'].squeeze(1).to(self.device)
                vecs = self.model(input_ids, attention_mask, token_type_ids)
                hpo_vecs.append(vecs)
        print("Saving hpo vectors...")
        hpo_vecs = torch.cat(hpo_vecs, dim=0)
        cache = {"hpo_list": hpo_list, "hpo_vecs": hpo_vecs}
        torch.save(cache, cache_path)
        return cache

    def load_term_cache(self, max_cache):
        cache_path = os.path.join(self.cache_dir, "term.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
        return LFUCache(maxsize=max_cache)

    def maybe_save_cache(self):
        now = time.time()
        size = len(self.term_cache)
        if now - self._last_cache_save_time > self.CACHE_SAVE_INTERVAL or size - self._last_cache_size > self.CACHE_SAVE_DELTA:
            with CACHE_LOCK:
                cache_path = os.path.join(self.cache_dir, "term.pkl")
                with open(cache_path, "wb") as f:
                    pickle.dump(self.term_cache, f)
            self._last_cache_save_time = now
            self._last_cache_size = size

    @cachedmethod(lambda self: self.term_cache)
    def _encode_term(self, text):
        inputs = self.tokenizer([text], max_length=MAXLEN, truncation=True,
                                padding=True, return_tensors='pt').to(self.device)
        with torch.no_grad():
            return self.model(inputs['input_ids'], inputs['attention_mask'], inputs.get('token_type_ids')).cpu()

    # def _encode_terms(self, texts):
    #     inputs = self.tokenizer(texts, max_length=MAXLEN, truncation=True,
    #                             padding=True, return_tensors='pt').to(self.device)
    #     with torch.no_grad():
    #         return self.model(inputs['input_ids'], inputs['attention_mask'],
    #                           inputs.get('token_type_ids')).cpu()

    def _sim_match(self, spans):
        miss_before = self.term_cache.currsize
        results = {}
        with torch.no_grad():
            for start in tqdm(range(0, len(spans), self.batch_size)):
                batch = spans[start:start + self.batch_size]
                vecs = torch.cat([self._encode_term(s) for s in batch], dim=0).to(self.device)
                vecs_norm = F.normalize(vecs, p=2, dim=1)
                sims = torch.matmul(vecs_norm, self.norm_hpo_vecs.t())
                top_idx = torch.topk(sims, k=1, dim=1).indices
                for i, idx in enumerate(top_idx):
                    results[batch[i]] = [self.hpo_list[idx[0]], sims[i, idx[0]].item()]
        self.maybe_save_cache()
        return results, self.term_cache.currsize - miss_before

    def get_spans(self, text, language, max_n_gram):
        sentences, offsets = self.split_sentence(text, language, pattern="refined")
        ngram_list, begin_list = [], []
        for sentence, offset in zip(sentences, offsets):
            if not sentence.strip(): continue
            for query, sub_offset in clean_query(sentence):
                parts = jieba.lcut(query)
                N, tmp_begin = len(parts), 0
                for i in range(N):
                    for j in range(i + 1, min(i + max_n_gram, N) + 1):
                        span = "".join(parts[i:j])
                        if not n_gram_filter(span, language) or len(span) < 3: continue
                        ngram_list.append(span)
                        begin_list.append(offset + sub_offset + tmp_begin)
                    tmp_begin += len(parts[i])
        return ngram_list, begin_list

    def tagging(self, text, language="cn", max_n_gram=5, sim_threshold=0.95, save_cache=True, neg=True, nested=True):
        entities = self.hpo_ac_tree.search(text)
        dict_results = [{"span": ent[0], "hpo_list": self.hpo2id_dict[ent[0]], "begin": ent[1], "end": ent[2],
                         "score": 1.0, "add_info": ""} for ent in entities]
        ml_results = []
        cache_total, cache_miss = 0, 0
        if sim_threshold < 1.0:
            ngram_list, begin_list = self.get_spans(text, language, max_n_gram)
            unique_terms = list(set(ngram_list))
            cache_total = len(unique_terms)
            if cache_total > 0:
                results, miss_count = self._sim_match(unique_terms)
                cache_miss = miss_count
                for ngram, begin in zip(ngram_list, begin_list):
                    score = min(results[ngram][1], 1.0)
                    if score > sim_threshold:
                        ml_results.append(
                            {"span": ngram, "hpo_list": self.hpo2id_dict[results[ngram][0]],
                             "begin": begin, "end": begin + len(ngram) - 1, "score": score, "add_info": ""}
                        )
        prefix_matches, suffix_matches = self.prefix_ac_tree.search(text), self.suffix_ac_tree.search(text)
        except_matches = [(m.group(), m.start(), m.end() - 1) for m in self.except_pattern.finditer(text)]
        relative_matches = [(m.group(), m.start(), m.end() - 1) for m in self.relative_pattern.finditer(text)]
        merged_results = dict_results + ml_results
        if nested:
            merged_results = self.remove_nested_spans(merged_results)
        else:
            merged_results = sorted(merged_results, key=lambda x: (x["begin"], -x["end"], -x.get("score", 0)))
        if neg:
            merged_results = self.filter_negative(merged_results, text, prefix_matches, suffix_matches, except_matches,
                                                  relative_matches, language)
        return {"results": merged_results, "cache_total": cache_total, "cache_miss": cache_miss}

    def _process_batch(self, batch, offsets, language, max_n_gram, sim_threshold, neg, nested):
        complete_text = ''.join(batch)
        tagging_ret = self.tagging(complete_text, language, max_n_gram, sim_threshold, save_cache=False, neg=neg,
                                   nested=nested)
        merged_results = tagging_ret["results"]
        cache_total = tagging_ret["cache_total"]
        cache_miss = tagging_ret["cache_miss"]

        per_text_results = [[] for _ in batch]
        idx = 0
        for res in merged_results:
            while idx < len(offsets) - 1 and res["begin"] >= offsets[idx + 1]: idx += 1
            per_text_results[idx].append({
                "span": res["span"], "hpo_list": res["hpo_list"], "begin": res["begin"] - offsets[idx],
                "end": res["end"] - offsets[idx], "score": res["score"], "add_info": res["add_info"]
            })
        return {"results": per_text_results, "cache_total": cache_total, "cache_miss": cache_miss}

    def batch_tagging(self, text_list, language="cn", max_n_gram=N_GRAM, sim_threshold=0.95, max_len=100000, neg=True,
                      nested=True):
        final_results = []
        batch = []
        offsets = []
        total_len, total_cache, total_miss = 0, 0, 0
        for i, text in enumerate(text_list):
            if total_len + len(text) > max_len and batch:
                ret = self._process_batch(batch, offsets, language, max_n_gram, sim_threshold, neg, nested)
                print(f"{i} / {len(text_list)} Done.")
                for r in ret["results"]:
                    final_results.append({"results": r, "cache_total": 0, "cache_miss": 0})
                total_cache += ret["cache_total"]
                total_miss += ret["cache_miss"]
                batch, offsets, total_len = [], [], 0
            offsets.append(total_len)
            batch.append(text)
            total_len += len(text)
        if batch:
            ret = self._process_batch(batch, offsets, language, max_n_gram, sim_threshold, neg, nested)
            print(f"All batch Done.")
            for r in ret["results"]:
                final_results.append({"results": r, "cache_total": 0, "cache_miss": 0})
            total_cache += ret["cache_total"]
            total_miss += ret["cache_miss"]
        if final_results:
            final_results[0]["cache_total"] = total_cache
            final_results[0]["cache_miss"] = total_miss
        return final_results
