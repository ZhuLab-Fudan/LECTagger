import re
from configs import PREFIX_NEG, SUFFIX_NEG, SPLIT_EN_COARSE, SPLIT_CN_COARSE, SPLIT_CN_REFINED, SPLIT_EN_REFINED, \
    EXCEPT_NEG, RELATIVES
import itertools


def contain_test(start, end, sentence):
    return any(w in sentence[start:end].replace(" ", "") for w in [
        # "处理意见:", "处理意见：", "处理意见*:", "处理意见*：",
        # "临床诊断:", "临床诊断：", "临床诊断*:", "临床诊断*：",
        # "体格检查:", "体格检查：", "体格检查*:", "体格检查*：",
        # "现病史:", "现病史：", "现病史*:", "现病史*：",
        # "家族史:", "家族史：", "家族史*:", "家族史*：",
        # "病史:", "病史：", "病史*:", "病史*：",
        "意见:", "意见：", "意见*:", "意见*：",
        "主诉:", "主诉：", "主诉*:", "主诉*：",
        "检查:", "检查：", "检查*:", "检查*：",
        "诊断:", "诊断：", "诊断*:", "诊断*：",
        "查体:", "查体：", "查体*:", "查体*：",
        "史:", "史：", "史*:", "史*：",
    ])


class Tagger:
    def __init__(self, hpo2id_dict, abbr2id_dict, neg_detect_range, split_en_coarse, split_cn_coarse, split_en_refined,
                 split_cn_refined, prefix_neg, suffix_neg, except_neg):
        self.hpo2id_dict = hpo2id_dict
        self.abbr2id_dict = abbr2id_dict
        self.neg_detect_range = neg_detect_range if type(neg_detect_range) is list else [neg_detect_range] * 2
        self.split_en_coarse = SPLIT_EN_COARSE if split_en_coarse is None else split_en_coarse
        self.split_en_refined = SPLIT_EN_REFINED if split_en_refined is None else split_en_refined
        self.split_cn_coarse = SPLIT_CN_COARSE if split_cn_coarse is None else split_cn_coarse
        self.split_cn_refined = SPLIT_CN_REFINED if split_cn_refined is None else split_cn_refined
        self.prefix_neg = PREFIX_NEG if prefix_neg is None else prefix_neg
        self.suffix_neg = SUFFIX_NEG if suffix_neg is None else suffix_neg
        self.except_neg = EXCEPT_NEG if except_neg is None else except_neg
        self.except_pattern = re.compile("|".join(re.escape(t) for t in self.except_neg))
        self.relative_pattern = re.compile("|".join(re.escape(t) for t in RELATIVES))

    def split_sentence(self, sentences, language, pattern):
        if language == 'en' and pattern == 'refined':
            pattern = re.compile(self.split_en_refined)
        if language == 'en' and pattern == 'coarse':
            pattern = re.compile(self.split_en_coarse)
        if language == 'cn' and pattern == 'refined':
            pattern = re.compile(self.split_cn_refined)
        else:
            pattern = re.compile(self.split_cn_coarse)
        sentences = pattern.split(sentences)
        offsets = [0] + list(itertools.accumulate([len(s) + 1 for s in sentences]))[:-1]
        return sentences, offsets

    def remove_nested_spans(self, entities):
        if not entities: return []
        # 先按 (begin升序, end降序, score降序) 排序
        entities = sorted(entities, key=lambda x: (x["begin"], -x["end"], -x.get("score", 0)))
        filtered = []
        for ent in entities:
            keep = True
            to_remove = []
            for f in filtered:
                # ent in f
                if ent["begin"] <= f["begin"] and ent["end"] >= f["end"]:
                    if ent.get("score", 0) > f.get("score", 0):
                        to_remove.append(f)
                    else:
                        keep = False
                        break
                # f in ent
                if f["begin"] <= ent["begin"] and f["end"] >= ent["end"]:
                    if f.get("score", 0) >= ent.get("score", 0):
                        keep = False
                        break
                    else:
                        to_remove.append(f)
            for r in to_remove: filtered.remove(r)
            if keep: filtered.append(ent)
        return filtered

    def filter_negative(self, entities, text, prefix_matches, suffix_matches, except_matches, relative_matches,
                        language):
        except_ranges = [(b, e) for _, b, e in except_matches]
        relative_matches = [(b, e) for _, b, e in relative_matches]
        prefix_matches = sorted(prefix_matches, key=lambda x: x[1])
        suffix_matches = sorted(suffix_matches, key=lambda x: x[1], reverse=True)
        spans, offsets = self.split_sentence(text, language, pattern="coarse")
        # all_span_negs = []
        N = len(offsets)
        # span_pattern = re.compile(r'%|fl|mol|mg|/ml|/mL|g/|mm/H|[mM][lL]|/h|/u[lL]|/L|mmHg|↑|↓|次/分')
        # --- collect span neg ranges ---
        # for span, off in zip(spans, offsets):
        #     all_span_negs.append([[m.start() + off, m.end() + off - 1] for m in span_pattern.finditer(span)])
        # --- construct filter list ---
        filter_list = []
        idx = 0
        for item in entities:
            ent_begin, ent_end = item["begin"], item["end"]
            # move idx to current sentence
            while idx < N - 1 and ent_begin >= offsets[idx + 1]: idx += 1
            span_begin = offsets[idx]
            span_end = offsets[idx + 1] - 1 if idx < N - 1 else len(text) - 1
            ent_span, ent_score = item["span"], item["score"]
            # span, all_span_neg = spans[idx], all_span_negs[idx]
            span = spans[idx]
            # 补充信息
            add_info = ""
            if ent_span.endswith("史") or (ent_end + 1 < len(text) and text[ent_end + 1] == "史"): add_info = "history"
            for rel_begin, rel_end in relative_matches:
                if rel_begin >= span_begin and rel_end <= span_end:
                    if rel_end < ent_begin and not contain_test(rel_end, ent_begin, text): add_info = "relatives"
            # # 否定词
            is_negative = False
            if ent_score < 1.0:
                if ent_span[-1] in ["无", "不", "未", "的", "可"] and ent_end < span_end:
                    is_negative = True
                # elif any(neg_b > ent_end >= neg_b - self.neg_detect_range[1] for neg_b, _ in all_span_neg):
                #     is_negative = True
            filter_list.append({"ent_begin": ent_begin, "ent_end": ent_end, "ent": ent_span, "is_negative": is_negative,
                                "span_begin": span_begin, "span_end": span_end, "span": span, "add_info": add_info})
        # --- prefix NEG detection ---
        ent_idx, neg_idx = 0, 0
        E, P = len(filter_list), len(prefix_matches)
        while neg_idx < P and ent_idx < E:
            _, neg_begin, neg_end = prefix_matches[neg_idx]
            item = filter_list[ent_idx]
            span_begin, span_end = item["span_begin"], item["span_end"]
            ent_begin, ent_end = item["ent_begin"], item["ent_end"]
            # xxx[ENT]xxx, xxx[PRE_NEG]xxx
            if neg_begin > span_end:
                ent_idx += 1
            # xxx[PRE_NEG]xxx, xxx[ENT]xxx | xxx[PRE_NEG]xxxxxxxxx[ENT]xxx
            elif neg_end < span_begin or neg_end <= ent_begin - self.neg_detect_range[0]:
                neg_idx += 1
            # xxx[ENT]xxx[PRE_NEG]xxx
            elif neg_end >= ent_begin:
                if neg_end < ent_end: neg_idx += 1  # [PRE_NEG] in [ENT]
                ent_idx += 1
            # xxx[PRE_NEG]xxx[PRE_NEG_NEXT]xxx[ENT]  注意: 无明显诱因无意识
            elif neg_idx + 1 < P and prefix_matches[neg_idx + 1][2] < ent_begin:
                neg_idx += 1
            # [PRE_NEG] in [NO_NEG]
            elif any(b <= neg_begin < neg_end <= e for b, e in except_ranges):
                neg_idx += 1
            else:
                if not contain_test(neg_end, ent_begin, text):
                    item["is_negative"] = True
                # else:
                #     print("[TEST]", item)
                ent_idx += 1

        ent_idx, neg_idx = len(filter_list) - 1, 0
        S = len(suffix_matches)
        while neg_idx < S and ent_idx >= 0:
            _, neg_begin, neg_end = suffix_matches[neg_idx]
            item = filter_list[ent_idx]
            span_begin, span_end = item["span_begin"], item["span_end"]
            ent_begin, ent_end = item["ent_begin"], item["ent_end"]
            # xxx[SFX_NEG]xxx, xxx[ENT]xxx
            if neg_end < span_begin:
                ent_idx -= 1
            # xxx[ENT]xxx, xxx[SFX_NEG]xxx | xxx[ENT]xxxxxxxxx[SFX_NEG]xxx
            elif neg_begin > span_end or neg_begin >= ent_end + self.neg_detect_range[1]:
                neg_idx += 1
            # xxx[SFX_NEG]xxx[ENT]xxx
            elif neg_begin <= ent_end:
                if neg_begin > ent_begin: neg_idx += 1  # [PRE_NEG] in [ENT]
                ent_idx -= 1
            # xxx[ENT]xxx[SFX_NEG_NEXT]xxx[SFX_NEG]  注意: 无明显诱因无意识
            elif neg_idx + 1 < len(suffix_matches) and suffix_matches[neg_idx + 1][1] > ent_end:
                neg_idx += 1
            # [PRE_NEG] in [NO_NEG]
            elif any(except_begin <= neg_begin < neg_end <= except_end for except_begin, except_end in except_ranges):
                neg_idx += 1
            else:
                if not contain_test(ent_end, neg_begin, text):
                    item["is_negative"] = True
                # else:
                #     print("[TEST]", item)
                ent_idx -= 1
        new_entities = []
        for item, data in zip(entities, filter_list):
            if not data["is_negative"]:
                item["add_info"] = data["add_info"]
                # if item["add_info"]: print("[ADD_INFO]", new_entities)
                new_entities.append(item)
        return new_entities
