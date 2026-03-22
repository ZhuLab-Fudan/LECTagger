from ACTree import ACTree
from Tagger import Tagger


class DictTagger(Tagger):
    def __init__(self, hpo2id_dict, abbr2id_dict, neg_detect_range, split_en_coarse=None, split_cn_coarse=None,
                 split_en_refined=None, split_cn_refined=None, prefix_neg=None, suffix_neg=None, except_neg=None):
        super().__init__(
            hpo2id_dict=hpo2id_dict, abbr2id_dict=abbr2id_dict,
            neg_detect_range=neg_detect_range, prefix_neg=prefix_neg, suffix_neg=suffix_neg, except_neg=except_neg,
            split_en_coarse=split_en_coarse, split_cn_coarse=split_cn_coarse, split_en_refined=split_en_refined,
            split_cn_refined=split_cn_refined
        )
        self.hpo_ac_tree = ACTree(self.hpo2id_dict.keys())
        self.abbr_ac_tree = ACTree(self.abbr2id_dict.keys())
        self.prefix_ac_tree = ACTree(self.prefix_neg)
        self.suffix_ac_tree = ACTree(self.suffix_neg)

    def tagging(self, text, language="cn"):
        entities = self.hpo_ac_tree.search(text)
        prefix_matches, suffix_matches = self.prefix_ac_tree.search(text), self.suffix_ac_tree.search(text)
        except_matches = [(m.group(), m.start(), m.end() - 1) for m in self.except_pattern.finditer(text)]
        relative_matches = [(m.group(), m.start(), m.end() - 1) for m in self.relative_pattern.finditer(text)]
        results = [{"span": ent[0], "hpo_list": self.hpo2id_dict[ent[0]], "begin": ent[1], "end": ent[2], "score": 1.0}
                   for ent in entities]
        results = self.remove_nested_spans(results)
        return self.filter_negative(results, text, prefix_matches, suffix_matches, except_matches, relative_matches,
                                    language)
