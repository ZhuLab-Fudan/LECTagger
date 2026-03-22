import os.path

from HPOProcessor import HPOProcessor
from utils import contain_chinese, load_txt, load_json
from configs import ORI_EHR_DIR, EHR_DIR
from DictLoader import DictLoader


class PedAllDataProcess:
    def __init__(self):
        super().__init__()
        self.raw_data_path = os.path.join(ORI_EHR_DIR, "pedehr", "output_sample2phrase_hpo_20241205.txt")
        self.fp_data_path = os.path.join(ORI_EHR_DIR, "pedehr", "FP.xlsx")
        self.fn_data_path = os.path.join(ORI_EHR_DIR, "pedehr", "FN.xlsx")
        self.train_data = DictLoader(os.path.join(EHR_DIR, "pedehr", "train_data.json"))
        self.test_data = DictLoader(os.path.join(EHR_DIR, "pedehr", "test_data.json"))

    def process_test_data(self):
        from utils import load_xlsx
        all_texts = []
        fn_data_list, fp_data_list = load_xlsx(self.fn_data_path)['Sheet1'], load_xlsx(self.fp_data_path)['Sheet1']
        for data_list in [fn_data_list, fp_data_list]:
            for i, data in enumerate(data_list):
                sample = data['sample']
                if str(sample) == 'nan': continue
                sample = str(int(sample))
                if sample in self.test_data.data.keys(): continue
                text, ref_hpo, ref_hpo_name = data['text'], data['ref_hpo'], data['ref_hpo_name']
                ref_hpo = [hpo_id.strip() for hpo_id in ref_hpo.split(',') if hpo_id]
                # ref_hpo_name = [name.strip() for name in ref_hpo_name.split(',') if name]
                if ref_hpo is [] or text in all_texts: continue
                self.test_data.data[sample] = {'text': text, 'labels': ref_hpo}
                all_texts.append(text)
        self.test_data.save()

    def process_train_data(self):
        tmp_dict = {}
        data_list = load_txt(self.raw_data_path).split("\n")
        for i, line in enumerate(data_list):
            tmp_dict.setdefault(i, {})
            for part in line.strip().split('\t'):
                if contain_chinese(part):
                    tmp_dict[i]["text"] = part.strip()
                elif "HP:" in part:
                    tmp_dict[i]["labels"] = part.strip().split(",")
        filter_1 = ["主因\"", "诊断"]
        filter_2 = ["主因\"\"", "主因\"NA\"", "主因\"XXXX\""]
        text_list = [data["text"] for data in self.test_data.data.values()]
        for key, data in tmp_dict.items():
            text, labels = data.get("text"), data.get("labels")
            if not text or not labels: continue
            if text in text_list: continue
            if any(s not in text for s in filter_1) or any(s in text for s in filter_2): continue
            if len(text) < 20 or len(text) > 500: continue
            self.train_data.data[key] = data
        self.train_data.save()

    def process_feedback(self, test_data_new, feedback_path):
        from utils import load_xlsx

        feedback_data = load_xlsx(feedback_path)['Sheet1']
        count = 0
        data_new = {}
        for fd in feedback_data:
            pred_id, gold_id = str(fd['PRED_ID']), str(fd['GOLD_ID'])
            if pred_id == 'nan' and gold_id == 'nan': continue
            feedback = str(fd['FEEDBACK'])
            if not pred_id.startswith('HP:') and not gold_id.startswith('HP:'):
                count += 1
                data_new[str(count)] = {'text': pred_id, 'labels': []}
            elif fd['LABEL'] == 'TP':
                data_new[str(count)]['labels'].append(pred_id)
            elif fd['LABEL'] == 'FP' and feedback in ['nan', 'delete']:
                data_new[str(count)]['labels'].append(pred_id)
            elif fd['LABEL'] == 'TN' and feedback in ['add']:
                data_new[str(count)]['labels'].append(gold_id)
        i = 0
        for key, info in self.test_data.data.items():
            labels_new = data_new[str(i)]['labels']
            test_data_new.data[key] = {'text': info['text'], 'labels': list(set(labels_new))}
        test_data_new.save()


class RarebenchDataProcess:
    def __init__(self):
        self.raw_data = DictLoader(os.path.join(ORI_EHR_DIR, "rarebench", "public_PUMCH-87.json"))
        self.test_data = DictLoader(os.path.join(EHR_DIR, "rarebench", "test_data.json"))

    def process_test_data(self):
        for i, info in enumerate(self.raw_data.data):
            self.test_data.data[str(i)] = {'text': '\n'.join(info['Entity']), 'labels': info['Phenotype']}
        self.test_data.save()


class EnhanceDataProcessor:
    def __init__(self, path):
        super(EnhanceDataProcessor, self).__init__()
        self.data_dict = DictLoader(path)
        self.deleted_terms = ['(', ')', '[', ']', ':', ';', '__', '#', '/', 'nos', 'obsolete', 'retired', 'unsp',
                              'not spec', 'not otherwise spec']

    def clean_dict(self):
        from tqdm import tqdm
        for data_id in tqdm(self.data_dict.data):
            new_syn_dict = []
            syn_words = self.data_dict.data[data_id]
            syn_words = list(set(syn_words))
            for syn_word in syn_words:
                if any(term in syn_word.lower() for term in self.deleted_terms):
                    continue
                elif syn_word.startswith("disease,") or syn_word.startswith("disorder,"):
                    continue
                new_syn_dict.append(syn_word)
            self.data_dict.data[data_id] = new_syn_dict
        self.data_dict.save()


class UMLSProcessor(EnhanceDataProcessor):
    def __init__(self):
        super(UMLSProcessor, self).__init__("../../data/enhance_terms/UMLS-2025AA/cleaned_data.json")
        self.raw_data_path = "../../ori_data/enhance_terms/umls-2025AA-mrconso/2025AA/META/MRCONSO.RRF"

    def process_raw_data(self):
        from tqdm import tqdm
        with open(self.raw_data_path, 'r', encoding='utf-8') as infile:
            reader = infile.readlines()
            for line in tqdm(reader):
                fields_data = line.strip().split('|')
                cui, lang, name = fields_data[0], fields_data[1], fields_data[14]
                if lang != 'ENG': continue
                self.data_dict.data.setdefault(cui, []).append(name)
        self.clean_dict()


class SNOMEDCTProcessor(EnhanceDataProcessor):
    def __init__(self):
        super(SNOMEDCTProcessor, self).__init__("../../data/enhance_terms/SnomedCT-20250701/cleaned_data.json")
        self.raw_data_path = "../../ori_data/enhance_terms/SnomedCT_InternationalRF2_PRODUCTION_20250701T120000Z/Snapshot/Terminology/sct2_Description_Snapshot-en_INT_20250701.txt"

    def process_raw_data(self):
        from tqdm import tqdm
        with open(self.raw_data_path, 'r', encoding='utf-8') as infile:
            reader = infile.readlines()
            for line in tqdm(reader[1:]):
                _, _, active, _, conceptId, _, _, term, _ = line.strip().split('\t')
                if active: self.data_dict.data.setdefault(conceptId, []).append(term)
        self.clean_dict()


class AntonymProcessor(EnhanceDataProcessor):
    def __init__(self):
        super().__init__("../../data/supp/cleaned_data.json")
        self.raw_antonyms_path = "../../ori_data/supp/反义关系库.txt"
        self.raw_synonyms_path = "../../ori_data/supp/同义关系库.txt"
        self.degree_words = ['上升', '升高', '增加', '增长', '增强', '增高', '加重',
                             '下降', '降低', '减少', '减退', '减轻',
                             '正常', '异常', '过度', '畸形', '阳性', '阴性', '障碍', '缺乏', '紊乱',
                             '不足', '不良', '不明', '不全',
                             ]

    def process_raw_data(self):
        all_synonyms = set()

        with open(self.raw_synonyms_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        for line in lines:
            if ',同义,' not in line: continue
            term1, term2 = line.strip().split(',同义,')
            if term1 in self.degree_words or term2 in self.degree_words:
                all_synonyms.add(term1)
                all_synonyms.add(term2)
        with open(self.raw_antonyms_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        for line in lines:
            term1, term2 = line.strip().split('@')
            if term1 in all_synonyms or term2 in all_synonyms:
                self.data_dict.data.setdefault(term1, set()).add(term2)
                self.data_dict.data.setdefault(term2, set()).add(term1)
        for key, info in self.data_dict.data.items():
            self.data_dict.data[key] = list(info)
        print(self.data_dict.data.keys())
        print(len(self.data_dict.data))
        self.data_dict.save()


if __name__ == "__main__":
    data_processer = PedAllDataProcess()
    data_processer.process_test_data()
    data_processer.process_train_data()
    print(f"Train={len(data_processer.train_data.data)}\tTest={len(data_processer.test_data.data)}")

    data_processer = RarebenchDataProcess()
    data_processer.process_test_data()

    # umls_processor = UMLSProcessor()
    # umls_processor = SNOMEDCTProcessor()
    # umls_processor.process_raw_data()
    #
    # data_processor = AntonymProcessor()
    # data_processor.process_raw_data()
