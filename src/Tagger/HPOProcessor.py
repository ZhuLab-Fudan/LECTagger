import os.path
# import re
from configs import ROOT_NODES, ORI_HPO_DIR, HPO_DIR
# from prompts import *
from DictLoader import DictLoader


# from tqdm import tqdm
# from utils import load_txt, dedup_dict_values, invert_dict, get_json_result


class HPOProcessor(object):
    def __init__(self):
        self.obo_path = os.path.join(ORI_HPO_DIR, "HPO/hp_20241212.obo")
        self.chpo_path = os.path.join(ORI_HPO_DIR, "CHPO/chpo_2024.txt")

        self.ori_hpo_dict = DictLoader(os.path.join(HPO_DIR, "HPO/ori_hpo_dict.json"))
        self.alt_dict = DictLoader(os.path.join(HPO_DIR, "HPO/alt_dict.json"))
        self.invert_alt_dict = DictLoader(os.path.join(HPO_DIR, "HPO/invert_alt_dict.json"))
        self.ori_hpo2id_dict = DictLoader(os.path.join(HPO_DIR, "HPO/ori_hpo2id_dict.json"))
        self.ori_id2hpo_dict = DictLoader(os.path.join(HPO_DIR, "HPO/ori_id2hpo_dict.json"))

        self.enhanced_hpo_dict = DictLoader(os.path.join(HPO_DIR, "HPO/enhanced_hpo_dict.json"))
        self.abbr_dict = DictLoader(os.path.join(HPO_DIR, "HPO/abbrs.json"))
        self.invert_abbr_dict = DictLoader(os.path.join(HPO_DIR, "HPO/invert_abbrs.json"))
        self.enhanced_hpo2id_dict = DictLoader(os.path.join(HPO_DIR, "HPO/enhanced_hpo2id_dict.json"))
        self.enhanced_id2hpo_dict = DictLoader(os.path.join(HPO_DIR, "HPO/enhanced_id2hpo_dict.json"))

        self.ori_chpo_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/ori_chpo_dict.json"))
        self.ori_chpo2id_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/ori_chpo2id_dict.json"))
        self.ori_id2chpo_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/ori_id2chpo_dict.json"))

        self.pheno_dict = DictLoader(os.path.join(HPO_DIR, "HPO/pheno_dict.json"))
        self.parent_map = DictLoader(os.path.join(HPO_DIR, "HPO/parent_map.json"))
        self.children_map = DictLoader(os.path.join(HPO_DIR, "HPO/children_map.json"))

        self.definition_dict = DictLoader(os.path.join(HPO_DIR, "HPO/definition_dict.json"))
        self.sibling_map = DictLoader(os.path.join(HPO_DIR, "HPO/sibling_map.json"))

        self.en2cn_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/en2cn_dict.json"))
        self.enhanced_chpo2id_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/enhanced_chpo2id_dict.json"))
        self.enhanced_id2chpo_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/enhanced_id2chpo_dict.json"))

        self.ancestors_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/ancestors_dict.json"))
        self.ancestors_name_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/ancestors_name_dict.json"))
        self.descendants_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/descendants_dict.json"))
        self.descendants_name_dict = DictLoader(os.path.join(HPO_DIR, "CHPO/descendants_name_dict.json"))

    def get_hpo_term(self, lines):
        """读取初始 HPO 字典"""
        hpo_id = None
        term_dict = {"alt_list": [], "synonym_list": [], "parent_list": [], "xref_umls": [], "xref_snomedct": []}
        for line in lines:
            line = line.strip()
            if line.startswith("id: "):
                hpo_id = line[4:]
                self.ori_hpo_dict.data.setdefault(hpo_id, {})
            elif line.startswith("name: "):
                term_dict["name"] = line[6:]
            elif line.startswith("def: "):
                term_dict["def"] = re.sub(r"\[.*?]", "", line[5:]).strip('" ')
            elif line.startswith("alt_id: "):
                term_dict["alt_list"].append(line[8:])
            elif line.startswith("synonym: "):
                m = re.search(r'"(.*?)"', line)
                if m: term_dict["synonym_list"].append(m.group(1).strip())
            elif line.startswith("is_a: "):
                term_dict["parent_list"].append(line[6:].split("!")[0].strip())
            elif line.startswith("is_obsolete: "):
                term_dict["is_obsolete"] = line[12:]
            elif line.startswith("replaced_by"):
                term_dict["replaced_by"] = line[12:]
            elif line.startswith("xref: UMLS:"):
                term_dict["xref_umls"].append(line[11:])
            elif line.startswith("xref: SNOMEDCT_US:"):
                term_dict["xref_snomedct"].append(line[18:])
        if hpo_id: self.ori_hpo_dict.data[hpo_id] = term_dict
        return hpo_id

    def get_alt_ids(self, hpo_id):
        """
        获取替换字典
        :param hpo_id: 当前 HPO ID
        :return: {"代表 HPO ID": ["被替代 HPO ID"]}
        """
        info = self.ori_hpo_dict.data[hpo_id]
        alt = self.alt_dict.data.setdefault(hpo_id, [])
        alt.extend(x for x in info.get("alt_list", []) if x not in alt)
        if info.get("is_obsolete") == "true":
            replace_id = info.get("replaced_by")
            if replace_id: self.alt_dict.data.setdefault(replace_id, []).append(hpo_id)

    def to_represent_id(self, current_id):
        alt_id = self.invert_alt_dict.data.get(current_id)
        if alt_id: return alt_id[0]
        return current_id

    def deduplicate(self, data_dict, key):
        """UMLS / SNOMDED-CT 引用去重"""
        from tqdm import tqdm
        new_map = {}
        for hpo_id, info in tqdm(data_dict.items()):
            for code in info.get(key, []):
                new_map.setdefault(code, set()).add(hpo_id)
        duplicate_dict = {code for code, ids in new_map.items() if len(ids) > 1}
        for hpo_id, info in tqdm(self.ori_hpo_dict.data.items()):
            info[key] = [code for code in info.get(key, []) if code not in duplicate_dict]
        print(f"[去重完成] 移除重复 {key}: {len(duplicate_dict)} 项")

    def convert_to_list(self, current_dict):
        for k, v in current_dict.data.items():
            current_dict.data[k] = list(v)
        return current_dict

    def get_ori_hpo_dict(self):
        """构建初始 HPO 字典"""
        obo_text = load_txt(self.obo_path).strip()
        for obo in obo_text.split("\n\n"):
            lines = obo.split("\n")
            if lines[0] != "[Term]": continue
            hpo_id = self.get_hpo_term(lines)
            self.get_alt_ids(hpo_id)
        self.deduplicate(data_dict=self.ori_hpo_dict.data, key="xref_umls")
        self.deduplicate(data_dict=self.ori_hpo_dict.data, key="xref_snomedct")
        self.ori_hpo_dict.save()
        self.alt_dict.save(dedup_dict_values(self.alt_dict.data))
        invert_alt_dict = invert_dict(self.alt_dict.data)
        for hpo_id in invert_alt_dict:
            main_ids = invert_alt_dict[hpo_id]
            invert_alt_dict[hpo_id] = [main_id for main_id in main_ids if main_id != hpo_id]
        self.invert_alt_dict.save(invert_alt_dict)

    def get_enhanced_hpo_dict(self):
        from SuppProcessor import UMLSProcessor, SNOMEDCTProcessor

        enhanced_data = self.ori_hpo_dict.load()
        umls_dict = UMLSProcessor().data_dict.data
        snomed_dict = SNOMEDCTProcessor().data_dict.data

        for hpo_id, info in enhanced_data.items():
            name = info.get("name", "")
            synonym_set = {name, name.lower()}
            for syn in info.get("synonym_list", []):
                synonym_set.add(syn)
                synonym_set.add(syn.lower())
            for xref_id in info.get("xref_umls", []):
                terms = umls_dict.get(xref_id)
                if not terms: continue
                synonym_set.update(terms)
                synonym_set.update([t.lower() for t in terms])
            for xref_id in info.get("xref_snomedct", []):
                terms = snomed_dict.get(xref_id)
                if not terms: continue
                synonym_set.update(terms)
                synonym_set.update([t.lower() for t in terms])
            for term in list(synonym_set):
                if term.isalnum() and all(c.isupper() or c.isdigit() for c in term):
                    synonym_set.discard(term)
                    term_lower = term.lower()
                    synonym_set.discard(term_lower)
                    if len(term_lower) <= 5:
                        self.abbr_dict.data.setdefault(hpo_id, []).append(term)
                        print(f'[HPOID] {hpo_id}\t[NAME] {name} \t[ABBR] {term}')
            enhanced_data[hpo_id]["synonym_list"] = synonym_set

        for hpo_id, info in enhanced_data.items():
            abbrs = self.abbr_dict.data.get(hpo_id, [])
            new_synonym_set, new_abbr_set = set(), set()
            for term in info["synonym_list"]:
                if any(abbr.lower() in term for abbr in abbrs): continue
                if ' - ' in term:
                    abbr = term.split(' - ')[0]
                    if 1 < len(abbr) < 6 and abbr.isupper():
                        new_abbr_set.add(abbr)
                        print(f'[HPOID] {hpo_id}\t[NAME] {term} \t[ABBR] {abbr}')
                    continue
                new_synonym_set.add(term)
            enhanced_data[hpo_id]["synonym_list"] = sorted(list(new_synonym_set))
            self.abbr_dict.data[hpo_id] = sorted(list(new_abbr_set))
        self.enhanced_hpo_dict.save(enhanced_data)
        self.abbr_dict.save()
        self.invert_abbr_dict.save(invert_dict(self.abbr_dict.data))

    def get_ori_chpo_dict(self):
        import copy
        hpo_data = self.enhanced_hpo_dict.data
        chpo_data = copy.deepcopy(hpo_data)
        chpo_list = load_txt(self.chpo_path).strip().split("\n")
        for chpo in chpo_list[1:]:
            hpo_id, _, name_cn = chpo.split("\t")
            name_cn_list = [word for word in name_cn.split('；') if word != '']
            chpo_data[hpo_id]["name_cn"] = name_cn_list[0] if name_cn_list else ""
            chpo_data[hpo_id]["synonym_cn_list"] = name_cn_list
        self.ori_chpo_dict.save(chpo_data)

    def get_pheno_dict(self, root_nodes=None, source_dict=None):
        from collections import deque, defaultdict
        if root_nodes is None: root_nodes = ["HP:0000118"]
        if source_dict is None: source_dict = self.ori_chpo_dict
        # Step 1: 构建 parent -> children 索引
        chpo = source_dict.data
        parent_to_children = defaultdict(set)
        for cid, cinfo in chpo.items():
            cid_main = self.to_represent_id(cid)
            for pid in cinfo.get("parent_list", []):
                parent_to_children[self.to_represent_id(pid)].add(cid_main)
        # Step 2: 广度优先遍历子树
        queue = deque({self.to_represent_id(rid) for rid in root_nodes})
        visited = set()
        pheno_dict = {}
        parent_map = defaultdict(set)
        children_map = defaultdict(set)
        while queue:
            hpo_id = queue.popleft()
            if hpo_id in visited or hpo_id not in chpo: continue
            visited.add(hpo_id)
            info = chpo[hpo_id]
            pheno_dict[hpo_id] = {"MAIN_EN": info["name"], "MAIN_CN": info.get("name_cn", ""),
                                  "EN": info.get("synonym_list", [info["name"]]),
                                  "CN": info.get("synonym_cn_list", []),
                                  "DEF": info.get("def", "")}
            for cid in parent_to_children.get(hpo_id, []):
                child_main = self.to_represent_id(cid)
                if child_main in visited or child_main not in chpo: continue
                parent_map[child_main].add(hpo_id)
                children_map[hpo_id].add(child_main)
                queue.append(child_main)
        # 保存到文件
        self.pheno_dict.save(pheno_dict)
        self.parent_map.save({k: list(v) for k, v in parent_map.items()})
        self.children_map.save({k: list(v) for k, v in children_map.items()})

    def get_original_definition(self):
        pheno_dict = self.pheno_dict.data
        definition_dict = self.definition_dict.data
        if definition_dict == {}:
            for hpo_id, info in pheno_dict.items():
                if info.get("DEF") and hpo_id not in definition_dict:
                    definition_dict[hpo_id] = info["DEF"]
        self.definition_dict.save()

    def get_llm_definition(self, modelname, save_every=100):
        from configs import GPT_KEY, GPT_BASE
        from LLM import GPTClient

        def find_nearest_defined_ancestor(current_id):
            visited = set()
            stack = [current_id]
            while stack:
                current_id = stack.pop()
                if current_id in visited: continue
                visited.add(current_id)
                if pheno_dict[current_id].get("DEF"):
                    return current_id
                stack.extend(self.parent_map.data.get(current_id, []))
            return None

        pheno_dict = self.pheno_dict.data
        definition_dict = self.definition_dict.data
        llm = GPTClient(api_key=GPT_KEY, base_url=GPT_BASE, system_prompt=DEF_SYSTEM_PROMPT)
        count = 0
        # for hpo_id, info in tqdm(pheno_dict.items()):
        for hpo_id, info in pheno_dict.items():
            if hpo_id in definition_dict: continue
            ancestor_id, name_en = find_nearest_defined_ancestor(hpo_id), info["MAIN_EN"]
            if ancestor_id:
                prompt = definition_prompt(name_en, pheno_dict[ancestor_id]["MAIN_EN"], definition_dict[ancestor_id])
            else:
                prompt = definition_prompt(name_en)
            print('=' * 30 + f'\n[PROMPT] {prompt}')
            input()
        #     try:
        #         completion = llm.chat_completions_create(
        #             model=modelname,
        #             messages=[{'role': 'assistant', 'content': prompt}],
        #             temperature=0.0
        #         )
        #         if completion:
        #             self.definition_dict.data[hpo_id] = completion['choices'][0]['message']['content'].strip()
        #             print(f'[NEW DEF] {self.definition_dict.data[hpo_id]}')
        #             count += 1
        #     except Exception as e:
        #         print(f'[Error] {hpo_id}: {e}')
        #         continue
        #     if count > 0 and count % save_every == 0: self.definition_dict.save()
        # self.definition_dict.save()
        # for hpo_id, definition in definition_dict.items():
        #     pheno_dict[hpo_id]["DEF"] = definition
        # self.pheno_dict.save(pheno_dict)

    def get_ori_hpo_id_maps(self):
        for hpo_id, info in self.ori_hpo_dict.data.items():
            if hpo_id not in self.pheno_dict.data: continue
            name = info['name']
            self.ori_id2hpo_dict.data.setdefault(hpo_id, set()).add(name)
            self.ori_hpo2id_dict.data.setdefault(name, set()).add(hpo_id)
        self.convert_to_list(self.ori_id2hpo_dict).save()
        self.convert_to_list(self.ori_hpo2id_dict).save()

    def get_enhanced_hpo_id_maps(self):
        for hpo_id, info in self.enhanced_hpo_dict.data.items():
            if hpo_id not in self.pheno_dict.data: continue
            names = info['synonym_list']
            for name in names:
                self.enhanced_id2hpo_dict.data.setdefault(hpo_id, []).append(name)
                self.enhanced_hpo2id_dict.data.setdefault(name, []).append(hpo_id)
        self.convert_to_list(self.enhanced_id2hpo_dict).save()
        self.convert_to_list(self.enhanced_hpo2id_dict).save()

    def get_ori_chpo_id_maps(self):
        for hpo_id, info in self.ori_chpo_dict.data.items():
            if hpo_id not in self.pheno_dict.data: continue
            name = info.get('name_cn')
            if not name: continue
            self.ori_id2chpo_dict.data.setdefault(hpo_id, set()).add(name)
            self.ori_chpo2id_dict.data.setdefault(name, set()).add(hpo_id)
        self.convert_to_list(self.ori_id2chpo_dict).save()
        self.convert_to_list(self.ori_chpo2id_dict).save()

    #

    def get_llm_en2cn_dict(self, modelname):
        llm = GPTClient(api_key=GPT_KEY, base_url=GPT_BASE, system_prompt=TRANS_SYSTEM_PROMPT)
        count = 0
        sibling_map = {}
        for hpo_id, info in self.pheno_dict.data.items():
            sibling_list = []
            for parent in self.parent_map.data.get(hpo_id, []):
                sibling_list.extend([child for child in self.children_map.data[parent] if child != hpo_id])
            sibling_map[hpo_id] = sibling_list
            sibling_names = []
            for sibling in sibling_list:
                sibling_info = self.pheno_dict.data[sibling]
                sibling_names.append(
                    f"{sibling}\tEnglish Name: {sibling_info['MAIN_EN']}\tChinese Name: {sibling_info['MAIN_CN']}")
            for term in self.ori_id2hpo_dict.data[hpo_id]:
                if f"{hpo_id}___{term}" in self.en2cn_dict.data: continue
                prompt = translation_prompt(term_en=f"{hpo_id}\tEnglish Name: {term}", definition_en=info["DEF"],
                                            reference_zh=info["MAIN_CN"],
                                            siblings=sibling_names)
                print('=' * 30)
                print('[PROMPT]', prompt)
                input()
        #         try:
        #             completion = llm.chat_completions_create(
        #                 model=modelname,
        #                 messages=[{'role': 'assistant', 'content': prompt}],
        #                 temperature=1.0
        #             )
        #             if completion:
        #                 self.en2cn_dict.data[f"{hpo_id}___{term}"] = completion['choices'][0]['message'][
        #                     'content'].strip()
        #                 count += 1
        #                 if count % 100 == 0: self.en2cn_dict.save()
        #                 print('[TRANS]', self.en2cn_dict.data[f"{hpo_id}___{term}"])
        #         except Exception as e:
        #             print(f"[Error] {hpo_id}: {e}")
        #             continue
        # self.en2cn_dict.save()
        # self.sibling_map.save(sibling_map)

    def get_llm_enhanced_dict(self):
        for key, info in tqdm(self.en2cn_dict.data.items()):
            hpo_id, name = key.split("___")
            response = get_json_result(info)
            if not response:
                del self.en2cn_dict.data[key]
                self.get_llm_en2cn_dict(modelname='gpt-4o')
                response = get_json_result(self.en2cn_dict.data[key])
            candidates, abbrs = response['Chinese_Term_Candidates'], response['Possible_Abbreviations']
            self.pheno_dict.data[hpo_id].setdefault("LLM_CN", []).extend(candidates)
            self.pheno_dict.data[hpo_id].setdefault("ABBR_CN", []).extend(abbrs)
        for k, v in self.pheno_dict.data.items():
            self.pheno_dict.data[k]["LLM_CN"] = list(set(v["LLM_CN"]))
            self.pheno_dict.data[k]["ABBR_CN"] = list(set(v["ABBR_CN"]))
        self.pheno_dict.save()

    def get_enhanced_chpo_id_maps(self):
        for hpo_id, info in self.pheno_dict.data.items():
            name = info['MAIN_CN']
            if name:
                self.enhanced_id2chpo_dict.data.setdefault(hpo_id, set()).add(name)
                self.enhanced_chpo2id_dict.data.setdefault(name, set()).add(hpo_id)
            synonyms, abbrs = info['LLM_CN'], info['ABBR_CN']
            for synonym in synonyms:
                if name and 2 < len(synonym) < 4 and synonym != name and synonyms.count(
                        synonym) < 2 and synonym not in abbrs:
                    continue
                self.enhanced_id2chpo_dict.data.setdefault(hpo_id, set()).add(synonym)
                self.enhanced_chpo2id_dict.data.setdefault(synonym, set()).add(hpo_id)
        self.convert_to_list(self.enhanced_id2chpo_dict).save()
        self.convert_to_list(self.enhanced_chpo2id_dict).save()

    def get_ancestors_dict(self, roots):
        from collections import deque, defaultdict
        children_map = self.children_map.data
        ancestors = defaultdict(set)
        queue = deque(roots)
        for root in roots: ancestors[root].add(root)

        while queue:
            cur = queue.popleft()
            for child in children_map.get(cur, []):
                before = len(ancestors[child])
                ancestors[child].update(ancestors[cur])
                ancestors[child].add(child)
                if len(ancestors[child]) > before: queue.append(child)

        for hpo_id, info in ancestors.items():
            self.ancestors_dict.data[hpo_id] = list(info)
        for hpo_id, ancestor_list in ancestors.items():
            self.ancestors_name_dict.data[hpo_id] = [
                item for anc_id in ancestor_list
                for item in self.enhanced_id2chpo_dict.data.get(anc_id, [])]
        self.ancestors_dict.save()
        self.ancestors_name_dict.save()

    def get_descendants_dict(self):
        from collections import deque, defaultdict
        patient_map = self.parent_map.data
        descendants = defaultdict(set)
        queue = deque()
        for node in patient_map:
            descendants[node].add(node)
            queue.append(node)
        while queue:
            cur = queue.popleft()
            for parent in patient_map.get(cur, []):
                before = len(descendants[parent])
                descendants[parent].update(descendants[cur])
                if len(descendants[parent]) > before: queue.append(parent)

        for hpo_id, info in descendants.items():
            self.descendants_dict.data[hpo_id] = list(info)
        for hpo_id, descendant_list in descendants.items():
            self.descendants_name_dict.data[hpo_id] = [
                item for anc_id in descendant_list
                for item in self.enhanced_id2chpo_dict.data.get(anc_id, [])]
        self.descendants_dict.save()
        self.descendants_name_dict.save()


if __name__ == '__main__':
    from tqdm import tqdm

    hpo_processor = HPOProcessor()
    # hpo_processor.get_ori_hpo_dict()
    # hpo_processor.get_enhanced_hpo_dict()
    # hpo_processor.get_ori_chpo_dict()
    # hpo_processor.get_pheno_dict(root_nodes=ROOT_NODES, source_dict=hpo_processor.ori_chpo_dict)
    
    # hpo_processor.get_original_definition()
    # hpo_processor.get_llm_definition(modelname="gpt-4o")
    
    # hpo_processor.get_ori_hpo_id_maps()
    # hpo_processor.get_enhanced_hpo_id_maps()
    # hpo_processor.get_ori_chpo_id_maps()
    # hpo_processor.get_llm_en2cn_dict(modelname='gpt-4o')
    # hpo_processor.get_llm_enhanced_dict()
    # hpo_processor.get_enhanced_chpo_id_maps()
    
    # hpo_processor.get_ancestors_dict(roots=ROOT_NODES)
    # hpo_processor.get_descendants_dict()
