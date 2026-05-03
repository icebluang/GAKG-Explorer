# src/data_loader.py
import pandas as pd
import networkx as nx
import pickle
import os
import re

class GAKGDataLoader:
    """
    [数据接口] 负责 GAKG 数据的加载、清洗、图构建与权威度计算。
    """
    def __init__(self, raw_path: str, output_path: str):
        self.raw_path = raw_path
        self.output_path = output_path
        
        # 预编译正则：允许字母、空格、连字符
        # ^[a-zA-Z\s\-]+$ 表示：
        # a-z: 小写字母
        # A-Z: 大写字母
        # \s: 空格
        # \-: 连字符 (如 sea-level)
        self.valid_pattern = re.compile(r'^[a-zA-Z\s\-]+$')

        # 定义领域黑名单
        self.blacklist = {
            # === 原有基础词 ===
            'the', 'and', 'which', 'that', 'based',
            
            # === 1. 学术/论文通用词 ===
            'study', 'analysis', 'method', 'result', 'results', 'data', 'model',
            'question', 'work', 'paper', 'article', 'journal', 'science', 
            'theory', 'solution', 'problem', 'case', 'cases', 'fact', 
            'addition', 'conclusion', 'discussion', 'introduction', 'reference',
            'experiment', 'experiments', 'laboratory', 'university', 'research',
            'development', 'performance', 'application', 'approach', 'system', 
            'systems', 'structure', 'book', 'law', 'combination', 'respect',
            'equation', 'evaluation', 'assessment', 'review', 'survey',
            'ability', 'part', 'way', 'form', 'size', 'range', 'diameter',
            'level', 'value', 'type', 'number', 'group', 'groups',
            
            # === 2. 生物/医学/心理学噪声 ===
            'mice', 'mouse', 'rat', 'rats', 'brain', 'mind', 'disease', 
            'health', 'medical', 'clinical', 'patient', 'patients',
            'animal', 'animals', 'human', 'humans', 'man', 'woman',
            'child', 'children', 'cell', 'cells', 'protein', 'gene',
            'species', 'plant', 'plants', 'bacterium', 'bacteria',
            
            # === 3. 扩充的通用停用词 ===
            'its', 'it', 'them', 'their', 'this', 'these', 'those',
            'other', 'such', 'some', 'all', 'any', 'each', 'most',
            'between', 'during', 'through', 'over', 'under', 'above', 'below',
            'with', 'from', 'into', 'within', 'without',
            
            # === 4. 过于宽泛的时空/通用概念 ===
            'time', 'year', 'years', 'day', 'days', 'today', 'future', 'history',
            'world', 'country', 'countries', 'city', 'cities',
            'region', 'regions', 'area', 'areas', 'zone', 'zones', 
            'site', 'sites', 'location', 'locations', 'place',
            'north', 'south', 'east', 'west',
            'nature', 'field',
            
            # === 5. 高频动词/抽象名词 (SIS-Rank 发现的噪声) ===
            'change', 'changes', 'increase', 'increases', 'decrease', 'decreases',
            'difference', 'differences', 'variation', 'variations', 'vary',
            'role', 'use', 'using', 'used', 'usage',
            'interest', 'progress', 'formation', 'production',
            'author', 'studies', 'study', 'application', 'applications',
            'presence', 'absence', 'abundance', 'subject', 'object',
            'state', 'condition', 'conditions', 'effect', 'effects',
            'position', 'growth', 'reduction', 'body', 'level', 'levels',
            'observation', 'observations', 'association', 'relation', 'relationship'
        }

    def _clean_node(self, node: str):
        """内部清洗逻辑"""
        if not isinstance(node, str): return None
        
        # 1. 基础清理
        node = node.lower().strip()
        
        # 2. 长度检查
        if len(node) < 3: return None
        
        # 3. 黑名单检查
        if node in self.blacklist: return None
        
        # 4. 【关键修正】正则检查：允许空格！
        # 如果包含数字、特殊符号(@#$%)，则丢弃
        if not self.valid_pattern.match(node):
            return None
            
        return node

    def build_and_save_index(self):
        """
        核心功能：执行 ETL 流程
        """
        print(f"🚀 [Data Collection] Loading raw data from {self.raw_path}...")
        if not os.path.exists(self.raw_path):
            raise FileNotFoundError(f"Raw data not found: {self.raw_path}")

        # 1. 加载数据
        df = pd.read_parquet(self.raw_path, columns=['subject', 'relation', 'object'])
        
        # 2. 构建图
        print("🕸️ [Data Processing] Building Graph & Cleaning noise...")
        G = nx.DiGraph()
        
        edges_to_add = []
        for _, row in df.iterrows():
            subj = self._clean_node(row['subject'])
            obj = self._clean_node(row['object'])
            
            # 处理 relation
            rel = row['relation']
            if isinstance(rel, str):
                rel_clean = rel.strip().lower()
            else:
                rel_clean = "unknown"

            if subj and obj and subj != obj:
                # 存入边
                edges_to_add.append((subj, obj, {'relation': rel_clean}))
        
        G.add_edges_from(edges_to_add)

        print(f"✅ Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        
        # 统计 Top 关系
        from collections import Counter
        rels = [d.get('relation', 'unknown') for u, v, d in G.edges(data=True)]
        print(f"   - Relation Distribution (Top 5): {Counter(rels).most_common(5)}")

        # 3. 计算基础特征 (PageRank 备用)
        print("🧮 [Feature Extraction] Computing PageRank Authority...")
        try:
            scores = nx.pagerank(G, alpha=0.85, max_iter=50)
            max_s = max(scores.values()) if scores else 1.0
            for node, score in scores.items():
                G.nodes[node]['pagerank'] = (score / max_s) * 100
        except Exception as e:
            print(f"⚠️ PageRank calculation failed: {e}")

        # 4. 保存
        print(f"💾 [Storage] Saving FULL Graph object to {self.output_path}...")
        with open(self.output_path, 'wb') as f:
            pickle.dump(G, f)
            
        print("🎉 Data Collection Pipeline Completed.")

if __name__ == "__main__":
    if not os.path.exists("data"): os.makedirs("data")
    loader = GAKGDataLoader("data/gakg_subset.parquet", "data/graph_index.pkl")
    loader.build_and_save_index()