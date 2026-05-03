# src/search_engine.py
import os
import math
import pickle
import requests
import networkx as nx
import numpy as np
from typing import List, Dict, Union, Set

# --- 依赖库检查 ---
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_VECTOR_LIB = True
except ImportError:
    HAS_VECTOR_LIB = False
    print("⚠️ [Warning] 未检测到 sentence-transformers 库。")
    print("   向量化语义匹配功能将不可用，系统将回退到关键词匹配模式。")

class HybridGraphEngine:
    """
    [Core Algorithm Layer]
    负责：
    1. 加载 SIS-Rank 图谱 (结构+权威度)
    2. 向量化查询与寻找种子
    3. 语义衰减游走 (Spreading Activation)
    4. 动态锚点注入 (Domain Anchoring)
    5. 乘法融合 (Relevance * Authority)
    """
    def __init__(self, graph_path: str):
        # 1. 定义领域锚点 (Domain Anchors)
        # 用于将游走方向“拽”回地学领域
        self.DOMAIN_ANCHORS = ['geology']
        
        # 2. 优先加载 SIS 计算后的图 (包含 sis_authority 属性和纯语义边权)
        sis_path = graph_path.replace(".pkl", "_sis.pkl")
        load_path = sis_path if os.path.exists(sis_path) else graph_path
        
        print(f"⚙️ [GraphEngine] Loading Graph from: {load_path} ...")
        
        self.G = nx.DiGraph()
        self.authority_scores = {}
        
        # 3. 加载图数据
        if os.path.exists(load_path):
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, nx.Graph):
                    self.G = data
                    self.nodes = sorted(list(self.G.nodes()))
                    print(f"   ✅ Loaded {len(self.nodes)} nodes.")
                    
                    # 尝试获取 SIS-Rank
                    first_node = self.nodes[0] if self.nodes else None
                    if first_node and 'sis_authority' in self.G.nodes[first_node]:
                        print("   ✨ Using SIS-Rank Authority (Anti-Generalization).")
                        self.authority_scores = nx.get_node_attributes(self.G, 'sis_authority')
                    else:
                        print("   ⚠️ SIS-Rank not found. Fallback to PageRank.")
                        try:
                            self.authority_scores = nx.pagerank(self.G, alpha=0.85)
                        except:
                            self.authority_scores = {}
                else:
                    # 兼容旧格式
                    self.authority_scores = data
                    self.G.add_nodes_from(data.keys())
                    self.nodes = sorted(list(self.G.nodes()))
        else:
            print(f"   ❌ Graph file not found: {load_path}")
            self.nodes = []

        # 4. 权威度归一化 (Log-MinMax)
        self.norm_authority = self._normalize_scores(self.authority_scores)
        
        # 5. 加载/计算向量 (带缓存)
        if HAS_VECTOR_LIB and self.nodes:
            self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
            cache_path = "data/graph_index_vectors.npy"
            
            # 加载节点向量
            if os.path.exists(cache_path):
                try:
                    loaded = np.load(cache_path)
                    if loaded.shape[0] == len(self.nodes):
                        self.node_embeddings = loaded
                    else:
                        self._compute_vectors(cache_path)
                except:
                    self._compute_vectors(cache_path)
            else:
                self._compute_vectors(cache_path)
            
            # 预计算锚点向量
            print("   ⚓ Encoding Domain Anchors...")
            self.anchor_vecs = self.encoder.encode(self.DOMAIN_ANCHORS)
        else:
            self.encoder = None

    def _compute_vectors(self, save_path):
        try:
            print("   🐢 Computing vectors (First time only)...")
            self.node_embeddings = self.encoder.encode(self.nodes, show_progress_bar=True)
            np.save(save_path, self.node_embeddings)
        except:
            self.node_embeddings = None

    def _normalize_scores(self, raw_scores: Dict[str, float]) -> Dict[str, float]:
        if not raw_scores: return {}
        vals = list(raw_scores.values())
        min_v, max_v = min(vals), max(vals)
        log_min = math.log(min_v + 1e-20)
        log_max = math.log(max_v + 1e-20)
        denom = log_max - log_min if log_max != log_min else 1.0
        return {k: (math.log(v + 1e-20) - log_min) / denom for k, v in raw_scores.items()}

    def search(self, query: Union[str, List[str]], decay: float = 0.6, max_depth: int = 2) -> Dict[str, float]:
        """
        核心算法 V5 (最终逻辑)：
        1. Query Term (Top 1): Energy = 1.0
        2. Neighbor Terms (Top 2-5): Energy = Similarity Score
        3. Anchors: Dynamic Weight = (1.0 + Max_Neighbor_Sim) / 2
        4. Spreading: 基于纯语义边权
        5. Fusion: Energy * SIS_Rank
        """
        # 0. 降级处理
        if not self.encoder or not self.nodes:
            q_str = " ".join(query) if isinstance(query, list) else query
            return {k: v for k, v in self.norm_authority.items() if k in q_str.lower()}

        # 统一处理输入
        if isinstance(query, str):
            query_list = [query]
        else:
            query_list = query 
        current_layer = {}
        
        # 记录联想词(非查询词本身)的最高相似度
        max_neighbor_sim = 0.0

        # --- Step 1.1: 用户查询词注入 ---
        for q_term in query_list:
            q_vec = self.encoder.encode([q_term])
            sims = cosine_similarity(q_vec, self.node_embeddings)[0]
            
            # 找相似节点 Top 5
            SIM_THRESHOLD = 0.5
            
            # 2. 筛选：找到所有相似度 > 0.4 的索引
            valid_indices = np.where(sims > SIM_THRESHOLD)[0]
            
            # 3. 排序：对筛选出的结果按分数从低到高排序 (方便后面 reversed 取最大的)
            if len(valid_indices) > 0:
                # sims[valid_indices] 取出分数
                # argsort 得到相对顺序
                # valid_indices[...] 映射回原始图谱的节点索引
                sorted_indices = valid_indices[np.argsort(sims[valid_indices])]
            else:
                # 保底机制：如果没有任何词超过阈值，强制取 Top 1 (哪怕分数很低)
                # 避免查询生僻词时直接返回空
                sorted_indices = np.argsort(sims)[-1:]
            
            # 4. 安全截断 (Safety Cap)：
            # 如果有 1000 个词都 > 0.4，我们只取分数最高的 20 个作为种子
            # 防止能量过于分散，也能保证性能
            top_indices = sorted_indices[-20:] 
            
            # 倒序遍历 (Rank 0 是最相似的)
            for rank, idx in enumerate(reversed(top_indices)): 
                score = float(sims[idx])
                node = self.nodes[idx]
                
                if score > 0.4:
                    if rank == 0:
                        # Top 1 (查询词本身): 绝对信任
                        energy = 1.0
                    else:
                        # Top 2-5 (联想词): 使用原始相似度
                        energy = score
                        # 更新最大联想相似度
                        if score > max_neighbor_sim:
                            max_neighbor_sim = score
                    
                    # 叠加能量
                    current_layer[node] = max(current_layer.get(node, 0), energy)

        # --- Step 1.2: 领域锚点动态注入 ---
        # 动态权重: 介于 0.5 ~ 1.0 之间
        # 联想越丰富，说明语境越强，锚点权重越高，把方向拉得越稳
        anchor_weight = (1.0 + max_neighbor_sim) / 2.0
        
        anchor_sims = cosine_similarity(self.anchor_vecs, self.node_embeddings)
        for i in range(len(self.DOMAIN_ANCHORS)):
            best_idx = np.argmax(anchor_sims[i])
            node = self.nodes[best_idx]
            sim_score = anchor_sims[i][best_idx]
            
            if sim_score > 0.6:
                if node not in current_layer:
                    current_layer[node] = anchor_weight
                else:
                    # 如果锚点也是查询词，保留最大值
                    current_layer[node] = max(current_layer[node], anchor_weight)

        if not current_layer: return {}

        # --- Step 2: 语义游走 (Spreading Activation) ---
        local_relevance = current_layer.copy()
        
        for _ in range(max_depth):
            next_layer = {}
            for node, energy in current_layer.items():
                if energy < 0.01: continue
                if node not in self.G: continue
                
                for nbr in self.G.successors(node):
                    # 获取预计算的纯语义边权 (由 calc_sis.py 生成)
                    edge_w = self.G[node][nbr].get('weight', 0.5)
                    
                    # 能量传递
                    passed_energy = energy * decay * edge_w
                    
                    if passed_energy > 0.005:
                        local_relevance[nbr] = local_relevance.get(nbr, 0) + passed_energy
                        next_layer[nbr] = max(next_layer.get(nbr, 0), passed_energy)
            current_layer = next_layer

        # --- Step 3: 融合与制裁 (Relevance * SIS-Authority) ---
        final_profile = {}
        # 局部归一化 Relevance，方便计算
        max_rel = max(local_relevance.values()) if local_relevance else 1.0
        
        for node, raw_rel in local_relevance.items():
            rel_score = raw_rel / max_rel
            # 获取 SIS-Rank (已包含对通用词的惩罚)
            auth_score = self.norm_authority.get(node, 0.001)
            
            # 【核心公式】乘法制裁
            final_score = rel_score * auth_score
            
            if final_score > 0.01:
                final_profile[node] = final_score
                
        return final_profile


class AcemapGraphSearch:
    """
    [Business Logic Layer] - Pure Re-ranking
    负责 API 交互、画像打分、排序输出
    """
    def __init__(self, index_path: str = "data/graph_index.pkl"):
        self.graph_engine = HybridGraphEngine(index_path)
        self.api_url = "https://acemap.info/api/v1/work/search"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

    def _fetch_candidates(self, query_input: Union[str, List[str]], limit: int) -> List[Dict]:
        """分页获取大量候选结果"""
        # 1. 构建查询字符串
        if isinstance(query_input, list):
            base_query = " ".join(query_input)
        else:
            base_query = query_input
            
        # 2. 自动 Query Expansion (针对 API)
        search_query = base_query
        if len(base_query.split()) < 2 and len(base_query) < 10:
            search_query = f"{base_query}"
            print(f"   💡 API Query Expansion: '{base_query}' -> '{search_query}'")
            
        # 3. 分页抓取循环
        all_results = []
        PAGE_SIZE = 50 
        total_pages = math.ceil(limit / PAGE_SIZE)
        
        print(f"   ☁️ Fetching {limit} items for '{search_query}' ({total_pages} pages)...")

        for page in range(1, total_pages + 1):
            params = {
                "keyword": search_query, 
                "page": page, 
                "size": PAGE_SIZE, 
                "order": "desc"
            }
            try:
                resp = requests.get(self.api_url, params=params, headers=self.headers, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    batch = data.get('hits', []) or data.get('results', []) or data.get('data', [])
                    
                    if not batch: break # 没数据了
                    
                    all_results.extend(batch)
                    # 简单的进度展示
                    # print(f"      - Page {page}: Got {len(batch)} items.")
                else:
                    print(f"      ⚠️ Page {page} failed: {resp.status_code}")
                    break
            except Exception as e:
                print(f"      ⚠️ Error: {e}")
                break
            
            if len(all_results) >= limit: break
                
        return all_results[:limit]

    def _calculate_score(self, paper: Dict, query_profile: Dict[str, float],intent: str = "DEEPDIVE") -> float:
        """
        论文打分：分层匹配 + 摘要补偿 + 通用词降权 + Log-TF + 引用加成
        """
        final_score = 0.0
        if intent == "OVERVIEW":
            tf_factor = 0.25  # 综述模式：高频词加分显著，寻找 Review 类论文
        elif intent == "DEEPDIVE":
            tf_factor = 0.1  # 深潜模式：词频影响极小，只要命中就行
        # --- 特征提取 ---
        paper_concepts_set = set()
        for field in ['concepts', 'keywords', 'topics']:
            items = paper.get(field, [])
            if isinstance(items, list):
                for x in items:
                    if isinstance(x, str): paper_concepts_set.add(x.lower())
                    elif isinstance(x, dict): paper_concepts_set.add(x.get('display_name', '').lower())
        
        title_text = (paper.get('display_name') or paper.get('title') or "").lower()
        abstract_text = (paper.get('abstract') or "").lower()
        
        # --- 摘要缺失补偿 ---
        has_abstract = len(abstract_text) > 20
        compensation_factor = 2.5 if not has_abstract else 1.0

        matched_any = False
        
        # --- 遍历画像打分 ---
        for concept, weight in query_profile.items():
            concept = concept.lower()
            
            match_base = 0.0
            hit_source = ""
            
            # 分层匹配
            if concept in paper_concepts_set:
                match_base = weight * 1.2 * compensation_factor
                hit_source = "concept"
            elif concept in title_text:
                match_base = weight * 1.0 * compensation_factor
                hit_source = "title"
            elif concept in abstract_text:
                match_base = weight * 0.5
                hit_source = "abstract"
            
            if match_base == 0: continue
            matched_any = True

            # Log-TF 词频微调
            count = 1
            if hit_source == "abstract": count = abstract_text.count(concept)
            elif hit_source == "title": count = title_text.count(concept)
            count = max(1, count)
            tf_bonus = 1.0 + (tf_factor * math.log(count))
            
            final_score += match_base * tf_bonus

        # --- 引用数软加成 ---
        if matched_any:
            citations = paper.get('cited_by_count', 0) or 0
            # 100引用 -> x1.23, 0引用 -> x1.0
            impact_boost = 1.0 + (0.05 * math.log(citations + 1))
            final_score *= impact_boost
        
        return final_score

    def search(self, query_input: Union[str, List[str]], limit: int = 10, intent: str = "DEEPDIVE") -> List[Dict]:
        """
        对外接口: 支持 list 或 str
        """
        display_q = str(query_input)
        print(f"🔍 [Search] Query: {display_q}")
        
        # 1. 宽泛召回 (建议 200~500)
        candidates = self._fetch_candidates(query_input, 200) 
        if not candidates: return []
        print(f"   ✅ Fetched {len(candidates)} candidates.")

        # 2. 算法生成画像
        query_profile = self.graph_engine.search(query_input)
        if not query_profile:
            return candidates[:limit]

        # 打印 Top 20 画像供调试
        top_profile = sorted(query_profile.items(), key=lambda x: x[1], reverse=True)[:20]
        print(f"   🧠 Graph Profile (Top 20):")
        for i, (w, s) in enumerate(top_profile, 1):
            print(f"      {i}. {w}: {s:.4f}")

        # 3. 逐个打分
        for paper in candidates:
            score = self._calculate_score(paper, query_profile, intent = intent)
            paper['_algo_score'] = score
            paper['final_score'] = score
            paper['debug_info'] = {'score': round(score, 4), 'citations': paper.get('cited_by_count', 0)}

        # 4. 纯算法重排
        candidates.sort(key=lambda x: (x['final_score'], x.get('cited_by_count', 0)), reverse=True)
        return candidates[:limit]

# --- 测试入口 ---
if __name__ == "__main__":
    pkl_path = "data/graph_index.pkl"
    if not os.path.exists(pkl_path):
        print("❌ Data not found.")
    else:
        engine = AcemapGraphSearch(pkl_path)
        
        # 测试: 搜 "China Mountain"
        # 预期: Geology, Mountain, Orogeny 等词权重上升，China 权重下降
        test_query = ["climate change"]
        results = engine.search(test_query, limit=5, intent="OVERVIEW")
        
        print(f"\n🏆 Final Top 5 Results:")
        for i, res in enumerate(results, 1):
            title = res.get('display_name') or res.get('title') or "No Title"
            concepts = [c.get('display_name') if isinstance(c, dict) else c for c in res.get('concepts', [])[:5]]
            
            print(f"{i}. [Score: {res.get('final_score', 0):.4f}] {title}")
            print(f"   🧠 Concepts: {concepts}")
            print(f"   🔧 Debug: {res.get('debug_info')}")
            print("-" * 60)