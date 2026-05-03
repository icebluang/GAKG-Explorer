# src/calc_sis.py
import networkx as nx
import numpy as np
import pickle
import os
import math
from sentence_transformers import SentenceTransformer

# 配置路径
INPUT_GRAPH = "data/graph_index.pkl"
OUTPUT_GRAPH = "data/graph_index_sis.pkl"

# 定义会导致泛化的层级/包含关系
DILUTION_RELATIONS = {'is in', 'in', 'on', 'at', 'has', 'part of', 'contains', 'located in'}

def calculate_dilution_factor(degree: int) -> float:
    """
    [稀释核心函数 - 温和版]
    结合 LOW/HIGH 阈值，使用对数衰减代替反比例衰减。
    防止对中等度数的领域核心词（如 Basin, Region）惩罚过重。
    """
    # 1. 定义阈值
    LOW_T = 10.0   # 小于此值：绝对专业词 -> 权重 1.0
    HIGH_T = 50.0  # 大于此值：开始进入通用词范畴 -> 启动对数稀释
    
    # 2. 策略分支
    if degree <= LOW_T:
        # 【完全信任区】
        return 1.0
        
    elif degree >= HIGH_T:
        # 【温和抑制区】
        # 使用对数稀释：下降速度慢，保留大词的枢纽价值
        # log10(50) ≈ 1.7, alpha ≈ 0.58
        # log10(100) = 2.0, alpha = 0.5
        # log10(1000) = 3.0, alpha = 0.33 (旧代码这里是 0.01，太狠了)
        return 1.0 / math.log2(degree)
        
    else:
        # 【线性过渡区】 (10 < degree < 50)
        # 目标：让 alpha 从 1.0 平滑过渡到 HIGH_T 时的对数值
        
        # 计算右端点(50)时的 alpha 值，保证曲线连续
        target_alpha = 1.0 / math.log2(HIGH_T) # ≈ 0.588
        
        # 计算当前进度 (0.0 ~ 1.0)
        progress = (degree - LOW_T) / (HIGH_T - LOW_T)
        
        # 线性插值：Current = Start - progress * (Start - End)
        return 1.0 - (progress * (1.0 - target_alpha))

def compute_sis_and_save():
    print(f"🚀 [SIS Calc] Loading Graph from {INPUT_GRAPH}...")
    if not os.path.exists(INPUT_GRAPH):
        print("❌ Graph file not found. Please run build_graph.py first.")
        return

    with open(INPUT_GRAPH, 'rb') as f:
        G = pickle.load(f)

    # 确保节点顺序固定，以便向量对应
    nodes = sorted(list(G.nodes()))
    print(f"📊 Graph loaded: {len(nodes)} nodes, {G.number_of_edges()} edges.")

    # 1. 向量计算/加载
    print("🧠 Loading/Computing vectors...")
    vector_cache_path = INPUT_GRAPH.replace('.pkl', '_vectors.npy')
    
    # 尝试加载
    if os.path.exists(vector_cache_path):
        try:
            node_embeddings = np.load(vector_cache_path)
            if node_embeddings.shape[0] != len(nodes):
                print("   ⚠️ Cache mismatch. Re-computing...")
                raise ValueError
        except:
            model = SentenceTransformer('all-MiniLM-L6-v2')
            node_embeddings = model.encode(nodes, show_progress_bar=True)
            np.save(vector_cache_path, node_embeddings)
    else:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        node_embeddings = model.encode(nodes, show_progress_bar=True)
        np.save(vector_cache_path, node_embeddings)

    node_to_idx = {n: i for i, n in enumerate(nodes)}
    
    # 2. 预计算所有节点的入度 (In-Degree)
    print("🧮 Pre-calculating degrees...")
    in_degrees = dict(G.in_degree())
    
    # 初始化 SIS 分数
    sis_scores = {n: 0.0 for n in nodes}
    
    print("⚖️  Distributing weights (Relation-Aware & Degree-Corrected)...")
    count = 0
    
    # 3. 遍历每一条边进行分配
    for u, v, data in G.edges(data=True):
        if u not in node_to_idx or v not in node_to_idx: continue
        
        # A. 基础权重：语义相似度
        vec_u = node_embeddings[node_to_idx[u]]
        vec_v = node_embeddings[node_to_idx[v]]
        raw_sim = float(np.dot(vec_u, vec_v))
        sim = max(0.0, raw_sim)    
        rel = data.get('relation', 'unknown')
        
        # 计算两端节点的稀释系数
        d_v = in_degrees.get(v, 1) # 目标入度
        d_u = in_degrees.get(u, 1) # 源头入度
        
        alpha_v = calculate_dilution_factor(d_v)
        alpha_u = calculate_dilution_factor(d_u)

        # B. 权重分配逻辑
        if rel in DILUTION_RELATIONS:
            # === 策略 1: 包含/层级关系 (单向流动) ===
            # 逻辑：China (v) 被 Shanghai (u) 指向。
            # v 的度数很高 -> alpha_v 很小 -> v 得到的权重极小。
            # u 没送出去的权重 -> 留给 u 自己 (Self-Retention)。
            
            weight_to_v = sim * alpha_v
            weight_to_u = sim * (1.0 - alpha_v)
            
            # 更新边权 (游走变难)
            G[u][v]['weight'] = weight_to_v
            
        else:
            # === 策略 2: 交互/因果关系 (双向竞争) ===
            # 逻辑：Temperature (u, D=1000) -> Changes (v, D=2000)
            # 两个都是大通用词，alpha_u 和 alpha_v 都很小。
            # 结果：weight_to_v 和 weight_to_u 都很小。Changes 刷不到分！
            
            # 逻辑：Pollution (u, D=50) -> Groundwater (v, D=30)
            # 两个都是中等专业词，alpha 适中。
            # Groundwater 的 alpha 稍大，分得稍微多一点。
            
            total_alpha = alpha_v + alpha_u
            if total_alpha == 0: total_alpha = 0.001 # 防止除零
            
            ratio_v = alpha_v / total_alpha
            ratio_u = alpha_u / total_alpha
            
            # 乘以 0.8 是为了防止交互边过多导致整体分数膨胀
            weight_to_v = sim * ratio_v
            weight_to_u = sim * ratio_u
            
            # 更新边权 (游走时取一个折中值，保证还能稍微走动)
            G[u][v]['weight'] = (weight_to_v + sim) / 2

        # 累加分数
        sis_scores[v] += weight_to_v
        sis_scores[u] += weight_to_u
        
        count += 1
        if count % 20000 == 0: print(f"   Processed {count} edges...")

    # 4. 归一化与保存
    print("🏆 Normalizing & Saving...")
    max_s = max(sis_scores.values()) if sis_scores else 1.0
    for n in nodes:
        # 存入节点属性 sis_authority
        G.nodes[n]['sis_authority'] = (sis_scores[n] / max_s) * 100

    print("\n✅ Top 10 SIS-Authority (Optimized):")
    top_nodes = sorted(sis_scores.items(), key=lambda x: x[1], reverse=True)[:50]
    for i, (n, s) in enumerate(top_nodes, 1):
        print(f"{i}. {n} (Raw Score: {s:.2f})")

    with open(OUTPUT_GRAPH, 'wb') as f:
        pickle.dump(G, f)
    print(f"🎉 Done. SIS-Graph saved to {OUTPUT_GRAPH}")

if __name__ == "__main__":
    compute_sis_and_save()