# src/enricher.py
import requests
import time
from typing import List, Dict

class PaperEnricher:
    """
    专门负责利用 DOI 补全摘要的工具类
    (当前后端：Semantic Scholar)
    """
    def __init__(self):
        # Semantic Scholar 对 User-Agent 没有严格要求，但保留是个好习惯
        self.headers = {"User-Agent": "DeepResearch/1.0 (mailto:your_email@example.com)"}

    def fetch_abstract_via_semantic_scholar(self, doi: str) -> str:
        """通过 DOI 去 Semantic Scholar 查摘要"""
        if not doi: return ""
        
        # 1. 清洗 DOI，获取纯 DOI 字符串 (e.g., 10.1145/xxxx)
        clean_doi = doi.replace("https://doi.org/", "").replace("http://dx.doi.org/", "")
        
        try:
            # 2. 构建 Semantic Scholar Graph API 请求
            # 注意语法：graph/v1/paper/DOI:{doi}?fields=abstract
            url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{clean_doi}?fields=abstract"
            
            resp = requests.get(url, headers=self.headers, timeout=5)
            
            if resp.status_code == 200:
                data = resp.json()
                abstract = data.get('abstract')
                
                # 如果摘要存在且不是 None
                if abstract:
                    return abstract.strip()
            
            elif resp.status_code == 429:
                print(f"[!] 触发频率限制 (Rate Limit)，暂停 2 秒...")
                time.sleep(2) # 简单避让
                
        except Exception as e:
            # 打印错误方便调试，实际生产可以 log
            print(f"[!] 获取摘要出错 {clean_doi}: {e}")
            pass
            
        return ""

    def process(self, papers: List[Dict]) -> List[Dict]:
        """
        批处理：传入论文列表，原地修改并补全摘要
        """
        print(f"[*] 正在检查并补全 {len(papers)} 篇论文的摘要 (Source: Semantic Scholar)...")
        
        for i, p in enumerate(papers):
            # 如果已有长摘要，跳过
            current_abs = p.get('abstract')
            if current_abs and len(current_abs) > 50:
                continue

            doi = p.get('doi')
            p['old_abstract'] = p['abstract'] # 备份旧数据
            
            if doi:
                # 调用新的 Semantic Scholar 方法
                new_abs = self.fetch_abstract_via_semantic_scholar(doi)
                
                if new_abs:
                    p['abstract'] = new_abs
                    p['source'] = 'Semantic Scholar'
                    print(f"  [+] 成功补全第 {i+1} 篇: {doi}")
                else:
                    p['abstract'] = "摘要缺失 (No Abstract Found)"
                    print(f"  [-] 补全失败第 {i+1} 篇: {doi}")
                
                # Semantic Scholar 免费版 API 限制约为 100次/5分钟 (或者更低)
                # 为了防止被封 IP，每次请求后稍微 sleep 一下
                time.sleep(1) 
            else:
                p['abstract'] = "无DOI，无法补全"
                
        return papers