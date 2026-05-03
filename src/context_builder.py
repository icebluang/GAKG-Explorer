# main_pdf.py
import os
import time
from .search_engine import AcemapGraphSearch
from .enricher import PaperEnricher
from .pdf_crawler import PDFCrawler

class ContextBuilder:
    def __init__(self):
        # 建议加上初始化，虽然这里暂时没用到成员变量，但符合规范
        pass
    def generate_context(self, query, intent):
        print(f"🚀 [Deep Research] Starting pipeline for query: {query}")
        
        # --- 1. 搜索与重排 (Search & Re-rank) ---
        # 使用新版 SIS-Rank 引擎
        # 注意：graph_index.pkl 是入口，内部会自动寻找 _sis.pkl
        searcher = AcemapGraphSearch("data/graph_index.pkl")
        
        # 建议获取 Top 20 精华论文进行深度处理
        # 新引擎内部已经做了宽泛召回(50篇) -> 算法重排 -> 截断
        papers = searcher.search(query, limit=20, intent=intent)
        
        if not papers:
            print("❌ 未找到相关文献，流程终止。")
            return ""
            
        print(f"✅ 1. 搜索完成，筛选出 {len(papers)} 篇高价值论文 (SIS-Ranked)")

        # --- 2. 补全摘要 (Enrich) ---
        # 针对 Acemap 缺失摘要的情况，去 Semantic Scholar 补全
        enricher = PaperEnricher()
        papers = enricher.process(papers)
        print("✅ 2. 摘要补全完成")

        # --- 3. 爬取全文 (Crawl) ---
        # 尝试下载 PDF 或抓取网页
        # download_dir 建议设置为 data/pdfs
        crawler = PDFCrawler(download_dir="data/pdfs")
        
        # 对所有筛选出的 Top 20 论文尝试爬取全文
        print("⬇️ 3. 开始爬取全文 (这可能需要一些时间)...")
        papers = crawler.run(papers, top_n=len(papers))
        print("✅ 3. 全文爬取结束")

        # --- 4. 组装 Context 给 LLM ---
        # 这一步将结构化数据转为 Agent 可读的 Prompt 文本
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        context_str = f"# Deep Research Report Context\n"
        context_str += f"**Topic**: {query}\n"
        context_str += f"**Generated Time**: {timestamp}\n"
        context_str += f"**Total Papers**: {len(papers)}\n\n"
        
        for i, p in enumerate(papers, 1):
            title = p.get('display_name') or p.get('title')
            # 新引擎的分数存储在 'final_score' 字段
            score = p.get('final_score', 0)
            citations = p.get('cited_by_count', 0)
            year = p.get('publication_year', 'N/A')
            doi = p.get('doi', 'N/A')
            
            # 优先使用爬取到的全文，其次是摘要
            full_text = p.get('full_text', '')
            source_status = p.get('full_text_status', 'Abstract Only')
            
            # 获取摘要作为备选
            abstract = p.get('abstract', 'N/A')
            
            context_str += f"={'='*20}\n"
            context_str += f"Paper ID: {i}\n"
            context_str += f"Title: {title}\n"
            context_str += f"Year: {year} | Citations: {citations}\n"
            context_str += f"Relevance Score: {score:.4f}\n"
            context_str += f"DOI: {doi}\n"
            context_str += f"Content Source: {source_status}\n"
            context_str += f"-{'='*10}-\n"
            
            if full_text and len(full_text) > 500:
                # 如果有全文，截取前 3000 字符防止 Token 溢出 (可视模型能力调整)
                # 或者由 Agent 自行总结，这里提供尽可能多的内容
                preview = full_text[:5000] + "\n...(truncated)..." if len(full_text) > 5000 else full_text
                context_str += f"**Full Text Content:**\n{preview}\n"
            else:
                context_str += f"**Abstract:**\n{abstract}\n"
                
            context_str += "\n\n"

        # 5. 保存 context 到文件
        output_path = "data/deep_research_context.txt"
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(context_str)
        
        print(f"💾 [Success] 上下文已保存至: {output_path}")
        return context_str, output_path

if __name__ == "__main__":
    # 使用列表查询，激活新引擎的“锚点加权”功能
    # 系统会分别处理 'china' 和 'mountain'，并将 'geology' 等词作为背景锚点
    query = ["china", "mountain"] 
    
    context, _ = ContextBuilder.generate_context(query) # 这里返回值我改过了
    
    # 打印前 500 个字符预览
    print("\n--- Context Preview ---")
    print(context[:500] + "...")
    print("\n下一步：运行 python src/deep_agent.py 开始生成报告")