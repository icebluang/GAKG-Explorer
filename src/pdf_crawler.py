# src/pdf_crawler.py
import os
import requests
import fitz  # PyMuPDF
import concurrent.futures
import time
import tempfile
import re
import shutil
from typing import List, Dict, Optional
from oafuncs.oa_down.literature import download5doi

class PDFCrawler:
    """
    负责根据 DOI 获取 PDF，优先使用 oafuncs 库下载，
    若失败则使用 Jina Reader 抓取网页正文。
    """
    def __init__(self, download_dir: str = "data/pdfs", email: str = "your_email@example.com"):
        self.download_dir = download_dir
        self.email = email
        if not os.path.exists(download_dir):
            os.makedirs(download_dir)
            
        self.headers = {
            "User-Agent": f"DeepResearchBot/1.0 (mailto:{self.email})"
        }

    def _extract_doi(self, text: str) -> Optional[str]:
        """从字符串中提取标准 DOI 格式"""
        if not text: return None
        doi_pattern = r'(10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+)'
        match = re.search(doi_pattern, text)
        return match.group(1) if match else None

    def _fetch_via_jina(self, url: str) -> Optional[str]:
        """保底方案：使用 Jina Reader 抓取网页 Markdown"""
        try:
            jina_url = f"https://r.jina.ai/{url}"
            resp = requests.get(jina_url, timeout=15)
            if resp.status_code == 200 and len(resp.text) > 500:
                print(f"我们无法获取pdf,爬取网页作为正文内容")
                return resp.text
        except Exception as e:
            print(f"  [Jina Error] {url}: {e}")
        return None

    def _pdf_to_markdown(self, file_path: str) -> str:
        """解析本地 PDF 为 Markdown"""
        text_content = ""
        try:
            with fitz.open(file_path) as doc:
                for i, page in enumerate(doc):
                    text = page.get_text()
                    text_content += f"\n\n## Page {i+1}\n{text}"
        except Exception as e:
            return f"[Parse Error] {e}"
        return text_content

    def process_single_paper(self, paper: Dict) -> Dict:
        """
        处理单篇论文的核心逻辑：oafuncs (PDF) -> Jina (Web) -> Snippet
        """
        doi_raw = paper.get('doi')
        url = paper.get('url')
        title = paper.get('title', 'untitled')
        clean_title = "".join([c for c in title if c.isalnum() or c==' ']).strip()
        
        paper['full_text'] = ""
        paper['pdf_local_path'] = ""
        doi = self._extract_doi(doi_raw) if doi_raw else None

        # --- 策略 1: 使用 oafuncs 下载 PDF ---
        if doi:
            print(f"[*] 尝试 DOI 下载: {title[:30]}...")
            with tempfile.TemporaryDirectory() as temp_dir:
                try:
                    # 调用 oafuncs 下载到临时目录
                    download5doi(store_path=temp_dir, doi_list=doi)
                    
                    # 查找下载的文件
                    downloaded_files = [f for f in os.listdir(temp_dir) if f.endswith('.pdf')]
                    if downloaded_files:
                        temp_path = os.path.join(temp_dir, downloaded_files[0])
                        final_save_path = os.path.join(self.download_dir, f"{clean_title}.pdf")
                        
                        # 移动到正式目录并保存路径
                        shutil.move(temp_path, final_save_path)
                        paper['pdf_local_path'] = final_save_path
                        
                        # 解析 PDF
                        markdown_text = self._pdf_to_markdown(final_save_path)
                        if len(markdown_text) > 500:
                            paper['full_text'] = markdown_text
                            paper['full_text_status'] = "Success (PDF)"
                            return paper
                except Exception as e:
                    print(f"  [oafuncs Error] {doi}: {e}")

        # --- 策略 2: 尝试 Jina Reader 抓取网页 (保底) ---
        if url:
            print(f"[*] 尝试网页抓取: {title[:30]}...")
            web_text = self._fetch_via_jina(url)
            if web_text:
                paper['full_text'] = web_text
                paper['full_text_status'] = "Success (Web)"
                return paper

        # --- 策略 3: 使用已有的 Snippet (最后的挣扎) ---
        snippet = paper.get('snippet', '')
        if len(snippet) > 100:
            paper['full_text'] = f"Abstract/Snippet: {snippet}"
            paper['full_text_status'] = "Success (Snippet)"
        else:
            paper['full_text_status'] = "Failed (No Content)"
            
        return paper

    def run(self, papers: List[Dict], top_n: int = 3) -> List[Dict]:
        """
        入口：并行处理前 N 篇论文，保持接口一致
        """
        target_papers = papers[:top_n]
        remaining_papers = papers[top_n:]
        
        processed_results = []
        print(f"\n🚀 启动深度爬取 (oafuncs + Jina) 前 {top_n} 篇...")
        
        # 建议并发数不要过大，防止 DOI 服务封锁 IP
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_to_paper = {executor.submit(self.process_single_paper, p): p for p in target_papers}
            
            for future in concurrent.futures.as_completed(future_to_paper):
                p = future.result()
                processed_results.append(p)
                status = p.get('full_text_status')
                print(f"   -> [{status}] {p.get('title')[:30]}...")

        return processed_results + remaining_papers
