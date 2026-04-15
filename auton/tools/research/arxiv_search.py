import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional


class ArxivSearcher:
    """Search arXiv for relevant papers."""
    
    BASE_URL = "http://export.arxiv.org/api/query"
    
    def search(self, query: str, max_results: int = 10) -> List[Dict]:
        """
        Search arXiv and return list of papers.
        
        Returns list of dicts with keys: title, authors, abstract, url, published, categories
        """
        params = urllib.parse.urlencode({
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        url = f"{self.BASE_URL}?{params}"
        
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                xml_data = resp.read().decode("utf-8")
        except Exception as e:
            return [{"error": str(e)}]
        
        return self._parse_xml(xml_data)
    
    def _parse_xml(self, xml_data: str) -> List[Dict]:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(xml_data)
        papers = []
        for entry in root.findall("atom:entry", ns):
            title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
            summary = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
            url = entry.find("atom:id", ns).text.strip()
            published = entry.find("atom:published", ns).text.strip()[:10]
            authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
            categories = [c.get("term") for c in entry.findall("atom:category", ns)]
            
            papers.append({
                "title": title,
                "authors": authors[:3],  # top 3
                "abstract": summary[:500],
                "url": url,
                "published": published,
                "categories": categories,
            })
        return papers
