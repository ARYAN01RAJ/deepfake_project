# models/retrieval.py
import requests
from typing import List, Dict, Any
from ddgs import DDGS
from urllib.parse import quote_plus

WIKI_API_SEARCH = "https://en.wikipedia.org/w/api.php"
WIKI_REST_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"

class Retriever:
    def __init__(self, wiki_limit=3, ddg_max=3):
        self.wiki_limit = wiki_limit
        self.ddg_max = ddg_max

    def wiki_search_snippets(self, query: str, limit=None) -> List[Dict[str,str]]:
        limit = limit or self.wiki_limit
        try:
            params = {"action":"query","list":"search","srsearch": query, "format":"json", "srlimit": limit}
            r = requests.get(WIKI_API_SEARCH, params=params, timeout=8)
            if r.status_code != 200:
                return []
            data = r.json()
            hits = data.get("query", {}).get("search", [])
            out = []
            for h in hits:
                title = h.get("title")
                try:
                    r2 = requests.get(WIKI_REST_SUMMARY + quote_plus(title), timeout=6)
                    if r2.status_code == 200:
                        j = r2.json()
                        extract = j.get("extract","")
                        out.append({"title": title, "snippet": extract, "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"})
                    else:
                        out.append({"title": title, "snippet": h.get("snippet",""), "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"})
                except Exception:
                    out.append({"title": title, "snippet": h.get("snippet",""), "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"})
            return out
        except Exception:
            return []

    def ddg_search_snippets(self, query: str, max_results=3) -> List[Dict[str,str]]:
        try:
            ddg = DDGS()
            rows = ddg.text(query, max_results=max_results)
            out = []
            for r in rows:
                out.append({"title": r.get("title",""), "snippet": r.get("body",""), "url": r.get("href","")})
            return out
        except Exception:
            return []

    def search(self, query: str):
        # returns list of candidate sources (wiki first then ddg)
        wiki = self.wiki_search_snippets(query, limit=self.wiki_limit)
        if wiki:
            return wiki
        return self.ddg_search_snippets(query, max_results=self.ddg_max)
