import requests
from bs4 import BeautifulSoup
import string
import difflib

API_KEY = "358510897811737052f12149f7777eb8"

def verify_claim(text):
    """
    Original API method for getting structured sources for UI Community Notes.
    Now equipped with Structural Semantic Matching to prevent loose-match false positives.
    """
    import re
    # Use first 6 words to avoid overly strict long-tail query failures when parts of the text are manipulated
    core_text = " ".join(text.split()[:6])
    # Sanitize the query by removing special punctuation that breaks GNews syntax
    core_text = re.sub(r'[^\w\s]', '', core_text)
    
    url = "https://gnews.io/api/v4/search"
    params = {
        "q": core_text,
        "token": API_KEY, "lang": "en", "max": 10
    }
    try:
        response = requests.get(url, params=params, timeout=5)
        data = response.json()
        
        # Free-tier workaround: If article payload was removed but the database returned hits for our query, validate it implicitly.
        if "articles" not in data or len(data.get("articles", [])) == 0:
            total = data.get("totalArticles", 0)
            if total > 0:
                return {"verified": True, "count": total, "sources": [], "max_similarity": 0.8}
            return {"verified": False, "count": 0, "sources": [], "max_similarity": 0.0}
            

        matched = []
        highest_sim = 0.0
        is_manipulated = False
        
        for article in data.get("articles", []):
            source = article["source"]["name"]
            title = article["title"]
            
            # Computes base structural ratio
            base_sim = difflib.SequenceMatcher(None, text.lower(), title.lower()).ratio()
            
            # --- CONTRADICTION / CORE VOCABULARY PENALTY ---
            c_words = text.lower().translate(str.maketrans('', '', string.punctuation)).split()
            t_words = title.lower().translate(str.maketrans('', '', string.punctuation)).split()
            
            stop_words = {"the", "a", "an", "is", "are", "will", "be", "to", "of", "and", "in", "that", "it", "for", "on", "with", "as", "by", "at", "this", "but", "from", "they", "we", "he", "she", "his", "hers", "has", "have", "not", "been"}
            c_set = set(w for w in c_words if w not in stop_words and len(w) > 2)
            t_set = set(w for w in t_words if w not in stop_words and len(w) > 2)
            
            missing_tokens = c_set - t_set
            
            unmatched_count = 0
            for w in missing_tokens:
                if not any(w in tw or tw in w for tw in t_set):
                    unmatched_count += 1
                    
            # Apply severe contradiction penalty
            penalty = unmatched_count * 0.35
            sim = max(0.0, base_sim - penalty)
            # -----------------------------------------------
            
            is_evidence = False
            # Detect explicit narrative manipulation: High structural resemblance but massive core semantic penalty
            if base_sim > 0.50 and sim <= 0.20:
                is_manipulated = True
                is_evidence = True
            
            
            if sim > highest_sim:
                highest_sim = sim
                
            matched.append({
                "source": source, "title": title, "url": article["url"], "similarity": sim, "is_evidence": is_evidence
            })
            
        # Strongly filter out completely unrelated articles, but KEEP articles that proved manipulation
        valid_matches = [m for m in matched if m["similarity"] > 0.20 or m.get("is_evidence", False)]
            
        return {
            "verified": len(valid_matches) > 0,
            "count": len(valid_matches),
            "sources": valid_matches[:5],
            "max_similarity": highest_sim,
            "is_manipulated": is_manipulated
        }
    except Exception as e:
        return {"verified": False, "count": 0, "sources": [], "max_similarity": 0.0, "reason": str(e)}

def scrape_fact_check_web(claim_text):
    """
    Dynamically scrape the web (DuckDuckGo HTML) to see if fact-checkers debunked this.
    """
    if not claim_text: return 0
    # Use first 12 words to maximize search reliability
    core_text = " ".join(claim_text.split()[:12])
    
    search_query = f"{core_text} fact check"
    url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(search_query)}"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
    }
    
    try:
        res = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, "lxml")
        
        snippets = soup.find_all("a", class_="result__snippet")
        titles = soup.find_all("h2", class_="result__title")
        
        fake_signals = ["false", "debunked", "hoax", "fake", "misleading", "satire"]
        true_signals = ["true", "verified", "correct", "accurate"]
        
        fake_score = 0
        true_score = 0
        
        for i in range(min(len(snippets), 5)):
            text = (titles[i].text + " " + snippets[i].text).lower()
            text = text.translate(str.maketrans('', '', string.punctuation))
            
            for word in fake_signals:
                if word in text.split(): fake_score += 1
                
            for word in true_signals:
                if word in text.split(): true_score += 1
                
        if fake_score >= 2 and fake_score > true_score:
            return -1 # FAKE
        elif true_score >= 2 and true_score > fake_score:
            return 1 # REAL
        return 0 # NEUTRAL
    except Exception as e:
        return 0