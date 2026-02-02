"""
News scraper module for fetching Indian market-related news and events.
"""

import requests
import feedparser
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class NewsSource:
    """Base class for news sources"""
    
    def __init__(self, name: str, base_url: str):
        self.name = name
        self.base_url = base_url
    
    def fetch_news(self, keywords: List[str], limit: int = 10) -> List[Dict]:
        raise NotImplementedError


class RSSNewsSource(NewsSource):
    """RSS-based news source"""
    
    def __init__(self, name: str, rss_url: str):
        super().__init__(name, rss_url)
        self.rss_url = rss_url
    
    def fetch_news(self, keywords: List[str] = None, limit: int = 10) -> List[Dict]:
        try:
            feed = feedparser.parse(self.rss_url)
            articles = []
            
            for entry in feed.entries[:limit]:
                article = {
                    'title': entry.title if hasattr(entry, 'title') else 'No title',
                    'summary': entry.summary if hasattr(entry, 'summary') else '',
                    'link': entry.link if hasattr(entry, 'link') else '',
                    'published': entry.published if hasattr(entry, 'published') else '',
                    'source': self.name,
                    'content': self._extract_content(entry.link) if hasattr(entry, 'link') else ''
                }
                
                # Filter by keywords if provided
                if keywords:
                    text_to_check = f"{article['title']} {article['summary']}".lower()
                    if any(keyword.lower() in text_to_check for keyword in keywords):
                        articles.append(article)
                else:
                    articles.append(article)
            
            return articles
            
        except Exception as e:
            logger.error(f"Error fetching RSS news from {self.name}: {e}")
            return []
    
    def _extract_content(self, url: str) -> str:
        """Extract article content from URL"""
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text content
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text[:2000]  # Limit content length
            
        except Exception as e:
            logger.error(f"Error extracting content from {url}: {e}")
            return ""


class IndianMarketNewsScraper:
    """Main news scraper for Indian market-related news"""
    
    def __init__(self):
        self.sources = [
            RSSNewsSource("Economic Times", "https://economictimes.indiatimes.com/rssfeedstopstories.cms"),
            RSSNewsSource("Business Standard", "https://www.business-standard.com/rss/home_page_top_stories.rss"),
            RSSNewsSource("Moneycontrol", "https://www.moneycontrol.com/rss/MCtopnews.xml"),
            RSSNewsSource("LiveMint", "https://www.livemint.com/rss/markets"),
            RSSNewsSource("NDTV Business", "https://feeds.feedburner.com/ndtvprofit-latest"),
        ]
        
        self.market_keywords = [
            'stock market', 'sensex', 'nifty', 'bse', 'nse', 'shares', 'equity',
            'mutual funds', 'ipos', 'bonds', 'commodities', 'currency', 'rupee',
            'inflation', 'interest rates', 'rbi', 'monetary policy', 'gdp',
            'economy', 'budget', 'taxes', 'fdi', 'fii', 'dii', 'market volatility',
            'earnings', 'results', 'corporate', 'banking', 'finance', 'trade war',
            'oil prices', 'gold', 'silver', 'trading', 'investment'
        ]
    
    def get_market_news(self, hours_back: int = 24, max_articles: int = 50) -> List[Dict]:
        """Fetch market-related news from all sources"""
        all_articles = []
        
        for source in self.sources:
            logger.info(f"Fetching news from {source.name}")
            try:
                articles = source.fetch_news(self.market_keywords, limit=max_articles // len(self.sources))
                all_articles.extend(articles)
            except Exception as e:
                logger.error(f"Error fetching news from {source.name}: {e}")
        
        # Remove duplicates based on title similarity
        unique_articles = self._remove_duplicates(all_articles)
        
        # Sort by relevance and recency
        sorted_articles = sorted(unique_articles, 
                               key=lambda x: self._calculate_relevance_score(x), 
                               reverse=True)
        
        return sorted_articles[:max_articles]
    
    def _remove_duplicates(self, articles: List[Dict]) -> List[Dict]:
        """Remove duplicate articles based on title similarity"""
        unique_articles = []
        seen_titles = set()
        
        for article in articles:
            title_words = set(article['title'].lower().split())
            is_duplicate = False
            
            for seen_title in seen_titles:
                seen_words = set(seen_title.split())
                # If more than 70% words match, consider it duplicate
                overlap = len(title_words.intersection(seen_words))
                if overlap / max(len(title_words), len(seen_words), 1) > 0.7:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_articles.append(article)
                seen_titles.add(article['title'].lower())
        
        return unique_articles
    
    def _calculate_relevance_score(self, article: Dict) -> float:
        """Calculate relevance score for market news"""
        score = 0.0
        text = f"{article['title']} {article['summary']}".lower()
        
        # Score based on market keywords
        for keyword in self.market_keywords:
            if keyword in text:
                score += 1.0
        
        # Boost score for high-impact keywords
        high_impact_keywords = ['sensex', 'nifty', 'rbi', 'budget', 'gdp', 'inflation']
        for keyword in high_impact_keywords:
            if keyword in text:
                score += 2.0
        
        # Boost score for recent articles
        # (This is simplified - in real scenario, you'd parse the published date)
        score += 1.0
        
        return score


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    scraper = IndianMarketNewsScraper()
    news = scraper.get_market_news(max_articles=10)
    
    for article in news:
        print(f"\nTitle: {article['title']}")
        print(f"Source: {article['source']}")
        print(f"Summary: {article['summary'][:200]}...")