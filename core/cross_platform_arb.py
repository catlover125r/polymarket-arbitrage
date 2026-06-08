"""
Cross-Platform Arbitrage Engine
===============================

Detects arbitrage opportunities between Polymarket and Kalshi prediction markets.

When the same prediction is priced differently on both platforms, we can:
- Buy YES on cheaper platform, sell YES on expensive platform
- Or buy NO on cheaper platform, sell NO on expensive platform
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Optional

from polymarket_client.models import Market, OrderBook, Opportunity, OpportunityType

logger = logging.getLogger(__name__)


@dataclass
class MarketPair:
    """A matched pair of markets on Polymarket and Kalshi."""
    polymarket_id: str
    kalshi_ticker: str
    polymarket_question: str
    kalshi_title: str
    similarity_score: float
    category: str = ""
    
    # Timestamps
    matched_at: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def pair_id(self) -> str:
        """Unique identifier for this pair."""
        return f"poly:{self.polymarket_id}|kalshi:{self.kalshi_ticker}"


@dataclass
class CrossPlatformOpportunity:
    """Arbitrage opportunity between Polymarket and Kalshi."""
    opportunity_id: str
    market_pair: MarketPair
    
    # Direction: which platform to buy/sell on
    buy_platform: str  # "polymarket" or "kalshi"
    sell_platform: str
    token: str  # "YES" or "NO"
    
    # Prices
    buy_price: float
    sell_price: float
    
    # Edge calculation
    gross_edge: float  # sell_price - buy_price
    net_edge: float    # After fees
    edge_pct: float    # As percentage
    
    # Sizing
    suggested_size: float = 0.0
    max_size: float = 0.0  # Limited by liquidity on both sides
    
    # Liquidity available
    buy_liquidity: float = 0.0
    sell_liquidity: float = 0.0
    
    # Metadata
    detected_at: datetime = field(default_factory=datetime.utcnow)
    
    def __str__(self) -> str:
        return (
            f"CrossPlatformArb: Buy {self.token} on {self.buy_platform} @ ${self.buy_price:.3f}, "
            f"Sell on {self.sell_platform} @ ${self.sell_price:.3f} | "
            f"Net Edge: {self.edge_pct:.2%}"
        )


class MarketMatcher:
    """
    Matches similar markets between Polymarket and Kalshi.
    
    Uses text similarity, keyword matching, and sports-specific logic
    to find markets that represent the same underlying prediction.
    """
    
    # Keywords to normalize/remove for matching
    NOISE_WORDS = {
        "will", "the", "a", "an", "be", "to", "in", "on", "by", "at",
        "what", "who", "which", "when", "is", "are", "was", "were",
        "market", "prediction", "bet", "odds", "win", "winner"
    }
    
    # NFL team name mappings (full name -> unambiguous variants only — no 2-3 letter abbreviations
    # that substring-match common English words like "ne"/"no"/"ind"/"was"/"car"/"ten")
    NFL_TEAMS = {
        "arizona cardinals": ["cardinals", "arizona"],
        "atlanta falcons": ["falcons", "atlanta"],
        "baltimore ravens": ["ravens", "baltimore"],
        "buffalo bills": ["bills", "buffalo"],
        "carolina panthers": ["panthers", "carolina"],
        "chicago bears": ["bears", "chicago"],
        "cincinnati bengals": ["bengals", "cincinnati"],
        "cleveland browns": ["browns", "cleveland"],
        "dallas cowboys": ["cowboys", "dallas"],
        "denver broncos": ["broncos", "denver"],
        "detroit lions": ["lions", "detroit"],
        "green bay packers": ["packers", "green bay"],
        "houston texans": ["texans", "houston"],
        "indianapolis colts": ["colts", "indianapolis"],
        "jacksonville jaguars": ["jaguars", "jacksonville"],
        "kansas city chiefs": ["chiefs", "kansas city"],
        "las vegas raiders": ["raiders", "las vegas"],
        "los angeles chargers": ["chargers", "la chargers"],
        "los angeles rams": ["rams", "la rams"],
        "miami dolphins": ["dolphins", "miami"],
        "minnesota vikings": ["vikings", "minnesota"],
        "new england patriots": ["patriots", "new england"],
        "new orleans saints": ["saints", "new orleans"],
        "new york giants": ["giants", "ny giants"],
        "new york jets": ["jets", "ny jets"],
        "philadelphia eagles": ["eagles", "philadelphia"],
        "pittsburgh steelers": ["steelers", "pittsburgh"],
        "san francisco 49ers": ["49ers", "san francisco"],
        "seattle seahawks": ["seahawks", "seattle"],
        "tampa bay buccaneers": ["buccaneers", "tampa bay"],
        "tennessee titans": ["titans", "tennessee"],
        "washington commanders": ["commanders", "washington"],
    }
    
    # NBA teams
    NBA_TEAMS = {
        "boston celtics": ["celtics", "boston"],
        "brooklyn nets": ["nets", "brooklyn"],
        "new york knicks": ["knicks", "new york"],
        "philadelphia 76ers": ["76ers", "sixers", "philadelphia"],
        "toronto raptors": ["raptors", "toronto"],
        "chicago bulls": ["bulls", "chicago"],
        "cleveland cavaliers": ["cavaliers", "cavs", "cleveland"],
        "detroit pistons": ["pistons", "detroit"],
        "indiana pacers": ["pacers", "indiana"],
        "milwaukee bucks": ["bucks", "milwaukee"],
        "atlanta hawks": ["hawks", "atlanta"],
        "charlotte hornets": ["hornets", "charlotte"],
        "miami heat": ["heat", "miami"],
        "orlando magic": ["magic", "orlando"],
        "washington wizards": ["wizards", "washington"],
        "denver nuggets": ["nuggets", "denver"],
        "minnesota timberwolves": ["timberwolves", "wolves", "minnesota"],
        "oklahoma city thunder": ["thunder", "okc"],
        "portland trail blazers": ["blazers", "portland"],
        "utah jazz": ["jazz", "utah"],
        "golden state warriors": ["warriors", "golden state"],
        "los angeles clippers": ["clippers", "la clippers"],
        "los angeles lakers": ["lakers", "la lakers"],
        "phoenix suns": ["suns", "phoenix"],
        "sacramento kings": ["kings", "sacramento"],
        "dallas mavericks": ["mavericks", "mavs", "dallas"],
        "houston rockets": ["rockets", "houston"],
        "memphis grizzlies": ["grizzlies", "memphis"],
        "new orleans pelicans": ["pelicans", "new orleans"],
        "san antonio spurs": ["spurs", "san antonio"],
    }
    
    def __init__(
        self,
        min_similarity: float = 0.65,
        max_days_to_resolve: int = 3,
        min_hours_to_resolve: int = 4,
    ):
        self.min_similarity = min_similarity
        self.max_days_to_resolve = max_days_to_resolve
        self.min_hours_to_resolve = min_hours_to_resolve
        self._matched_pairs: dict[str, MarketPair] = {}
        
        # Build reverse lookup for team names
        self._team_lookup = {}
        for full_name, variants in {**self.NFL_TEAMS, **self.NBA_TEAMS}.items():
            self._team_lookup[full_name] = full_name
            for variant in variants:
                self._team_lookup[variant.lower()] = full_name
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        words = text.split()
        words = [w for w in words if w not in self.NOISE_WORDS]
        return ' '.join(words)
    
    def extract_teams(self, text: str) -> list[str]:
        """Extract team names from text using word-boundary matching."""
        text_lower = text.lower()
        found_teams = []

        # Check for team names (longest match first) using word boundaries
        for team_key in sorted(self._team_lookup.keys(), key=len, reverse=True):
            if re.search(r'\b' + re.escape(team_key) + r'\b', text_lower):
                canonical = self._team_lookup[team_key]
                if canonical not in found_teams:
                    found_teams.append(canonical)
                    text_lower = re.sub(r'\b' + re.escape(team_key) + r'\b', ' ', text_lower)

        return found_teams
    
    def extract_key_entities(self, text: str) -> set[str]:
        """Extract key entities (names, numbers, dates) from text."""
        entities = set()
        
        # Numbers and percentages
        entities.update(re.findall(r'\d+(?:\.\d+)?%?', text))
        
        # Capitalized words (likely names/entities)
        entities.update(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text))
        
        # Political terms
        political_terms = ["trump", "biden", "republican", "democrat", "gop", "dnc", "harris", "desantis", "election", "president"]
        for term in political_terms:
            if term in text.lower():
                entities.add(term)
        
        # Crypto terms
        crypto_terms = ["bitcoin", "btc", "ethereum", "eth", "crypto", "solana", "sol"]
        for term in crypto_terms:
            if term in text.lower():
                entities.add(term)
        
        return entities
    
    def extract_date(self, text: str) -> Optional[str]:
        """
        Extract date from text for event matching.
        
        Returns normalized date string like "2024-12-08" or None.
        """
        text_lower = text.lower()
        
        # Month names
        months = {
            'jan': '01', 'january': '01', 'feb': '02', 'february': '02',
            'mar': '03', 'march': '03', 'apr': '04', 'april': '04',
            'may': '05', 'jun': '06', 'june': '06', 'jul': '07', 'july': '07',
            'aug': '08', 'august': '08', 'sep': '09', 'september': '09',
            'oct': '10', 'october': '10', 'nov': '11', 'november': '11',
            'dec': '12', 'december': '12'
        }
        
        # Pattern: "Sep 8", "September 8", "Sep 8, 2024"
        for month_name, month_num in months.items():
            pattern = rf'{month_name}\.?\s+(\d{{1,2}})(?:,?\s+(\d{{4}}))?'
            match = re.search(pattern, text_lower)
            if match:
                day = match.group(1).zfill(2)
                year = match.group(2) or '2024'  # Default to current year
                return f"{year}-{month_num}-{day}"
        
        # Pattern: "12/8/24", "12-8-2024"
        match = re.search(r'(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})', text)
        if match:
            month = match.group(1).zfill(2)
            day = match.group(2).zfill(2)
            year = match.group(3)
            if len(year) == 2:
                year = '20' + year
            return f"{year}-{month}-{day}"
        
        return None
    
    def dates_match(self, date1: Optional[str], date2: Optional[str]) -> bool:
        """Check if two dates are the same or within 1 day."""
        if not date1 or not date2:
            return True  # If no dates, don't penalize
        return date1 == date2
    
    def is_sports_match(self, text1: str, text2: str) -> tuple[bool, float]:
        """
        Check if two texts refer to the same sports matchup.
        
        Returns:
            (is_match, confidence_score)
        """
        teams1 = self.extract_teams(text1)
        teams2 = self.extract_teams(text2)
        
        if len(teams1) >= 2 and len(teams2) >= 2:
            # Check if same two teams
            teams1_set = set(teams1[:2])
            teams2_set = set(teams2[:2])
            
            if teams1_set == teams2_set:
                # Also check dates match
                date1 = self.extract_date(text1)
                date2 = self.extract_date(text2)
                
                if self.dates_match(date1, date2):
                    return True, 0.95  # Very high confidence for exact team + date match
                else:
                    return False, 0.3  # Same teams but different dates - likely different games
            
            # Check if at least one team matches (and dates match)
            overlap = teams1_set & teams2_set
            if len(overlap) >= 1:
                date1 = self.extract_date(text1)
                date2 = self.extract_date(text2)
                if self.dates_match(date1, date2):
                    return True, 0.7 + (0.2 * len(overlap) / 2)
        
        return False, 0.0
    
    def is_same_person_event(self, text1: str, text2: str) -> tuple[bool, float]:
        """
        Check if two texts refer to the same person-related prediction.
        
        Examples:
        - "Will Trump win?" / "Trump wins 2024" -> True, 0.85
        - "Trump approval rating" / "Trump job approval" -> True, 0.8
        """
        # Extract key person names
        person_patterns = [
            r'\b(trump|biden|harris|desantis|obama|pence)\b',
            r'\b(musk|zuckerberg|bezos|gates)\b',
            r'\b(powell|yellen)\b',  # Fed chairs
        ]
        
        persons1 = set()
        persons2 = set()
        
        for pattern in person_patterns:
            persons1.update(re.findall(pattern, text1.lower()))
            persons2.update(re.findall(pattern, text2.lower()))
        
        if persons1 and persons2 and persons1 & persons2:
            # Same person mentioned - check context similarity
            # Extract action/event words
            action_words1 = set(re.findall(r'\b(win|lose|approve|poll|elect|resign|indicted?|convicted?)\w*\b', text1.lower()))
            action_words2 = set(re.findall(r'\b(win|lose|approve|poll|elect|resign|indicted?|convicted?)\w*\b', text2.lower()))
            
            if action_words1 & action_words2:
                return True, 0.85  # Same person + same type of prediction
            else:
                return True, 0.6  # Same person, different prediction type
        
        return False, 0.0
    
    def calculate_similarity(
        self,
        polymarket_question: str,
        kalshi_title: str,
    ) -> float:
        """
        Calculate similarity score between two market questions.
        
        Uses multiple matching strategies:
        1. Sports team + date matching
        2. Person/politician matching
        3. Fuzzy text similarity
        4. Entity overlap
        
        Returns:
            Float between 0 and 1
        """
        # First check for sports matchup (highest priority)
        is_sports, sports_score = self.is_sports_match(polymarket_question, kalshi_title)
        if is_sports and sports_score > 0.7:
            return sports_score
        
        # Check for same person/event predictions
        is_person, person_score = self.is_same_person_event(polymarket_question, kalshi_title)
        if is_person and person_score > 0.7:
            return person_score
        
        # Normalize texts
        norm_poly = self.normalize_text(polymarket_question)
        norm_kalshi = self.normalize_text(kalshi_title)
        
        # Base text similarity using SequenceMatcher (fuzzy matching)
        text_sim = SequenceMatcher(None, norm_poly, norm_kalshi).ratio()
        
        # Entity overlap bonus
        poly_entities = self.extract_key_entities(polymarket_question)
        kalshi_entities = self.extract_key_entities(kalshi_title)
        
        if poly_entities and kalshi_entities:
            entity_overlap = len(poly_entities & kalshi_entities) / max(len(poly_entities), len(kalshi_entities))
            # Weighted combination
            combined_sim = 0.5 * text_sim + 0.5 * entity_overlap
        else:
            combined_sim = text_sim
        
        # Boost if both mention same sport type
        sport_keywords = ["nfl", "nba", "mlb", "nhl", "football", "basketball", "baseball", "hockey"]
        poly_sports = [s for s in sport_keywords if s in polymarket_question.lower()]
        kalshi_sports = [s for s in sport_keywords if s in kalshi_title.lower()]
        
        if poly_sports and kalshi_sports and set(poly_sports) & set(kalshi_sports):
            combined_sim = min(1.0, combined_sim + 0.15)
        
        # Boost for crypto predictions mentioning same coin
        crypto_keywords = ["bitcoin", "btc", "ethereum", "eth", "solana", "sol"]
        poly_crypto = [c for c in crypto_keywords if c in polymarket_question.lower()]
        kalshi_crypto = [c for c in crypto_keywords if c in kalshi_title.lower()]
        
        if poly_crypto and kalshi_crypto and set(poly_crypto) & set(kalshi_crypto):
            combined_sim = min(1.0, combined_sim + 0.2)
        
        return combined_sim
    
    def _categorize_market(self, text: str) -> str:
        """Detect category from market text. Order matters - check politics before sports!"""
        text_lower = text.lower()
        
        # Politics FIRST (to avoid "win the election" matching sports)
        if any(x in text_lower for x in ['trump', 'biden', 'harris', 'president', 'election', 
            'democrat', 'republican', 'congress', 'senate', 'governor', 'mayor', 'vote', 
            'nominee', 'primary', 'presidential', 'prime minister', 'parliament']):
            return 'politics'
        
        # Crypto
        if any(x in text_lower for x in ['bitcoin', 'btc', 'ethereum', 'eth', 'crypto', 'token',
            'solana', 'sol', 'blockchain', 'defi', 'nft', 'fdv', 'market cap']):
            return 'crypto'
        
        # Finance/Economics  
        if any(x in text_lower for x in ['fed', 'interest rate', 'inflation', 'gdp', 'recession',
            'stock', 'nasdaq', 'dow', 's&p', 'treasury', 'tariff', 'federal reserve']):
            return 'finance'
        
        # Sports (check AFTER politics)
        sports_keywords = ['nfl', 'nba', 'mlb', 'nhl', 'premier league', 'champions league', 
            'super bowl', 'playoff', 'la liga', 'soccer', ' fc', 'basketball team', 
            'football team', 'hockey', 'world cup', 'stanley cup']
        if any(x in text_lower for x in sports_keywords):
            return 'sports'
        
        # Check for team names (word-boundary match to avoid substring collisions)
        if any(re.search(r'\b' + re.escape(k) + r'\b', text_lower) for k in self._team_lookup.keys()):
            return 'sports'
        
        # Entertainment
        if any(x in text_lower for x in ['oscar', 'grammy', 'emmy', 'movie', 'film', 'album',
            'artist', 'actor', 'actress', 'netflix', 'spotify', 'best picture']):
            return 'entertainment'
        
        # Tech
        if any(x in text_lower for x in ['ai ', 'openai', 'gpt', 'google', 'apple', 'microsoft',
            'tesla', 'spacex', 'nvidia']):
            return 'tech'
        
        return 'other'
    
    @staticmethod
    def _is_parlay_market(title: str) -> bool:
        """Kalshi combo/parlay markets list multiple outcomes separated by commas.
        They can't map to a single Polymarket binary — skip them."""
        t = title.strip().lower()
        # Format: "yes PlayerA,yes PlayerB,..." or "no TeamA wins,no TeamB wins,..."
        if re.match(r'^(yes|no)\s+\S', t) and t.count(',') >= 2:
            return True
        return False

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Extract meaningful tokens for inverted-index matching."""
        noise = {
            "will", "the", "a", "an", "be", "to", "in", "on", "by", "at",
            "what", "who", "which", "when", "is", "are", "was", "were",
            "market", "prediction", "bet", "odds", "win", "winner", "yes", "no",
            "for", "of", "and", "or", "not", "this", "that", "with", "has",
        }
        tokens = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        return {t for t in tokens if t not in noise}

    async def find_matches(
        self,
        polymarket_markets: list[Market],
        kalshi_markets: list,  # list[KalshiMarket]
        on_progress: callable = None,
    ) -> list[MarketPair]:
        """
        Find matching markets between platforms using inverted-index pre-filtering.

        Instead of O(N×M) brute-force, builds a token → kalshi_markets index so
        each Polymarket market only runs full similarity on the small set of Kalshi
        markets that share at least MIN_SHARED_TOKENS keywords. Typical speedup: 50–200×.
        """
        MIN_SHARED_TOKENS = 2   # candidates must share at least this many tokens
        matches = []

        now = datetime.now(timezone.utc)
        deadline = now + timedelta(days=self.max_days_to_resolve) if self.max_days_to_resolve > 0 else None
        floor = now + timedelta(hours=self.min_hours_to_resolve) if self.min_hours_to_resolve > 0 else None

        def _make_aware(dt):
            if dt is None:
                return None
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt

        def poly_within_window(m) -> bool:
            if not m.active:
                return False
            end = _make_aware(m.end_date)
            if end is None:
                return True
            if floor is not None and end < floor:
                return False
            if deadline is not None and end > deadline:
                return False
            return True

        def kalshi_within_window(m) -> bool:
            if not m.is_active:
                return False
            expiry = _make_aware(m.close_time or m.expiration_time)
            if expiry is None:
                return True
            if floor is not None and expiry < floor:
                return False
            if deadline is not None and expiry > deadline:
                return False
            return True

        active_poly = [m for m in polymarket_markets if poly_within_window(m)]

        # Filter out Kalshi parlay/combo markets — they list multiple outcomes and
        # can never map 1:1 to a single Polymarket binary question.
        active_kalshi_raw = [m for m in kalshi_markets if kalshi_within_window(m)]
        active_kalshi = [m for m in active_kalshi_raw if not self._is_parlay_market(m.title)]

        logger.info(
            f"Resolution window: {self.min_hours_to_resolve}h–{self.max_days_to_resolve}d | "
            f"Polymarket: {len(active_poly)}, Kalshi: {len(active_kalshi)} "
            f"(filtered {len(active_kalshi_raw) - len(active_kalshi)} parlay markets)"
        )

        # Categorize
        logger.info("Categorizing and building inverted index...")

        from collections import defaultdict

        poly_by_cat: dict[str, list] = defaultdict(list)
        for m in active_poly:
            poly_by_cat[self._categorize_market(m.question)].append(m)

        kalshi_by_cat: dict[str, list] = defaultdict(list)
        for m in active_kalshi:
            kalshi_by_cat[self._categorize_market(m.title)].append(m)

        logger.info("=== CATEGORY BREAKDOWN ===")
        all_cats = set(list(poly_by_cat.keys()) + list(kalshi_by_cat.keys()))
        for cat in sorted(all_cats):
            logger.info(f"  {cat}: Polymarket={len(poly_by_cat.get(cat, []))}, Kalshi={len(kalshi_by_cat.get(cat, []))}")

        priority_categories = ['sports', 'politics', 'crypto', 'finance', 'entertainment', 'tech']
        checked = 0
        total_candidates = 0

        for category in priority_categories:
            poly_markets_cat = poly_by_cat.get(category, [])
            kalshi_markets_cat = kalshi_by_cat.get(category, [])

            if not poly_markets_cat or not kalshi_markets_cat:
                continue

            # Build inverted index: token → list of Kalshi markets
            kalshi_index: dict[str, list] = defaultdict(list)
            for km in kalshi_markets_cat:
                for token in self._tokenize(km.title):
                    kalshi_index[token].append(km)

            logger.info(
                f"Matching {category}: {len(poly_markets_cat)} Poly × {len(kalshi_markets_cat)} Kalshi "
                f"({len(kalshi_index)} index tokens)"
            )

            # Build ticker → market lookup for this category
            kalshi_by_ticker = {km.ticker: km for km in kalshi_markets_cat}

            for poly_market in poly_markets_cat:
                poly_tokens = self._tokenize(poly_market.question)

                # Count shared tokens per Kalshi market (key by ticker — hashable)
                candidate_scores: dict[str, int] = defaultdict(int)
                for token in poly_tokens:
                    for km in kalshi_index.get(token, []):
                        candidate_scores[km.ticker] += 1

                # Only run full similarity on candidates sharing enough tokens
                candidates = [
                    kalshi_by_ticker[ticker]
                    for ticker, cnt in candidate_scores.items()
                    if cnt >= MIN_SHARED_TOKENS
                ]
                total_candidates += len(candidates)

                best_match = None
                best_score = 0.0

                for km in candidates:
                    score = self.calculate_similarity(poly_market.question, km.title)
                    if score > best_score:
                        best_score = score
                        best_match = km
                    checked += 1

                if best_match and best_score >= self.min_similarity:
                    pair = MarketPair(
                        polymarket_id=poly_market.market_id,
                        kalshi_ticker=best_match.ticker,
                        polymarket_question=poly_market.question,
                        kalshi_title=best_match.title,
                        similarity_score=best_score,
                        category=category,
                    )
                    matches.append(pair)
                    self._matched_pairs[pair.pair_id] = pair
                    logger.info(
                        f"MATCHED [{category}]: '{poly_market.question[:40]}' <-> '{best_match.title[:40]}' "
                        f"(score: {best_score:.2f})"
                    )

                if on_progress:
                    try:
                        on_progress(checked, max(total_candidates, 1), len(matches))
                    except Exception:
                        pass

            await asyncio.sleep(0)  # yield to event loop between categories

        logger.info(
            f"=== MATCHING COMPLETE: {len(matches)} pairs | "
            f"{checked:,} similarity checks (vs {len(active_poly) * len(active_kalshi):,} brute-force) ==="
        )
        return matches
    
    def get_cached_pairs(self) -> list[MarketPair]:
        """Get all cached market pairs."""
        return list(self._matched_pairs.values())


class CrossPlatformArbEngine:
    """
    Detects arbitrage opportunities between Polymarket and Kalshi.
    
    Monitors matched market pairs and alerts when prices diverge enough
    to create profitable cross-platform arbitrage.
    """
    
    def __init__(
        self,
        min_edge: float = 0.02,  # 2% minimum edge
        polymarket_taker_fee: float = 0.015,  # 1.5%
        kalshi_taker_fee: float = 0.01,  # ~1% estimate
        gas_cost: float = 0.02,  # Gas cost per order
        max_days_to_resolve: int = 3,  # Skip markets resolving beyond this (0 = no filter)
        min_hours_to_resolve: int = 4,  # Skip markets resolving sooner than this (stale book risk)
    ):
        """
        Initialize cross-platform arb engine.

        Args:
            min_edge: Minimum edge required (after fees) to signal
            polymarket_taker_fee: Polymarket taker fee rate
            kalshi_taker_fee: Kalshi taker fee rate
            gas_cost: Estimated gas cost per order
            max_days_to_resolve: Only consider markets resolving within this many days
            min_hours_to_resolve: Skip markets expiring sooner than this many hours
        """
        self.min_edge = min_edge
        self.polymarket_taker_fee = polymarket_taker_fee
        self.kalshi_taker_fee = kalshi_taker_fee
        self.gas_cost = gas_cost
        self.max_days_to_resolve = max_days_to_resolve
        self.min_hours_to_resolve = min_hours_to_resolve

        self.matcher = MarketMatcher(
            max_days_to_resolve=max_days_to_resolve,
            min_hours_to_resolve=min_hours_to_resolve,
        )
        self._opportunities: list[CrossPlatformOpportunity] = []
        self._opportunity_count = 0
    
    def check_arbitrage(
        self,
        market_pair: MarketPair,
        polymarket_ob: OrderBook,
        kalshi_ob: OrderBook,
    ) -> Optional[CrossPlatformOpportunity]:
        """
        Check for arbitrage opportunity between a matched market pair.
        
        Args:
            market_pair: The matched market pair
            polymarket_ob: Polymarket order book
            kalshi_ob: Kalshi order book (in unified format)
            
        Returns:
            CrossPlatformOpportunity if found, None otherwise
        """
        # Get best prices from both platforms
        poly_yes_ask = polymarket_ob.best_ask_yes
        poly_yes_bid = polymarket_ob.best_bid_yes
        poly_no_ask = polymarket_ob.best_ask_no
        poly_no_bid = polymarket_ob.best_bid_no
        
        kalshi_yes_ask = kalshi_ob.best_ask_yes
        kalshi_yes_bid = kalshi_ob.best_bid_yes
        kalshi_no_ask = kalshi_ob.best_ask_no
        kalshi_no_bid = kalshi_ob.best_bid_no
        
        # Check for valid prices
        if not all([poly_yes_ask, poly_yes_bid, kalshi_yes_ask, kalshi_yes_bid]):
            return None
        
        best_opp = None
        best_net_edge = 0.0
        
        # Check all possible arbitrage directions:
        
        # 1. Buy YES on Polymarket, sell YES on Kalshi
        if poly_yes_ask and kalshi_yes_bid:
            gross = kalshi_yes_bid - poly_yes_ask
            fees = (poly_yes_ask * self.polymarket_taker_fee + 
                    kalshi_yes_bid * self.kalshi_taker_fee + 
                    self.gas_cost * 2)
            net = gross - fees
            if net > best_net_edge and net >= self.min_edge:
                best_net_edge = net
                best_opp = self._create_opportunity(
                    market_pair=market_pair,
                    buy_platform="polymarket",
                    sell_platform="kalshi",
                    token="YES",
                    buy_price=poly_yes_ask,
                    sell_price=kalshi_yes_bid,
                    gross_edge=gross,
                    net_edge=net,
                    buy_liquidity=polymarket_ob.yes.asks.best_size or 0,
                    sell_liquidity=kalshi_ob.yes.bids.best_size or 0,
                )
        
        # 2. Buy YES on Kalshi, sell YES on Polymarket
        if kalshi_yes_ask and poly_yes_bid:
            gross = poly_yes_bid - kalshi_yes_ask
            fees = (kalshi_yes_ask * self.kalshi_taker_fee + 
                    poly_yes_bid * self.polymarket_taker_fee + 
                    self.gas_cost * 2)
            net = gross - fees
            if net > best_net_edge and net >= self.min_edge:
                best_net_edge = net
                best_opp = self._create_opportunity(
                    market_pair=market_pair,
                    buy_platform="kalshi",
                    sell_platform="polymarket",
                    token="YES",
                    buy_price=kalshi_yes_ask,
                    sell_price=poly_yes_bid,
                    gross_edge=gross,
                    net_edge=net,
                    buy_liquidity=kalshi_ob.yes.asks.best_size or 0,
                    sell_liquidity=polymarket_ob.yes.bids.best_size or 0,
                )
        
        # 3. Buy NO on Polymarket, sell NO on Kalshi
        if poly_no_ask and kalshi_no_bid:
            gross = kalshi_no_bid - poly_no_ask
            fees = (poly_no_ask * self.polymarket_taker_fee + 
                    kalshi_no_bid * self.kalshi_taker_fee + 
                    self.gas_cost * 2)
            net = gross - fees
            if net > best_net_edge and net >= self.min_edge:
                best_net_edge = net
                best_opp = self._create_opportunity(
                    market_pair=market_pair,
                    buy_platform="polymarket",
                    sell_platform="kalshi",
                    token="NO",
                    buy_price=poly_no_ask,
                    sell_price=kalshi_no_bid,
                    gross_edge=gross,
                    net_edge=net,
                    buy_liquidity=polymarket_ob.no.asks.best_size or 0,
                    sell_liquidity=kalshi_ob.no.bids.best_size or 0,
                )
        
        # 4. Buy NO on Kalshi, sell NO on Polymarket
        if kalshi_no_ask and poly_no_bid:
            gross = poly_no_bid - kalshi_no_ask
            fees = (kalshi_no_ask * self.kalshi_taker_fee + 
                    poly_no_bid * self.polymarket_taker_fee + 
                    self.gas_cost * 2)
            net = gross - fees
            if net > best_net_edge and net >= self.min_edge:
                best_net_edge = net
                best_opp = self._create_opportunity(
                    market_pair=market_pair,
                    buy_platform="kalshi",
                    sell_platform="polymarket",
                    token="NO",
                    buy_price=kalshi_no_ask,
                    sell_price=poly_no_bid,
                    gross_edge=gross,
                    net_edge=net,
                    buy_liquidity=kalshi_ob.no.asks.best_size or 0,
                    sell_liquidity=polymarket_ob.no.bids.best_size or 0,
                )
        
        if best_opp:
            self._opportunities.append(best_opp)
            logger.info(f"🎯 CROSS-PLATFORM ARB: {best_opp}")
        
        return best_opp
    
    def _create_opportunity(
        self,
        market_pair: MarketPair,
        buy_platform: str,
        sell_platform: str,
        token: str,
        buy_price: float,
        sell_price: float,
        gross_edge: float,
        net_edge: float,
        buy_liquidity: float,
        sell_liquidity: float,
    ) -> CrossPlatformOpportunity:
        """Create a cross-platform opportunity object."""
        self._opportunity_count += 1
        
        # Calculate max size based on available liquidity
        max_size = min(buy_liquidity, sell_liquidity)
        
        # Suggested size: smaller of max_size or $100 for safety
        suggested_size = min(max_size, 100.0)
        
        return CrossPlatformOpportunity(
            opportunity_id=f"xplat_{self._opportunity_count}",
            market_pair=market_pair,
            buy_platform=buy_platform,
            sell_platform=sell_platform,
            token=token,
            buy_price=buy_price,
            sell_price=sell_price,
            gross_edge=gross_edge,
            net_edge=net_edge,
            edge_pct=net_edge / buy_price if buy_price > 0 else 0,
            suggested_size=suggested_size,
            max_size=max_size,
            buy_liquidity=buy_liquidity,
            sell_liquidity=sell_liquidity,
        )
    
    def get_recent_opportunities(self, limit: int = 50) -> list[CrossPlatformOpportunity]:
        """Get most recent cross-platform opportunities."""
        return self._opportunities[-limit:]
    
    def get_stats(self) -> dict:
        """Get cross-platform arbitrage statistics."""
        return {
            "total_opportunities": len(self._opportunities),
            "matched_pairs": len(self.matcher.get_cached_pairs()),
            "avg_edge": (
                sum(o.net_edge for o in self._opportunities) / len(self._opportunities)
                if self._opportunities else 0
            ),
        }

