# ---------------------------------------------------------------------------
# Patched LangGraph test harness (regenerated on 2026-01-24)
#
# Quick start:
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip install -U pip
#   pip install langgraph langchain-openai langchain-core langchain-community     #               pydantic python-dotenv httpx feedparser yfinance
#
# Environment:
#   export OPENAI_API_KEY="YOUR_KEY"
#   # optional:
#   export OPENAI_MODEL_NAME="gpt-4o-mini"
#   export OPENAI_TIMEOUT_S=120
#
# Run:
#   python3 langgraph_test_patched.py
# ---------------------------------------------------------------------------

from __future__ import annotations

import os
import json
import random
import time
import difflib
import urllib.parse
import re
from pathlib import Path
from typing import Union, Iterable, List, Optional, Dict, Tuple
from collections import Counter

import httpx
import feedparser
import yfinance as yf
from dotenv import load_dotenv

from typing_extensions import TypedDict, Annotated, Literal, get_args

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver


# -----------------------------
# Env
# -----------------------------
load_dotenv()

OPENAI_TIMEOUT_S = int(os.getenv("OPENAI_TIMEOUT_S", "120"))
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")


# -----------------------------
# Global constraints
# -----------------------------
STOCK_COUNT = 12  # <- canonical portfolio size


# -----------------------------
# Debug / observability
# -----------------------------
PRINT_MAX_CHARS = 900
DUMP_TOOL_OUTPUTS = True
TOOL_DUMP_DIR = Path("tool_dumps")

MIN_REASON_CHARS = 60
MAX_ITERATIONS = 5  # risk/compose failure cycles before we stop

MAX_SELECT_ATTEMPTS = 8          # how many times we'll re-run the select node at graph level
SELECT_INTERNAL_RETRIES = 3      # how many retries inside a single select_node call
MAX_COMPOSE_RETRIES = 4
MAX_RISK_RETRIES = 3
MAX_REVISE_RETRIES = 3

# stop if we can't compose a valid proposal after repeated cycles
MAX_COMPOSE_FAILURE_CYCLES = 3

# Ticker validation regex
TICKER_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$")

# Sector balance preferences
MAX_TECH_PICKS = 6
REQUIRE_AT_LEAST_ONE_PER_SECTOR = True

# Evidence heuristic tuning
TOKEN_MIN_LEN = 4
EVIDENCE_MIN_OVERLAP = 1
STOPWORDS = {
    "stock", "stocks", "shares", "price", "today", "tomorrow", "yesterday", "trading",
    "trades", "trade", "rises", "falls", "drops", "gains", "jump", "jumps", "surge", "surges",
    "buy", "sell", "pick", "good", "best", "top", "why", "what", "here", "will", "this",
    "think", "named", "core", "winner",
    "after", "before", "amid", "makes", "making", "moves", "premarket", "market",
    "prediction", "forecast", "outlook", "end", "year", "years",
}


# -----------------------------
# Retriable errors
# -----------------------------
try:
    from openai import APITimeoutError, APIConnectionError, RateLimitError
    RETRIABLE_OPENAI_ERRORS = (APITimeoutError, APIConnectionError, RateLimitError)
except Exception:
    RETRIABLE_OPENAI_ERRORS = tuple()

RETRIABLE_ERRORS = RETRIABLE_OPENAI_ERRORS + (httpx.TimeoutException,)


# -----------------------------
# Helpers
# -----------------------------
def _normalize_ticker(v: str) -> str:
    v = (v or "").strip().upper()
    v = v.replace(".", "-")  # ex.) BRK.B -> BRK-B for yfinance compatibility
    if " " in v:
        raise ValueError("ticker must not contain spaces.")
    if not TICKER_RE.fullmatch(v):
        raise ValueError("ticker must match pattern like AAPL or BRK-B (letters/numbers and dashes only).")
    return v


def _safe_slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", (s or "").strip())
    return s[:80] if s else "unknown"


def _print_with_truncation(text: str, max_chars: int = PRINT_MAX_CHARS) -> None:
    text = text or ""
    if len(text) <= max_chars:
        print(text)
        return
    print(text[:max_chars])
    print(f"... [truncated for display] (len={len(text)})")


def _dump(name: str, content: str, suffix: str = ".txt") -> None:
    if not DUMP_TOOL_OUTPUTS:
        return
    TOOL_DUMP_DIR.mkdir(parents=True, exist_ok=True)
    (TOOL_DUMP_DIR / f"{_safe_slug(name)}{suffix}").write_text(content or "", encoding="utf-8")


def _parse_last_close(stock_price_tool_output: str) -> Optional[float]:
    # e.g. "AAPL last close: 259.37"
    m = re.search(r"last close:\s*([0-9]+(?:\.[0-9]+)?)", stock_price_tool_output or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _parse_news_items(news_json: str) -> list[dict]:
    try:
        data = json.loads(news_json or "[]")
        if isinstance(data, list):
            out = []
            for x in data:
                if not isinstance(x, dict):
                    continue
                url = x.get("url") or x.get("link")
                title = x.get("title") or ""
                published = x.get("published") or x.get("published_utc") or ""
                source = x.get("source") or x.get("publisher") or ""
                out.append({"title": title, "url": url, "published": published, "source": source})
            return out
    except Exception:
        pass
    return []


def _tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s-]+", " ", text)
    words = [w.strip("-") for w in text.split()]
    out = []
    for w in words:
        if len(w) < TOKEN_MIN_LEN:
            continue
        if w in STOPWORDS:
            continue
        out.append(w)
    return out


def _reason_supported_by_titles(reason: str, titles: list[str], min_overlap: int = EVIDENCE_MIN_OVERLAP) -> bool:
    """
    Supported if either:
      - reason contains a quoted snippet that appears in at least one title (case-insensitive), OR
      - token overlap >= min_overlap (fallback).

    This makes the validator much less brittle when headlines are short or generic.
    """
    reason = reason or ""
    titles = titles or []

    # Prefer an explicit quoted snippet match (prompt asks for this)
    quoted = re.findall(r'"([^"]+)"', reason)
    if quoted:
        lt = [(t or "").lower() for t in titles]
        for q in quoted:
            qn = (q or "").strip().lower()
            if len(qn) >= 8 and any(qn in t for t in lt):
                return True

    r_tokens = set(_tokenize(reason))
    if not r_tokens:
        return False

    for t in titles:
        t_tokens = set(_tokenize(t))
        if len(r_tokens.intersection(t_tokens)) >= min_overlap:
            return True

    return False


def _validate_compose_evidence(
    proposal: "PortfolioProposal",
    allowed_urls: dict[str, set[str]],
    titles_by_ticker: dict[str, list[str]],
) -> Tuple[bool, str]:
    """
    Enforce evidence grounding for compose output.

    Notes:
      - URL validation is handled separately (after URL repair) in compose_node.
      - Evidence: each reason must either (a) include a quoted snippet copied from a headline title, or
        (b) pass the token-overlap heuristic as a fallback.
      - If a ticker has no titles in the payload, we skip evidence checks for that ticker.
    """
    errors: list[str] = []

    for p in proposal.picks:
        tkr = p.ticker
        titles = titles_by_ticker.get(tkr, [])
        if not titles:
            continue

        for idx, r in enumerate(p.reasons, start=1):
            r_up = (r or "").upper()
            if tkr not in r_up:
                errors.append(f"{tkr}: reason #{idx} must include the ticker symbol '{tkr}'.")
                continue

            if not _reason_supported_by_titles(r, titles, min_overlap=EVIDENCE_MIN_OVERLAP):
                errors.append(
                    f"{tkr}: reason #{idx} not supported by provided headline titles (no quote or insufficient keyword overlap)."
                )

    if errors:
        return False, "\n".join(errors)
    return True, ""


def _norm_url(u: str) -> str:
    return (u or "").strip()


def _repair_urls(urls: list[str], allowed: set[str]) -> list[str]:
    fixed = []
    allowed_list = list(allowed)
    for u in urls:
        u0 = _norm_url(u)
        if u0 in allowed:
            fixed.append(u0)
            continue
        m = difflib.get_close_matches(u0, allowed_list, n=1, cutoff=0.92)
        fixed.append(m[0] if m else u0)
    return fixed


def _build_compose_payload(
    enriched: Union[dict, list[dict]],
    max_news: int,
    max_urls: int,
) -> tuple[list[dict], dict[str, set[str]], dict[str, list[str]]]:
    """
    Returns:
      - payload: list[dict]
      - allowed_urls_map[ticker] = set(urls)
      - titles_by_ticker[ticker] = list(headline titles)  (for evidence validation)
    """
    if isinstance(enriched, dict):
        rows: Iterable[dict] = enriched.values()
    else:
        rows = enriched

    payload: list[dict] = []
    allowed_urls_map: dict[str, set[str]] = {}
    titles_by_ticker: dict[str, list[str]] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue

        ticker = (row.get("ticker") or "").strip().upper()
        if not ticker:
            continue

        last_close = row.get("last_close")
        news_items = row.get("news_items") or []

        compact_news: list[dict] = []
        urls: list[str] = []
        titles: list[str] = []

        for it in news_items[:max_news]:
            title = (it.get("title") or "").strip()
            url = _norm_url(it.get("url") or "")
            if title and url:
                compact_news.append({"title": title, "url": url})
                urls.append(url)
                titles.append(title)

        urls = urls[:max_urls]
        allowed_urls_map[ticker] = set(urls)
        titles_by_ticker[ticker] = titles

        payload.append(
            {
                "ticker": ticker,
                "sector": row.get("sector"),
                "last_close": last_close,
                "headlines": compact_news,
                "allowed_urls": urls,
            }
        )

    return payload, allowed_urls_map, titles_by_ticker


def _invoke_with_backoff(runnable, messages, attempts: int = 3) -> object:
    last_err = None
    for i in range(1, attempts + 1):
        try:
            return runnable.invoke(messages)
        except RETRIABLE_ERRORS as e:
            last_err = e
            if i == attempts:
                raise
            sleep_s = (2 ** (i - 1)) + random.random() * 0.25
            time.sleep(sleep_s)
    raise last_err


# -----------------------------
# Tools
# -----------------------------
@tool("news_search_tool")
def news_search_tool(query: str) -> str:
    """
    Search recent news via Google News RSS.
    Returns JSON string: [{title, url, source, published}, ...]
    """
    q = f"{query} when:60d"
    rss_url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(q)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    feed = feedparser.parse(rss_url)
    items = []
    for entry in feed.entries[:10]:
        published = entry.get("published", "")
        source = entry.get("source", {}).get("title", "") if isinstance(entry.get("source", {}), dict) else ""
        link = entry.get("link", "")
        title = entry.get("title", "")
        items.append({"title": title, "url": link, "source": source, "published": published})
    return json.dumps(items, ensure_ascii=False)


@tool("ticker_news_tool")
def ticker_news_tool(ticker: str) -> str:
    """
    Return recent news from yfinance for a ticker.
    JSON string: [{title, url, publisher, published_utc}, ...]
    """
    t = yf.Ticker(ticker)
    news = getattr(t, "news", None) or []
    items = []
    for n in news[:10]:
        items.append(
            {
                "title": n.get("title"),
                "url": n.get("link"),
                "publisher": n.get("publisher"),
                "published_utc": n.get("providerPublishTime"),
            }
        )
    if not items or all((x.get("title") is None and x.get("url") is None) for x in items):
        return news_search_tool.run(f"{ticker} stock news")
    return json.dumps(items, ensure_ascii=False)


@tool("stock_price_tool")
def stock_price_tool(ticker: str) -> str:
    """Get recent close price for a ticker using yfinance."""
    t = yf.Ticker(ticker)
    hist = t.history(period="5d")
    if hist.empty:
        return f"No data found for {ticker}"
    last_close = float(hist["Close"].iloc[-1])
    return f"{ticker} last close: {last_close:.2f}"


@tool("ticker_profile_tool")
def ticker_profile_tool(ticker: str) -> str:
    """
    Minimal company profile from yfinance .info (best-effort).
    Returns JSON string: {ticker, longName, sector, industry, marketCap}
    """
    try:
        t = yf.Ticker(ticker)
        info = getattr(t, "info", {}) or {}
        out = {
            "ticker": ticker,
            "longName": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "marketCap": info.get("marketCap"),
        }
        return json.dumps(out, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ticker": ticker, "error": str(e)}, ensure_ascii=False)


TOOLS = [news_search_tool, ticker_news_tool, stock_price_tool, ticker_profile_tool]


# -----------------------------
# Model
# -----------------------------
_http_client = httpx.Client(
    timeout=httpx.Timeout(OPENAI_TIMEOUT_S, connect=20.0, read=OPENAI_TIMEOUT_S, write=60.0, pool=20.0)
)

model = ChatOpenAI(
    model=OPENAI_MODEL_NAME,
    temperature=0.2,
    max_retries=2,
    request_timeout=OPENAI_TIMEOUT_S,
    http_client=_http_client,
)


# -----------------------------
# Schemas
# -----------------------------
# Sector = Literal["Tech", "AI", "Nuclear", "Space", "Health", "Finance"]
Sector = Literal["Tech", "AI", "Energy", "Consumer", "Health", "Finance"]
Sector_list = list(get_args(Sector))


class SelectionPick(BaseModel):
    ticker: str
    sector: Sector

    @field_validator("ticker")
    @classmethod
    def ticker_upper(cls, v: str) -> str:
        return _normalize_ticker(v)


class PortfolioSelection(BaseModel):
    picks: List[SelectionPick]

    @model_validator(mode="after")
    def validate_selection(self) -> "PortfolioSelection":
        if len(self.picks) != STOCK_COUNT:
            raise ValueError(f"Selection must contain EXACTLY {STOCK_COUNT} picks.")
        tickers = [p.ticker for p in self.picks]
        if len(set(tickers)) != STOCK_COUNT:
            raise ValueError("Selection tickers must be unique.")

        counts: Dict[str, int] = {}
        for p in self.picks:
            counts[p.sector] = counts.get(p.sector, 0) + 1

        if REQUIRE_AT_LEAST_ONE_PER_SECTOR:
            missing = [s for s in Sector_list if counts.get(s, 0) < 1]
            if missing:
                raise ValueError(f"Must include at least 1 pick in each sector. Missing: {missing}")

        if counts.get("Tech", 0) > MAX_TECH_PICKS:
            raise ValueError(f"Too many Tech picks ({counts.get('Tech',0)}). Max allowed: {MAX_TECH_PICKS}.")

        return self


class StockPick(BaseModel):
    ticker: str
    sector: Sector
    last_close: float
    reasons: List[str]
    source_urls: List[str]

    @field_validator("ticker")
    @classmethod
    def ticker_upper(cls, v: str) -> str:
        return _normalize_ticker(v)

    @field_validator("last_close")
    @classmethod
    def last_close_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("last_close must be > 0.")
        return v

    @field_validator("reasons")
    @classmethod
    def reasons_len_and_verbose(cls, v: List[str]) -> List[str]:
        cleaned = [s.strip() for s in (v or []) if s and s.strip()]
        if not (2 <= len(cleaned) <= 4):
            raise ValueError("reasons must contain 2 to 4 bullet items.")
        too_short = [s for s in cleaned if len(s) < MIN_REASON_CHARS]
        if too_short:
            raise ValueError(f"Each reason must be >= {MIN_REASON_CHARS} chars. Too short: {too_short}")
        return cleaned

    @field_validator("source_urls")
    @classmethod
    def urls_len_and_format(cls, v: List[str]) -> List[str]:
        cleaned = []
        for u in (v or []):
            u = (u or "").strip()
            if not u:
                continue
            if not (u.startswith("http://") or u.startswith("https://")):
                raise ValueError(f"Invalid URL: {u}")
            cleaned.append(u)

        # de-dupe keep order
        seen = set()
        deduped = []
        for u in cleaned:
            if u not in seen:
                deduped.append(u)
                seen.add(u)

        if not (1 <= len(deduped) <= 3):
            raise ValueError("source_urls must contain 1 to 3 URLs.")
        return deduped


class PortfolioProposal(BaseModel):
    picks: List[StockPick]

    @model_validator(mode="after")
    def validate_portfolio(self) -> "PortfolioProposal":
        if len(self.picks) != STOCK_COUNT:
            raise ValueError(f"Portfolio must contain EXACTLY {STOCK_COUNT} picks.")
        tickers = [p.ticker for p in self.picks]
        if len(set(tickers)) != STOCK_COUNT:
            raise ValueError("Tickers must be unique.")
        return self


class RiskPick(BaseModel):
    ticker: str
    risk_level: Literal["Low", "Moderate", "High", "Very High"]
    stop_loss_pct: int
    notes: str


class RiskReport(BaseModel):
    approved: bool
    overall_summary: str
    per_ticker: List[RiskPick]
    required_remove: List[str]
    suggested_add: List[SelectionPick]

    @model_validator(mode="after")
    def validate_risk_report(self) -> "RiskReport":
        if self.required_remove and self.approved:
            raise ValueError("approved must be false when required_remove is non-empty.")

        bands = {
            "Low": (8, 12),
            "Moderate": (12, 18),
            "High": (18, 22),
            "Very High": (22, 25),
        }
        for rp in self.per_ticker:
            lo, hi = bands[rp.risk_level]
            if not (lo <= rp.stop_loss_pct <= hi):
                raise ValueError(
                    f"{rp.ticker}: stop_loss_pct {rp.stop_loss_pct} out of range for {rp.risk_level} ({lo}-{hi})."
                )
        return self


# -----------------------------
# State
# -----------------------------
class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: int
    iteration: int
    selection: Optional[PortfolioSelection]
    enriched: Optional[dict]  # ticker -> {sector, last_close, news_items, profile}
    proposal: Optional[PortfolioProposal]
    risk_report: Optional[RiskReport]
    select_attempts: int
    select_error: Optional[str]
    enrich_missing_prices: Optional[List[str]]

    compose_error: Optional[str]
    compose_failures: int


# -----------------------------
# Prompts
# -----------------------------
SELECT_SYSTEM = (
    "You are a Portfolio Selector.\n"
    f"Task: Pick EXACTLY {STOCK_COUNT} unique US stock tickers across these sectors:\n"
    f"{Sector_list} \n"
    "\n"
    "Hard constraints:\n"
    f"- EXACTLY {STOCK_COUNT} unique tickers.\n"
    "- Must include at least 1 pick in EACH of the 6 sectors.\n"
    "- At least ONE pick MUST be labeled sector='AI'.\n"
    "- Max Tech picks: 6.\n"
    "\n"
    "Sector integrity rules (critical):\n"
    "- Only assign a sector if the company's PRIMARY business clearly fits that sector.\n"
    # "- Do NOT label a general utility, conglomerate, or broad ETF as 'Nuclear' unless nuclear is core.\n"
    # "- Do NOT label a general defense contractor as 'Space' unless aerospace/space exposure is material.\n"
    "- If a ticker does not clearly fit one of the sectors, choose a different ticker.\n"
    "\n"
    "Quality constraints:\n"
    "- Avoid highly speculative, meme-like, micro-cap, or pre-revenue companies.\n"
    "- Prefer established, liquid large-cap or mid-cap companies.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for PortfolioSelection (no markdown, no commentary).\n"
)

COMPOSE_SYSTEM = (
    "You are a Financial Researcher + Formatter.\n"
    f"You will be given tool-backed data (news headlines + URLs + last close) for {STOCK_COUNT} tickers.\n"
    "\n"
    "Task:\n"
    "- Output PortfolioProposal JSON that matches the schema exactly.\n"
    "\n"
    "Hard rules:\n"
    f"- EXACTLY {STOCK_COUNT} picks.\n"
    "- last_close MUST equal the provided last_close for that ticker.\n"
    "- source_urls MUST be chosen only from the provided allowed_urls for that ticker.\n"
    "- reasons: 2-4 items, each >= 60 characters.\n"
    "\n"
    "Evidence rules (critical):\n"
    "- Each reason MUST include the ticker symbol.\n"
    "- Each reason MUST include a short quoted snippet copied verbatim from one provided headline title,\n"
    "  e.g. include \"<2-6 word phrase>\" that appears in a headline title for that ticker.\n"
    "- Do NOT introduce facts that are not supported by the provided headlines.\n"
    "- If headlines are vague, write conservative reasons that mirror the headline wording.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for PortfolioProposal (no markdown, no commentary).\n"
)

RISK_SYSTEM = (
    "You are a Risk Manager.\n"
    "Given a PortfolioProposal JSON plus tool-backed company profiles, output a RiskReport JSON.\n"
    "\n"
    "Checks you MUST perform:\n"
    "1) Sector integrity (use the provided company profile sector/industry):\n"
    "   - If the assigned sector label appears inconsistent with primary business, add ticker to required_remove.\n"
    "   - Suggest a replacement ticker in the correct sector.\n"
    "2) Speculation filter: remove highly speculative, pre-revenue, meme-like, or extremely volatile tickers.\n"
    "3) Concentration: if a theme is overly concentrated (e.g., too many semis), raise risk.\n"
    "\n"
    "stop_loss_pct rules:\n"
    "- Must vary by risk_level.\n"
    "- Low: 8-12, Moderate: 12-18, High: 18-22, Very High: 22-25.\n"
    "\n"
    "Output rules:\n"
    "- approved=false if required_remove is non-empty.\n"
    f"- suggested_add must be within: {Sector_list}.\n"
    "- Output ONLY valid JSON for RiskReport.\n"
)

REVISE_SYSTEM = (
    "You are a Portfolio Rebalancer.\n"
    "Given the current PortfolioSelection and a RiskReport, output a NEW PortfolioSelection.\n"
    "\n"
    "Rules:\n"
    "- Must remove ALL tickers listed in required_remove.\n"
    "- Must fix any sector-integrity issues by choosing replacements that clearly fit the needed sector.\n"
    "- Use suggested_add when possible; otherwise choose new tickers.\n"
    f"- Must still satisfy: {STOCK_COUNT} unique picks, at least 1 per sector, max Tech=6.\n"
    "- Avoid speculative, illiquid, meme-like, or pre-revenue names.\n"
    "\n"
    "Output ONLY valid JSON for PortfolioSelection.\n"
)

REPAIR_SYSTEM = (
    "You are a Portfolio Repairer.\n"
    "Your job is to replace ONLY the tickers listed as 'broken' (e.g., missing price data).\n"
    "Keep all other tickers unchanged.\n"
    "\n"
    "Rules:\n"
    "- Replace only the broken tickers with new valid US stock tickers.\n"
    f"- Maintain: {STOCK_COUNT} unique picks total.\n"
    "- Must include at least 1 pick per sector and at least 1 AI.\n"
    "- Max Tech picks: 6.\n"
    "- Avoid speculative, illiquid, meme-like, or pre-revenue names.\n"
    "- Ensure replacements clearly match their labeled sector.\n"
    "\n"
    "Output ONLY valid JSON for PortfolioSelection.\n"
)

RESELECT_SYSTEM = (
    SELECT_SYSTEM
    + "\nAdditional rule:\n"
    "- Prefer companies likely to have specific, event-driven headlines (earnings, guidance, deals, product launches)\n"
    "  so that reasons can cite exact headline keywords.\n"
)


# -----------------------------
# Nodes
# -----------------------------
def select_node(state: GraphState) -> dict:
    structured = model.with_structured_output(
        PortfolioSelection,
        method="json_schema",
        strict=False,
        include_raw=False,
    )

    last_err = state.get("select_error")
    for _ in range(SELECT_INTERNAL_RETRIES):
        try:
            msgs = [SystemMessage(content=SELECT_SYSTEM)]
            if last_err:
                msgs.append(
                    HumanMessage(
                        content=(
                            "Your previous output failed validation.\n"
                            f"Validation error:\n{last_err}\n\n"
                            "Fix the issues and output ONLY valid PortfolioSelection JSON."
                        )
                    )
                )
            else:
                msgs.append(HumanMessage(content="Select now. Output ONLY valid PortfolioSelection JSON."))

            sel = structured.invoke(msgs)

            # reset compose failure state on a successful selection
            return {
                "selection": sel,
                "select_error": None,
                "messages": [AIMessage(content=f"✅ Selection produced ({STOCK_COUNT} tickers + sectors).")],
                "llm_calls": state.get("llm_calls", 0) + 1,
                "compose_error": None,
                "compose_failures": 0,
            }

        except ValidationError as e:
            last_err = str(e)

    return {
        "selection": None,
        "select_error": last_err,
        "select_attempts": state.get("select_attempts", 0) + 1,
        "messages": [
            AIMessage(
                content=(
                    "❌ Selection failed schema/validator checks.\n"
                    f"Attempt #{state.get('select_attempts', 0) + 1}/{MAX_SELECT_ATTEMPTS}\n"
                    f"Last error:\n{last_err}"
                )
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def enrich_node(state: GraphState) -> dict:
    sel = state.get("selection")
    if not sel:
        return {
            "messages": [AIMessage(content="❌ Cannot enrich because selection is missing.")],
            "enriched": None,
            "enrich_missing_prices": None,
        }

    enriched: dict = {}
    tool_messages: list[AnyMessage] = []

    for p in sel.picks:
        tkr = p.ticker
        sector = p.sector

        news_json = ticker_news_tool.run(tkr)
        price_str = stock_price_tool.run(tkr)
        profile_json = ticker_profile_tool.run(tkr)

        tm_news = ToolMessage(content=news_json, name="ticker_news_tool", tool_call_id=f"enrich-news-{tkr}")
        tm_price = ToolMessage(content=price_str, name="stock_price_tool", tool_call_id=f"enrich-price-{tkr}")
        tm_prof = ToolMessage(content=profile_json, name="ticker_profile_tool", tool_call_id=f"enrich-profile-{tkr}")
        tool_messages.extend([tm_news, tm_price, tm_prof])

        _dump(f"{tkr}_ticker_news", news_json, ".json")
        _dump(f"{tkr}_stock_price", price_str, ".txt")
        _dump(f"{tkr}_profile", profile_json, ".json")

        last_close = _parse_last_close(price_str)
        news_items = _parse_news_items(news_json)

        try:
            profile = json.loads(profile_json or "{}")
            if not isinstance(profile, dict):
                profile = {}
        except Exception:
            profile = {}

        enriched[tkr] = {
            "ticker": tkr,
            "sector": sector,
            "last_close": last_close,
            "news_items": news_items[:6],
            "profile": profile,
        }

    missing_prices = [t for t, v in enriched.items() if v.get("last_close") is None]
    if missing_prices:
        msg = (
            "❌ Enrichment failed for these tickers (no last_close found). "
            f"Will trigger repair revise: {missing_prices}"
        )
        return {
            "enriched": enriched,
            "enrich_missing_prices": missing_prices,
            "messages": tool_messages + [AIMessage(content=msg)],
        }

    return {
        "enriched": enriched,
        "enrich_missing_prices": None,
        "messages": tool_messages + [AIMessage(content=f"✅ Enrichment complete for all {STOCK_COUNT} tickers (news + last_close + profile).")],
    }


def compose_node(state: GraphState) -> dict:
    print(">>> ENTER compose_node")
    enriched = state.get("enriched") or {}
    print(f">>> compose enriched type={type(enriched)} size={len(enriched) if hasattr(enriched,'__len__') else 'n/a'}")
    if not enriched:
        # count this as a compose failure cycle
        cf = state.get("compose_failures", 0) + 1
        err = "No enriched data to compose from."
        return {
            "proposal": None,
            "compose_error": err,
            "compose_failures": cf,
            "messages": [AIMessage(content=f"❌ {err}")],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    if len(enriched) != STOCK_COUNT:
        cf = state.get("compose_failures", 0) + 1
        err = f"Enriched data is not {STOCK_COUNT} tickers (got {len(enriched)})."
        return {
            "proposal": None,
            "compose_error": err,
            "compose_failures": cf,
            "messages": [AIMessage(content=f"❌ {err}")],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    payload_plans = [
        {"max_news": 3, "max_urls": 3},
        {"max_news": 2, "max_urls": 2},
        {"max_news": 1, "max_urls": 1},
    ]

    structured = model.with_structured_output(
        PortfolioProposal,
        method="json_schema",
        strict=False,
        include_raw=False,
    )

    last_error = None

    for plan in payload_plans:
        payload, allowed_urls_map, titles_by_ticker = _build_compose_payload(
            enriched=enriched,
            max_news=plan["max_news"],
            max_urls=plan["max_urls"],
        )

        hm = HumanMessage(
            content=json.dumps(
                {
                    "universe": payload,
                    "constraints": {
                        "positions_must_equal": STOCK_COUNT,
                        "max_source_urls_per_pick": 3,
                        "allowed_urls_rule": "source_urls MUST be copied EXACTLY from allowed_urls for that ticker",
                    },
                },
                ensure_ascii=False,
            )
        )

        try:
            print(">>> calling LLM for compose_node")
            proposal = _invoke_with_backoff(
                structured,
                [SystemMessage(content=COMPOSE_SYSTEM), hm],
                attempts=3,
            )
            print(">>> LLM call complete for compose_node")

            # URL repair + strict enforcement against allowed_urls
            for p in proposal.picks:
                allowed = allowed_urls_map.get(p.ticker, set())
                p.source_urls = _repair_urls(p.source_urls, allowed)

                bad = [u for u in p.source_urls if u not in allowed]
                if bad:
                    raise ValueError(f"{p.ticker}: source_urls contains URLs not in allowed_urls: {bad}")

            # Evidence validation: reasons must overlap with titles
            ok, err = _validate_compose_evidence(
                proposal=proposal,
                allowed_urls=allowed_urls_map,
                titles_by_ticker=titles_by_ticker,
            )
            if not ok:
                raise ValueError(f"Evidence validation failed:\n{err}")

            return {
                "proposal": proposal,
                "compose_error": None,
                "compose_failures": 0,
                "messages": [AIMessage(content="✅ PortfolioProposal composed (schema-valid + URL-valid + evidence-valid).")],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }

        except RETRIABLE_ERRORS as e:
            last_error = f"{type(e).__name__}: {e}"
            continue
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            continue

    # If we reach here, this compose_node call failed as a whole => increment compose_failures once
    cf = state.get("compose_failures", 0) + 1
    err = f"Failed to compose PortfolioProposal. Last error: {last_error}"
    return {
        "proposal": None,
        "compose_error": err,
        "compose_failures": cf,
        "messages": [AIMessage(content=f"❌ {err}")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def risk_node(state: GraphState) -> dict:
    proposal = state.get("proposal")
    enriched = state.get("enriched") or {}

    if not proposal:
        new_it = state.get("iteration", 0) + 1
        msg = (
            "Cannot run risk analysis because proposal is missing/invalid. "
            f"(iteration={new_it}/{MAX_ITERATIONS})"
        )
        return {"risk_report": None, "iteration": new_it, "messages": [AIMessage(content=msg)]}

    profiles_payload = []
    for tkr, v in enriched.items():
        prof = v.get("profile", {}) or {}
        profiles_payload.append(
            {
                "ticker": tkr,
                "assigned_sector": v.get("sector"),
                "profile_sector": prof.get("sector"),
                "industry": prof.get("industry"),
                "longName": prof.get("longName"),
            }
        )

    structured = model.with_structured_output(RiskReport, method="json_schema", strict=False, include_raw=False)

    last_err = None
    for _ in range(MAX_RISK_RETRIES):
        try:
            hm = (
                HumanMessage(
                    content=(
                        f"PortfolioProposal:\n{proposal.model_dump_json(indent=2)}\n\n"
                        f"Company profiles (tool-backed):\n{json.dumps(profiles_payload, indent=2)}\n\n"
                        "Return RiskReport JSON."
                    )
                )
                if not last_err
                else HumanMessage(
                    content=(
                        f"Fix these errors and retry:\n{last_err}\n\n"
                        f"PortfolioProposal:\n{proposal.model_dump_json(indent=2)}\n\n"
                        f"Company profiles:\n{json.dumps(profiles_payload, indent=2)}\n\n"
                        "Return RiskReport JSON."
                    )
                )
            )

            rr = structured.invoke([SystemMessage(content=RISK_SYSTEM), hm])

            new_it = state.get("iteration", 0) + (0 if rr.approved else 1)

            return {
                "risk_report": rr,
                "iteration": new_it,
                "messages": [AIMessage(content="✅ RiskReport produced.")],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }
        except ValidationError as e:
            last_err = str(e)

    return {
        "risk_report": None,
        "messages": [AIMessage(content=f"❌ Failed to produce a valid RiskReport.\n{last_err}")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def revise_node(state: GraphState) -> dict:
    rr = state.get("risk_report")
    sel = state.get("selection")
    broken = state.get("enrich_missing_prices") or []
    compose_error = state.get("compose_error")

    if not sel:
        return {"messages": [AIMessage(content="❌ Cannot revise: missing selection.")]}

    structured_sel = model.with_structured_output(PortfolioSelection, method="json_schema", strict=False, include_raw=False)

    # Case A: repair mode (enrich failure) -> replace only broken tickers
    if not rr and broken:
        last_err = None
        for _ in range(MAX_REVISE_RETRIES):
            try:
                hm = (
                    HumanMessage(
                        content=(
                            f"Current selection:\n{sel.model_dump_json(indent=2)}\n\n"
                            f"Broken tickers (must be replaced): {broken}\n\n"
                            "Output NEW PortfolioSelection JSON."
                        )
                    )
                    if not last_err
                    else HumanMessage(
                        content=(
                            f"Fix these errors and retry:\n{last_err}\n\n"
                            f"Current selection:\n{sel.model_dump_json(indent=2)}\n\n"
                            f"Broken tickers: {broken}\n\n"
                            "Output NEW PortfolioSelection JSON."
                        )
                    )
                )
                new_sel = structured_sel.invoke([SystemMessage(content=REPAIR_SYSTEM), hm])
                return {
                    "selection": new_sel,
                    "enriched": None,
                    "proposal": None,
                    "risk_report": None,
                    "compose_error": None,
                    "compose_failures": 0,
                    "enrich_missing_prices": None,
                    "messages": [AIMessage(content="🔧 Selection repaired (replaced broken tickers).")],
                    "llm_calls": state.get("llm_calls", 0) + 1,
                }
            except ValidationError as e:
                last_err = str(e)

        return {"messages": [AIMessage(content=f"❌ Repair revise failed.\n{last_err}")]}

    # Case B: normal risk-driven revise
    if rr:
        last_err = None
        for _ in range(MAX_REVISE_RETRIES):
            try:
                hm = (
                    HumanMessage(
                        content=(
                            f"Current selection:\n{sel.model_dump_json(indent=2)}\n\n"
                            f"Risk report:\n{rr.model_dump_json(indent=2)}\n\n"
                            "Output NEW PortfolioSelection JSON."
                        )
                    )
                    if not last_err
                    else HumanMessage(
                        content=(
                            f"Fix these errors and retry:\n{last_err}\n\n"
                            f"Current selection:\n{sel.model_dump_json(indent=2)}\n\n"
                            f"Risk report:\n{rr.model_dump_json(indent=2)}\n\n"
                            "Output NEW PortfolioSelection JSON."
                        )
                    )
                )
                new_sel = structured_sel.invoke([SystemMessage(content=REVISE_SYSTEM), hm])
                return {
                    "selection": new_sel,
                    "enriched": None,
                    "proposal": None,
                    "risk_report": None,
                    "compose_error": None,
                    "compose_failures": 0,
                    "enrich_missing_prices": None,
                    "messages": [AIMessage(content="🔁 Selection revised per risk feedback.")],
                    "llm_calls": state.get("llm_calls", 0) + 1,
                }
            except ValidationError as e:
                last_err = str(e)

        return {"messages": [AIMessage(content=f"❌ Risk revise failed.\n{last_err}")]}

    # Case C: compose failed -> reselect to break the cycle
    if compose_error:
        last_err = None
        for _ in range(SELECT_INTERNAL_RETRIES):
            try:
                msgs = [SystemMessage(content=RESELECT_SYSTEM)]
                msgs.append(
                    HumanMessage(
                        content=(
                            "Previous attempt could not produce a valid PortfolioProposal from headlines.\n"
                            f"Compose error:\n{compose_error}\n\n"
                            "Pick a fresh 12-ticker PortfolioSelection.\n"
                            "Output ONLY valid PortfolioSelection JSON."
                        )
                    )
                )
                new_sel = structured_sel.invoke(msgs)

                return {
                    "selection": new_sel,
                    "enriched": None,
                    "proposal": None,
                    "risk_report": None,
                    "compose_error": None,
                    "compose_failures": 0,
                    "enrich_missing_prices": None,
                    "messages": [AIMessage(content="🔄 Reselecting portfolio due to compose/evidence failures.")],
                    "llm_calls": state.get("llm_calls", 0) + 1,
                }
            except ValidationError as e:
                last_err = str(e)

        return {"messages": [AIMessage(content=f"❌ Reselect after compose failure failed.\n{last_err}")]}

    return {"messages": [AIMessage(content="❌ Cannot revise: missing risk_report, no broken tickers, and no compose_error.")]}


def route_after_enrich(state: GraphState) -> Literal["compose", "revise"]:
    enriched = state.get("enriched") or {}
    if len(enriched.keys()) != STOCK_COUNT:
        return "revise"
    if state.get("enrich_missing_prices"):
        return "revise"
    return "compose"


def route_after_compose(state: GraphState) -> Literal["risk", "revise", "fail"]:
    if state.get("proposal") is not None:
        return "risk"
    if state.get("compose_failures", 0) >= MAX_COMPOSE_FAILURE_CYCLES:
        return "fail"
    return "revise"


def route_after_risk(state: GraphState) -> Literal["end", "revise"]:
    rr = state.get("risk_report")
    it = state.get("iteration", 0)

    if it >= MAX_ITERATIONS:
        print(f"⚠️ Max iterations ({MAX_ITERATIONS}) reached - forcing approval")
        return "end"

    if not rr:
        return "revise"

    # # NEW: After 3 iterations, be more lenient
    # if it >= 3 and rr.required_remove:
    #     print(f"⚠️ Iteration {it}: Overriding required_remove due to iteration limit")
    #     # Force approval by treating as approved
    #     rr.approved = True
    #     rr.required_remove = []
    #     return "end"

    if rr.approved:
        return "end"
    if rr.required_remove:
        return "revise"
    return "end"


def route_after_select(state: GraphState) -> Literal["enrich", "select", "fail"]:
    if state.get("selection") is not None:
        return "enrich"
    if state.get("select_attempts", 0) >= MAX_SELECT_ATTEMPTS:
        return "fail"
    return "select"


def select_fail_node(state: GraphState) -> dict:
    err = state.get("select_error") or "Unknown error"
    return {
        "messages": [
            AIMessage(
                content=(
                    "🛑 Stopping run: selector could not produce a valid 12-pick PortfolioSelection "
                    f"after {state.get('select_attempts', 0)} attempts.\n\n"
                    f"Last validation error:\n{err}"
                )
            )
        ]
    }


def fail_node(state: GraphState) -> dict:
    err = state.get("compose_error") or "Unknown compose error"
    cf = state.get("compose_failures", 0)
    return {
        "messages": [
            AIMessage(
                content=(
                    "🛑 Stopping run: could not compose a valid PortfolioProposal from headlines "
                    f"after {cf} compose-failure cycle(s).\n\n"
                    "Most recent compose/evidence error:\n"
                    f"{err}\n\n"
                    "Tip: Either relax evidence rules further, increase headline count, or switch to a news source "
                    "with richer/ticker-specific titles."
                )
            )
        ]
    }


# -----------------------------
# Build graph
# -----------------------------
builder = StateGraph(GraphState)

builder.add_node("select", select_node)
builder.add_node("enrich", enrich_node)
builder.add_node("compose", compose_node)
builder.add_node("risk", risk_node)
builder.add_node("revise", revise_node)
builder.add_node("select_fail", select_fail_node)
builder.add_node("fail", fail_node)

builder.add_edge(START, "select")
builder.add_conditional_edges(
    "select",
    route_after_select,
    {
        "enrich": "enrich",
        "select": "select",
        "fail": "select_fail",
    },
)
builder.add_edge("select_fail", END)

builder.add_conditional_edges("enrich", route_after_enrich, ["compose", "revise"])

builder.add_conditional_edges(
    "compose",
    route_after_compose,
    {"risk": "risk", "revise": "revise", "fail": "fail"},
)
builder.add_edge("fail", END)

builder.add_conditional_edges(
    "risk",
    route_after_risk,
    {"revise": "revise", "end": END},
)

builder.add_edge("revise", "enrich")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    print("\n---\n")

    config = {"configurable": {"thread_id": "stock-ai-trader-dev"}}

    init_state: GraphState = {
        "messages": [HumanMessage(content=f"Build a {STOCK_COUNT}-stock portfolio with tool-backed reasons and risk loop.")],
        "llm_calls": 0,
        "iteration": 0,
        "selection": None,
        "enriched": None,
        "proposal": None,
        "risk_report": None,
        "select_attempts": 0,
        "select_error": None,
        "enrich_missing_prices": None,
        "compose_error": None,
        "compose_failures": 0,
    }

    for event in graph.stream(init_state, config=config, stream_mode="updates"):
        for node_name, payload in event.items():
            print(f"\n--- NODE: {node_name} ---")

            msgs = payload.get("messages", [])
            for m in msgs:
                if isinstance(m, ToolMessage):
                    print(f"Tool '{m.name}' returned: (len={len(m.content or '')})")
                    _print_with_truncation(m.content or "", PRINT_MAX_CHARS)
                elif isinstance(m, AIMessage):
                    print(f"AIMessage: (len={len(m.content or '')})")
                    _print_with_truncation(m.content or "", PRINT_MAX_CHARS)

    out = graph.get_state(config)
    sel = out.values.get("selection")
    proposal = out.values.get("proposal")
    rr = out.values.get("risk_report")

    print("\n=== FINAL SELECTION ===\n")
    print(sel.model_dump_json(indent=2) if sel else "No selection")

    print("\n=== FINAL PROPOSAL ===\n")
    print(proposal.model_dump_json(indent=2) if proposal else "No valid proposal")

    print("\n=== FINAL RISK REPORT ===\n")
    print(rr.model_dump_json(indent=2) if rr else "No risk report")
