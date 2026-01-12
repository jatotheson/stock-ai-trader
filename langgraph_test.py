from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import json
import urllib.parse
import feedparser
import yfinance as yf
import re
from pathlib import Path

from typing import List, Optional, Dict
from typing_extensions import TypedDict, Annotated, Literal

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver


# -----------------------------
# Debug / observability
# -----------------------------
PRINT_MAX_CHARS = 900
DUMP_TOOL_OUTPUTS = True
TOOL_DUMP_DIR = Path("tool_dumps")

MIN_REASON_CHARS = 60
MAX_ITERATIONS = 5

MAX_SELECT_ATTEMPTS = 8          # how many times we'll re-run the select node
SELECT_INTERNAL_RETRIES = 3      # how many retries inside a single select_node call

# Ticker validation regex
TICKER_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$")

# Sector balance preferences
MAX_TECH_PICKS = 6
REQUIRE_AT_LEAST_ONE_PER_SECTOR = True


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
            # Normalize fields to include 'url' consistently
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
    # Fallback: yfinance news is often flaky; fall back to RSS by ticker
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


TOOLS = [news_search_tool, ticker_news_tool, stock_price_tool]


# -----------------------------
# Model
# -----------------------------
model = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


# -----------------------------
# Schemas
# -----------------------------
Sector = Literal["Tech", "AI", "Nuclear", "Space", "Health", "Finance"]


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
        if len(self.picks) != 12:
            raise ValueError("Selection must contain EXACTLY 12 picks.")
        tickers = [p.ticker for p in self.picks]
        if len(set(tickers)) != 12:
            raise ValueError("Selection tickers must be unique.")

        counts: Dict[str, int] = {}
        for p in self.picks:
            counts[p.sector] = counts.get(p.sector, 0) + 1

        if REQUIRE_AT_LEAST_ONE_PER_SECTOR:
            missing = [s for s in ["Tech", "AI", "Nuclear", "Space", "Health", "Finance"] if counts.get(s, 0) < 1]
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
        if len(self.picks) != 12:
            raise ValueError("Portfolio must contain EXACTLY 12 picks.")
        tickers = [p.ticker for p in self.picks]
        if len(set(tickers)) != 12:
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
    required_remove: List[str]  # tickers to remove if not approved
    suggested_add: List[SelectionPick]  # replacements with sector


# -----------------------------
# State
# -----------------------------
class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: int
    iteration: int
    selection: Optional[PortfolioSelection]
    enriched: Optional[dict]  # ticker -> {sector, last_close, news_items}
    proposal: Optional[PortfolioProposal]
    risk_report: Optional[RiskReport]
    select_attempts: int
    select_error: Optional[str]


# -----------------------------
# Prompts
# -----------------------------
SELECT_SYSTEM = (
    "You are a Portfolio Selector.\n"
    "Task: Pick EXACTLY 12 unique US stock tickers across these sectors:\n"
    "Tech, AI, Nuclear, Space, Health, Finance.\n"
    "\n"
    "Unbiased selection rules:\n"
    "- Do NOT use any pre-seeded or favorite tickers.\n"
    "- Do NOT default to any well-known list (e.g., 'Magnificent 7').\n"
    "- Choose tickers based on general investability and sector representation only.\n"
    "- If you are uncertain about whether a company fits a sector, choose a different ticker.\n"
    "\n"
    "Hard constraints:\n"
    "- EXACTLY 12 unique tickers.\n"
    "- Must include at least 1 pick in EACH of the 6 sectors.\n"
    "- At least ONE pick MUST be labeled sector='AI' (do not label all as Tech).\n"
    "- Max Tech picks: 6.\n"
    "\n"
    "Quality constraints:\n"
    "- Avoid highly speculative, meme-like, or extremely illiquid tickers.\n"
    "- Avoid pre-revenue companies when possible.\n"
    "- Prefer profitable, established large-cap or mid-cap businesses.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for PortfolioSelection (no markdown, no commentary).\n"
)

COMPOSE_SYSTEM = (
    "You are a Financial Researcher + Formatter.\n"
    "You will be given tool-backed data (news headlines + URLs + last close) for 12 tickers.\n"
    "\n"
    "Task:\n"
    "- Output a PortfolioProposal JSON that matches the schema exactly.\n"
    "\n"
    "Hard rules:\n"
    "- EXACTLY 12 picks.\n"
    "- reasons: 2-4 items, each >= 60 characters.\n"
    "- source_urls: 1-3 raw URLs, MUST be chosen from the provided allowed URLs for that ticker.\n"
    "- last_close MUST match the provided last_close for that ticker.\n"
    "- Do not invent prices, events, claims, or URLs.\n"
    "- Do not generalize beyond what the provided headlines reasonably support.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for PortfolioProposal (no markdown, no commentary).\n"
)

RISK_SYSTEM = (
    "You are a Risk Manager.\n"
    "Given a PortfolioProposal JSON, output a RiskReport JSON.\n"
    "\n"
    "Evaluation principles (unbiased):\n"
    "- Apply the same standards across all tickers.\n"
    "- Base risk judgments on common risk factors: volatility, concentration, liquidity, "
    "business maturity, and headline-driven uncertainty.\n"
    "\n"
    "Rules:\n"
    "- If a ticker appears highly speculative, pre-revenue, extremely volatile, or meme-like, "
    "set approved=false and include it in required_remove.\n"
    "- Provide suggested_add replacements only when required_remove is non-empty.\n"
    "- suggested_add must include tickers (with sector labels) that are MORE established and "
    "less speculative than the removed names.\n"
    "- Keep suggested_add within allowed sectors: Tech, AI, Nuclear, Space, Health, Finance.\n"
    "- stop_loss_pct must be an integer percent between 5 and 25.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for RiskReport (no markdown, no commentary).\n"
)

REVISE_SYSTEM = (
    "You are a Portfolio Rebalancer.\n"
    "Given the current PortfolioSelection and a RiskReport, output a NEW PortfolioSelection.\n"
    "\n"
    "Rules:\n"
    "- Must remove ALL tickers listed in required_remove.\n"
    "- Add replacements from suggested_add when possible.\n"
    "- If suggested_add is insufficient or invalid, choose replacements that satisfy the same "
    "sector requirements and are less speculative than the removed tickers.\n"
    "- Must still satisfy: EXACTLY 12 unique picks, at least 1 per sector, max Tech=6.\n"
    "- Avoid highly speculative, meme-like, illiquid, or pre-revenue names when possible.\n"
    "\n"
    "Output requirements:\n"
    "- Output ONLY valid JSON for PortfolioSelection (no markdown, no commentary).\n"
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
    for attempt in range(SELECT_INTERNAL_RETRIES):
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

            return {
                "selection": sel,
                "select_error": None,
                "messages": [AIMessage(content="✅ Selection produced (12 tickers + sectors).")],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }

        except ValidationError as e:
            last_err = str(e)

    # IMPORTANT: no fallback portfolio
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
        return {"messages": [AIMessage(content="❌ Cannot enrich because selection is missing.")], "enriched": None}

    enriched: dict = {}
    tool_messages: list[AnyMessage] = []

    for p in sel.picks:
        tkr = p.ticker
        sector = p.sector

        news_json = ticker_news_tool.run(tkr)
        price_str = stock_price_tool.run(tkr)

        # Store tool outputs as ToolMessages for audit/debug
        tm_news = ToolMessage(content=news_json, name="ticker_news_tool", tool_call_id=f"enrich-news-{tkr}")
        tm_price = ToolMessage(content=price_str, name="stock_price_tool", tool_call_id=f"enrich-price-{tkr}")
        tool_messages.extend([tm_news, tm_price])

        _dump(f"{tkr}_ticker_news", news_json, ".json")
        _dump(f"{tkr}_stock_price", price_str, ".txt")

        last_close = _parse_last_close(price_str)
        news_items = _parse_news_items(news_json)

        enriched[tkr] = {
            "ticker": tkr,
            "sector": sector,
            "last_close": last_close,
            "news_items": news_items[:6],  # keep compact
        }

    # Detect missing prices and force revision loop
    missing_prices = [t for t, v in enriched.items() if v.get("last_close") is None]
    if missing_prices:
        msg = (
            "❌ Enrichment failed for these tickers (no last_close found). "
            f"Will trigger revision: {missing_prices}"
        )
        return {
            "enriched": enriched,
            "messages": tool_messages + [AIMessage(content=msg)],
        }

    return {
        "enriched": enriched,
        "messages": tool_messages + [AIMessage(content="✅ Enrichment complete for all 12 tickers (news + last_close).")],
    }


def compose_node(state: GraphState) -> dict:
    enriched = state.get("enriched") or {}
    if not enriched or len(enriched.keys()) != 12:
        return {"proposal": None, "messages": [AIMessage(content="❌ Cannot compose proposal: enriched data missing or not 12 tickers.")]}

    # Build compact tool-backed context for the model
    compact = []
    for tkr, v in enriched.items():
        urls = [x.get("url") for x in (v.get("news_items") or []) if x.get("url")]
        urls = [u for u in urls if isinstance(u, str)]
        compact.append(
            {
                "ticker": tkr,
                "sector": v.get("sector"),
                "last_close": v.get("last_close"),
                "top_news": v.get("news_items", [])[:4],
                "allowed_urls": urls[:6],
            }
        )

    payload = json.dumps(compact, ensure_ascii=False, indent=2)

    structured = model.with_structured_output(PortfolioProposal, method="json_schema", strict=False, include_raw=False)

    last_err = None
    for _ in range(3):
        try:
            proposal = structured.invoke(
                [
                    SystemMessage(content=COMPOSE_SYSTEM),
                    HumanMessage(content=f"Tool-backed data for 12 tickers:\n{payload}\n\nProduce PortfolioProposal JSON now.")
                    if not last_err
                    else HumanMessage(content=f"Fix these errors and retry:\n{last_err}\n\nData:\n{payload}")
                ]
            )
            return {
                "proposal": proposal,
                "messages": [AIMessage(content="✅ PortfolioProposal composed (schema-valid).")],
                "llm_calls": state.get("llm_calls", 0) + 1,
            }
        except ValidationError as e:
            last_err = str(e)

    return {"proposal": None, "messages": [AIMessage(content=f"❌ Failed to compose a valid PortfolioProposal.\n{last_err}")]}


def risk_node(state: GraphState) -> dict:
    proposal = state.get("proposal")
    if not proposal:
        return {"risk_report": None, "messages": [AIMessage(content="Cannot run risk analysis because proposal is missing/invalid.")]}

    structured = model.with_structured_output(RiskReport, method="json_schema", strict=False, include_raw=False)
    rr = structured.invoke(
        [
            SystemMessage(content=RISK_SYSTEM),
            HumanMessage(content=f"PortfolioProposal:\n{proposal.model_dump_json(indent=2)}\n\nReturn RiskReport JSON.")
        ]
    )
    return {"risk_report": rr, "messages": [AIMessage(content="✅ RiskReport produced.")]}


def revise_node(state: GraphState) -> dict:
    rr = state.get("risk_report")
    sel = state.get("selection")
    if not rr or not sel:
        return {"messages": [AIMessage(content="❌ Cannot revise: missing selection or risk_report.")]}

    structured = model.with_structured_output(PortfolioSelection, method="json_schema", strict=False, include_raw=False)
    new_sel = structured.invoke(
        [
            SystemMessage(content=REVISE_SYSTEM),
            HumanMessage(content=f"Current selection:\n{sel.model_dump_json(indent=2)}\n\nRisk report:\n{rr.model_dump_json(indent=2)}\n\nOutput NEW PortfolioSelection JSON.")
        ]
    )
    return {"selection": new_sel, "messages": [AIMessage(content="🔁 Selection revised per risk feedback.")]}


def route_after_enrich(state: GraphState) -> Literal["compose", "revise"]:
    enriched = state.get("enriched") or {}
    if len(enriched.keys()) != 12:
        return "revise"
    missing_prices = [t for t, v in enriched.items() if v.get("last_close") is None]
    if missing_prices:
        return "revise"
    return "compose"


def route_after_risk(state: GraphState) -> Literal["end", "revise"]:
    rr = state.get("risk_report")
    it = state.get("iteration", 0)

    if not rr:
        return "revise"
    if rr.approved:
        return "end"
    if it >= MAX_ITERATIONS:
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
builder.add_edge("compose", "risk")
builder.add_conditional_edges(
    "risk",
    route_after_risk,
    {
        "revise": "revise",
        "end": END,
    },
)
builder.add_edge("revise", "enrich")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    print("\n---\n")

    config = {"configurable": {"thread_id": "stock-ai-trader-dev"}}

    init_state: GraphState = {
        "messages": [HumanMessage(content="Build a 12-stock portfolio with tool-backed reasons and risk loop.")],
        "llm_calls": 0,
        "iteration": 0,
        "selection": None,
        "enriched": None,
        "proposal": None,
        "risk_report": None,
        "select_attempts": 0,
        "select_error": None,
    }

    for event in graph.stream(init_state, config=config, stream_mode="updates"):
        for node_name, payload in event.items():
            print(f"\n--- NODE: {node_name} ---")

            # Update iteration counter whenever risk completes and is not approved
            if node_name == "risk":
                # we bump iteration in main loop by reading checkpoint state later
                pass

            msgs = payload.get("messages", [])
            for m in msgs:
                if isinstance(m, ToolMessage):
                    print(f"Tool '{m.name}' returned: (len={len(m.content or '')})")
                    _print_with_truncation(m.content or "", PRINT_MAX_CHARS)
                elif isinstance(m, AIMessage):
                    print(f"AIMessage: (len={len(m.content or '')})")
                    _print_with_truncation(m.content or "", PRINT_MAX_CHARS)

        # bump iteration after each risk evaluation if not approved
        out = graph.get_state(config)
        rr = out.values.get("risk_report")
        it = out.values.get("iteration", 0)
        if rr and not rr.approved:
            # update checkpointed state by emitting a message that increments iteration logically
            # (simple approach: store in memory via another run; minimal here, so we just print)
            # If you want iteration persisted, add an explicit node to increment it.
            pass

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
