'''
OUTDATED: This file is kept for historical reference only.

Service & venv migrated to Langgraph instead.
'''



from dotenv import load_dotenv

import datetime as dt
import json
import urllib.parse
import feedparser

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
import yfinance as yf


load_dotenv()


@tool("news_search_tool")
def news_search_tool(query: str) -> str:
    """
    Search recent news via Google News RSS.
    Returns JSON string: [{title, url, source, published}, ...]
    """
    # last ~60 days (roughly 2 months)
    now = dt.datetime.utcnow()
    start = now - dt.timedelta(days=60)

    # Google News RSS supports "when:Xd" filtering reasonably well
    # We'll use when:60d plus the query itself.
    q = f'{query} when:60d'
    rss_url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(q) + "&hl=en-US&gl=US&ceid=US:en"

    feed = feedparser.parse(rss_url)
    items = []
    for entry in feed.entries[:10]:
        published = entry.get("published", "")
        source = entry.get("source", {}).get("title", "") if isinstance(entry.get("source", {}), dict) else ""
        link = entry.get("link", "")
        title = entry.get("title", "")
        items.append({
            "title": title,
            "url": link,
            "source": source,
            "published": published
        })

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
        items.append({
            "title": n.get("title"),
            "url": n.get("link"),
            "publisher": n.get("publisher"),
            "published_utc": n.get("providerPublishTime"),
        })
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


llm = LLM(model="gpt-4o-mini", temperature=0.2)


researcher = Agent(
    role="Financial Researcher",
    goal="Identify top 10 stocks in Tech, AI, Nuclear, and Space with strong momentum.",
    backstory="Expert analyst with a focus on emerging technologies and macro-trends.",
    tools=[news_search_tool, ticker_news_tool, stock_price_tool],
    llm=llm,
    max_iter=5,
    verbose=True,
)

risk_analyst = Agent(
    role="Risk Manager",
    goal="Validate portfolio growth potential and set stop-loss limits.",
    backstory="Former hedge fund risk officer specializing in portfolio diversification.",
    llm=llm,
    max_iter=5,
    verbose=True
)


research_task = Task(
    description=(
        "Pick exactly 10 stocks across Tech/AI/Nuclear/Space/Health/Finance.\n"
        "You MUST use the news_search_tool and ticker_news_tool to gather news from the last ~60 days.\n"
        "For each ticker, include 2-4 verbose bullet reasons AND include 1-3 exact source URLs (from the tools) that support the reasons.\n"
        "Also call stock_price_tool for each ticker and mention the last close.\n"
        "Do not invent sources or events."
    ),
    agent=researcher,
    expected_output="10 tickers with reasons, last close, and source URLs."
)

risk_task = Task(
    description="Check if portfolio is too risky. If risky, return specific feedback and required changes.",
    agent=risk_analyst,
    context=[research_task],
    expected_output="Approved portfolio or rejection with feedback."
)

portfolio_crew = Crew(
    agents=[researcher, risk_analyst],
    tasks=[research_task, risk_task],
    process=Process.sequential
)

print(portfolio_crew.kickoff())
