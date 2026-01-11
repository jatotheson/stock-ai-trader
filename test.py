import os
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
import yfinance as yf


load_dotenv()
print(os.getenv('OPENAI_API_KEY'))


@tool("search_tool")
def search_tool(query: str) -> str:
    """Mock search tool. Replace with real search later."""
    return f"(mock search results for) {query}"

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
    tools=[search_tool, stock_price_tool],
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
    description="Analyze news from the last 2 months and propose 10 stocks. Use tools where helpful.",
    agent=researcher,
    expected_output="A list of 10 tickers with reasons."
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
