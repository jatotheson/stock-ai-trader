# stock_ai_trader (modularized)

This is your single-file script refactored into a small package.

## Run

```bash
pip install -r requirements.txt
python smoke.py     # do not proceed further if this step fails
python main.py
```

Output will print the LangGraph mermaid diagram and stream node updates.

## Where to edit things

- Prompts: `stock_ai_trader/prompts.py`
- Tools: `stock_ai_trader/tools.py`
- Validators/schemas: `stock_ai_trader/schemas.py`
- Node logic: `stock_ai_trader/nodes.py`
- Graph wiring: `stock_ai_trader/graph.py`
- Constants/model: `stock_ai_trader/config.py`
