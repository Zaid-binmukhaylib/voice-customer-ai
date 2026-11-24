# Voice of Customer — Real Estate Development Fund

An LLM pipeline that analyzes beneficiary complaints posted on X (Twitter): it classifies each complaint, routes it to the responsible department, and generates executive insights and recommendations.

## What it does

It collects tweets from beneficiaries that mention the fund's customer-care account (@RedfKsaCC) on X, and passes them to a language model that identifies the **complaint type** and the **responsible entity** (the fund or a partner bank). Complaints about the fund are then routed to the **responsible department**. Statistics are computed locally, and an executive report is generated and shown in a web dashboard.

The tweets, prompts and dashboard are in Arabic; the code and documentation are in English.

## Quick start

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Put your OpenRouter key and X bearer token in `.env`, then:

```
run.bat
```

The dashboard opens at <http://localhost:8502>.

## Configuration

| Variable | Description |
|---|---|
| `LLM_API_KEY` | OpenRouter key from <https://openrouter.ai/keys> |
| `LLM_MODEL` | Model name, default `deepseek/deepseek-v4.1-flash-1017` |
| `LLM_BASE_URL` | OpenAI-compatible API base URL |
| `X_BEARER_TOKEN` | Bearer token from <https://developer.x.com> (pay-per-use, about $0.005 per tweet) |
| `X_TARGET_USERNAME` | Accounts whose mentions and replies are collected, comma-separated |

`.env` holds your keys and is never committed. Use `.env.example` as the template.

## Pipeline

Stages are run from `main.py`, and each one can run on its own:

```
python main.py --stages fetch,prepare,classify,analyze,report
```

| Stage | Description | Output |
|---|---|---|
| `fetch` | Fetch mentions and replies from the X API (last 7 days) | `data/tweets.csv` |
| `prepare` | Clean text, drop duplicates and empty tweets | `data/tweets.csv` |
| `classify` | Prompt 1 + Prompt 2 | `output/results.csv` |
| `analyze` | Compute statistics locally, no network | `output/summary.json` |
| `report` | Prompt 3: insights and recommendations | `output/executive_report.json` |

Without `--stages` the default is `prepare,classify,analyze,report`.

Useful options: `--limit N` to classify only N tweets, and `--no-resume` to reclassify from scratch.

## Prompts

Prompts live in `prompts/` and are read from disk at runtime, so editing them needs no code change.

1. `prompt_1_classify.txt`: complaint type and responsible entity
2. `prompt_2_rootcause.txt`: responsible department
3. `prompt_3_executive_report.txt`: insights and recommendations

The allowed values (complaint types, entities, departments) are defined in `services/taxonomy.py`. Any value the model returns outside these lists is snapped to the closest allowed value and logged as a warning.

## Operational notes

**Resume**: the `classify` stage skips tweets that were already classified successfully and saves after every batch. If API credit runs out it exits cleanly and everything saved so far stays intact.

**Number checks**: `report.py` verifies that every number the model cites in its insights and recommendations actually appears in the statistics, and quotes the evidence verbatim. Insights that break the rules are sent back to the model with feedback to rewrite.

**Cost**: only the `classify` and `report` stages call the model. `analyze` and the dashboard run locally at no cost.

## Dashboard

`app.py` is a Streamlit app with two tabs:

- **Try a complaint**: paste a tweet and classify it live (calls the model)
- **Analysis & insights**: KPIs, distributions and the executive report, read from `output/` with no network calls

## Project structure

```
main.py             Pipeline entry point
pipeline.py         Classification and routing, parallel with resume
analytics.py        Statistics and KPIs
report.py           Executive report generation and validation
app.py              Streamlit dashboard
prepare_data.py     Data cleaning
try.py              Classify a single complaint from the terminal
measure_tokens.py   Measure token usage per prompt
services/
  llm_service.py       LLM client
  twitter_service.py   Complaint collection from X
  preprocessing.py     Text cleaning
  taxonomy.py          Allowed categories and departments
```

## Workflow

```mermaid
%%{init: {'theme':'base','themeVariables':{'edgeLabelBackground':'#ffffff','lineColor':'#8a8a8a'}}}%%
flowchart TB
    START([Start]) --> COLLECT[Collect beneficiary complaints from X]

    COLLECT --> TYPE[Identify complaint type]
    COLLECT --> ENTITY[Identify responsible entity]

    TYPE --> Q{Is the complaint about the fund?}
    ENTITY --> Q

    Q -->|Yes| ROUTE[Route to responsible department]
    Q -->|No| OUT[Outside the fund's scope]

    ROUTE --> ANALYZE[Analyze complaints and compute KPIs]
    OUT --> ANALYZE

    ANALYZE --> DASH[Interactive dashboard]
    ANALYZE --> INSIGHT[Key insights]
    ANALYZE --> ACTION[Executive recommendations]

    DASH --> FIN([End])
    INSIGHT --> FIN
    ACTION --> FIN

    classDef terminal fill:#e6f2e0,stroke:#4e9a3f,stroke-width:2px,color:#2f5c22
    classDef process fill:#e6e4dc,stroke:#8c8579,stroke-width:1.5px,color:#3d3a33
    classDef box fill:#cfe3f7,stroke:#2e7ebb,stroke-width:2px,color:#1f5c99
    classDef decision fill:#fdecd6,stroke:#e08b2a,stroke-width:2px,color:#b5651d

    class START,FIN terminal
    class COLLECT,ANALYZE process
    class TYPE,ENTITY,ROUTE,OUT,DASH,INSIGHT,ACTION box
    class Q decision

    linkStyle default stroke:#8a8a8a,stroke-width:2px
```
