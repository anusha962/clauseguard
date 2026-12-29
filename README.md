# ClauseGuard: Contract Intelligence & Compliance Auditor

## Run it
1. Install Docker Desktop and get a Gemini API key from Google AI Studio.
2. Unzip, then open the `clauseguard` folder in VS Code.
3. Copy `.env.example` to `.env` and paste your key.
4. In the VS Code terminal: `docker compose up --build` (the first run downloads several GB).
5. Open http://localhost:8000 and upload `sample/contract.txt`.

## How it works
- `app/pipeline.py`: LangGraph flow. spaCy entities, Gemini findings, quote check, risk score.
- `app/services.py`: Transformers embeddings, Qdrant search, Neo4j clash links.
- `app/main.py`: FastAPI, PostgreSQL records, human review, audit trail.
- `sample/policy.txt`: the company policy. Edit it, then rebuild.

## Evaluate the LLM
`docker compose exec app python -m eval.evaluate` prints extraction and flagging accuracy on the labelled sample.
It is one tiny sample: add your own labelled contracts before quoting any accuracy figure.

## Limits
No OCR for scanned PDFs and no login.
Run it on your own computer only: there is no authentication.
Contract text is sent to the Gemini API, so use sample or non-confidential files.
