"""Compare model output with hand-labelled answers for sample/contract.txt."""
import json
from pathlib import Path
from app.pipeline import audit_graph

def score(predicted, expected):
    low = [p.lower() for p in predicted]
    recall = sum(any(e.lower() in p for p in low) for e in expected) / len(expected)
    precision = sum(any(e.lower() in p for e in expected) for p in low) / len(low) if low else 0
    return round(precision, 2), round(recall, 2)

def main():
    gold = json.loads(Path("eval/gold.json").read_text())
    r = audit_graph.invoke({"data": Path("sample/contract.txt").read_bytes(), "filename": "contract.txt"})
    predicted = {
        "findings": [" ".join([f["title"], f["quote"], f["other"]]) for f in r["findings"]],
        "obligations": [o.get("quote", "") for o in r["obligations"]],
        "entities": [text for _, text in r["entities"]],
    }
    for name, values in predicted.items():
        p, rec = score(values, gold[name])
        print(f"{name}: precision {p}, recall {rec}")
    quotes = [f for f in r["findings"] if f["quote"]]
    print(f"unsupported quotes: {sum(not f['verified'] for f in quotes)} of {len(quotes)}")

if __name__ == "__main__":
    main()
