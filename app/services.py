import json, os, uuid
from functools import lru_cache
import spacy, torch
from google import genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient, models
from transformers import AutoModel, AutoTokenizer

EMBED = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache
def nlp(): return spacy.load("en_core_web_sm")

@lru_cache
def encoder(): return AutoTokenizer.from_pretrained(EMBED), AutoModel.from_pretrained(EMBED).eval()

def embed(texts):
    tok, model = encoder()
    batch = tok(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return torch.nn.functional.normalize((out * mask).sum(1) / mask.sum(1), dim=1).tolist()

def ask_gemini(prompt):
    import time
    from google.genai import errors
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    names = [os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
             "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    last = None
    for name in names:
        for wait in (2, 5, 10):
            try:
                res = client.models.generate_content(
                    model=name, contents=prompt,
                    config={"response_mime_type": "application/json"})
                return json.loads(res.text)
            except errors.ServerError as e:
                last = e
                print(f"{name} is busy, retrying in {wait}s")
                time.sleep(wait)
    raise last

@lru_cache
def qdrant():
    q = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY")) if os.getenv("QDRANT_URL") else QdrantClient(path="qdrant_data")
    if not q.collection_exists("clauses"):
        q.create_collection("clauses", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    return q

def index_clauses(contract, clauses):
    vectors = embed([c["text"] for c in clauses])
    qdrant().upsert("clauses", [models.PointStruct(id=str(uuid.uuid4()), vector=v, payload={**c, "contract": contract})
                                for v, c in zip(vectors, clauses)])

def search(question, k=8, collection="clauses"):
    return [p.payload for p in qdrant().query_points(collection, query=embed([question])[0], limit=k).points]

def retrieve_policy(clauses, rules):
    """RAG: embed the policy rules, keep the ones closest to each clause plus every mandatory rule."""
    q = qdrant()
    if q.collection_exists("policy"):
        q.delete_collection("policy")
    q.create_collection("policy", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    q.upsert("policy", [models.PointStruct(id=i, vector=v, payload={"text": r})
                        for i, (v, r) in enumerate(zip(embed(rules), rules))])
    found = {r for r in rules if "must include" in r.lower()}
    for c in clauses:
        found.update(p["text"] for p in search(c["text"], 2, "policy"))
    return sorted(found)

def related_clauses(clauses):
    """Closest clauses from contracts uploaded earlier, for cross-document conflicts."""
    found = {}
    for c in clauses:
        for p in search(c["text"], 2):
            found[(p["contract"], p["text"])] = p
    return list(found.values())

def save_graph(cid, name, findings):
    auth = auth = (os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD"))
    with GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"), auth=auth) as d:
        for i, f in enumerate(findings):
            d.execute_query(
                "MERGE (c:Contract {id:$cid}) SET c.name=$name "
                "CREATE (c)-[:HAS]->(a:Clause {key:$key, text:$quote}) "
                "CREATE (a)-[:CLASHES {reason:$title}]->(:Reference {text:$other})",
                cid=cid, name=name, key=f"{cid}-{i}", quote=f["quote"], title=f["title"], other=f["other"])
