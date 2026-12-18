"""
Visual Product Search and Similarity Engine  (single-file version)
Inspired by: Google Lens, Pinterest Lens, Amazon StyleSnap

Everything in one file: embedding, FAISS indexing, search + filtering + re-ranking,
evaluation, FastAPI service and Streamlit UI.

INSTALL
    pip install torch torchvision open_clip_torch faiss-cpu fastapi uvicorn \
                python-multipart streamlit requests pillow numpy pandas imagehash

EXPECTED DATA (Fashion Product Images dataset layout)
    data/images/<id>.jpg
    data/styles.csv   with columns: id, masterCategory, subCategory, articleType, baseColour
                      (optional columns: price, popularity)

USAGE
    1) Build embeddings + index + metadata:
         python visual_product_search.py build --images data/images --csv data/styles.csv --out artifacts
    2) Evaluate (Recall@K vs exact, Precision@K, mAP@K, latency):
         python visual_product_search.py evaluate --out artifacts --k 10
    3) Start the API:
         ARTIFACTS=artifacts IMAGES_DIR=data/images uvicorn visual_product_search:app --port 8000
       (or: python visual_product_search.py serve --out artifacts --images data/images)
    4) Start the UI (in a second terminal):
         streamlit run visual_product_search.py
    5) Quick command-line search:
         python visual_product_search.py search --out artifacts --image some_query.jpg --k 10
"""

import argparse
import io
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
EMB_DIM = 512
HNSW_M = 32
EF_CONSTRUCTION = 200
EF_SEARCH = 64
CANDIDATES = 100                 # candidates fetched from FAISS before filtering
W_VISUAL, W_ATTR, W_POP = 0.80, 0.15, 0.05
QUERY_FRACTION = 0.10            # held-out queries for evaluation
SEED = 42

ARTIFACTS = os.environ.get("ARTIFACTS", "artifacts")
IMAGES_DIR = os.environ.get("IMAGES_DIR", "data/images")
API_URL = os.environ.get("API_URL", "http://localhost:8000")


# ----------------------------------------------------------------------------
# 1. Embedding
# ----------------------------------------------------------------------------
_model_cache = {}


def load_model():
    """Load the CLIP image encoder once (GPU if available)."""
    if "model" not in _model_cache:
        import torch
        import open_clip

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        model.eval().to(device)
        _model_cache.update(model=model, preprocess=preprocess, device=device)
    return _model_cache["model"], _model_cache["preprocess"], _model_cache["device"]


def embed_pil_images(images):
    """List of PIL images -> L2-normalised float32 array (n, 512)."""
    import torch

    model, preprocess, device = load_model()
    batch = torch.stack([preprocess(im.convert("RGB")) for im in images]).to(device)
    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")


def embed_paths(paths, batch_size=64):
    """Embed image files in batches. Returns (embeddings, ok_mask)."""
    out, ok = [], []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        imgs, flags = [], []
        for p in chunk:
            try:
                imgs.append(Image.open(p).convert("RGB"))
                flags.append(True)
            except Exception:
                flags.append(False)          # corrupt / unreadable image
        if imgs:
            out.append(embed_pil_images(imgs))
        ok.extend(flags)
        print(f"  embedded {min(start + batch_size, len(paths))}/{len(paths)}", end="\r")
    print()
    emb = np.concatenate(out) if out else np.zeros((0, EMB_DIM), "float32")
    return emb, np.array(ok, dtype=bool)


# ----------------------------------------------------------------------------
# 2. Preprocessing + metadata
# ----------------------------------------------------------------------------
def phash_of(path):
    try:
        import imagehash
        return str(imagehash.phash(Image.open(path)))
    except Exception:
        return None


def load_metadata(csv_path, images_dir, dedupe=True):
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    df = df.rename(columns={
        "masterCategory": "category", "subCategory": "sub_category",
        "articleType": "article_type", "baseColour": "color"})
    for col, default in [("category", "unknown"), ("sub_category", "unknown"),
                         ("article_type", "unknown"), ("color", "unknown")]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna("unknown").astype(str).str.lower()
    if "price" not in df.columns:
        df["price"] = np.nan
    if "popularity" not in df.columns:
        df["popularity"] = 0.0
    df["path"] = df["id"].apply(lambda i: str(Path(images_dir) / f"{i}.jpg"))
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)
    if dedupe:
        print("Removing near-duplicate images (perceptual hash)...")
        df["hash"] = df["path"].apply(phash_of)
        df = df[df["hash"].isna() | ~df["hash"].duplicated()].reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 3. Index build
# ----------------------------------------------------------------------------
def build_hnsw(emb):
    import faiss
    index = faiss.IndexHNSWFlat(EMB_DIM, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = EF_CONSTRUCTION
    index.add(emb)
    index.hnsw.efSearch = EF_SEARCH
    return index


def cmd_build(args):
    import faiss

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_metadata(args.csv, args.images)
    print(f"{len(df)} valid products. Computing embeddings...")
    emb, ok = embed_paths(df["path"].tolist())
    df = df[ok].reset_index(drop=True)
    faiss.normalize_L2(emb)

    # split: catalog (indexed) vs held-out queries (evaluation)
    rng = np.random.default_rng(SEED)
    is_query = rng.random(len(df)) < QUERY_FRACTION
    df["split"] = np.where(is_query, "query", "catalog")

    np.save(out / "all_embeddings.npy", emb)
    df.drop(columns=["hash"], errors="ignore").to_pickle(out / "products.pkl")

    cat_df = df[df["split"] == "catalog"].reset_index(drop=True)
    cat_emb = np.ascontiguousarray(emb[(df["split"] == "catalog").values])
    index = build_hnsw(cat_emb)
    faiss.write_index(index, str(out / "catalog.index"))

    # SQLite metadata: row i of the table == vector i in the index
    con = sqlite3.connect(out / "metadata.db")
    cat_df.drop(columns=["hash"], errors="ignore").to_sql("products", con, if_exists="replace", index=True, index_label="idx")
    con.execute("CREATE INDEX IF NOT EXISTS i_idx ON products(idx)")
    con.commit()
    con.close()
    print(f"Done. Catalog={len(cat_df)} items, queries={int(is_query.sum())}. Saved to {out}/")


# ----------------------------------------------------------------------------
# 4. Search: ANN -> filters -> re-rank
# ----------------------------------------------------------------------------
class Searcher:
    def __init__(self, artifacts=ARTIFACTS):
        import faiss
        a = Path(artifacts)
        self.index = faiss.read_index(str(a / "catalog.index"))
        self.index.hnsw.efSearch = EF_SEARCH
        con = sqlite3.connect(a / "metadata.db")
        self.meta = pd.read_sql("SELECT * FROM products ORDER BY idx", con)
        con.close()
        pop = self.meta["popularity"].astype(float)
        self.pop_norm = (pop / pop.max()).fillna(0).values if pop.max() > 0 else np.zeros(len(pop))

    def search_vec(self, qvec, top_k=10, category=None, color=None, min_price=None, max_price=None):
        scores, ids = self.index.search(qvec.reshape(1, -1), CANDIDATES)
        scores, ids = scores[0], ids[0]
        keep = ids >= 0
        scores, ids = scores[keep], ids[keep]
        rows = self.meta.iloc[ids].copy()
        rows["visual"] = scores

        # hard filters
        if category:
            rows = rows[(rows["category"] == category.lower()) | (rows["sub_category"] == category.lower())]
        if color:
            rows = rows[rows["color"] == color.lower()]
        if min_price is not None:
            rows = rows[rows["price"].isna() | (rows["price"] >= min_price)]
        if max_price is not None:
            rows = rows[rows["price"].isna() | (rows["price"] <= max_price)]
        if rows.empty:
            return []

        # attribute match: does this item share the article type most common among the best candidates?
        consensus = rows.head(10)["article_type"].mode().iloc[0]
        rows["attr"] = (rows["article_type"] == consensus).astype(float)
        rows["pop"] = self.pop_norm[rows["idx"].values]
        rows["score"] = W_VISUAL * rows["visual"] + W_ATTR * rows["attr"] + W_POP * rows["pop"]
        rows = rows.sort_values("score", ascending=False).head(top_k)

        return [
            {
                "product_id": int(r["id"]),
                "score": round(float(r["score"]), 4),
                "visual_similarity": round(float(r["visual"]), 4),
                "category": r["category"], "sub_category": r["sub_category"],
                "article_type": r["article_type"], "color": r["color"],
                "price": None if pd.isna(r["price"]) else float(r["price"]),
                "image_url": f"/images/{int(r['id'])}.jpg",
            }
            for _, r in rows.iterrows()
        ]

    def search_image(self, pil_image, **kw):
        return self.search_vec(embed_pil_images([pil_image])[0], **kw)


def cmd_search(args):
    s = Searcher(args.out)
    res = s.search_image(Image.open(args.image), top_k=args.k, category=args.category, color=args.color)
    for r in res:
        print(r)


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
def average_precision(rel):
    rel = np.asarray(rel, dtype=float)
    if rel.sum() == 0:
        return 0.0
    prec = np.cumsum(rel) / (np.arange(len(rel)) + 1)
    return float((prec * rel).sum() / rel.sum())


def cmd_evaluate(args):
    import faiss

    a = Path(args.out)
    emb = np.load(a / "all_embeddings.npy")
    prod = pd.read_pickle(a / "products.pkl")
    cat_mask = (prod["split"] == "catalog").values
    q_mask = ~cat_mask
    cat_emb = np.ascontiguousarray(emb[cat_mask])
    q_emb = np.ascontiguousarray(emb[q_mask])
    cat_type = prod.loc[cat_mask, "article_type"].values
    q_type = prod.loc[q_mask, "article_type"].values
    K = args.k

    # ground truth: exact search
    flat = faiss.IndexFlatIP(EMB_DIM)
    flat.add(cat_emb)
    t0 = time.time()
    _, exact_ids = flat.search(q_emb, K)
    flat_ms = (time.time() - t0) * 1000 / len(q_emb)

    # approximate: HNSW
    hnsw = faiss.read_index(str(a / "catalog.index"))
    hnsw.hnsw.efSearch = EF_SEARCH
    lat = []
    approx_ids = []
    for q in q_emb:
        t = time.time()
        _, ids = hnsw.search(q.reshape(1, -1), K)
        lat.append((time.time() - t) * 1000)
        approx_ids.append(ids[0])
    approx_ids = np.array(approx_ids)

    recall = np.mean([len(set(e) & set(p)) / K for e, p in zip(exact_ids, approx_ids)])
    rels = np.array([[cat_type[i] == q_type[n] for i in row] for n, row in enumerate(approx_ids)])
    precision = rels.mean()
    mAP = np.mean([average_precision(r) for r in rels])

    print(f"Queries evaluated        : {len(q_emb)}")
    print(f"Recall@{K} (HNSW vs exact) : {recall:.3f}")
    print(f"Precision@{K} (same type)  : {precision:.3f}")
    print(f"mAP@{K}                    : {mAP:.3f}")
    print(f"Latency exact (avg ms)   : {flat_ms:.2f}")
    print(f"Latency HNSW  p50 / p95  : {np.percentile(lat, 50):.2f} / {np.percentile(lat, 95):.2f} ms")
    print(f"Index file size (MB)     : {os.path.getsize(a / 'catalog.index') / 1e6:.1f}")


# ----------------------------------------------------------------------------
# 6. FastAPI service
# ----------------------------------------------------------------------------
def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.staticfiles import StaticFiles
    from typing import Optional

    api = FastAPI(title="Visual Product Search API", version="1.0")
    state = {}

    def get_searcher():
        if "s" not in state:
            state["s"] = Searcher(ARTIFACTS)
        return state["s"]

    if Path(IMAGES_DIR).exists():
        api.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

    @api.get("/health")
    def health():
        s = get_searcher()
        return {"status": "ok", "indexed_items": int(s.index.ntotal)}

    @api.post("/search")
    async def search(
        file: UploadFile = File(...),
        top_k: int = Form(10),
        category: Optional[str] = Form(None),
        color: Optional[str] = Form(None),
        min_price: Optional[float] = Form(None),
        max_price: Optional[float] = Form(None),
    ):
        if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
            raise HTTPException(400, "Upload a JPEG, PNG or WEBP image.")
        data = await file.read()
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(413, "Image larger than 8 MB.")
        try:
            img = Image.open(io.BytesIO(data))
        except Exception:
            raise HTTPException(400, "Could not read the image.")
        top_k = max(1, min(top_k, 50))
        t = time.time()
        res = get_searcher().search_image(img, top_k=top_k, category=category or None,
                                          color=color or None, min_price=min_price, max_price=max_price)
        return {"latency_ms": round((time.time() - t) * 1000, 1), "count": len(res), "results": res}

    @api.get("/product/{product_id}")
    def product(product_id: int):
        s = get_searcher()
        row = s.meta[s.meta["id"] == product_id]
        if row.empty:
            raise HTTPException(404, "Product not found.")
        return row.drop(columns=["path"]).iloc[0].to_dict()

    return api


try:
    app = create_app()          # so that `uvicorn visual_product_search:app` works
except ImportError:
    app = None                  # fastapi not installed (fine for build/evaluate)


def cmd_serve(args):
    import uvicorn
    os.environ["ARTIFACTS"], os.environ["IMAGES_DIR"] = args.out, args.images
    global ARTIFACTS, IMAGES_DIR
    ARTIFACTS, IMAGES_DIR = args.out, args.images
    uvicorn.run(create_app(), host="0.0.0.0", port=args.port)


# ----------------------------------------------------------------------------
# 7. Streamlit UI  (run with: streamlit run visual_product_search.py)
# ----------------------------------------------------------------------------
def run_ui():
    import requests
    import streamlit as st

    st.set_page_config(page_title="Visual Product Search", layout="wide")
    st.title("Visual Product Search")
    st.caption("Upload a product photo and find visually similar items.")

    with st.sidebar:
        st.header("Options")
        top_k = st.slider("Number of results", 4, 30, 12)
        category = st.text_input("Category filter (e.g. apparel, footwear)")
        color = st.text_input("Color filter (e.g. black)")
        use_price = st.checkbox("Filter by price")
        min_p, max_p = (st.number_input("Min price", 0.0, value=0.0),
                        st.number_input("Max price", 0.0, value=5000.0)) if use_price else (None, None)

    up = st.file_uploader("Query image", type=["jpg", "jpeg", "png", "webp"])
    if up is not None:
        left, right = st.columns([1, 3])
        left.image(up, caption="Your query", use_container_width=True)
        data = {"top_k": top_k}
        if category: data["category"] = category
        if color: data["color"] = color
        if min_p is not None: data["min_price"], data["max_price"] = min_p, max_p
        try:
            r = requests.post(f"{API_URL}/search", files={"file": (up.name, up.getvalue(), up.type)}, data=data, timeout=60)
            r.raise_for_status()
            payload = r.json()
        except Exception as e:
            right.error(f"Search failed: {e}")
            return
        right.success(f"{payload['count']} results in {payload['latency_ms']} ms")
        cols = right.columns(4)
        for i, item in enumerate(payload["results"]):
            with cols[i % 4]:
                st.image(f"{API_URL}{item['image_url']}", use_container_width=True)
                st.caption(f"{item['article_type']} | {item['color']}\nscore {item['score']}")


def _running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


# ----------------------------------------------------------------------------
# 8. Command line
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Visual Product Search (single file)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="embed images, build index and metadata")
    b.add_argument("--images", default=IMAGES_DIR)
    b.add_argument("--csv", default="data/styles.csv")
    b.add_argument("--out", default=ARTIFACTS)
    b.set_defaults(fn=cmd_build)

    e = sub.add_parser("evaluate", help="Recall@K, Precision@K, mAP, latency")
    e.add_argument("--out", default=ARTIFACTS)
    e.add_argument("--k", type=int, default=10)
    e.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("search", help="search from the command line")
    s.add_argument("--out", default=ARTIFACTS)
    s.add_argument("--image", required=True)
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--category")
    s.add_argument("--color")
    s.set_defaults(fn=cmd_search)

    v = sub.add_parser("serve", help="run the FastAPI server")
    v.add_argument("--out", default=ARTIFACTS)
    v.add_argument("--images", default=IMAGES_DIR)
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(fn=cmd_serve)

    args = p.parse_args()
    args.fn(args)


if _running_in_streamlit():
    run_ui()
elif __name__ == "__main__":
    main()
