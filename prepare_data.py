"""
Download and preprocess Food.com Recipes & Interactions dataset
from Hugging Face mirror (hazemessam/food).

Produces lightweight, clean CSV files in data/:
- data/interactions_clean.csv (user_id, recipe_id, rating)
- data/recipes_clean.csv (recipe_id, name, minutes, n_ingredients, ingredients, tags, description)
"""

import ast
import os
import urllib.request
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)

INTERACTIONS_URL = "https://huggingface.co/datasets/hazemessam/food/resolve/main/RAW_interactions.csv"
RECIPES_URL = "https://huggingface.co/datasets/hazemessam/food/resolve/main/RAW_recipes.csv"

RAW_INTERACTIONS = os.path.join(RAW_DIR, "RAW_interactions.csv")
RAW_RECIPES = os.path.join(RAW_DIR, "RAW_recipes.csv")

CLEAN_INTERACTIONS = os.path.join(DATA_DIR, "interactions_clean.csv")
CLEAN_RECIPES = os.path.join(DATA_DIR, "recipes_clean.csv")


def download_file(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"[SKIP] Already downloaded: {dest}")
        return
    print(f"[DOWNLOAD] {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    size_mb = os.path.getsize(dest) / (1024 * 1024)
    print(f"[DONE] Saved {dest} ({size_mb:.1f} MB)")


def safe_join_list(val: str, limit: int = 8) -> str:
    try:
        items = ast.literal_eval(val)
        if isinstance(items, list):
            return ", ".join(str(x) for x in items[:limit])
    except Exception:
        pass
    return str(val)[:200]


def main() -> None:
    download_file(INTERACTIONS_URL, RAW_INTERACTIONS)
    download_file(RECIPES_URL, RAW_RECIPES)

    print("[LOAD] Reading RAW_interactions.csv (user_id, recipe_id, rating)...")
    inter = pd.read_csv(
        RAW_INTERACTIONS,
        usecols=["user_id", "recipe_id", "rating"],
        dtype={"user_id": "int64", "recipe_id": "int64", "rating": "float32"},
    )
    print(f"  Raw interactions: {len(inter):,}")

    # Food.com uses rating=0 when a user comments without giving stars; keep explicit ratings 1..5
    inter = inter[inter["rating"] >= 1].dropna().drop_duplicates(subset=["user_id", "recipe_id"])
    print(f"  Valid explicit ratings (1-5): {len(inter):,}")

    # Iterative k-core filtering to get a dense, high-quality subset for fast & accurate CF
    min_user_ratings = 25
    min_recipe_ratings = 25
    for _ in range(5):
        user_counts = inter["user_id"].value_counts()
        recipe_counts = inter["recipe_id"].value_counts()
        inter = inter[
            inter["user_id"].isin(user_counts[user_counts >= min_user_ratings].index)
            & inter["recipe_id"].isin(recipe_counts[recipe_counts >= min_recipe_ratings].index)
        ]

    # If still > 50,000 interactions, keep top 1,000 most active users for snappy CV & Colab execution
    if len(inter) > 50_000:
        top_users = inter["user_id"].value_counts().head(1000).index
        inter = inter[inter["user_id"].isin(top_users)]
        # Re-filter recipes with at least 10 ratings among these users
        rc = inter["recipe_id"].value_counts()
        inter = inter[inter["recipe_id"].isin(rc[rc >= 10].index)]

    inter = inter.reset_index(drop=True)
    n_users = inter["user_id"].nunique()
    n_recipes = inter["recipe_id"].nunique()
    sparsity = 1.0 - (len(inter) / (n_users * n_recipes))
    print(f"  Cleaned interactions: {len(inter):,}")
    print(f"  Unique users: {n_users:,} | Unique recipes: {n_recipes:,} | Sparsity: {sparsity:.2%}")

    print("[LOAD] Reading RAW_recipes.csv metadata for filtered recipes...")
    valid_recipe_ids = set(inter["recipe_id"].unique())
    recipes = pd.read_csv(
        RAW_RECIPES,
        usecols=["id", "name", "minutes", "n_ingredients", "ingredients", "tags", "description"],
    )
    recipes = recipes[recipes["id"].isin(valid_recipe_ids)].copy()
    recipes = recipes.rename(columns={"id": "recipe_id"})
    recipes["name"] = recipes["name"].fillna("Untitled Recipe").str.strip().str.title()
    recipes["ingredients_preview"] = recipes["ingredients"].apply(lambda x: safe_join_list(x, 8))
    recipes["tags_preview"] = recipes["tags"].apply(lambda x: safe_join_list(x, 6))
    recipes["description"] = recipes["description"].fillna("").astype(str).str.slice(0, 280)

    # Keep only interactions whose recipe exists in recipes_clean
    valid_ids_final = set(recipes["recipe_id"].unique())
    inter = inter[inter["recipe_id"].isin(valid_ids_final)].reset_index(drop=True)

    # Save cleaned files
    inter.to_csv(CLEAN_INTERACTIONS, index=False)
    recipes[
        ["recipe_id", "name", "minutes", "n_ingredients", "ingredients_preview", "tags_preview", "description"]
    ].to_csv(CLEAN_RECIPES, index=False)

    print(f"[SAVED] {CLEAN_INTERACTIONS} ({os.path.getsize(CLEAN_INTERACTIONS)/1024:.1f} KB)")
    print(f"[SAVED] {CLEAN_RECIPES} ({os.path.getsize(CLEAN_RECIPES)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
