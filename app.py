"""
Streamlit User Interface for Recipe Recommender System (Co-Clustering Model-Based CF).
Features:
- Input User ID (manual entry or quick select active user)
- Displays Top-N recommended recipes with predicted ratings, cooking time, tags, and ingredients
- Displays user's past rated recipes for verification during presentation
- Displays 5-Fold Cross Validation evaluation results (RMSE, MAE, Precision@5, Recall@5)
- Interactive User Feedback (per-recipe relevance & overall satisfaction rating saved to CSV)
"""

from datetime import datetime
import json
import os
import pickle
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

INTERACTIONS_PATH = os.path.join(DATA_DIR, "interactions_clean.csv")
RECIPES_PATH = os.path.join(DATA_DIR, "recipes_clean.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, "coclustering_model.pkl")
METRICS_JSON_PATH = os.path.join(OUTPUT_DIR, "cv_results.json")
CHART_PATH = os.path.join(OUTPUT_DIR, "evaluation_chart.png")
FEEDBACK_PATH = os.path.join(OUTPUT_DIR, "user_feedback.csv")
FEEDBACK_COLS = [
    "timestamp",
    "user_id",
    "recipe_id",
    "recipe_name",
    "predicted_rating",
    "feedback_type",
    "relevance",
    "user_rating",
    "comment",
]

st.set_page_config(
    page_title="Recipe Recommender System (Co-Clustering)",
    page_icon=":material/restaurant_menu:",
    layout="wide",
)


@st.cache_resource
def load_assets():
    interactions = pd.read_csv(INTERACTIONS_PATH)
    recipes = pd.read_csv(RECIPES_PATH)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return interactions, recipes, model, metrics


def get_top_n_recommendations(user_id: int, interactions: pd.DataFrame, recipes: pd.DataFrame, model, top_n: int = 10):
    rated_recipes = set(interactions.loc[interactions["user_id"] == user_id, "recipe_id"].unique())
    all_recipe_ids = recipes["recipe_id"].unique()
    candidate_ids = [rid for rid in all_recipe_ids if rid not in rated_recipes]

    preds = []
    for rid in candidate_ids:
        est = model.predict(uid=user_id, iid=rid).est
        preds.append((rid, est))

    preds.sort(key=lambda x: x[1], reverse=True)
    top_df = pd.DataFrame(preds[:top_n], columns=["recipe_id", "predicted_rating"])
    top_df["predicted_rating"] = top_df["predicted_rating"].round(2)
    result = top_df.merge(recipes, on="recipe_id", how="left")
    return result


def load_feedback() -> pd.DataFrame:
    if os.path.exists(FEEDBACK_PATH):
        return pd.read_csv(FEEDBACK_PATH)
    return pd.DataFrame(columns=FEEDBACK_COLS)


def save_feedback(
    user_id: int,
    recipe_id,
    recipe_name: str,
    predicted_rating,
    feedback_type: str,
    relevance: str,
    user_rating: int,
    comment: str = "",
) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_fb = load_feedback()
    new_row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "user_id": user_id,
                "recipe_id": recipe_id,
                "recipe_name": recipe_name,
                "predicted_rating": predicted_rating,
                "feedback_type": feedback_type,
                "relevance": relevance,
                "user_rating": user_rating,
                "comment": comment.strip(),
            }
        ]
    )
    df_fb = pd.concat([df_fb, new_row], ignore_index=True)
    df_fb.to_csv(FEEDBACK_PATH, index=False)


def main():
    st.title(":material/restaurant_menu: Sistem Rekomendasi Resep Masakan")
    st.caption(
        "Model-Based Collaborative Filtering menggunakan **Co-Clustering** (Dataset: Food.com Recipes & Interactions)"
    )

    if not os.path.exists(MODEL_PATH):
        st.error("Model belum ditemukan. Jalankan `python prepare_data.py` lalu `python evaluate.py` terlebih dahulu.")
        st.stop()

    interactions, recipes, model, metrics = load_assets()
    active_users = interactions["user_id"].value_counts().index.tolist()

    tab_rec, tab_eval, tab_fb = st.tabs(
        [
            ":material/search: Rekomendasi Resep",
            ":material/analytics: Hasil Pengujian (5-Fold CV)",
            ":material/rate_review: Rekap Feedback User",
        ]
    )

    with tab_rec:
        st.sidebar.header("Pengaturan Active User")
        input_mode = st.sidebar.radio("Cara memilih User ID:", ["Pilih dari Daftar Active User", "Input User ID Manual"])

        if input_mode == "Pilih dari Daftar Active User":
            selected_user = st.sidebar.selectbox(
                "Pilih Active User ID:",
                options=active_users[:100],
                help="Diurutkan dari user yang paling banyak memberi rating",
            )
        else:
            raw_uid = st.sidebar.text_input("Masukkan User ID:", value=str(active_users[0]))
            try:
                selected_user = int(raw_uid.strip())
            except ValueError:
                st.warning("User ID harus berupa angka bulat.")
                st.stop()

        top_n = st.sidebar.slider("Jumlah Rekomendasi (Top-N):", min_value=5, max_value=20, value=10)

        user_exists = selected_user in set(active_users)
        user_history = interactions[interactions["user_id"] == selected_user].merge(recipes, on="recipe_id", how="left")

        col1, col2, col3 = st.columns(3)
        col1.metric("Active User ID", str(selected_user))
        col2.metric("Jumlah Resep yang Pernah Dirating", len(user_history))
        col3.metric(
            "Rata-rata Rating User",
            f"{user_history['rating'].mean():.2f}" if len(user_history) > 0 else "Cold-Start User",
        )

        if not user_exists:
            st.info(
                "User ID ini belum ada di data training (*cold-start user*). "
                "Co-Clustering tetap dapat memberikan prediksi menggunakan rata-rata global & cluster item."
            )

        st.subheader(f":material/recommend: Top-{top_n} Resep yang Direkomendasikan untuk User `{selected_user}`")
        recs = get_top_n_recommendations(selected_user, interactions, recipes, model, top_n=top_n)

        for idx, row in recs.iterrows():
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{idx + 1}. {row['name']}** (`recipe_id: {row['recipe_id']}`)")
                    st.caption(
                        f":material/schedule: {int(row['minutes'])} menit  |  :material/grocery: {int(row['n_ingredients'])} bahan  |  :material/sell: {row['tags_preview']}"
                    )
                    st.write(f"**Bahan utama:** {row['ingredients_preview']}")
                with c2:
                    st.metric("Prediksi Rating", f"{row['predicted_rating']:.2f} / 5.00")
                    b1, b2 = st.columns(2)
                    if b1.button(
                        "Sesuai",
                        icon=":material/thumb_up:",
                        key=f"like_{selected_user}_{row['recipe_id']}",
                        use_container_width=True,
                    ):
                        save_feedback(
                            user_id=selected_user,
                            recipe_id=int(row["recipe_id"]),
                            recipe_name=str(row["name"]),
                            predicted_rating=float(row["predicted_rating"]),
                            feedback_type="Per-Resep",
                            relevance="Sesuai",
                            user_rating=5,
                        )
                        st.toast(f"Feedback tersimpan: '{row['name']}' dinilai Sesuai", icon=":material/thumb_up:")
                    if b2.button(
                        "Kurang",
                        icon=":material/thumb_down:",
                        key=f"dislike_{selected_user}_{row['recipe_id']}",
                        use_container_width=True,
                    ):
                        save_feedback(
                            user_id=selected_user,
                            recipe_id=int(row["recipe_id"]),
                            recipe_name=str(row["name"]),
                            predicted_rating=float(row["predicted_rating"]),
                            feedback_type="Per-Resep",
                            relevance="Kurang Sesuai",
                            user_rating=2,
                        )
                        st.toast(
                            f"Feedback tersimpan: '{row['name']}' dinilai Kurang Sesuai",
                            icon=":material/thumb_down:",
                        )

        st.divider()
        st.subheader(":material/feedback: Berikan Feedback Keseluruhan Rekomendasi")
        with st.form(key=f"overall_feedback_form_{selected_user}", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            overall_rating = fc1.slider(
                "Seberapa sesuai daftar rekomendasi ini dengan selera Anda? (1–5)",
                min_value=1,
                max_value=5,
                value=4,
            )
            overall_rel = fc2.radio(
                "Penilaian Kesesuaian:",
                options=["Sesuai", "Kurang Sesuai"],
                horizontal=True,
            )
            overall_comment = st.text_input(
                "Komentar / Saran (opsional):",
                placeholder="Contoh: Resep dessert-nya cocok dengan selera saya!",
            )
            submitted = st.form_submit_button("Kirim Feedback")
            if submitted:
                save_feedback(
                    user_id=selected_user,
                    recipe_id="-",
                    recipe_name=f"Daftar Top-{top_n} Rekomendasi",
                    predicted_rating=round(float(recs["predicted_rating"].mean()), 2),
                    feedback_type="Keseluruhan",
                    relevance=overall_rel,
                    user_rating=int(overall_rating),
                    comment=overall_comment,
                )
                st.success("Terima kasih! Feedback Anda berhasil disimpan dan tercatat di tab Rekap Feedback User.")

        if len(user_history) > 0:
            with st.expander(f":material/history: Lihat Riwayat Rating User {selected_user} (Top 10 Rating Tertinggi)"):
                hist_view = (
                    user_history.sort_values("rating", ascending=False)[
                        ["recipe_id", "name", "rating", "minutes", "tags_preview"]
                    ]
                    .head(10)
                    .rename(
                        columns={
                            "recipe_id": "Recipe ID",
                            "name": "Nama Resep",
                            "rating": "Rating Asli",
                            "minutes": "Waktu (Menit)",
                            "tags_preview": "Tags",
                        }
                    )
                )
                st.dataframe(hist_view, use_container_width=True, hide_index=True)

    with tab_eval:
        st.subheader(":material/analytics: Evaluasi Model Co-Clustering (5-Fold Cross Validation)")
        best = metrics["best_config"]
        stats = metrics["dataset_stats"]

        st.write(
            f"**Dataset:** {stats['n_interactions']:,} interaksi | "
            f"{stats['n_users']:,} users | {stats['n_recipes']:,} resep | "
            f"**Konfigurasi Terbaik:** `n_cltr_u={best['n_cltr_u']}`, `n_cltr_i={best['n_cltr_i']}`"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RMSE (Mean)", f"{best['rmse_mean']:.4f}", f"± {best['rmse_std']:.4f}", delta_color="off")
        m2.metric("MAE (Mean)", f"{best['mae_mean']:.4f}", f"± {best['mae_std']:.4f}", delta_color="off")
        m3.metric("Precision@5", f"{best['precision@5_mean']:.4f}", f"± {best['precision@5_std']:.4f}", delta_color="off")
        m4.metric("Recall@5", f"{best['recall@5_mean']:.4f}", f"± {best['recall@5_std']:.4f}", delta_color="off")

        if os.path.exists(CHART_PATH):
            st.image(CHART_PATH, caption="Grafik Evaluasi 5-Fold Cross Validation (Co-Clustering)", use_container_width=True)

        st.markdown("#### Detail Hasil per Fold (Model Terbaik)")
        st.dataframe(pd.DataFrame(best["folds"]), use_container_width=True, hide_index=True)

        st.markdown("#### Perbandingan Konfigurasi Jumlah Cluster")
        comp_rows = [
            {
                "User Clusters": s["n_cltr_u"],
                "Item Clusters": s["n_cltr_i"],
                "RMSE": round(s["rmse_mean"], 4),
                "MAE": round(s["mae_mean"], 4),
                "Precision@5": round(s["precision@5_mean"], 4),
                "Recall@5": round(s["recall@5_mean"], 4),
            }
            for s in metrics["all_configs"]
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    with tab_fb:
        st.subheader(":material/rate_review: Rekap Feedback Pengguna terhadap Rekomendasi")
        df_fb = load_feedback()
        if df_fb.empty:
            st.info(
                "Belum ada feedback yang masuk. Berikan penilaian pada tab **Rekomendasi Resep** "
                "(klik tombol Sesuai/Kurang pada resep atau isi Form Feedback Keseluruhan)."
            )
        else:
            total_fb = len(df_fb)
            pct_relevant = (df_fb["relevance"] == "Sesuai").mean() * 100
            avg_user_rating = df_fb["user_rating"].mean()

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Feedback Masuk", str(total_fb))
            k2.metric("Tingkat Kesesuaian (Sesuai)", f"{pct_relevant:.1f}%")
            k3.metric("Rata-rata Rating Kepuasan", f"{avg_user_rating:.2f} / 5.00")

            st.dataframe(df_fb.iloc[::-1], use_container_width=True, hide_index=True)
            st.download_button(
                "Download Data Feedback (CSV)",
                icon=":material/download:",
                data=df_fb.to_csv(index=False).encode("utf-8"),
                file_name="user_feedback.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
