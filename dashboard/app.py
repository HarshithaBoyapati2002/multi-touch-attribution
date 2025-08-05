import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Multi-Touch Attribution", layout="wide")

st.title("📊 Multi-Touch Attribution Dashboard")

data_dir = Path("../data")
st.sidebar.header("Data Files")
markov_p = data_dir / "attribution_markov.csv"
shapley_p = data_dir / "attribution_shapley.csv"
compare_p = data_dir / "attribution_comparison.csv"
preds_p = data_dir / "ml_predictions.csv"

def load_csv(p: Path):
    return pd.read_csv(p) if p.exists() else None

markov_df = load_csv(markov_p)
shapley_df = load_csv(shapley_p)
comp_df = load_csv(compare_p)
pred_df = load_csv(preds_p)

with st.expander("About"):
    st.markdown("""
This app visualizes results from three approaches:
- **Markov (Removal Effect)** — simulated channel removal impact.
- **Shapley** — fair credit via marginal contribution across permutations.
- **ML Propensity** — model-based channel signal, aggregated from features.

Use the tabs below to explore each view.
""")

tabs = st.tabs(["Comparison", "Markov", "Shapley", "ML Predictions"])

with tabs[0]:
    st.subheader("Method Comparison")
    if comp_df is not None and not comp_df.empty:
        st.dataframe(comp_df, use_container_width=True)
        metric_cols = [c for c in comp_df.columns if c.endswith("_percent")]
        chart_df = comp_df.melt(id_vars="channel", value_vars=metric_cols,
                                var_name="method", value_name="percent")
        st.bar_chart(chart_df, x="channel", y="percent", color="method")
    else:
        st.info("Run the pipelines to generate comparison data (attribution_comparison.csv).")

with tabs[1]:
    st.subheader("Markov Removal Effect")
    if markov_df is not None and not markov_df.empty:
        st.dataframe(markov_df.sort_values("removal_effect_percent", ascending=False),
                     use_container_width=True)
        st.bar_chart(markov_df, x="channel", y="removal_effect_percent")
    else:
        st.info("No markov output found.")

with tabs[2]:
    st.subheader("Shapley Attribution")
    if shapley_df is not None and not shapley_df.empty:
        st.dataframe(shapley_df, use_container_width=True)
        st.bar_chart(shapley_df, x="channel", y="shapley_value")
    else:
        st.info("No shapley output found.")

with tabs[3]:
    st.subheader("ML Predictions (Test Set)")
    if pred_df is not None and not pred_df.empty:
        st.dataframe(pred_df.sort_values("predicted_prob", ascending=False).head(100),
                     use_container_width=True)
        st.line_chart(pred_df.sort_values("predicted_prob")["predicted_prob"].reset_index(drop=True))
    else:
        st.info("No ML predictions found. Train the model first.")
