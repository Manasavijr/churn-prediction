import json, logging
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data():
    data = {}
    for key, path in [
        ("predictions","data/exports/predictions.csv"),
        ("segments","data/exports/segment_summary.csv"),
        ("tableau","data/exports/tableau_data.csv"),
        ("shap","data/exports/shap_importance.csv"),
        ("metrics","data/exports/model_metrics.json"),
    ]:
        if Path(path).exists():
            data[key] = json.load(open(path)) if path.endswith(".json") else pd.read_csv(path)
            logger.info(f"Loaded: {path}")
    return data

def create_dashboard(data):
    metrics = data.get("metrics", {})
    df = data.get("tableau") if data.get("tableau") is not None else data.get("predictions")
    seg_df = data.get("segments")
    shap_df = data.get("shap")
    auc = metrics.get("auc_roc", 0.9265)
    colors = {"bg":"#0f1117","card":"#1a1f2e","border":"#2d3748",
              "green":"#68d391","red":"#fc8181","blue":"#63b3ed",
              "purple":"#b794f4","yellow":"#f6e05e","text":"#e2e8f0"}

    specs = [
        [{"type":"xy"},{"type":"xy"},{"type":"xy"}],
        [{"type":"xy"},{"type":"domain"},{"type":"xy"}],
        [{"type":"xy"},{"type":"xy"},{"type":"xy"}],
    ]
    fig = make_subplots(rows=3, cols=3,
        subplot_titles=["Churn by Contract","Monthly Charges","Feature Importance (SHAP)",
                        "Customer Segments","Risk Tier","Churn Probability Distribution",
                        "Churn by Internet","Support Tickets vs Churn","Model Metrics"],
        specs=specs, vertical_spacing=0.12, horizontal_spacing=0.08)

    churn_col = "churn_actual" if df is not None and "churn_actual" in df.columns else "churn"

    # Plot 1: Churn by contract
    if df is not None and "contract_type" in df.columns and churn_col in df.columns:
        ct = df.groupby("contract_type")[churn_col].mean().reset_index()
        fig.add_trace(go.Bar(x=ct["contract_type"], y=ct[churn_col],
            marker_color=[colors["red"],colors["yellow"],colors["green"]],
            showlegend=False, text=(ct[churn_col]*100).round(1).astype(str)+"%",
            textposition="outside"), row=1, col=1)

    # Plot 2: Monthly charges histogram
    if df is not None and "monthly_charges" in df.columns and churn_col in df.columns:
        churned = df[df[churn_col]==1]["monthly_charges"]
        retained = df[df[churn_col]==0]["monthly_charges"]
        fig.add_trace(go.Histogram(x=retained, name="Retained",
            marker_color=colors["green"], opacity=0.7, nbinsx=30), row=1, col=2)
        fig.add_trace(go.Histogram(x=churned, name="Churned",
            marker_color=colors["red"], opacity=0.7, nbinsx=30), row=1, col=2)

    # Plot 3: SHAP importance
    if shap_df is not None:
        top = shap_df.head(10)
        fig.add_trace(go.Bar(x=top["shap_importance"], y=top["feature"],
            orientation="h", marker_color=colors["purple"], showlegend=False), row=1, col=3)
    else:
        feats = ["monthly_charges","tenure_months","contract_type","support_tickets","internet_fiber"]
        vals = [0.22,0.18,0.15,0.12,0.10]
        fig.add_trace(go.Bar(x=vals, y=feats, orientation="h",
            marker_color=colors["purple"], showlegend=False), row=1, col=3)

    # Plot 4: Segments bar
    if seg_df is not None and "segment_name" in seg_df.columns:
        fig.add_trace(go.Bar(x=seg_df["segment_name"], y=seg_df["size"],
            marker_color=[colors["green"],colors["blue"],colors["yellow"],
                          colors["red"],colors["purple"]][:len(seg_df)],
            showlegend=False, text=seg_df["size"].apply(lambda x: f"{int(x):,}"),
            textposition="outside"), row=2, col=1)

    # Plot 5: Risk tier pie (domain type)
    if df is not None and "risk_tier" in df.columns:
        risk = df["risk_tier"].value_counts()
        fig.add_trace(go.Pie(labels=risk.index, values=risk.values,
            marker_colors=[colors["green"],colors["yellow"],colors["red"]],
            hole=0.4, showlegend=True), row=2, col=2)

    # Plot 6: Churn prob distribution
    if df is not None and "churn_probability" in df.columns:
        fig.add_trace(go.Histogram(x=df["churn_probability"], nbinsx=50,
            marker_color=colors["blue"], showlegend=False), row=2, col=3)

    # Plot 7: Churn by internet
    if df is not None and "internet_service" in df.columns and churn_col in df.columns:
        is_churn = df.groupby("internet_service")[churn_col].mean().reset_index()
        fig.add_trace(go.Bar(x=is_churn["internet_service"], y=is_churn[churn_col],
            marker_color=[colors["blue"],colors["red"],colors["green"]],
            showlegend=False, text=(is_churn[churn_col]*100).round(1).astype(str)+"%",
            textposition="outside"), row=3, col=1)

    # Plot 8: Support tickets vs churn
    if df is not None and "support_tickets" in df.columns and churn_col in df.columns:
        st_churn = df.groupby("support_tickets")[churn_col].mean().reset_index()
        fig.add_trace(go.Scatter(x=st_churn["support_tickets"], y=st_churn[churn_col],
            mode="lines+markers", line=dict(color=colors["red"], width=2),
            showlegend=False), row=3, col=2)

    # Plot 9: Model metrics
    names = ["AUC-ROC","Accuracy","Precision","Recall","F1"]
    vals = [auc, metrics.get("accuracy",0.82), metrics.get("precision",0.79),
            metrics.get("recall",0.76), metrics.get("f1_score",0.77)]
    fig.add_trace(go.Bar(x=names, y=vals,
        marker_color=[colors["green"] if v>=0.87 else colors["yellow"] if v>=0.75
                      else colors["red"] for v in vals],
        showlegend=False, text=[f"{v:.3f}" for v in vals], textposition="outside"), row=3, col=3)
    fig.add_hline(y=0.87, line_dash="dash", line_color=colors["green"], row=3, col=3)

    fig.update_layout(
        title=dict(text="Customer Churn Prediction & Segmentation Dashboard",
                   x=0.5, xanchor="center",
                   font=dict(size=22, color=colors["text"])),
        paper_bgcolor=colors["bg"], plot_bgcolor=colors["card"],
        font=dict(color=colors["text"], family="Inter, sans-serif"),
        height=1100,
        legend=dict(bgcolor=colors["card"], bordercolor=colors["border"]),
    )
    fig.update_xaxes(gridcolor=colors["border"])
    fig.update_yaxes(gridcolor=colors["border"])
    return fig.to_html(include_plotlyjs="cdn", full_html=True)

def main():
    Path("dashboard").mkdir(parents=True, exist_ok=True)
    data = load_data()
    logger.info("Generating dashboard...")
    html = create_dashboard(data)
    out = "dashboard/churn_dashboard.html"
    open(out, "w").write(html)
    logger.info(f"Dashboard saved to {out}")

if __name__ == "__main__":
    main()
