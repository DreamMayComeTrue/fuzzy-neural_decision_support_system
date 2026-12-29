"""Loan eligibility screening prototype (report Section 4.5).

Run from the project root:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from models.predict import fis_inputs, predict_ann_score  # noqa: E402
from reasoning.explain import explain  # noqa: E402
from reasoning.fuzzy_engine import MF, VARS, evaluate  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]
BADGE = {"Approve": ("#1e7b45", "#e6f4ea", "✔"), "Manual Review": ("#8a5a00", "#fff4d6", "⚑"), "Reject": ("#b3261e", "#fde8e6", "✖")}

st.set_page_config(page_title="Loan Eligibility Screening", page_icon="⚖", layout="wide")

# ---------------- Applicant form (no gender, marital status or identity fields: data minimisation) ----------------
q = st.query_params
def qv(key, default):
    return type(default)(q.get(key, default))

with st.sidebar:
    st.header("Applicant details")
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=["0", "1", "2", "3+"].index(qv("dep", "1")))
    education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0 if qv("edu", "Graduate") == "Graduate" else 1)
    self_emp = st.selectbox("Self-employed", ["No", "Yes"], index=0 if qv("se", "No") == "No" else 1)
    area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"], index=["Urban", "Semiurban", "Rural"].index(qv("area", "Semiurban")))
    app_inc = st.number_input("Applicant monthly income", min_value=0, max_value=100000, value=qv("ai", 3500), step=100)
    co_inc = st.number_input("Co-applicant monthly income", min_value=0, max_value=100000, value=qv("ci", 1200), step=100)
    loan_amt = st.number_input("Loan amount (thousands)", min_value=1, max_value=1000, value=qv("la", 130), step=1)
    terms = [360, 300, 240, 180, 120, 84, 60, 36, 12]
    term = st.selectbox("Loan term (months)", terms, index=terms.index(qv("term", 360)) if qv("term", 360) in terms else 0)
    credit_opt = {"Meets guidelines": 1.0, "Does not meet guidelines": 0.0, "No record": None}
    credit_label = st.selectbox("Credit history", list(credit_opt), index=list(credit_opt).index(qv("ch", "Meets guidelines")))
    st.caption("Gender, marital status and identity details are not collected.")

errors = []
if app_inc + co_inc <= 0:
    errors.append("Total income must be greater than zero.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

applicant = {"Dependents": dependents, "Education": education, "Self_Employed": self_emp,
             "ApplicantIncome": app_inc, "CoapplicantIncome": co_inc, "LoanAmount": loan_amt,
             "Loan_Amount_Term": term, "Credit_History": credit_opt[credit_label] if credit_opt[credit_label] is not None else "Unknown",
             "Property_Area": area}

# ---------------- Perception + reasoning ----------------
ann = predict_ann_score(applicant)
fi = fis_inputs(applicant)
result = evaluate(ann, fi["income_pct"], fi["lti_pct"], fi["credit"])
hard = "Approve" if ann >= 0.5 else "Reject"

# ---------------- Header ----------------
st.title("Loan Eligibility Screening")
st.caption("Decision support for loan officers: an MLP scores the applicant, a Mamdani fuzzy system recommends and explains. The officer makes the final decision.")

c1, c2, c3 = st.columns([1, 1, 1.4])
c1.metric("ANN probability (MLP)", f"{ann:.2f}")
c2.metric("Eligibility score (fuzzy)", f"{result.eligibility:.0f} / 100")
fg, bg, icon = BADGE[result.recommendation]
c3.markdown(f"<div style='background:{bg};border:1px solid {fg};border-radius:10px;padding:14px 18px;margin-top:4px'>"
            f"<div style='font-size:0.85rem;color:#555'>Recommendation</div>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{fg}'>{icon} {result.recommendation}</div></div>",
            unsafe_allow_html=True)

if hard != result.recommendation:
    st.info(f"A hard 0.5 threshold on the ANN probability would **{hard.lower()}** this applicant. "
            f"The fuzzy layer recommends **{result.recommendation}** instead.")

left, right = st.columns([1, 1.25])
with left:
    st.subheader("Why")
    for line in explain(result):
        st.markdown(f"- {line}")
    with st.expander("All fired rules"):
        for r in result.fired_rules:
            st.markdown(f"`{r.rule_id}` {r.strength:.2f} - {r.text}")
    st.subheader("Readable inputs")
    st.markdown(
        f"- Total income: **{fi['total_income']:,.0f}** (percentile {fi['income_pct']:.0f})\n"
        f"- Loan-to-income ratio: **{fi['loan_to_income']:.1f}** (percentile {fi['lti_pct']:.0f})\n"
        f"- Credit history: **{credit_label}**")

# ---------------- Membership chart ----------------
def membership_figure(res):
    panels = [("ann", "ANN Score", res.inputs["ann"]), ("income", "Income (percentile)", res.inputs["income"]),
              ("lti", "Loan-to-Income (percentile)", res.inputs["lti"]), ("elig", "Eligibility (output)", res.eligibility)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for ax, (v, title, val) in zip(axes.flat, panels):
        x = VARS[v].universe
        if v == "elig":
            for lo, hi, shade in [(0, config.REVIEW_AT, "#f6f6f6"), (config.REVIEW_AT, config.APPROVE_AT, "#ececec"), (config.APPROVE_AT, 100, "#f6f6f6")]:
                ax.axvspan(lo, hi, color=shade, zorder=0)
            strength = {}
            for r in res.fired_rules:
                strength[r.consequent] = max(strength.get(r.consequent, 0), r.strength)
            agg = np.zeros_like(x, dtype=float)
            for i, t in enumerate(MF[v]):
                mf = VARS[v][t].mf
                ax.plot(x, mf, color=COLORS[i], lw=1, alpha=0.5)
                agg = np.maximum(agg, np.minimum(mf, strength.get(t, 0)))
            ax.fill_between(x, agg, color="#6b7a90", alpha=0.45, lw=0)
            for lo, hi, lab in [(0, config.REVIEW_AT, "Reject"), (config.REVIEW_AT, config.APPROVE_AT, "Review"), (config.APPROVE_AT, 100, "Approve")]:
                ax.text((lo + hi) / 2, 1.08, lab, ha="center", fontsize=7.5, color="#555555")
        else:
            for i, t in enumerate(MF[v]):
                mf = VARS[v][t].mf
                ax.plot(x, mf, color=COLORS[i], lw=2)
                ax.text(x[mf >= mf.max() - 1e-9].mean(), 1.08, t, ha="center", fontsize=7.5, color="#191919")
                deg = res.memberships[v][t]
                if deg > 0:
                    ax.plot([val], [deg], "o", color=COLORS[i], ms=6, zorder=5)
        ax.axvline(val, color="#191919", lw=1.4, ls="--")
        ax.set_title(f"{title}: {val:.2f}" if v == "ann" else f"{title}: {val:.0f}", fontsize=9, loc="left", pad=10)
        ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig

with right:
    st.subheader("Fuzzy membership")
    st.pyplot(membership_figure(result), clear_figure=True)

# ---------------- Officer decision ----------------
st.divider()
st.subheader("Officer decision")
d1, d2 = st.columns([1, 2])
decision = d1.radio("Decision", ["Accept recommendation", "Override"], horizontal=False, label_visibility="collapsed")
reason = d2.text_input("Reason (required for an override)", placeholder="e.g. verified salary slip shows higher income")
if st.button("Record decision", type="primary"):
    if decision == "Override" and not reason.strip():
        st.error("Please give a reason for the override.")
    else:
        # Only the recommendation, fired rules and reason would be logged; no applicant identifiers.
        st.success("Decision recorded.")
st.caption("Privacy: applicant inputs are not stored. A production log would keep only the recommendation, fired rules and override reason (PDPA 2010).")
