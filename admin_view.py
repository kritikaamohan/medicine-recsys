"""Admin console for MediGuide: overview, analytics, dataset explorer, user management.

Everything shown here is aggregated or reference data. Passwords and individual
health details are never displayed.
"""
import altair as alt
import pandas as pd
import streamlit as st

import db

# Figures from the data-preparation notebook (the raw files are not deployed).
RAW_ROWS = 4920
UNIQUE_ROWS = 304
REVIEWS_MAPPED = 7701


def nice(s):
    return s.replace("_", " ")


def _kpi(col, label, value, help_text=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_text)


def _accuracy(stress, kept, column):
    row = stress[(stress["symptoms_kept"] - kept).abs() < 1e-9]
    return f"{row[column].iloc[0] * 100:.1f}%" if len(row) else "n/a"


def render(model, rank, desc, prec, profiles, stress, user, admins):
    st.subheader("🛠️ Admin console")
    st.caption("Aggregated numbers and reference data only. Passwords and individual health "
               "details are never shown.")
    t_over, t_an, t_data, t_users = st.tabs(
        ["Overview", "Analytics", "Dataset explorer", "User management"])
    usage = db.stats()

    # ---------------------------------------------------------------- overview
    with t_over:
        st.markdown("#### Key figures")
        c = st.columns(4)
        _kpi(c[0], "Training rows (raw)", f"{RAW_ROWS:,}", "Rows in Training.csv")
        _kpi(c[1], "Unique rows", f"{UNIQUE_ROWS:,}",
             "After removing exact duplicates, which is what the model really learns from")
        _kpi(c[2], "Symptoms (features)", model.n_features_in_)
        _kpi(c[3], "Conditions", len(model.classes_))
        c = st.columns(4)
        _kpi(c[0], "Reviews mapped", f"{REVIEWS_MAPPED:,}", "Drugs.com reviews linked to conditions")
        _kpi(c[1], "Conditions with medicines", rank["disease"].nunique(),
             "Conditions that have enough patient reviews to rank medicines")
        _kpi(c[2], "Registered users", usage["users"])
        _kpi(c[3], "Saved checks", usage["checks"], "Signed-in users only; guest checks are not stored")

        st.markdown("#### Model accuracy (5-fold cross-validation)")
        c = st.columns(3)
        _kpi(c[0], "All symptoms given", _accuracy(stress, 1.0, "top1"),
             "Top-1 accuracy. Very high because the dataset is synthetic and easy.")
        _kpi(c[1], "Half the symptoms", _accuracy(stress, 0.5, "top1"), "Top-1 accuracy")
        _kpi(c[2], "30% of the symptoms", _accuracy(stress, 0.3, "top1"), "Top-1 accuracy")
        st.info("The 100% result on complete symptom lists is not a real-world claim: the raw "
                f"file has {RAW_ROWS:,} rows but only {UNIQUE_ROWS} are unique, and each "
                "condition has its own small symptom set. The drop with fewer symptoms is the "
                "honest measure. See the Analytics tab.")

        with st.expander("Model details"):
            st.write(f"- **Algorithm:** {type(model).__name__}\n"
                     f"- **Trees:** {getattr(model, 'n_estimators', 'n/a')}\n"
                     f"- **Input features:** {model.n_features_in_} binary symptoms\n"
                     f"- **Output classes:** {len(model.classes_)} conditions\n"
                     "- **Training data:** the unique rows only, so no duplicate leaks")

    # ---------------------------------------------------------------- analytics
    with t_an:
        st.markdown("#### Accuracy when the user gives fewer symptoms")
        long = stress.melt(id_vars="symptoms_kept", value_vars=["top1", "top3"],
                           var_name="Metric", value_name="Accuracy")
        long["Metric"] = long["Metric"].map({"top1": "Top-1", "top3": "Top-3"})
        long["Symptoms given (%)"] = long["symptoms_kept"] * 100
        chart = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("Symptoms given (%):Q", scale=alt.Scale(domain=[25, 100])),
            y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color="Metric:N", tooltip=["Metric", "Symptoms given (%)",
                                       alt.Tooltip("Accuracy:Q", format=".1%")])
        st.altair_chart(chart, width="stretch")
        st.caption("Top-3 stays high because the app shows three candidate conditions.")

        st.markdown("#### Medicine data by condition")
        per = rank.groupby("disease").agg(Reviews=("n_reviews", "sum"),
                                          Medicines=("drugName", "count")).sort_values("Reviews")
        st.bar_chart(per[["Reviews"]])
        st.caption("Number of patient reviews behind each condition's medicine ranking.")

        st.markdown("#### App usage (signed-in users)")
        if usage["checks"]:
            a, b = st.columns(2)
            a.markdown("**Saved checks per day**")
            a.bar_chart(pd.Series(usage["checks_per_day"]).sort_index())
            b.markdown("**New accounts per day**")
            b.bar_chart(pd.Series(usage["signups_per_day"]).sort_index())
            st.markdown("**Most common top results**")
            st.bar_chart(pd.DataFrame(usage["top_conditions"],
                                      columns=["Condition", "Checks"]).set_index("Condition"))
            st.markdown("**Most selected symptoms**")
            st.bar_chart(pd.DataFrame([(nice(k), v) for k, v in usage["top_symptoms"]],
                                      columns=["Symptom", "Times selected"]).set_index("Symptom"))
            st.caption(f"Average {usage['avg_symptoms']} symptoms per check; "
                       f"{usage['red_flag_checks']} check(s) contained a red-flag symptom.")
        else:
            st.info("No saved checks yet. Usage charts appear once signed-in users run checks.")

    # ---------------------------------------------------------------- dataset explorer
    with t_data:
        st.caption("Reference data deployed with the app. The raw training file is kept off "
                   "GitHub, so it is not browsable here.")
        which = st.selectbox("Dataset", ["Medicine rankings", "Condition symptom profiles",
                                         "Condition descriptions and precautions"])
        if which == "Medicine rankings":
            cond = st.selectbox("Condition", ["All"] + sorted(rank["disease"].unique()))
            view = rank if cond == "All" else rank[rank["disease"] == cond]
            view = view[["disease", "drugName", "n_reviews", "mean_rating", "score", "rank"]]
            view = view.sort_values(["disease", "rank"]).round(2)
        elif which == "Condition symptom profiles":
            view = pd.DataFrame([{"Condition": k, "Symptom count": len(v),
                                  "Typical symptoms": ", ".join(nice(s) for s in v)}
                                 for k, v in sorted(profiles.items())])
        else:
            precs = prec.iloc[:, 2:6].apply(
                lambda r: "; ".join(str(x) for x in r.dropna()), axis=1)
            view = desc.merge(pd.DataFrame({"Disease": prec["Disease"], "Precautions": precs}),
                              on="Disease", how="left")
        q = st.text_input("Search", placeholder="Type to filter rows")
        if q:
            mask = view.astype(str).apply(lambda col: col.str.contains(q, case=False)).any(axis=1)
            view = view[mask]
        st.caption(f"{len(view):,} rows")
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("⬇️ Download this view (CSV)", view.to_csv(index=False),
                           file_name="mediguide_data_view.csv", mime="text/csv")

    # ---------------------------------------------------------------- user management
    with t_users:
        users = db.list_users()
        admin_set = {a.lower() for a in admins}
        table = pd.DataFrame([{"Username": u["username"],
                               "Role": "Admin" if u["username"].lower() in admin_set else "User",
                               "Joined": u["created_at"].replace("T", " "),
                               "Saved checks": u["n_checks"]} for u in users])
        st.markdown(f"#### Registered accounts ({len(users)})")
        if table.empty:
            st.info("No accounts yet.")
        else:
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("⬇️ Export user list (CSV)", table.to_csv(index=False),
                               file_name="mediguide_users.csv", mime="text/csv")

        removable = [u for u in users
                     if u["username"].lower() not in admin_set and u["id"] != user["id"]]
        st.markdown("#### Remove an account")
        if not removable:
            st.caption("No regular accounts to remove.")
        else:
            pick = st.selectbox("Account", removable, format_func=lambda u: u["username"])
            st.warning("This permanently deletes the account and all of its saved checks.")
            sure = st.checkbox(f"Yes, delete **{pick['username']}**")
            if st.button("Delete account", disabled=not sure):
                db.delete_user(pick["id"])
                st.success(f"Deleted {pick['username']}.")
                st.rerun()
