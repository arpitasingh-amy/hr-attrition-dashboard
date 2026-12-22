import sqlite3
import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="HR Attrition Analytics", layout="wide")

# 1. Data cleaning
df = pd.read_csv("hr_data.csv")
df = df.drop(columns=["EmployeeCount", "Over18", "StandardHours"])
df["Left"] = (df["Attrition"] == "Yes").astype(int)

st.title("HR Attrition Analytics & Prediction")
st.caption("IBM's fictional HR dataset, for learning purposes")

# 2. Filter and KPIs
depts = st.multiselect("Department", sorted(df["Department"].unique()),
                       default=sorted(df["Department"].unique()))
data = df[df["Department"].isin(depts)]
if data.empty:
    st.warning("Select at least one department.")
    st.stop()

a, b, c = st.columns(3)
a.metric("Employees", len(data))
b.metric("Employees who left", int(data["Left"].sum()))
c.metric("Attrition rate", f"{data['Left'].mean():.1%}")

# 3. SQL analysis
st.header("SQL analysis")
db = sqlite3.connect(":memory:")
data.to_sql("employees", db, index=False)

for col in ["Department", "OverTime", "JobRole", "BusinessTravel"]:
    query = f"""SELECT {col},
       COUNT(*) AS employees,
       ROUND(AVG(Left) * 100, 1) AS attrition_pct
FROM employees
GROUP BY {col}
ORDER BY attrition_pct DESC"""
    query = query.replace("AVG(Left)", 'AVG("Left")')
    result = pd.read_sql(query, db)
    st.subheader(f"Attrition by {col}")
    st.bar_chart(result, x=col, y="attrition_pct")
    with st.expander("See SQL query and table"):
        st.code(query, language="sql")
        st.dataframe(result, hide_index=True)

# 4. Prediction model (age, gender, marital status are deliberately not used)
st.header("Attrition risk prediction")
numbers = ["MonthlyIncome", "YearsAtCompany", "JobSatisfaction",
           "WorkLifeBalance", "DistanceFromHome"]
texts = ["OverTime", "BusinessTravel", "JobRole"]
X, y = df[numbers + texts], df["Left"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
model = make_pipeline(
    make_column_transformer((StandardScaler(), numbers),
                            (OneHotEncoder(handle_unknown="ignore"), texts)),
    LogisticRegression(class_weight="balanced", max_iter=1000))
model.fit(X_train, y_train)
pred = model.predict(X_test)
score = model.predict_proba(X_test)[:, 1]

a, b, c = st.columns(3)
a.metric("ROC AUC", f"{roc_auc_score(y_test, score):.2f}")
b.metric("Recall", f"{recall_score(y_test, pred):.0%}")
c.metric("Precision", f"{precision_score(y_test, pred):.0%}")

st.subheader("Try an employee profile")
row = {
    "MonthlyIncome": st.slider("Monthly income", 1000, 20000, 5000, 500),
    "YearsAtCompany": st.slider("Years at company", 0, 40, 3),
    "JobSatisfaction": st.slider("Job satisfaction (1 to 4)", 1, 4, 3),
    "WorkLifeBalance": st.slider("Work life balance (1 to 4)", 1, 4, 3),
    "DistanceFromHome": st.slider("Distance from home", 1, 29, 7),
}
for col in texts:
    row[col] = st.selectbox(col, sorted(df[col].unique()))
risk = model.predict_proba(pd.DataFrame([row]))[0, 1]
st.metric("Risk score (0 to 100)", round(risk * 100))
st.caption("A relative score, not the exact chance of leaving.")

# 5. Recommendations
st.header("Recommendations")
st.markdown("""
- Review overtime and balance workload in teams where it is frequent.
- Run stay interviews in the job roles with the highest attrition.
- Check travel policy for employees who travel frequently.
""")
