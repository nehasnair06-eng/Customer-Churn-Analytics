
import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(
    page_title="Customer Churn Analysis",
    layout="wide"
)

# Simple styling
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #1f2937;
        font-size: 28px !important;
        font-weight: 600 !important;
    }

    h2, h3 {
        color: #263445;
        font-weight: 600 !important;
    }

    [data-testid="stMetric"] {
        background-color: #f5f7fa;
        padding: 15px;
        border-radius: 6px;
        border: 1px solid #e5e7eb;
    }

    [data-testid="stMetricLabel"] {
        color: #64748b;
    }

    [data-testid="stMetricValue"] {
        color: #1e293b;
    }

    section[data-testid="stSidebar"] {
        background-color: #f7f8fa;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #263f5c;
        color: white;
        border-radius: 5px;
        border: none;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #345778;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# Load files
@st.cache_data
def load_data():
    return pd.read_csv("outputs/cleaned_data.csv")


@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.pkl")


df = load_data()
model = load_model()

metrics = pd.read_csv("outputs/model_metrics.csv")
importance = pd.read_csv("outputs/feature_importance.csv")


# Sidebar
st.sidebar.title("Bank Analytics")
st.sidebar.caption("Customer analysis")

st.sidebar.subheader("Filters")

country = st.sidebar.selectbox(
    "Country",
    ["All"] + sorted(df["Geography"].dropna().unique().tolist())
)

gender = st.sidebar.selectbox(
    "Gender",
    ["All"] + sorted(df["Gender"].dropna().unique().tolist())
)

age_group = st.sidebar.selectbox(
    "Age group",
    ["All"] + sorted(df["AgeGroup"].dropna().astype(str).unique().tolist())
)

activity = st.sidebar.selectbox(
    "Membership",
    ["All", "Active", "Inactive"]
)


# Apply filters
filtered_df = df.copy()

if country != "All":
    filtered_df = filtered_df[
        filtered_df["Geography"] == country
    ]

if gender != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == gender
    ]

if age_group != "All":
    filtered_df = filtered_df[
        filtered_df["AgeGroup"].astype(str) == age_group
    ]

if activity == "Active":
    filtered_df = filtered_df[
        filtered_df["IsActiveMember"] == 1
    ]
elif activity == "Inactive":
    filtered_df = filtered_df[
        filtered_df["IsActiveMember"] == 0
    ]


# Main heading
st.title("Customer Churn Analysis")
st.caption("Customer Segmentation and Churn Pattern Analytics")

st.write(
    "This dashboard provides an overview of customer behaviour, "
    "churn patterns and model predictions."
)


# Overview
st.subheader("Overview")

total = len(filtered_df)
churned = int(filtered_df["Exited"].sum())

churn_rate = (
    filtered_df["Exited"].mean() * 100
    if total > 0 else 0
)

avg_balance = (
    filtered_df["Balance"].mean()
    if total > 0 else 0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total customers", f"{total:,}")
c2.metric("Customers left", f"{churned:,}")
c3.metric("Churn rate", f"{churn_rate:.2f}%")
c4.metric("Average balance", f"{avg_balance:,.2f}")


st.divider()


# Churn analysis
st.subheader("Customer Analysis")

left, right = st.columns(2)

with left:
    st.write("Churn by country")

    country_data = (
        filtered_df.groupby("Geography")["Exited"]
        .mean().mul(100).reset_index()
    )

    country_data.columns = ["Country", "Churn rate"]

    st.bar_chart(
        country_data.set_index("Country")
    )


with right:
    st.write("Churn by age group")

    age_data = (
        filtered_df.groupby("AgeGroup", observed=True)["Exited"]
        .mean().mul(100).reset_index()
    )

    age_data.columns = ["Age group", "Churn rate"]

    st.bar_chart(
        age_data.set_index("Age group")
    )


left, right = st.columns(2)

with left:
    st.write("Churn by gender")

    gender_data = (
        filtered_df.groupby("Gender")["Exited"]
        .mean().mul(100).reset_index()
    )

    gender_data.columns = ["Gender", "Churn rate"]

    st.bar_chart(
        gender_data.set_index("Gender")
    )


with right:
    st.write("Churn by membership")

    activity_data = (
        filtered_df.groupby("IsActiveMember")["Exited"]
        .mean().mul(100).reset_index()
    )

    activity_data["Membership"] = activity_data[
        "IsActiveMember"
    ].map({0: "Inactive", 1: "Active"})

    activity_data = activity_data[
        ["Membership", "Exited"]
    ]

    activity_data.columns = ["Membership", "Churn rate"]

    st.bar_chart(
        activity_data.set_index("Membership")
    )


st.divider()


# Feature importance
st.subheader("Features influencing predictions")

importance_display = importance.copy()

importance_display["Feature"] = (
    importance_display["Feature"]
    .str.replace(
        r"^(numerical|categorical)__",
        "",
        regex=True
    )
)

st.bar_chart(
    importance_display.head(10)
    .set_index("Feature")["Importance"]
)


st.divider()


# Customer records
st.subheader("Customer records")

st.dataframe(
    filtered_df[
        [
            "Geography",
            "Gender",
            "Age",
            "Balance",
            "NumOfProducts",
            "IsActiveMember",
            "Exited"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


st.divider()


# Model evaluation
st.subheader("Model performance")

metric_display = metrics.copy()

metric_display["Score"] = metric_display.apply(
    lambda row: (
        f"{row['Score'] * 100:.2f}%"
        if row["Metric"] == "Accuracy"
        else f"{row['Score']:.4f}"
    ),
    axis=1
)

st.dataframe(
    metric_display,
    use_container_width=True,
    hide_index=True
)


st.divider()


# Prediction section
st.subheader("Customer churn prediction")

st.write(
    "Enter the customer's details below to get a prediction."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit score", 350, 850, 650
        )

        geography = st.selectbox(
            "Country", ["France", "Germany", "Spain"]
        )

        gender_input = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        age = st.number_input(
            "Age", 18, 100, 35
        )

        tenure = st.number_input(
            "Tenure (years)", 0, 10, 5
        )

    with col2:
        balance = st.number_input(
            "Balance", min_value=0.0, value=50000.0
        )

        products = st.number_input(
            "Number of products", 1, 4, 1
        )

        has_card = st.selectbox(
            "Credit card", ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Active member", ["Yes", "No"]
        )

        salary = st.number_input(
            "Estimated salary",
            min_value=0.0,
            value=50000.0
        )

    submitted = st.form_submit_button(
        "Check prediction",
        use_container_width=True
    )

    if submitted:

        customer = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender_input,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": 1 if has_card == "Yes" else 0,
            "IsActiveMember": (
                1 if active_member == "Yes" else 0
            ),
            "EstimatedSalary": salary
        }])

        prediction = model.predict(customer)[0]

        probability = model.predict_proba(customer)[0][1]

        st.write(
            f"Estimated probability of churn: "
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.warning(
                "This customer is predicted to leave the bank."
            )
        else:
            st.success(
                "This customer is predicted to stay with the bank."
            )


st.caption(
    "The predictions are based on historical customer data "
    "and should be treated as estimates."
)
