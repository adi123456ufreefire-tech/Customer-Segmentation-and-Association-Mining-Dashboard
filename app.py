
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules

# PAGE CONFIGURATION
st.set_page_config(
    page_title="MarketMind Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 MarketMind")
st.subheader("Customer Segmentation & Association Mining")

st.markdown(
    "An intelligent retail analytics dashboard "
    "for customer behavior and product associations."
)

# LOAD DATA
@st.cache_data
def load_data():
    customers = pd.read_csv("customers.csv")
    transactions = pd.read_csv("transactions.csv")
    return customers, transactions

try:
    customers, transactions = load_data()
except FileNotFoundError:
    st.error("Dataset missing! Run generate_data.py first.")
    st.stop()

# SIDEBAR
st.sidebar.title("Dashboard Settings")

num_clusters = st.sidebar.slider(
    "Number of Clusters",
    3, 5, 3
)

min_support = st.sidebar.slider(
    "Minimum Support",
    0.01, 0.20, 0.01, 0.01
)

min_confidence = st.sidebar.slider(
    "Minimum Confidence",
    0.50, 1.00, 0.50, 0.05
)

# K-MEANS CLUSTERING
features = customers[
    ["TotalOrders", "TotalSpent", "AverageOrderValue"]
]

scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

model = KMeans(
    n_clusters=num_clusters,
    random_state=42,
    n_init=10
)

customers["Cluster"] = model.fit_predict(scaled_data)

# NAME THE CLUSTERS
cluster_order = (
    customers.groupby("Cluster")["TotalSpent"]
    .mean()
    .sort_values()
    .index.tolist()
)

segment_names = {
    cluster_order[0]: "Budget Customers",
    cluster_order[1]: "Regular Customers",
    cluster_order[2]: "Premium Customers"
}

for cluster in cluster_order[3:]:
    segment_names[cluster] = f"Segment {cluster + 1}"

customers["Segment"] = customers["Cluster"].map(segment_names)

# KPI SECTION
st.markdown("---")
st.header("📌 Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{len(customers):,}"
)

col2.metric(
    "Total Revenue",
    f"₹{customers['TotalSpent'].sum():,.0f}"
)

col3.metric(
    "Total Orders",
    f"{customers['TotalOrders'].sum():,}"
)

col4.metric(
    "Average Spending",
    f"₹{customers['TotalSpent'].mean():,.0f}"
)

# CUSTOMER SEGMENTATION
st.markdown("---")
st.header("👥 Customer Segmentation")

left, right = st.columns(2)

with left:
    fig = px.scatter(
        customers,
        x="TotalOrders",
        y="TotalSpent",
        color="Segment",
        hover_data=["CustomerID"],
        title="K-Means Customer Clusters"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    counts = (
        customers["Segment"]
        .value_counts()
        .reset_index()
    )

    counts.columns = ["Segment", "Customers"]

    fig = px.pie(
        counts,
        names="Segment",
        values="Customers",
        hole=0.4,
        title="Customer Segment Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

# SEGMENT PROFILE
st.markdown("---")
st.header("📈 Customer Segment Profiles")

profile = customers.groupby("Segment").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Spending=("TotalSpent", "mean"),
    Average_Orders=("TotalOrders", "mean"),
    Average_Order_Value=("AverageOrderValue", "mean")
).reset_index()

profile = profile.round(2)

st.dataframe(
    profile,
    use_container_width=True
)

fig = px.bar(
    profile,
    x="Segment",
    y="Average_Spending",
    color="Segment",
    title="Average Spending by Segment"
)

st.plotly_chart(fig, use_container_width=True)

# ASSOCIATION MINING
st.markdown("---")
st.header("🛒 Market Basket Analysis")

st.write(
    "Discover frequently purchased product combinations "
    "using the Apriori algorithm."
)

basket = transactions.pivot_table(
    index="TransactionID",
    columns="Product",
    values="CustomerID",
    aggfunc="count",
    fill_value=0
)

basket = basket.gt(0)

frequent_items = apriori(
    basket,
    min_support=min_support,
    use_colnames=True
)

if not frequent_items.empty:

    rules = association_rules(
        frequent_items,
        metric="confidence",
        min_threshold=min_confidence
    )

    if not rules.empty:

        rules["Antecedents"] = rules[
            "antecedents"
        ].apply(
            lambda x: ", ".join(sorted(x))
        )

        rules["Consequents"] = rules[
            "consequents"
        ].apply(
            lambda x: ", ".join(sorted(x))
        )

        rules = rules.sort_values(
            "lift",
            ascending=False
        )

        display = rules[
            [
                "Antecedents",
                "Consequents",
                "support",
                "confidence",
                "lift"
            ]
        ].copy()

        display.columns = [
            "Products Purchased",
            "Products Also Purchased",
            "Support",
            "Confidence",
            "Lift"
        ]

        display = display.round(3)

        st.subheader("Top Association Rules")

        st.dataframe(
            display.head(15),
            use_container_width=True
        )

        fig = px.bar(
            display.head(10),
            x="Confidence",
            y="Products Purchased",
            color="Lift",
            orientation="h",
            title="Product Association Rules"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # BUSINESS RECOMMENDATIONS
        st.markdown("---")
        st.header("💡 Business Recommendations")

        recommendations = {
            "Budget Customers":
                "Provide affordable combo offers, discounts "
                "and value packs.",

            "Regular Customers":
                "Introduce loyalty points, personalized offers "
                "and cross-selling promotions.",

            "Premium Customers":
                "Provide exclusive deals, premium bundles "
                "and early access to new products."
        }

        for segment, recommendation in recommendations.items():
            with st.expander(segment):
                st.write(recommendation)

        st.subheader("Association-Based Recommendations")

        for _, rule in display.head(5).iterrows():
            st.write(
                f"Customers purchasing **{rule['Products Purchased']}** "
                f"may also be interested in "
                f"**{rule['Products Also Purchased']}**."
            )

    else:
        st.warning(
            "No association rules found. "
            "Try lowering the confidence value."
        )

else:
    st.warning(
        "No frequent itemsets found. "
        "Try lowering the support value."
    )

# CUSTOMER DETAILS
st.markdown("---")
st.header("📋 Customer Details")

st.dataframe(
    customers[
        [
            "CustomerID",
            "TotalOrders",
            "TotalSpent",
            "AverageOrderValue",
            "Segment"
        ]
    ],
    use_container_width=True
)

# DOWNLOAD REPORT
st.download_button(
    "📥 Download Customer Report",
    data=customers.to_csv(index=False).encode("utf-8"),
    file_name="customer_report.csv",
    mime="text/csv"
)

# FOOTER
st.markdown("---")
st.caption(
    "MarketMind | Customer Analytics & Business Intelligence"
)
