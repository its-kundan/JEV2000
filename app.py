import streamlit as st

st.set_page_config(page_title="Customer Support Routing", page_icon=":material/route:", layout="wide")

navigation = st.navigation({
    "Workspaces": [
        st.Page("app_pages/business.py", title="Customer Support Routing", icon=":material/route:", default=True),
        st.Page("app_pages/engineer.py", title="Support Engineer", icon=":material/support_agent:"),
    ],
    "Administrator": [
        st.Page("app_pages/dataset.py", title="Dataset Explorer"),
        st.Page("app_pages/taxonomy.py", title="Category & Destination Management"),
        st.Page("app_pages/updates.py", title="Model Learning & Data Updates"),
        st.Page("app_pages/lab.py", title="Fine-Tuning Lab"),
        st.Page("app_pages/evaluation.py", title="Model Evaluation"),
        st.Page("app_pages/confidence.py", title="Confidence & Anomaly Analysis"),
        st.Page("app_pages/versions.py", title="Model Versions"),
        st.Page("app_pages/research.py", title="Research & System One Value"),
    ],
})
st.sidebar.caption("Workspace navigation is for demonstration. It provides no access control.")
navigation.run()
