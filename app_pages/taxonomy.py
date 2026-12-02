import streamlit as st

from src.decision_schema import Intent
from src.learning_ui import choose_dataset, dataset

st.title("Category & Destination Management")
catalog, _, _ = dataset(choose_dataset())
categories = sorted({row.category_name for row in catalog.values()})
category = st.selectbox("Category", categories, index=None, placeholder="All categories")
rows = [row for row in catalog.values() if not category or row.category_name == category]
subcategory = st.selectbox("Subcategory", sorted({row.subcategory_name for row in rows}),
                           index=None, placeholder="All subcategories")
search = st.text_input("Search destination ID, team or description").casefold().strip()
rows = [row.model_dump() for row in rows if (not subcategory or row.subcategory_name == subcategory)
        and search in f"{row.destination_id} {row.team_name} {row.description}".casefold()]
st.write(f"{len(rows):,} destinations")
st.dataframe(rows, hide_index=True, alt="Destination taxonomy and stable IDs.")
for intent in (Intent.CATEGORY, Intent.SUBCATEGORY, Intent.DESTINATION):
    if st.button(str(intent), key=intent.name):
        st.session_state["requested_intent"] = str(intent)
        st.switch_page("app_pages/updates.py")
