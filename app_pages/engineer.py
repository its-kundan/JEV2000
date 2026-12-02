import streamlit as st

from src.learning_data import STORE
from src.learning_feedback import Feedback, submit_feedback
from src.learning_ui import cached_model, show_result, ticket_form

st.title("Support Engineer")
if saved := ticket_form(engineer=True):
    version, message, product, region, result, alternatives = saved
    catalog = cached_model(version).catalog
    show_result(result)
    st.subheader("Model suggestions")
    st.dataframe([{"Destination ID": key, "Category": catalog[key].category_name,
                   "Subcategory": catalog[key].subcategory_name, "Team": catalog[key].team_name,
                   "Probability": probability} for key, probability in alternatives],
                 column_config={"Probability": st.column_config.NumberColumn(format="percent")},
                 hide_index=True, alt="Highest scoring destinations and probabilities.")
    active = {key: row for key, row in catalog.items() if row.active_status and key != result.destination_id}
    categories = sorted({row.category_name for row in active.values()})
    category = st.selectbox("Override category", categories, index=None)
    options = [key for key, row in active.items() if row.category_name == category]
    with st.form("correction"):
        override = st.selectbox("Override destination", options, index=None,
                                format_func=lambda key: f"{active[key].team_name} · {key}")
        st.caption("Leave the destination blank to flag the ticket for human review.")
        reason = st.text_area("Correction or review reason")
        if st.form_submit_button("Submit feedback"):
            try:
                submit_feedback(STORE, Feedback(
                    ticket_id=result.ticket_id, state=dict(customer_message=message, region=region, product=product),
                    original_destination=result.destination_id, destination_id=override, reason=reason,
                    model_version=version))
                st.success("Feedback saved for administrator review.")
                if override:
                    st.write(f"Manual assignment · {active[override].team_name} · {override}")
            except ValueError as error:
                st.error(str(error))
