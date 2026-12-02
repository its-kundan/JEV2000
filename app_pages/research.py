import streamlit as st

st.title("Research & System One Value")
st.markdown("""
### The routing decision

An e-commerce support desk needs to assign incoming messages to teams across a large catalog.
The model takes a customer message and optional product and region, and scores a fixed set of destinations.
Softmax and argmax select the highest-scoring label. Policy checks determine whether the ticket can be
assigned, and Pydantic validates the result.

The design draws on TypeSafe's state-to-typed-decision interface. TypeSafe Jev uses a proprietary model,
parallel sampler and RLCD training. This POC uses DistilBERT, supervised cross-entropy and local
temperature scaling. [TypeSafe's System One article](https://typesafe.ai/blog/introducing-system-one-models-and-jev)

### Alternatives

| Approach | Routing trade-off |
| --- | --- |
| Keyword rules | Easy to inspect. New phrasing and categories increase manual rule maintenance. |
| TF-IDF and logistic regression | Fast offline baseline. Vocabulary overlap can limit generalization to paraphrases. |
| Generative LLM with structured output | Supports changing choices with a prompt. Adds generation latency, cost and schema enforcement. |
| Single DistilBERT model | Direct scores over a controlled label space, typed routing results, and a review path. New output labels require training and version management. |

High-cardinality training needs meaningful coverage. Confidence can be wrong, and synthetic evaluation
measures performance on the test generator's examples. Use the evaluation pages to compare
held-out cohorts before approving a candidate.
""")
