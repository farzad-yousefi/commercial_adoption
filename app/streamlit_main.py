import streamlit as st

st.title("Adoption Scenario Planner (Prototype)")
st.write("""
Adjust promo inputs and imagine adoption changes (placeholder UI).
In Week 3, connect to a trained model and show projected sales.
""")
calls = st.slider("Rep Calls", 0, 50, 20)
webinars = st.slider("Webinars", 0, 10, 2)
kol = st.slider("KOL Events", 0, 5, 1)
digital = st.slider("Digital Spend", 0, 10000, 3000, step=100)
st.info("Hook these controls to a model for real-time what-if analysis.")
