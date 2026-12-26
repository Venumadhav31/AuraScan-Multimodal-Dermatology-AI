"""Safe educational UI placeholder for AuraScan."""
import streamlit as st

st.set_page_config(page_title="AuraScan Research Demo", page_icon="🔬")
st.title("AuraScan — Dermatology AI Research")
st.warning(
    "Research/education only. This app is not a medical device and cannot diagnose "
    "skin conditions or guide treatment. Do not enter identifiable patient data."
)
st.write(
    "The interactive inference workflow will be enabled after a model has been "
    "trained, evaluated, and its limitations documented."
)
st.info("No trained model is included in this initial repository scaffold.")
