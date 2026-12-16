import streamlit as st
import backend

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")
models = st.cache_resource(backend.load_models)
try:
    seg, neighbours = models()
except FileNotFoundError:
    st.error("Models not found. Run all cells in Shopper_Spectrum.ipynb first.")
    st.stop()

page = st.sidebar.radio("Menu", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.title("🛒 Shopper Spectrum")
    st.write("Segment customers from their purchase behaviour and find related products. "
             "Choose Clustering or Recommendation in the menu.")

elif page == "Clustering":
    st.title("Customer Segmentation")
    r = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
    f = st.number_input("Frequency (number of purchases)", min_value=1, value=5)
    m = st.number_input("Monetary (total spend)", min_value=0.01, value=1000.0)
    if st.button("Predict Cluster"):
        cluster, label = backend.predict_segment(seg, r, f, m)
        st.success(f"Cluster {cluster}: this customer belongs to the **{label}** segment.")

else:
    st.title("Product Recommender")
    text = st.text_input("Enter Product Name", "GREEN VINTAGE SPOT BEAKER")
    matches = backend.find_product(neighbours, text)
    product = matches[0] if matches else None
    if len(matches) > 1:
        product = st.selectbox("Several products match. Pick one:", sorted(matches))
    if st.button("Get Recommendations"):
        if not product:
            st.warning("No product matches that name. Try part of it, such as 'CANDLE'.")
        else:
            st.subheader(f"Similar to {product}")
            for name, score in backend.recommend(neighbours, product):
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.caption(f"Similarity {score:.2f}")
