# ------------------------------------------------------------
# Shopper Spectrum - Streamlit app
# Run with:  streamlit run app.py
# Needs the models/ folder created by this notebook.
# ------------------------------------------------------------
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Shopper Spectrum', page_icon='🛒', layout='centered')

@st.cache_resource
def load_artifacts():
    """Load the clustering model, scaler, segment names and product lookup once."""
    km = joblib.load('models/kmeans_model.pkl')
    scaler = joblib.load('models/rfm_scaler.pkl')
    with open('models/segment_names.json') as f:
        names = {int(k): v for k, v in json.load(f).items()}
    with open('models/product_recommendations.json') as f:
        products = json.load(f)
    return km, scaler, names, products['recommendations'], products['popularity']

km, scaler, segment_names, recommendations, popularity = load_artifacts()
PRODUCT_LOOKUP = {name.upper(): name for name in recommendations}

SEGMENT_INFO = {
    'High-Value': ('🏆', '#2e7d32', 'Recent, frequent, big spenders. Reward them with loyalty perks and early access.'),
    'Regular': ('🙂', '#1565c0', 'Steady buyers. Upsell bundles and encourage more frequent orders.'),
    'Occasional': ('🛍️', '#ef6c00', 'Buy rarely and spend little. Nudge them with offers and reminders.'),
    'At-Risk': ('⚠️', '#c62828', 'Have not bought for a long time. Win them back with a personal discount.'),
}

def find_product(query):
    """Exact (case-insensitive) match first, then the most popular product containing the text."""
    q = query.strip().upper()
    if q in PRODUCT_LOOKUP:
        return PRODUCT_LOOKUP[q]
    matches = [name for key, name in PRODUCT_LOOKUP.items() if q in key]
    return max(matches, key=lambda n: popularity.get(n, 0)) if matches else None

st.title('🛒 Shopper Spectrum')
st.caption('Customer segmentation and product recommendations for an online retail store')

tab_rec, tab_seg = st.tabs(['🎯 Product Recommendation', '🔍 Customer Segmentation'])

with tab_rec:
    st.subheader('Find similar products')
    product = st.selectbox('Product name (type to search)', options=[''] + sorted(recommendations),
                           index=0, help='Start typing a product name, e.g. "heart" or "cake"')
    typed = st.text_input('...or type part of a product name', placeholder='e.g. regency cakestand')
    if st.button('Get Recommendations', type='primary'):
        query = product or typed
        if not query:
            st.warning('Please choose or type a product name.')
        else:
            matched = find_product(query)
            if matched is None:
                st.error(f'No product matches "{query}". Try a shorter word.')
            else:
                st.success(f'Customers who bought **{matched}** also bought:')
                for rank, (name, score) in enumerate(recommendations[matched][:5], start=1):
                    st.markdown(
                        f'<div style="padding:12px 16px;margin:8px 0;border-radius:10px;'
                        f'border-left:6px solid #1f4e79;background:rgba(31,78,121,0.08)">'
                        f'<b>{rank}. {name.title()}</b><br>'
                        f'<span style="opacity:0.7">Similarity score: {score:.2f}</span></div>',
                        unsafe_allow_html=True)

with tab_seg:
    st.subheader('Predict a customer segment')
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input('Recency (days)', min_value=0, max_value=1000, value=30, step=1)
    frequency = c2.number_input('Frequency (purchases)', min_value=1, max_value=500, value=3, step=1)
    monetary = c3.number_input('Monetary (total spend)', min_value=1.0, max_value=500000.0, value=800.0, step=50.0)
    if st.button('Predict Cluster', type='primary'):
        x = scaler.transform(np.log1p(pd.DataFrame([[recency, frequency, monetary]],
                                                   columns=['Recency', 'Frequency', 'Monetary'])))
        label = segment_names[int(km.predict(x)[0])]
        icon, color, advice = SEGMENT_INFO.get(label, ('👤', '#555', ''))
        st.markdown(
            f'<div style="padding:20px;border-radius:12px;background:{color};color:white;text-align:center">'
            f'<div style="font-size:42px">{icon}</div>'
            f'<div style="font-size:28px;font-weight:700">{label}</div>'
            f'<div style="margin-top:6px">{advice}</div></div>', unsafe_allow_html=True)

st.divider()
st.caption('Built by Shaurya Jain · K-Means on RFM features · Item-based collaborative filtering (cosine similarity)')
