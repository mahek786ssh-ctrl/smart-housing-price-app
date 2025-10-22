
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Smart Housing Price Predictor", layout="wide")

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df

def find_column(df, possibilities):
    """Find the first matching column in df from possibilities (case-insensitive)."""
    cols = {c.lower(): c for c in df.columns}
    for p in possibilities:
        if p.lower() in cols:
            return cols[p.lower()]
    # also try fuzzy contains
    for k, v in cols.items():
        for p in possibilities:
            if p.lower() in k:
                return v
    return None

def prepare_features(df, mappings):
    # create standardized columns if possible
    for new_col, choices in mappings.items():
        col = find_column(df, choices)
        if col is not None:
            df[new_col] = df[col]
    # basic cleaning
    # price numeric
    df = df.copy()
    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
    if 'area' in df.columns:
        df['area'] = pd.to_numeric(df['area'], errors='coerce')
    for c in ['bedrooms','bathrooms','parking']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    # standardize AC and prefarea to 0/1
    for c in ['ac','prefarea']:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().map(lambda x: 1 if ('yes' in x or 'y' in x or '1' in x or 'true' in x or 'ac' in x) else 0)
    return df

# main
st.title("🏡 Smart Housing Price Analysis & Prediction")
st.markdown("Upload your `Housing.csv` or use the default uploaded file. The app will automatically detect common column names.")

uploaded = st.file_uploader("Upload Housing CSV", type=['csv'])
if uploaded is None:
    csv_path = "/mnt/data/Housing.csv"
    st.info(f"Using default file: {csv_path}")
    df = load_data(csv_path)
else:
    df = pd.read_csv(uploaded)

# column mapping possibilities
mappings = {
    "price": ["price","Price","house_price","cost","amount"],
    "area": ["area","sqft","size","super_area","built_area","total_sqft","area_sqft"],
    "bedrooms": ["bedrooms","beds","bhk","bedroom","rooms"],
    "bathrooms": ["bathrooms","baths","toilets","washrooms"],
    "parking": ["parking","park","car_parking","carpark"],
    "ac": ["ac","air_conditioning","airconditioning","has_ac","a_c"],
    "prefarea": ["prefarea","preferred_area","near_market","pref_area","preferredarea"]
}

df = prepare_features(df, mappings)

st.header("1) Data Overview")
st.write("Rows:", df.shape[0], "Columns:", df.shape[1])
st.dataframe(df.head(10))

st.subheader("Column types & missing values")
col_info = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "unique": df.nunique(dropna=True)
})
st.dataframe(col_info)

# Price range distribution
st.header("2) Price Range Distribution")
if 'price' in df.columns:
    # convert price to lakhs if large numbers >1e6 assume in rupees
    price = df['price'].dropna()
    if price.max() > 1e6:
        price_lakhs = price/1e5  # convert to lakhs (1 lakh = 100k)
    elif price.max() > 1e4:
        price_lakhs = price/1e5
    else:
        price_lakhs = price.copy()
    bins = [0,25,50,75,100, price_lakhs.max()+1]
    labels = ["0-25L","26-50L","51-75L","76-100L",">100L"]
    pr_series = pd.cut(price_lakhs, bins=bins, labels=labels, include_lowest=True)
    pr_counts = pr_series.value_counts().reindex(labels).fillna(0)
    st.bar_chart(pr_counts)

    st.write("Price distribution (lakhs) — quick histogram:")
    fig, ax = plt.subplots(figsize=(6,3))
    ax.hist(price_lakhs.dropna(), bins=20)
    ax.set_xlabel("Price (lakhs)")
    ax.set_ylabel("Count")
    st.pyplot(fig)
else:
    st.warning("No 'price' column detected — predictions and price plots will be disabled.")

# AC vs Non-AC average price
st.header("3) AC vs Non-AC: Average Price")
if 'ac' in df.columns and 'price' in df.columns:
    tmp = df[[ 'ac','price']].dropna().copy()
    tmp['ac'] = tmp['ac'].astype(int)
    means = tmp.groupby('ac')['price'].mean().rename({0:'Non-AC',1:'AC'})
    means.index = ['Non-AC' if i==0 else 'AC' for i in means.index]
    st.bar_chart(means)
else:
    st.info("AC or Price column not found for AC comparison.")

# Parking vs price scatter / boxplot
st.header("4) Parking vs Price")
if 'parking' in df.columns and 'price' in df.columns:
    fig, ax = plt.subplots(figsize=(6,3))
    ax.scatter(df['parking'], df['price'])
    ax.set_xlabel("Parking (count / indicator)")
    ax.set_ylabel("Price")
    st.pyplot(fig)
    st.write("Boxplot of price grouped by parking availability (0/1 if present):")
    try:
        fig2, ax2 = plt.subplots(figsize=(6,3))
        sns.boxplot(x=df['parking'], y=df['price'], ax=ax2)
        st.pyplot(fig2)
    except Exception as e:
        st.write("Boxplot failed:", e)
else:
    st.info("Parking or Price column not found for parking analysis.")

# Area & prefarea comparison
st.header("5) Area & Preferred Area Price Comparison")
if 'area' in df.columns and 'prefarea' in df.columns and 'price' in df.columns:
    small = df[(df['area']<5000) & (df['prefarea']==0)]['price'].dropna()
    large = df[(df['area']>=5000) & (df['prefarea']==1)]['price'].dropna()
    st.write("Average price for houses <5000 sqft & no prefarea:", small.mean() if not small.empty else "N/A")
    st.write("Average price for houses >=5000 sqft & preferred area:", large.mean() if not large.empty else "N/A")
    fig, ax = plt.subplots(figsize=(6,3))
    ax.boxplot([small, large], labels=['<5000 & no pref','>=5000 & pref'])
    st.pyplot(fig)
else:
    st.info("Area / Prefarea / Price columns missing for this analysis.")

# Correlation heatmap
st.header("6) Correlation Heatmap (numeric features)")
num_df = df.select_dtypes(include=[np.number])
if not num_df.empty:
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(7,5))
    sns.heatmap(corr, annot=True, fmt=".2f", ax=ax, cmap='coolwarm')
    st.pyplot(fig)
else:
    st.info("No numeric columns for correlation heatmap.")

# Machine Learning: Price Prediction
st.header("7) Price Prediction (Linear Regression)")
if 'price' in df.columns:
    st.write("Preparing data for regression...")
    # choose feature columns automatically if present
    candidate_features = ['area','bedrooms','bathrooms','parking','ac','prefarea']
    features = [c for c in candidate_features if c in df.columns]
    if len(features) == 0:
        st.warning("No candidate features found for regression. Add numeric columns such as area, bedrooms, bathrooms, parking.")
    else:
        st.write("Using features:", features)
        data = df[features + ['price']].dropna()
        X = data[features]
        y = data['price']
        # Identify categorical columns among features
        cat_feats = [c for c in X.columns if X[c].nunique() < 15 and X[c].dtype == 'object']
        # simple pipeline: numeric passthrough, onehot encode object columns
        numeric_feats = [c for c in X.columns if X[c].dtype != 'object']
        preprocessor = ColumnTransformer(transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_feats)
        ], remainder='passthrough')
        model = Pipeline(steps=[('pre', preprocessor),
                                ('reg', LinearRegression())])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        st.write(f"Test MSE: {mse:.2f}  |  R^2: {r2:.3f}")
        # plot actual vs predicted
        fig, ax = plt.subplots(figsize=(6,4))
        ax.scatter(y_test, preds, alpha=0.6)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")
        st.pyplot(fig)

        # Interactive prediction
        st.subheader("Interactive price prediction")
        with st.form("predict_form"):
            input_data = {}
            for f in features:
                if f in ['area']:
                    input_data[f] = st.number_input(f.capitalize(), value=float(np.nan_to_num(X[f].median())), format="%.2f")
                elif f in ['bedrooms','bathrooms','parking']:
                    input_data[f] = st.number_input(f.capitalize(), value=int(np.nan_to_num(X[f].median())), step=1)
                elif f in ['ac','prefarea']:
                    input_data[f] = st.selectbox(f.capitalize(), options=[0,1], index=0)
                else:
                    input_data[f] = st.text_input(f.capitalize(), value=str(np.nan_to_num(X[f].median())))
            submitted = st.form_submit_button("Predict Price")
            if submitted:
                inp_df = pd.DataFrame([input_data])
                pred_price = model.predict(inp_df)[0]
                st.success(f"Estimated Price: {pred_price:,.2f} (same unit as dataset)")
else:
    st.info("No price column to train prediction model.")

st.markdown("---")
st.caption("App created for 'Smart Housing Price Analysis & Prediction'.")
