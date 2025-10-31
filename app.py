import streamlit as st
import pandas as pd
import preprocessor, helper
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.figure_factory as ff
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.cluster import KMeans
import numpy as np

# ==============================
# Load Data
# ==============================
df = pd.read_csv('./data/athlete_events.csv')
region_df = pd.read_csv('./data/noc_regions.csv')
df = preprocessor.load_data(df, region_df)

# ==============================
# Sidebar Navigation
# ==============================
st.sidebar.title("Athlelytics")
st.sidebar.image('https://e7.pngegg.com/pngimages/1020/402/png-clipart-2024-summer-olympics-brand-circle-area-olympic-rings-olympics-logo-text-sport.png')
user_menu = st.sidebar.radio(
    'Select an Option',
    (
        'Medal Tally',
        'Overall Analysis',
        'Country-wise Analysis',
        'Athlete wise Analysis',
        '🏆 Medal Predictor (ML)',
        '🌍 Country Clustering Visualization'
    )
)

# ==============================
# Medal Tally
# ==============================
if user_menu == 'Medal Tally':
    st.sidebar.header("Medal Tally")
    years, country = helper.country_year_list(df)

    selected_year = st.sidebar.selectbox("Select Year", years)
    selected_country = st.sidebar.selectbox("Select Country", country)

    medal_tally = helper.fetch_medal_tally(df, selected_year, selected_country)

    if selected_year == 'Overall' and selected_country == 'Overall':
        st.title("Overall Tally")
    elif selected_year != 'Overall' and selected_country == 'Overall':
        st.title(f"Medal Tally in {selected_year} Olympics")
    elif selected_year == 'Overall' and selected_country != 'Overall':
        st.title(f"{selected_country} Overall Performance")
    else:
        st.title(f"{selected_country} Performance in {selected_year} Olympics")

    st.table(medal_tally)

# ==============================
# Overall Analysis
# ==============================
elif user_menu == 'Overall Analysis':
    editions = df['Year'].nunique() - 1
    cities = df['City'].nunique()
    sports = df['Sport'].nunique()
    events = df['Event'].nunique()
    athletes = df['Name'].nunique()
    nations = df['region'].nunique()

    st.title("Top Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.header("Editions")
        st.title(editions)
    with col2:
        st.header("Hosts")
        st.title(cities)
    with col3:
        st.header("Sports")
        st.title(sports)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.header("Events")
        st.title(events)
    with col2:
        st.header("Nations")
        st.title(nations)
    with col3:
        st.header("Athletes")
        st.title(athletes)

    # Nations over time
    nations_over_time = helper.data_over_time(df, 'region')
    fig = px.line(nations_over_time, x="Edition", y="region")
    st.title("Participating Nations over the Years")
    st.plotly_chart(fig)

    # Events over time
    events_over_time = helper.data_over_time(df, 'Event')
    fig = px.line(events_over_time, x="Edition", y="Event")
    st.title("Events over the Years")
    st.plotly_chart(fig)

    # Athletes over time
    athlete_over_time = helper.data_over_time(df, 'Name')
    fig = px.line(athlete_over_time, x="Edition", y="Name")
    st.title("Athletes over the Years")
    st.plotly_chart(fig)

    # Event heatmap
    st.title("No. of Events over Time (Every Sport)")
    fig, ax = plt.subplots(figsize=(20, 20))
    x = df.drop_duplicates(['Year', 'Sport', 'Event'])
    sns.heatmap(
        x.pivot_table(index='Sport', columns='Year', values='Event', aggfunc='count').fillna(0).astype(int),
        annot=True,
        ax=ax
    )
    st.pyplot(fig)

    # Most successful athletes
    st.title("Most Successful Athletes")
    sport_list = ['Overall'] + sorted(df['Sport'].unique().tolist())
    selected_sport = st.selectbox('Select a Sport', sport_list)
    x = helper.most_successful(df, selected_sport)
    st.table(x)

# ==============================
# Country-wise Analysis
# ==============================
elif user_menu == 'Country-wise Analysis':
    st.sidebar.title('Country-wise Analysis')

    country_list = sorted(df['region'].dropna().unique().tolist())
    selected_country = st.sidebar.selectbox('Select a Country', country_list)

    country_df = helper.yearwise_medal_tally(df, selected_country)
    fig = px.line(country_df, x="Year", y="Medal")
    st.title(f"{selected_country} Medal Tally over the Years")
    st.plotly_chart(fig)

    st.title(f"{selected_country} Excels in the Following Sports")
    pt = helper.country_event_heatmap(df, selected_country)
    fig, ax = plt.subplots(figsize=(20, 20))
    sns.heatmap(pt, annot=True, ax=ax)
    st.pyplot(fig)

    st.title(f"Top 10 Athletes of {selected_country}")
    top10_df = helper.most_successful_countrywise(df, selected_country)
    st.table(top10_df)

# ==============================
# Athlete-wise Analysis
# ==============================
elif user_menu == 'Athlete wise Analysis':
    athlete_df = df.drop_duplicates(subset=['Name', 'region'])

    x1 = athlete_df['Age'].dropna()
    x2 = athlete_df[athlete_df['Medal'] == 'Gold']['Age'].dropna()
    x3 = athlete_df[athlete_df['Medal'] == 'Silver']['Age'].dropna()
    x4 = athlete_df[athlete_df['Medal'] == 'Bronze']['Age'].dropna()

    fig = ff.create_distplot([x1, x2, x3, x4],
                             ['Overall Age', 'Gold Medalist', 'Silver Medalist', 'Bronze Medalist'],
                             show_hist=False, show_rug=False)
    st.title("Distribution of Age")
    st.plotly_chart(fig)

    x, name = [], []
    famous_sports = df['Sport'].unique().tolist()
    for sport in famous_sports:
        temp_df = athlete_df[athlete_df['Sport'] == sport]
        x.append(temp_df[temp_df['Medal'] == 'Gold']['Age'].dropna())
        name.append(sport)

    fig = ff.create_distplot(x, name, show_hist=False, show_rug=False)
    st.title("Age Distribution wrt Sports (Gold Medalists)")
    st.plotly_chart(fig)

    st.title('Height vs Weight')
    sport_list = ['Overall'] + sorted(df['Sport'].unique().tolist())
    selected_sport = st.selectbox('Select a Sport', sport_list)
    temp_df = helper.weight_v_height(df, selected_sport)
    fig, ax = plt.subplots()
    sns.scatterplot(x='Weight', y='Height', hue='Medal', style='Sex', s=60, data=temp_df, ax=ax)
    st.pyplot(fig)

    st.title("Men vs Women Participation Over the Years")
    final = helper.men_vs_women(df)
    fig = px.line(final, x="Year", y=["Male", "Female"])
    st.plotly_chart(fig)

# ==============================
# 🧠 Medal Predictor (ML)
# ==============================

elif user_menu == '🏆 Medal Predictor (ML)':
    st.title("🏆 Medal Predictor using Random Forest")

    st.write("Predict whether an athlete is likely to win a medal based on their attributes.")

    # Load model and encoders
    import joblib
    model = joblib.load('./rf_medal_model.joblib')
    scaler = joblib.load('./scaler.joblib')
    le_sex = joblib.load('./le_sex.joblib')
    le_sport = joblib.load('./le_sport.joblib')
    le_country = joblib.load('./le_country.joblib')

    # User Input
    age = st.number_input("Age", 10, 60, 25)
    height = st.number_input("Height (cm)", 100, 230, 175)
    weight = st.number_input("Weight (kg)", 30, 130, 70)
    sex = st.selectbox("Sex", ['M', 'F'])
    sport = st.selectbox("Sport", sorted(df['Sport'].unique().tolist()))
    country = st.selectbox("Country", sorted(df['region'].dropna().unique().tolist()))

    # Encode inputs
    sex_enc = le_sex.transform([sex])[0] if sex in le_sex.classes_ else 0
    sport_enc = le_sport.transform([sport])[0] if sport in le_sport.classes_ else 0
    country_enc = le_country.transform([country])[0] if country in le_country.classes_ else 0

    # Prepare sample
    sample = pd.DataFrame([[age, height, weight, sex_enc, sport_enc, country_enc]],
                          columns=['Age', 'Height', 'Weight', 'Sex', 'Sport', 'region'])
    sample_scaled = scaler.transform(sample)

    # Predict
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0][1] * 100

    if pred == 1 and prob > 55:
        st.success(f"🏅 The athlete from {country} has a HIGH probability ({prob:.1f}%) of winning a medal!")
    else:
        st.error(f"❌ The athlete from {country} has a LOW probability ({prob:.1f}%) of winning a medal.")


# ==============================
# 🌍 Country Clustering Visualization
# ==============================
elif user_menu == '🌍 Country Clustering Visualization':
    st.title("🌍 Country Clustering based on Performance Metrics")
    medal_data = helper.fetch_medal_tally(df, 'Overall', 'Overall')
    medal_data = medal_data[['region', 'Gold', 'Silver', 'Bronze', 'total']].dropna()

    X = medal_data[['Gold', 'Silver', 'Bronze', 'total']]
    kmeans = KMeans(n_clusters=4, random_state=42)
    medal_data['Cluster'] = kmeans.fit_predict(X)

    st.write("### Cluster Summary")
    st.table(medal_data.groupby('Cluster').mean(numeric_only=True).astype(int))

    fig = px.scatter_3d(medal_data,
                        x='Gold', y='Silver', z='Bronze',
                        color='Cluster', hover_name='region',
                        title="3D Clustering of Countries Based on Medal Counts")
    st.plotly_chart(fig)
