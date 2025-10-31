import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
import joblib
import os

# ============================
# Load and merge data
# ============================
print("🔹 Loading datasets...")
athletes = pd.read_csv('./data/athlete_events.csv')
regions = pd.read_csv('./data/noc_regions.csv')

df = athletes.merge(regions, how='left', on='NOC')

# ============================
# Clean and preprocess
# ============================
print("🔹 Cleaning data...")
df = df.dropna(subset=['Age', 'Height', 'Weight', 'Sex', 'Sport', 'region'])

# Binary label: Medal = 1, No Medal = 0
df['Medal_Binary'] = df['Medal'].notna().astype(int)

# Keep necessary columns
data = df[['Age', 'Height', 'Weight', 'Sex', 'Sport', 'region', 'Medal_Binary']].copy()

# ============================
# Encode categorical variables
# ============================
print("🔹 Encoding categorical features...")
le_sex = LabelEncoder()
le_sport = LabelEncoder()
le_country = LabelEncoder()

data['Sex'] = le_sex.fit_transform(data['Sex'])
data['Sport'] = le_sport.fit_transform(data['Sport'])
data['region'] = le_country.fit_transform(data['region'])

# ============================
# Handle class imbalance
# ============================
print("🔹 Balancing dataset...")
majority = data[data.Medal_Binary == 0]
minority = data[data.Medal_Binary == 1]

minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority)//2,
    random_state=42
)

balanced_data = pd.concat([majority, minority_upsampled])

# ============================
# Train-test split
# ============================
print("🔹 Splitting data...")
X = balanced_data[['Age', 'Height', 'Weight', 'Sex', 'Sport', 'region']]
y = balanced_data['Medal_Binary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================
# Train the model
# ============================
print("🔹 Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\n✅ Model Training Complete")
print(f"Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ============================
# Save model and encoders
# ============================
print("\n💾 Saving model and encoders...")
joblib.dump(model, './rf_medal_model.joblib')
joblib.dump(scaler, './scaler.joblib')
joblib.dump(le_sex, './le_sex.joblib')
joblib.dump(le_sport, './le_sport.joblib')
joblib.dump(le_country, './le_country.joblib')

print("\n🎉 All files saved successfully:")
for f in ['rf_medal_model.joblib', 'scaler.joblib', 'le_sex.joblib', 'le_sport.joblib', 'le_country.joblib']:
    print("   -", f)

print("\n✅ Training pipeline completed successfully!")
