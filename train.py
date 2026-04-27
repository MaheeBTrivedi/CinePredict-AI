import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import joblib

# Setup
df = pd.read_csv('movies_metadata.csv', low_memory=False)
cols = ['budget', 'revenue', 'popularity', 'runtime']
for c in cols: df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna(subset=cols)

# We include some low-budget data but filter out total garbage
df = df[(df['budget'] > 50) & (df['revenue'] > 0)]

# Feature Engineering
df['budget_log'] = np.log1p(df['budget'])
df['pop_ratio'] = df['popularity'] / (df['budget'] / 1000000)
df['success'] = (df['revenue'] > df['budget']).astype(int)

X = df[['budget_log', 'popularity', 'runtime', 'pop_ratio']]
y = df['success']

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Higher estimators for more "steps" in the probability
model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
model.fit(X_train_scaled, y_train)

# Metrics
y_pred = model.predict(scaler.transform(X_test))
print("\n--- RECALL & PRECISION REPORT ---")
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, 'movie_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("--- [PRO] Brain Training Complete ---")