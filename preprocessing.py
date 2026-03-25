import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load raw data
df = pd.read_csv('adult.csv')

# Handle missing values marked as '?'
df.replace('?', pd.NA, inplace=True)
df.dropna(inplace=True)

# Drop sampling weight column
df.drop('fnlwgt', axis=1, inplace=True)

# Encode target
df['income'] = df['income'].str.strip().map({'<=50K': 0, '>50K': 1})

# Keep sensitive attributes before encoding
sensitive_sex  = df['sex'].str.strip()
sensitive_race = df['race'].str.strip()

# Encode categorical text columns
le = LabelEncoder()

text_columns = [
    'workclass', 'education', 'marital.status',
    'occupation', 'relationship', 'race',
    'sex', 'native.country'
]

for col in text_columns:
    df[col] = le.fit_transform(df[col])

# Split features and target
X = df.drop('income', axis=1)
y = df['income']

# Train/test split with sensitive labels tracked
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive_sex,
    test_size=0.2,
    random_state=42
)

# Save cleaned dataset
df.to_csv('adult_cleaned.csv', index=False)