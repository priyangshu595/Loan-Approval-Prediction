import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv('data/train.csv')

print(df.head())
print(df.shape)
print(df.columns)

imputer = SimpleImputer(strategy='most_frequent')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status', 'Dependents']
encoder = LabelEncoder()
for col in cat_cols:
    df_imputed[col] = encoder.fit_transform(df_imputed[col])
X = df_imputed.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = df_imputed['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
with open('model/model.pkl', 'wb') as f:
    pickle.dump(clf, f)
print("✅ Model trained and saved to model/model.pkl")
