# train_load_model.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
import pickle
import os

# Path to Excel file
file_path = os.path.join('dataset', 'loan_dataset.xlsx')

# 1. Load Excel dataset
data = pd.read_excel(file_path)

# 2. Encode target column (Yes/No -> 1/0)
le = LabelEncoder()
data['LoanApproved'] = le.fit_transform(data['LoanApproved'])

# 3. Features and target
X = data[['Age', 'Income', 'CreditScore', 'LoanAmount']]
y = data['LoanApproved']

# 4. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Train Logistic Regression model
model = LogisticRegression()
model.fit(X_scaled, y)

# 6. Save model and scaler
with open('loan_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Training completed and model/scaler saved successfully!")
