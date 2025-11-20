# 🎓 Engineering Admission Predictor (Case-Insensitive Version)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import numpy as np

# -------------------------------
# Load and preprocess dataset
# -------------------------------
df = pd.read_csv(r"C:\Users\athar\OneDrive\Desktop\final yr\engineering_admission_data (2).csv")
df.dropna(inplace=True)

# Encode categorical columns
le_category = LabelEncoder()
le_gender = LabelEncoder()
le_college = LabelEncoder()
le_branch = LabelEncoder()

df["category_enc"] = le_category.fit_transform(df["category"].str.upper())
df["gender_enc"] = le_gender.fit_transform(df["gender"].str.upper())
df["college_enc"] = le_college.fit_transform(df["college"].str.upper())
df["branch_enc"] = le_branch.fit_transform(df["branch"].str.upper())

# Features for college prediction
X = df[["score", "category_enc", "gender_enc"]]
y_college = df["college_enc"]

college_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_split=4,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(X, y_college, test_size=0.2, random_state=42)
college_model.fit(X_train, y_train)
print(f"College Model Accuracy: {college_model.score(X_test, y_test)*100:.2f}%")

# -------------------------------
# Prediction functions
# -------------------------------
def predict_colleges(score, category, gender, top_n=10):
    input_data = pd.DataFrame({
        "score": [score],
        "category_enc": [le_category.transform([category.upper()])[0]],
        "gender_enc": [le_gender.transform([gender.upper()])[0]]
    })

    probs = college_model.predict_proba(input_data)[0]
    top_indices = np.argsort(probs)[::-1][:top_n]
    colleges = le_college.inverse_transform(top_indices)

    results = []
    for c in colleges:
        dep = df[df["college"].str.upper() == c][["branch", "score"]].drop_duplicates().head(1)
        if not dep.empty:
            results.append({
                "College": c,
                "Branch": dep["branch"].values[0],
                "Predicted_Min_Score": round(dep["score"].values[0], 2)
            })
        else:
            results.append({
                "College": c,
                "Branch": "N/A",
                "Predicted_Min_Score": "N/A"
            })
    return pd.DataFrame(results)

def predict_by_branch(score, category, gender, branch, top_n=10):
    branch_enc = le_branch.transform([branch.upper()])[0]
    df_branch = df[df["branch_enc"] == branch_enc]

    if df_branch.empty:
        print("⚠️ No data found for this branch.")
        return pd.DataFrame()

    Xb = df_branch[["score", "category_enc", "gender_enc"]]
    yb = df_branch["college_enc"]

    branch_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_split=4,
            random_state=42
        ))
    ])
    branch_model.fit(Xb, yb)

    input_data = pd.DataFrame({
        "score": [score],
        "category_enc": [le_category.transform([category.upper()])[0]],
        "gender_enc": [le_gender.transform([gender.upper()])[0]]
    })

    probs = branch_model.predict_proba(input_data)[0]
    top_indices = np.argsort(probs)[::-1][:top_n]
    colleges = le_college.inverse_transform(top_indices)

    results = []
    for c in colleges:
        dep = df_branch[df_branch["college"].str.upper() == c][["branch", "score"]].drop_duplicates().head(1)
        if not dep.empty:
            results.append({
                "College": c,
                "Branch": dep["branch"].values[0],
                "Predicted_Min_Score": round(dep["score"].values[0], 2)
            })
        else:
            results.append({
                "College": c,
                "Branch": branch.upper(),
                "Predicted_Min_Score": "N/A"
            })
    return pd.DataFrame(results)

# -------------------------------
# User Interaction
# -------------------------------
print("\n🎯 Welcome to MHT-CET College Predictor!")
print("Choose your preference:")
print("1️⃣  College Preference First")
print("2️⃣  Branch Preference First")

option = input("Enter 1 or 2: ").strip()

score = float(input("Enter your Percentile in MHT-CET: "))
category = input("Enter your Category (e.g., OPEN, OBC, SC, ST, EWS): ").strip()
gender = input("Enter your Gender (M/F): ").strip()

if option == "1":
    result = predict_colleges(score, category, gender)
    print("\n🏫 Top 10 Predicted Colleges for you:")
    print(result.to_string(index=False))

elif option == "2":
    branch = input("Enter your Preferred Branch (e.g., CSE, IT, MECH, CIVIL): ").strip()
    result = predict_by_branch(score, category, gender, branch)
    if not result.empty:
        print(f"\n🎓 Top 10 Predicted Colleges for {branch.upper()} Branch:")
        print(result.to_string(index=False))
    else:
        print("⚠️ No matching colleges found for that branch.")

else:
    print("❌ Invalid option. Please choose 1 or 2.")
