import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Step 1: Load the data
print("Loading data...")
df = pd.read_csv('FuelConsumptionCo2.csv')

# Step 2: Display basic info
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nColumn names:")
print(df.columns.tolist())
print(f"\nData info:")
print(df.info())

# Step 3: Prepare features and target
# Using ENGINESIZE as feature (as per your Flask app)
X = df[['ENGINESIZE']].values  # Features (input)
y = df[['CO2EMISSIONS']].values  # Target (output)

print(f"\nFeature shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Step 4: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTrain set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Step 5: Train the regression model
print("\nTraining the model...")
regr = LinearRegression()
regr.fit(X_train, y_train)

# Step 6: Evaluate the model
train_score = regr.score(X_train, y_train)
test_score = regr.score(X_test, y_test)

print(f"\nModel Performance:")
print(f"Train R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")

# Step 7: Save the model as pickle file
print("\nSaving model to model.pkl...")
with open('model.pkl', 'wb') as file:
    pickle.dump(regr, file)

print("Model saved successfully!")
print("\nYou can now run: python main.py")
