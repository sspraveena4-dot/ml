# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 2: Create dataset
data = {
    'Hours': [1,2,3,4,5,6,7,8,9],
    'Marks': [35,40,50,60,65,70,78,85,90]
}

df = pd.DataFrame(data)

# Step 3: Separate input & output
X = df[['Hours']]   # Independent variable
y = df['Marks']     # Dependent variable

# Step 4: Train model
model = LinearRegression()
model.fit(X, y)

# Step 5: Predict
hours = [[6]]
predicted_marks = model.predict(hours)
print("Predicted Marks:", predicted_marks)

# Step 6: Visualization
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.show()
