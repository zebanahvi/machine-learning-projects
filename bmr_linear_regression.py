import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


bmr = 'bmr_dataset.csv'

df = pd.read_csv(bmr, header=None, names=['Gender', 'Age', 'Height (cm)', 'Weight (kg)', 'Calories for each 24 hrs'], index_col=0)

df['Calories for each 24 hrs'] = df['Calories for each 24 hrs'].str.replace(",","").astype(int) # removes commas from "Calories" column

# Female = 0, Male = 1
df['Gender'].replace(['Female', 'Male'], [0, 1], inplace=True)

df['BMI'] = df['Weight (kg)'] / (df['Height (cm)'] / 100) ** 2

feature_cols = ['Gender', 'Age', 'Height (cm)', 'Weight (kg)', 'BMI']
x = df[feature_cols] # input variables
#print(x)

y = df['Calories for each 24 hrs'] # target variable (BMR)
# print(y)

print(df)


# Visualizing independent variables compared to Calories expended
fig1, axes1 = plt.subplots(1, 5, figsize=(20, 4))

for i, col in enumerate(x.columns):
    axes1[i].scatter(df[col], y, alpha=0.5) # alpha makes the dots transparent
    axes1[i].set_title(f'{col} vs Calories')
    axes1[i].set_ylabel('Calories')

plt.tight_layout()
# plt.show()

# Splitting into Testing and Training Sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

# Training the Model
bmr_model =LinearRegression()
bmr_model.fit(x_train, y_train)

# test_data = pd.DataFrame([[0, 40, 150.5, 70.4]], columns=['Gender', 'Age', 'Height (cm)', 'Weight (kg)'])
# prediction = bmr_model.predict(test_data)
# print(f'Predicted Basal Metabolic Rate (BMR): {prediction}')

y_pred = bmr_model.predict(x_test)

# Displays how many calories off model is in testing dataset
error = y_pred - y_test
print(error)


fig2, axes2 = plt.subplots(1, 5, figsize=(20, 4))

for i, col in enumerate(x_test.columns):
    # Real-world values (blue dots)
    axes2[i].scatter(x_test[col], y_test, color='blue', alpha=0.5, label='Actual') # alpha makes the dots transparent
    # AI prediction (red dots)
    axes2[i].scatter(x_test[col], y_pred, color='red', marker='x', label='Predicted')
    
    axes2[i].set_title(f'{col} vs Calories')
    axes2[i].legend()

plt.tight_layout()
# plt.show()

# Metrics
print(f'Mean Absolute Error: {mean_absolute_error(y_pred, y_test)}')
print(f'Mean Squared Error: {mean_squared_error(y_pred, y_test)}')
print(f'R2 Score: {r2_score(y_test, y_pred)}')