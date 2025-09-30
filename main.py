import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("student-mat.csv")

print(data.head())

print(data.isnull().sum())
print(data.info())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

category_columns = ["school","sex","famsize","Pstatus","Mjob", "Fjob","schoolsup","famsup","paid","nursery","internet"]
for i in category_columns:
    data[i] = le.fit_transform(data[i])
    
print(data.info())    

data.drop("address",inplace = True,axis = 1)
data.drop("reason",inplace = True,axis = 1)
data.drop("guardian",inplace = True,axis = 1)
data.drop("activities",inplace = True,axis = 1)
data.drop("higher",inplace = True,axis = 1)
data.drop("romantic",inplace = True,axis = 1)

print(data.info())

X = data.drop("G3", axis = 1)
Y = data["G3"]

#Performing Train-Test-Split

from sklearn.ensemble import RandomForestClassifier
RFS = RandomForestClassifier(n_estimators=100,random_state=5)
RFS.
