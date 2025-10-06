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
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y, test_size = 0.2, random_state = 2)

#ML Algorithm
from sklearn.ensemble import RandomForestClassifier
RFS = RandomForestClassifier(n_estimators=100,random_state=5)
RFS.fit(X_train,Y_train)
y_pred = RFS.predict(X_test)

#Printing Confusion Matrix and Accuracy
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score

matrix = confusion_matrix(Y_test,y_pred)
sns.heatmap(matrix, annot= True,fmt ='d')
plt.title("Confusion Matrix")
plt.xlabel("Predict")
plt.ylabel("Actual")
plt.show()

acc = accuracy_score(Y_test,y_pred)
print("By Percentage =",acc*100,"%")

print(classification_report(Y_test,y_pred))
