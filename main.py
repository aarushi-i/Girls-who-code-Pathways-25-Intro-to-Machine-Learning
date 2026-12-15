import pandas as pd
import GWCutilities as util

pd.set_option('display.max_columns', None)
pd.set_option('max_colwidth', None)

print("\n-----\n")

#Create a variable to read the dataset
df=pd.read_csv('heartDisease_2020_sampling.csv')

print(
    "We will be performing data analysis on this Indicators of Heart Disease Dataset. Here is a sample of it: \n"
)

#Print the dataset's first five rows
print(df.head())

input("\n Press Enter to continue.\n")



#Data Cleaning

#Label encode the dataset
df=util.labelEncoder(df,["HeartDisease","GenHealth","Smoking","AlcoholDrinking","PhysicalActivity","AgeCategory"])


print("\nHere is a preview of the dataset after label encoding. \n")
print(df.head())

input("\nPress Enter to continue.\n")

#One hot encode the dataset
df=util.oneHotEncoder(df,["Race","Sex"])


print(
    "\nHere is a preview of the dataset after one hot encoding. This will be the dataset used for data analysis: \n"
)
print(df.head())

input("\nPress Enter to continue.\n")



#Creates and trains Decision Tree Model
from sklearn.model_selection import train_test_split

X=df.drop("HeartDisease",axis=1)
y=df["HeartDisease"]
X_train, X_test, y_train, y_test=train_test_split(X,y, random_state=1)


from sklearn.tree import DecisionTreeClassifier

clf=DecisionTreeClassifier(max_depth=10, class_weight="balanced")
clf=clf.fit(X_train,y_train)

#Test the model with the testing data set and prints accuracy score
test_predictions=clf.predict(X_test)

from sklearn.metrics import accuracy_score
test_acc=accuracy_score(y_test,test_predictions)
print(f"The accuracy with the testing data set of the Decision Tree is: {str(test_acc)}")



#Prints the confusion matrix
from sklearn.metrics import confusion_matrix
CM = confusion_matrix(y_test,test_predictions,labels=[1,0])
print(f"The confusion matrix of the tree is: {CM}")




#Test the model with the training data set and prints accuracy score
test_predictions=clf.predict(X_train)
test_acc=accuracy_score(y_train,test_predictions)
print(f"The accuracy with the training data set of the Decision Tree is: {str(test_acc)}")



input("\nPress Enter to continue.\n")



#Prints another application of Decision Trees and considerations
print("\nBelow is another application of decision trees and considerations for using them:\n")
print("We can use decision trees to improve the process of getting book recommemdations. Currently recommendations are very subjective to the person giving them, but with a large enough dataset the algorithm will be somewhat objective. Some factors to consider:Different people have different tastes so the number of features should be large, Some people spam ratings for books they really liked or disliked so there may be bias, and just because books are similar doesn't mean people who read one will enjoy the other.")




#Prints a text representation of the Decision Tree
print("\nBelow is a text representation of how the Decision Tree makes choices:\n")
util.printTree(clf, X.columns)
input("\nPress Enter to continue.\n")
