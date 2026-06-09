from sklearn.datasets import fetch_openml
mnist=fetch_openml('mnist_784',version=1)
mnist.keys()
# here i anlyze thare are 70k row and 784 features these 70k are images and 784 are its feature which are pixel 1 to 784 as it is a 28x28 image
import matplotlib as mpl
import matplotlib.pyplot as plt
some_digit=x.iloc[0].to_numpy()
some_digit_image=some_digit.reshape(28,28)
plt.imshow(some_digit_image,cmap='binary')
plt.axis('off')
plt.show()
# here if i write some_digits=X[0] it throw a keyerror as In Scikit-Learn (specifically fetch_openml), data is often returned as a Pandas DataFrame by default.
# When you try to access the first row using X[0], Pandas thinks you are looking for a column named 0 so .iloc to grab 1st row with x as pandadataframe

from numpy import astype
import numpy as np
y=y.astype(np.uint8)
print(isinstance(y[0], (int, np.integer)))  #to know intiger or not

x_train,x_test,y_train,y_test=x[:60000],x[60000:],y[:60000],y[60000:]
y_train_5=(y_train==5)
y_test_5=(y_test==5)
# print(y_train_5)
from sklearn.linear_model import SGDClassifier

sgd_clf=SGDClassifier(random_state=42)
sgd_clf.fit(x_train,y_train_5)

sgd_clf.predict([x.iloc[1].to_numpy()])

sgd_clf.predict([x.iloc[69998].to_numpy()])

# PERFORMANCE MATRIX

# measuring acuracy using cross validation this technique sameas cross_val_score()
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

skfolds=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
for train_index,test_index in skfolds.split(x_train,y_train_5):
    clone_clf=clone(sgd_clf)
    x_train_folds=x_train.iloc[train_index]
    y_train_folds=y_train_5[train_index]
    x_test_folds=x_train.iloc[test_index]
    y_test_folds=y_train_5[test_index]

    clone_clf.fit(x_train_folds,y_train_folds)
    y_pred=clone_clf.predict(x_test_folds)
    n_correct=sum(y_pred == y_test_folds)
    print(n_correct/len(y_pred))


# using sklearn cross_val_score() fun to evaluate our sgd classifier model

from sklearn.model_selection import cross_val_score
cross_val_score(sgd_clf,x_train,y_train_5,cv=3,scoring='accuracy')

# we get acuracy of above 95 but acuracy is not always good for performance measure especialy when dealing with skewed data BELOW THE EDXAMPLE
from sklearn.base import BaseEstimator
class Never5Classifier(BaseEstimator):
  def fit(self,x,y=None):
    return self
  def predict(self,x):
    return np.zeros((len(x),1),dtype=bool)

never_5_clf=Never5Classifier()
cross_val_score(never_5_clf,x_train,y_train_5,cv=3,scoring='accuracy')


from sklearn.model_selection import cross_val_predict
y_train_pred=cross_val_predict(sgd_clf,x_train,y_train_5,cv=3)

from sklearn.metrics import confusion_matrix
confusion_matrix(y_train_5,y_train_pred)

from sklearn.metrics import precision_score,recall_score
precision_score(y_train_5,y_train_pred)

recall_score(y_train_5,y_train_pred)

from sklearn.metrics import f1_score
f1_score(y_train_5,y_train_pred)
