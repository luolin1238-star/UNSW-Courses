#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# load data
data = pd.read_csv("songs.csv")

# remove unwanted features
data = data.drop(columns=[
    "Artist Name",
    "Track Name",
    "key",
    "mode",
    "time_signature",
    "instrumentalness"
])

# keep only alternative (1) and metal (8)
data = data[data["Class"].isin([1, 8])].copy()

# metal = 1, alternative = -1
data["Class"] = data["Class"].map({
    8: 1,
    1: -1
})

# convert duration to minutes
mask = data["duration_in min/ms"] >= 100
data.loc[mask, "duration_in min/ms"] = (
    data.loc[mask, "duration_in min/ms"] / 60000
)

data = data.rename(
    columns={"duration_in min/ms": "duration_min"}
)

# remove missing values
data = data.dropna()

print("Number of rows:", len(data))

# features and labels
X_df = data.drop(columns=["Class"])
feature_names = X_df.columns.tolist()

X = X_df.to_numpy()
y = data["Class"].to_numpy()

# split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=17
)

# standardize
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# required output
print("First X_train:", X_train[0, :3])
print("Last X_train:", X_train[-1, :3])

print("First X_test:", X_test[0, :3])
print("Last X_test:", X_test[-1, :3])

print("First y_train:", y_train[0])
print("Last y_train:", y_train[-1])

print("First y_test:", y_test[0])
print("Last y_test:", y_test[-1])


# In[5]:


####Q2 e


# In[7]:


def reg_log_loss(W, C, X, y):

    c = W[0]
    w = W[1:]

    z = X @ w + c

    logistic_loss = np.sum(
        np.logaddexp(0, -y * z)
    )

    penalty = 0.5 * np.sum(w ** 2)

    return penalty + C * logistic_loss


# In[9]:


c = 0.6

w = 0.25 * np.ones(X_train.shape[1])

W = np.insert(w, 0, c)

result = reg_log_loss(
    W=W,
    C=0.001,
    X=X_train,
    y=y_train
)

print(result)


# In[11]:


####Q2 f


# In[13]:


from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.linear_model import LogisticRegression


def reg_log_fit(X, y, C):

    w0 = 0.1 * np.ones(X.shape[1])

    W0 = np.insert(w0, 0, -1.4)

    result = minimize(
        lambda W: reg_log_loss(W, C, X, y),
        W0,
        method="L-BFGS-B"
    )

    return result.x


# In[15]:


def sigmoid(z):

    z = np.asarray(z)

    result = np.empty_like(z, dtype=float)

    positive = z >= 0

    result[positive] = (
        1 / (1 + np.exp(-z[positive]))
    )

    exp_z = np.exp(z[~positive])

    result[~positive] = (
        exp_z / (1 + exp_z)
    )

    return result


# In[17]:


C = 0.5

W_hat = reg_log_fit(
    X_train,
    y_train,
    C
)

c_hat = W_hat[0]
w_hat = W_hat[1:]

train_p1 = sigmoid(
    X_train @ w_hat + c_hat
)

test_p1 = sigmoid(
    X_test @ w_hat + c_hat
)

train_probs = np.column_stack(
    [1 - train_p1, train_p1]
)

test_probs = np.column_stack(
    [1 - test_p1, test_p1]
)

train_loss_own = log_loss(
    y_train,
    train_probs,
    labels=[-1, 1]
)

test_loss_own = log_loss(
    y_test,
    test_probs,
    labels=[-1, 1]
)

print("Own train loss:", train_loss_own)
print("Own test loss:", test_loss_own)
print("Own intercept:", c_hat)


# In[19]:


model_lbfgs = LogisticRegression(
    C=0.5,
    l1_ratio=0,
    solver="lbfgs",
    tol=1e-6
)

model_lbfgs.fit(
    X_train,
    y_train
)

train_loss_lbfgs = log_loss(
    y_train,
    model_lbfgs.predict_proba(X_train)
)

test_loss_lbfgs = log_loss(
    y_test,
    model_lbfgs.predict_proba(X_test)
)

print("LBFGS train loss:", train_loss_lbfgs)
print("LBFGS test loss:", test_loss_lbfgs)
print("LBFGS intercept:", model_lbfgs.intercept_[0])


# In[21]:


model_liblinear = LogisticRegression(
    C=0.5,
    l1_ratio=0,
    solver="liblinear",
    tol=1e-6
)

model_liblinear.fit(
    X_train,
    y_train
)

train_loss_liblinear = log_loss(
    y_train,
    model_liblinear.predict_proba(X_train)
)

test_loss_liblinear = log_loss(
    y_test,
    model_liblinear.predict_proba(X_test)
)

print(
    "liblinear train loss:",
    train_loss_liblinear
)

print(
    "liblinear test loss:",
    test_loss_liblinear
)

print(
    "liblinear intercept:",
    model_liblinear.intercept_[0]
)


# In[23]:


####Q2 g


# In[25]:


import matplotlib.pyplot as plt

Cs = np.logspace(-3, 0, num=100)

coefficients = []

for C in Cs:

    model = LogisticRegression(
        C=C,
        l1_ratio=1,
        solver="liblinear"
    )

    model.fit(
        X_train,
        y_train
    )

    coefficients.append(
        model.coef_[0]
    )

coefficients = np.array(coefficients)

colors = [
    "red",
    "brown",
    "green",
    "blue",
    "orange",
    "pink",
    "purple",
    "grey",
    "black",
    "y"
]

for j, feature in enumerate(feature_names):

    plt.plot(
        np.log(Cs),
        coefficients[:, j],
        color=colors[j],
        label=feature
    )

plt.xlabel("log(C)")
plt.ylabel("Coefficient")
plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()


# In[ ]:


####Q2 h


# In[28]:


from sklearn.metrics import log_loss

Cs = np.logspace(-2, 1, num=25)

# first 20% of training data
n = 443

X_cv = X_train[:n]
y_cv = y_train[:n]

loocv_scores = []

for C in Cs:

    losses = []

    for i in range(n):

        mask = np.ones(
            n,
            dtype=bool
        )

        mask[i] = False

        model = LogisticRegression(
            C=C,
            l1_ratio=1,
            solver="liblinear"
        )

        model.fit(
            X_cv[mask],
            y_cv[mask]
        )

        probs = model.predict_proba(
            X_cv[i:i+1]
        )

        loss_i = log_loss(
            [y_cv[i]],
            probs,
            labels=[-1, 1]
        )

        losses.append(loss_i)

    loocv_scores.append(
        np.mean(losses)
    )

loocv_scores = np.array(loocv_scores)

best_index = np.argmin(
    loocv_scores
)

best_C = Cs[best_index]

best_score = loocv_scores[best_index]

print("Best C =", best_C)
print("Best LOOCV score =", best_score)


# In[29]:


plt.plot(
    Cs,
    loocv_scores
)

plt.xscale("log")

plt.scatter(
    best_C,
    best_score
)

plt.xlabel("C")
plt.ylabel("LOOCV score")

plt.show()


# In[ ]:




