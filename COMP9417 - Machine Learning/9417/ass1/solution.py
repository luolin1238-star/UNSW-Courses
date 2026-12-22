#!/usr/bin/env python
# coding: utf-8

# In[1]:


##Q1(a)
import numpy as np

A = np.array([
    [3, 2, 0, -1],
    [-1, 3, 0, 2],
    [0, -4, -2, 7]
], dtype=float)

b = np.array([3, 1, -4], dtype=float)

alpha = 0.01
gamma = 2
x = np.ones(4)

iterations = [x.copy()]

def grad_f(x):
    return A.T @ (A @ x - b) + gamma * x

while np.linalg.norm(grad_f(x)) >= 0.001:
    x = x - alpha * grad_f(x)
    iterations.append(x.copy())

for k in range(6):
    print(f"k = {k}, x(k) = {[round(v, 4) for v in iterations[k]]}")

print("...")

for k in range(len(iterations) - 5, len(iterations)):
    print(f"k = {k}, x(k) = {[round(v, 4) for v in iterations[k]]}")

x_star = np.linalg.solve(
    A.T @ A + gamma * np.eye(4),
    A.T @ b
)

print("True minimizer =", [round(v, 4) for v in x_star])
print("Final gradient norm =", np.linalg.norm(grad_f(x)))


# In[3]:


##Q1(b)
import numpy as np
import matplotlib.pyplot as plt

t_var = np.load("t_var.npy")
y_var = np.load("y_var.npy")


def create_W(p):
    W = np.zeros((p - 2, p))
    b = np.array([1, -2, 1])

    for i in range(p - 2):
        W[i, i:i+3] = b

    return W


def loss(beta, y, W, L):
    p = len(y)

    loss_val = (1 / (2 * p)) * np.sum((y - beta) ** 2) \
               + L * np.sum((W @ beta) ** 2)

    return loss_val


p = len(y_var)
L = 0.9

W = create_W(p)

beta_hat = np.linalg.solve(
    np.eye(p) + 2 * L * p * (W.T @ W),
    y_var
)

print("L(beta_hat) =", loss(beta_hat, y_var, W, L))

plt.plot(t_var, y_var, zorder=1, color='red', label='truth')
plt.plot(t_var, beta_hat, zorder=3, color='blue',
         linewidth=2, linestyle='--', label='fit')

plt.legend(loc='best')
plt.title(f"L(beta_hat) = {loss(beta_hat, y_var, W, L):.4f}")
plt.show()


# In[5]:


# Q1(e)

L = 0.001
p = len(y_var)
W = create_W(p)

# closed-form solution
beta_hat = np.linalg.solve(
    np.eye(p) + 2 * L * p * (W.T @ W),
    y_var
)

optimal_loss = loss(beta_hat, y_var, W, L)

step_sizes = [0.001, 0.005, 0.01,
              0.05, 0.1, 0.3,
              0.6, 1.2, 2]

fig, axes = plt.subplots(3, 3, figsize=(12, 10))

for ax, alpha in zip(axes.flat, step_sizes):

    beta = np.ones(p)
    deltas = []

    for k in range(1000):

        delta = loss(beta, y_var, W, L) - optimal_loss
        deltas.append(delta)

        gradient = (beta - y_var) / p + \
                   2 * L * (W.T @ (W @ beta))

        beta = beta - alpha * gradient

    ax.plot(deltas)
    ax.set_title(f"alpha = {alpha}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Delta")

plt.tight_layout()
plt.show()


# In[7]:


# Q1(f)

L = 0.001
p = len(y_var)
W = create_W(p)

beta_hat = np.linalg.solve(
    np.eye(p) + 2 * L * p * (W.T @ W),
    y_var
)

optimal_loss = loss(beta_hat, y_var, W, L)

step_sizes = [0.001, 0.005, 0.01,
              0.05, 0.1, 0.3,
              0.6, 1.2, 2]

fig, axes = plt.subplots(3, 3, figsize=(12, 10))

for ax, alpha in zip(axes.flat, step_sizes):

    beta = np.ones(p)
    deltas = []

    # 4 epochs = 4p updates
    for k in range(4 * p):

        deltas.append(
            loss(beta, y_var, W, L) - optimal_loss
        )

        j = k % p

        gradient = 2 * L * (W.T @ (W @ beta))
        gradient[j] += beta[j] - y_var[j]

        beta = beta - alpha * gradient

    ax.plot(deltas)
    ax.set_title(f"alpha = {alpha}")
    ax.set_xlabel("Update")
    ax.set_ylabel("Delta")

plt.tight_layout()
plt.show()


# In[9]:


# Q1(h)

lambdas = np.logspace(-4, 2, 31)

def cv_score(L):
    S = np.linalg.inv(
        np.eye(p) + 2 * L * p * (W.T @ W)
    )

    beta_hat = S @ y_var

    residuals = (y_var - beta_hat) / (1 - np.diag(S))

    return np.mean(residuals ** 2), beta_hat, S


# calculate CV scores
cv_scores = []

for L in lambdas:
    score, _, _ = cv_score(L)
    cv_scores.append(score)

cv_scores = np.array(cv_scores)

best_index = np.argmin(cv_scores)
best_L = lambdas[best_index]
best_cv = cv_scores[best_index]

cv_09, beta_09, S_09 = cv_score(0.9)
_, beta_best, S_best = cv_score(best_L)

print("Best lambda =", best_L)
print("Best CV =", best_cv)
print("CV(0.9) =", cv_09)


# In[11]:


# check lambda = 0.001
L = 0.001
cv_001, beta_001, S_001 = cv_score(L)

indices = [0, p // 2, p - 1]

for j in indices:

    D = np.eye(p)
    D[j, j] = 0

    A = D + 2 * L * p * (W.T @ W)

    direct_beta = np.linalg.solve(
        A,
        D @ y_var
    )

    direct_pred = direct_beta[j]

    shortcut_pred = (
        y_var[j]
        - (y_var[j] - beta_001[j])
        / (1 - S_001[j, j])
    )

    diff = abs(direct_pred - shortcut_pred)

    print(j, direct_pred, shortcut_pred, diff)


# In[13]:


plt.plot(lambdas, cv_scores)

plt.xscale("log")

plt.scatter(best_L, best_cv, label="Selected lambda")
plt.scatter(0.9, cv_09, label="lambda = 0.9")

plt.xlabel("lambda")
plt.ylabel("CV score")
plt.legend()
plt.show()


# In[15]:


plt.plot(t_var, y_var, label="observations")

plt.plot(
    t_var,
    beta_best,
    label=f"lambda = {best_L}"
)

plt.plot(
    t_var,
    beta_09,
    label="lambda = 0.9"
)

plt.xlabel("t")
plt.ylabel("value")
plt.legend()
plt.show()


# In[17]:


# Q1(i)

rng = np.random.default_rng(9417)

p_sim = 200
s = np.arange(p_sim) / (p_sim - 1)

beta_star = np.sin(4 * np.pi * s) + 0.5 * s

Y = beta_star[None, :] + \
    0.3 * rng.standard_normal((100, p_sim))

W_sim = create_W(p_sim)

lambdas = np.logspace(-4, 2, 31)

cv_errors = []
fixed_errors = []
oracle_errors = []

for y in Y:

    reconstruction_errors = []
    cv_scores = []

    for L in lambdas:

        S = np.linalg.inv(
            np.eye(p_sim)
            + 2 * L * p_sim * (W_sim.T @ W_sim)
        )

        beta_hat = S @ y

        # reconstruction error
        R = np.mean((beta_hat - beta_star) ** 2)
        reconstruction_errors.append(R)

        # CV score
        residual = (y - beta_hat) / (1 - np.diag(S))
        cv = np.mean(residual ** 2)
        cv_scores.append(cv)

    reconstruction_errors = np.array(reconstruction_errors)
    cv_scores = np.array(cv_scores)

    # CV-selected lambda
    cv_index = np.argmin(cv_scores)
    cv_errors.append(reconstruction_errors[cv_index])

    # fixed lambda = 0.001
    fixed_index = np.argmin(abs(lambdas - 0.001))
    fixed_errors.append(
        reconstruction_errors[fixed_index]
    )

    # oracle
    oracle_index = np.argmin(reconstruction_errors)
    oracle_errors.append(
        reconstruction_errors[oracle_index]
    )


print("CV-selected:",
      np.mean(cv_errors))

print("Fixed 0.001:",
      np.mean(fixed_errors))

print("Oracle:",
      np.mean(oracle_errors))


# In[ ]:




