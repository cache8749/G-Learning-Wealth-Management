import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import torch.optim as optim
import pandas as pd
import scipy 
from G_learning_portfolio_opt import G_learning_portfolio_opt

def get_loss(trajs,
             num_steps, 
             benchmark_portf, 
             gamma, 
             num_risky_assets, 
             riskfree_rate, 
             expected_risky_returns, 
             Sigma_r, 
             x_vals_init, 
             max_iter_RL, 
             reward_params,
             beta, 
             num_trajs, 
             grad=False, 
             eps=1e-4,
             error_tol=0.0,
             free_params=(0,1,2,3),
             rolling=False,
             max_withdrawal=None):
  """
  Negative log-likelihood of the observed trajectories given reward_params = [lambda, omega, eta, rho].

  max_iter_RL and error_tol must be the values used by the G-learner that is being imitated: the
  covariance of the learned policy depends on the number of policy iterations. With error_tol=0 the
  number of iterations is fixed, which also makes the loss a smooth function of the parameters.

  rolling (use G_learning_rolling instead of G_learning) and max_withdrawal must match that G-learner as well.

  If grad=True, also returns the central-difference gradient w.r.t. reward_params. Entries that are not
  listed in free_params are left at zero, which saves two G-learning runs for each fixed parameter.
  """
  # trajs[n][t] is a state-action pair (x_t, u_t)
  data = torch.as_tensor(np.asarray(trajs[:num_trajs], dtype='float64'))
  data_xvals, data_uvals = data[:,:,0,:], data[:,:,1,:]

  def loss_at(params):
    G_learner = G_learning_portfolio_opt(num_steps,
                                         params,
                                         beta,
                                         benchmark_portf,
                                         gamma,
                                         num_risky_assets,
                                         riskfree_rate,
                                         expected_risky_returns,
                                         Sigma_r,
                                         x_vals_init,
                                         use_for_WM=True,
                                         max_withdrawal=max_withdrawal)
    with torch.no_grad():
      if rolling:
        G_learner.G_learning_rolling(error_tol, max_iter_RL)
      else:
        G_learner.G_learning(error_tol, max_iter_RL)
      return G_learner.neg_log_likelihood(data_xvals, data_uvals)

  reward_params = np.array(reward_params, dtype='float64')
  loss = loss_at(reward_params)
  if not grad:
    return loss

  loss_grad = np.zeros(len(reward_params))
  for j in free_params:
    # relative step, since lambda is ~1e-3 while the other parameters are ~1
    h = eps*max(abs(reward_params[j]), 1e-3)
    up, down = reward_params.copy(), reward_params.copy()
    up[j] += h
    down[j] -= h
    loss_grad[j] = (loss_at(up) - loss_at(down)).item()/(2.0*h)
  return loss, loss_grad
