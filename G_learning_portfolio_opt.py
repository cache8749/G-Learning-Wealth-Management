import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import pandas as pd
import scipy 

# Define the G-learning portfolio optimization class
class G_learning_portfolio_opt:
    
    def __init__(self, 
                 num_steps,
                 params,
                 beta,
                 benchmark_portf,
                 gamma, 
                 num_risky_assets,
                 riskfree_rate,
                 exp_returns, # array of shape num_steps x num_stocks
                 Sigma_r,     # covariance matrix of returns of risky assets
                 init_x_vals, # array of initial asset position values (num_risky_assets + 1)
                 use_for_WM = True, # use for wealth management tasks
                 max_withdrawal = None): # max fraction of the portfolio that can be withdrawn per step (None = no limit)

                
        self.num_steps = num_steps
        self.num_assets = num_risky_assets + 1 # exp_returns.shape[1]
        
        self.lambd = torch.tensor(params[0], requires_grad=False, dtype=torch.float64)
        self.Omega_mat = params[1] * torch.eye(self.num_assets,dtype=torch.float64)
        #self.Omega_mat = torch.tensor(Omega_mat,requires_grad=False, dtype=torch.float64)
        self.eta = torch.tensor(params[2], requires_grad=False, dtype=torch.float64)
        self.rho = torch.tensor(params[3], requires_grad=False, dtype=torch.float64)
        self.beta = torch.tensor(beta, requires_grad=False, dtype=torch.float64)
        
        self.gamma = gamma
        self.use_for_WM = use_for_WM
        assert max_withdrawal is None or 0 <= max_withdrawal < 1
        self.max_withdrawal = max_withdrawal
        
        self.num_risky_assets = num_risky_assets
        self.r_f = riskfree_rate
        
        
        assert exp_returns.shape[0] == self.num_steps
        assert Sigma_r.shape[0] == Sigma_r.shape[1]
        assert Sigma_r.shape[0] == num_risky_assets # self.num_assets
        
        self.Sigma_r_np = Sigma_r # array of shape num_stocks x num_stocks
        
        self.reg_mat = 1e-3*torch.eye(self.num_assets, dtype=torch.float64)
        
        # arrays of returns for all assets including the risk-free asset
        # array of shape num_steps x (num_stocks + 1) 
        self.exp_returns_np = np.hstack((self.r_f * np.ones(self.num_steps).reshape((-1,1)), exp_returns))
                                      
        # make block-matrix Sigma_r_tilde with Sigma_r_tilde[0,0] = 0, and equity correlation matrix inside
        self.Sigma_r_tilde_np = np.zeros((self.num_assets, self.num_assets))
        self.Sigma_r_tilde_np[1:,1:] = self.Sigma_r_np
            
        # make Torch tensors  
        self.exp_returns = torch.tensor(self.exp_returns_np,requires_grad=False, dtype=torch.float64)
        self.Sigma_r = torch.tensor(Sigma_r,requires_grad=False, dtype=torch.float64)
        self.Sigma_r_tilde = torch.tensor(self.Sigma_r_tilde_np,requires_grad=False, dtype=torch.float64)
        
        self.benchmark_portf = torch.tensor(benchmark_portf, requires_grad=False, dtype=torch.float64)
        
        # asset holding values for all times. Initialize with initial values, 
        # values for the future times will be expected values 
        self.x_vals_np = np.zeros((self.num_steps, self.num_assets))
        self.x_vals_np[0,:] = init_x_vals 
        
        # Torch tensor
        self.x_vals = torch.tensor(self.x_vals_np)
                
        # allocate memory for coefficients of R-, F- and G-functions
        with torch.no_grad():
            self.F_xx = torch.zeros(self.num_steps, self.num_assets, self.num_assets, dtype=torch.float64,
                                    requires_grad=True)
            self.F_x = torch.zeros(self.num_steps, self.num_assets, dtype=torch.float64,
                                   requires_grad=True)
            self.F_0 = torch.zeros(self.num_steps,dtype=torch.float64,requires_grad=True)

            self.Q_xx = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.Q_uu = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.Q_ux = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.Q_x = torch.zeros(self.num_steps, self.num_assets,dtype=torch.float64,requires_grad=True)
            self.Q_u = torch.zeros(self.num_steps, self.num_assets,dtype=torch.float64,requires_grad=True)
            self.Q_0 = torch.zeros(self.num_steps,dtype=torch.float64,requires_grad=True)

            self.R_xx = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.R_uu = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.R_ux = torch.zeros(self.num_steps, self.num_assets, self.num_assets,dtype=torch.float64,
                                    requires_grad=True)
            self.R_x = torch.zeros(self.num_steps, self.num_assets,dtype=torch.float64,requires_grad=True)
            self.R_u = torch.zeros(self.num_steps, self.num_assets,dtype=torch.float64,requires_grad=True)
            self.R_0 = torch.zeros(self.num_steps,dtype=torch.float64,requires_grad=True)

        
        self.reset_prior_policy()
        
        # the list of adjustable model parameters:
        self.model_params = [self.lambd, self.beta, self.Omega_mat, self.eta]  
#                              self.exp_returns, self.Sigma_r_tilde,self.Sigma_prior_inv, self.u_bar_prior]
        
        
        # expected cash installment for all steps
        self.expected_c_t = torch.zeros(self.num_steps,dtype=torch.float64)
        
        # realized values of the target portfolio
        self.realized_target_portf = np.zeros(self.num_steps,dtype=np.float64)
        
        # expected portfolio values for all times
        self.expected_portf_val = torch.zeros(self.num_steps,dtype=torch.float64)
        
        # the first value is the sum of initial position values
        self.expected_portf_val[0] = self.x_vals[0,:].sum()

    def reset_prior_policy(self):
        # initialize time-dependent parameters of prior policy 
        self.u_bar_prior = torch.zeros(self.num_steps,self.num_assets,requires_grad=False,
                                       dtype=torch.float64)
        self.v_bar_prior =  torch.zeros(self.num_steps, self.num_assets, self.num_assets,requires_grad=False,
                                        dtype=torch.float64)
        self.Sigma_prior =  torch.zeros(self.num_steps, self.num_assets, self.num_assets,requires_grad=False,
                                        dtype=torch.float64)
        self.Sigma_prior_inv = torch.zeros(self.num_steps, self.num_assets, self.num_assets,requires_grad=False,
                                        dtype=torch.float64)
        
        # make each time elements of v_bar_prior and Sigma_prior proportional to the unit matrix
        for t in range(self.num_steps):
            self.v_bar_prior[t,:,:] = 0.1 * torch.eye(self.num_assets).clone()
            self.Sigma_prior[t,:,:] = 0.1 * torch.eye(self.num_assets).clone()
            self.Sigma_prior_inv[t,:,:] = 10.0 * torch.eye(self.num_assets).clone() # np.linalg.inv(self.Sigma_prior[t,:,:])
    
    def compute_reward_fun(self):
        """
        Compute coefficients R_xx, R_ux, etc. for all steps
        """
        for t in range(0, self.num_steps):
            
            one_plus_exp_ret = torch.ones(self.num_assets,dtype=torch.float64) + self.exp_returns[t,:]
            benchmark_portf = self.benchmark_portf[t]
            Sigma_hat = self.Sigma_r_tilde + torch.ger(one_plus_exp_ret, one_plus_exp_ret)
            
            one_plus_exp_ret_by_one = torch.ger(one_plus_exp_ret,torch.ones(self.num_assets,dtype=torch.float64))
            one_plus_exp_ret_by_one_T = one_plus_exp_ret_by_one.t()     
            one_one_T_mat = torch.ones(self.num_assets,self.num_assets)

            with torch.no_grad():
                self.R_xx[t,:,:] = (-self.lambd.clone()*(self.eta.clone()**2)*(self.rho.clone()**2)*one_one_T_mat
                                     + 2*self.lambd.clone()*self.eta.clone()*self.rho.clone()*one_plus_exp_ret_by_one
                                     - self.lambd.clone()*Sigma_hat)

                self.R_ux[t,:,:] = (2*self.lambd.clone()*self.eta.clone()*self.rho.clone()*one_plus_exp_ret_by_one
                                     - 2*self.lambd.clone()*Sigma_hat)

                self.R_uu[t,:,:] = - self.lambd.clone() * Sigma_hat - self.Omega_mat.clone()

                self.R_x[t,:] =  (-2*self.lambd.clone()*self.eta.clone()*self.rho.clone()*(1-self.rho.clone())*benchmark_portf *
                                     torch.ones(self.num_assets,dtype=torch.float64)
                                     + 2*self.lambd.clone()*(1-self.rho.clone())*benchmark_portf * one_plus_exp_ret)

                self.R_u[t,:] = (2*self.lambd.clone()*(1-self.rho.clone())*benchmark_portf * one_plus_exp_ret
                                 - torch.ones(self.num_assets,dtype=torch.float64))

                self.R_0[t] = - self.lambd.clone()*((1-self.rho.clone())**2) * (benchmark_portf**2)
                
         
    def project_cash_injections(self):
        """
        Compute the expected asset positions at the start of each step, and the expected cash injection at each step.
        This assumes that the policy is trained.
        """
        for t in range(self.num_steps):  # the initial positions x_vals[0] are given

            # mean action of the time-t policy, given the expected positions at the start of step t
            delta_x_t = (self.u_bar_prior[t,:] + self.v_bar_prior[t,:,:].mv(self.x_vals[t,:])).detach()
            self.expected_c_t[t] = delta_x_t.sum()
            self.expected_portf_val[t] = self.x_vals[t,:].sum()

            # grow using the expected return
            if t < self.num_steps - 1:
                self.x_vals[t+1,:] = (1 + self.exp_returns[t,:])*(self.x_vals[t,:] + delta_x_t)

    def set_terminal_conditions(self):
        """
        set the terminal condition for the F-function
        """
        
        # the auxiliary quantity to perform matrix calculations
        one_plus_exp_ret = torch.ones(self.num_assets,dtype=torch.float64) + self.exp_returns[-1,:]
        
        
        # Compute the reward function for all steps (only the last step is needed for this functions, while 
        # values for other time steps will be used in other functions)
        self.compute_reward_fun()
        
        if self.use_for_WM:

            Sigma_hat = self.Sigma_r_tilde + torch.ger(one_plus_exp_ret, one_plus_exp_ret)
            Sigma_hat_inv = torch.inverse(Sigma_hat + self.reg_mat)
            
            Sigma_tilde = Sigma_hat + (1/self.lambd)*self.Omega_mat.clone()
            #Sigma_tilde_inv = torch.pinverse(Sigma_tilde)
            Sigma_tilde_inv = torch.inverse(Sigma_tilde + self.reg_mat)
            
            Sigma_hat_sigma_tilde = Sigma_hat.mm(Sigma_tilde)
            Sigma_tilde_inv_sig_hat = Sigma_tilde_inv.mm(Sigma_hat)
            Sigma_tilde_sigma_hat = Sigma_tilde.mm(Sigma_hat)
            
            Sigma_hat_Sigma_tilde_inv = Sigma_hat.mm(Sigma_tilde_inv)
            Sigma_3_plus_omega = self.lambd*Sigma_tilde_inv.mm(Sigma_hat_Sigma_tilde_inv) + self.Omega_mat.clone()    
                             
            one_plus_exp_ret_by_one = torch.ger(one_plus_exp_ret,torch.ones(self.num_assets,dtype=torch.float64))
            one_plus_exp_ret_by_one_T = one_plus_exp_ret_by_one.t()     
            one_one_T_mat = torch.ones(self.num_assets,self.num_assets)
            
            Sigma_tilde_inv_t_R_ux = Sigma_tilde_inv.t().mm(self.R_ux[-1,:,:].clone())
            Sigma_tilde_inv_t_R_uu = Sigma_tilde_inv.t().mm(self.R_uu[-1,:,:].clone())
            Sigma_tilde_inv_t_R_u = Sigma_tilde_inv.t().mv(self.R_u[-1,:].clone())
            
            Sigma_tilde_inv_R_u = Sigma_tilde_inv.mv(self.R_u[-1,:].clone())
            Sigma_tilde_inv_R_ux = Sigma_tilde_inv.mm(self.R_ux[-1,:,:].clone())
            Sigma_tilde_inv_t_R_uu = Sigma_tilde_inv.mm(self.R_uu[-1,:,:].clone())

            with torch.no_grad():
            # though the action at the last step is deterministic, we can feed 
            # parameters of the prior with these values                     
              
                self.u_bar_prior[-1,:]   = (1/(2 * self.lambd.clone()))* Sigma_tilde_inv.clone().mv(self.R_u[-1,:].clone())
                self.v_bar_prior[-1,:,:] = (1/(2 * self.lambd.clone()))* Sigma_tilde_inv.clone().mm(self.R_ux[-1,:,:].clone())

                # First compute the coefficients of the reward function at the last step


                # the coefficients of F-function for the last step

                # F_xx
                self.F_xx[-1,:,:] = (self.R_xx[-1,:,:].clone()
                                     + (1/(2*self.lambd.clone()))* self.R_ux[-1,:,:].clone().t().mm(Sigma_tilde_inv_t_R_ux)
                                     + (1/(4*self.lambd.clone()**2))* self.R_ux[-1,:,:].clone().t().mm(
                                          Sigma_tilde_inv_t_R_uu.clone().mm(Sigma_tilde_inv.clone().mm(self.R_ux[-1,:,:].clone())))
                                    )
                # keep F_xx symmetric (see update_F_params)
                self.F_xx[-1,:,:] = 0.5*(self.F_xx[-1,:,:] + self.F_xx[-1,:,:].t()).clone()

                # F_x
                self.F_x[-1,:] = (self.R_x[-1,:].clone()
                                     + (1/(self.lambd.clone()))* self.R_ux[-1,:,:].clone().t().mv(Sigma_tilde_inv_t_R_u.clone())
                                     + (1/(2*self.lambd.clone()**2))* self.R_ux[-1,:,:].clone().t().mv(
                                          Sigma_tilde_inv_t_R_uu.clone().mv(Sigma_tilde_inv_R_u.clone()))
                                )



                # F_0
                self.F_0[-1] = (self.R_0[-1].clone()
                                +  (1/(2*self.lambd.clone()))* self.R_u[-1,:].clone().dot(Sigma_tilde_inv_R_u.clone())
                                + (1/(4*self.lambd.clone()**2))* self.R_u[-1,:].clone().dot(
                                    Sigma_tilde_inv_t_R_uu.clone().mv(Sigma_tilde_inv_R_u.clone()))
                               )

                # for the Q-function at the last step:
                self.Q_xx[-1,:,:] = self.R_xx[-1,:,:].clone()
                self.Q_ux[-1,:,:] = self.R_ux[-1,:,:].clone()
                self.Q_uu[-1,:,:] = self.R_uu[-1,:,:].clone()
                self.Q_u[-1,:] = self.R_u[-1,:].clone()
                self.Q_x[-1,:] = self.R_x[-1,:].clone()
                self.Q_0[-1] = self.R_0[-1].clone()
            
            
            
            
                
    def G_learning(self, err_tol, max_iter):
        """
        find the optimal policy for the time dependent policy
        
        """   
        # set terminal conditions
        self.set_terminal_conditions()
        
        # allocate iteration numbers for all steps
        self.iter_counts = np.zeros(self.num_steps)
        
        # iterate over time steps backward
        for t in range(self.num_steps-2,-1,-1):
            self.step_G_learning(t, err_tol, max_iter)
            
    def G_learning_rolling(self, err_tol, max_iter):
        """
        Find the policy without looking ahead. exp_returns[t] is the forecast for step t that is available when
        the time-t decision is made. G_learning() uses the forecasts of all steps at once, so its time-t policy
        depends on forecasts that are only made later. Here the problem is solved again at each step t over the
        remaining horizon, with the time-t forecast held constant, and only the time-t policy is kept.

        Only the policy (u_bar_prior, v_bar_prior, Sigma_prior, Sigma_prior_inv) is set, not the F- and Q-functions.
        """
        self.reset_prior_policy()
        for t in range(self.num_steps):
            horizon = self.num_steps - t
            sub = G_learning_portfolio_opt(horizon,
                                           [self.lambd.item(), self.Omega_mat[0,0].item(), self.eta.item(), self.rho.item()],
                                           self.beta.item(),
                                           self.benchmark_portf[t:].numpy(),
                                           self.gamma,
                                           self.num_risky_assets,
                                           self.r_f,
                                           np.tile(self.exp_returns_np[t,1:], (horizon,1)),
                                           self.Sigma_r_np,
                                           self.x_vals_np[0,:],
                                           use_for_WM=self.use_for_WM)
            with torch.no_grad():
                sub.G_learning(err_tol, max_iter)
            for name in ('u_bar_prior', 'v_bar_prior', 'Sigma_prior', 'Sigma_prior_inv'):
                getattr(self, name)[t] = getattr(sub, name)[0].detach()

    def apply_cash_limit(self, x_t, u_t):
        """
        Limit the net withdrawal -sum(u_t) to max_withdrawal * sum(x_t). If the limit is exceeded, the same dollar
        amount is added to every trade, which is the smallest change of u_t that satisfies the limit.
        The policy itself is optimized without the limit. x_t, u_t - numpy arrays of length num_assets
        """
        if self.max_withdrawal is None:
            return u_t
        excess = -self.max_withdrawal * x_t.sum() - u_t.sum()
        return u_t + max(excess, 0.0) / self.num_assets

    def step_G_learning(self, t, err_tol, max_iter):
        """
        Perform one step of backward iteration for G-learning self-consistent equations
        This should start from step t = num_steps - 2 (i.e. from a step that is before the last one)
        """
            
        # make matrix Sigma_hat_t        
        one_plus_exp_ret = torch.ones(self.num_assets,dtype=torch.float64) + self.exp_returns[t,:]
        Sigma_hat_t = self.Sigma_r_tilde + torch.ger(one_plus_exp_ret, one_plus_exp_ret)
        
        # matrix A_t = diag(1 + r_bar_t)
        A_t = torch.diag(torch.ones(self.num_assets,dtype=torch.float64) + self.exp_returns[t,:])
                    
        # update parameters of Q_function using next-step F-function values
        self.update_Q_params(t, A_t,Sigma_hat_t)
             
        # With err_tol <= 0 the number of iterations is fixed at max_iter. Q does not change within a step,
        # so the first max_iter-1 policy updates can be summed exactly instead of being looped over.
        if err_tol <= 0 and max_iter > 1:
            self.skip_policy_updates(t, max_iter - 1)
            self.iter_counts[t] = max_iter - 1

        # iterate between policy evaluation and policy improvement  
        while self.iter_counts[t] < max_iter:
                
            curr_u_bar_prior = self.u_bar_prior[t,:].clone()  
            curr_v_bar_prior = self.v_bar_prior[t,:,:].clone()     
                
            # compute parameters of F-function for this step from parameters of Q-function
            self.update_F_params(t) 
              
            # Policy iteration step: update parameters of the prior policy distribution
            # with given Q- and F-function parameters
            self.update_policy_params(t)    
            
            # difference between the current value of u_bar_prior and the previous one
            err_u_bar = torch.sum((curr_u_bar_prior - self.u_bar_prior[t,:])**2)
            
            # divide by num_assets in err_v_bar to get both errors on a comparable scale
            err_v_bar = (1/self.num_assets)*torch.sum((curr_v_bar_prior - self.v_bar_prior[t,:,:])**2)
            
            # choose the difference from the previous iteration as the maximum of the two errors
            tol = torch.max(err_u_bar, err_v_bar)  # tol = 0.5*(err_u_bar + err_v_bar)
            
            self.iter_counts[t] += 1
            # Repeat the calculation of Q- and F-values
            if tol <= err_tol:
                break
                
            
    def update_Q_params(self,t, A_t,Sigma_hat_t):
        """
        update the current (time-t) parameters of Q-function from (t+1)-parameters of F-function
        """ 
                
        ones = torch.ones(self.num_assets,dtype=torch.float64)    
        one_plus_exp_ret = torch.ones(self.num_assets,dtype=torch.float64) + self.exp_returns[t,:]

        with torch.no_grad():
            self.Q_xx[t,:,:] = (self.R_xx[t,:,:].clone()
                                + self.gamma *( (A_t.clone().mm(self.F_xx[t+1,:,:].clone())).mm(A_t.clone())
                                               + self.Sigma_r_tilde.clone() * self.F_xx[t+1,:,:].clone() ) )


            self.Q_ux[t,:,:] = (self.R_ux[t,:,:].clone()
                                + 2 * self.gamma *( (A_t.clone().mm(self.F_xx[t+1,:,:].clone())).mm(A_t.clone())
                                               + self.Sigma_r_tilde.clone() * self.F_xx[t+1,:,:].clone() )
                               )

            self.Q_uu[t,:,:] = (self.R_uu[t,:,:].clone()
                                + self.gamma *( (A_t.clone().mm(self.F_xx[t+1,:,:].clone())).mm(A_t.clone())
                                               + self.Sigma_r_tilde.clone() * self.F_xx[t+1,:,:].clone() )
                               )  # note: R_uu already contains -Omega, so it must not be subtracted again


            self.Q_x[t,:] = self.R_x[t,:].clone() + self.gamma * A_t.clone().mv(self.F_x[t+1,:].clone())
            self.Q_u[t,:] = self.R_u[t,:].clone() + self.gamma * A_t.clone().mv(self.F_x[t+1,:].clone())
            self.Q_0[t]   = self.R_0[t].clone() + self.gamma * self.F_0[t+1].clone()


        
    def update_F_params(self,t):
        """
        update the current (time-t) parameters of F-function from t-parameters of G-function
        This is a policy evaluation step: it uses the current estimations of the mean parameters of the policy
        
        """
        
        # produce auxiliary parameters U_t, W_t, Sigma_tilde_t
        U_t = (self.beta.clone() * self.Q_ux[t,:,:].clone() 
               + self.Sigma_prior_inv[t,:,:].clone().mm(self.v_bar_prior[t,:,:].clone()))
        W_t = (self.beta.clone() * self.Q_u[t,:].clone() 
               +  self.Sigma_prior_inv[t,:,:].clone().mv(self.u_bar_prior[t,:]).clone())
        Sigma_p_bar =  self.Sigma_prior_inv[t,:,:].clone() - 2 * self.beta.clone() * self.Q_uu[t,:,:].clone()
        Sigma_p_bar_inv = torch.inverse(Sigma_p_bar)
        
        # update parameters of F-function
        with torch.no_grad():
            self.F_xx[t,:,:] = self.Q_xx[t,:,:].clone() + (1/(2*self.beta.clone()))*(U_t.t().mm(Sigma_p_bar_inv.clone().mm(U_t))
                                        - self.v_bar_prior[t,:,:].clone().t().mm(
                                            self.Sigma_prior_inv[t,:,:].clone().mm(self.v_bar_prior[t,:,:].clone())))
            # R_xx is not symmetric, but Q_ux = R_ux + 2*gamma*(...) is only valid for symmetric F_xx.
            # Symmetrizing leaves the quadratic form x^T F_xx x unchanged.
            self.F_xx[t,:,:] = 0.5*(self.F_xx[t,:,:] + self.F_xx[t,:,:].t()).clone()


            self.F_x[t,:] = self.Q_x[t,:].clone() + (1/self.beta.clone())*(U_t.t().mv(Sigma_p_bar_inv.clone().mv(W_t))
                                        - self.v_bar_prior[t,:,:].clone().t().mv(
                                            self.Sigma_prior_inv[t,:,:].clone().mv(self.u_bar_prior[t,:].clone())))


            self.F_0[t] = self.Q_0[t].clone() + ( (1/(2*self.beta.clone()))*(W_t.dot(Sigma_p_bar_inv.clone().mv(W_t))
                                        - self.u_bar_prior[t,:].clone().dot(
                                            self.Sigma_prior_inv[t,:,:].clone().mv(self.u_bar_prior[t,:].clone())))
                                        - (1/(2*self.beta.clone())) * (torch.linalg.slogdet(Sigma_p_bar)[1]
                                                           - torch.linalg.slogdet(self.Sigma_prior_inv[t,:,:])[1]) )
        
        
        
    def skip_policy_updates(self, t, k):
        """
        Apply k iterations of update_policy_params at once. Each iteration adds -2*beta*Q_uu to the precision P,
        beta*Q_u to P*u_bar, and beta*Q_ux to P*v_bar, so k iterations add k times these amounts.
        """
        P_old = self.Sigma_prior_inv[t,:,:].clone()
        P_new = P_old - 2 * k * self.beta * self.Q_uu[t,:,:]
        Sigma_new = torch.inverse(P_new)
        self.u_bar_prior[t,:] = Sigma_new.mv(P_old.mv(self.u_bar_prior[t,:]) + k * self.beta * self.Q_u[t,:])
        self.v_bar_prior[t,:,:] = Sigma_new.mm(P_old.mm(self.v_bar_prior[t,:,:]) + k * self.beta * self.Q_ux[t,:,:])
        self.Sigma_prior[t,:,:] = Sigma_new
        self.Sigma_prior_inv[t,:,:] = P_new

    def update_policy_params(self,t):
        """
        update parameters of the Gaussian policy using current coefficients of the F- and G-functions
        """
        
        new_Sigma_prior_inv = self.Sigma_prior_inv[t,:,:].clone() - 2 * self.beta.clone() * self.Q_uu[t,:,:].clone()
        
        Sigma_prior_new = torch.inverse(new_Sigma_prior_inv)
        
        # update parameters using the previous value of Sigma_prior_inv
        self.u_bar_prior[t,:] = Sigma_prior_new.mv(self.Sigma_prior_inv[t,:,:].clone().mv(self.u_bar_prior[t,:].clone())
                                              + self.beta.clone() * self.Q_u[t,:].clone())
        
        
        self.v_bar_prior[t,:,:] = Sigma_prior_new.clone().mm(self.Sigma_prior_inv[t,:,:].clone().mm(self.v_bar_prior[t,:,:].clone())
                                              + self.beta.clone() * self.Q_ux[t,:,:].clone())
        
        # and then assign the new inverse covariance for the prior for the next iteration
        self.Sigma_prior[t,:,:] = Sigma_prior_new.clone()
        self.Sigma_prior_inv[t,:,:] = new_Sigma_prior_inv.clone()
        
        # also assign the same values for the previous time step
        if t > 0:
            self.Sigma_prior[t-1,:,:] = self.Sigma_prior[t,:,:].clone()
            self.u_bar_prior[t-1,:] = self.u_bar_prior[t,:].clone()
            self.v_bar_prior[t-1,:,:] = self.v_bar_prior[t,:,:].clone()
            
    def neg_log_likelihood(self, x_vals, u_vals):
        """
        Exact negative log-likelihood of observed actions under the trained Gaussian policy
        pi(u_t|x_t) = N(u_bar_t + v_bar_t x_t, Sigma_t), summed over trajectories and steps.

        This equals -sum[ log pi_0 + beta*(G - F) ]. The log pi_0 term cannot be dropped because
        G_learning() updates pi_0 iteratively, so that it depends on the reward parameters.

        If max_withdrawal is set, actions at the limit are treated as censored: the action drawn from the policy was
        u_t - a for some unknown shift a >= 0 (see apply_cash_limit), which is integrated out analytically.

        x_vals, u_vals - tensors of shape num_trajs x num_steps x num_assets
        """
        nll = 0.0
        for t in range(self.num_steps):
            mean = self.u_bar_prior[t,:] + x_vals[:,t,:].mm(self.v_bar_prior[t,:,:].t())
            resid = u_vals[:,t,:] - mean
            prec = self.Sigma_prior_inv[t,:,:]
            nll = nll + 0.5*((resid.mm(prec)*resid).sum()
                             + resid.shape[0]*(self.num_assets*np.log(2*np.pi)
                                               - torch.linalg.slogdet(prec)[1]))
            if self.max_withdrawal is not None:
                wealth = x_vals[:,t,:].sum(1)
                at_limit = u_vals[:,t,:].sum(1) <= -self.max_withdrawal*wealth + 1e-9*(1 + wealth.abs())
                k = prec.sum()
                b = resid[at_limit].mm(prec).sum(1)
                nll = nll - (b**2/(2*k) + 0.5*torch.log(2*np.pi/k)
                             + torch.special.log_ndtr(b/torch.sqrt(k))).sum()
        return nll

    def compute_reward_on_traj(self,
                              t,
                              x_t, u_t):
        """
        Given time t and corresponding values of vectors x_t, u_t, compute the total reward for this step
        """
        
        aux_xx = x_t.dot(self.R_xx[t,:,:].clone().mv(x_t))
        aux_ux = u_t.dot(self.R_ux[t,:,:].clone().mv(x_t))
        aux_uu = u_t.dot(self.R_uu[t,:,:].clone().mv(u_t))
        aux_x = x_t.dot(self.R_x[t,:].clone())
        aux_u = u_t.dot(self.R_u[t,:].clone())
        aux_0 = self.R_0[t].clone()
        
        return aux_xx + aux_ux + aux_uu + aux_x + aux_u + aux_0
    
    def compute_G_fun_on_traj(self,
                              t,
                              x_t, u_t):
        """
        Given time t and corresponding values of vectors x_t, u_t, compute the total reward for this step
        """
        
        aux_xx = x_t.dot(self.Q_xx[t,:,:].clone().mv(x_t))
        aux_ux = u_t.dot(self.Q_ux[t,:,:].clone().mv(x_t))
        aux_uu = u_t.dot(self.Q_uu[t,:,:].clone().mv(u_t))
        aux_x = x_t.dot(self.Q_x[t,:].clone())
        aux_u = u_t.dot(self.Q_u[t,:].clone())
        aux_0 = self.Q_0[t].clone()
        
        return aux_xx + aux_ux + aux_uu + aux_x + aux_u + aux_0
    
    def compute_F_fun_on_traj(self,
                              t,
                              x_t):
        """
        Given time t and corresponding values of vectors x_t, u_t, compute the total reward for this step
        """
        
        aux_xx = x_t.dot(self.F_xx[t,:,:].clone().mv(x_t))
        aux_x = x_t.dot(self.F_x[t,:].clone())
        aux_0 = self.F_0[t].clone()
        
        return aux_xx + aux_x + aux_0
