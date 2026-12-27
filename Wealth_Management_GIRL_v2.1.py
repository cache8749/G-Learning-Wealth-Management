#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ML_in_Finance-GIRL-wealth-management
# Author: Igor Halperin and Matthew Dixon
# Version: 1.0 (12.8.2019)
# License: MIT
# Email: ighalp@gmail.com
# Notes: tested on Mac OS X with Python 3.6 and PyTorch 1.3.0
# Citation: Please cite the following reference if this notebook is used for research purposes:
# Dixon M.F., I. Halperin and P. Bilokon, Machine Learning in Finance: From Theory to Practice, Springer Graduate textbook Series, 2020. 


# ## Overview 
# 
# This notebook demonstrates the application of G-learning and GIRL for optimization of a defined contribution retirement plan. The notebook extends the G-learning notebook in Chapter 10 with an example of applying GIRL to infer the parameters of the G-learner used to generate the trajectories.

# In[2]:


import warnings

warnings.filterwarnings('ignore')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import linregress
# from pandas_datareader import data
from get_loss_function import *
import gc
import os

os.makedirs('figures', exist_ok=True)  # plots are saved here


# In[3]:


torch.__version__


# In[4]:




# In[5]:


# set the device
device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ## Simulate portfolio data

# ### Extract market and stock data

# In[6]:


start_year = 2011  # For CAPM regression
end_year = 2020
R = 0.01 / 4  # quarterly risk free rate
N = 252
dt = 1
num_risky_assets = 99
quarters = ['01-01', '03-31', '06-30', '09-30', '12-31']
start_date = quarters[0] + '-' + str(start_year)
end_date = quarters[4] + '-' + str(end_year)
periods = []
for year in range(start_year, end_year):
    for j in range(0, 4):
        periods.append(str(year) + 'Q' + str(j + 1))

bAcquire = False  # toggle to True to acquire data


# In[7]:


tickers = ['AAPL', 'ACLS', 'ADBE', 'ALLT', 'ALOT', 'AMAT', 'AMKR', 'ANSS', 'ASML',
           'AVGO', 'AVID', 'AWRE', 'AXTI', 'AZPN', 'BBSI', 'BIDU', 'BLKB', 'BRKS',
           'CAMP', 'CCMP', 'CCRN', 'CERN', 'CHKP', 'CPSI', 'CREE', 'CRUS', 'CSCO',
           'CSGS', 'CSIQ', 'CSPI', 'CTSH', 'CTXS', 'CVLT', 'DGII', 'DSPG', 'EGAN',
           'ELTK', 'EMKR', 'EPAY', 'ERII', 'EVOL', 'EXTR', 'FFIV', 'FISV', 'FLEX',
           'FORM', 'FSLR', 'FTNT', 'GLUU', 'GOOG', 'GSIT', 'HIMX', 'HLIT', 'HSII',
           'HSTM', 'IDN', 'IMMR', 'INOD', 'INTU', 'IPGP', 'ISSC', 'ITRN', 'IVAC',
           'JCOM', 'JKHY', 'JOBS', 'KFRC', 'KOPN', 'KTCC', 'KVHI', 'LOGI', 'LPSN',
           'LPTH', 'LRCX', 'LTRX', 'MANH', 'MCHP', 'MGIC', 'MGRC', 'MOSY', 'MPWR',
           'MRVL', 'MSFT', 'MSTR', 'MXIM', 'NATI', 'NTAP', 'NTCT', 'NVDA', 'OMCL',
           'OSIS', 'OTEX', 'PCTI', 'PDFS', 'PEGA', 'PLAB', 'PLUS', 'PRFT', 'PXLW']  ## 99 symbols


# In[8]:


if bAcquire:
    stock_data = data.DataReader(tickers, 'yahoo', start_date, end_date)['Adj Close']
    stock_data.to_csv('stockdata2011-2021.csv', header=tickers)
else:
    stock_data = pd.read_csv('stockdata2011-2021.csv')
    stock_data = stock_data.set_index('Date')
    stock_data.index = pd.to_datetime(stock_data.index)


# In[9]:


if bAcquire:
    market_data = data.DataReader('^GSPC', 'yahoo', start_date, end_date)['Adj Close']
    market_data.to_csv('marketdata2011-2021.csv', header=['^GSPC'])
else:
    market_data = pd.read_csv('marketdata2011-2021.csv')
    market_data = market_data.set_index('Date')
    market_data.index = pd.to_datetime(market_data.index)


# In[10]:


risky_asset_returns = stock_data[tickers].pct_change(periods=1)
market_returns = market_data.pct_change(periods=1)

risky_asset_returns = risky_asset_returns.dropna()
market_returns = market_returns.dropna()
risky_asset_returns.index = pd.to_datetime(risky_asset_returns.index)
market_returns.index = pd.to_datetime(market_returns.index)

risky_asset_vol = risky_asset_returns.std()
market_vol = market_returns.std()


# In[11]:


# Use CAPM to estimate the expected risky asset returns
# Warning: uses market returns of the quarter being predicted (look-ahead), do not use it for backtests
def get_expected_R_CAPM():
    expected_R = pd.DataFrame(index=tickers, columns=periods)

    print("Period, R^2, slope, intercept")
    for year in range(start_year + 1, end_year):
        for j in range(0, 4):

            if (j == 0):  #always fit CAPM from the previous period
                mask = (risky_asset_returns.index > str(year - 1) + '-' + quarters[3]) & (
                        risky_asset_returns.index < str(year - 1) + '-' + quarters[4])
            else:
                mask = (risky_asset_returns.index > str(year) + '-' + quarters[j - 1]) & (
                        risky_asset_returns.index < str(year) + '-' + quarters[j])

            x = market_returns.loc[mask].values
            xs_rets = []
            xs_rets_M = []
            xs_ret_M = (1 + np.mean(x)) ** (252 / 4) - 1 - R  # quarterly excess expected market returns

            for ticker in tickers:
                #print(str(year)+'-'+quarters[j])

                if (j == 0):  #always fit CAPM from the previous period
                    mask = (stock_data[ticker].index > str(year - 1) + '-' + quarters[3]) & (
                            stock_data[ticker].index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (stock_data[ticker].index > str(year) + '-' + quarters[j - 1]) & (
                            stock_data[ticker].index < str(year) + '-' + quarters[j])

                prices = stock_data.loc[mask][ticker].values

                xs_ret = (prices[-1] - prices[0]) / prices[0] - R  # quarterly excess risky asset returns

                xs_rets.append(xs_ret)

                if (j == 0):  #always fit CAPM from the previous period
                    mask = (risky_asset_returns.index > str(year - 1) + '-' + quarters[3]) & (
                            risky_asset_returns.index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (risky_asset_returns.index > str(year) + '-' + quarters[j - 1]) & (
                            risky_asset_returns.index < str(year) + '-' + quarters[j])

                y = risky_asset_returns.loc[mask][ticker].values.flatten()  # extract all dates in each year
                x = market_returns.loc[mask].values.flatten()

                beta = np.cov(x, y)[0, 1] / np.var(x)
                xs_rets_M.append(beta * xs_ret_M)

            model = linregress(xs_rets_M, xs_rets)  # fit CAPM model
            print(str(year) + '-' + str(quarters[j]), model.rvalue, model.intercept, model.slope)

            mask = (risky_asset_returns.index > str(year) + '-' + quarters[j]) & (
                    risky_asset_returns.index < str(year) + '-' + quarters[j + 1])
            x = market_returns.loc[mask].values.flatten()
            for ticker in tickers:
                y = risky_asset_returns.loc[mask][ticker].values.flatten()  # extract all dates in each year
                if len(x) == len(y):
                    beta = np.cov(x, y)[0, 1] / np.var(x)
                    expected_R.loc[ticker, str(year) + 'Q' + str(j + 1)] = R + model.intercept + model.slope * beta * (
                            (1 + np.mean(x)) ** (252 / 4) - 1 - R)
                else:
                    print('Error in ' + ticker + "," + str(len(x)) + "," + str(len(y)))

    return expected_R


# In[12]:


# Use OLS on historical training data for each each ticker 
def get_expected_R_OLS():
    expected_R = pd.DataFrame(index=tickers, columns=periods)

    for ticker in tickers:
        print("Period, R^2, slope, intercept")
        ys_rets = []
        xs_rets_M = []
        for year in range(start_year + 1, end_year - 2):
            for j in range(0, 4):
                if (j == 0):  #always fit CAPM from the previous period
                    mask = (stock_data[ticker].index > str(year - 1) + '-' + quarters[3]) & (
                            stock_data[ticker].index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (stock_data[ticker].index > str(year) + '-' + quarters[j - 1]) & (
                            stock_data[ticker].index < str(year) + '-' + quarters[j])

                prices = stock_data.loc[mask][ticker].values

                ys_ret = (prices[-1] - prices[0]) / prices[0] - R  # quarterly excess risky asset returns

                ys_rets.append(ys_ret)

                if (j == 0):  #always fit CAPM from the previous period
                    mask = (risky_asset_returns.index > str(year - 1) + '-' + quarters[3]) & (
                            risky_asset_returns.index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (risky_asset_returns.index > str(year) + '-' + quarters[j - 1]) & (
                            risky_asset_returns.index < str(year) + '-' + quarters[j])

                x = market_returns.loc[mask].values.flatten()
                xs_ret_M = (1 + np.mean(x)) ** (252 / 4) - 1 - R  # quarterly excess expected market returns
                y = risky_asset_returns.loc[mask][ticker].values.flatten()  # extract all dates in each year

                if len(x) == len(y):
                    beta = np.cov(x, y)[0, 1] / np.var(x)
                    xs_rets_M.append(beta * xs_ret_M)
                else:
                    print('Error in ' + ticker + "," + str(len(x)) + "," + str(len(y)))
        model = linregress(xs_rets_M, ys_rets)
        # The slope is 1 under CAPM. Limit it, since it is not identified for stocks with beta close to zero
        slope = np.clip(model.slope, 0.0, 2.0)
        intercept = np.mean(ys_rets) - slope * np.mean(xs_rets_M)

        print(ticker, model.rvalue, model.intercept, model.slope)
        for year in range(end_year - 2, end_year):
            for j in range(0, 4):
                if (j == 0):  #always fit CAPM from the previous period
                    mask = (risky_asset_returns.index > str(year - 1) + '-' + quarters[3]) & (
                            risky_asset_returns.index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (risky_asset_returns.index > str(year) + '-' + quarters[j - 1]) & (
                            risky_asset_returns.index < str(year) + '-' + quarters[j])

                x = market_returns.loc[mask].values.flatten()
                y = risky_asset_returns.loc[mask][ticker].values.flatten()  # extract all dates in each year

                if len(x) == len(y):
                    beta = np.cov(x, y)[0, 1] / np.var(x)
                    expected_R.loc[ticker, str(year) + 'Q' + str(j + 1)] = R + intercept + slope * beta * (
                            (1 + np.mean(x)) ** (252 / 4) - 1 - R)
                else:
                    print('Error in ' + ticker + "," + str(len(x)) + "," + str(len(y)))

    return expected_R


# In[13]:


# Oracle: mixes in the realized return (weight c) of the quarter used for the fit. For simulations only.
def get_expected_R_Oracle(c):
    expected_R = pd.DataFrame(index=tickers, columns=periods)

    for ticker in tickers:
        print("Period, R^2, slope, intercept")
        ys_rets = []
        xs_rets_M = []

        xs_rets = []
        ys_rets = []
        for year in range(start_year + 1, end_year):
            for j in range(0, 4):
                if (j == 0):  #always fit CAPM from the previous period
                    mask = (stock_data[ticker].index > str(year - 1) + '-' + quarters[3]) & (
                            stock_data[ticker].index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (stock_data[ticker].index > str(year) + '-' + quarters[j - 1]) & (
                            stock_data[ticker].index < str(year) + '-' + quarters[j])

                prices = stock_data.loc[mask][ticker].values

                if (j == 0):  #always fit CAPM from the previous period
                    mask = (risky_asset_returns.index > str(year - 1) + '-' + quarters[3]) & (
                            risky_asset_returns.index < str(year - 1) + '-' + quarters[4])
                else:
                    mask = (risky_asset_returns.index > str(year) + '-' + quarters[j - 1]) & (
                            risky_asset_returns.index < str(year) + '-' + quarters[j])

                y = risky_asset_returns.loc[mask][ticker].values  # extract all dates in each year
                x = market_returns.loc[mask].values

                mu = (1 + np.mean(x)) ** (252 / 4) - 1 - R  # quarterly excess expected market returns
                sigma = np.std(x) * 2  # scale by sqrt(4)
                if len(x) == len(y):

                    beta = np.cov(x.flatten(), y.flatten())[0, 1] / np.var(x.flatten())
                    ret = (prices[-1] - prices[0]) / prices[0]  # quarterly excess risky asset returns
                    xs_rets.append(c * ret + (1 - c) * beta * (sigma * np.random.randn() + mu) - R)
                    expected_R.loc[ticker, str(year) + 'Q' + str(j + 1)] = R + xs_rets[-1]
                    ys_rets.append(ret)
                else:
                    print('Error in ' + ticker + "," + str(len(x)) + "," + str(len(y)))
        model = linregress(xs_rets, ys_rets)

        print(ticker, model.rvalue, model.intercept, model.slope)

    return expected_R


# In[14]:


write_data_to_csv = True
if write_data_to_csv == True:
    #expected_risky_returns=get_expected_R_CAPM()
    #expected_risky_returns=get_expected_R_Oracle(0.2)
    expected_risky_returns = get_expected_R_OLS()
    expected_risky_returns.to_csv('expected_R.csv', sep=',', header=True, index=True)
else:
    expected_risky_returns = pd.read_csv('expected_R.csv', index_col=0).dropna()


# In[15]:


investment_periods = []
for year in range(end_year - 2, end_year):
    for j in range(0, 4):
        investment_periods.append(str(year) + 'Q' + str(j + 1))


# In[16]:


# Extract the risky quarterly returns
risky_asset_R = pd.DataFrame(index=tickers, columns=investment_periods)
expected_asset_R = pd.DataFrame(index=tickers, columns=investment_periods)
for year in range(end_year - 2, end_year):
    for j in range(0, 4):
        #stock_data['AAPL'].groupby(pd.Grouper(freq='Q'))
        mask = (stock_data.index > str(year) + '-' + quarters[j]) & (
                stock_data.index < str(year) + '-' + quarters[j + 1])
        quarterly_returns = ((stock_data[mask].iloc[-1] - stock_data[mask].iloc[0]) / stock_data[mask].iloc[0]).values
        #annualized_quarterly_returns=(1+quarterly_returns)**4-1
        risky_asset_R.loc[:, str(year) + 'Q' + str(j + 1)] = quarterly_returns
        expected_asset_R.loc[:, str(year) + 'Q' + str(j + 1)] = expected_risky_returns.loc[:,
                                                                str(year) + 'Q' + str(j + 1)]


# In[17]:


risky_asset_returns = risky_asset_R
expected_risky_returns = expected_asset_R


# In[18]:


# Compare the realized and expected returns
# Note that they should appear correlated.

# pick a random asset ID to show
asset_idx = tickers[0]

plt.plot(investment_periods, expected_risky_returns.loc[asset_idx, :].values, label='expected_return')
plt.plot(investment_periods, risky_asset_returns.loc[asset_idx, :].values, label='realized_return', color='r')
plt.legend()
plt.xlabel('Period')
plt.title('Annualized realized returns vs expected returns')
plt.savefig('figures/expected_vs_realized.png')
plt.close()


# In[19]:


risky_asset_returns = risky_asset_returns.T
expected_risky_returns = expected_risky_returns.T


# In[20]:


num_steps = np.shape(expected_risky_returns)[0]


# In[21]:


num_steps


# ### Compute the empirical covariance matrix using returns before the investment period

# In[22]:


risky_asset_returns = risky_asset_returns.apply(pd.to_numeric)
# Estimate the covariance matrix only from quarters before the investment period, to avoid look-ahead
training_R = []
for year in range(start_year, end_year - 2):
    for j in range(0, 4):
        mask = (stock_data.index > str(year) + '-' + quarters[j]) & (
                stock_data.index < str(year) + '-' + quarters[j + 1])
        prices = stock_data.loc[mask, tickers]
        training_R.append((prices.iloc[-1] / prices.iloc[0] - 1).values)
cov_mat_r = np.cov(np.array(training_R).T)  # covariance matrix
print(cov_mat_r.shape)
D, v = np.linalg.eigh(cov_mat_r)
eigenvals = D[::-1]  # put them in a descended order


# In[23]:


# eigenvalues: the largest eigenvalue is the market factor 
eigenvals[0:10]


# In[24]:


cov_mat_torch = torch.tensor(cov_mat_r)
torch.pinverse(cov_mat_torch)


# ### Add a riskless bond as one more asset

# In[25]:


num_assets = num_risky_assets + 1
bond_val = 100.0
init_asset_vals = np.hstack((np.array([bond_val]), stock_data.iloc[0, :].values))  # add the bond to initial assets


# ### Make the initial portfolio 

# In[26]:


# consider here two choices: equal or equally-weighted 
init_port_choice = 'equal'
init_cash = 1000.0
init_total_asset = np.sum(init_asset_vals)
x_vals_init = np.zeros(num_assets)

if init_port_choice == 'equal':
    # hold equal amounts of cash in each asset
    amount_per_asset = init_cash / num_assets
    x_vals_init = amount_per_asset * np.ones(num_assets)
elif init_port_choice == 'equally_weighted':
    amount_per_asset = init_cash / init_total_asset
    x_vals_init = amount_per_asset * init_asset_vals


# ### Make the target portfolio

# In[27]:


# make a target portfolio term structure by defining it as the initial portfolio growing at some fixed and high rate
target_portfolio = [init_cash]
target_return = 0.15
coeff_target = 1.1

for i in range(1, num_steps):
    target_portfolio.append(target_portfolio[i - 1] * np.exp(dt * target_return))

target_portfolio = coeff_target * np.array(target_portfolio)
print(target_portfolio[0], target_portfolio[-1])


# ### Define model parameters

# In[28]:


fee_bond = 0.05
fee_stock = 0.015
gamma = 0.95
all_fees = np.zeros(num_risky_assets + 1)
all_fees[0] = fee_bond
all_fees[1:] = fee_stock
Omega_mat = np.diag(all_fees)
exp_returns = expected_risky_returns
Sigma_r = cov_mat_r

# Generate the benchmark target portfolio by growing the initial portfolio value at rate eta
target_return = 0.5
benchmark_portf = [init_cash * np.exp(dt * target_return)]

for i in range(1, num_steps):
    benchmark_portf.append(benchmark_portf[i - 1] * np.exp(dt * target_return))
print(benchmark_portf[0], benchmark_portf[-1])


# ## G-learning
# 
# Produce a list of trajectories, where each trajectory is a list made of state-action pairs

# In[29]:


lambd = 0.001  # keep fixed
#omega = 1.81
beta = 1000.0  # fixed fixed
max_withdrawal = 0.1  # at most this fraction of the portfolio can be withdrawn per quarter (None = no limit)
#eta = 1.82
#rho = 0.9


# #### Parameter search for highest sharpe

# In[30]:


SR_G_max = -10
bTune = False


# In[31]:


if bTune:
    # There is a memory leak in the G_learning_portfolio_opt due to copy() and this may crash
    for omega in np.arange(1.6, 2.5, 0.2):
        for eta in np.arange(1.6, 2.5, 0.2):
            for rho in np.arange(0.0, 1.0, 0.2):

                reward_params = [lambd, omega, eta, rho]
                print(reward_params)
                # Create a G-learner
                G_learner = G_learning_portfolio_opt(num_steps,
                                                     reward_params,
                                                     beta,
                                                     benchmark_portf,
                                                     gamma,
                                                     num_risky_assets,
                                                     R,
                                                     np.array(expected_risky_returns, dtype='float64'),
                                                     # array of shape num_steps x num_stocks
                                                     Sigma_r,
                                                     # covariance matrix of returns of risky matrix
                                                     x_vals_init,  # array of initial values of len (num_stocks+1)
                                                     use_for_WM=True,  # use for wealth management tasks
                                                     max_withdrawal=max_withdrawal)

                G_learner.reset_prior_policy()
                error_tol = 1.e-8
                max_iter_RL = 200
                G_learner.G_learning_rolling(error_tol, max_iter_RL)

                num_sim = 100
                #trajs = []
                np.random.seed(0)
                torch.manual_seed(0)
                t_0 = time.time()
                x_vals = [x_vals_init]
                returns_all = []
                consumption = np.array([0] * num_steps, dtype='float64')

                for n in range(num_sim):
                    #this_traj = []
                    x_t = x_vals_init[:]
                    returns_array = []
                    for t in range(0, num_steps):
                        mu_t = G_learner.u_bar_prior[t, :] + G_learner.v_bar_prior[t, :].mv(torch.tensor(x_t))
                        u_t = np.random.multivariate_normal(mu_t.detach().numpy(),
                                                            G_learner.Sigma_prior[t, :].detach().numpy())
                        u_t = G_learner.apply_cash_limit(x_t, u_t)
                        # compute new values of x_t
                        x_next = x_t + u_t
                        risky_asset_return = risky_asset_returns.iloc[t, :]
                        returns = np.hstack((R * dt, risky_asset_return))
                        x_next = (1 + returns) * x_next
                        port_returns = (x_next.sum() - x_t.sum() - np.sum(u_t) - fee_stock * np.abs(
                            u_t).sum()) / x_t.sum()
                        consumption[t] += np.sum(u_t)
                        #this_traj.append((x_t, u_t))
                        x_t = x_next  # rename
                        returns_array.append(port_returns)
                        # end the loop over time steps
                    #trajs.append(this_traj)
                    returns_all.append(returns_array)

                print('Done simulating trajectories in %f sec' % (time.time() - t_0))

                returns_all_G = returns_all

                SR_G = 0
                for i in range(num_sim):
                    SR_G += (np.mean(returns_all_G[i]) - R * dt) / np.std(returns_all_G[i])

                del G_learner, returns_all, port_returns, returns, returns_array
                gc.collect()
                SR_G /= num_sim
                print(SR_G)
                if (SR_G > SR_G_max):
                    SR_G_max = SR_G
                    best_params = reward_params


# In[32]:


lambd = 0.001  # keep fixed
omega = 1.8
beta = 1000.0  # fixed fixed
eta = 2.0
rho = 0.8


# In[33]:


reward_params = [lambd, omega, eta, rho]
print(reward_params)
# Create a G-learner
G_learner = G_learning_portfolio_opt(num_steps,
                                     reward_params,
                                     beta,
                                     benchmark_portf,
                                     gamma,
                                     num_risky_assets,
                                     R,
                                     np.array(expected_risky_returns, dtype='float64'),
                                     # array of shape num_steps x num_stocks
                                     Sigma_r,  # covariance matrix of returns of risky matrix
                                     x_vals_init,  # array of initial values of len (num_stocks+1)
                                     use_for_WM=True,  # use for wealth management tasks
                                     max_withdrawal=max_withdrawal)

G_learner.reset_prior_policy()
# Use a fixed number of policy iterations (error_tol = 0). The covariance of the learned policy depends on this
# number, so GIRL must use the same value as the agent that generated the trajectories.
error_tol = 0.0
max_iter_RL = 20
G_learner.G_learning_rolling(error_tol, max_iter_RL)
chol = np.linalg.cholesky(G_learner.Sigma_prior.detach().numpy())  # to sample actions

num_sim = 500
trajs = []
np.random.seed(0)
torch.manual_seed(0)
t_0 = time.time()
x_vals = [x_vals_init]
returns_all = []
consumption = np.array([0] * num_steps, dtype='float64')

for n in range(num_sim):
    this_traj = []
    x_t = x_vals_init[:]
    returns_array = []
    for t in range(0, num_steps):
        mu_t = G_learner.u_bar_prior[t, :] + G_learner.v_bar_prior[t, :].mv(torch.tensor(x_t))
        u_t = mu_t.detach().numpy() + chol[t] @ np.random.standard_normal(num_assets)
        u_t = G_learner.apply_cash_limit(x_t, u_t)
        # compute new values of x_t
        x_next = x_t + u_t
        risky_asset_return = risky_asset_returns.iloc[t, :]
        returns = np.hstack((R * dt, risky_asset_return))
        x_next = (1 + returns) * x_next
        port_returns = (x_next.sum() - x_t.sum() - np.sum(u_t) - fee_stock * np.abs(u_t).sum()) / x_t.sum()
        consumption[t] += np.sum(u_t)
        this_traj.append((x_t, u_t))
        x_t = x_next  # rename
        returns_array.append(port_returns)
        # end the loop over time steps
    trajs.append(this_traj)
    returns_all.append(returns_array)

print('Done simulating trajectories in %f sec' % (time.time() - t_0))

returns_all_G = returns_all


# In[34]:


#from __future__ import print_function  # for Python2
#import sys
#max_mem=0
#local_vars = list(locals().items())
#for var, obj in local_vars:
#    mem= sys.getsizeof(obj)
#    if mem>max_mem:
#        max_mem=mem
#        max_var=var
#    print(var, mem)   
#print("---------")    
#print (max_var, max_mem)    


# In[35]:


np.save('State_act_trajs.npy', trajs)  # save trajectories 


# In[36]:


trajs = np.load('State_act_trajs.npy')


# ### Calculate performance of G-learner (Diagnostics only)

# In[37]:


SR_G = 0
for i in range(num_sim):
    SR_G += (np.mean(returns_all_G[i]) - R * dt) / np.std(returns_all_G[i])
SR_G /= num_sim


# In[38]:


r_G = np.array([0] * num_steps, dtype='float64')
for n in range(num_steps):
    for i in range(num_sim):
        r_G[n] += returns_all_G[i][n]
    r_G[n] /= num_sim


# In[39]:


plt.plot(r_G, label='G-learning (' + str(np.round(SR_G, 3)) + ')', color='red')
#plt.plot(r_fixed, label='Equi-weighted (' + str(np.round(SR_fixed,3)) + ')', color='black')
#plt.plot(r_GIRL, label='GIRL (' + str(np.round(SR_GIRL,3)) + ')', color='blue')

plt.legend()
plt.xlabel('time (quarters)')
plt.ylabel('Sample Mean Returns')
plt.savefig('figures/returns_G.png')
plt.close()


# ## Benchmark against the equal weighted portfolio

# In[40]:


num_sim = 500
t_0 = time.time()
x_vals = [x_vals_init]
returns_all = []

for n in range(num_sim):

    x_t = x_vals_init[:]
    returns_array = []
    for t in range(0, num_steps):
        u_t = 0  # don't rebalance
        # compute new values of x_t
        x_next = x_t + u_t
        risky_asset_return = risky_asset_returns.iloc[t, :]
        returns = np.hstack((R * dt, risky_asset_return))
        #print(returns)
        x_next = (1 + returns) * x_next
        port_returns = (x_next.sum() - x_t.sum() - np.sum(u_t) - fee_stock * np.abs(u_t).sum()) / x_t.sum()

        x_t = x_next  # rename
        returns_array.append(port_returns)
        # end the loop over time steps

    returns_all.append(returns_array)

print('Done simulating trajectories in %f sec' % (time.time() - t_0))


# In[41]:


returns_all_fixed = returns_all


# In[42]:


SR_fixed = 0
for i in range(num_sim):
    SR_fixed += (np.mean(returns_all_fixed[i]) - R * dt) / np.std(returns_all_fixed[i])

SR_fixed /= num_sim
print(SR_fixed)


# In[43]:


r_fixed = np.array([0] * num_steps, dtype='float64')
for n in range(num_steps):
    for i in range(num_sim):
        r_fixed[n] += returns_all_fixed[i][n]
    r_fixed[n] /= num_sim


# In[44]:


plt.plot(r_G, label='G-learning (' + str(np.round(SR_G, 3)) + ')', color='red')
plt.plot(r_fixed, label='Equi-weighted (' + str(np.round(SR_fixed, 3)) + ')', color='black')
#plt.plot(r_GIRL, label='GIRL (' + str(np.round(SR_GIRL,3)) + ')', color='blue')

plt.legend()
plt.xlabel('time (quarters)')
plt.ylabel('Sample Mean Returns')
plt.savefig('figures/returns_G_vs_equal.png')
plt.close()


# ## GIRL
# Implement the optimizer for finding the optimal G-learning parameters by MLE.

# In[45]:


def fun(x, grad_=False, rescale=1.0, constraint=False):
    y = np.array([0] * 4, dtype='float64')
    z = x.copy()
    y[0] = lambd
    #y[0]/=sc[0]
    y[1] = z[0] / sc[0]
    y[2] = z[1] / sc[1]
    y[3] = z[2] / sc[2]

    with torch.no_grad():
        if grad_ == False:
            if constraint:
                #y[0] = y[0]**2
                #y[0] = lambd
                y[1] = 1 + y[1] ** 2
                y[2] = 1 + y[2] ** 2
                y[3] = 1.0 / (1.0 + np.exp(-y[3]))
            print(y)
            ret = rescale * get_loss(trajs,
                                     num_steps,
                                     benchmark_portf,
                                     gamma,
                                     num_risky_assets,
                                     R,
                                     np.array(expected_risky_returns, dtype='float64'),
                                     Sigma_r,
                                     x_vals_init,
                                     max_iter_RL,
                                     y,
                                     beta,
                                     len(trajs),
                                     grad=grad_,
                                     error_tol=error_tol,
                                     rolling=True,
                                     max_withdrawal=max_withdrawal).item()

            print(ret)
            return ret
        else:
            f, df = get_loss(trajs,
                             num_steps,
                             benchmark_portf,
                             gamma,
                             num_risky_assets,
                             R,
                             np.array(expected_risky_returns, dtype='float64'),
                             Sigma_r,
                             x_vals_init,
                             max_iter_RL,
                             y,
                             beta,
                             len(trajs),
                             grad=grad_,
                             error_tol=error_tol,
                             rolling=True,
                             max_withdrawal=max_withdrawal,
                             free_params=(1, 2, 3))  # lambda is fixed
            print(y, f.item() * rescale)
            return f.item() * rescale, df[1:] * rescale / sc


# ### GIRL (G-learning IRL)
# Two different optimizers are used to demonstrate the implementation of GIRL. The first approach is gradient free and the second approach uses the gradient of the loss function. 
# #### Gradient free (ignore this)
# Initialize the parameters

# In[46]:


"""
# lambd_0 = 0.002
omega_0 = 2.5
eta_0 = 1.3
beta_0 = beta
rho_0 = 0.8
beta

sc = np.array([1, 1, 1])  # optional re-scaling

x0 = np.array([omega_0, eta_0, rho_0])
x0 = [np.sqrt(x0[0] - 1), np.sqrt(x0[1] - 1), np.log(x0[2] / (1 - x0[2]))]
#x0=np.array([lambd_0, omega_0, eta_0, rho_0])
#x0=[np.sqrt(x0[0]-0.001), np.sqrt(x0[1]-1), np.sqrt(x0[2]-1), np.log(x0[3]/(1-x0[3]))]
x0 *= sc

# test evaluate the loss function
fun(x0, False, 1e-12, constraint=True)

x_ask = np.array([omega, eta, rho])
x_ask = [np.sqrt(x_ask[0] - 1), np.sqrt(x_ask[1] - 1), np.log(x_ask[2] / (1 - x_ask[2]))]
fun(x_ask, False, 1e-12, constraint=True)

# Optimize with the Nelder-Mead method
res = minimize(fun, x0, method='Nelder-Mead', args=(False, 1e-12, True),
               options={'disp': True, 'maxiter': 50}, tol=0.01)

res

#(0.001 +res.x[0]**2)/sc[0], (1+res.x[1]**2)/sc[1], (1+res.x[2]**2)/sc[2], 1.0/(1+np.exp(-res.x[3]))/sc[3]
results = lambd, (1 + res.x[0] ** 2) / sc[0], (1 + res.x[1] ** 2) / sc[1], 1.0 / (1 + np.exp(-res.x[2])) / sc[2]
print(results)
"""


# #### GIRL (Gradient based) <= use this one
# Now separately perform GIRL using a gradient based optimizer. This has the advantage of being more accurate but can be less stable.

# In[47]:


# initialize the parameters
#lambd_0 = 0.001 # lambd is kept fixed
omega_0 = 2.3
eta_0 = 1.7
#beta_0 = beta 
rho_0 = 0.8


# In[48]:


#x0=np.array([lambd_0, omega_0, eta_0, rho_0])
x0 = np.array([omega_0, eta_0, rho_0])


# In[49]:


# rescaling
sc = np.array([1, 1, 1])


# In[50]:


# test evaluation of the loss function with the true parameters
x_ask = np.array([omega, eta, rho]) * sc
scale = 1.0 / (num_sim * num_steps * num_assets)  # loss per observed action component
f_ask = fun(x_ask, False, scale, constraint=False)


# In[51]:


# test evaluation of the loss function with the initial parameters
fun(x0 * sc, False, scale, constraint=False)


# In[52]:


# choose bounds for parameters
bnds = ((1.5 * sc[0], 2.5 * sc[0]), (1.0 * sc[1], 2.5 * sc[1]), (0.0 * sc[2], 1.0 * sc[2]))


# In[53]:


# L-BFGS-B for gradient solver with bounds
res = minimize(fun, x0 * sc, method='L-BFGS-B', jac=True, bounds=bnds, args=(True, scale, False),
               options={'maxiter': 100, 'gtol': 1e-7, 'ftol': 1e-10})


# In[54]:


res


# In[55]:


#print results. Note that these may differ from the actual G-learner parameters depending on the optimizer. 
# The optimizer will attempt to find the closest set of parameters.
results = list(res.x / sc)
results.insert(0, lambd)
print(results)


# ## Evaluate the performance of GIRL

# In[56]:


# Create a G-learner
G_learner = G_learning_portfolio_opt(num_steps,
                                     results,
                                     beta,
                                     benchmark_portf,
                                     gamma,
                                     num_risky_assets,
                                     R,
                                     np.array(expected_risky_returns, dtype='float64'),
                                     # array of shape num_steps x num_stocks
                                     Sigma_r,  # covariance matrix of returns of risky matrix
                                     x_vals_init,  # array of initial values of len (num_stocks+1)
                                     use_for_WM=True,  # use for wealth management tasks
                                     max_withdrawal=max_withdrawal)


# In[57]:


G_learner.reset_prior_policy()
G_learner.G_learning_rolling(error_tol, max_iter_RL)
chol = np.linalg.cholesky(G_learner.Sigma_prior.detach().numpy())  # to sample actions


# In[58]:


num_sim = 500

np.random.seed(44)
torch.manual_seed(44)
t_0 = time.time()
x_vals = [x_vals_init]
returns_all = []
consumption_GIRL = np.array([0] * num_steps, dtype='float64')

for n in range(num_sim):

    x_t = x_vals_init[:]
    returns_array = []
    for t in range(0, num_steps):
        mu_t = G_learner.u_bar_prior[t, :] + G_learner.v_bar_prior[t, :].mv(torch.tensor(x_t))
        u_t = mu_t.detach().numpy() + chol[t] @ np.random.standard_normal(num_assets)
        u_t = G_learner.apply_cash_limit(x_t, u_t)
        # compute new values of x_t
        x_next = x_t + u_t
        risky_asset_return = risky_asset_returns.iloc[t, :]
        returns = np.hstack((R * dt, risky_asset_return))
        x_next = (1 + returns) * x_next
        port_returns = (x_next.sum() - x_t.sum() - np.sum(u_t) - fee_stock * np.abs(u_t).sum()) / x_t.sum()
        consumption_GIRL[t] += np.sum(u_t)
        x_t = x_next  # rename
        returns_array.append(port_returns)
        # end the loop over time steps
    returns_all.append(returns_array)

print('Done simulating trajectories in %f sec' % (time.time() - t_0))


# In[59]:


plt.plot(investment_periods, consumption / num_sim,
         label='G-learning (' + str(np.round(np.sum(consumption / num_sim), 3)) + ')', color='red')
plt.plot(investment_periods, consumption_GIRL / num_sim,
         label='GIRL (' + str(np.round(np.sum(consumption_GIRL / num_sim), 3)) + ')', color='blue')
plt.legend()
plt.xlabel('Period')
plt.ylabel('Consumption')
plt.savefig('figures/consumption.png')
plt.close()


# In[60]:


returns_all_GIRL = returns_all

SR_GIRL = 0
for i in range(num_sim):
    SR_GIRL += (np.mean(returns_all_GIRL[i]) - R * dt) / np.std(returns_all_GIRL[i])

SR_GIRL /= num_sim
print(SR_GIRL)

r_GIRL = np.array([0] * num_steps, dtype='float64')
for n in range(num_steps):
    for i in range(num_sim):
        r_GIRL[n] += returns_all_GIRL[i][n]
    r_GIRL[n] /= num_sim


# In[61]:


plt.plot(investment_periods, r_G, label='G-learning (' + str(np.round(SR_G, 3)) + ')', color='red')
plt.plot(investment_periods, r_fixed, label='Equi-weighted (' + str(np.round(SR_fixed, 3)) + ')', color='black')
plt.plot(investment_periods, r_GIRL, label='GIRL (' + str(np.round(SR_GIRL, 3)) + ')', color='blue')

plt.legend()
plt.xlabel('time (quarters)')
plt.ylabel('Sample Mean Returns')
plt.savefig('figures/returns_all.png')
plt.close()

