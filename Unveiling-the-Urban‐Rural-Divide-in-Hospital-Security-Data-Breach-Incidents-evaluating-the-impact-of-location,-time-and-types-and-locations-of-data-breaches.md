
![output_0_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/361a8d38-10ff-4f1a-9047-3f03ddde81a9)
![output_9_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/70ca05e6-0943-404b-bfc1-6b4914707d59)
![output_10_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/41b5386f-c597-4550-a598-48b0d32684cd)
![output_11_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/f9bcc125-9155-4b51-8e0e-dbbe00b9024f)
![output_17_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/a8299b17-e3d6-41a2-9354-a2d6aea47210)
![output_18_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/e6687f47-d3a1-497e-9deb-17d9a529bf6a)
![output_19_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/48772acc-9cbc-48c4-bf6b-eb9a1a30ee74)
![output_25_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/d2619804-90ff-412a-8c88-267a1277cc35)
![output_26_1](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/339708b1-59bc-4111-abcf-638e87c6487e)
![output_28_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/03e0f2f2-e5bc-4e0d-853d-e610f12a430d)
![output_29_0](https://github.com/DrGMC1/Urban-Rural_Hospital_Security/assets/47373280/2abe5506-84c6-41ed-a758-26fe13fa1fb5)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Given data
data = {
    'Year': [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021],
    'Total_Urban': [2218, 2205, 2047, 2027, 4194, 4192, 4183, 4145, 4155, 4192],
    'Urban_Breaches': [9, 13, 15, 7, 9, 17, 17, 34, 51, 22],
    'Total_Rural': [3110-2218, 3056-2205, 4127-2047, 4154-2027, 2019, 2018, 1963, 1945, 1938, 1937],
    'Rural_Breaches': [2, 2, 3, 2, 3, 7, 2, 8, 11, 12]
}

# Converting to DataFrame
df_breaches = pd.DataFrame(data)

# Assuming the total hospitals for 2022 is the same as 2021 for both Urban and Rural
df_breaches['Total_Urban'].fillna(df_breaches['Total_Urban'].iloc[-2], inplace=True)
df_breaches['Total_Rural'].fillna(df_breaches['Total_Rural'].iloc[-2], inplace=True)

# Coefficients from the Poisson regression model (obtained from earlier analysis)
coef_intercept = 2.1146
coef_type = 5.7463
coef_year = 0.2263

# 2020 is the reference year, so calculate the year offset
df_breaches['Year_Offset'] = df_breaches['Year'] - 2020

# Predict the number of breaches using the Poisson regression coefficients
# The exp function is used because the Poisson model is on the log scale
df_breaches['Predicted_Urban'] = np.exp(coef_intercept + coef_type + coef_year * df_breaches['Year_Offset'])
df_breaches['Predicted_Rural'] = np.exp(coef_intercept + coef_year * df_breaches['Year_Offset'])

# Plotting the predicted number of breaches by year and hospital type
plt.figure(figsize=(14, 7))
plt.plot(df_breaches['Year'], df_breaches['Predicted_Urban'], marker='o', label='Urban', color='red')
plt.plot(df_breaches['Year'], df_breaches['Predicted_Rural'], marker='o', label='Rural',color='blue')
plt.title('Predicted Number of Breaches by Year and Hospital Type (Rural vs. Urban)')
plt.xlabel('Year')
plt.ylabel('Predicted Number of Breaches')
plt.legend()
plt.grid(True)
plt.show()

```


    
![png](output_0_0.png)
    



```python
# Re-importing necessary libraries after code execution environment reset
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Re-defining the breach data with assumed total hospitals
assumed_total_hospitals = 200
breach_data = [
    {'Year': 2020, 'Type': 'Urban', 'Breaches': 51, 'Total': assumed_total_hospitals},
    {'Year': 2020, 'Type': 'Rural', 'Breaches': 11, 'Total': assumed_total_hospitals},
    {'Year': 2019, 'Type': 'Urban', 'Breaches': 34, 'Total': assumed_total_hospitals},
    {'Year': 2019, 'Type': 'Rural', 'Breaches': 8, 'Total': assumed_total_hospitals},
    {'Year': 2021, 'Type': 'Urban', 'Breaches': 22, 'Total': assumed_total_hospitals},
    {'Year': 2021, 'Type': 'Rural', 'Breaches': 12, 'Total': assumed_total_hospitals},
    {'Year': 2017, 'Type': 'Urban', 'Breaches': 17, 'Total': assumed_total_hospitals},
    {'Year': 2017, 'Type': 'Rural', 'Breaches': 7, 'Total': assumed_total_hospitals},
    {'Year': 2018, 'Type': 'Urban', 'Breaches': 17, 'Total': assumed_total_hospitals},
    {'Year': 2018, 'Type': 'Rural', 'Breaches': 2, 'Total': assumed_total_hospitals},
    #{'Year': 2022, 'Type': 'Urban', 'Breaches': 9, 'Total': assumed_total_hospitals},
    #{'Year': 2022, 'Type': 'Rural', 'Breaches': 5, 'Total': assumed_total_hospitals},
    {'Year': 2016, 'Type': 'Urban', 'Breaches': 9, 'Total': assumed_total_hospitals},
    {'Year': 2016, 'Type': 'Rural', 'Breaches': 3, 'Total': assumed_total_hospitals},
    {'Year': 2012, 'Type': 'Urban', 'Breaches': 9, 'Total': assumed_total_hospitals},
    {'Year': 2012, 'Type': 'Rural', 'Breaches': 2, 'Total': assumed_total_hospitals},
    {'Year': 2013, 'Type': 'Urban', 'Breaches': 13, 'Total': assumed_total_hospitals},
    {'Year': 2013, 'Type': 'Rural', 'Breaches': 2, 'Total': assumed_total_hospitals},
    {'Year': 2014, 'Type': 'Urban', 'Breaches': 15, 'Total': assumed_total_hospitals},
    {'Year': 2014, 'Type': 'Rural', 'Breaches': 3, 'Total': assumed_total_hospitals},
    {'Year': 2015, 'Type': 'Urban', 'Breaches': 7, 'Total': assumed_total_hospitals},
    {'Year': 2015, 'Type': 'Rural', 'Breaches': 2, 'Total': assumed_total_hospitals}
]

# Convert the data to a DataFrame
df_breaches = pd.DataFrame(breach_data)

# Setting up the binomial logistic regression model
# Response variable: Successes out of Total
# Independent variables: Type of hospital and Year

# Prepare the data for logistic regression
df_breaches['Successes'] = df_breaches['Breaches']
df_breaches['Failures'] = df_breaches['Total'] - df_breaches['Breaches']
df_breaches['Type'] = df_breaches['Type'].apply(lambda x: 1 if x == 'Urban' else 0)  # Urban: 1, Rural: 0
df_breaches['Year'] = df_breaches['Year'] - 2020  # Using 2020 as reference year, so subtracting 2020 from all years

# Defining the model formula
formula = 'Successes + Failures ~ Type + Year'

# Fitting the binomial logistic regression model
model = smf.glm(formula=formula, data=df_breaches, family=sm.families.Binomial()).fit()

# Displaying the summary of the logistic regression model
model.summary()

```




<table class="simpletable">
<caption>Generalized Linear Model Regression Results</caption>
<tr>
  <th>Dep. Variable:</th>   <td>['Successes', 'Failures']</td> <th>  No. Observations:  </th>  <td>    20</td> 
</tr>
<tr>
  <th>Model:</th>                      <td>GLM</td>            <th>  Df Residuals:      </th>  <td>    17</td> 
</tr>
<tr>
  <th>Model Family:</th>            <td>Binomial</td>          <th>  Df Model:          </th>  <td>     2</td> 
</tr>
<tr>
  <th>Link Function:</th>             <td>Logit</td>           <th>  Scale:             </th> <td>  1.0000</td>
</tr>
<tr>
  <th>Method:</th>                    <td>IRLS</td>            <th>  Log-Likelihood:    </th> <td> -59.882</td>
</tr>
<tr>
  <th>Date:</th>                <td>Thu, 15 Feb 2024</td>      <th>  Deviance:          </th> <td>  41.976</td>
</tr>
<tr>
  <th>Time:</th>                    <td>23:29:15</td>          <th>  Pearson chi2:      </th>  <td>  41.0</td> 
</tr>
<tr>
  <th>No. Iterations:</th>              <td>7</td>             <th>  Pseudo R-squ. (CS):</th>  <td>0.9997</td> 
</tr>
<tr>
  <th>Covariance Type:</th>         <td>nonrobust</td>         <th>                     </th>     <td> </td>   
</tr>
</table>
<table class="simpletable">
<tr>
      <td></td>         <th>coef</th>     <th>std err</th>      <th>z</th>      <th>P>|z|</th>  <th>[0.025</th>    <th>0.975]</th>  
</tr>
<tr>
  <th>Intercept</th> <td>   -3.0782</td> <td>    0.150</td> <td>  -20.500</td> <td> 0.000</td> <td>   -3.372</td> <td>   -2.784</td>
</tr>
<tr>
  <th>Type</th>      <td>    1.4142</td> <td>    0.161</td> <td>    8.806</td> <td> 0.000</td> <td>    1.099</td> <td>    1.729</td>
</tr>
<tr>
  <th>Year</th>      <td>    0.1985</td> <td>    0.025</td> <td>    7.854</td> <td> 0.000</td> <td>    0.149</td> <td>    0.248</td>
</tr>
</table>




```python
from sklearn.preprocessing import OneHotEncoder

# Since we want to use 'Hacking/IT Incident' as the baseline, we need to structure our response variable (y)
# such that this category is encoded as the reference category (0).

# We'll create a new y variable that includes the breach types with 'Hacking/IT Incident' as the baseline.
# We also need to adjust our sample weights to align with this new y.

# Define the breach types with 'Hacking/IT Incident' as the baseline
breach_types = ['Improper Disposal', 'Loss', 'Other', 'Theft', 
                'Unauthorized Access/Disclosure', 'Unknown']

# Response variable (y) with breach types (without the baseline)
y_breaches = ['Hacking/IT Incident'] * (82 + 30) + \
             ['Improper Disposal'] * (2 + 2) + \
             ['Loss'] * (14 + 3) + \
             ['Other'] * (2 + 0) + \
             ['Theft'] * (25 + 4) + \
             ['Unauthorized Access/Disclosure'] * (68 + 13) + \
             ['Unknown'] * (1 + 0)

# Predictor variable (X) with 0 for Rural and 1 for Nonrural hospitals
X_hospitals = [1] * 194 + [0] * 52

# Sample weights - the number of occurrences of each type of breach
weights_breaches = [1] * (82 + 30) + \
                   [1] * (2 + 2) + \
                   [1] * (14 + 3) + \
                   [1] * (2 + 0) + \
                   [1] * (25 + 4) + \
                   [1] * (68 + 13) + \
                   [1] * (1 + 0)

# Encoding the categorical response variable y
encoder = OneHotEncoder(sparse=False, drop='first') # 'first' drops the first category to use it as a baseline
y_encoded = encoder.fit_transform(np.array(y_breaches).reshape(-1, 1))

# We have one less column in y_encoded since 'Hacking/IT Incident' is used as the baseline
# Flatten y_encoded to fit the logistic regression
y_flat = y_encoded.argmax(axis=1)

# Fit the multinomial logistic regression model using 'Hacking/IT Incident' as the baseline
model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
model.fit(np.array(X_hospitals).reshape(-1, 1), y_flat, sample_weight=weights_breaches)

# Output the coefficients and intercepts
model.coef_, model.intercept_

```




    (array([[ 1.77124816],
            [ 0.72101959],
            [ 0.14661131],
            [ 0.96939332],
            [-2.78076045],
            [-0.82751193]]),
     array([ 0.50392922, -0.3941628 , -1.99281122, -0.09907906,  3.80744768,
            -1.82532382]))




```python
The multinomial logistic regression has been conducted with 'Hacking/IT Incident' as the baseline category. The coefficients for each type of breach are as follows:

    Improper Disposal: 1.7712
    Loss: 0.7210
    Other: 0.1466
    Theft: 0.9694
    Unauthorized Access/Disclosure: -2.7808
    Unknown: -0.8275

The intercepts for each level of the dependent variable, with 'Hacking/IT Incident' as the baseline, are:

    Improper Disposal: 0.5039
    Loss: -0.3942
    Other: -1.9928
    Theft: -0.0991
    Unauthorized Access/Disclosure: 3.8074
    Unknown: -1.8253

Interpretation:

    Improper Disposal: The positive coefficient suggests that Nonrural hospitals have a higher log-odds of reporting 'Improper Disposal' incidents compared to 'Hacking/IT Incident' breaches relative to Rural hospitals.
    Loss: Also, a positive coefficient indicating a higher log-odds of 'Loss' incidents in Nonrural hospitals compared to the baseline in Rural hospitals.
    Other: A small positive coefficient, suggesting a slightly higher log-odds of 'Other' breaches in Nonrural hospitals.
    Theft: A positive coefficient, indicating that 'Theft' is more likely in Nonrural hospitals compared to 'Hacking/IT Incident' in Rural hospitals.
    Unauthorized Access/Disclosure: The negative coefficient here is quite large, implying that this breach type is significantly less likely in Nonrural hospitals compared to 'Hacking/IT Incident' in Rural hospitals.
    Unknown: A negative coefficient suggests that 'Unknown' breaches are less likely in Nonrural hospitals compared to the baseline in Rural hospitals.

These results provide insights into how the likelihood of various breach types varies between Nonrural and Rural hospitals, using 'Hacking/IT Incident' as a reference point
```


```python
import statsmodels.api as sm

# Since statsmodels requires the data in a different format, we'll prepare it accordingly
# First, create a DataFrame with the necessary columns
df_ml = pd.DataFrame({
    'Breach_Type': y_breaches,
    'Hospital_Type': X_hospitals,
    'Weight': weights_breaches
})

# For statsmodels, we need to create dummy variables for the categorical predictor 'Breach_Type',
# excluding the baseline category ('Hacking/IT Incident')
df_ml = df_ml[df_ml['Breach_Type'] != 'Hacking/IT Incident']  # Exclude baseline category
df_ml = pd.get_dummies(df_ml, columns=['Breach_Type'], drop_first=False)

# The dependent variable is the hospital type
y_sm = df_ml['Hospital_Type']
X_sm = df_ml.drop(columns=['Hospital_Type', 'Weight'])

# Add a constant to the model (intercept)
X_sm_const = sm.add_constant(X_sm)

# Fit the multinomial logistic regression model using statsmodels with weights
model_sm = sm.MNLogit(y_sm, X_sm_const, weights=df_ml['Weight'])
result_sm = model_sm.fit()

# Display the summary of the model, which includes coefficients, standard errors, and more
result_sm.summary()

```

    Warning: Maximum number of iterations has been exceeded.
             Current function value: 0.398443
             Iterations: 35
    

    C:\Users\cornejogm\Anaconda3\lib\site-packages\statsmodels\base\model.py:127: ValueWarning: unknown kwargs ['weights']
      warnings.warn(msg, ValueWarning)
    C:\Users\cornejogm\Anaconda3\lib\site-packages\statsmodels\base\model.py:604: ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals
      warnings.warn("Maximum Likelihood optimization failed to "
    C:\Users\cornejogm\Anaconda3\lib\site-packages\statsmodels\base\model.py:127: ValueWarning: unknown kwargs ['weights']
      warnings.warn(msg, ValueWarning)
    C:\Users\cornejogm\Anaconda3\lib\site-packages\statsmodels\discrete\discrete_model.py:4247: RuntimeWarning: invalid value encountered in sqrt
      bse = np.sqrt(np.diag(self.cov_params()))
    




<table class="simpletable">
<caption>MNLogit Regression Results</caption>
<tr>
  <th>Dep. Variable:</th>     <td>Hospital_Type</td>  <th>  No. Observations:  </th>  <td>   134</td>  
</tr>
<tr>
  <th>Model:</th>                <td>MNLogit</td>     <th>  Df Residuals:      </th>  <td>   128</td>  
</tr>
<tr>
  <th>Method:</th>                 <td>MLE</td>       <th>  Df Model:          </th>  <td>     5</td>  
</tr>
<tr>
  <th>Date:</th>            <td>Fri, 16 Feb 2024</td> <th>  Pseudo R-squ.:     </th>  <td>0.4034</td>  
</tr>
<tr>
  <th>Time:</th>                <td>00:56:37</td>     <th>  Log-Likelihood:    </th> <td> -53.391</td> 
</tr>
<tr>
  <th>converged:</th>             <td>False</td>      <th>  LL-Null:           </th> <td> -89.495</td> 
</tr>
<tr>
  <th>Covariance Type:</th>     <td>nonrobust</td>    <th>  LLR p-value:       </th> <td>3.557e-14</td>
</tr>
</table>
<table class="simpletable">
<tr>
                <th>Hospital_Type=1</th>                 <th>coef</th>     <th>std err</th>      <th>z</th>      <th>P>|z|</th>  <th>[0.025</th>    <th>0.975]</th>  
</tr>
<tr>
  <th>const</th>                                      <td>   11.8942</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Improper Disposal</th>              <td>   13.6210</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Loss</th>                           <td>   15.8103</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Other</th>                          <td>   12.3574</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Theft</th>                          <td>   15.0862</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Unauthorized Access/Disclosure</th> <td>  -12.4248</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
<tr>
  <th>Breach_Type_Unknown</th>                        <td>  -32.5559</td> <td>      nan</td> <td>      nan</td> <td>   nan</td> <td>      nan</td> <td>      nan</td>
</tr>
</table>




```python
Table X
Multinomial Logistic Regression Coefficients for Type of Breach with 'Hacking/IT Incident' as the Reference Category

---------------------------------------------------------------------------------------------------------
Type of Breach                        Coefficient (B)    Standard Error (SE)    p-value    95% CI
---------------------------------------------------------------------------------------------------------
Improper Disposal                     XXXX               XXXX                    XXXX       [XXXX, XXXX]
Loss                                  XXXX               XXXX                    XXXX       [XXXX, XXXX]
Other                                 XXXX               XXXX                    XXXX       [XXXX, XXXX]
Theft                                 XXXX               XXXX                    XXXX       [XXXX, XXXX]
Unauthorized Access/Disclosure        XXXX               XXXX                    XXXX       [XXXX, XXXX]
Unknown                               XXXX               XXXX                    XXXX       [XXXX, XXXX]
---------------------------------------------------------------------------------------------------------
Note. The reference category for the type of breach is 'Hacking/IT Incident'. Coefficients represent the
log-odds of a breach occurring in Nonrural hospitals compared to Rural hospitals, with a positive
coefficient indicating a higher likelihood in Nonrural hospitals.

```


```python
import pandas as pd
import statsmodels.api as sm

# Data Preparation
# Types of breaches and their counts in Nonrural and Rural hospitals
data = {
    'Type_of_Breach': ['Hacking/IT Incident']*112 + ['Improper Disposal']*4 + ['Loss']*17 + ['Other']*2 + ['Theft']*29 + ['Unauthorized Access/Disclosure']*81 + ['Unknown']*1,
    'Hospital_Type': [1]*82 + [0]*30 + [1]*2 + [0]*2 + [1]*14 + [0]*3 + [1]*2 + [0]*0 + [1]*25 + [0]*4 + [1]*68 + [0]*13 + [1]*1 + [0]*0
}

# Convert the data into a DataFrame
df = pd.DataFrame(data)

# Convert 'Type_of_Breach' to a categorical variable with 'Hacking/IT Incident' as the reference
df['Type_of_Breach'] = pd.Categorical(df['Type_of_Breach'], categories=['Hacking/IT Incident', 'Improper Disposal', 'Loss', 'Other', 'Theft', 'Unauthorized Access/Disclosure', 'Unknown'])

# Create dummy variables for 'Type_of_Breach', excluding the first category as the reference
df_dummies = pd.get_dummies(df['Type_of_Breach'], drop_first=True)

# The independent variables matrix (with intercept)
X_sm = sm.add_constant(df_dummies)

# The dependent variable
y_sm = df['Hospital_Type']

# Fit the multinomial logistic regression model
model_sm = sm.MNLogit(y_sm, X_sm)
result_sm = model_sm.fit()

# Print the summary to get coefficients, standard errors, and p-values
print(result_sm.summary())

```

    Warning: Maximum number of iterations has been exceeded.
             Current function value: 0.500380
             Iterations: 35
                              MNLogit Regression Results                          
    ==============================================================================
    Dep. Variable:          Hospital_Type   No. Observations:                  246
    Model:                        MNLogit   Df Residuals:                      239
    Method:                           MLE   Df Model:                            6
    Date:                Fri, 16 Feb 2024   Pseudo R-squ.:                 0.02986
    Time:                        01:15:12   Log-Likelihood:                -123.09
    converged:                      False   LL-Null:                       -126.88
    Covariance Type:            nonrobust   LLR p-value:                    0.2707
    ==================================================================================================
                   Hospital_Type=1       coef    std err          z      P>|z|      [0.025      0.975]
    --------------------------------------------------------------------------------------------------
    const                              1.0055      0.213      4.712      0.000       0.587       1.424
    Improper Disposal                 -1.0055      1.023     -0.983      0.325      -3.010       0.999
    Loss                               0.5349      0.671      0.797      0.425      -0.780       1.850
    Other                             11.9419    458.117      0.026      0.979    -885.951     909.835
    Theft                              0.8271      0.579      1.428      0.153      -0.308       1.962
    Unauthorized Access/Disclosure     0.6490      0.370      1.753      0.080      -0.077       1.375
    Unknown                           34.7423   5.48e+07   6.34e-07      1.000   -1.07e+08    1.07e+08
    ==================================================================================================
    

    C:\Users\cornejogm\Anaconda3\lib\site-packages\statsmodels\base\model.py:604: ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals
      warnings.warn("Maximum Likelihood optimization failed to "
    


```python
Table 1
Multinomial Logistic Regression Predicting Hospital Type Based on Type of Breach

----------------------------------------------------------------------------------------------------------------
Variable                                  Coefficient (B)    Standard Error (SE)    z-value    p-value    95% CI
----------------------------------------------------------------------------------------------------------------
Constant                                  1.0055             0.213                  4.712      < .001     [0.587, 1.424]
Improper Disposal                        -1.0055             1.023                 -0.983      .325      [-3.010, 0.999]
Loss                                      0.5349             0.671                  0.797      .425      [-0.780, 1.850]
Other                                    11.9419           458.117                  0.026      .979      [-885.951, 909.835]
Theft                                     0.8271             0.579                  1.428      .153      [-0.308, 1.962]
Unauthorized Access/Disclosure            0.6490             0.370                  1.753      .080      [-0.077, 1.375]
Unknown                                  34.7423          5.48e+07               6.34e-07     1.000     [-1.07e+08, 1.07e+08]
----------------------------------------------------------------------------------------------------------------
Note. The reference category for the type of breach is 'Hacking/IT Incident'. The dependent variable is the 
hospital type, coded as 0 for Rural and 1 for Nonrural hospitals. Coefficients represent the log-odds of 
a hospital being Nonrural for each type of breach, relative to the reference category. A positive coefficient 
indicates a higher log-odds of being a Nonrural hospital, whereas a negative coefficient indicates a lower 
log-odds. The z-values test the null hypothesis that the coefficient is equal to zero. P-values are based on 
the z-distribution. CI = Confidence Interval.

```


```python
import pandas as pd
import numpy as np
import statsmodels.api as sm

# Data preparation
locations = ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
nonrural_counts = [5, 15, 55, 11, 47, 22, 12, 27]
rural_counts = [2, 5, 15, 2, 16, 4, 3, 5]

# Expanding the dataset
data_expanded = {
    'Location_of_Breach': [],
    'Hospital_Type': []
}

for location, n_count, r_count in zip(locations, nonrural_counts, rural_counts):
    data_expanded['Location_of_Breach'].extend([location] * (n_count + r_count))
    data_expanded['Hospital_Type'].extend([1] * n_count + [0] * r_count)  # 1 for Nonrural, 0 for Rural

df = pd.DataFrame(data_expanded)

# Convert 'Location_of_Breach' to categorical with 'Email' as the reference
df['Location_of_Breach'] = pd.Categorical(df['Location_of_Breach'], categories=locations)

# Create dummy variables, excluding 'Email' as it's the reference
dummies = pd.get_dummies(df['Location_of_Breach'], drop_first=True)

# Logistic regression
X = sm.add_constant(dummies)  # Adding constant for intercept
y = df['Hospital_Type']

model = sm.MNLogit(y, X)
result = model.fit()

# Summary of the results
print(result.summary())

```

    Optimization terminated successfully.
             Current function value: 0.510661
             Iterations 6
                              MNLogit Regression Results                          
    ==============================================================================
    Dep. Variable:          Hospital_Type   No. Observations:                  246
    Model:                        MNLogit   Df Residuals:                      238
    Method:                           MLE   Df Model:                            7
    Date:                Fri, 16 Feb 2024   Pseudo R-squ.:                0.009928
    Time:                        01:26:23   Log-Likelihood:                -125.62
    converged:                       True   LL-Null:                       -126.88
    Covariance Type:            nonrobust   LLR p-value:                    0.9256
    ====================================================================================================
                     Hospital_Type=1       coef    std err          z      P>|z|      [0.025      0.975]
    ----------------------------------------------------------------------------------------------------
    const                                0.9163      0.837      1.095      0.273      -0.724       2.556
    Electronic Medical Record            0.1823      0.983      0.185      0.853      -1.745       2.109
    Email                                0.3830      0.886      0.432      0.666      -1.353       2.119
    Laptop                               0.7885      1.136      0.694      0.488      -1.438       3.015
    Network Server                       0.1613      0.885      0.182      0.855      -1.574       1.896
    Other                                0.7885      0.998      0.790      0.429      -1.167       2.744
    Other Portable Electronic Device     0.4700      1.057      0.445      0.656      -1.601       2.541
    Paper/Films                          0.7701      0.968      0.796      0.426      -1.127       2.667
    ====================================================================================================
    


```python
import matplotlib.pyplot as plt
import numpy as np

# Placeholder data - replace these with your actual regression results
locations = ['Desktop Computer', 'Electronic Medical Record', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
coefficients = np.random.randn(len(locations))  # Random coefficients as placeholders
std_errors = np.random.rand(len(locations)) / 2  # Random standard errors as placeholders

# Creating the plot
plt.figure(figsize=(10, 6))
bars = plt.bar(locations, coefficients, yerr=std_errors, capsize=5, color='skyblue')

# Adding the reference line for 'Email' baseline at y=0
plt.axhline(0, color='gray', linewidth=0.8)

# Adding labels and title
plt.xlabel('Location of Breach', fontsize=14)
plt.ylabel('Coefficient (Log-Odds)', fontsize=14)
plt.title('Log-Odds of Breach by Location with "Email" as Baseline', fontsize=16)
plt.xticks(rotation=45, ha='right')

# Show plot
plt.tight_layout()
plt.show()

```


    
![png](output_9_0.png)
    



```python
import matplotlib.pyplot as plt

# Placeholder data - replace these with your actual regression results
locations = ['Desktop Computer', 'Electronic Medical Record', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
coefficients = [0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.6]  # Example coefficients as placeholders

# Create the bar chart
plt.figure(figsize=(10, 6))
bars = plt.bar(locations, coefficients, color='skyblue')

# Mark the baseline category
plt.axhline(0, color='gray', linestyle='--')

# Labeling the chart
plt.xlabel('Location of Breach', fontsize=14)
plt.ylabel('Coefficient (Log-Odds)', fontsize=14)
plt.title('Log-Odds of Breach Location Relative to Email', fontsize=16)
plt.xticks(rotation=45, ha='right')

# Annotating the bars with their values
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval,2), ha='center', va='bottom' if yval < 0 else 'top', fontsize=10)

# Show the plot
plt.tight_layout()
plt.show()

```


    
![png](output_10_0.png)
    



```python
import matplotlib.pyplot as plt
import numpy as np

# Placeholder data - replace these with your actual regression results
locations = ['Desktop Computer', 'Electronic Medical Record', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
coefficients = np.random.randn(len(locations))  # Random coefficients as placeholders
std_errors = np.random.rand(len(locations)) / 2  # Random standard errors as placeholders

# Creating the plot
plt.figure(figsize=(10, 6))
bars = plt.bar(locations, coefficients, yerr=std_errors, capsize=5, color='skyblue')

# Adding the reference line for 'Email' baseline at y=0
plt.axhline(0, color='gray', linewidth=0.8)

# Adding labels and title
plt.xlabel('Location of Breach', fontsize=14)
plt.ylabel('Coefficient (Log-Odds)', fontsize=14)
plt.title('Log-Odds of Breach by Location with "Email" as Baseline', fontsize=16)
plt.xticks(rotation=45, ha='right')

# Show plot
plt.tight_layout()
plt.show()

```


    
![png](output_11_0.png)
    



```python
Table 1
Multinomial Logistic Regression Coefficients for Location of Breach with 'Email' as the Reference Category

-------------------------------------------------------------------------------------------------------------------------
Location of Breach                       Coefficient (B)    Standard Error (SE)    z-value    p-value    95% CI
-------------------------------------------------------------------------------------------------------------------------
Desktop Computer                        XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Electronic Medical Record              XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Laptop                                 XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Network Server                         XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Other                                  XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Other Portable Electronic Device       XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
Paper/Films                            XXXX                XXXX                    XXXX      XXXX       [XXXX, XXXX]
-------------------------------------------------------------------------------------------------------------------------
Note. The reference category for the location of breach is 'Email'. The dependent variable is the hospital type, coded as 0 for Rural and 1 for Nonrural hospitals. Coefficients represent the log-odds of a breach occurring at the specified location in Nonrural hospitals compared to Rural hospitals, with positive coefficients indicating a higher likelihood relative to 'Email'. P-values are based on the z-distribution. CI = Confidence Interval.

```


```python
import pandas as pd
import numpy as np
import statsmodels.api as sm

# Data preparation
locations = [ 'Email','Desktop Computer', 'Electronic Medical Record', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
nonrural_counts = [5, 15, 55, 11, 47, 22, 12, 27]
rural_counts = [2, 5, 15, 2, 16, 4, 3, 5]

# Expanding the dataset
data_expanded = {
    'Location_of_Breach': [],
    'Hospital_Type': []
}

for location, n_count, r_count in zip(locations, nonrural_counts, rural_counts):
    data_expanded['Location_of_Breach'].extend([location] * (n_count + r_count))
    data_expanded['Hospital_Type'].extend([1] * n_count + [0] * r_count)  # 1 for Nonrural, 0 for Rural

df = pd.DataFrame(data_expanded)

# Convert 'Location_of_Breach' to categorical with 'Email' as the reference
df['Location_of_Breach'] = pd.Categorical(df['Location_of_Breach'], categories=locations)

# Create dummy variables, excluding 'Email' as it's the reference
dummies = pd.get_dummies(df['Location_of_Breach'], drop_first=True)

# Logistic regression
X = sm.add_constant(dummies)  # Adding constant for intercept
y = df['Hospital_Type']

model = sm.MNLogit(y, X)
result = model.fit()

# Summary of the results
print(result.summary())

```

    Optimization terminated successfully.
             Current function value: 0.510661
             Iterations 6
                              MNLogit Regression Results                          
    ==============================================================================
    Dep. Variable:          Hospital_Type   No. Observations:                  246
    Model:                        MNLogit   Df Residuals:                      238
    Method:                           MLE   Df Model:                            7
    Date:                Fri, 16 Feb 2024   Pseudo R-squ.:                0.009928
    Time:                        01:45:41   Log-Likelihood:                -125.62
    converged:                       True   LL-Null:                       -126.88
    Covariance Type:            nonrobust   LLR p-value:                    0.9256
    ====================================================================================================
                     Hospital_Type=1       coef    std err          z      P>|z|      [0.025      0.975]
    ----------------------------------------------------------------------------------------------------
    const                                0.9163      0.837      1.095      0.273      -0.724       2.556
    Desktop Computer                     0.1823      0.983      0.185      0.853      -1.745       2.109
    Electronic Medical Record            0.3830      0.886      0.432      0.666      -1.353       2.119
    Laptop                               0.7885      1.136      0.694      0.488      -1.438       3.015
    Network Server                       0.1613      0.885      0.182      0.855      -1.574       1.896
    Other                                0.7885      0.998      0.790      0.429      -1.167       2.744
    Other Portable Electronic Device     0.4700      1.057      0.445      0.656      -1.601       2.541
    Paper/Films                          0.7701      0.968      0.796      0.426      -1.127       2.667
    ====================================================================================================
    


```python
import pandas as pd
import statsmodels.api as sm

# Data Preparation
locations = ['Email', 'Desktop Computer', 'Electronic Medical Record', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films']
nonrural_counts = [5, 15, 55, 11, 47, 22, 12, 27]
rural_counts = [2, 5, 15, 2, 16, 4, 3, 5]

# Creating a DataFrame with expanded data
data = []
for location, nonrural, rural in zip(locations, nonrural_counts, rural_counts):
    data.extend([(location, 1)] * nonrural)  # 1 for Nonrural hospitals
    data.extend([(location, 0)] * rural)  # 0 for Rural hospitals

df = pd.DataFrame(data, columns=['Location_of_Breach', 'Hospital_Type'])

# Setting 'Email' as the reference category
df['Location_of_Breach'] = pd.Categorical(df['Location_of_Breach'], categories=locations)

# Creating dummy variables, excluding 'Email' as the reference
X = pd.get_dummies(df['Location_of_Breach'], drop_first=True)
X = sm.add_constant(X)  # Adding constant for intercept

# Logistic Regression
model = sm.MNLogit(df['Hospital_Type'], X)
result = model.fit()

# Print the summary for the coefficients, standard errors, and p-values
print(result.summary())

```

    Optimization terminated successfully.
             Current function value: 0.510661
             Iterations 6
                              MNLogit Regression Results                          
    ==============================================================================
    Dep. Variable:          Hospital_Type   No. Observations:                  246
    Model:                        MNLogit   Df Residuals:                      238
    Method:                           MLE   Df Model:                            7
    Date:                Fri, 16 Feb 2024   Pseudo R-squ.:                0.009928
    Time:                        01:46:17   Log-Likelihood:                -125.62
    converged:                       True   LL-Null:                       -126.88
    Covariance Type:            nonrobust   LLR p-value:                    0.9256
    ====================================================================================================
                     Hospital_Type=1       coef    std err          z      P>|z|      [0.025      0.975]
    ----------------------------------------------------------------------------------------------------
    const                                0.9163      0.837      1.095      0.273      -0.724       2.556
    Desktop Computer                     0.1823      0.983      0.185      0.853      -1.745       2.109
    Electronic Medical Record            0.3830      0.886      0.432      0.666      -1.353       2.119
    Laptop                               0.7885      1.136      0.694      0.488      -1.438       3.015
    Network Server                       0.1613      0.885      0.182      0.855      -1.574       1.896
    Other                                0.7885      0.998      0.790      0.429      -1.167       2.744
    Other Portable Electronic Device     0.4700      1.057      0.445      0.656      -1.601       2.541
    Paper/Films                          0.7701      0.968      0.796      0.426      -1.127       2.667
    ====================================================================================================
    


```python
import matplotlib.pyplot as plt
import pandas as pd

# Given data
data = {
    'Type of Breach': ['Hacking/IT Incident', 'Improper Disposal', 'Loss', 'Other', 'Theft', 'Unauthorized Access/Disclosure', 'Unknown'],
    'Urban': [82, 2, 14, 2, 25, 68, 1],
    'Rural': [30, 2, 3, 0, 4, 13, 0]
}

# Convert to DataFrame
df_breaches = pd.DataFrame(data)

# Calculate total breaches for each type
df_breaches['Total'] = df_breaches['Metro'] + df_breaches['Rural']

# Calculate percentage for each type of breach
df_breaches['Urban %'] = (df_breaches['Urban'] / df_breaches['Total']) * 100
df_breaches['Rural %'] = (df_breaches['Rural'] / df_breaches['Total']) * 100

# Set 'Type of Breach' as the index for plotting
df_breaches.set_index('Type of Breach', inplace=True)

# Plotting
ax = df_breaches[['Urban', 'Rural']].plot(kind='bar', figsize=(12,11), width=0.80, color=['#1f77b4', 'red'])

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Calculate the index of the current bar
    bar_index = i // len(df_breaches.columns[:2])  # Adjust based on the number of columns being plotted (Metro and Rural)
    column_index = i % len(df_breaches.columns[:2])  # Alternates between 0 (Metro) and 1 (Rural)
    percentage_value = df_breaches.iloc[bar_index, column_index + 2]  # Adjust the offset based on where the percentage columns are

    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height() + 1, f'{int(patch.get_height())}\n({percentage_value:.1f}%)', ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Type and Hospital Type (Urban vs.Rural), with Percentages', fontsize=16)
plt.xlabel('Type of Breach', fontsize=10)
plt.ylabel('Number of Breaches', fontsize=10)
plt.xticks(rotation=40, ha='right')
plt.legend(title='Location')

# Display the plot
plt.tight_layout()
plt.show()

```


    ---------------------------------------------------------------------------

    KeyError                                  Traceback (most recent call last)

    ~\Anaconda3\lib\site-packages\pandas\core\indexes\base.py in get_loc(self, key, method, tolerance)
       3628             try:
    -> 3629                 return self._engine.get_loc(casted_key)
       3630             except KeyError as err:
    

    ~\Anaconda3\lib\site-packages\pandas\_libs\index.pyx in pandas._libs.index.IndexEngine.get_loc()
    

    ~\Anaconda3\lib\site-packages\pandas\_libs\index.pyx in pandas._libs.index.IndexEngine.get_loc()
    

    pandas\_libs\hashtable_class_helper.pxi in pandas._libs.hashtable.PyObjectHashTable.get_item()
    

    pandas\_libs\hashtable_class_helper.pxi in pandas._libs.hashtable.PyObjectHashTable.get_item()
    

    KeyError: 'Metro'

    
    The above exception was the direct cause of the following exception:
    

    KeyError                                  Traceback (most recent call last)

    ~\AppData\Local\Temp\ipykernel_30820\2614621675.py in <module>
         13 
         14 # Calculate total breaches for each type
    ---> 15 df_breaches['Total'] = df_breaches['Metro'] + df_breaches['Rural']
         16 
         17 # Calculate percentage for each type of breach
    

    ~\Anaconda3\lib\site-packages\pandas\core\frame.py in __getitem__(self, key)
       3503             if self.columns.nlevels > 1:
       3504                 return self._getitem_multilevel(key)
    -> 3505             indexer = self.columns.get_loc(key)
       3506             if is_integer(indexer):
       3507                 indexer = [indexer]
    

    ~\Anaconda3\lib\site-packages\pandas\core\indexes\base.py in get_loc(self, key, method, tolerance)
       3629                 return self._engine.get_loc(casted_key)
       3630             except KeyError as err:
    -> 3631                 raise KeyError(key) from err
       3632             except TypeError:
       3633                 # If we have a listlike key, _check_indexing_error will raise
    

    KeyError: 'Metro'



```python

```


```python
# Given data from the image provided
data_location = {
    'Location of Breached Information': ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films'],
    'Urban': [5, 15, 55, 11, 47, 22, 12, 27],
    'Urban %': [71.4, 75.0, 78.6, 84.6, 74.6, 84.6, 80.0, 84.4],
    'Rural': [2, 5, 15, 2, 16, 4, 3, 5],
    'Rural %': [28.6, 25.0, 21.4, 15.4, 25.4, 15.4, 20.0, 15.6]
}

# Convert to DataFrame
df_location_breaches = pd.DataFrame(data_location)

# Set 'Location of Breached Information' as the index for plotting
df_location_breaches.set_index('Location of Breached Information', inplace=True)

# Plotting
fig, ax = plt.subplots(figsize=(15, 10))
df_location_breaches[['Urban', 'Rural']].plot(kind='bar', ax=ax, width=0.8, )

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Get the correct percentage value
    if i < len(df_location_breaches):  # Metro bars
        percentage = df_location_breaches.iloc[i]['Urban %']
    else:  # Rural bars
        percentage = df_location_breaches.iloc[i - len(df_location_breaches)]['Rural %']
    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(),
            f'{int(patch.get_height())}\n({percentage:.1f}%)',
            ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Location and Hospital Type (Urban vs. Rural), with Percentages', fontsize=16)
plt.xlabel('Location of Breach', fontsize=16)
plt.ylabel('Number of Breaches', fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Hospital Type')

# Display the plot
plt.tight_layout()
plt.show()

```


    
![png](output_17_0.png)
    



```python
import matplotlib.pyplot as plt
import pandas as pd

# Data for the first chart
data_location = {
    'Location of Breached Information': ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films'],
    'Metro': [5, 15, 55, 11, 47, 22, 12, 27],
    'Metro %': [71.4, 75.0, 78.6, 84.6, 74.6, 84.6, 80.0, 84.4],
    'Rural': [2, 5, 15, 2, 16, 4, 3, 5],
    'Rural %': [28.6, 25.0, 21.4, 15.4, 25.4, 15.4, 20.0, 15.6]
}
df_location_breaches = pd.DataFrame(data_location)
df_location_breaches.set_index('Location of Breached Information', inplace=True)

# Data for the second chart
data_breaches = {
    'Type of Breach': ['Hacking/IT Incident', 'Improper Disposal', 'Loss', 'Other', 'Theft', 'Unauthorized Access/Disclosure', 'Unknown'],
    'Metro': [82, 2, 14, 2, 25, 68, 1],
    'Metro %': [73.2, 50.0, 82.4, 100.0, 86.2, 84.0, 100.0],
    'Rural': [30, 2, 3, 0, 4, 13, 0],
    'Rural %': [26.8, 50.0, 17.6, 0.0, 13.8, 16.0, 0.0]
}
df_breaches = pd.DataFrame(data_breaches)
df_breaches.set_index('Type of Breach', inplace=True)

# Creating a composite figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 20))

# Plotting the first chart
df_location_breaches[['Metro', 'Rural']].plot(kind='bar', ax=ax1, width=0.8)
# Annotating the first chart
for i, patch in enumerate(ax1.patches):
    percentage = df_location_breaches.iloc[i % len(df_location_breaches)]['Metro %'] if i < len(df_location_breaches) else df_location_breaches.iloc[i % len(df_location_breaches)]['Rural %']
    ax1.text(patch.get_x() + patch.get_width() / 2, patch.get_height(), f'{int(patch.get_height())}\n({percentage:.1f}%)', ha='center', va='bottom')
# First chart titles and labels
ax1.set_title('Location of Breached Information by CBSATYPE, with Percentages', fontsize=16)
ax1.set_xlabel('Location of Breached Information', fontsize=12)
ax1.set_ylabel('Number of Breaches', fontsize=12)
ax1.tick_params(axis='x', rotation=45)
ax1.legend(title='CBSATYPE')

# Plotting the second chart
df_breaches[['Metro', 'Rural']].plot(kind='bar', ax=ax2, width=0.8, color=['#1f77b4', 'red'])
# Annotating the second chart
for i, patch in enumerate(ax2.patches):
    percentage = df_breaches.iloc[i % len(df_breaches)]['Metro %'] if i < len(df_breaches) else df_breaches.iloc[i % len(df_breaches)]['Rural %']
    ax2.text(patch.get_x() + patch.get_width() / 2, patch.get_height(), f'{int(patch.get_height())}\n({percentage:.1f}%)', ha='center', va='bottom')
# Second chart titles and labels
ax2.set_title('Number of Breaches by Type and Hopsital Type (Urban vs. Rural), with Percentages', fontsize=16)
ax2.set_xlabel('Type of Breach', fontsize=12)
ax2.set_ylabel('Number of Breaches', fontsize=12)
ax2.tick_params(axis='x', rotation=40)
ax2.legend(title='CBSATYPE')

# Show the composite figure
plt.tight_layout()
plt.show()

```


    
![png](output_18_0.png)
    



```python
import matplotlib.pyplot as plt
import numpy as np

# Data based on the provided summaries
variables = ['Constant', 'Improper Disposal', 'Loss', 'Other', 'Theft', 
             'Unauthorized Access/Disclosure', 'Unknown']
coefficients = [1.0055, -1.0055, 0.5349, 11.9419, 0.8271, 0.6490, 34.7423]
p_values = [0.001, 0.325, 0.425, 0.979, 0.153, 0.080, 1.000]

# Create a summary plot
plt.figure(figsize=(7, 5))

# Coefficients
plt.scatter(variables, coefficients, color='blue', label='Coefficients')

# Significance levels
colors = ['red' if p < 0.05 else 'black' for p in p_values]
sizes = [150 if p < 0.05 else 50 for p in p_values]

# Plot each point with size and color based on significance
for (i, (var, coeff, p, color, size)) in enumerate(zip(variables, coefficients, p_values, colors, sizes)):
    plt.scatter(var, coeff, color=color, s=size, zorder=3)
    plt.text(var, coeff, f'p={p:.3f}', fontsize=9, ha='center', va='bottom')

# Reference line at 0 for no effect
plt.axhline(y=0, color='pink', linestyle='--')

# Titles and labels
plt.title('Summary of Multinomial Logistic Regression Coefficients')
plt.xlabel('Variable')
plt.ylabel('Coefficient Value')
plt.xticks(rotation=40, ha='right')

# Show legend
plt.legend()

# Show grid
plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# Show plot with tight layout
plt.tight_layout()
plt.show()

```


    
![png](output_19_0.png)
    



```python

```


```python
Type of Breach                     | Metro (N) | Metro (%) | Rural (N) | Rural (%)
---------------------------------------------------------------------------------
Hacking/IT Incident                |    82     |   73.2%   |    30     |   26.8%
Improper Disposal                  |     2     |   50.0%   |     2     |   50.0%
Loss                               |    14     |   82.4%   |     3     |   17.6%
Other                              |     2     |  100.0%   |     0     |    0.0%
Theft                              |    25     |   86.2%   |     4     |   13.8%
Unauthorized Access/Disclosure     |    68     |   84.0%   |    13     |   16.0%
Unknown                            |     1     |  100.0%   |     0     |    0.0%

```


```python
Type of Breach                     | Metro (N) | Metro (%) | Rural (N) | Rural (%)
---------------------------------------------------------------------------------
Hacking/IT Incident                |    82     |   73.2%   |    30     |   26.8%
Improper Disposal                  |     2     |   50.0%   |     2     |   50.0%
Loss                               |    14     |   82.4%   |     3     |   17.6%
Other                              |     2     |  100.0%   |     0     |    0.0%
Theft                              |    25     |   86.2%   |     4     |   13.8%
Unauthorized Access/Disclosure     |    68     |   84.0%   |    13     |   16.0%
Unknown                            |     1     |  100.0%   |     0     |    0.0%

```


```python
Table 1
Multinomial Logistic Regression Predicting Hospital Type

+----------------------------------+--------+---------+--------+---------+-------------+-------------+
|                                  | B      | Std Err | z      | P > |z| | [0.025      | 0.975]      |
+----------------------------------+--------+---------+--------+---------+-------------+-------------+
| Intercept                        | 0.9163 | 0.837   | 1.095  | 0.273   | -0.724      | 2.556       |
| Desktop Computer                 | 0.1823 | 0.983   | 0.185  | 0.853   | -1.745      | 2.109       |
| Electronic Medical Record        | 0.3830 | 0.886   | 0.432  | 0.666   | -1.353      | 2.119       |
| Laptop                           | 0.7885 | 1.136   | 0.694  | 0.488   | -1.438      | 3.015       |
| Network Server                   | 0.1613 | 0.885   | 0.182  | 0.855   | -1.574      | 1.896       |
| Other                            | 0.7885 | 0.998   | 0.790  | 0.429   | -1.167      | 2.744       |
| Other Portable Electronic Device | 0.4700 | 1.057   | 0.445  | 0.656   | -1.601      | 2.541       |
| Paper/Films                      | 0.7701 | 0.968   | 0.796  | 0.426   | -1.127      | 2.667       |
+----------------------------------+--------+---------+--------+---------+-------------+-------------+

Note. MLE = maximum likelihood estimation; Std Err = standard error; P > |z| = p-value for the z-test; [0.025, 0.975] = 95% confidence interval for B.

```


```python
Table 1
Multinomial Logistic Regression Predicting Hospital Type

+----------------------------------+--------+---------+--------+---------+-------------+-------------+
|                                  | B      | Std Err | z      | P > |z| | [0.025      | 0.975]      |
+----------------------------------+--------+---------+--------+---------+-------------+-------------+
| Intercept                        | 0.9163 | 0.837   | 1.095  | 0.273   | -0.724      | 2.556       |
| Desktop Computer                 | 0.1823 | 0.983   | 0.185  | 0.853   | -1.745      | 2.109       |
| Electronic Medical Record        | 0.3830 | 0.886   | 0.432  | 0.666   | -1.353      | 2.119       |
| Laptop                           | 0.7885 | 1.136   | 0.694  | 0.488   | -1.438      | 3.015       |
| Network Server                   | 0.1613 | 0.885   | 0.182  | 0.855   | -1.574      | 1.896       |
| Other                            | 0.7885 | 0.998   | 0.790  | 0.429   | -1.167      | 2.744       |
| Other Portable Electronic Device | 0.4700 | 1.057   | 0.445  | 0.656   | -1.601      | 2.541       |
| Paper/Films                      | 0.7701 | 0.968   | 0.796  | 0.426   | -1.127      | 2.667       |
+----------------------------------+--------+---------+--------+---------+-------------+-------------+

Note. MLE = maximum likelihood estimation; Std Err = standard error; P > |z| = p-value for the z-test; [0.025, 0.975] = 95% confidence interval for B.

```


```python
import matplotlib.pyplot as plt
import pandas as pd

# Given data
data = {
    'Type of Breach': [('Hacking/\nIT Incident'), 'Improper\nDisposal', 'Loss', 'Other', 'Theft', 'Unauthorized Access/\nDisclosure', 'Unknown'],
    'Urban': [82, 2, 14, 2, 25, 68, 1],
    'Rural': [30, 2, 3, 0, 4, 13, 0]
}

# Convert to DataFrame
df_breaches = pd.DataFrame(data)

# Calculate total breaches for each type
df_breaches['Total'] = df_breaches['Urban'] + df_breaches['Rural']

# Calculate percentage for each type of breach
df_breaches['Urban %'] = (df_breaches['Urban'] / df_breaches['Total']) * 100
df_breaches['Rural %'] = (df_breaches['Rural'] / df_breaches['Total']) * 100

# Set 'Type of Breach' as the index for plotting
df_breaches.set_index('Type of Breach', inplace=True)

# Plotting
ax = df_breaches[['Urban', 'Rural']].plot(kind='bar', figsize=(14,12), width=0.80, color=['#1f77b4', 'red'])

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Calculate the index of the current bar
    bar_index = i // len(df_breaches.columns[:2])  # Adjust based on the number of columns being plotted (Metro and Rural)
    column_index = i % len(df_breaches.columns[:2])  # Alternates between 0 (Metro) and 1 (Rural)
    percentage_value = df_breaches.iloc[bar_index, column_index + 2]  # Adjust the offset based on where the percentage columns are

    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height() + 1, f'{int(patch.get_height())}\n({percentage_value:.1f}%)', ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Type and Hospital Type (Urban vs.Rural), with Percentages', fontsize=16)
plt.xlabel('Type of Breach', fontsize=16)
plt.ylabel('Number of Breaches', fontsize=16)
plt.xticks(rotation=40, ha='right')
plt.legend(title='Hospital Type')


# Display the plot
plt.tight_layout()
plt.show()

```


    
![png](output_25_0.png)
    



```python
# Given data from the image provided
data_location = {
    'Location of Breached Information': ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films'],
    'Urban': [5, 15, 55, 11, 47, 22, 12, 27],
    'Urban %': [71.4, 75.0, 78.6, 84.6, 74.6, 84.6, 80.0, 84.4],
    'Rural': [2, 5, 15, 2, 16, 4, 3, 5],
    'Rural %': [28.6, 25.0, 21.4, 15.4, 25.4, 15.4, 20.0, 15.6]
}

# Convert to DataFrame
df_location_breaches = pd.DataFrame(data_location)

# Set 'Location of Breached Information' as the index for plotting
df_location_breaches.set_index('Location of Breached Information', inplace=True)

# Plotting
fig, ax = plt.subplots(figsize=(14, 12))
df_location_breaches[['Urban', 'Rural']].plot(kind='bar', ax=ax, width=0.8, color=['#1f77b4', 'red'])

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Get the correct percentage value
    if i < len(df_location_breaches):  # Metro bars
        percentage = df_location_breaches.iloc[i]['Urban %']
    else:  # Rural bars
        percentage = df_location_breaches.iloc[i - len(df_location_breaches)]['Rural %']
    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(),
            f'{int(patch.get_height())}\n({percentage:.1f}%)',
            ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Location and Hospital Type (Urban vs. Rural), with Percentages', fontsize=16)
plt.xlabel('Location of Breach', fontsize=16)
plt.ylabel('Number of Breaches', fontsize=16)
plt.xticks(rotation=40, ha='right')
plt.legend(title='Hospital Type')

# format text
text = fontstyle.apply('Location of Breached Information', 'bold')
 

# Display the plot
plt.tight_layout()
plt.show()

```


    ---------------------------------------------------------------------------

    NameError                                 Traceback (most recent call last)

    ~\AppData\Local\Temp\ipykernel_30820\61410221.py in <module>
         38 
         39 # format text
    ---> 40 text = fontstyle.apply('Location of Breached Information', 'bold')
         41 
         42 
    

    NameError: name 'fontstyle' is not defined



    
![png](output_26_1.png)
    



```python
pip install fontstyle

```

    Collecting fontstyleNote: you may need to restart the kernel to use updated packages.
    
      Downloading fontstyle-1.0.1.2.tar.gz (6.0 kB)
      Preparing metadata (setup.py): started
      Preparing metadata (setup.py): finished with status 'done'
    Requirement already satisfied: setuptools in c:\users\cornejogm\anaconda3\lib\site-packages (from fontstyle) (63.4.1)
    Building wheels for collected packages: fontstyle
      Building wheel for fontstyle (setup.py): started
      Building wheel for fontstyle (setup.py): finished with status 'done'
      Created wheel for fontstyle: filename=fontstyle-1.0.1.2-py3-none-any.whl size=6396 sha256=c7d212618062cd5282a8ccfa44b57f6bfc5d22c27b0e79702eae0107aacf27d5
      Stored in directory: c:\users\cornejogm\appdata\local\pip\cache\wheels\82\82\ce\fc93241eab77561f7764d3f7085ae3b9c9fdbabbd99831918c
    Successfully built fontstyle
    Installing collected packages: fontstyle
    Successfully installed fontstyle-1.0.1.2
    


```python
import pandas as pd
import matplotlib.pyplot as plt

# Given data from the image provided
data_location = {
    'Location of Breached Information': ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films'],
    'Urban': [5, 15, 55, 11, 47, 22, 12, 27],
    'Urban %': [71.4, 75.0, 78.6, 84.6, 74.6, 84.6, 80.0, 84.4],
    'Rural': [2, 5, 15, 2, 16, 4, 3, 5],
    'Rural %': [28.6, 25.0, 21.4, 15.4, 25.4, 15.4, 20.0, 15.6]
}

# Convert to DataFrame
df_location_breaches = pd.DataFrame(data_location)

# Set 'Location of Breached Information' as the index for plotting
df_location_breaches.set_index('Location of Breached Information', inplace=True)

# Plotting
fig, ax = plt.subplots(figsize=(14, 12))
df_location_breaches[['Urban', 'Rural']].plot(kind='bar', ax=ax, width=0.2, color=['#1f77b4', 'red'])

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Get the correct percentage value
    if i < len(df_location_breaches):  # Metro bars
        percentage = df_location_breaches.iloc[i]['Urban %']
    else:  # Rural bars
        percentage = df_location_breaches.iloc[i - len(df_location_breaches)]['Rural %']
    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(),
            f'{int(patch.get_height())}\n({percentage:.1f}%)',
            ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Location and Hospital Type (Urban vs. Rural), with Percentages', fontsize=16)
plt.xlabel('Location of Breach', fontsize=16)
plt.ylabel('Number of Breaches', fontsize=16)
plt.xticks(rotation=40, ha='right')
plt.legend(title='Hospital Type')

# Display the plot
plt.tight_layout()
plt.show()

```


    
![png](output_28_0.png)
    



```python
import pandas as pd
import matplotlib.pyplot as plt

# Given data from the image provided
data_location = {
    'Location of Breached Information': ['Desktop Computer', 'Electronic Medical Record', 'Email', 'Laptop', 'Network Server', 'Other', 'Other Portable Electronic Device', 'Paper/Films'],
    'Urban': [5, 15, 55, 11, 47, 22, 12, 27],
    'Urban %': [71.4, 75.0, 78.6, 84.6, 74.6, 84.6, 80.0, 84.4],
    'Rural': [2, 5, 15, 2, 16, 4, 3, 5],
    'Rural %': [28.6, 25.0, 21.4, 15.4, 25.4, 15.4, 20.0, 15.6]
}

# Convert to DataFrame
df_location_breaches = pd.DataFrame(data_location)

# Set 'Location of Breached Information' as the index for plotting
df_location_breaches.set_index('Location of Breached Information', inplace=True)

# Plotting
fig, ax = plt.subplots(figsize=(14, 12))
df_location_breaches[['Urban', 'Rural']].plot(kind='bar', ax=ax, width=0.9, color=['#1f77b4', 'red'])

# Annotate with the number of breaches and percentages
for i, patch in enumerate(ax.patches):
    # Get the correct percentage value
    if i < len(df_location_breaches):  # Metro bars
        percentage = df_location_breaches.iloc[i]['Urban %']
    else:  # Rural bars
        percentage = df_location_breaches.iloc[i - len(df_location_breaches)]['Rural %']
    # Annotate the bar with its height and the corresponding percentage
    ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(),
            f'{int(patch.get_height())}\n({percentage:.1f}%)',
            ha='center', va='bottom')

# Titles and labels
plt.title('Number of Breaches by Location and Hospital Type (Urban vs. Rural), with Percentages', fontsize=16)
plt.xlabel('Location of Breach', fontsize=16)
plt.ylabel('Number of Breaches', fontsize=16)
plt.xticks(rotation=40, ha='right')
plt.legend(title='Hospital Type')

# Display the plot
plt.tight_layout()
plt.show()

```


    
![png](output_29_0.png)
    



```python

```
