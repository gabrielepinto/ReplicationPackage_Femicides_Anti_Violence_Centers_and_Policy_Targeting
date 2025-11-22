
import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import SMOTENC

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GridSearchCV

from sklearn import preprocessing
import xgboost as xgb
from sklearn.metrics import roc_curve, auc, confusion_matrix

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns


from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


pal = sns.color_palette("cubehelix",6).as_hex()



random_seed=14052024
# Set seed for reproducibility
np.random.seed(random_seed)
scaler = preprocessing.StandardScaler()


#variable = "ipv"
variable = "femm"
head_folder = "G:\\Drive condivisi\\PRINcipi del targeting\\femminicidi\\ML analysis\\REPLICATION_ML\\"
folder = head_folder+"dataset\\"
folder_writing = head_folder+f"ML_results\\{variable}_results"




# Define a function to calculate the rolling mean
def calculate_rolling_mean(group):
    group['fem_avg_5yr'] = group[variable].rolling(window=5, min_periods=1).mean().shift(1)
    return group

def compute_5years_average(df):
    df = df.sort_values(by=['cod_sll_2011', 'year'])
    
    # Apply the rolling mean calculation for each group with include_groups=False
    df["fem_avg_5yr"]=df.groupby('cod_sll_2011', group_keys=False)[[variable]].apply(calculate_rolling_mean)["fem_avg_5yr"]
    
    # If needed, reset the index
    df = df.reset_index(drop=True)
    return df


def split_samples(year_training = [2008,2017] ,year_testing=[2018,2022],selecta_variable=[],mod=2006):

    
    testing = pd.read_csv(folder+"testing.csv")
    training = pd.read_csv(folder+"training.csv")
    if mod==2008:
       testing = pd.read_csv(folder+"testing_no1522.csv")
       training = pd.read_csv(folder+"training_no1522.csv")


    ## prendi tutti
    full_sample = pd.concat([training,testing])
    full_sample = compute_5years_average(full_sample).copy()
    

    if len(selecta_variable)!=0:
        full_sample = full_sample.loc[:,selecta_variable+["year",variable,"cod_sll_2011"]].copy()
    ### filter window
    training = full_sample.loc[full_sample["year"].isin(range(year_training[0],year_training[1]+1))].copy()
    
    testing = full_sample.loc[full_sample["year"].isin(range(year_testing[0],year_testing[1]+1))].copy()
    
    ## filter columns

    ## io non leverei anno, e lascerei comunque il codice sll se possibile, o almeno la regione
    
    var_da_levare = ['cod_sll_2011', 'year', 'femminicidi_per10000', 'dummy_distretto',
           'dummy_rural', 'classe_a', 'classe_b', 'classe_c', 'classe_d',
           'dummy_area_geo1', 'dummy_area_geo2', 'dummy_area_geo3',
           'dummy_area_geo4', 'classe_dim_1', 'classe_dim_2', 'classe_dim_3',
           'classe_dim_4', 'classe_dim_5',
            'l1femminicidi_', 'l1femminicidi_per10000', 'l2femminicidi_',
           'l2femminicidi_per10000', 'l1femminicidi__chg',
           'l1femminicidi_per10000_chg']
    #var_da_levare.append(["n_ipv"] if variable=="n_ipv" else ["n_fem"])

    var_da_levare = [#'year',
           #'dummy_distretto','dummy_rural', 'classe_a', 'classe_b', 'classe_c', 'classe_d',
           #'dummy_area_geo1', 'dummy_area_geo2', 'dummy_area_geo3',
           #'dummy_area_geo4', 'classe_dim_1', 'classe_dim_2', 'classe_dim_3',
           #'classe_dim_4', 'classe_dim_5',
            "classe_d","dummy_area_geo4",'classe_dim_5',
            'cod_sll_2011','femminicidi_per10000', 
            'l1femminicidi_', 'l1femminicidi_per10000', 'l2femminicidi_',
           'l2femminicidi_per10000', 'l1femminicidi__chg',
           'l1femminicidi_per10000_chg']
    var_da_levare.append("ipv" if variable=="femm" else "femm")


    training.drop(var_da_levare,axis=1,inplace=True,errors="ignore")

    codici_sll = testing["cod_sll_2011"].copy()
    testing.drop(var_da_levare,axis=1,inplace=True,errors="ignore")
    
    training_scaled  = pd.DataFrame(scaler.fit_transform(training),columns = training.columns)
    training_scaled[variable] = training[variable].values
    training_scaled["year"] = training["year"].values
    
    testing_scaled  = pd.DataFrame(scaler.fit_transform(testing),columns = testing.columns)
    testing_scaled[variable] = testing[variable].values
    
    testing_scaled["year"] = testing["year"].values
    #return full_sample
    return training_scaled.dropna(),testing_scaled.dropna(),codici_sll.dropna()





categorical_variables = ['dummy_distretto','dummy_rural', 
            'classe_a', 'classe_b', 'classe_c', 
           'dummy_area_geo1', 'dummy_area_geo2', 'dummy_area_geo3', 
            'classe_dim_1', 'classe_dim_2', 'classe_dim_3','classe_dim_4', ]




def mod_tree(X_resampled,y_resampled,training,testing,random_seed):
    
    ## Classification tree better balanced...
    # Parameter tuning using GridSearchCV
    param_grid = {
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': [None, 'sqrt', 'log2'],
        'class_weight': [None, 'balanced']
    }
    
    grid_search = GridSearchCV(DecisionTreeClassifier(random_state=random_seed), param_grid,random_seed=random_seed, cv=5, scoring='roc_auc')
    grid_search.fit(X_resampled, y_resampled)
    
    best_clf_tree = grid_search.best_estimator_
    
    # # Predict probabilities
    y_pred_prob_tree = best_clf_tree.predict_proba(testing.drop(variable, axis=1))[:, 1]
 

    return y_pred_prob_tree


def mod_logit(X_resampled,y_resampled,training,testing,random_seed):

    # Logistic Regression
    clf_logit = LogisticRegression(random_state=random_seed,max_iter=10000,solver="sag")

    #clf_logit.fit(X_resampled, y_resampled)
    clf_logit.fit(X_resampled, y_resampled)    
    y_pred_prob_logit = clf_logit.predict_proba(testing.drop(variable,axis=1))[:, 1]

    return y_pred_prob_logit


def mod_lasso(X_resampled,y_resampled,training,testing,random_seed):

    clf_lasso = LogisticRegressionCV(cv=10, penalty='l1', solver='liblinear',random_state=random_seed)
    clf_lasso.fit(X_resampled, y_resampled)
    y_pred_prob_lasso = clf_lasso.predict_proba(testing.drop(variable, axis=1))[:, 1]

    return y_pred_prob_lasso


# Bagging
def mod_bagging(X_resampled,y_resampled,training,testing,random_seed):
    weak_learner = DecisionTreeClassifier(max_depth=3, min_samples_split=10, min_samples_leaf=5)
    clf_bagging = BaggingClassifier(estimator=weak_learner, n_estimators=500, oob_score=True, random_state=42)
    clf_bagging.fit(X_resampled, y_resampled)
    y_pred_prob_bagging = clf_bagging.predict_proba(testing.drop(variable, axis=1))[:, 1]
    return y_pred_prob_bagging


# XGBoost
def mod_xgb(X_resampled,y_resampled,training,testing,random_seed):
    dtrain = xgb.DMatrix(X_resampled, label=y_resampled)
    dtest = xgb.DMatrix(testing.drop(variable, axis=1), label=testing[variable])
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.01,
        'max_depth': 2,
        'min_child_weight': 5,
        'gamma': 1,
        'subsample': 0.5,
        'colsample_bytree': 0.8,
        'seed': 42,
        'random_state':random_seed
    }

    xgb_model = xgb.train(params, dtrain, num_boost_round=500)
    y_pred_prob_xgb = xgb_model.predict(dtest)
    return y_pred_prob_xgb



# Random Forest
def mod_rforest(X_resampled,y_resampled,training,testing,random_seed):
    clf_rforest = RandomForestClassifier(n_estimators=500,random_state=random_seed,max_depth=5,min_samples_split=5,min_samples_leaf=2)
    clf_rforest.fit(X_resampled, y_resampled)
    y_pred_prob_rforest = clf_rforest.predict_proba(testing.drop(variable, axis=1))[:, 1]
    return y_pred_prob_rforest


def mod_nn(X_resampled,y_resampled,training,testing,random_seed):
    # Build the neural network model
    #tf.random.set_seed(random_seed)
    tf.keras.utils.set_random_seed(random_seed)

    model = Sequential()
    model.add(Dense(64, input_dim=X_resampled.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    # Compile the model
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # Train the model

    # Early Stopping callback
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    # Train the model with validation split and early stopping
    model.fit(X_resampled, y_resampled, epochs=50, batch_size=32, 
              validation_split=0.2, callbacks=[early_stopping], verbose=0)
    
    
    # Predict probabilities on the testing data
    y_pred_prob_nn = model.predict(testing.drop(variable, axis=1)).flatten()
    
    return y_pred_prob_nn


# Naive Estimator
def mod_naive(X_resampled,y_resampled,training,testing,random_seed):
    
    y_pred_prob_naive = testing['fem_avg_5yr']

    return y_pred_prob_naive

def evaluate_predictions(y_true, y_pred_prob):
    # Calculate ROC curve and AUC
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    # Determine the best threshold
    best_threshold_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_threshold_idx]
    
    # Make predictions based on the best threshold
    y_pred = (y_pred_prob > best_threshold).astype(int)
    
    # Compute the confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    return fpr, tpr, y_pred, conf_matrix,roc_auc,best_threshold


try:
  all_results_simulations = pd.read_csv(f'{folder}all_predictions_iterations_femm.csv')
except:
  all_results_simulations = pd.DataFrame(columns = ["y_pred_prob_logit","y_pred_prob_naive","y_pred_prob_xgb","y_pred_prob_bagging","y_pred_prob_rforest","y_pred_prob_nn","year_test","codici_sll","rseed"])
for rseed in tqdm(range(1,101)):
    all_results = pd.DataFrame()
    if rseed not in all_results_simulations["rseed"].to_list():
        for year_test in [2018,2019,2020,2021,2022]:
          
          ## expanded con variables selected
          # training,testing = split_samples(year_training = [2012,year_test-1],year_testing=[year_test,year_test],
          #                                  selecta_variable=variables_selected)
  
          ## expanded senza selection
          training,testing,codici_sll = split_samples(year_training = [2012,year_test-1],year_testing=[year_test,year_test],
                                          selecta_variable=[])
  
          ## from 2012 slect variable = []
          # training,testing = split_samples(year_training = [2012,year_test-1],year_testing=[year_test,year_test],
          #                                  selecta_variable=[])
          # Apply SMOTE
          smote = SMOTENC(categorical_features = [x for x in categorical_variables if x in training.columns],
                          categorical_encoder=None, sampling_strategy='auto', 
                                      random_state=rseed, k_neighbors=5, n_jobs=None)
          
          smote.fit_resample(training.drop(variable, axis=1), training[variable])
          X_resampled, y_resampled = smote.fit_resample(training.drop(variable, axis=1), training[variable])
  
  
      #    y_pred_prob_tree = mod_tree(X_resampled,y_resampled,training,testing)
          y_pred_prob_logit = mod_logit(X_resampled,y_resampled,training,testing,random_seed=rseed)
      #    y_pred_prob_lasso = mod_lasso(X_resampled,y_resampled,training,testing)
          y_pred_prob_bagging =  mod_bagging(X_resampled,y_resampled,training,testing,random_seed=rseed)
          y_pred_prob_xgb =  mod_xgb(X_resampled,y_resampled,training,testing,random_seed=rseed)
          y_pred_prob_rforest = mod_rforest(X_resampled,y_resampled,training,testing,random_seed=rseed)
          y_pred_prob_nn = mod_nn(X_resampled,y_resampled,training,testing,random_seed=rseed)
          y_pred_prob_naive = mod_naive(X_resampled,y_resampled,training,testing,random_seed=rseed)
          
          
          res = pd.DataFrame({
      #            "y_pred_prob_tree":y_pred_prob_tree,
                  "y_pred_prob_logit":y_pred_prob_logit,
      #             "y_pred_prob_lasso":y_pred_prob_lasso,
                  "y_pred_prob_naive":y_pred_prob_naive,
                  "y_pred_prob_xgb":y_pred_prob_xgb,
                  "y_pred_prob_bagging":y_pred_prob_bagging,
                  "y_pred_prob_rforest":y_pred_prob_rforest,
                  "y_pred_prob_nn":y_pred_prob_nn,
                  "testing":testing[variable],
                  "year_test":year_test,
                  "codici_sll":codici_sll.values})    
          all_results = pd.concat([all_results,res])
    all_results["rseed"]=rseed

    all_results.to_csv(f'{folder_writing}\\all_predictions_femm.csv',index=None)
    all_results_simulations = pd.concat([all_results_simulations,all_results])
    all_results_simulations.to_csv(f'{folder_writing}\\all_predictions_iterations_femm.csv',index=None)

