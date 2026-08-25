###########################################
# Mute matplotlib's user warnings
# Needed to stay quiet on newer matplotlib releases
import warnings
warnings.filterwarnings("ignore", category = UserWarning, module = "matplotlib")
#
# Render matplotlib plots inline via IPython
from IPython import get_ipython
get_ipython().run_line_magic('matplotlib', 'inline')
###########################################

import matplotlib.pyplot as pl
import numpy as np
import sklearn.model_selection as curves
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import ShuffleSplit, train_test_split

def ModelLearning(X, y):
    """ Evaluates several models' performance across different training-data sizes.
        Each model's learning and testing scores are then charted. """
    
    # Build 10 cross-validation folds for training and testing
    cv = ShuffleSplit(n_splits = 10, test_size = 0.2, random_state = 0)

    # Step the training-set sizes upward in increments of 50
    train_sizes = np.rint(np.linspace(1, X.shape[0]*0.8 - 1, 9)).astype(int)

    # Set up the figure window
    fig = pl.figure(figsize=(10,7))

    # Build one model per max_depth value
    for k, depth in enumerate([1,3,6,10]):
        
        # Instantiate a Decision Tree regressor at this max_depth
        regressor = DecisionTreeRegressor(max_depth = depth)

        # Work out the training and testing scores
        sizes, train_scores, test_scores = curves.learning_curve(regressor, X, y, \
            cv = cv, train_sizes = train_sizes, scoring = 'r2')
        
        # Get mean and standard deviation to smooth the curves
        train_std = np.std(train_scores, axis = 1)
        train_mean = np.mean(train_scores, axis = 1)
        test_std = np.std(test_scores, axis = 1)
        test_mean = np.mean(test_scores, axis = 1)

        # Draw this depth's learning curve as a subplot
        ax = fig.add_subplot(2, 2, k+1)
        ax.plot(sizes, train_mean, 'o-', color = 'r', label = 'Training Score')
        ax.plot(sizes, test_mean, 'o-', color = 'g', label = 'Testing Score')
        ax.fill_between(sizes, train_mean - train_std, \
            train_mean + train_std, alpha = 0.15, color = 'r')
        ax.fill_between(sizes, test_mean - test_std, \
            test_mean + test_std, alpha = 0.15, color = 'g')
        
        # Axis labels
        ax.set_title('max_depth = %s'%(depth))
        ax.set_xlabel('Number of Training Points')
        ax.set_ylabel('Score')
        ax.set_xlim([0, X.shape[0]*0.8])
        ax.set_ylim([-0.05, 1.05])
    
    # Final styling touches
    ax.legend(bbox_to_anchor=(1.05, 2.05), loc='lower left', borderaxespad = 0.)
    fig.suptitle('Decision Tree Regressor Learning Performances', fontsize = 16, y = 1.03)
    fig.tight_layout()
    pl.show()


def ModelComplexity(X, y):
    """ Tracks model performance as complexity (tree depth) increases.
        The resulting training and testing error rates are then charted. """
    
    # Build 10 cross-validation folds for training and testing
    cv = ShuffleSplit(n_splits = 10, test_size = 0.2, random_state = 0)

    # Sweep max_depth across the range 1 through 10
    max_depth = np.arange(1,11)

    # Work out the training and testing scores
    train_scores, test_scores = curves.validation_curve(DecisionTreeRegressor(), X, y, \
        param_name = "max_depth", param_range = max_depth, cv = cv, scoring = 'r2')

    # Get mean and standard deviation to smooth the curves
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    # Draw the validation curve
    pl.figure(figsize=(7, 5))
    pl.title('Decision Tree Regressor Complexity Performance')
    pl.plot(max_depth, train_mean, 'o-', color = 'r', label = 'Training Score')
    pl.plot(max_depth, test_mean, 'o-', color = 'g', label = 'Validation Score')
    pl.fill_between(max_depth, train_mean - train_std, \
        train_mean + train_std, alpha = 0.15, color = 'r')
    pl.fill_between(max_depth, test_mean - test_std, \
        test_mean + test_std, alpha = 0.15, color = 'g')
    
    # Final styling touches
    pl.legend(loc = 'lower right')
    pl.xlabel('Maximum Depth')
    pl.ylabel('Score')
    pl.ylim([-0.05,1.05])
    pl.show()


def PredictTrials(X, y, fitter, data):
    """ Runs repeated fit-and-predict trials on the data. """

    # Collect the predicted prices here
    prices = []

    for k in range(10):
        # Carve out a fresh split
        X_train, X_test, y_train, y_test = train_test_split(X, y, \
            test_size = 0.2, random_state = k)
        
        # Train on this split
        reg = fitter(X_train, y_train)
        
        # Generate a prediction
        pred = reg.predict([data[0]])[0]
        prices.append(pred)
        
        # Print this trial's outcome
        print("Trial {}: ${:,.2f}".format(k+1, pred))

    # Show the spread across all trials
    print("\nRange in prices: ${:,.2f}".format(max(prices) - min(prices)))