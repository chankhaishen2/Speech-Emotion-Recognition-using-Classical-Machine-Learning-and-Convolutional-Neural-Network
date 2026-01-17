# Speech Emotion Recognition using Mel Frequency Cepstral Coefficient and Classical Machine Learning
1. This repository contains the source code for Assignment 2 of CDS522 Text and Speech Analytics, which comprises of two rounds of experiments.
2. The first round of the experiment focuses on finding good machine learning models for speech emotion recognition using mean of Mel frequency cepstral coefficient (MFCC).
3. The second round focuses on investigating the difference of mean + standard deviation of MFCC and mean of MFCC using the three best models from the first round.

# Dataset
1. The dataset originates from https://www.kaggle.com/datasets/ahmedeabozaid/audio-sentiment-analysis.
2. The audio dataset contains 11318 short speech recordings with siz emotion labels, namely anger emotion, disgust emotion, fear emotion, happy emotion, neutral emotion and sad emotion.
3. The dataset is balanced, so accuracy is used to evaluate the models.
4. The audio .wav file is converted to MFCC using Librosa library.

# Experiment (First Round)
1. In the first round, 11 classical machine learning algorithms, namely decision tree, support vector machine with linear kernel, support vector machine with polynomial kernel, support vector machine with radial basis function kernel, support vector machine with sigmoid kernel, k nearest neighbours, Gaussian naive Bayes, Bernoulli naive Bayes, logistic regression, multi-layer perceptron and random forest, are tuned and compared on speech emotion recognition based on mean of MFCC.
2. The top three machine learning algorithms are k nearest neighbours, with test accuracy of 0.5411, support vector machine with polynomial kernel, with test accuracy of 0.5269 and multi-layer perceptron, with test accuracy of 0.5000. These three models are selected to be used in the second round.

# Experiment (Second Round)
1. In the second round, mean + standard deviation of MFCC is used to train the models with 3 machine learning algorithms, namely k nearest neighbours, support vector machine with polynomial kernel and multi-layer perceptron.
2. The test accuracy of k nearest neighbours, support vector machine with polynomial kernel and multi-layer perceptron are 0.5813, 0.6144 and 0.5605 respectively.
3. So, the performance is improved after including standard deviation of MFCC to the features (originally is mean of MFCC only).
4. The universal best performing model for this project is the support vector machine with polynomial kernel model.

# User Guide
1. The source code for this project is in "Code for Training and Analysis.ipynb".
2. "mfcc_means.csv" contains the mean of MFCC used for first round, whereas "mfcc_expanded.csv" contains the mean and standard deviation of MFCC used for the second round.
3. "decision_tree_model.sav", "svm_linear_model.sav", "svm_poly_model.sav", "svm_rbf_model.sav", "svm_sigmoid_model.sav", "k_nearest_neighbours_model.sav", "gaussian_naive_bayes_model.sav", "bernoulli_naive_bayes_model.sav", "logistic_regression_model.sav", "multi_layer_perceptron_model.sav" and "random_forest_model.sav" are the models produced from the first round.
4. "svm_poly_expanded_model.sav", "k_nearest_neighbours_expanded_model.sav" and "multi_layer_perceptron_expanded_model.sav" are the models produced from the second round.
5. "Confusion matrix of best model.png" is the confusion matrix of the universal best model, support vector machine with polynomial kernel with mean and standard deviation of MFCC.
