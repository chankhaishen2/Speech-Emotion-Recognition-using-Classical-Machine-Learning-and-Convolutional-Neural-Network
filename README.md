# Speech Emotion classification using Classical Machine Learning and Convolutional Neural Network
1. This repository contains the source code for training speech emotion classification models using classical machine learning methods and custom convolutional neural networks.
2. This project starts as an assignment of a speech analytics course at Universiti Sains Malaysia conducted from October 2025 to January 2026. In this stage, the best performing model is support vector machine with polynomial kernel, with the mean and the standard deviation of the first 13 Mel frequency cepstral coefficient (MFCC), achieving test accuracy of **0.6144**.
3. In November 2026, the task in this assignment is extended as a side project to produce a more accurate lightweight speech emotion classifier to be deployed on my personal portfolio, which is a static website. In this stage, the best performing model is convolutional neural network, with mel spectrogram, achieving test accuracy of **0.7091**.
4. The best performing model, the convolutional neural network model, will be deployed on my personal portfolio website, which is a static website available from https://chankhaishen2.github.io/My-Website/myAIPlayground.html

# Dataset
1. The dataset originates from https://www.kaggle.com/datasets/ahmedeabozaid/audio-sentiment-analysis
2. The audio dataset contains 11318 short speech recordings with six emotion labels, namely anger emotion, disgust emotion, fear emotion, happy emotion, neutral emotion and sad emotion.
3. The dataset is balanced, so accuracy is used to evaluate the models.
4. The audio .wav file is converted to MFCC and mel spectrogram using Librosa library.

# Assignment (October 2025-January 2026)
1. The source code for Assignment 2 of CDS522 Text and Speech Analytics comprises of two rounds of experiments.
2. The first round of the experiment focuses on finding good machine learning models for speech emotion recognition using mean of MFCC.
3. The second round focuses on investigating the difference of mean + standard deviation of MFCC and mean of MFCC using the three best models from the first round.

# Experiment (First Round)
1. In the first round, the following 11 classical machine learning algorithms are tuned and compared on speech emotion recognition based on mean of MFCC:
- Decision tree
- Support vector machine with linear kernel 
- Support vector machine with polynomial kernel
- Support vector machine with radial basis function kernel
- Support vector machine with sigmoid kernel
- k nearest neighbours
- Gaussian naive Bayes
- Bernoulli naive Bayes
- Logistic regression
- Multi-layer perceptron
- Random forest
2. The top three machine learning algorithms are k nearest neighbours, with test accuracy of 0.5411, support vector machine with polynomial kernel, with test accuracy of 0.5269 and multi-layer perceptron, with test accuracy of 0.5000. These three models are selected to be used in the second round.

# Experiment (Second Round)
1. In the second round, mean + standard deviation of MFCC is used to train the models with 3 machine learning algorithms, namely k nearest neighbours, support vector machine with polynomial kernel and multi-layer perceptron.
2. The test accuracy of k nearest neighbours, support vector machine with polynomial kernel and multi-layer perceptron are 0.5813, 0.6144 and 0.5605 respectively.
3. So, the performance is improved after including standard deviation of MFCC to the features (originally is mean of MFCC only).
4. The best performing model for this experiment is the support vector machine with polynomial kernel model.

# Extesion Side Project (November 2026)
1. The source code for the side project to train a more accurate speech emotion classifier for deployment extends from the assignment.
2. In the first phase, more features are included and the best three classification algorithms from the assignment are used.
3. Since adding new features in the first phase does not yield improvements from the original feature set, mel spectrogram with convolutional neural network (CNN) is attempted in the second phase. This yields a substantial improvement from the classical machine learning.
4. The resultant CNN speech emotion classifier from the second phase is converted to .onnx format and used for deployment in my personal portfolio website.

# Extension Side Project (First Phase)
1. In this phase, the feature set from the second round of the assignment experiemnts are extended by introducing:
- Mean and standard deviation of the MFCC deltas
- Mean, standard deviation and maximum value of root mean squared energy
- Mean and standard deviation of zero crossing rate
- Mean and standard deviation of the spectral centroid
2. The test accuracy of support vector machine with polynomial kernel, k nearest neighbours and multi-layer perceptron are 0.5852, 0.5689 and 0.6060.
3. Comparing to the best accuracy in the assignment (0.6144), the accuracy of the classifiers trained using extended feature sets are inferior.

# Extension Side Project (Second Phase)
1. In this phase, two configurations are tested on the same dataset:
- 3-layer custom CNN with mel spectrogram (loudness is normalized)
- 4-layer custom CNN with mel spectrogram (loudness is not normalized)
2. The test accuracy of the first and the second configurations are 0.6066 and 0.7091 respectively.
3. This shows that preserving the loudness when generating mel spectrogram is substantially beneficial to the classification performance of the speech emotion classifier.
4. So, the second CNN (with the best test accuracy of 0.7091) is converted to .onnx format for deployment in my personal portfolio website.

# User Guide
1. The source code for the assignment is in "Code for Training and Analysis.ipynb", whereas the source code for the first phase and the second phase of the extension side project are in "Extension as side project.ipynb" and "Extension on spectrogram.ipynb" respectively.
2. "mfcc_means.csv" contains the mean of MFCC used for first round of the assignment, whereas "mfcc_expanded.csv" contains the mean and standard deviation of MFCC used for the second round of the assignment, whereas "features_expanded.csv" contains the extended feature set used for the first phase of the extension side project.
3. "decision_tree_model.sav", "svm_linear_model.sav", "svm_poly_model.sav", "svm_rbf_model.sav", "svm_sigmoid_model.sav", "k_nearest_neighbours_model.sav", "gaussian_naive_bayes_model.sav", "bernoulli_naive_bayes_model.sav", "logistic_regression_model.sav", "multi_layer_perceptron_model.sav" and "random_forest_model.sav" are the models produced from the first round of the assignment.
4. "svm_poly_expanded_model.sav", "k_nearest_neighbours_expanded_model.sav" and "multi_layer_perceptron_expanded_model.sav" are the models produced from the second round of the assignment.
5. "Confusion matrix of best model.png" is the confusion matrix of the best model of the assignment, support vector machine with polynomial kernel with mean and standard deviation of MFCC.
6. "svm_poly_features_expanded.onnx", "k_nearest_neighbours_features_expanded.onnx" and "multi_layer_perceptron_features_expanded.onnx" are the models produced from the first phase of the extension side project.
7. "saved_cnn_model_1" and "saved_cnn_model_2" are the models produced from the second phase of the extension side project.
8. "final_emotion_cnn.onnx" is the final CNN classifier with .onnx format, which is converted from the "saved_cnn_model_2" folder and is ready to be deployed.
