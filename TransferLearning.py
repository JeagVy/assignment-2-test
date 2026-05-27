# -*- coding: utf-8 -*-
'''
The functions and classes defined in this module will be called by a marker script. 
You should complete the functions and classes according to their specified interfaces.

No partial marks will be awarded for functions that do not meet the specifications
of the interfaces.

Last modified 2024-05-07 by Anthony Vanderkop.
Hopefully without introducing new bugs.
'''

### LIBRARY IMPORTS HERE ###
import os
import keras.layers
import numpy as np
import keras
import keras.applications as ka
import matplotlib.pyplot as plt

from keras.models import Model
from keras.layers import Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import LearningRateScheduler, EarlyStopping
def my_team():
    '''
    Return the list of the team members of this assignment submission as a list
    of triplet of the form (student_number, first_name, last_name)
    
    '''
    return [
        ('n11298405', 'Mitchell', 'Gillam'),
        ('n11594225', 'Andrew', 'Ritter'),
        ('n10530819','Roan','Villocino')
        
    ]
    
def load_model(input_shape=(224, 224, 3), num_classes=5):
    '''
    Load in a model using the tf.keras.applications model and return it.
    
    
    MobileNetV2 with pretrained ImageNet weights is loaded and last layer replaced with Dense layer.

    Args: 
    - Input_Shape: Tuple, shape of input images (224, 224, 3)
    - num_classes: Integer, # of classes in dataset 

    Returns: 
    - model: keras.Model object, MobileNetV2 model with modified output layer
    '''
    # Load MobileNetV2 pretrained on ImageNet
    base_model = ka.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    
    # Freeze layers in the base
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add a new classification head
    x = base_model.output
    x = keras.layers.GlobalAveragePooling2D()(x) # Add Global Average Pooling layer
    predictions = Dense(num_classes, activation='softmax')(x) # Add Dense layer for classification
    
    # Combine the base and classification head
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model
    
def load_data(path, input_shape=(224, 224), batch_size=32):
    '''
    Load in the dataset from its home path. Path should be a string of the path
    to the home directory the dataset is found in. Returns numpy arrays of
    images and one-hot encoded class labels.

    The function uses a plain (non-augmenting) ImageDataGenerator so that the
    raw pixel values are loaded consistently for all splits. Augmentation is
    applied separately during training only, ensuring the test and validation
    sets are never augmented.

    Args:
    - path: String, path to the directory whose immediate subdirectories are
            the class folders (e.g. 'small_flower_dataset/').
    - input_shape: Tuple (H, W), spatial size each image is resized to.
    - batch_size: Integer, internal batch size used while iterating the
                  generator to build the arrays. Does not affect the returned
                  arrays.

    Returns:
    - X: np.ndarray of shape (N, H, W, 3), float32 pixel values in [0, 1].
    - y: np.ndarray of shape (N, num_classes), one-hot encoded labels.
    '''
    # Plain generator — only rescale, NO augmentation, NO validation_split.
    # validation_split must NOT be used here because split_data() handles all
    # partitioning after the fact; using it here would silently discard 20 % of
    # the dataset before split_data ever runs.
    datagen = ImageDataGenerator(rescale=1.0 / 255)

    generator = datagen.flow_from_directory(
        path,
        target_size=input_shape,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False          # keep deterministic order for reproducibility
    )

    # Iterate the generator exactly once to collect all batches into arrays.
    X_list, y_list = [], []
    for _ in range(len(generator)):   # len() == ceil(N / batch_size)
        imgs, labels = next(generator)
        X_list.append(imgs)
        y_list.append(labels)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    return X, y
    
    
def split_data(X, Y, train_fraction, randomize=False, eval_set=True):
    """
    Split the data into training and testing sets. If eval_set is True, also create
    an evaluation dataset. There should be two outputs if eval_set there should
    be three outputs (train, test, eval), otherwise two outputs (train, test).
    
    Args:
    - X: np.ndarray, dataset features (images).
    - Y: np.ndarray, dataset labels (one-hot encoded).
    - train_fraction: float, fraction of data to use for training.
    - randomize: bool, whether to shuffle the data before splitting.
    - eval_set: bool, whether to create an evaluation set from the testing data.
    
    Returns:
    - (X_train, Y_train): np.ndarray, training set.
    - (X_test, Y_test): np.ndarray, testing set.
    - (X_eval, Y_eval): np.ndarray, evaluation set (if eval_set is True).
    """
    Nx = X.shape[0]
    num_train = int(train_fraction * Nx)
    num_test = Nx - num_train

    # Shuffle the data if randomize is True
    if randomize:
        indices = np.arange(Nx)
        np.random.shuffle(indices)
        X = X[indices]
        Y = Y[indices]

    # Split data into required sets
    X_train, Y_train = X[:num_train], Y[:num_train]
    X_test, Y_test = X[num_train:], Y[num_train:]

    # If eval_set is True, further split the testing set into testing and evaluation sets
    if eval_set:
        num_eval = num_test // 2
        X_test, X_eval = X_test[:num_eval], X_test[num_eval:]
        Y_test, Y_eval = Y_test[:num_eval], Y_test[num_eval:]
        return (X_train, Y_train), (X_test, Y_test), (X_eval, Y_eval)
    else:
        return (X_train, Y_train), (X_test, Y_test)


def confusion_matrix(predictions, ground_truth, plot=False, all_classes=None):
    '''
    Given a set of classifier predictions and the ground truth, calculate and
    return the confusion matrix of the classifier's performance.

    Inputs:
        - predictions: np.ndarray of length n where n is the number of data
                       points in the dataset being classified and each value
                       is the class predicted by the classifier
        - ground_truth: np.ndarray of length n where each value is the correct
                        value of the class predicted by the classifier
        - plot: boolean. If true, create a plot of the confusion matrix with
                either matplotlib or with sklearn.
        - all_classes: a set of all unique classes that are expected in the dataset.
                       If None is provided we assume all relevant classes are in 
                       the ground_truth instead.
    Outputs:
        - cm: type np.ndarray of shape (c,c) where c is the number of unique  
              classes in the ground_truth
              
              Each row corresponds to a unique class in the ground truth and
              each column to a prediction of a unique class by a classifier
    '''
    if all_classes is None:
        all_classes = np.unique(ground_truth)
    
    num_classes = len(all_classes)
    class_to_index = {cls: idx for idx, cls in enumerate(all_classes)}
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    for true, pred in zip(ground_truth, predictions):
        cm[class_to_index[true], class_to_index[pred]] += 1
    
    if plot:
        fig, ax = plt.subplots()
        cax = ax.matshow(cm, cmap=plt.cm.Blues)
        plt.colorbar(cax)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(ticks=np.arange(num_classes), labels=all_classes)
        plt.yticks(ticks=np.arange(num_classes), labels=all_classes)
        plt.show()
    
    return cm

def precision(predictions, ground_truth):
    '''
    Calculate precision for each class.

    Inputs:
        - predictions: np.ndarray of length n where n is the number of data points
                       in the dataset being classified, and each value is the class
                       predicted by the classifier.
        - ground_truth: np.ndarray of length n where each value is the correct class
                        of the data point.

    Outputs:
        - precision: np.ndarray of length c, where c is the number of unique classes,
                     containing precision values for each class.
    '''
    # get info on classes
    all_classes = np.unique(ground_truth)
    num_classes = len(all_classes)
    
    # init precision array
    precision = np.zeros(num_classes)
    
    # Calculate precision for classes
    for i, cls in enumerate(all_classes):
        true_positive = np.sum((predictions == cls) & (ground_truth == cls))
        false_positive = np.sum((predictions == cls) & (ground_truth != cls))
        
        # Ensure no div by zero
        if true_positive + false_positive != 0:
            precision[i] = true_positive / (true_positive + false_positive)
    
    return precision

def recall(predictions, ground_truth):
    '''
    Calculate recall for each class.

    Inputs:
        - predictions: np.ndarray of length n where n is the number of data points
                       in the dataset being classified, and each value is the class
                       predicted by the classifier.
        - ground_truth: np.ndarray of length n where each value is the correct class
                        of the data point.

    Outputs:
        - recall: np.ndarray of length c, where c is the number of unique classes,
                  containing recall values for each class.
    '''
    # get info on classes
    all_classes = np.unique(ground_truth)
    num_classes = len(all_classes)
    
    # init recall array
    recall = np.zeros(num_classes)
    
    # Calculate recall for classes
    for i, cls in enumerate(all_classes):
        true_positive = np.sum((predictions == cls) & (ground_truth == cls))
        false_negative = np.sum((predictions != cls) & (ground_truth == cls))
        
        # Ensure no div by zero
        if true_positive + false_negative != 0:
            recall[i] = true_positive / (true_positive + false_negative)
    
    return recall

def f1(predictions, ground_truth):
    '''
    Calculate the classifier's F1 score for each class.

    Inputs:
        - predictions: np.ndarray of length n where n is the number of data points
                       in the dataset being classified, and each value is the class
                       predicted by the classifier.
        - ground_truth: np.ndarray of length n where each value is the correct class
                        of the data point.

    Outputs:
        - f1: np.ndarray of length c, where c is the number of unique classes,
               containing F1 scores for each class.
    '''
    # Calculate precision and recall
    precisions = precision(predictions, ground_truth)
    recalls = recall(predictions, ground_truth)
    
    # Calculate F1 score for each class
    f1_scores = np.zeros_like(precisions)  # Initialize F1 scores array
    
    for i in range(len(precisions)):
        # Avoid division by zero
        if precisions[i] + recalls[i] != 0:
            f1_scores[i] = 2 * (precisions[i] * recalls[i]) / (precisions[i] + recalls[i])
        else:
            f1_scores[i] = 0.0  # Assign zero if both precision and recall are zero
    
    return f1_scores


def k_fold_validation(features, ground_truth, model, k=3):
    '''
    Inputs:
        - features: np.ndarray of features in the dataset
        - ground_truth: np.ndarray of class values associated with the features
        - model: a Keras model compatible with fit() and predict() methods
        - k: int, number of folds for cross-validation. Default is 2.
    Outputs:
        - avg_metrics: np.ndarray of shape (3, c) where c is the number of classes.
          The first row is the average precision for each class over the k
          validation steps. Second row is recall, and third row is F1 score.
        - sigma_metrics: np.ndarray, each value is the standard deviation of 
          the performance metrics [precision, recall, f1_score]
    '''
    num_classes = ground_truth.shape[1]
    precision_scores = np.zeros((k, num_classes))
    recall_scores = np.zeros((k, num_classes))
    f1_scores = np.zeros((k, num_classes))

    # Split data into k folds
    fold_size = len(features) // k
    for fold in range(k):
        # Split data into train and validation sets
        validation_indices = range(fold * fold_size, (fold + 1) * fold_size)
        train_indices = [i for i in range(len(features)) if i not in validation_indices]
        X_train, X_val = features[train_indices], features[validation_indices]
        y_train, y_val = ground_truth[train_indices], ground_truth[validation_indices]

        # Fit model on training data
        model.fit(X_train, y_train)

        # Predict on validation data
        y_pred = model.predict(X_val)
        y_pred = np.argmax(y_pred, axis=1)

        # Calculate precision, recall, and F1 score for each class
        precision_scores[fold] = precision(y_pred, np.argmax(y_val, axis=1))
        recall_scores[fold] = recall(y_pred, np.argmax(y_val, axis=1))
        f1_scores[fold] = f1(y_pred, np.argmax(y_val, axis=1))

    # Compute average metrics and standard deviation
    avg_precision = np.mean(precision_scores, axis=0)
    avg_recall = np.mean(recall_scores, axis=0)
    avg_f1 = np.mean(f1_scores, axis=0)

    sigma_precision = np.std(precision_scores, axis=0)
    sigma_recall = np.std(recall_scores, axis=0)
    sigma_f1 = np.std(f1_scores, axis=0)

    avg_metrics = np.vstack((avg_precision, avg_recall, avg_f1))
    sigma_metrics = np.vstack((sigma_precision, sigma_recall, sigma_f1))

    return avg_metrics, sigma_metrics

##################### MAIN ASSIGNMENT CODE FROM HERE ######################

def transfer_learning(train_set, eval_set, test_set, model, parameters, epochs=10):
    '''
    Implement and perform standard transfer learning here.

    Inputs:
        - train_set: list or tuple of the training images and labels in the
            form (images, labels) for training the classifier
        - eval_set: list or tuple of the images and labels used in evaluating
            the model during training, in the form (images, labels)
        - test_set: list or tuple of the training images and labels in the
            form (images, labels) for testing the classifier after training
        - model: an instance of tf.keras.applications.MobileNetV2
        - parameters: list or tuple of parameters to use during training:
            (learning_rate, momentum, nesterov)
        - epochs: integer, number of epochs to train the model. Default is 10.

    Outputs:
        - model : an instance of tf.keras.applications.MobileNetV2
        - metrics : list of classwise recall, precision, and f1 scores of the 
            model on the test_set (list of np.ndarray)
    '''
    learning_rate, momentum, nesterov = parameters

    # Compile the model (Trains the model)
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum, nesterov=nesterov),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Learning rate scheduler 
    def scheduler(epoch, lr):
        if epoch < epochs * 0.5:
            return lr
        elif epoch < epochs * 0.75:
            return learning_rate * 0.1
        else:
            return learning_rate * 0.01

    lr_scheduler = LearningRateScheduler(scheduler)
    
    # Early stopping
    # This code will stop if there is no changes in 3 epochs 
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    # Train the model
    train_images, train_labels = train_set
    eval_images, eval_labels = eval_set
    history = model.fit(
        train_images,
        train_labels,
        epochs=epochs,
        validation_data=(eval_images, eval_labels),
        batch_size=32, # Trains 32 images at a time. If changed to 64, the accurary and time will improve. 
        callbacks=[lr_scheduler, early_stopping]
    )

    # Evaluate the model
    test_images, test_labels = test_set
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=2)

    # Predictions
    predictions = model.predict(test_images)
    predictions = np.argmax(predictions, axis=1)
    ground_truth = np.argmax(test_labels, axis=1)

    # Compute metrics
    prec = precision(predictions, ground_truth)
    rec = recall(predictions, ground_truth)
    f1_scores = f1(predictions, ground_truth)

    metrics = [prec, rec, f1_scores]

    return model, metrics, history, predictions, ground_truth
    
def accelerated_learning(train_set, eval_set, test_set, model, parameters):
    '''
    Implement and perform accelerated transfer learning here.

    Inputs:
        - train_set: list or tuple of the training images and labels in the
            form (images, labels) for training the classifier
        - eval_set: list or tuple of the images and labels used in evaluating
            the model during training, in the form (images, labels)
        - test_set: list or tuple of the training images and labels in the
            form (images, labels) for testing the classifier after training
        - model: an instance of tf.keras.applications.MobileNetV2
        - parameters: list or tuple of parameters to use during training:
            (learning_rate, momentum, nesterov)

    Outputs:
        - model : an instance of tf.keras.applications.MobileNetV2
        - metrics : list of classwise recall, precision, and f1 scores of the 
            model on the test_set (list of np.ndarray)

    '''
    learning_rate, momentum, nesterov = parameters
    
    # Unfreeze the top layers of the model
    for layer in model.layers[-20:]: # Can apply 30, 40 values to test and see what works best
        layer.trainable = True
    
    # Compile the model with a lower learning rate
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate / 10, momentum=momentum, nesterov=nesterov),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train the model
    train_images, train_labels = train_set
    eval_images, eval_labels = eval_set
    history = model.fit(
        train_images,
        train_labels,
        epochs=10,  # Number of epochs can be adjusted
        validation_data=(eval_images, eval_labels),
        batch_size=32  # Batch size can be adjusted
    )
    
    # Evaluate the model
    test_images, test_labels = test_set
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=2)
    
    # Predictions
    predictions = model.predict(test_images)
    predictions = np.argmax(predictions, axis=1)
    ground_truth = np.argmax(test_labels, axis=1)
    
    # Compute metrics
    prec = precision(predictions, ground_truth)
    rec = recall(predictions, ground_truth)
    f1_scores = f1(predictions, ground_truth)
    
    metrics = [prec, rec, f1_scores]
    
    return model, metrics, history

if __name__ == "__main__":
    model = load_model()

    # load_data now returns numpy arrays (X, y) directly — no manual generator
    # iteration needed, and no augmentation applied at load time.
    #
    # Make sure 'small_flower_dataset' points to the directory whose
    # IMMEDIATE subdirectories are the class folders, e.g.:
    #   small_flower_dataset/
    #       daisy/
    #       dandelion/
    #       roses/
    #       sunflowers/
    #       tulips/
    # If your images are one level deeper (e.g. small_flower_dataset/flowers/)
    # change the path to 'small_flower_dataset/flowers'.
    X, y = load_data('small_flower_dataset')

    # Split into train / test / eval — split_data handles all partitioning.
    # randomize=True shuffles before splitting to avoid class ordering bias.
    (X_train, y_train), (X_test, y_test), (X_eval, y_eval) = split_data(
        X, y, train_fraction=0.8, randomize=True, eval_set=True
    )

    # Apply augmentation ONLY to the training set, after the split.
    # This ensures the test and eval sets contain unmodified images.
    train_datagen = ImageDataGenerator(
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )
    # flow() wraps the numpy arrays in a generator that yields augmented batches.
    train_generator = train_datagen.flow(X_train, y_train, batch_size=32)

    # Convert augmented generator back to arrays so transfer_learning can
    # receive plain (images, labels) tuples just like before.
    X_train_aug, y_train_aug = [], []
    for _ in range(len(train_generator)):
        imgs, labels = next(train_generator)
        X_train_aug.append(imgs)
        y_train_aug.append(labels)
    X_train_aug = np.concatenate(X_train_aug, axis=0)
    y_train_aug = np.concatenate(y_train_aug, axis=0)

    train_set = (X_train_aug, y_train_aug)
    eval_set  = (X_eval,  y_eval)
    test_set  = (X_test,  y_test)

    # parameters = (0.001, 0.9, True)  # (learning_rate, momentum, nesterov)

    # model, metrics, history, predictions, ground_truth = transfer_learning(
    #     train_set, eval_set, test_set, model, parameters
    # )

    # print("Model training completed.")
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall:    {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # # Step 5: Call the accelerated_learning Function
    # model, metrics = accelerated_learning(train_set, eval_set, test_set, model, parameters)

    # # Output the results
    # print("Accelerated Learning Completed.")
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall: {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # # Plot training & validation accuracy values
    # plt.figure(figsize=(12, 4))
    # plt.subplot(1, 2, 1)
    # plt.plot(history.history['accuracy'])
    # plt.plot(history.history['val_accuracy'])
    # plt.title('Model accuracy')
    # plt.ylabel('Accuracy')
    # plt.xlabel('Epoch')
    # plt.legend(['Train', 'Validation'], loc='upper left')
    
    # # Plot training & validation loss values
    # plt.subplot(1, 2, 2)
    # plt.plot(history.history['loss'])
    # plt.plot(history.history['val_loss'])
    # plt.title('Model loss')
    # plt.ylabel('Loss')
    # plt.xlabel('Epoch')
    # plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.show()
    
    # parameters = [(0.1, 0.0, True),(0.01, 0.0, True),(0.001, 0.0, True)]

    # histories = []
    # for lr in parameters:
    #     modell, metrics, history, predictions, ground_truth = transfer_learning(train_set, eval_set, test_set, model, lr)
    #     histories.append(history)
    
    # # Plot results
    # plt.figure(figsize=(12, 8))
    # for i, lr in enumerate(parameters):
    #     plt.subplot(3, 2, i * 2 + 1)
    #     plt.plot(histories[i].history['accuracy'])
    #     plt.plot(histories[i].history['val_accuracy'])
    #     plt.title(f'Model accuracy with alternate learning rates: {lr}')
    #     plt.ylabel('Accuracy')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
        
    #     plt.subplot(3, 2, i * 2 + 2)
    #     plt.plot(histories[i].history['loss'])
    #     plt.plot(histories[i].history['val_loss'])
    #     plt.title(f'Model loss with alternate learning rates{lr}')
    #     plt.ylabel('Loss')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.tight_layout()
    # plt.show()

    # # Print metrics on the test set
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall: {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # cm = confusion_matrix(predictions, ground_truth, plot=True)  # Plot the confusion matrix
    # print("Confusion Matrix:\n", cm)
    
    # # Call k-fold validation with k = 3
    # avg_metrics, sigma_metrics = k_fold_validation(X_train, y_train, model, k=3)
    
    # # Print or analyze the results
    # print("Average Metrics:")
    # print("Precision:", avg_metrics[0])
    # print("Recall:", avg_metrics[1])
    # print("F1 Score:", avg_metrics[2])
    # print("\nStandard Deviation of Metrics:")
    # print("Precision:", sigma_metrics[0])
    # print("Recall:", sigma_metrics[1])
    # print("F1 Score:", sigma_metrics[2])
    
    # # Call k-fold validation with k = 5
    # avg_metrics, sigma_metrics = k_fold_validation(X_train, y_train, model, k=5)
    
    # # Print or analyze the results
    # print("Average Metrics:")
    # print("Precision:", avg_metrics[0])
    # print("Recall:", avg_metrics[1])
    # print("F1 Score:", avg_metrics[2])
    # print("\nStandard Deviation of Metrics:")
    # print("Precision:", sigma_metrics[0])
    # print("Recall:", sigma_metrics[1])
    # print("F1 Score:", sigma_metrics[2])
    
    # # Call k-fold validation with k = 10
    # avg_metrics, sigma_metrics = k_fold_validation(X_train, y_train, model, k=10)
    
    # # Print or analyze the results
    # print("Average Metrics:")
    # print("Precision:", avg_metrics[0])
    # print("Recall:", avg_metrics[1])
    # print("F1 Score:", avg_metrics[2])
    # print("\nStandard Deviation of Metrics:")
    # print("Precision:", sigma_metrics[0])
    # print("Recall:", sigma_metrics[1])
    # print("F1 Score:", sigma_metrics[2])
    
    # parameters = [(0.001, 0.9, True),(0.001, 0.7, True),(0.001, 0.5, True)]

    # histories = []
    # for lr in parameters:
    #     modell, metrics, history, predictions, ground_truth = transfer_learning(train_set, eval_set, test_set, model, lr)
    #     histories.append(history)
    
    # # Plot results
    # plt.figure(figsize=(12, 8))
    # for i, lr in enumerate(parameters):
    #     plt.subplot(3, 2, i * 2 + 1)
    #     plt.plot(histories[i].history['accuracy'])
    #     plt.plot(histories[i].history['val_accuracy'])
    #     plt.title(f'Model accuracy with alternate momentum values {lr}')
    #     plt.ylabel('Accuracy')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
        
    #     plt.subplot(3, 2, i * 2 + 2)
    #     plt.plot(histories[i].history['loss'])
    #     plt.plot(histories[i].history['val_loss'])
    #     plt.title(f'Model Loss with alternate momentum values {lr}')
    #     plt.ylabel('Loss')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.tight_layout()
    # plt.show()

    # histories = []
    # for lr in parameters:
    #     modell, metrics, history = accelerated_learning(train_set, eval_set, test_set, model, lr)
    #     histories.append(history)
    
    # # Plot results
    # plt.figure(figsize=(12, 8))
    # for i, lr in enumerate(parameters):
    #     plt.subplot(3, 2, i * 2 + 1)
    #     plt.plot(histories[i].history['accuracy'])
    #     plt.plot(histories[i].history['val_accuracy'])
    #     plt.title(f'Model accuracy with alternate momentum values {lr}')
    #     plt.ylabel('Accuracy')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
        
    #     plt.subplot(3, 2, i * 2 + 2)
    #     plt.plot(histories[i].history['loss'])
    #     plt.plot(histories[i].history['val_loss'])
    #     plt.title(f'Model Loss with alternate momentum values {lr}')
    #     plt.ylabel('Loss')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.tight_layout()
    # plt.show()

##################### CODE CEMETERY ######################

    # print("Model training completed.")
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall: {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # # Step 5: Call the accelerated_learning Function
    # model, metrics = accelerated_learning(train_set, eval_set, test_set, model, parameters)

    # # Output the results
    # print("Accelerated Learning Completed.")
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall: {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # # Plot training & validation accuracy values
    # plt.figure(figsize=(12, 4))
    # plt.subplot(1, 2, 1)
    # plt.plot(history.history['accuracy'])
    # plt.plot(history.history['val_accuracy'])
    # plt.title('Model accuracy')
    # plt.ylabel('Accuracy')
    # plt.xlabel('Epoch')
    # plt.legend(['Train', 'Validation'], loc='upper left')
    
    # # Plot training & validation loss values
    # plt.subplot(1, 2, 2)
    # plt.plot(history.history['loss'])
    # plt.plot(history.history['val_loss'])
    # plt.title('Model loss')
    # plt.ylabel('Loss')
    # plt.xlabel('Epoch')
    # plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.show()
    
    # parameters = [(0.1, 0, True),(0.01, 0, True),(0.001, 0, True)]

    # histories = []
    # for lr in parameters:
    #     modell, metrics, history = transfer_learning(train_set, eval_set, test_set, model, lr)
    #     histories.append(history)
    
    # # Plot results
    # plt.figure(figsize=(12, 8))
    # for i, lr in enumerate(parameters):
    #     plt.subplot(3, 2, i * 2 + 1)
    #     plt.plot(histories[i].history['accuracy'])
    #     plt.plot(histories[i].history['val_accuracy'])
    #     plt.title(f'Model accuracy (LR={lr})')
    #     plt.ylabel('Accuracy')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
        
    #     plt.subplot(3, 2, i * 2 + 2)
    #     plt.plot(histories[i].history['loss'])
    #     plt.plot(histories[i].history['val_loss'])
    #     plt.title(f'Model loss (LR={lr})')
    #     plt.ylabel('Loss')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.tight_layout()
    # plt.show()

    # Print metrics on the test set
    # print("Metrics on test set:")
    # print(f"Precision: {metrics[0]}")
    # print(f"Recall: {metrics[1]}")
    # print(f"F1 Scores: {metrics[2]}")

    # cm = confusion_matrix(predictions, ground_truth, plot=True)  # Plot the confusion matrix
    # print("Confusion Matrix:\n", cm)
    
    # # Call k-fold validation with k = 3
    # avg_metrics, sigma_metrics = k_fold_validation(X_train, y_train, model, k=3)
    
    # Print or analyze the results
    # print("Average Metrics:")
    # print("Precision:", avg_metrics[0])
    # print("Recall:", avg_metrics[1])
    # print("F1 Score:", avg_metrics[2])
    # print("\nStandard Deviation of Metrics:")
    # print("Precision:", sigma_metrics[0])
    # print("Recall:", sigma_metrics[1])
    # print("F1 Score:", sigma_metrics[2])

    # histories = []
    # for lr in parameters:
    #     modell, metrics, history, predictions, ground_truth = transfer_learning(train_set, eval_set, test_set, model, lr)
    #     histories.append(history)
    
    # # Plot results
    # plt.figure(figsize=(12, 8))
    # for i, lr in enumerate(parameters):
    #     plt.subplot(3, 2, i * 2 + 1)
    #     plt.plot(histories[i].history['accuracy'])
    #     plt.plot(histories[i].history['val_accuracy'])
    #     plt.title(f'Model accuracy (LR={lr})')
    #     plt.ylabel('Accuracy')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
        
    #     plt.subplot(3, 2, i * 2 + 2)
    #     plt.plot(histories[i].history['loss'])
    #     plt.plot(histories[i].history['val_loss'])
    #     plt.title(f'Model loss (LR={lr})')
    #     plt.ylabel('Loss')
    #     plt.xlabel('Epoch')
    #     plt.legend(['Train', 'Validation'], loc='upper left')
    
    # plt.tight_layout()
    # plt.show()

        #TEST CODE (JOSH)
    # datasetlooksies (NON-ESSENTIAL)
    #print("Class Indices:", dataset.class_indices) # Looks correct!
    # Simulated confusion matrix
    #ground_truth = np.array([0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 1, 2, 1, 0, 1, 2])
    #predictions = np.array([0, 2, 2, 2, 1, 0, 0, 2, 0, 0, 1, 1, 1, 0, 2, 2])
    #all_classes = np.array([0, 1, 2])
    #print("Ground Truth:", ground_truth)
    #print("Predictions:", predictions)

    #TEST CONFUSION MATRIX:
    #cm = confusion_matrix(predictions, ground_truth, plot=True, all_classes=all_classes)
    #print("Confusion Matrix:\n", cm)

    #TEST PRECISION:
    #precision_values = precision(predictions, ground_truth)
    #print("Precision Values:", precision_values)
    
    #TEST RECALL:
    #recall_values = recall(predictions, ground_truth)
    #print("Recall Values:", recall_values)

    #TEST F1 SCORE:
    #f1_scores = f1(predictions, ground_truth)
    #print("F1 Scores:", f1_scores)

##################### CODE CEMETERY ######################