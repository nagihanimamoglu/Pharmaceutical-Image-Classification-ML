
from time import perf_counter


def train_model(model, X_train, y_train):

    start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start

    return model, training_time


def predict_model(model, X_test):

    start = perf_counter()

    predictions = model.predict(X_test)

    inference_time = perf_counter() - start

    inference_per_image = inference_time / len(X_test)

    return predictions, inference_time, inference_per_image
