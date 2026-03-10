import image
import imageio.v2 as imageio
import cv2
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input, decode_predictions
import random
from tensorflow.keras.preprocessing import image as keras_image

# Load the pre-trained Inception-v3 model
model = InceptionV3(weights='imagenet')


def inception_classifier(image):
    """
    Uses the pre-trained Inception-v3 model to classify the input image and return the class probabilities.
    """
    image_resized = tf.image.resize(image, (299, 299))
    image_preprocessed = preprocess_input(image_resized)
    predictions = model.predict(np.expand_dims(image_preprocessed, axis=0))
    return predictions[0]


def dissatisfaction_degree(image, perturbation):
    """
    Computes the dissatisfaction-degree for an untargeted attack based on the given definition.
    """
    original_probs = inception_classifier(image)
    perturbed_image = np.clip(image + perturbation, 0, 255)
    perturbed_probs = inception_classifier(perturbed_image)

    sorted_indices_original = np.argsort(original_probs)[::-1]
    sorted_indices_perturbed = np.argsort(perturbed_probs)[::-1]

    if sorted_indices_perturbed[0] != sorted_indices_original[0]:
        return 0  # Successful attack

    # Dissatisfaction degree as the distance from 1 of the second highest probability
    return 1 - perturbed_probs[sorted_indices_perturbed[1]]


def dfo_algorithm(image, T, k, s, delta, u):
    D = np.random.uniform(-delta, delta, size=image.shape)
    B0 = [D * np.random.uniform(-1, 1, size=D.shape) for _ in range(s + k)]
    x_best = min(B0, key=lambda d: dissatisfaction_degree(image, d))

    for t in range(1, T + 1):
        if dissatisfaction_degree(image, x_best) == 0:
            break

        Bt_minus_1_sorted = sorted(B0, key=lambda d: dissatisfaction_degree(image, d))
        B_plus = Bt_minus_1_sorted[:k]
        B_minus = Bt_minus_1_sorted[k:]
        B = []

        for i in range(s):
            b_plus_sample = random.choice(B_plus)
            Y = set()

            for j in range(u):
                p = np.random.choice(np.arange(image.size))
                Y.add(p)

                ge = [b for b in B_minus if b.flat[p] > b_plus_sample.flat[p]]
                le = [b for b in B_minus if b.flat[p] < b_plus_sample.flat[p]]

                if len(ge) > len(le):
                    minVal = min(b.flat[p] for b in ge)
                    r = np.random.uniform(minVal, b_plus_sample.flat[p])
                    D.flat[p] = r
                else:
                    maxVal = max(b.flat[p] for b in le)
                    r = np.random.uniform(b_plus_sample.flat[p], maxVal)
                    D.flat[p] = r

                b0 = np.copy(b_plus_sample)
                for p in Y:
                    r = np.random.uniform(D.flat[p], b_plus_sample.flat[p])
                    b0.flat[p] = r

                B.append(b0)
                D = np.random.uniform(-delta, delta, size=image.shape)

        Bt = sorted(B + B0, key=lambda d: dissatisfaction_degree(image, d))[:s + k]
        x_best = min(Bt, key=lambda d: dissatisfaction_degree(image, d))

    return x_best

def display_images(original_image, optimized_perturbation):
    """
    Displays the original image, the perturbation, and the perturbed image side by side.
    """
    # Assuming the original image is preprocessed, we need to reverse the preprocessing
    original_image = np.clip((original_image + 1) * 127.5, 0, 255).astype(np.uint8)
    perturbed_image = np.clip(original_image + optimized_perturbation, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_image)
    cv2.imwrite('original_image.jpeg', original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(np.clip(optimized_perturbation + 128, 0, 255).astype(np.uint8))
    axes[1].set_title('Perturbation')
    axes[1].axis('off')

    axes[2].imshow(perturbed_image)
    cv2.imwrite('perturbed_image.jpeg', perturbed_image)
    axes[2].set_title('Perturbed Image')
    axes[2].axis('off')

    plt.show()
    return optimized_perturbation


def print_classified_label(image):
    """
    Classifies the image using InceptionV3 and prints the top predicted class.
    """
    # Ensure the image is in the correct format for InceptionV3 (299x299x3)
    image_resized = tf.image.resize(image, (299, 299))
    image_preprocessed = preprocess_input(image_resized)

    # Predict the class probabilities for the image
    predictions = model.predict(np.expand_dims(image_preprocessed, axis=0))

    # Decode the predictions to get class labels and probabilities
    decoded_predictions = decode_predictions(predictions, top=1)[0]  # Get the top prediction
    top_prediction = decoded_predictions[0]  # Extract the top prediction tuple (ID, label, probability)

    # Print the top predicted class and its probability
    print(f"Predicted Class: {top_prediction[1]}, Probability: {top_prediction[2]:.2f}")


# Load the flamingo image
dog_img = keras_image.load_img('dog_1.jpeg', target_size=(299, 299))

# Convert the image to an array
dog_img_array = keras_image.img_to_array(dog_img)

# Preprocess the image for Inception-v3
dog_img_preprocessed = preprocess_input(dog_img_array)

# Update the 'image' variable in the script to use 'dog_img_preprocessed'
image = dog_img_preprocessed

img = imageio.imread("dog_1.jpeg")

T = 100  # Number of iterations
k = 2  # Ranking threshold
s = 3  # Sample size
delta = 10  # Maximum L1 distance for perturbations
u = 2  # Number of coordinates to be changed

optimized_perturbation = dfo_algorithm(image, T, k, s, delta, u)
print("Optimized perturbation:", optimized_perturbation)
res_img = display_images(image, optimized_perturbation)
reversed_image = (image + 1) * 127.5
res_img = (res_img + 1) * 127.5
print_classified_label(reversed_image)
print_classified_label(res_img)
