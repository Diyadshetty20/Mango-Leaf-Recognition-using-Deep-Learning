from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import pickle
import os
import cv2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# Load the model and class names
model = load_model('best_model.keras')

with open('class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

# Description of each mango species
mango_descriptions = {
    'Kalapady Mango': '''
        <h3>Region:</h3> Primarily grown in the southern regions of India, particularly in Tamil Nadu and Karnataka.
        <h3>Appearance:</h3> Recognized by its elongated shape and dark green skin, which turns a deep yellow when ripe.
        <h3>Flavor:</h3> Renowned for its rich, sweet, and aromatic flesh with a smooth, fiberless texture.
        <h3>Season:</h3> Available during the summer months, making it a refreshing seasonal treat.
        <h3>Medicinal Uses:</h3> High in vitamins A and C, this mango variety supports immunity and aids in skin health.
        <h3>Culinary Uses:</h3> Often enjoyed fresh, it’s also popular in smoothies, desserts, and salads.
        <h3>Cultivation:</h3> Thrives in warm, tropical climates and is commonly grown in local orchards using sustainable farming practices.
    ''',

    'Banana Mango': '''
        <h3>Region:</h3> Found in tropical and subtropical areas like Thailand, the Philippines, India, and parts of Africa.
        <h3>Appearance:</h3> Medium to large in size with a golden-yellow skin, sometimes with light green streaks.
        <h3>Flavor:</h3> Exceptionally sweet and creamy with a subtle hint of banana flavor.
        <h3>Season:</h3> Primarily available during the summer, prized for its long shelf life.
        <h3>Medicinal Uses:</h3> Rich in vitamins A and C, which support vision and immune health.
        <h3>Culinary Uses:</h3> Ideal for fresh consumption, blending into smoothies, or enhancing desserts.
        <h3>Cultivation:</h3> Grown predominantly in Southeast Asia, particularly Thailand, using traditional farming techniques.
    ''',

    'Black Mango': '''
        <h3>Region:</h3> Primarily cultivated in South Asia, especially in Gujarat and Maharashtra, India.
        <h3>Appearance:</h3> Distinctive dark skin with sweet, golden-yellow flesh when ripe.
        <h3>Flavor:</h3> Known for its rich, aromatic flavor, making it popular for desserts and drinks.
        <h3>Season:</h3> Harvested during the late summer season, often lasting through early fall.
        <h3>Medicinal Uses:</h3> High in antioxidants and essential vitamins, beneficial for heart and skin health.
        <h3>Culinary Uses:</h3> Often used in smoothies, ice creams, and traditional South Asian sweets.
        <h3>Cultivation:</h3> Thrives in warm, tropical climates; popular in orchards with fertile soil in India and Pakistan.
    '''
}


# Function to create a mask for the leaf (based on color or intensity thresholds)
# Function to create a black-and-white mask for the leaf (based on color or intensity thresholds)
def create_leaf_mask(image_path):
    # Read and convert the image to HSV color space
    image = cv2.imread(image_path)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define the HSV range for leaf colors
    lower_leaf = np.array([0, 0, 0])   # Lower bound for brown
    upper_leaf = np.array([255, 400, 150])  # Adjust these bounds as needed

    # Create the binary mask
    mask = cv2.inRange(hsv_image, lower_leaf, upper_leaf)

    # Apply morphological transformations to improve the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Save the black-and-white mask
    mask_image_path = os.path.join(app.config['UPLOAD_FOLDER'], 'bw_mask_' + os.path.basename(image_path))
    cv2.imwrite(mask_image_path, mask)

    return mask_image_path


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = os.path.basename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Create the black-and-white mask and get the path to the mask image
            bw_mask_image_path = create_leaf_mask(filepath)

            # Load and preprocess the image for model prediction
            img = image.load_img(filepath, target_size=(150, 150))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0

            # Make predictions
            predictions = model.predict(img_array)
            print("Predictions array:", predictions)  # Debugging: print the predictions array

            predicted_class = np.argmax(predictions, axis=1)
            predicted_probability = np.max(predictions)  # Get the highest probability

            print("Predicted class index:", predicted_class[0])  # Debugging: print the predicted class index
            print("Predicted probability:", predicted_probability)  # Debugging: print the highest probability

            # Set a threshold for classification confidence
            confidence_threshold = 0.7  # Adjust as needed

            if predicted_probability < confidence_threshold:
                predicted_class_name = "Unknown Species"
                print("Prediction below threshold, classified as Unknown Species.")  # Debugging
            else:
                predicted_class_name = class_names[predicted_class[0]]
                print("Predicted class name:", predicted_class_name)  # Debugging

            # Redirect to the result page with prediction, original image, and mask image paths
            return redirect(url_for('result', prediction=predicted_class_name, img_path=filename, masked_img_path=os.path.basename(bw_mask_image_path)))

    return render_template('index.html', prediction=None)




@app.route('/result')
def result():
    prediction = request.args.get('prediction')
    img_path = request.args.get('img_path')
    masked_img_path = request.args.get('masked_img_path')
    description = mango_descriptions.get(prediction, 'Description not available.')

    return render_template('result.html', prediction=prediction, img_path=img_path, masked_img_path=masked_img_path, description=description)

if __name__ == '__main__':
    app.run(debug=True)
