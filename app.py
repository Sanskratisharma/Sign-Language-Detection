from function import *
from keras.utils import to_categorical
from keras.models import model_from_json
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard

# load the trained model
json_file = open('model.json', 'r')
moel_json = json_file.read()
json_file.close()

model = model_from_json(moel_json)
model.load_weights('model.h5')

# set colors for different actions
colors = []
for i in range(len(actions)):
    colors.append((245, 117, 16))


# function for visualizing the probs
def prob_viz(res, actions, input_frame, colors, threshold):
    output_frame = input_frame.copy()

    for num, prob in enumerate(res):
            cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), colors[num], -1)
            cv2.putText(output_frame, actions[num], (0, 85 + num * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    return output_frame

#detection and display of var
sequence = []
sequence = []
sentence = []
accuracy = []
predictions = []
threshold = 0.8

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)

cv2.namedWindow('OpenCV Feed', cv2.WINDOW_NORMAL)
cv2.resizeWindow('OpenCV Feed', 1280, 960)


#initialize mediapipe for hand detection
with mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

     # loop through every frames 
    while cap.isOpened():
          ret, frame = cap.read()
          
          #process the frame and the regions
          cropframe = frame[80:800, 0:600]
          
          frame = cv2.rectangle(frame, (0, 80), (600, 800), (255, 0, 0), 3)
          image, results = mediapipe_detection(cropframe, hands)
          
          
          keypoints = extract_keypoints(results)

          try:
              res = model.predict(
                  np.expand_dims(keypoints, axis=0),
                  verbose=0
              )[0]

              predictions.append(np.argmax(res))

              if len(predictions) >= 10:

                 if np.all(np.array(predictions[-10:]) == np.argmax(res)):

                     if res[np.argmax(res)] > threshold:

                         sentence = [actions[np.argmax(res)]]
                         accuracy = [str(round(res[np.argmax(res)] * 100, 2))]

          except Exception as e:
              print("Prediction error:", e)



          cv2.rectangle(frame, (0, 0), (600, 80), (245, 117, 16), -1)
          cv2.putText(frame, 'Output : ' + ' '.join(sentence) + ' '.join(accuracy), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)

          cv2.imshow('OpenCV Feed', frame)

          if cv2.waitKey(10) & 0xFF == ord('q'):
              break

cap.release()
cv2.destroyAllWindows()

