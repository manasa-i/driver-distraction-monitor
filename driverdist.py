import cv2
import time
import os
import winsound  # Built-in (no installation needed)

# -------- CUSTOM AUDIO FILES --------
ALERT_SOUND_FILE = "alert.wav"  # Warning / side / absence

# -------- SOUND FUNCTIONS --------

def alert_sound():
    if os.path.exists(ALERT_SOUND_FILE):
        winsound.PlaySound(ALERT_SOUND_FILE, winsound.SND_FILENAME | winsound.SND_ASYNC)
    else:
        winsound.Beep(1500, 300)


# -------- LOAD HAAR CASCADES --------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# -------- CAMERA --------
cap = cv2.VideoCapture(0)

# -------- SETTINGS --------
CLOSED_EYE_TIME = 2
YAWN_LIMIT = 7
SIDE_LOOK_TIME = 3
PASSENGER_ABSENCE_TIME = 3
ALERT_COOLDOWN = 2

# -------- STATE VARIABLES --------
eye_closed_start = None
yawn_count = 0
side_look_start = None
passenger_last_seen = time.time()
last_alert_time = 0

# -------- MAIN LOOP --------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not accessible")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_time = time.time()

    # -------- PASSENGER ABSENCE --------
    if len(faces) == 0:
        if current_time - passenger_last_seen > PASSENGER_ABSENCE_TIME:
            if current_time - last_alert_time > ALERT_COOLDOWN:
                print("ALERT: Passenger moved!")
                alert_sound()
                last_alert_time = current_time
    else:
        passenger_last_seen = current_time

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            face_roi_gray = gray[y:y+h, x:x+w]

            # -------- EYE DETECTION --------
            eyes = eye_cascade.detectMultiScale(face_roi_gray, 1.1, 10)

            if len(eyes) == 0:
                if eye_closed_start is None:
                    eye_closed_start = current_time
                elif current_time - eye_closed_start >= CLOSED_EYE_TIME:
                    if current_time - last_alert_time > ALERT_COOLDOWN:
                        print("ALERT: Eyes closed!")
                        alert_sound()
                        last_alert_time = current_time
            else:
                eye_closed_start = None

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame[y:y+h, x:x+w], (ex, ey), (ex+ew, ey+eh), (0,255,0), 1)

            # -------- YAWN DETECTION --------
            mouths = mouth_cascade.detectMultiScale(face_roi_gray, 1.7, 20)

            if len(mouths) > 0:
                yawn_count += 1
                if yawn_count >= YAWN_LIMIT:
                    if current_time - last_alert_time > ALERT_COOLDOWN:
                        print("ALERT: Yawning!")
                        alert_sound()
                        last_alert_time = current_time
                    yawn_count = 0
            else:
                yawn_count = 0

            # -------- HEAD DIRECTION --------
            frame_center = frame.shape[1] // 2
            face_center = x + w // 2

            if face_center < frame_center - 50:
                direction = "LEFT"
            elif face_center > frame_center + 50:
                direction = "RIGHT"
            else:
                direction = "FRONT"

            cv2.putText(frame, direction, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            if direction in ["LEFT", "RIGHT"]:
                if side_look_start is None:
                    side_look_start = current_time
                elif current_time - side_look_start >= SIDE_LOOK_TIME:
                    if current_time - last_alert_time > ALERT_COOLDOWN:
                        print("ALERT: Looking sideways!")
                        alert_sound()
                        last_alert_time = current_time
            else:
                side_look_start = None

    # -------- DISPLAY --------
    cv2.imshow("Driver Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------- CLEANUP --------
cap.release()
cv2.destroyAllWindows()