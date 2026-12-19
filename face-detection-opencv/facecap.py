import cv2
import pyautogui

pyautogui.PAUSE = 0

face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
smile_cascade_path = cv2.data.haarcascades + 'haarcascade_smile.xml'

face_cascade = cv2.CascadeClassifier(face_cascade_path)
smile_cascade = cv2.CascadeClassifier(smile_cascade_path)

if face_cascade.empty():
    raise IOError(f"Failed to load face cascade at: {face_cascade_path}")
if smile_cascade.empty():
    raise IOError(f"Failed to load smile cascade at: {smile_cascade_path}")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Could not access the camera.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

smile_lock = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame not captured.")
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    cv2.rectangle(frame, (230, 130), (420, 320), (255, 255, 255), 2)

    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        mouse_x, mouse_y = pyautogui.position()

        if x < 230:
            pyautogui.moveTo(mouse_x - 10, mouse_y)
        if (x + w) > 420:
            pyautogui.moveTo(mouse_x + 10, mouse_y)
        if y < 130:
            pyautogui.moveTo(mouse_x, mouse_y - 10)
        if (y + h) > 320:
            pyautogui.moveTo(mouse_x, mouse_y + 10)

        roi_gray = gray[y:y + h, x:x + w]
        smiles = smile_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.7,
            minNeighbors=20,
            minSize=(25, 25)
        )

        if len(smiles) > 0 and not smile_lock:
            pyautogui.leftClick()
            smile_lock = True
        elif len(smiles) == 0:
            smile_lock = False

        if smile_lock:
            cv2.putText(frame, "CLICK!", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Face Mouse Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
