import cv2
import mediapipe as mp
import time

def main():
    # Initialize MediaPipe Hands and drawing utils
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # Open webcam 
    cap = cv2.VideoCapture(0)

    # Optional: set resolution 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # FPS tracking
    prev_time = 0

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # convert to RGB for merdiapipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # To improve performance mark frame as not writeable
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)

            # Draw back to BGR for OpenCV
            frame_rgb.flags.writeable = True
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            # If hands detected:
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks on the frame
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

                    #print landmark
                    wrist = hand_landmarks.landmark[0]
                    #convert to pixel coordinates
                    h, w, _ = frame.shape
                    wrist_px = int(wrist.x * w), int(wrist.y * h)
                    cv2.circle(frame, wrist_px, 5, (0, 255, 0), -1)

            # FPS calculation
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time

            # Put FPS text on frame
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Show the frame
            cv2.imshow("Hand Gesture Pipeline - Live", frame)

            # q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
