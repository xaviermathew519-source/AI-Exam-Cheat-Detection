import streamlit as st
import cv2
import mediapipe as mp
from ultralytics import YOLO

st.title("AI Exam Cheating Detection System")


# Session variables

if "score" not in st.session_state:
    st.session_state.score = 0

if "phone_count" not in st.session_state:
    st.session_state.phone_count = 0

if "left_count" not in st.session_state:
    st.session_state.left_count = 0

if "right_count" not in st.session_state:
    st.session_state.right_count = 0

if "multi_face_count" not in st.session_state:
    st.session_state.multi_face_count = 0


run = st.checkbox("Start Monitoring")  # This checkbox starts the AI monitoring system.
frame_window = st.image([])   # This is the video display area.


# Models

cap = cv2.VideoCapture(0)
model = YOLO("yolov8n.pt")   # Detect objects in the video.

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()    # MediaPipe FaceMesh detects 468 facial landmarks.

# Use >.head direction   and face count



# Monitoring loop

if run:

    while True:

        suc, frame = cap.read()  # suc > checks if frame captured successfully

        if not suc:
            st.error("Camera not working")
            break

        frame = cv2.flip(frame, 1)  # This flips the camera horizontally.

    
        # PHONE DETECTION
       

        results = model(frame)

        for r in results:

            for box in r.boxes:

                cls = int(box.cls[0])
                label = model.names[cls]

                if label == "cell phone":

                    st.warning("Phone Detected")

                    st.session_state.score += 5
                    st.session_state.phone_count += 1


    
        # MEDIAPIPE FACE MESH
       
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:

            if len(result.multi_face_landmarks) > 1:

                st.error("Multiple Faces Detected")

                st.session_state.score += 30
                st.session_state.multi_face_count += 1


            for face_landmarks in result.multi_face_landmarks:

                nose = face_landmarks.landmark[1]

                x = nose.x

                if x < 0.35:

                    st.warning("Looking Left")

                    st.session_state.score += 2
                    st.session_state.left_count += 1


                elif x > 0.65:

                    st.warning("Looking Right")

                    st.session_state.score += 2
                    st.session_state.right_count += 1


        
        # Show score
    

        st.metric("Cheating Score", st.session_state.score)

        frame_window.image(frame, channels="BGR")

        if not run:
            break


# Final Report

else:

    st.subheader("Exam Finished")

    st.write("Final Cheating Score:", st.session_state.score)

    st.write("Phone Detected:", st.session_state.phone_count, "times")
    st.write("Looked Left:", st.session_state.left_count, "times")
    st.write("Looked Right:", st.session_state.right_count, "times")
    st.write("Multiple Faces:", st.session_state.multi_face_count, "times")


    if st.session_state.score >= 20:

        st.error("Result: FAILED")
        st.write("Reason: Multiple suspicious activities detected")

    else:

        st.success("Result: PASSED")


    # reset values

    st.session_state.score = 0
    st.session_state.phone_count = 0
    st.session_state.left_count = 0
    st.session_state.right_count = 0
    st.session_state.multi_face_count = 0