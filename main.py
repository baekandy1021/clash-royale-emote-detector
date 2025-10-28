import time
import cv2 as cv
import PoseDetectionModule


def main():
    pTime = 0
    cTime = 0
    prev_emote = None

    cap = cv.VideoCapture(1)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    pose_detector = PoseDetectionModule.poseDetector()

    while True: 
        success, img = cap.read()
        #show keypoints
        img = pose_detector.findPose(img, draw = True)

        lmList = pose_detector.findPosition(img)
        #show box
        emote = pose_detector.emote_detect(img, draw = True) 
        
        if emote != prev_emote:
            pose_detector.handle_emote_output(img)
            prev_emote = emote

        cv.putText(img, f"{emote}", (450,50), cv.FONT_HERSHEY_COMPLEX, 1 , (255,255,255),2)


        cTime = time.time()
        fps = 1/(cTime-pTime)
        pTime = cTime
        cv.putText(img, "Press esc to quit", (10,450), cv.FONT_HERSHEY_COMPLEX, 1 , (255,255,255),2)
        cv.putText(img, str(int(fps)), (10,70),cv.FONT_HERSHEY_COMPLEX, 3, (0,255,0), 3)
        cv.imshow("Image", img)
        if cv.waitKey(5) & 0xFF == 27:
            break

if __name__ == "__main__":
    main()