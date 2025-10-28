import cv2
import mediapipe as mp
import pygame

class poseDetector():

    def __init__(self, mode=False, upBody=False, smooth=True,
                detectionCon=0.5, trackCon=0.5):

        self.mode = mode
        self.upBody = upBody
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=1,  # or 0/2 if you want lighter/heavier models
            smooth_landmarks=self.smooth,
            enable_segmentation=False,
            smooth_segmentation=True,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
        )
        pygame.mixer.init()


    def findPose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)
        if self.results.pose_landmarks:
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks,
                                            self.mpPose.POSE_CONNECTIONS)
        return img

    def findPosition(self, img, draw=True):
        self.lmList = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                # print(id, lm)
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return self.lmList
    
    def emote_detect(self, img,draw = False):
        lmList = self.findPosition(img, draw=False)
        if lmList:
            # headbox 
            hx1, hx2, hy1, hy2 = lmList[8][1]-100, lmList[7][1]+100, lmList[8][2]+100, lmList[8][2]-100
            left_wrist = lmList[19]
            right_wrist = lmList[20]
            if draw:
                cv2.rectangle(img, (hx1,hy1),(hx2,hy2), (255, 255, 255), 2)
            #yawning
            if left_wrist[1]>hx1 and left_wrist[1]<hx2 and left_wrist[2]<hy1 and left_wrist[2]>hy2:
                #taunting
                if right_wrist[1]>hx1 and right_wrist[1]<hx2 and right_wrist[2]<hy1 and right_wrist[2]>hy2:
                    return "taunting"
                return "yawning"
            #laughing   
            return "laughing"
        
    def handle_emote_output(self, img):
        emote = self.emote_detect(img)
        pos = (700, 50)
        if not emote:
            return
        if emote == "taunting":
            pygame.mixer.music.load("audio/taunting.mp3")
            img_overlay = cv2.imread("images/taunting.png")
        elif emote == "yawning":
            pygame.mixer.music.load("audio/yawning.mp3")
            img_overlay = cv2.imread("images/yawning.png")
        elif emote == "laughing":
            pygame.mixer.music.load("audio/laughing.mp3")
            img_overlay = cv2.imread("images/laughing.png")
        
        if img_overlay is not None:
            cv2.imshow("window", img_overlay)
            cv2.moveWindow("window", *pos)
        pygame.mixer.music.play()